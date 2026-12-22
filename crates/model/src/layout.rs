use std::collections::BTreeMap;
use std::fmt;

use serde::{Serialize, Serializer};

use crate::{Error, GgmlType, Gguf, TensorInfo, Value};

/// The routed-expert layout of one model, possibly spread over split files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelLayout {
    /// Value of `general.architecture`, e.g. `qwen3moe`.
    pub arch: String,
    /// Value of `{arch}.block_count`.
    pub n_blocks: u32,
    /// Blocks with routed experts, in block order.
    pub moe_layers: Vec<MoeLayer>,
    /// Blocks without routed experts, such as dense leading layers.
    pub dense_blocks: Vec<u32>,
    /// Trailing multi-token prediction blocks (`{arch}.nextn_predict_layers`),
    /// which llama.cpp loads only for speculative decoding. They count as
    /// neither MoE nor dense blocks, and none of their bytes as read.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mtp_blocks: Vec<u32>,
    /// Bytes of the `mtp_blocks`, experts included, which an engine drafting
    /// with them keeps resident besides `dense_read_bytes`.
    #[serde(skip_serializing_if = "is_zero")]
    pub mtp_bytes: u64,
    /// Bytes of every tensor that is not a routed expert, padding excluded.
    pub dense_bytes: u64,
    /// Dense bytes one decode token reads, which must stay resident:
    /// `dense_bytes` without the row-gathered lookup tables, of which decode
    /// reads a few rows each. These are the token embedding, unless the
    /// output head reuses it, and per-layer token tables such as
    /// `per_layer_token_embd`.
    pub dense_read_bytes: u64,
    /// Upper bound of the bytes llama.cpp's KV cache holds per token of
    /// context, at f16 keys and values in every attending block at full
    /// context;
    /// `None` if the metadata lacks the head counts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_bytes_per_token: Option<u64>,
    /// Bytes of the f32 recurrent state one sequence keeps in the recurrent
    /// blocks of a hybrid model (llama.cpp's `full_attention_interval`), from
    /// its Mamba-style `ssm.*` metadata, a lower bound; `None` for models
    /// without recurrent blocks or without the sizes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_bytes: Option<u64>,
    /// Hash of the header, metadata and tensor infos of every file.
    pub fingerprint: Fingerprint,
}

/// One block with routed experts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MoeLayer {
    /// Block index `L` from `blk.L.*`.
    pub block: u32,
    /// Routed experts in this block.
    pub n_experts: u32,
    /// Experts the router selects per token.
    pub top_k: u32,
    /// Stacked expert tensors of this block, ordered gate, up, `gate_up`, down.
    pub parts: Vec<ExpertPart>,
}

impl MoeLayer {
    /// Bytes of one expert summed over all parts.
    pub fn expert_bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.expert_stride).sum()
    }
}

/// Which projection a stacked expert tensor holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PartKind {
    /// `ffn_gate_exps`
    Gate,
    /// `ffn_up_exps`
    Up,
    /// Fused `ffn_gate_up_exps`.
    GateUp,
    /// `ffn_down_exps`
    Down,
}

impl fmt::Display for PartKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::GateUp => "gate_up",
            Self::Down => "down",
        })
    }
}

/// One stacked expert tensor `[ne0, ne1, n_experts]`; expert `e` lives at
/// `tensor_offset + e * expert_stride`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExpertPart {
    /// Projection held by the tensor.
    pub kind: PartKind,
    /// Index of the split file, 0 for single-file models.
    pub file: u16,
    /// Absolute file offset of expert 0.
    pub tensor_offset: u64,
    /// Bytes per expert in this tensor.
    pub expert_stride: u64,
    /// Element type.
    pub dtype: GgmlType,
    /// True when the type is unknown and the size was derived from the gap to
    /// the next tensor.
    pub size_derived: bool,
}

/// Experts of equal byte size, which the runtime can store in the same slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SizeClass {
    /// Bytes of one expert.
    pub expert_bytes: u64,
    /// Blocks whose experts have this size.
    pub blocks: Vec<u32>,
}

impl ModelLayout {
    /// Builds the layout from the parsed files of one model, split 0 first.
    ///
    /// `file_lens` are the total file lengths, needed to bound the last tensor.
    pub(crate) fn from_parsed(
        files: &[Gguf],
        file_lens: &[u64],
        fingerprint: Fingerprint,
    ) -> Result<Self, Error> {
        let meta = files
            .first()
            .ok_or_else(|| Error::Mismatch("no files".into()))?;
        check_splits(files)?;
        let arch = meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::MissingKey("general.architecture".into()))?
            .to_owned();
        let key_u32 = |key: String| -> Result<Option<u32>, Error> {
            meta.get(&key)
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or_else(|| Error::Mismatch(format!("`{key}` is not a u32: {v:?}")))
                })
                .transpose()
        };
        let n_blocks = key_u32(format!("{arch}.block_count"))?
            .ok_or_else(|| Error::MissingKey(format!("{arch}.block_count")))?;
        // Every block holds at least its norm weights; this also bounds `dense_blocks`.
        let n_tensors: usize = files.iter().map(|g| g.tensors.len()).sum();
        if n_blocks as usize > n_tensors {
            return Err(Error::Mismatch(format!(
                "{arch}.block_count is {n_blocks}, but the files hold only {n_tensors} tensors"
            )));
        }
        let n_experts = key_u32(format!("{arch}.expert_count"))?;
        // Expert ids are u16 in plans, traces and packs.
        if let Some(n @ (0 | 65537..)) = n_experts {
            return Err(Error::Mismatch(format!(
                "{arch}.expert_count is {n}, expected 1 to 65536"
            )));
        }
        let top_k = key_u32(format!("{arch}.expert_used_count"))?;
        let n_mtp = key_u32(format!("{arch}.nextn_predict_layers"))?.unwrap_or(0);
        let Some(first_mtp) = n_blocks.checked_sub(n_mtp) else {
            return Err(Error::Mismatch(format!(
                "{arch}.nextn_predict_layers is {n_mtp}, but {arch}.block_count is {n_blocks}"
            )));
        };

        let mut parts: BTreeMap<u32, Vec<ExpertPart>> = BTreeMap::new();
        let mut dense_bytes: u64 = 0;
        // Bytes decode never reads whole: lookup tables and MTP blocks.
        let (mut embedding, mut unread, mut separate_head) = (0, 0u64, false);
        let mut mtp_bytes: u64 = 0;
        for (file, (gguf, &len)) in files.iter().zip(file_lens).enumerate() {
            let file =
                u16::try_from(file).map_err(|_| Error::Mismatch("more than 65535 files".into()))?;
            for (t, size, derived) in sized_tensors(gguf, len)? {
                if block_of(&t.name).is_some_and(|b| (first_mtp..n_blocks).contains(&b)) {
                    dense_bytes = dense_bytes.saturating_add(size);
                    unread = unread.saturating_add(size);
                    mtp_bytes = mtp_bytes.saturating_add(size);
                    continue;
                }
                let Some((block, kind)) = expert_part(&t.name) else {
                    match t.name.as_str() {
                        "token_embd.weight" => embedding = size,
                        "per_layer_token_embd.weight" => unread = unread.saturating_add(size),
                        "output.weight" => separate_head = true,
                        _ => {}
                    }
                    dense_bytes = dense_bytes.saturating_add(size);
                    continue;
                };
                let n =
                    n_experts.ok_or_else(|| Error::MissingKey(format!("{arch}.expert_count")))?;
                if block >= n_blocks {
                    return Err(Error::Mismatch(format!(
                        "`{}` is in block {block}, but {arch}.block_count is {n_blocks}",
                        t.name
                    )));
                }
                if t.dims.len() != 3 || t.dims[2] != u64::from(n) {
                    return Err(Error::Mismatch(format!(
                        "`{}` has shape {:?}, expected 3 dimensions with {n} experts last",
                        t.name, t.dims
                    )));
                }
                // Known sizes are whole blocks per row and derived ones whole
                // rows, so the size divides into the `n` stacked experts.
                let expert_stride = size / u64::from(n);
                if expert_stride == 0 {
                    return Err(Error::Mismatch(format!(
                        "`{}` has shape {:?}, so its experts hold no bytes",
                        t.name, t.dims
                    )));
                }
                parts.entry(block).or_default().push(ExpertPart {
                    kind,
                    file,
                    tensor_offset: gguf.data_start + t.offset,
                    expert_stride,
                    dtype: t.ty,
                    size_derived: derived,
                });
            }
        }

        let mut moe_layers = Vec::with_capacity(parts.len());
        if let Some(n_experts) = n_experts.filter(|_| !parts.is_empty()) {
            let top_k =
                top_k.ok_or_else(|| Error::MissingKey(format!("{arch}.expert_used_count")))?;
            if top_k == 0 || top_k > n_experts {
                return Err(Error::Mismatch(format!(
                    "{arch}.expert_used_count is {top_k}, expected 1 to {n_experts}"
                )));
            }
        }
        for (block, mut parts) in parts {
            parts.sort_by_key(|p| p.kind);
            let kinds: Vec<PartKind> = parts.iter().map(|p| p.kind).collect();
            if !matches!(
                kinds.as_slice(),
                [PartKind::Gate, PartKind::Up, PartKind::Down]
                    | [PartKind::Up | PartKind::GateUp, PartKind::Down]
            ) {
                return Err(Error::Mismatch(format!(
                    "block {block} has expert tensors {kinds:?}; expected down once with gate and up, up only, or gate_up"
                )));
            }
            let n_experts = n_experts.expect("checked for every expert tensor");
            let top_k = top_k.expect("checked when any block has experts");
            moe_layers.push(MoeLayer {
                block,
                n_experts,
                top_k,
                parts,
            });
        }
        let dense_blocks = (0..first_mtp)
            .filter(|b| moe_layers.binary_search_by_key(b, |l| l.block).is_err())
            .collect();

        let kv_bytes_per_token = kv_bytes_per_token(files, &arch, first_mtp, n_mtp);
        let state_bytes = state_bytes(files, &arch, first_mtp);
        Ok(Self {
            arch,
            n_blocks,
            moe_layers,
            dense_blocks,
            mtp_blocks: (first_mtp..n_blocks).collect(),
            mtp_bytes,
            dense_bytes,
            dense_read_bytes: dense_bytes - unread - if separate_head { embedding } else { 0 },
            kv_bytes_per_token,
            state_bytes,
            fingerprint,
        })
    }

    /// Groups MoE blocks by the byte size of one expert, smallest first.
    pub fn size_classes(&self) -> Vec<SizeClass> {
        let mut classes: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        for layer in &self.moe_layers {
            classes
                .entry(layer.expert_bytes())
                .or_default()
                .push(layer.block);
        }
        classes
            .into_iter()
            .map(|(expert_bytes, blocks)| SizeClass {
                expert_bytes,
                blocks,
            })
            .collect()
    }

    /// Bytes of non-expert weights that stay resident during decode, with the
    /// MTP blocks when the engine drafts with them (their experts are not in a pack).
    pub fn resident_bytes(&self, mtp: bool) -> u64 {
        self.dense_read_bytes
            .saturating_add(if mtp { self.mtp_bytes } else { 0 })
    }

    /// Bytes of all routed experts in the model.
    pub fn expert_bytes(&self) -> u64 {
        self.moe_layers
            .iter()
            .map(|l| l.expert_bytes() * u64::from(l.n_experts))
            .sum()
    }

    /// Weight bytes one decode token computes through: the dense reads and
    /// `top_k` experts of every MoE block.
    pub fn decode_bytes(&self) -> u64 {
        self.dense_read_bytes
            + self
                .moe_layers
                .iter()
                .map(|l| l.expert_bytes() * u64::from(l.top_k))
                .sum::<u64>()
    }

    /// KV cache bytes for `tokens` of context, saturating; 0 when
    /// `kv_bytes_per_token` is unknown.
    ///
    /// llama.cpp rounds the context up to a multiple of 256 tokens and sizes
    /// its cache for that, so `tokens` is rounded the same way.
    pub fn kv_bytes(&self, tokens: u64) -> u64 {
        self.kv_bytes_per_token
            .unwrap_or(0)
            .saturating_mul(tokens.div_ceil(256).saturating_mul(256))
    }
}

/// Bytes per token of an f16 KV cache over the attending blocks of
/// `first_mtp` model blocks and `n_mtp` MTP blocks from the attention
/// metadata of `files`, counting sliding-window blocks at full context.
fn kv_bytes_per_token(files: &[Gguf], arch: &str, first_mtp: u32, n_mtp: u32) -> Option<u64> {
    let get = |k: &str| files[0].get(&format!("{arch}.{k}"));
    // A key that is present but no scalar, such as per-layer head counts,
    // leaves the size unknown rather than defaulted.
    let key = |k: &str| get(k).map(|v| v.as_u64().ok_or(())).transpose();
    let heads = key("attention.head_count").ok()??;
    let kv_heads = key("attention.head_count_kv").ok()?.unwrap_or(heads);
    let head = || key("embedding_length").ok()??.checked_div(heads);
    let k = match key("attention.key_length").ok()? {
        Some(k) => k,
        None => head()?,
    };
    // Under MLA, which llama.cpp recognizes by `key_length_mla`, the keys are
    // the latent cache and no values are stored.
    let v = if get("attention.key_length_mla").is_some() {
        0
    } else {
        match key("attention.value_length").ok()? {
            Some(v) => v,
            None => head()?,
        }
    };
    // Hybrid models (llama.cpp's `full_attention_interval`) attend in every
    // n-th block only; the recurrent rest keep a fixed state per sequence
    // (`state_bytes`). MTP blocks attend in full, in the draft
    // context of an engine drafting with them.
    let attending = match key("full_attention_interval").ok()? {
        Some(0) => return None,
        Some(n) => u64::from(first_mtp) / n,
        None => u64::from(first_mtp),
    } + u64::from(n_mtp);
    kv_heads
        .checked_mul(k.checked_add(v)?)?
        .checked_mul(2 * attending)
}

/// Bytes of the f32 conv and SSM state of one sequence over the recurrent
/// blocks among `first_mtp` model blocks, sized as llama.cpp's `n_embd_r`
/// and `n_embd_s` size Mamba and gated delta net layers. A lower bound:
/// llama.cpp adds rows some models need, such as Qwen4's PLE conv history
/// (0.3 MiB), and checkpoints hold a few more.
fn state_bytes(files: &[Gguf], arch: &str, first_mtp: u32) -> Option<u64> {
    let get = |k: &str| files[0].get(&format!("{arch}.{k}"));
    let key = |k: &str| get(k).and_then(Value::as_u64);
    let interval = key("full_attention_interval").filter(|&n| n > 0)?;
    let recurrent = u64::from(first_mtp) - u64::from(first_mtp) / interval;
    let inner = key("ssm.inner_size")?;
    let state = key("ssm.state_size")?;
    // A count that is present but no scalar leaves the size unknown.
    let groups = match get("ssm.group_count") {
        Some(v) => v.as_u64()?,
        None => 0,
    };
    let conv = key("ssm.conv_kernel")?
        .saturating_sub(1)
        .checked_mul(inner.checked_add(groups.checked_mul(state)?.checked_mul(2)?)?)?;
    let ssm = state.checked_mul(inner)?;
    conv.checked_add(ssm)?
        .checked_mul(4)?
        .checked_mul(recurrent)
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// Split files must be numbered `0..n` of `n`; a single file may omit the keys.
fn check_splits(files: &[Gguf]) -> Result<(), Error> {
    let n = files.len() as u64;
    for (i, gguf) in (0u64..).zip(files) {
        let key = |k| gguf.get(k).and_then(Value::as_u64);
        let (no, count) = (key("split.no"), key("split.count"));
        let single = n == 1 && no.unwrap_or(0) == 0 && count.unwrap_or(1) == 1;
        if !single && (no, count) != (Some(i), Some(n)) {
            return Err(Error::Mismatch(format!(
                "file {i} has split.no {no:?} and split.count {count:?}, expected split {i} of {n}"
            )));
        }
    }
    Ok(())
}

/// Block index `L` of a tensor named `blk.L.*`.
fn block_of(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

/// `blk.{L}.ffn_{part}_exps.weight` to `(L, part)`; biases and other tensors stay dense.
fn expert_part(name: &str) -> Option<(u32, PartKind)> {
    let rest = name.strip_prefix("blk.")?;
    let (block, rest) = rest.split_once('.')?;
    let kind = match rest {
        "ffn_gate_exps.weight" => PartKind::Gate,
        "ffn_up_exps.weight" => PartKind::Up,
        "ffn_gate_up_exps.weight" => PartKind::GateUp,
        "ffn_down_exps.weight" => PartKind::Down,
        _ => return None,
    };
    Some((block.parse().ok()?, kind))
}

/// Every tensor with its byte size and whether the size was derived, checked to
/// lie inside the file and not to overlap the next tensor.
fn sized_tensors(gguf: &Gguf, file_len: u64) -> Result<Vec<(&TensorInfo, u64, bool)>, Error> {
    let data_len = file_len
        .checked_sub(gguf.data_start)
        .ok_or(Error::Truncated {
            at: file_len,
            what: "data section",
        })?;
    let mut by_offset: Vec<&TensorInfo> = gguf.tensors.iter().collect();
    by_offset.sort_by_key(|t| t.offset);

    let mut out = Vec::with_capacity(by_offset.len());
    for (i, t) in by_offset.iter().enumerate() {
        let end = by_offset.get(i + 1).map_or(data_len, |next| next.offset);
        let gap = end.checked_sub(t.offset).ok_or(Error::Truncated {
            at: file_len,
            what: "tensor data",
        })?;
        let (size, derived) = match t.size() {
            Some(size) => (size, false),
            None => (derived_size(t, gap), true),
        };
        if size > gap {
            return Err(if end == data_len {
                Error::Truncated {
                    at: file_len,
                    what: "tensor data",
                }
            } else {
                Error::Mismatch(format!("tensor `{}` overlaps the next tensor", t.name))
            });
        }
        out.push((*t, size, derived));
    }
    Ok(out)
}

/// Size of a tensor of unknown type from the gap to the next tensor.
///
/// The gap is the size plus fewer than `alignment` padding bytes, and all rows
/// have the same byte length, so flooring the gap to whole rows never cuts into
/// the tensor. With at least `alignment` rows the padding is smaller than one
/// byte per row and the result is exact; otherwise it is an upper bound. Whole
/// rows keep the size divisible by the expert count of stacked tensors.
fn derived_size(t: &TensorInfo, gap: u64) -> u64 {
    match t.elements().checked_div(t.dims[0]) {
        None | Some(0) => 0,
        Some(rows) => gap / rows * rows,
    }
}

/// A BLAKE3 hash identifying an exact model file set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fingerprint(pub [u8; 32]);

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl Serialize for Fingerprint {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

#[cfg(test)]
mod tests {
    use super::{GgmlType, TensorInfo, derived_size};

    #[test]
    fn derived_sizes_floor_to_whole_rows_and_are_zero_without_elements() {
        let t = TensorInfo {
            name: "t".into(),
            dims: vec![4, 2, 3],
            ty: GgmlType(200),
            offset: 0,
        };
        assert_eq!(derived_size(&t, 97), 96);
        let empty = TensorInfo {
            dims: vec![4, 0, 3],
            ..t
        };
        assert_eq!(derived_size(&empty, 97), 0);
    }
}
