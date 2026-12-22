//! The runtime behind one C handle: placement from a plan, slot ids for the
//! engine, and a routing trace of what it served.

use std::ffi::{CStr, CString};
use std::path::Path;

use hotset_hw::{Backend, Profile};
use hotset_model::ModelLayout;
use hotset_plan::{Placement, Plan};
use hotset_runtime::{
    Config, ENGINE_HEADROOM, Runtime, fastest_backend, footprint, reserve, slot_budget,
};
use hotset_sim::Semantics;

use crate::recorder::Recorder;

/// The profile tier of the disk the pack lives on, as `hotset probe` names
/// it. The plan's tiers name where llama.cpp would place experts instead.
const DISK_TIER: &str = "ssd";

/// Why a call failed; the C side sees the message.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The GGUF model could not be read.
    #[error("reading the model {path}: {source}")]
    Model {
        /// Model file.
        path: String,
        /// Parse or I/O error.
        source: hotset_model::Error,
    },
    /// The plan file could not be read.
    #[error(transparent)]
    Plan(#[from] hotset_plan::Error),
    /// The plan does not fit the model.
    #[error("using the plan {path}: {source}")]
    Placement {
        /// Plan file.
        path: String,
        /// Mismatch with the model.
        source: hotset_plan::Error,
    },
    /// The hardware profile could not be read.
    #[error("reading the hardware profile {path}: {source}")]
    Profile {
        /// Profile file.
        path: String,
        /// Parse or I/O error.
        source: hotset_hw::Error,
    },
    /// The runtime refused to open or to serve a request.
    #[error(transparent)]
    Runtime(#[from] hotset_runtime::Error),
    /// The routing trace could not be written.
    #[error(transparent)]
    Trace(#[from] hotset_trace::Error),
    /// The caller passed something that does not fit the model.
    #[error("{0}")]
    Invalid(String),
}

/// Where an engine finds the slots of one stacked expert tensor.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Tensor {
    /// MoE layer index.
    pub layer: u32,
    /// This projection of the expert in slot 0.
    pub data: *const u8,
    /// Bytes from one slot to the next.
    pub stride: usize,
    /// Slot count, staging included.
    pub slots: usize,
    /// Bytes of this projection for one expert.
    pub bytes: u64,
}

/// Counters since open.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stats {
    /// Experts requested, summed over layers and calls.
    pub requests: u64,
    /// Requests served from a slot.
    pub hits: u64,
    /// Requests read from the pack.
    pub misses: u64,
    /// Bytes read from the pack.
    pub bytes_read: u64,
    /// Seconds spent in reads.
    pub read_seconds: f64,
    /// Tokens in the routing trace.
    pub tokens_recorded: u64,
    /// Micro-batches left out of the trace because their layers routed
    /// different token counts.
    pub ubatches_skipped: u64,
    /// Experts read ahead by [`Session::prefetch`].
    pub read_ahead: u64,
    /// Misses served by an expert read ahead.
    pub read_ahead_used: u64,
    /// Seconds a request or a prefetch waited for a read ahead to finish.
    pub ahead_wait_seconds: f64,
}

/// A runtime opened from a model, its pack and a plan.
pub struct Session {
    runtime: Runtime,
    /// MoE layer of each block, `None` for dense blocks.
    layer_of_block: Vec<Option<usize>>,
    recorder: Recorder,
    /// Set while a request runs; still set after one panicked, when the
    /// cache may name experts whose bytes never arrived.
    busy: bool,
    /// Why decode may page, found at open.
    warning: Option<CString>,
}

impl Session {
    /// Opens the pack with the plan's placement, reading through the
    /// backend `hw` measures fastest on its `ssd` tier, or threads without
    /// a profile; the memory warning sizes the KV cache for `context` tokens.
    pub fn open(
        model: &Path,
        pack: &Path,
        plan: &Path,
        hw: Option<&Path>,
        depth: usize,
        context: u64,
    ) -> Result<Self, Error> {
        let (layout, parsed) = load(model, plan)?;
        let placement = placement_of(&layout, &parsed, plan)?;
        let slots = placement.slots();
        // Before the slots take their share of usable memory.
        let warning = warnings(
            &layout,
            &parsed,
            pack,
            &slots,
            layout.resident_bytes(false),
            context,
        )?;
        let backend = backend(hw, &layout, pack, depth)?;
        let runtime =
            Runtime::open_model(&layout, pack, placement.policy(), &slots, backend, depth)?;
        let mut layer_of_block = vec![None; layout.n_blocks as usize];
        for (l, layer) in layout.moe_layers.iter().enumerate() {
            layer_of_block[layer.block as usize] = Some(l);
        }
        Ok(Self {
            runtime,
            layer_of_block,
            recorder: Recorder::new(&layout),
            busy: false,
            warning,
        })
    }

    /// Why decode may run slowly on this machine, found at open.
    pub fn warning(&self) -> Option<&CStr> {
        self.warning.as_deref()
    }

    /// The slots of the stacked expert tensor `name`, or `None` when it is
    /// not one.
    pub fn tensor(&self, name: &str) -> Option<Tensor> {
        let pack = self.runtime.pack();
        pack.layers.iter().enumerate().find_map(|(l, layer)| {
            let part = layer
                .parts
                .iter()
                .find(|p| name == format!("blk.{}.ffn_{}_exps.weight", layer.block, p.kind))?;
            let slots = self.runtime.slots(l);
            let offset = usize::try_from(part.offset).expect("a part lies inside its slot");
            Some(Tensor {
                layer: u32::try_from(l).expect("layer counts fit u32"),
                data: slots.base.wrapping_add(offset),
                stride: slots.stride,
                slots: slots.count,
                bytes: part.len,
            })
        })
    }

    /// Makes the experts `ids` of block `block` resident and writes the slot
    /// of each to `slots`; `ids` holds `k` experts per token, token-major.
    pub fn route(
        &mut self,
        block: u32,
        ids: &[i32],
        k: usize,
        slots: &mut [i32],
    ) -> Result<(), Error> {
        let layer = self.layer(block)?;
        let meta = self.recorder.layer(layer);
        if k != meta.top_k as usize || !ids.len().is_multiple_of(k) || slots.len() != ids.len() {
            return Err(Error::Invalid(format!(
                "block {block} selects {} experts per token; got {k} per token, {} ids and \
                 room for {} slots",
                meta.top_k,
                ids.len(),
                slots.len()
            )));
        }
        self.ready()?;
        let experts = meta.experts as usize;
        let mut routed = Vec::with_capacity(ids.len());
        // Position of each expert in `distinct`.
        let mut index = vec![usize::MAX; experts];
        let mut distinct = Vec::new();
        for &id in ids {
            let e = usize::try_from(id)
                .ok()
                .filter(|&e| e < experts)
                .ok_or_else(|| {
                    Error::Invalid(format!("block {block} has no expert {id} of {experts}"))
                })?;
            if index[e] == usize::MAX {
                index[e] = distinct.len();
                distinct.push(u32::try_from(e).expect("expert ids fit u32"));
            }
            routed.push(u16::try_from(e).expect("expert ids fit u16"));
        }
        // The slot array is fixed from open, so its base outlives requests.
        let array = self.runtime.slots(layer);
        self.busy = true;
        let served = self.runtime.request(layer, &distinct);
        // An error that leaves unread experts in the cache poisons the
        // runtime, which then refuses every request itself.
        self.busy = false;
        let served = served?;
        let slot_of: Vec<i32> = served
            .iter()
            .map(|s| {
                let slot = (s.as_ptr() as usize - array.base as usize) / array.stride;
                i32::try_from(slot).expect("slot counts fit i32")
            })
            .collect();
        for (slot, &e) in slots.iter_mut().zip(&routed) {
            *slot = slot_of[index[usize::from(e)]];
        }
        self.recorder.record(layer, ids.len() / k, routed);
        Ok(())
    }

    /// Starts reading the experts `ids` of block `block` that are not
    /// resident, in duplicates and in any order, for its next route; slots
    /// handed out stay valid.
    pub fn prefetch(&mut self, block: u32, ids: &[i32]) -> Result<(), Error> {
        let layer = self.layer(block)?;
        self.ready()?;
        let experts = self.recorder.layer(layer).experts as usize;
        let mut wanted = vec![false; experts];
        let mut distinct = Vec::new();
        for &id in ids {
            let e = usize::try_from(id)
                .ok()
                .filter(|&e| e < experts)
                .ok_or_else(|| {
                    Error::Invalid(format!("block {block} has no expert {id} of {experts}"))
                })?;
            if !std::mem::replace(&mut wanted[e], true) {
                distinct.push(u32::try_from(e).expect("expert ids fit u32"));
            }
        }
        Ok(self.runtime.prefetch(layer, &distinct)?)
    }

    /// Fails once a request on this handle panicked midway.
    fn ready(&self) -> Result<(), Error> {
        if self.busy {
            return Err(Error::Invalid(
                "an earlier request on this handle panicked midway; open a new one".into(),
            ));
        }
        Ok(())
    }

    /// The MoE layer of block `block`.
    fn layer(&self, block: u32) -> Result<usize, Error> {
        self.layer_of_block
            .get(block as usize)
            .copied()
            .flatten()
            .ok_or_else(|| Error::Invalid(format!("block {block} has no routed experts")))
    }

    /// Counters since open.
    pub fn stats(&self) -> Stats {
        let mut out = Stats {
            tokens_recorded: self.recorder.tokens(),
            ubatches_skipped: self.recorder.skipped(),
            ..Stats::default()
        };
        for s in self.runtime.stats() {
            out.requests += s.requests;
            out.hits += s.hits;
            out.misses += s.misses;
            out.bytes_read += s.bytes_read;
            out.read_seconds += s.read_seconds;
            out.read_ahead += s.read_ahead;
            out.read_ahead_used += s.read_ahead_used;
            out.ahead_wait_seconds += s.ahead_wait_seconds;
        }
        out
    }

    /// Ends the current micro-batch and writes every token routed since
    /// open as an `.hst` trace.
    pub fn write_trace(&mut self, path: &Path) -> Result<(), Error> {
        Ok(self.recorder.write(path)?)
    }
}

/// Why decode with the plan at `plan` may run slowly on this machine,
/// found without opening the runtime; `context` sizes the KV cache, and
/// `mtp` counts the model's MTP blocks as resident.
pub fn check(
    model: &Path,
    pack: &Path,
    plan: &Path,
    context: u64,
    mtp: bool,
) -> Result<Option<CString>, Error> {
    let (layout, parsed) = load(model, plan)?;
    let slots = placement_of(&layout, &parsed, plan)?.slots();
    warnings(
        &layout,
        &parsed,
        pack,
        &slots,
        layout.resident_bytes(mtp),
        context,
    )
}

fn load(model: &Path, plan: &Path) -> Result<(ModelLayout, Plan), Error> {
    let layout = ModelLayout::open(model).map_err(|source| Error::Model {
        path: model.display().to_string(),
        source,
    })?;
    Ok((layout, Plan::read(plan)?))
}

fn placement_of<'p>(
    layout: &ModelLayout,
    parsed: &'p Plan,
    plan: &Path,
) -> Result<Placement<'p>, Error> {
    parsed.placement(layout).map_err(|source| Error::Placement {
        path: plan.display().to_string(),
        source,
    })
}

/// The bypass and memory warnings for `slots` slots per MoE layer of the
/// pack at `pack` beside `dense` resident bytes, joined by newlines.
fn warnings(
    layout: &ModelLayout,
    parsed: &Plan,
    pack: &Path,
    slots: &[usize],
    dense: u64,
    context: u64,
) -> Result<Option<CString>, Error> {
    let (slot_bytes, staging) = footprint(layout, pack, slots)?;
    let warnings: Vec<String> = [
        (parsed.semantics == Semantics::Bypass).then(|| BYPASS_WARNING.to_owned()),
        hotset_hw::usable_memory().ok().and_then(|usable| {
            memory_warning(
                slot_bytes,
                staging,
                dense,
                layout.kv_bytes_per_token.map(|_| layout.kv_bytes(context)),
                context,
                usable,
                |spare| slot_budget(layout, spare),
            )
        }),
    ]
    .into_iter()
    .flatten()
    .collect();
    Ok((!warnings.is_empty())
        .then(|| CString::new(warnings.join("\n")).expect("the messages hold no NUL")))
}

/// The backend `hw` rates fastest for reads of the largest expert from its
/// `ssd` tier, or the default without a profile.
fn backend(
    hw: Option<&Path>,
    layout: &ModelLayout,
    pack: &Path,
    depth: usize,
) -> Result<Backend, Error> {
    let Some(path) = hw else {
        return Ok(Config::default().backend);
    };
    let profile = Profile::load(path).map_err(|source| Error::Profile {
        path: path.display().to_string(),
        source,
    })?;
    let tier = profile.tier(DISK_TIER).ok_or_else(|| {
        Error::Invalid(format!(
            "the hardware profile {} has no tier `{DISK_TIER}` for the disk the \
             pack lives on",
            path.display()
        ))
    })?;
    Ok(fastest_backend(layout, tier, pack, depth))
}

/// The runtime copies every miss into a slot, so a plan scored for an
/// engine that computes misses in place was scored for another engine.
const BYPASS_WARNING: &str = "the plan was scored under bypass semantics, for an engine that \
     computes unpinned experts where they live; this runtime copies every miss into a slot, \
     so the plan's admission ratio does not apply and its predicted speed is not this \
     engine's. Plan with --semantics fetch";

/// A warning when `slots` and `staging` bytes, `dense` bytes, a `kv` byte KV
/// cache for `context` tokens (`None` when its size is unknown) and the
/// engine's headroom do not fit in `usable` memory: the OS then evicts
/// mapped weights and reads them back on every token. `budget` turns the
/// bytes left for slots into the plan budget that fills them.
fn memory_warning(
    slots: u64,
    staging: u64,
    dense: u64,
    kv: Option<u64>,
    context: u64,
    usable: u64,
    budget: impl Fn(u64) -> u64,
) -> Option<String> {
    let rest = reserve(staging, dense, kv.unwrap_or(0));
    let need = slots.saturating_add(rest);
    (need > usable).then(|| {
        let kv = match kv {
            Some(kv) => format!("{} of KV cache for {context} tokens", gib(kv)),
            None => "a KV cache of unknown size".to_owned(),
        };
        format!(
            "{} of expert slots, {} of staging, {} of dense weights, {kv} and about {} \
             for the engine need {}, but {} of memory is usable; decode may read weights \
             from disk on every token. Plan with a budget of at most {}",
            gib(slots),
            gib(staging),
            gib(dense),
            gib(ENGINE_HEADROOM),
            gib(need),
            gib(usable),
            gib(budget(usable.saturating_sub(rest))),
        )
    })
}

#[expect(clippy::cast_precision_loss, reason = "display only")]
fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / f64::from(1u32 << 30))
}

#[cfg(test)]
mod tests {
    use super::{ENGINE_HEADROOM, memory_warning};

    #[test]
    fn memory_is_short_when_slots_staging_dense_weights_kv_cache_and_headroom_exceed_it() {
        const G: u64 = 1 << 30;
        let unpadded = |spare| spare / 2;
        assert_eq!(
            memory_warning(
                2 * G,
                G,
                G,
                Some(G),
                8192,
                5 * G + ENGINE_HEADROOM,
                unpadded
            ),
            None
        );
        // Of the 2 GiB left for slots, half is padding.
        let warning = memory_warning(
            2 * G,
            G,
            G,
            Some(G),
            8192,
            5 * G + ENGINE_HEADROOM - 1,
            unpadded,
        )
        .unwrap();
        assert!(
            warning.contains("1.00 GiB of staging")
                && warning.contains("1.00 GiB of KV cache for 8192 tokens")
                && warning.contains("at most 1.00 GiB"),
            "{warning}"
        );
        let none_fits = memory_warning(2 * G, G, G, None, 4096, G, unpadded).unwrap();
        assert!(
            none_fits.contains("a KV cache of unknown size")
                && none_fits.contains("at most 0.00 GiB"),
            "{none_fits}"
        );
    }
}
