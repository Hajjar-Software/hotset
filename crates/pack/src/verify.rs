use std::path::Path;

use hotset_model::{ModelLayout, map_model};

use crate::format::to_usize;
use crate::{Error, Pack, map_pack, source};

/// What [`verify`] checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verified {
    /// Expert blocks compared.
    pub blocks: u64,
    /// Expert bytes compared, padding excluded.
    pub bytes: u64,
}

/// Re-reads every block of the pack at `pack` and compares it byte for byte
/// with the model at `model`, and with the block's stored BLAKE3.
pub fn verify(model: &Path, pack: &Path) -> Result<Verified, Error> {
    let layout = ModelLayout::open(model)?;
    let maps = map_model(model)?;
    let bytes = map_pack(pack)?;
    let index = Pack::parse(&bytes)?;
    index.check(&layout)?;

    let mut done = Verified {
        blocks: 0,
        bytes: 0,
    };
    for (layer, l) in index.layers.iter().zip(&layout.moe_layers) {
        let shape = |p: &crate::Part, m: &hotset_model::ExpertPart| {
            (p.kind, p.dtype, p.len) == (m.kind, m.dtype, m.expert_stride)
        };
        if layer.experts.len() != l.n_experts as usize
            || layer.parts.len() != l.parts.len()
            || !layer.parts.iter().zip(&l.parts).all(|(p, m)| shape(p, m))
        {
            return Err(Error::Malformed(format!(
                "block {}: expert count or parts differ from the model",
                l.block
            )));
        }
        let len = layer.expert_bytes();
        for (expert, block) in (0u32..).zip(&layer.experts) {
            let mismatch = |reason: String| Error::Mismatch {
                block: l.block,
                expert,
                reason,
            };
            let data = &bytes[to_usize(block.offset)..][..to_usize(len)];
            for (part, m) in layer.parts.iter().zip(&l.parts) {
                let packed = &data[to_usize(part.offset)..][..to_usize(part.len)];
                let expected = source(&maps, m, expert, l.block)?;
                if packed != expected {
                    let at = packed.iter().zip(expected).position(|(a, b)| a != b);
                    return Err(mismatch(format!(
                        "{} differs from the model at byte {}",
                        part.kind,
                        at.expect("equal-length slices that differ differ somewhere")
                    )));
                }
            }
            if blake3::hash(data).as_bytes() != &block.hash {
                return Err(mismatch("the stored BLAKE3 does not match".into()));
            }
            done.blocks += 1;
            done.bytes += len;
        }
    }
    Ok(done)
}
