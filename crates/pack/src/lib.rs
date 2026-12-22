//! Writes and verifies expert packs: one contiguous block per expert.
//!
//! A pack is a sidecar file next to a GGUF model. It stores every routed
//! expert as one aligned block (its gate, up and down slices back to back),
//! so the runtime fetches an expert with a single read. The model file stays
//! untouched and still serves the dense weights.
//!
//! Layout, little-endian, offsets absolute:
//!
//! | part | contents |
//! |---|---|
//! | header, 64 bytes | magic `HSPACK\0\0`, `u16` version, `u16` 0, `u32` alignment, model fingerprint, `u64` index length, `u64` data offset |
//! | index | size classes, then per MoE layer its block, size class, part ranges and one entry (offset, BLAKE3) per expert |
//! | data | one block per expert, zero-padded to the alignment |
//! | footer, 40 bytes | BLAKE3 of header and index, magic `HSPKEND\0` |
//!
//! ```no_run
//! # fn main() -> Result<(), hotset_pack::Error> {
//! let model = std::path::Path::new("model.gguf");
//! let pack = hotset_pack::write(model, "model.hspack".as_ref(), hotset_pack::ALIGNMENT)?;
//! hotset_pack::verify(model, "model.hspack".as_ref())?;
//! let block = &pack.layers[0].experts[3];
//! let bytes = pack.layers[0].expert_bytes();
//! println!("expert 3 of the first MoE layer: {bytes} bytes at {}", block.offset);
//! # Ok(())
//! # }
//! ```

mod format;
mod verify;
mod write;

use std::io;
use std::path::{Path, PathBuf};

use hotset_model::{Fingerprint, GgmlType, ModelLayout, PartKind};

pub use verify::{Verified, verify};
pub use write::write;

/// Default block alignment; a multiple of every common sector and page size.
pub const ALIGNMENT: u32 = 4096;

/// The parsed header and index of a pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pack {
    /// Block alignment in bytes.
    pub alignment: u32,
    /// Fingerprint of the model the pack was written from.
    pub fingerprint: Fingerprint,
    /// Block bytes of each size class; experts of one class share runtime slots.
    pub classes: Vec<u64>,
    /// MoE layers in block order.
    pub layers: Vec<Layer>,
}

/// The experts of one MoE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layer {
    /// Block index `L` from `blk.L.*`.
    pub block: u32,
    /// Index into [`Pack::classes`]; every expert of the layer has its size.
    pub class: u32,
    /// Where each projection sits inside every expert block of this layer.
    pub parts: Vec<Part>,
    /// One block per expert, indexed by expert id.
    pub experts: Vec<Block>,
}

/// One projection's bytes inside an expert block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part {
    /// Which projection.
    pub kind: PartKind,
    /// Element type.
    pub dtype: GgmlType,
    /// Offset from the start of the block.
    pub offset: u64,
    /// Bytes of this projection for one expert.
    pub len: u64,
}

/// One expert's block in the pack file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    /// Absolute file offset, a multiple of the alignment.
    pub offset: u64,
    /// BLAKE3 of the block's bytes.
    pub hash: [u8; 32],
}

impl Layer {
    /// Bytes of one expert block of this layer, padding excluded.
    pub fn expert_bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.len).sum()
    }
}

impl Pack {
    /// Maps the pack at `path` and parses its header and index.
    pub fn open(path: &Path) -> Result<Self, Error> {
        Self::parse(&map_pack(path)?)
    }

    /// Parses the bytes of a whole pack file, checking the index hash and
    /// that every block lies aligned, in bounds and without overlap.
    pub fn parse(file: &[u8]) -> Result<Self, Error> {
        format::parse(file)
    }

    /// Refuses `model` unless the pack was written from it with one layer per
    /// MoE block of its layout, so a pack that predates a layout change, such
    /// as one holding an MTP block as a MoE layer, is rewritten.
    pub fn check(&self, model: &ModelLayout) -> Result<(), Error> {
        if self.fingerprint != model.fingerprint {
            return Err(Error::Fingerprint {
                pack: self.fingerprint,
                model: model.fingerprint,
            });
        }
        let blocks: Vec<u32> = self.layers.iter().map(|l| l.block).collect();
        let model_blocks: Vec<u32> = model.moe_layers.iter().map(|l| l.block).collect();
        if blocks != model_blocks {
            return Err(Error::Malformed(format!(
                "the pack holds MoE blocks {blocks:?}, the model {model_blocks:?}"
            )));
        }
        Ok(())
    }
}

/// Why a pack could not be written, read or verified.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file could not be read or written.
    #[error("cannot access {path}")]
    Io {
        /// File that failed.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: io::Error,
    },
    /// The model could not be read.
    #[error(transparent)]
    Model(#[from] hotset_model::Error),
    /// The bytes are not a valid pack.
    #[error("malformed pack: {0}; rewrite it with `hotset pack`")]
    Malformed(String),
    /// The pack was written from a different model.
    #[error("the pack was written from model {pack}, this model is {model}")]
    Fingerprint {
        /// Fingerprint stored in the pack.
        pack: Fingerprint,
        /// Fingerprint of the model given.
        model: Fingerprint,
    },
    /// The model's tensor data does not cover an expert it declares.
    #[error(
        "block {block}, expert {expert}: the model's {part} slice lies outside its file; the model file is truncated or damaged"
    )]
    ModelData {
        /// MoE block index.
        block: u32,
        /// Expert id.
        expert: u32,
        /// Which projection.
        part: PartKind,
    },
    /// An expert's size is only an estimate, so its bytes cannot be located.
    #[error(
        "block {block}: the {part} tensor's type has no known block size, so its expert slices cannot be located"
    )]
    UnknownSize {
        /// MoE block index.
        block: u32,
        /// Which projection.
        part: PartKind,
    },
    /// The output path holds a file that is not a pack.
    #[error("{0} exists and is not a pack; refusing to replace it")]
    NotAPack(PathBuf),
    /// A block differs from the model's bytes.
    #[error("block {block}, expert {expert}: {reason}; rewrite the pack with `hotset pack`")]
    Mismatch {
        /// MoE block index.
        block: u32,
        /// Expert id.
        expert: u32,
        /// What differs.
        reason: String,
    },
    /// The alignment is not a power of two from 512 bytes to 1 GiB.
    #[error("alignment {0} is not a power of two from 512 bytes to 1 GiB")]
    Alignment(u32),
}

/// Maps the file at `path` read-only.
fn map_pack(path: &Path) -> Result<memmap2::Mmap, Error> {
    let file = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
    // SAFETY: the map is only read; packs are treated as immutable while in
    // use, like the model files they come from.
    unsafe { memmap2::Mmap::map(&file) }.map_err(|e| Error::io(path, e))
}

/// The model's bytes of `part` for `expert`.
fn source<'m>(
    maps: &'m [memmap2::Mmap],
    part: &hotset_model::ExpertPart,
    expert: u32,
    block: u32,
) -> Result<&'m [u8], Error> {
    let start = part.tensor_offset + u64::from(expert) * part.expert_stride;
    maps.get(usize::from(part.file))
        .and_then(|m| {
            let start = usize::try_from(start).ok()?;
            m.get(start..start.checked_add(usize::try_from(part.expert_stride).ok()?)?)
        })
        .ok_or(Error::ModelData {
            block,
            expert,
            part: part.kind,
        })
}

impl Error {
    fn io(path: &Path, source: io::Error) -> Self {
        Self::Io {
            path: path.to_owned(),
            source,
        }
    }
}
