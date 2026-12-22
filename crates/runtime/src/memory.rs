//! What a run needs in memory beside its expert slots.

use std::path::Path;

use hotset_hw::Region;
use hotset_model::ModelLayout;
use hotset_pack::Pack;

use crate::Error;

/// Memory an engine needs beside the expert slots, staging, dense weights
/// and KV cache: compute buffers and the OS. Plans that left less measured
/// several times slower, the dense weights evicted.
pub const ENGINE_HEADROOM: u64 = 1 << 30;

/// Tokens of context hotset-generate sizes its KV cache for by default.
pub const DEFAULT_CONTEXT: u64 = 4096;

/// Staging units [`crate::Runtime::open_model`] keeps per layer: the
/// model's widest top-k, so a decode step never commits or releases memory.
pub(crate) fn staging_units(model: &ModelLayout) -> usize {
    model
        .moe_layers
        .iter()
        .map(|l| l.top_k as usize)
        .max()
        .unwrap_or(0)
}

/// Bytes of the staging units [`crate::Runtime::open_model`] keeps for a
/// pack with the default alignment, padded as [`footprint`] counts them.
pub fn staging_bytes(model: &ModelLayout) -> u64 {
    let units = staging_units(model) as u64;
    model
        .moe_layers
        .iter()
        .map(|l| units * unit(l.expert_bytes(), DEFAULT_ALIGNMENT))
        .sum()
}

/// The largest expert budget, counted unpadded as plans count it, whose
/// slots fit in `spare` bytes once padded as [`footprint`] counts them, for a
/// pack with the default alignment.
pub fn slot_budget(model: &ModelLayout, spare: u64) -> u64 {
    // Each layer's slots grow by its unit / expert ratio; scaling by the
    // smallest inverse ratio bounds every mix of slots the planner picks.
    model
        .moe_layers
        .iter()
        .map(|l| {
            let e = l.expert_bytes();
            let fit = u128::from(spare) * u128::from(e) / u128::from(unit(e, DEFAULT_ALIGNMENT));
            u64::try_from(fit).expect("at most spare")
        })
        .min()
        .unwrap_or(spare)
}

const DEFAULT_ALIGNMENT: usize = hotset_pack::ALIGNMENT as usize;

/// Distance between the slots of experts of `expert_bytes`, padded to the
/// pack's `alignment`.
pub(crate) fn stride(expert_bytes: u64, alignment: usize) -> usize {
    usize::try_from(expert_bytes)
        .expect("an expert fits in memory")
        .next_multiple_of(alignment)
}

/// Bytes a slot or staging unit of an expert of `expert_bytes` commits:
/// [`Region::reserve`] rounds each stride up to whole pages.
fn unit(expert_bytes: u64, alignment: usize) -> u64 {
    Region::unit_bytes(stride(expert_bytes, alignment)) as u64
}

/// The pack at `path`, refused unless [`Pack::check`] accepts `model`.
pub(crate) fn open_pack(model: &ModelLayout, path: &Path) -> Result<Pack, Error> {
    let pack = Pack::open(path)?;
    pack.check(model).map_err(|e| match e {
        hotset_pack::Error::Fingerprint { .. } => Error::OtherModel(path.to_owned()),
        e => e.into(),
    })?;
    Ok(pack)
}

/// Refuses `slots` unless it holds one count per MoE layer of `pack`.
pub(crate) fn check_slots(pack: &Pack, slots: &[usize]) -> Result<(), Error> {
    if slots.len() == pack.layers.len() {
        return Ok(());
    }
    // A pack written before trailing MTP blocks were left out keeps the
    // model's fingerprint and one layer more than its plans.
    Err(Error::Setup(format!(
        "{} slot counts for a pack of {} MoE layers; rewrite the pack with `hotset pack` \
         if it predates the plan's hotset version",
        slots.len(),
        pack.layers.len()
    )))
}

/// Bytes [`crate::Runtime::open_model`] commits for `slots` slots per MoE
/// layer of the pack at `path`, without opening a runtime: the slots, and
/// the staging units decode adds once every layer has run.
pub fn footprint(model: &ModelLayout, path: &Path, slots: &[usize]) -> Result<(u64, u64), Error> {
    let pack = open_pack(model, path)?;
    check_slots(&pack, slots)?;
    let staging = staging_units(model);
    let alignment = pack.alignment as usize;
    Ok(pack
        .layers
        .iter()
        .zip(slots)
        .fold((0, 0), |(slot_bytes, staging_bytes), (layer, &n)| {
            let unit = unit(layer.expert_bytes(), alignment);
            let kept = staging.min(layer.experts.len()) as u64;
            (slot_bytes + n as u64 * unit, staging_bytes + kept * unit)
        }))
}

/// Memory a run needs beside its expert slots: `staging` bytes, `dense`
/// weights, a `kv` byte KV cache and [`ENGINE_HEADROOM`].
pub fn reserve(staging: u64, dense: u64, kv: u64) -> u64 {
    [staging, dense, kv, ENGINE_HEADROOM]
        .into_iter()
        .fold(0, u64::saturating_add)
}
