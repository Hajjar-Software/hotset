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

/// Bytes of staging [`crate::Runtime::open_model`] commits at most for a
/// pack with the default alignment, padded as [`footprint`] counts them.
pub fn staging_bytes(model: &ModelLayout) -> u64 {
    staged(
        model.moe_layers.iter().map(|l| {
            (
                unit(l.expert_bytes(), DEFAULT_ALIGNMENT),
                l.n_experts as usize,
            )
        }),
        staging_units(model),
    )
}

/// Staging bytes of layers of `(unit bytes, experts)`: `kept` units in each,
/// and the rest of the experts of the layer where they take the most. A
/// batch of several tokens, a prompt or a drafted run being verified,
/// stages up to every expert of a layer until the next request.
fn staged(layers: impl Iterator<Item = (u64, usize)>, kept: usize) -> u64 {
    let (kept_bytes, batch) = layers.fold((0, 0), |(sum, batch), (unit, experts)| {
        let kept = kept.min(experts) as u64;
        let rest = (experts as u64 - kept) * unit;
        (sum + kept * unit, u64::max(batch, rest))
    });
    kept_bytes + batch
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

/// The pack at `path`, refused when it was written for another model.
pub(crate) fn open_pack(model: &ModelLayout, path: &Path) -> Result<Pack, Error> {
    let pack = Pack::open(path)?;
    if pack.fingerprint != model.fingerprint {
        return Err(Error::OtherModel(path.to_owned()));
    }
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
/// at most the staging units decode keeps once every layer has run and
/// the rest of one layer's experts, which a batch of several tokens stages.
pub fn footprint(model: &ModelLayout, path: &Path, slots: &[usize]) -> Result<(u64, u64), Error> {
    let pack = open_pack(model, path)?;
    check_slots(&pack, slots)?;
    let alignment = pack.alignment as usize;
    let units = || {
        pack.layers
            .iter()
            .map(|l| unit(l.expert_bytes(), alignment))
    };
    let slot_bytes = units().zip(slots).map(|(unit, &n)| n as u64 * unit).sum();
    let experts = pack.layers.iter().map(|l| l.experts.len());
    Ok((
        slot_bytes,
        staged(units().zip(experts), staging_units(model)),
    ))
}

/// Memory a run needs beside its expert slots: `staging` bytes, `dense`
/// weights, a `kv` byte KV cache and [`ENGINE_HEADROOM`].
pub fn reserve(staging: u64, dense: u64, kv: u64) -> u64 {
    [staging, dense, kv, ENGINE_HEADROOM]
        .into_iter()
        .fold(0, u64::saturating_add)
}
