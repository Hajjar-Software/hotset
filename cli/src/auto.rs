use std::path::{Path, PathBuf};

use anyhow::{Context as _, anyhow, bail};
use hotset_model::ModelLayout;
use hotset_runtime::{reserve, slot_budget, staging_bytes};
use hotset_sim::Semantics;

use crate::inspect::bytes;
use crate::plan::{self, PlannerArg};
use crate::{hw, pack, trace};

pub struct Args<'a> {
    pub model: &'a Path,
    pub trace: &'a Path,
    pub every: u32,
    pub dir: &'a Path,
    pub budget: Option<u64>,
    pub memory: Option<u64>,
    pub context: u64,
}

/// Probes, plans and packs for `model` in `dir`, reusing a profile and a
/// pack already there, and prints the commands that run and serve the plan.
pub fn run(args: &Args<'_>) -> anyhow::Result<()> {
    let dir = args.dir;
    let layout = ModelLayout::open(args.model)
        .with_context(|| format!("reading {}", args.model.display()))?;
    // Before the probe and before the split overwrites the last run's files.
    let recorded = hotset_trace::hst::read(args.trace)?;
    recorded
        .check_model(&layout)
        .map_err(|e| anyhow!("{}: {e}", args.trace.display()))?;
    // The printed command drafts with the MTP blocks, so they stay resident.
    let mtp = !layout.mtp_blocks.is_empty();
    if mtp {
        println!("model has MTP blocks; keeping them resident to draft with");
    }
    let dense = layout.resident_bytes(mtp);
    let budget = match args.budget {
        Some(b) => b,
        None => {
            let usable = match args.memory {
                Some(m) => m,
                None => hotset_hw::usable_memory()?,
            };
            let model = dense.saturating_add(layout.expert_bytes());
            let kv = layout.kv_bytes(args.context);
            if layout.kv_bytes_per_token.is_none() {
                println!("KV cache size unknown from the model's metadata; reserving none");
            }
            // Pinned slots are anonymous memory the kernel cannot reclaim, so
            // a model that fits runs no slower without a plan, which needs no
            // staging: all-expert plans measured slower than stock llama.cpp
            // near the limit. The whole model takes the place of the dense
            // weights: without a plan every expert stays mapped.
            let needed = reserve(0, model, kv);
            if needed <= usable {
                println!(
                    "{} of weights fit in {} of usable memory; no plan needed",
                    bytes(model),
                    bytes(usable)
                );
                println!("run: {}", run_command(args, mtp));
                println!("serve: {}", serve_command(args, mtp, usable - needed));
                return Ok(());
            }
            budget(
                &layout,
                dense,
                kv,
                args.context,
                usable,
                args.memory.is_some(),
            )?
        }
    };
    println!("expert budget {}", bytes(budget));
    let plans = dir.join("plans");
    std::fs::create_dir_all(&plans).with_context(|| format!("creating {}", dir.display()))?;

    let hw = dir.join("hw.toml");
    if hw.exists() {
        println!("using {}", hw.display());
    } else {
        hw::probe(dir, &hw, 1 << 30)?;
    }
    let (train, holdout) = (dir.join("train.hst"), dir.join("holdout.hst"));
    trace::split_read(&recorded, args.trace, args.every, &train, &holdout)?;

    let (gen0, gen1) = (plans.join("gen0.json"), plans.join("gen1.json"));
    // A gen1 left from an earlier run would outlive a plan it no longer
    // descends from.
    if gen1.exists() {
        std::fs::remove_file(&gen1).with_context(|| format!("removing {}", gen1.display()))?;
    }
    plan::plan(&plan::Args {
        model: args.model,
        hw: &hw,
        train: &train,
        holdout: Some(&holdout),
        budget,
        planner: PlannerArg::Greedy,
        fast: None,
        slow: None,
        semantics: Semantics::Fetch,
        out: &gen0,
        json: false,
    })?;
    plan::evolve(&plan::EvolveArgs {
        model: args.model,
        hw: &hw,
        parent: &gen0,
        train: &train,
        holdout: &holdout,
        generations: 40,
        seed: 0,
        out: &gen1,
        json: false,
    })?;
    let plan = if gen1.exists() { gen1 } else { gen0 };

    let pack = pack_path(args.model, dir);
    // A pack of another model under the same file name would fail at open,
    // and one written before 0.4.0 packs a model's MTP block as a MoE layer.
    if hotset_pack::Pack::open(&pack).is_ok_and(|p| {
        p.fingerprint == layout.fingerprint && p.layers.len() == layout.moe_layers.len()
    }) {
        println!("using {}", pack.display());
    } else {
        pack::write(args.model, &pack, hotset_pack::ALIGNMENT, true)?;
    }
    let placement = format!(
        "--pack {} --plan {} --hw {}",
        pack.display(),
        plan.display(),
        hw.display()
    );
    println!("run: {} {placement}", run_command(args, mtp));
    // The budget took what memory there was.
    println!("serve: {} {placement}", serve_command(args, mtp, 0));
    Ok(())
}

/// The `hotset-speculate` command that runs `args.model` once, without
/// hotset's options.
fn run_command(args: &Args<'_>, mtp: bool) -> String {
    format!(
        "hotset-speculate {} -p \"Your prompt\" --temp 0 {}",
        model_options(args),
        draft_options(mtp)
    )
}

/// The `hotset-server` command that serves `args.model`, without hotset's
/// options; its prompt cache defaults to 8 GiB of RAM outside any budget,
/// so it gets the `cache` spare bytes.
fn serve_command(args: &Args<'_>, mtp: bool, cache: u64) -> String {
    format!(
        "hotset-server {} {} --cache-ram {}",
        model_options(args),
        draft_options(mtp),
        cache >> 20
    )
}

fn model_options(args: &Args<'_>) -> String {
    format!(
        "-m {} -c {} -t {}",
        args.model.display(),
        args.context,
        crate::ggml_threads()
    )
}

/// Drafts with n-grams of the context, and with the MTP blocks when `mtp`:
/// decode is bound by memory bandwidth, and verifying a draft reads the
/// weights once for several tokens. llama.cpp's `--fit` puts the dense
/// layers on a GPU, if there is one; its default margin of 1 GiB left a
/// 4 GiB GPU 15 of 41 layers short, at half the speed of all of them.
fn draft_options(mtp: bool) -> &'static str {
    if mtp {
        "--fit-target 256 --spec-type ngram-mod,draft-mtp --spec-draft-n-max 1"
    } else {
        "--fit-target 256 --spec-type ngram-mod"
    }
}

/// The largest expert budget that leaves `dense` bytes of resident weights,
/// the runtime's staging, `kv` bytes of KV cache for `context` tokens and
/// [`hotset_runtime::ENGINE_HEADROOM`] of `usable` bytes.
fn budget(
    layout: &ModelLayout,
    dense: u64,
    kv: u64,
    context: u64,
    usable: u64,
    given: bool,
) -> anyhow::Result<u64> {
    let staging = staging_bytes(layout);
    let spare = usable.saturating_sub(reserve(staging, dense, kv));
    if spare == 0 {
        bail!(
            "{} of memory leaves nothing for experts beside {} of dense weights, {} of staging and {} of KV cache for {context} tokens; pass {}",
            bytes(usable),
            bytes(dense),
            bytes(staging),
            bytes(kv),
            if given {
                "--budget, a smaller --context or a larger --memory"
            } else {
                "--budget or a smaller --context"
            }
        );
    }
    // The planner counts experts unpadded; the runtime pads each slot.
    Ok(slot_budget(layout, spare))
}

fn pack_path(model: &Path, dir: &Path) -> PathBuf {
    let stem = model.file_stem().unwrap_or_default().to_string_lossy();
    dir.join(format!("{stem}.hspack"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_args() -> Args<'static> {
        let path = Path::new("m.gguf");
        Args {
            model: path,
            trace: path,
            every: 5,
            dir: path,
            budget: None,
            memory: None,
            context: 4096,
        }
    }

    #[test]
    fn run_command_drafts_with_ngrams_and_with_mtp_blocks_when_present() {
        let args = model_args();
        let line = run_command(&args, true);
        assert!(
            line.starts_with("hotset-speculate -m m.gguf -c 4096 "),
            "{line}"
        );
        assert!(
            line.ends_with(
                "--temp 0 --fit-target 256 --spec-type ngram-mod,draft-mtp --spec-draft-n-max 1"
            ),
            "{line}"
        );
        let plain = run_command(&args, false);
        assert!(
            plain.ends_with("--temp 0 --fit-target 256 --spec-type ngram-mod"),
            "{plain}"
        );
    }

    #[test]
    fn serve_command_drafts_with_ngrams_and_gives_the_cache_whole_mib() {
        let args = model_args();
        let serve = serve_command(&args, false, 3 << 20);
        assert_eq!(
            serve,
            format!(
                "hotset-server -m m.gguf -c 4096 -t {} --fit-target 256 --spec-type ngram-mod --cache-ram 3",
                crate::ggml_threads()
            )
        );
    }
}
