use std::path::{Path, PathBuf};

use anyhow::{Context as _, anyhow, bail};
use hotset_model::ModelLayout;
use hotset_runtime::{reserve, slot_budget, staging_bytes};
use hotset_sim::Semantics;
use hotset_trace::{Meta, Phase, Provenance, Sequence, Tokens, Trace, hst};
use serde::Serialize;

use crate::inspect::bytes;
use crate::plan::{self, PlannerArg};
use crate::{hw, pack, trace};

pub struct Args<'a> {
    pub model: &'a Path,
    pub trace: Option<&'a Path>,
    pub every: u32,
    pub dir: &'a Path,
    pub budget: Option<u64>,
    pub memory: Option<u64>,
    pub context: u64,
}

/// What `auto` decided, written to `auto.json` in its directory for tools
/// that start the commands: each command is its program and arguments.
#[derive(Serialize)]
struct Outcome<'a> {
    run: &'a [String],
    serve: &'a [String],
    /// The plan, absent when the model fits without one.
    plan: Option<&'a Path>,
    /// True when the plan was made for uniform routing, without a trace.
    uniform: bool,
    /// Decode speed the plan predicts on the held-out sequences.
    predicted_tokens_per_second: Option<f64>,
}

/// Probes, plans and packs for `model` in `dir`, reusing a profile and a
/// pack already there, and prints the commands that run and serve the plan.
pub fn run(args: &Args<'_>) -> anyhow::Result<()> {
    let dir = args.dir;
    // The last run's commands name plans this run replaces; a failed run
    // must not leave them behind for tools that read auto.json.
    let file = dir.join("auto.json");
    if file.exists() {
        std::fs::remove_file(&file).with_context(|| format!("removing {}", file.display()))?;
    }
    let layout = ModelLayout::open(args.model)
        .with_context(|| format!("reading {}", args.model.display()))?;
    // Before the probe and before the split overwrites the last run's files.
    let recorded = match args.trace {
        Some(path) => {
            let trace = hst::read(path)?;
            trace
                .check_model(&layout)
                .map_err(|e| anyhow!("{}: {e}", path.display()))?;
            Some((trace, path.to_path_buf()))
        }
        None => None,
    };
    // The printed command drafts with the MTP blocks, so they stay resident.
    let mtp = !layout.mtp_blocks.is_empty();
    if mtp {
        println!("model has MTP blocks; keeping them resident to draft with");
    }
    let recurrent = layout.state_bytes.is_some();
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
            let needed = reserve(0, model, kv.saturating_add(server_states(&layout)));
            if needed <= usable {
                println!(
                    "{} of weights fit in {} of usable memory; no plan needed",
                    bytes(model),
                    bytes(usable)
                );
                let outcome = Outcome {
                    run: &run_command(args, mtp),
                    serve: &serve_command(args, mtp, recurrent, usable - needed),
                    plan: None,
                    uniform: false,
                    predicted_tokens_per_second: None,
                };
                std::fs::create_dir_all(dir)
                    .with_context(|| format!("creating {}", dir.display()))?;
                return report(dir, &outcome);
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
    let uniform = recorded.is_none();
    let (recorded, path) = match recorded {
        Some(r) => r,
        None => {
            let path = dir.join("uniform.hst");
            let trace = uniform_trace(&layout);
            hst::write(&path, &trace)?;
            println!(
                "no --trace: planning for uniform routing; a trace of your prompts plans better"
            );
            (trace, path)
        }
    };
    trace::split_read(&recorded, &path, args.every, &train, &holdout)?;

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
    if hotset_pack::Pack::open(&pack).is_ok_and(|p| p.check(&layout).is_ok()) {
        println!("using {}", pack.display());
    } else {
        pack::write(args.model, &pack, hotset_pack::ALIGNMENT, true)?;
    }
    let placement = [
        "--pack".into(),
        pack.display().to_string(),
        "--plan".into(),
        plan.display().to_string(),
        "--hw".into(),
        hw.display().to_string(),
    ];
    let fitness = hotset_plan::Plan::read(&plan)?.fitness;
    let mut run = run_command(args, mtp);
    run.extend_from_slice(&placement);
    // The budget took what memory there was.
    let mut serve = serve_command(args, mtp, recurrent, 0);
    serve.extend_from_slice(&placement);
    report(
        dir,
        &Outcome {
            run: &run,
            serve: &serve,
            plan: Some(&plan),
            uniform,
            predicted_tokens_per_second: Some(
                fitness.holdout.unwrap_or(fitness.train).tokens_per_second,
            ),
        },
    )
}

/// Prints the commands of `outcome` and writes it to `auto.json` in `dir`.
fn report(dir: &Path, outcome: &Outcome<'_>) -> anyhow::Result<()> {
    println!("run: {}", line(outcome.run));
    println!("serve: {}", line(outcome.serve));
    let file = dir.join("auto.json");
    let tmp = dir.join("auto.json.tmp");
    let json = serde_json::to_string_pretty(outcome)?;
    // Through a rename, so a reader polling the file never sees half of it.
    std::fs::write(&tmp, json + "\n").with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, &file).with_context(|| format!("writing {}", file.display()))
}

/// `command` as one shell line, arguments with spaces quoted.
fn line(command: &[String]) -> String {
    let words: Vec<String> = command
        .iter()
        .map(|a| {
            if a.contains(' ') {
                format!("\"{a}\"")
            } else {
                a.clone()
            }
        })
        .collect();
    words.join(" ")
}

/// Sequences and decode tokens of the trace `auto` plans on without one.
const UNIFORM_SEQUENCES: u32 = 10;
const UNIFORM_TOKENS: u32 = 128;

/// Decode tokens that each select `top_k` distinct experts of every MoE
/// layer of `layout` at random, the same for every run: with no reuse to
/// learn from, the plan spreads the budget over the layers as a cache.
fn uniform_trace(layout: &ModelLayout) -> Trace {
    let mut meta = Meta::for_model(
        layout,
        Provenance::Runtime,
        "hotset auto: uniform routing, no trace given".into(),
    );
    meta.sequences = vec![Sequence::default(); UNIFORM_SEQUENCES as usize];
    let mut tokens = Tokens::new(layout.moe_layers.len());
    // xorshift64: deterministic, and the plan needs no better randomness.
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = |n: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // n is at most 65536, so the value fits u16 after the modulo.
        u16::try_from(state % u64::from(n)).unwrap_or(0)
    };
    let mut ubatch = 0;
    for seq in 0..UNIFORM_SEQUENCES {
        for pos in 0..UNIFORM_TOKENS {
            let experts: Vec<Vec<u16>> = layout
                .moe_layers
                .iter()
                .map(|l| {
                    let mut ids = Vec::with_capacity(l.top_k as usize);
                    while ids.len() < l.top_k as usize {
                        let id = next(l.n_experts);
                        if !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                    ids
                })
                .collect();
            tokens.push(
                seq,
                pos,
                Phase::Decode,
                ubatch,
                experts.iter().map(Vec::as_slice),
            );
            ubatch += 1;
        }
    }
    Trace { meta, tokens }
}

/// The `hotset-speculate` command that runs `args.model` once, without
/// hotset's options.
fn run_command(args: &Args<'_>, mtp: bool) -> Vec<String> {
    let mut command = vec!["hotset-speculate".to_owned()];
    command.extend(model_options(args));
    command.extend(["-p", "Your prompt", "--temp", "0"].map(String::from));
    command.extend(draft_options(mtp).split(' ').map(String::from));
    command
}

/// Context checkpoints the printed server keeps of a model with recurrent
/// state, which it cannot roll back: a prompt that differs from the last
/// one near its end, as a coding tool's next turn does, resumes from the
/// newest checkpoint before the difference. llama-server keeps 32 per slot
/// in 4 slots by default, up to 8 GiB for Qwen4-35B-A3B outside any budget.
const CHECKPOINTS: u64 = 4;

/// The `hotset-server` command that serves `args.model`, without hotset's
/// options; its prompt cache defaults to 8 GiB of RAM outside any budget,
/// so it gets the `cache` spare bytes. A model with `recurrent` state gets
/// one slot with [`CHECKPOINTS`] checkpoints.
fn serve_command(args: &Args<'_>, mtp: bool, recurrent: bool, cache: u64) -> Vec<String> {
    let mut command = vec!["hotset-server".to_owned()];
    command.extend(model_options(args));
    if recurrent {
        command.extend([
            "-np".into(),
            "1".into(),
            "--ctx-checkpoints".into(),
            CHECKPOINTS.to_string(),
        ]);
    }
    command.extend(draft_options(mtp).split(' ').map(String::from));
    command.extend(["--cache-ram".into(), (cache >> 20).to_string()]);
    command
}

fn model_options(args: &Args<'_>) -> [String; 6] {
    [
        "-m".into(),
        args.model.display().to_string(),
        "-c".into(),
        args.context.to_string(),
        "-t".into(),
        crate::ggml_threads().to_string(),
    ]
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

/// Bytes of the recurrent states the printed server keeps: one live, one
/// for drafting and its [`CHECKPOINTS`].
fn server_states(layout: &ModelLayout) -> u64 {
    layout
        .state_bytes
        .unwrap_or(0)
        .saturating_mul(CHECKPOINTS + 2)
}

/// The largest expert budget that leaves `dense` bytes of resident weights,
/// the runtime's staging, `kv` bytes of KV cache for `context` tokens, the
/// server's recurrent states and [`hotset_runtime::ENGINE_HEADROOM`] of
/// `usable` bytes.
fn budget(
    layout: &ModelLayout,
    dense: u64,
    kv: u64,
    context: u64,
    usable: u64,
    given: bool,
) -> anyhow::Result<u64> {
    let staging = staging_bytes(layout);
    let states = server_states(layout);
    let spare = usable.saturating_sub(reserve(staging, dense, kv.saturating_add(states)));
    if spare == 0 {
        let states = if states > 0 {
            format!(" and {} of recurrent states", bytes(states))
        } else {
            String::new()
        };
        bail!(
            "{} of memory leaves nothing for experts beside {} of dense weights, {} of staging and {} of KV cache for {context} tokens{states}; pass {}",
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
            trace: None,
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
        let run = line(&run_command(&args, true));
        assert!(
            run.starts_with("hotset-speculate -m m.gguf -c 4096 "),
            "{run}"
        );
        assert!(
            run.ends_with(
                "-p \"Your prompt\" --temp 0 --fit-target 256 --spec-type ngram-mod,draft-mtp --spec-draft-n-max 1"
            ),
            "{run}"
        );
        let plain = line(&run_command(&args, false));
        assert!(
            plain.ends_with("--temp 0 --fit-target 256 --spec-type ngram-mod"),
            "{plain}"
        );
    }

    #[test]
    fn serve_command_drafts_with_ngrams_and_gives_the_cache_whole_mib() {
        let args = model_args();
        let serve = line(&serve_command(&args, false, false, 3 << 20));
        assert_eq!(
            serve,
            format!(
                "hotset-server -m m.gguf -c 4096 -t {} --fit-target 256 --spec-type ngram-mod --cache-ram 3",
                crate::ggml_threads()
            )
        );
    }

    #[test]
    fn serve_command_bounds_the_checkpoints_of_recurrent_models_to_one_slot() {
        let serve = line(&serve_command(&model_args(), true, true, 0));
        assert!(
            serve.contains(" -np 1 --ctx-checkpoints 4 --fit-target 256 "),
            "{serve}"
        );
        assert!(serve.ends_with(" --cache-ram 0"), "{serve}");
    }
}
