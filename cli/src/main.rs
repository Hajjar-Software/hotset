//! The `hotset` command-line tool.

mod auto;
#[cfg(feature = "capture")]
mod capture;
mod hw;
mod inspect;
mod pack;
mod plan;
mod runtime;
mod sim;
mod trace;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

/// Profile-guided expert placement for MoE inference.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Probe the drive, plan an expert cache for the memory this machine
    /// can spare and write the pack, all into one directory.
    Auto {
        /// GGUF model; for split models, the `*-00001-of-*.gguf` file.
        #[arg(long)]
        model: PathBuf,
        /// `.hst` routing trace of prompts like yours; without one, the
        /// plan assumes uniform routing, which a trace of real prompts beats.
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Hold out every n-th sequence of each domain to check the plan.
        #[arg(long, default_value_t = 5)]
        every: u32,
        /// Directory on the drive that will hold the pack; a `hw.toml` or
        /// pack already there is reused.
        #[arg(long)]
        dir: PathBuf,
        /// Expert budget, e.g. `4G`. By default none if the model fits in
        /// `--memory` beside the KV cache of `--context` tokens, the
        /// recurrent states of hybrid models and 1 GiB to spare (it runs as
        /// fast without a plan), else `--memory` less the dense weights with
        /// any MTP blocks, staging, that cache, those states and 1 GiB.
        #[arg(long, value_parser = sim::parse_bytes)]
        budget: Option<u64>,
        /// Memory the model will run in, e.g. a container limit of `6G`;
        /// by default the memory usable now on this machine.
        #[arg(long, value_parser = sim::parse_bytes, conflicts_with = "budget")]
        memory: Option<u64>,
        /// Tokens of context the model will run with; the printed command
        /// passes it as `-c`.
        // hotset-generate rejects `-c 0`: no prompt fits an empty context.
        #[arg(long, default_value_t = hotset_runtime::DEFAULT_CONTEXT,
              value_parser = clap::value_parser!(u64).range(1..))]
        context: u64,
    },
    /// Show the expert layout, sizes and size classes of a GGUF model.
    Inspect {
        /// GGUF file; for split models, the `*-00001-of-*.gguf` file.
        model: PathBuf,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
        /// Also hash every byte of the model, not only header and metadata.
        #[arg(long)]
        full_hash: bool,
    },
    /// Convert a routing trace recorded by another tool into `.hst`.
    Import {
        /// Format of the inputs.
        #[arg(long, value_enum)]
        from: trace::Source,
        /// Input files or directory.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// GGUF model the trace was recorded on.
        #[arg(long)]
        model: PathBuf,
        /// Token corpus JSONL of a moe-speed-of-light trace.
        #[arg(long)]
        tokens: Option<PathBuf>,
        /// Output `.hst` file.
        #[arg(long)]
        out: PathBuf,
    },
    /// Report expert reuse, concentration and entropy per layer of a trace.
    Analyze {
        /// `.hst` trace.
        trace: PathBuf,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Hold out every n-th sequence of each domain for evaluation.
    Split {
        /// `.hst` trace.
        trace: PathBuf,
        /// Hold out every n-th sequence of each domain.
        #[arg(long, default_value_t = 5)]
        every: u32,
        /// Output `.hst` file for the remaining sequences.
        #[arg(long)]
        train: PathBuf,
        /// Output `.hst` file for the held-out sequences.
        #[arg(long)]
        holdout: PathBuf,
    },
    /// Join traces of one model, each input's sequences kept apart.
    Merge {
        /// `.hst` traces, in the order their sequences are numbered.
        #[arg(required = true)]
        traces: Vec<PathBuf>,
        /// Output `.hst` file.
        #[arg(long)]
        out: PathBuf,
    },
    /// Replay a trace's decode steps against cache policies and Belady MIN.
    Simulate {
        /// `.hst` trace to replay.
        trace: PathBuf,
        /// GGUF model the trace was recorded on.
        #[arg(long)]
        model: PathBuf,
        /// Fast-tier bytes for experts, e.g. `8G`; suffixes are binary.
        #[arg(long, value_parser = sim::parse_bytes)]
        budget: u64,
        /// How the budget is divided between layers.
        #[arg(long, value_enum, default_value = "layer")]
        scope: sim::ScopeArg,
        /// What happens to a miss.
        #[arg(long, value_enum, default_value = "fetch")]
        semantics: sim::SemanticsArg,
        /// `.hst` trace to choose static pins from; the replayed trace if
        /// omitted, which overstates static.
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Half-life of decayed LFU in decode micro-batches.
        #[arg(long, default_value_t = 16.0)]
        half_life: f64,
        /// Under bypass, decayed LFU admits a miss only if its decayed count
        /// is at least this many times the victim's; 0 admits every miss.
        #[arg(long, default_value_t = 0.0)]
        admit: f64,
        /// Time reads of each layer's misses ahead, while the layer before
        /// computes, with this share of them predicted right (0 to 1).
        #[arg(long, requires = "hw")]
        prefetch: Option<f64>,
        /// Hardware profile from `hotset probe`; adds predicted tok/s and the
        /// speed-of-light bound.
        #[arg(long)]
        hw: Option<PathBuf>,
        /// Tier that holds the dense weights and the expert budget; the
        /// profile's first tier if omitted.
        #[arg(long, requires = "hw")]
        fast: Option<String>,
        /// Tier that holds every expert; the profile's second tier if omitted.
        #[arg(long, requires = "hw")]
        slow: Option<String>,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Choose experts to pin in the fast tier from a training trace and
    /// predict the speed on a holdout trace.
    Plan {
        /// GGUF model the traces were recorded on.
        #[arg(long)]
        model: PathBuf,
        /// Hardware profile from `hotset probe`; to plan for a GPU, add a
        /// `gpu` tier by hand.
        #[arg(long)]
        hw: PathBuf,
        /// `.hst` trace to choose the pins from.
        #[arg(long)]
        train: PathBuf,
        /// `.hst` trace to check the plan on.
        #[arg(long)]
        holdout: Option<PathBuf>,
        /// Fast-tier bytes for experts, e.g. `2G`; suffixes are binary.
        #[arg(long, value_parser = sim::parse_bytes)]
        budget: u64,
        /// How experts are chosen.
        #[arg(long, value_enum, default_value = "greedy")]
        planner: plan::PlannerArg,
        /// Tier for the dense weights and the pins; the profile's first if
        /// omitted.
        #[arg(long)]
        fast: Option<String>,
        /// Tier for every other expert; the profile's second if omitted.
        #[arg(long)]
        slow: Option<String>,
        /// How unpinned experts are served: fetch for hotset-generate and
        /// hotset's runtime, bypass for stock llama.cpp with experts split
        /// between GPU and CPU.
        #[arg(long, value_enum, default_value = "fetch")]
        semantics: sim::SemanticsArg,
        /// Output plan file.
        #[arg(long)]
        out: PathBuf,
        /// Print the plan as JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Evolve a per-layer expert cache from a parent plan; the child
    /// replaces the parent only if it is faster on the holdout trace by more
    /// than the calibration band.
    Evolve {
        /// GGUF model the traces were recorded on.
        #[arg(long)]
        model: PathBuf,
        /// Hardware profile the parent was planned with.
        #[arg(long)]
        hw: PathBuf,
        /// Plan to start from; its budget and tiers carry over.
        #[arg(long)]
        parent: PathBuf,
        /// `.hst` trace the fitness is measured on.
        #[arg(long)]
        train: PathBuf,
        /// `.hst` trace that decides promotion.
        #[arg(long)]
        holdout: PathBuf,
        /// Generations of 32 children each.
        #[arg(long, default_value_t = 40)]
        generations: u32,
        /// Seed of the mutations; the same seed gives the same child.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Child plan file, written only on promotion.
        #[arg(long)]
        out: PathBuf,
        /// Print the outcome as JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// List the plans in a directory by generation with their parents.
    Lineage {
        /// Directory of plan files.
        dir: PathBuf,
    },
    /// Turn a plan into an engine's arguments or a list of pins.
    Export {
        /// Plan file from `hotset plan`.
        plan: PathBuf,
        /// GGUF model the plan was made for.
        #[arg(long)]
        model: PathBuf,
        /// What to write.
        #[arg(long, value_enum)]
        target: plan::Target,
    },
    /// Write every routed expert of a model into a pack file, one aligned
    /// block per expert.
    Pack {
        /// GGUF model; for split models, the `*-00001-of-*.gguf` file.
        #[arg(long)]
        model: PathBuf,
        /// Output pack file, e.g. `model.hspack`.
        #[arg(long)]
        out: PathBuf,
        /// Block alignment in bytes; a power of two from 512 bytes to 1 GiB.
        #[arg(long, default_value_t = hotset_pack::ALIGNMENT)]
        alignment: u32,
        /// Re-read every block afterwards and compare it with the model.
        #[arg(long)]
        verify: bool,
    },
    /// Compare every block of a pack byte for byte with its model.
    VerifyPack {
        /// GGUF model the pack was written from.
        #[arg(long)]
        model: PathBuf,
        /// Pack file.
        #[arg(long)]
        pack: PathBuf,
    },
    /// Drive the runtime with a trace against a pack on the real disk and
    /// compare its read time with the simulator's prediction.
    ReplayIo {
        /// GGUF model the pack and the trace belong to.
        #[arg(long)]
        model: PathBuf,
        /// Pack file from `hotset pack`.
        #[arg(long)]
        pack: PathBuf,
        /// Plan whose pins or cache the runtime follows.
        #[arg(long)]
        plan: PathBuf,
        /// `.hst` trace to replay.
        #[arg(long)]
        trace: PathBuf,
        /// Hardware profile from `hotset probe`, for the prediction.
        #[arg(long)]
        hw: PathBuf,
        /// Tier the runtime's slots live in.
        #[arg(long, default_value = "ram")]
        fast: String,
        /// Tier the pack lives on.
        #[arg(long, default_value = "ssd")]
        slow: String,
        /// I/O backend: threads, `io_uring`, overlapped, or auto for the one
        /// with the shortest predicted read time on the profile's curves.
        #[arg(long, default_value = "auto")]
        backend: String,
        /// Most reads in flight at once: threads or queue entries.
        #[arg(long, default_value_t = hotset_runtime::Config::default().depth)]
        depth: usize,
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
    },
    /// Measure RAM and the SSD holding a directory and write a hardware profile.
    Probe {
        /// Directory on the SSD to measure; a temporary file is written there.
        #[arg(long)]
        dir: PathBuf,
        /// Output TOML profile.
        #[arg(long)]
        out: PathBuf,
        /// Size of the temporary file, e.g. `1G`.
        #[arg(long, value_parser = sim::parse_bytes, default_value = "1G")]
        file_size: u64,
    },
    /// Record a real run's speed in a hardware profile; `simulate --hw`
    /// then reports the measured-over-predicted band.
    Calibrate {
        /// TOML profile to update.
        hw: PathBuf,
        /// Decode tok/s `simulate --hw` predicted for the run.
        #[arg(long, value_parser = hw::parse_tps)]
        predicted: f64,
        /// Decode tok/s the engine measured.
        #[arg(long, value_parser = hw::parse_tps)]
        measured: f64,
        /// What was run: engine, version, command line, model.
        #[arg(long)]
        note: String,
    },
    /// Set a tier's compute speed from a run that kept the whole model in
    /// memory: bytes per decode token times the measured tok/s. Drops the
    /// runs `calibrate` recorded against the old speed.
    CalibrateCompute {
        /// TOML profile to update.
        hw: PathBuf,
        /// Model of the run.
        #[arg(long)]
        model: PathBuf,
        /// Decode tok/s the engine measured.
        #[arg(long, value_parser = hw::parse_tps)]
        measured: f64,
        /// Tier the run computed on; the profile's first tier by default.
        #[arg(long)]
        tier: Option<String>,
    },
    /// Record a routing trace by running prompts through llama.cpp.
    #[cfg(feature = "capture")]
    Capture(capture::Args),
    /// Stands in for `capture` so that its users learn how to get it.
    #[cfg(not(feature = "capture"))]
    #[command(hide = true, disable_help_flag = true)]
    Capture {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Write a `.hst` trace as plain JSONL.
    ExportJsonl {
        /// `.hst` trace.
        trace: PathBuf,
        /// Output file; standard output if omitted.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    // Rust ignores SIGPIPE, so `hotset analyze t.hst | head` panicked in
    // println!; end quietly like other Unix tools instead.
    #[cfg(unix)]
    // SAFETY: runs before any thread starts; SIG_DFL is a valid handler.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let result = match Cli::parse().command {
        Command::Auto {
            model,
            trace,
            every,
            dir,
            budget,
            memory,
            context,
        } => auto::run(&auto::Args {
            model: &model,
            trace: trace.as_deref(),
            every,
            dir: &dir,
            budget,
            memory,
            context,
        }),
        Command::Inspect {
            model,
            json,
            full_hash,
        } => inspect::run(&model, json, full_hash),
        Command::Import {
            from,
            inputs,
            model,
            tokens,
            out,
        } => trace::import(from, &inputs, &model, tokens.as_deref(), &out),
        Command::Analyze { trace, json } => trace::analyze(&trace, json),
        Command::Split {
            trace,
            every,
            train,
            holdout,
        } => trace::split(&trace, every, &train, &holdout),
        Command::Merge { traces, out } => trace::merge(&traces, &out),
        Command::Simulate {
            trace,
            model,
            budget,
            scope,
            semantics,
            profile,
            half_life,
            admit,
            prefetch,
            hw,
            fast,
            slow,
            json,
        } => sim::run(&sim::Args {
            trace: &trace,
            model: &model,
            budget,
            scope,
            semantics,
            profile: profile.as_deref(),
            half_life,
            admit,
            prefetch,
            hw: hw.as_deref(),
            fast: fast.as_deref(),
            slow: slow.as_deref(),
            json,
        }),
        Command::Plan {
            model,
            hw,
            train,
            holdout,
            budget,
            planner,
            fast,
            slow,
            semantics,
            out,
            json,
        } => plan::plan(&plan::Args {
            model: &model,
            hw: &hw,
            train: &train,
            holdout: holdout.as_deref(),
            budget,
            planner,
            fast: fast.as_deref(),
            slow: slow.as_deref(),
            semantics: semantics.into(),
            out: &out,
            json,
        }),
        Command::Evolve {
            model,
            hw,
            parent,
            train,
            holdout,
            generations,
            seed,
            out,
            json,
        } => plan::evolve(&plan::EvolveArgs {
            model: &model,
            hw: &hw,
            parent: &parent,
            train: &train,
            holdout: &holdout,
            generations,
            seed,
            out: &out,
            json,
        }),
        Command::Lineage { dir } => plan::lineage(&dir),
        Command::Export {
            plan,
            model,
            target,
        } => plan::export(&plan, &model, target),
        Command::Pack {
            model,
            out,
            alignment,
            verify,
        } => pack::write(&model, &out, alignment, verify),
        Command::VerifyPack { model, pack } => pack::verify(&model, &pack),
        Command::ReplayIo {
            model,
            pack,
            plan,
            trace,
            hw,
            fast,
            slow,
            backend,
            depth,
            json,
        } => runtime::replay_io(&runtime::Args {
            model: &model,
            pack: &pack,
            plan: &plan,
            trace: &trace,
            hw: &hw,
            fast: &fast,
            slow: &slow,
            backend: &backend,
            depth,
            json,
        }),
        Command::Probe {
            dir,
            out,
            file_size,
        } => hw::probe(&dir, &out, file_size),
        Command::Calibrate {
            hw,
            predicted,
            measured,
            note,
        } => hw::calibrate(&hw, predicted, measured, note),
        Command::CalibrateCompute {
            hw,
            model,
            measured,
            tier,
        } => hw::compute(&hw, &model, tier.as_deref(), measured),
        Command::ExportJsonl { trace, out } => trace::export_jsonl(&trace, out.as_deref()),
        #[cfg(feature = "capture")]
        Command::Capture(args) => capture::run(args),
        #[cfg(not(feature = "capture"))]
        Command::Capture { .. } => Err(anyhow::anyhow!(
            "this hotset was built without the `capture` feature; build it with \
             `cargo install hotset --features capture` (needs CMake, a C++ compiler and libclang) \
             or import a trace recorded elsewhere with `hotset import`"
        )),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {}", message(&err));
            ExitCode::FAILURE
        }
    }
}

/// `err` and its causes, each cause left out when the text before it
/// already ends with it, as library errors print their source.
fn message(err: &anyhow::Error) -> String {
    let mut out = String::new();
    for cause in err.chain() {
        let text = cause.to_string();
        if out.is_empty() {
            out = text;
        } else if !out.ends_with(&text) {
            out = format!("{out}: {text}");
        }
    }
    out
}

/// Threads for ggml: one per physical core. Its spinning barriers stall when
/// threads outnumber free cores (32 threads on 16 SMT cores ran 17x slower),
/// and llama.cpp's own default of 4 leaves most cores idle.
// shortcut: assumes two-way SMT; pass the thread count by hand on machines without it.
fn ggml_threads() -> u32 {
    std::thread::available_parallelism()
        .map_or(1, |n| u32::try_from(n.get() / 2).unwrap_or(1).max(1))
}
