# hotset

[![CI](https://github.com/Hajjar-Software/hotset/actions/workflows/ci.yml/badge.svg)](https://github.com/Hajjar-Software/hotset/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/hotset.svg)](https://crates.io/crates/hotset)
[![PyPI](https://img.shields.io/pypi/v/hotset.svg)](https://pypi.org/project/hotset/)
[![docs](https://img.shields.io/badge/docs-book-blue.svg)](https://hajjar-software.github.io/hotset/)
[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Profile-guided expert placement for Mixture-of-Experts inference on machines
that cannot hold the whole model.

A MoE model reads only a few of its experts per token, and which ones
depends on what you ask it. hotset records how a model routes on your
prompts, measures your RAM and SSD, and plans which experts stay in memory
within a fixed byte budget. A runtime then serves the rest from an expert
pack on the SSD, inside llama.cpp, without changing what the model
computes.

**[Documentation](https://hajjar-software.github.io/hotset/)** ·
[Quick start](https://hajjar-software.github.io/hotset/quickstart.html) ·
[Benchmarks](https://hajjar-software.github.io/hotset/benchmarks.html) ·
[Python](https://hajjar-software.github.io/hotset/python.html) ·
[C API](https://hajjar-software.github.io/hotset/c-api.html)

## Results

Decode speed under a container memory limit on a 16-core desktop with a
consumer NVMe SSD, in a Linux container under Docker (cgroup v2, page cache
counted against the limit), llama.cpp `d8123504`, hotset development
builds from before 0.1.0 (details in
[Benchmarks](https://hajjar-software.github.io/hotset/benchmarks.html)),
`hotset-generate -t 16 -n 128`, 128 greedy tokens, the page cache dropped
before each run. Ranges are over repeated runs. Every run produced the same
tokens as stock llama.cpp without a limit.

| memory limit | Qwen3-30B-A3B Q4_K_M (18.6 GB), stock | hotset | gpt-oss-20b MXFP4 (12.1 GB), stock | hotset |
|---|---|---|---|---|
| 8 GB | 0.16 tok/s | 4.26–4.28 tok/s | 1.08 tok/s | 5.26–5.60 tok/s |
| 6 GB | 0.09 tok/s | 3.76–3.80 tok/s | 0.32 tok/s | 4.12–4.35 tok/s |
| 5 GB | 0.09 tok/s | 3.40–3.48 tok/s | 0.32 tok/s | 2.80–3.60 tok/s |

Under a limit, stock llama.cpp pages expert weights back in from the model
file on almost every token. hotset keeps a planned set of experts resident
and reads each miss with one direct read. The gpt-oss plans are evolved
per-layer caches, the Qwen plans greedy pins; evolving the Qwen plan for
6 GB raised its hit rate from 39 % to 60 % and decode to 3.84–4.47 tok/s.
With plans from `hotset auto`, DeepSeek-V2-Lite Q4_K_M (10.4 GB)
decoded at 3.68–4.03 tok/s under 6 GB (stock 0.27), OLMoE-1B-7B Q4_K_M
(4.2 GB) at 7.32–7.67 tok/s under 2 GB (stock 0.32) and Mixtral 8x7B
Q4_K_M (28.4 GB) at 0.68–0.72 tok/s under 16 GB (stock 0.17).

When the whole model fits in RAM, stock llama.cpp is faster (8.31 against
4.84–5.27 tok/s for Qwen natively on Windows without a limit), and hotset
only saves memory: 6.69 GB peak working set against 12.27 GB. Setup,
commands, versions and all measurements: [Benchmarks](https://hajjar-software.github.io/hotset/benchmarks.html).

## Install

```sh
cargo binstall hotset                    # command-line tool, prebuilt
cargo install hotset                     # or built from source
pip install hotset                       # simulator and planner from Python
```

Recording traces needs the `capture` feature, which builds llama.cpp from
source; running a plan needs `hotset-generate`, `hotset-speculate` or
`hotset-server`, built from
[`integrations/llama.cpp`](https://github.com/Hajjar-Software/hotset/tree/main/integrations/llama.cpp).
See [Installation](https://hajjar-software.github.io/hotset/installation.html).

## Quick start

```sh
# 1. Record how the model routes on prompts like yours, keep some for testing.
hotset capture --model model.gguf --prompts prompts.jsonl --out own.hst
hotset split own.hst --every 5 --train train.hst --holdout holdout.hst

# 2. Measure the drive that will hold the experts.
hotset probe --dir /mnt/nvme --out hw.toml

# 3. Plan a 2.5 GiB expert budget and evolve it into a per-layer cache.
hotset plan --model model.gguf --hw hw.toml --train train.hst \
    --holdout holdout.hst --budget 2560M --planner greedy \
    --fast ram --slow ssd --semantics fetch --out plans/gen0.json
hotset evolve --model model.gguf --hw hw.toml --parent plans/gen0.json \
    --train train.hst --holdout holdout.hst --out plans/gen1.json

# 4. Write the expert pack and generate.
hotset pack --model model.gguf --out /mnt/nvme/model.hspack --verify
hotset-generate -m model.gguf -p "Your prompt" -n 256 \
    --pack /mnt/nvme/model.hspack --plan plans/gen1.json --hw hw.toml
```

Each planning step prints the predicted hit rate and decode speed on the
held-out prompts, next to a baseline that spends the same budget on whole
blocks. Steps 2 to 4 also run as one command, `hotset auto --model
model.gguf --trace own.hst --dir /mnt/nvme/hotset`, which sizes the budget
from the memory available and prints a `hotset-speculate` command that
drafts tokens from n-grams of the context (and from the model's MTP block
when it has one) and a `hotset-server` command that serves the model over
llama.cpp's OpenAI-compatible HTTP API. The [quick
start](https://hajjar-software.github.io/hotset/quickstart.html) explains each
step and how to choose a budget.

## How it works

- **Traces.** `hotset capture` records the experts each MoE layer selects
  for every token; `hotset import` converts traces from moe-speed-of-light,
  moe-cache-lab and Megatron-Core. Traces are stored in a compressed `.hst`
  format tied to the model's fingerprint.
- **Hardware profile.** `hotset probe` measures RAM bandwidth and the SSD's
  direct-read throughput per request size, queue depth and I/O backend
  (thread pool, io_uring, overlapped I/O).
- **Simulation.** `hotset simulate` replays a trace against LRU, LFU,
  decayed LFU, static pins and Belady's MIN, and predicts decode speed and a
  speed-of-light bound from the profile.
- **Plans.** `hotset plan` pins the most used experts or whole blocks for a
  byte budget; `hotset evolve` searches per-layer slot counts and cache
  parameters, and keeps a child only if it is faster on held-out prompts.
  Plans for llama.cpp's `-ot` placement are exported with `hotset export`.
- **Runtime.** An expert pack stores each expert as one aligned block next
  to the unchanged GGUF file. The runtime, exposed through a C API, makes
  routed experts resident in planned slots; the llama.cpp integration uses
  it from the eval callback without patching llama.cpp, and can read the
  next block's predicted experts ahead.

[How it works](https://hajjar-software.github.io/hotset/how-it-works.html) has the
details.

## What it is not

- Not an inference engine. It plans placement and serves expert bytes; the
  engine computes.
- Not a quantizer, pruner or router. Routing and outputs stay those of the
  model.
- Not a win when the model fits in memory. See the results above.

## Project layout

| path | contents |
|---|---|
| [`cli`](https://github.com/Hajjar-Software/hotset/tree/main/cli) | the `hotset` command-line tool |
| [`crates/model`](https://github.com/Hajjar-Software/hotset/tree/main/crates/model) | GGUF reader and expert layout |
| [`crates/trace`](https://github.com/Hajjar-Software/hotset/tree/main/crates/trace) | `.hst` traces, import, analysis |
| [`crates/capture`](https://github.com/Hajjar-Software/hotset/tree/main/crates/capture) | trace capture through llama.cpp |
| [`crates/hw`](https://github.com/Hajjar-Software/hotset/tree/main/crates/hw) | hardware profiles, probing, direct-read backends |
| [`crates/sim`](https://github.com/Hajjar-Software/hotset/tree/main/crates/sim) | cache simulation and speed prediction |
| [`crates/plan`](https://github.com/Hajjar-Software/hotset/tree/main/crates/plan) | planners, evolution, export |
| [`crates/pack`](https://github.com/Hajjar-Software/hotset/tree/main/crates/pack) | expert pack writer and verifier |
| [`crates/runtime`](https://github.com/Hajjar-Software/hotset/tree/main/crates/runtime) | slots, reads, read-ahead |
| [`crates/capi`](https://github.com/Hajjar-Software/hotset/tree/main/crates/capi) | C API |
| [`crates/synth`](https://github.com/Hajjar-Software/hotset/tree/main/crates/synth) | tiny synthetic MoE models for tests |
| [`integrations/llama.cpp`](https://github.com/Hajjar-Software/hotset/tree/main/integrations/llama.cpp) | llama.cpp glue, `hotset-generate`, `hotset-speculate` and `hotset-server` |
| [`bindings/python`](https://github.com/Hajjar-Software/hotset/tree/main/bindings/python) | Python package |
| [`examples/candle`](https://github.com/Hajjar-Software/hotset/tree/main/examples/candle) | the runtime in a candle-based Qwen3-MoE decoder |
| [`book`](https://github.com/Hajjar-Software/hotset/tree/main/book) | the documentation site |

## Status

Version 0.5: every component works end to end and is measured on six
models, gpt-oss-20b, Qwen3-30B-A3B, Qwen4-35B-A3B, DeepSeek-V2-Lite,
OLMoE-1B-7B and Mixtral 8x7B, on one machine. Formats and APIs may
still change before 1.0. The llama.cpp integration is experimental. On a
GPU, `hotset-speculate` and `hotset-server` put the dense layers on it with
llama.cpp's `--fit` and keep the experts in host memory; on the 4 GiB GPU
measured this decoded faster than the CPU path. `hotset-generate --gpu`,
which keeps the slots on the GPU, was slower than the CPU path there. GPU
runs have been measured with CUDA only. See
[Benchmarks](https://hajjar-software.github.io/hotset/benchmarks.html#gpu)
and [Limitations](https://hajjar-software.github.io/hotset/faq.html).

## Building from source

```sh
cargo build --release
cargo test --workspace
```

The toolchain is pinned in `rust-toolchain.toml`; the minimum supported
Rust version is 1.87. [CONTRIBUTING.md](https://github.com/Hajjar-Software/hotset/blob/main/CONTRIBUTING.md)
covers the checks every change passes.

## Prior art

hotset builds on the ideas and measurements of these projects and papers.

Engines that stream or tier experts:

- [llama.cpp](https://github.com/ggml-org/llama.cpp): tensor overrides
  (`-ot`), `--cpu-moe`, `--n-cpu-moe`; placement per tensor, i.e. per layer's
  expert bank. See also the
  [MoE offload guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)
  and the [disk-backed MoE discussion](https://github.com/ggml-org/llama.cpp/discussions/23324).
- [Strata](https://github.com/Niko1221/Strata): hot experts in VRAM, the rest in
  RAM or on disk, ranked by a profile of the user's prompts.
- [SGLang SSD Expert Pack](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/):
  routed experts on NVMe with direct I/O and a bounded GPU cache.
- Transformers expert streaming
  ([blog](https://huggingface.co/blog/moe-expert-streaming),
  [PR #50717](https://github.com/huggingface/transformers/pull/50717)): shared
  slot pool, one contiguous read per expert, next-layer routers for prefetch.
- [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge): streams experts inside
  stock llama.cpp through the `cb_eval` callback.
- llama.cpp's own `lazy_mode`: tensors an architecture marks (per-layer token
  embeddings at d8123504) stay on disk and their rows are read on demand.

Trace analysis and cache simulation:

- [moe-speed-of-light](https://github.com/harshithkantamneni/moe-speed-of-light):
  exact routing traces, Belady MIN, a bytes-over-bandwidth decode model and a
  speed-of-light bound.
- [moe-cache-lab](https://github.com/dutch1710/moe-cache-lab): canonical routing
  trace format and byte-capacity cache replay.
- [Megatron-Core](https://github.com/NVIDIA/Megatron-LM) router tracing
  (`--moe-routing-trace-path`): per-step expert selections from training and
  inference runs.
- [MoE-Infinity cache simulator](https://github.com/EfficientMoE/MoE-Infinity/pull/288):
  Belady-optimal simulation and a policy library.
- [moe-trace-analysis](https://github.com/bonginn/moe-trace-analysis): router
  logits and cross-layer predictions from Hugging Face models.

Papers:

- Eliseev and Mazur, [Fast inference of MoE models with offloading](https://arxiv.org/abs/2312.17238)
- [HOBBIT](https://arxiv.org/abs/2411.01433),
  [AdapMoE](https://arxiv.org/abs/2408.10284),
  [ProMoE](https://arxiv.org/abs/2410.22134),
  [PreScope](https://arxiv.org/abs/2509.23638),
  [pre-attention expert prediction](https://arxiv.org/abs/2511.10676)
- [Reproducible evaluation of MoE expert caching](https://arxiv.org/abs/2608.07911),
  [routing locality](https://arxiv.org/abs/2608.18261),
  [routing capture and graph reuse](https://arxiv.org/abs/2610.20826),
  [WiSP](https://arxiv.org/abs/2606.21868)

## License

Licensed under either of
[Apache License, Version 2.0](https://github.com/Hajjar-Software/hotset/blob/main/LICENSE-APACHE)
or [MIT license](https://github.com/Hajjar-Software/hotset/blob/main/LICENSE-MIT)
at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this project by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions.
