# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `hotset-server`: llama.cpp's `llama-server` (OpenAI-compatible HTTP API,
  web chat, parallel requests, drafts) on a plan, built with
  `-DHOTSET_SERVER=ON`. `hotset auto` prints its command on a `serve:`
  line, with the server's prompt cache (`--cache-ram`) limited to the
  memory the plan leaves free. For hybrid models such as Qwen4 it serves
  one slot with 4 context checkpoints (`-np 1 --ctx-checkpoints 4`)
  instead of llama-server's 4 slots of 32, up to 8 GiB outside the budget,
  and reserves memory for them.
- `ModelLayout::state_bytes`: the recurrent state one sequence keeps in
  the recurrent blocks of a hybrid model. Code that builds a
  `ModelLayout` with a struct literal must set it, so the next release is
  0.5.0.
- `Pack::check`: refuses a model unless the pack was written from it with
  one layer per MoE block of its layout. `hotset verify-pack`, the
  runtime's `open_model` and `footprint` (so the C API) and `hotset auto`
  share it; the runtime now refuses a pack written before 0.4.0 for a model
  with MTP blocks when it opens, naming the MoE blocks that differ.
- `hotset auto` without `--trace` plans for uniform routing, so a model
  runs before any trace of it exists; a trace of real prompts plans
  better. It also writes `auto.json` with the printed commands as
  argument lists, the plan and its predicted speed, for tools that start
  them; a run removes the last one first, so a failed run leaves none.
- Releases attach `SHA256SUMS`, a CycloneDX SBOM per binary archive and
  build provenance attestations; see
  [Installation](https://hajjar-software.github.io/hotset/installation.html#verifying-a-download).
- Releases attach `hotset-generate`, `hotset-speculate` and `hotset-server`
  prebuilt for the CPU on Linux and Windows (x86-64, AVX2), built against
  llama.cpp b12992; see
  [Installation](https://hajjar-software.github.io/hotset/installation.html#llamacpp-integration).

### Changed

- `hotset-speculate --pack` fits the dense layers to the GPU's free memory
  with llama.cpp's `--fit`, as it does without `--pack`, instead of
  putting every layer on the GPU; the expert weights stay in host memory.
- The command that `hotset auto` prints now passes `--fit-target 256`: the
  default margin of 1 GiB left 15 of 41 layers of Qwen4-35B-A3B off a
  4 GiB GPU.

### Fixed

- The routing trace of a C library handle keeps only its newest 32768 to
  65535 tokens; it grew by every token routed, up to gigabytes a day in a
  server that runs without end. `hotset_trace_write` writes those.
- `hotset-server` and `hotset-speculate` list `--pack`, `--plan` and
  `--hw` in `--help`. Without a GPU they no longer run llama.cpp's `--fit`
  with `--pack`, which only warned that the whole model exceeds host
  memory.
- With a layer's router on a GPU, the glue refused the expert matmul,
  which gets the scheduler's copy of the routed ids, and
  `hotset-speculate --pack` on a CUDA build stopped at the first layer on
  the GPU.
- `hotset-speculate --pack` on a GPU build crashed on prompts of 32 tokens
  or more: llama.cpp's op offload copied whole expert tensors to the GPU
  after the glue had pointed them at the smaller slots. Op offload is now
  off with `--pack`.
- `hotset-speculate` drafted a full n-gram draft once the `-n` or context
  budget was spent, which ran past `-n` and aborted with a full context.
  It now drafts nothing then and stops with a warning when the context is
  full.
- `hotset-speculate -n N` decoded N + 1 tokens; it now decodes N, as
  `hotset-generate` does, and refuses `-n 0`. A model that fails to load
  ends it with an error instead of a crash.
- The KV cache estimate of hybrid models with MTP blocks, such as
  Qwen4-35B-A3B, now counts the MTP blocks, which keep a full KV cache
  in the draft context.
- `hotset auto` reused a pack written before 0.4.0 for a model with MTP
  blocks, which packed them as a MoE layer, and printed a command that
  then failed; it now writes a new pack.
- The budget the C API's memory warning suggests no longer counts slot
  padding, so a plan made with it fits when experts are not page-sized.
- `hotset auto` and the C API's memory warning size the KV cache for the
  context llama.cpp allocates, rounded up to a multiple of 256 tokens,
  instead of the context asked for, which left up to 255 tokens of KV
  cache out of the budget. `ModelLayout::kv_bytes` rounds the same way.

### Security

- The lock files pin serde_json 1.0.157, which fixes RUSTSEC-2026-0649
  and RUSTSEC-2026-0650; the CLI and the Python wheels parse plans and
  traces with it.
- The lock files move off serde 1.0.229, which was yanked, to 1.0.230.

## [0.4.0] - 2026-12-06

### Added

- `hotset merge` joins traces of one model, such as one hotset-generate
  run per prompt, into one trace that `hotset split` can divide by
  sequence.
- `hotset_check` in the C ABI reports the warning `hotset_warning` would
  give for the same open without allocating the slots, so an engine sees
  that a plan does not fit before its slots run out of memory. The
  llama.cpp glue calls it before `hotset_open`. Its `mtp` argument also
  counts the model's MTP blocks, which `hotset-speculate` sets when it
  drafts with them.
- `hotset auto` prints a `hotset-speculate` command that drafts from
  n-grams of the context, and for a model with MTP blocks also with them;
  it then leaves room for those blocks, whose experts are not in the
  pack. The model layout reports their size as `mtp_bytes`.
- `hotset-speculate`, llama.cpp's speculative-simple example with hotset
  placement, built by default against llama.cpp b12992
  (`-DHOTSET_SPECULATE=OFF` for older checkouts, which configure names).
  It drafts tokens from n-grams of the context (`--spec-type ngram-mod`)
  or the model's own MTP block (`--spec-type draft-mtp`) and checks them
  in one batch, so one read of the weights yields several tokens. With
  `--pack` it needs `-c` and keeps the expert weights in host memory.

### Changed

- Row-gathered lookup tables no longer count as resident dense weights:
  per-layer token tables such as `per_layer_token_embd`, and the token
  embedding when the output head is a separate tensor. Decode reads a few
  rows of each per token, so `hotset auto`, the C API's memory warning and
  the simulator's capacity check leave their size to the page cache. This
  lets a model whose lookup table is larger than the memory limit plan.
- Trailing multi-token prediction blocks (`nextn_predict_layers`), which
  llama.cpp loads only for speculative decoding, are no longer MoE layers:
  packs, plans and traces leave their experts out, and `hotset inspect`
  lists them as `mtp blocks`. Before, the C API recorded no token of such
  a model, since those blocks never route.
- The KV cache estimate of hybrid models with `full_attention_interval`
  counts only the blocks that attend; the recurrent blocks keep a fixed
  state. `hotset auto` reserved four times the KV cache of such a model
  (Qwen4-35B-A3B: 80 instead of 328 MiB at 4096 tokens), and leaves that
  memory to experts now.
- `hotset plan` and the Python `plan` default to `--planner greedy
  --semantics fetch`, the plan hotset-generate and the runtime run.
  The old defaults made whole-block plans for stock llama.cpp, which
  predicted the wrong speed when such a plan was run with hotset. Pass
  `--planner layers --semantics bypass` for `hotset export --target
  llama-cpp`.

### Fixed

- hotset-generate decodes prompts longer than one batch (512 tokens) in
  chunks; before, such a prompt failed.
- The llama.cpp glue accepts a batch that asks for no outputs, whose last
  block routes no rows. After an error it runs at most the first node of
  each later split instead of all of it; the later splits could read the
  slots with unrouted expert ids and crash.
- `hotset auto` counts staging and slots padded to the pack alignment and
  whole pages, as the runtime commits them, so an auto plan no longer
  triggers the memory warning by a few MB.
- `hotset auto` rejects `--context 0`, which printed a command
  hotset-generate refuses. hotset-generate now rejects a `-c` below 1
  before loading the model instead of after.
- The error of `hotset auto` when no budget fits names the context and
  suggests a smaller `--context`.
- `hotset split` and `hotset auto` refuse to split a trace into its own
  file, which truncated it to the train or holdout half, and `hotset
  split` refuses one file for both halves, which kept only the holdout.
- Models with more than 65536 experts or expert tensors of zero bytes are
  rejected when read; planning a model with 65536 experts no longer panics.
- Writing an `.hst` trace that fails partway, including the final write
  of `hotset capture`, keeps the existing file instead of leaving it
  truncated; the trace is written to `<file>.tmp` and renamed when
  complete.
- `hotset pack` and trace writes replace an existing `<out>.tmp` only if
  an interrupted write left it, and otherwise refuse to start instead of
  overwriting and then deleting that file.
- A failed `hotset_route` leaves the handle usable unless a read failed;
  after a failed read later calls report that read instead of a generic
  "failed midway" message.
- `hotset auto` checks the trace against the model before it probes the
  drive and splits the trace, so a trace of another model no longer
  overwrites the last run's train and holdout files; the error says how
  to fix it.
- Every error for a trace recorded on another model, such as from
  `hotset import`, says how to fix it.
- `hotset auto` reads the trace once instead of twice.
- The command `hotset auto` prints passes `-t` with one thread per
  physical core, as `hotset capture` uses, instead of leaving
  llama.cpp's default of 4 threads.
- `hotset capture` on a build without the `capture` feature names the
  build that has it instead of reporting an unknown subcommand.
- A size such as `2.5G` reports that it is not a whole number instead of
  an unknown suffix.
- Piping hotset's output into a reader that exits early, such as `head`,
  no longer panics on Unix.
- `plan --help` says that `--semantics fetch` is the one for
  hotset-generate; the quickstart lists what `auto` writes and the `-t`
  option of hotset-generate.

## [0.3.0] - 2026-12-04

### Added

- `hotset auto --context N` plans for an N-token KV cache and passes `-c N`
  in the command it prints (default 4096).

### Changed

- `hotset_open` takes the engine's context size as a last argument, and
  its memory warning sizes the KV cache for it instead of 4096 tokens (0
  keeps 4096). hotset-generate passes `-c`. C callers must add the
  argument.
- `hotset calibrate-compute` sets a tier's compute rate; it replaces
  `hotset calibrate --model`, so `calibrate` only records runs.
- `hotset auto` and the warning of `hotset_open` reserve memory by the same
  rule, now in `hotset-runtime` (`reserve`, `staging_bytes`,
  `ENGINE_HEADROOM`, `DEFAULT_CONTEXT`).

## [0.2.1] - 2026-12-04

### Fixed

- The release workflow publishes the Python package and the GitHub
  release again. It handed the new binary archives to the PyPI upload,
  which rejected them, so 0.2.0 reached crates.io only.

## [0.2.0] - 2026-12-04

### Added

- `hotset auto` probes, splits a trace, plans a budget that fits the
  memory available, evolves the plan and writes the pack in one command,
  then prints the `hotset-generate` command that runs it. The budget leaves
  room for the dense weights, staging, the KV cache of a 4096-token context
  and 1 GiB. When the whole model fits beside that it plans nothing and
  prints the stock command: plans that pin every expert measured slower
  than stock llama.cpp near the memory limit. `--memory` plans for a
  container limit or another machine instead of the memory usable now. A
  pack already in the directory is reused only if it was written from the
  same model.
- The `ModelLayout::kv_bytes_per_token` field estimates llama.cpp's KV
  cache from the attention metadata, MLA included; `hotset inspect --json`
  shows it; `ModelLayout::kv_bytes` gives the cache for a context length.
  `ModelLayout::decode_bytes` and `Runtime::kept_bytes` give the bytes
  decode touches and keeps resident.
- Releases attach prebuilt `hotset` binaries for Linux, macOS and Windows;
  `cargo binstall hotset` installs them.
- Hardware tiers take an optional `compute_gbps`, the weight bytes per
  second the engine computes through; the simulator uses it instead of the
  read bandwidth for compute terms. `hotset calibrate --model` sets it from
  a measured decode speed and drops the runs calibrated against the old
  rate.

### Fixed

- `hotset capture` loads models without llama.cpp's repacked weight
  buffers, which copied every repackable tensor into memory and failed on
  Mixtral 8x7B Q4_K_M; `hotset-generate` loads the same way.
- The load-time memory warning counts the staging units decode keeps per
  block and the KV cache of a 4096-token context, so it now fires for
  plans that leave too little memory once decode runs, and suggests a
  budget that fits.

### Changed

- `hotset_hw::Tier` gained `compute_gbps` and `hotset_model::ModelLayout`
  gained `kv_bytes_per_token`; struct literals must set them.
- The benchmarks add OLMoE-1B-7B, DeepSeek-V2-Lite and Mixtral 8x7B under
  memory limits, and predictions with a calibrated compute rate.

## [0.1.1] - 2026-12-03

### Changed

- The benchmark pages describe the test machine by class instead of by
  product names.
- Each library crate has its own short README on crates.io.
- The release workflow publishes crates one by one and skips versions
  already on crates.io, so it can be rerun after a rate limit; it also
  creates a GitHub release from the changelog.
- Workflows use the Node.js 24 versions of the GitHub actions.

## [0.1.0] - 2026-12-03

### Added

- Cargo workspace with the crates `hotset-model`, `hotset-trace`, `hotset-hw`,
  `hotset-sim`, `hotset-plan`, `hotset-pack`, `hotset-runtime`,
  `hotset-capture`, `hotset-capi` and the `hotset` binary.
- `hotset-synth`, a test-only writer for small GGUF v2/v3 files with stacked or
  fused expert tensors, mixed quantization types and split files.
- `hotset-model` reads GGUF v2/v3 headers, including split files, and
  derives the MoE layout: expert tensors per block, the byte offset and stride
  of each expert, dense bytes, size classes and a BLAKE3 fingerprint of the
  headers. Tensors of unknown types are sized from the offset gap and marked as
  derived.
- `hotset inspect <model.gguf>` prints that layout as a table or, with
  `--json`, as JSON; `--full-hash` also hashes the tensor data.
- `hotset-trace` stores routing traces in `.hst`, a chunked, zstd-compressed
  columnar format with an index, and as plain JSONL. Both readers validate
  every token: positions per sequence, expert ids, duplicates, layer widths.
- Importers for moe-speed-of-light trace directories, moe-cache-lab routing
  JSONL (v1, and v2 single-stage decoder traces) and Megatron-Core router
  traces. Each binds the trace to a GGUF model and rejects mismatches.
- `hotset import`, `hotset analyze` (expert reuse within 1/4/16/64 tokens,
  top-tenth share and entropy per layer), `hotset split` (holdout of every
  n-th sequence per domain) and `hotset export-jsonl`.
- `hotset-sim` replays a trace's decode micro-batches against fast-tier pools
  (one per layer, or one per expert size class) and counts hits, misses and
  admissions for static pinning, LRU, LFU, decayed LFU and Belady MIN, with
  fetch or bypass miss semantics. Property tests check MIN against exhaustive
  search; a criterion benchmark measures replay throughput.
- `hotset simulate` reports every policy against MIN for a byte budget, as a
  table or JSON; static pins can come from a separate training trace.
- `hotset-model` counts the dense bytes one decode token reads: one row of
  the token embedding instead of the whole matrix, unless the output head
  reuses it.
- `hotset-hw` reads and writes hardware profiles in TOML: tiers with capacity,
  read bandwidth or a throughput curve over request size and queue depth,
  latency and provenance, links between tiers, and calibration runs. The
  profile fingerprint covers the hardware, not the runs.
- `hotset probe` measures RAM read bandwidth and SSD direct-read throughput
  and latency on Linux, macOS and Windows, and refuses directories in RAM.
- `hotset-sim` predicts decode time from replay counts and tier bandwidths,
  and computes a speed-of-light bound for pools of one expert size; a
  property test checks that no policy beats it under either semantics.
- `hotset simulate --hw` reports predicted tok/s per policy and its share of
  the bound; `hotset calibrate` appends measured runs to the profile, whose
  ratios then band the predictions.
- Decayed LFU takes an admission ratio: under bypass, a miss replaces the
  victim only if its decayed count is at least that many times the victim's
  (`hotset simulate --admit`).
- `hotset-plan` plans static pins for a byte budget: greedy by request count,
  or whole MoE blocks chosen exactly; a property test checks the block planner
  against exhaustive search. Plans are scored on a training and a holdout
  trace and next to the best `--n-cpu-moe` setting for the same budget.
- `hotset plan` writes a plan as JSON; `hotset export` turns it into
  llama.cpp arguments (`-ngl all` and one `-ot` override) or a per-expert pin
  list.
- `hotset evolve` evolves a per-layer decayed-LFU cache with admission from a
  parent plan with a seeded (μ+λ) evolution strategy, scored on the training
  trace and promoted only if it beats the parent on the holdout trace by more
  than the calibration band. Plans may carry such a cache; exporters refuse
  them. `hotset lineage` lists a directory of plans by generation.
- `hotset capture` (cargo feature `capture`) records a trace by running a
  JSONL prompt set through llama.cpp d8123504 via `llama-cpp-sys-2`: the
  model answers each prompt greedily or sampled, or is fed a reference answer
  (teacher forcing, with a warning). Every micro-batch is checked: each MoE
  layer must route every token exactly once with `top_k` ids in range.
  `--dump-node-names` lists the graph nodes of one token.
- `hotset pack` writes every routed expert of a GGUF model into a pack file,
  one block per expert aligned to 4096 bytes (`--alignment`), with a
  per-block BLAKE3 and a hashed index; the model fingerprint ties the pack to
  its model. `hotset verify-pack` (or `pack --verify`) compares every block
  byte for byte with the model. `pack` refuses to replace a file that is not
  a pack.
- `hotset-runtime` serves experts from a pack: one host slot pool per MoE
  layer, residency decided by `hotset_sim::Cache` (static pins, LRU, LFU or
  decayed LFU under fetch), misses read with direct I/O through
  `hotset_hw::Reader`, and per-layer counters of hits, misses, bytes and read
  time. Packs aligned below 4096 bytes are refused.
- `hotset replay-io` drives the runtime with a trace's decode micro-batches
  under a plan, checks its hits and misses against the simulator and reports
  the measured read time next to the predicted one.
- `hotset_hw::Reader` reads batches of aligned blocks with direct I/O through
  a chosen `Backend`: a persistent thread pool (all platforms), io_uring
  (Linux) or overlapped reads (Windows), at most `depth` reads in flight.
- `hotset probe` measures the SSD curve once per backend the OS offers, in
  batches like a runtime request; each curve point records its backend.
- `hotset replay-io --backend auto` (the default) uses the backend the
  profile's curve rates fastest at the largest expert, the rule
  `hotset_open` follows, and reports every backend's predicted read time;
  `--backend` names one, `--depth` sets the reads in flight.
- A criterion benchmark of one all-miss runtime request per backend.
- `hotset_sim::Cache` serves one pool online, step by step, with the replay's
  decisions; `Replay::steps` lists the request steps of a pool.
- `hotset-hw` exports `open_direct` and `read_at` for direct reads.
- `Replay::resize` changes pool sizes so one replay serves many budget
  splits.
- `hotset-capi`, a C ABI over the runtime with a hand-written header:
  `hotset_open` (backend chosen from the hardware profile), `hotset_find_tensor`,
  `hotset_route`, `hotset_read_stats`, `hotset_trace_write`, `hotset_close`
  and `hotset_last_error`. No panic crosses the boundary.
- `integrations/llama.cpp/`: eval-callback glue that runs llama.cpp's expert
  matrix multiplications on hotset's slots without patching llama.cpp, and
  `hotset-generate`, a greedy generator that compares stock and hotset runs
  token for token and writes the routing trace.
- `Config::staging` bounds the staging units a layer keeps after its request;
  `Region::decommit` returns a unit's memory and `Runtime::resident_bytes`
  reports what is committed.
- `hotset_sim::compare` replays a trace under every policy and MIN, as
  `hotset simulate` does; `Tiers::pick` chooses the fast and slow tier of a
  profile; `Traces::hash` hashes a trace file for a plan.
- Python bindings in `bindings/python` (PyO3, abi3 wheels for Python 3.9 and
  later): `hotset.simulate`, `hotset.plan` and `hotset.evolve` return the
  reports of the matching `--json` commands as dicts and raise
  `hotset.HotsetError` on bad input.
- `hotset plan --semantics fetch` (and `semantics="fetch"` in Python)
  scores a plan as hotset's runtime runs it: experts outside the fast tier
  are copied in when requested instead of computed in the slow tier, so a
  probed disk without a compute speed can be the slow tier. The plan file
  records it, `evolve` keeps the parent's semantics and writes an
  admission ratio of 0 (admit every miss) under fetch, and `export --target
  llama-cpp` refuses such a plan. Bypass plans are written as before.
- `hotset_warning` in the C ABI says when the plan's slots, the model's
  dense weights and about 1 GiB for the engine do not fit in the memory
  left at open (available RAM, capped by the cgroup limit on Linux), and
  names a budget that fits, and when the plan was scored under bypass
  semantics, for another engine than the runtime; `hotset-generate` prints
  it.
  `hotset_hw::usable_memory` reports that memory on Linux and Windows.
- On Linux the llama.cpp glue releases the model's pages of every expert
  tensor it serves from slots (`MADV_PAGEOUT`), which llama.cpp's
  `MAP_POPULATE` read at load.
- Library entry points the CLI, the C ABI and the Python bindings share:
  `Runtime::open_model` refuses a pack of another model and stages the
  model's widest top-k; `Plan::read`, `Plan::placement` (policy and slot
  counts) and `Traces::read` (trace and its hash) read plan and trace
  files; `Scope`, `Semantics` and `Planner` parse and print their names.
  The evolution settings are `hotset_plan::Evolution`.
- `hotset simulate --prefetch <accuracy>` (and `prefetch=` in Python) times
  fetch with each layer's misses read ahead while the layer before
  computes, a share of them predicted right; `Replay::prefetched`. It
  needs a hardware profile.
- `Runtime::prefetch(layer, experts)` reads predicted experts into the
  layer's kept staging units on a second thread while the engine computes;
  `request` uses them without a read. `LayerStats` counts
  `read_ahead`, `read_ahead_used` and `ahead_wait_seconds`.
  `hotset_prefetch` exposes it in the C API, `hotset_stats` the counters.
  `hotset-generate --prefetch` predicts the next block's experts with its
  router and reads them ahead; `hotset_llama_new` takes a `prefetch` flag.
  A failed read ahead turns prefetch off instead of stopping the graph.
- `hotset_llama_offload` keeps the glue's expert slots in a llama.cpp
  device buffer and copies routed experts there from hotset's host slots;
  `hotset-generate --gpu` runs every layer on the GPU with it, and
  `--gpu --cpu-moe` runs stock llama.cpp with the experts on the CPU.
- `examples/candle`: a greedy Qwen3-MoE decoder on candle 0.11.1 whose
  routed experts come from hotset's runtime (`--pack`, `--plan`) or, for
  comparison, straight from the model file, and multiplies them in place
  with candle's k-quant kernels; outside the workspace, with its own
  dependency policy.
- libFuzzer targets for the GGUF, `.hst`, JSONL, pack and prompt set readers,
  with seed corpora written by `hotset-synth`, `hotset-trace` and
  `hotset-pack`.
- CI on Linux, macOS and Windows: formatting, clippy, tests, MSRV 1.87,
  `cargo deny`, documentation build, the Python bindings and a one-minute
  fuzz run.
- Documentation site built with mdBook from `book/` and published to
  GitHub Pages: installation, quick start, guides, command-line and file
  format reference, benchmarks and FAQ.
- Release workflow: on a `v*` tag it publishes the crates to crates.io and
  wheels for Linux, macOS and Windows plus an sdist to PyPI.

[Unreleased]: https://github.com/Hajjar-Software/hotset/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/Hajjar-Software/hotset/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Hajjar-Software/hotset/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/Hajjar-Software/hotset/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Hajjar-Software/hotset/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/Hajjar-Software/hotset/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Hajjar-Software/hotset/releases/tag/v0.1.0
