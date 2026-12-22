# Command-line reference

This page is the `--help` output of every `hotset` command. Sizes such as
`--budget` accept `K`, `M` and `G` suffixes (powers of 1024) or plain bytes.
Most reporting commands take `--json` for machine-readable output.

## `hotset auto`

```text
Probe the drive, plan an expert cache for the memory this machine can spare and write the pack, all into one directory

Usage: hotset auto [OPTIONS] --model <MODEL> --trace <TRACE> --dir <DIR>

Options:
      --model <MODEL>      GGUF model; for split models, the `*-00001-of-*.gguf` file
      --trace <TRACE>      `.hst` routing trace of prompts like yours
      --every <EVERY>      Hold out every n-th sequence of each domain to check the plan [default: 5]
      --dir <DIR>          Directory on the drive that will hold the pack; a `hw.toml` or pack already there is reused
      --budget <BUDGET>    Expert budget, e.g. `4G`. By default none if the model fits in `--memory` beside the KV cache of `--context` tokens, the recurrent states of hybrid models and 1 GiB to spare (it runs as fast without a plan), else `--memory` less the dense weights with any MTP blocks, staging, that cache, those states and 1 GiB
      --memory <MEMORY>    Memory the model will run in, e.g. a container limit of `6G`; by default the memory usable now on this machine
      --context <CONTEXT>  Tokens of context the model will run with; the printed command passes it as `-c` [default: 4096]
  -h, --help               Print help
```

## `hotset inspect`

```text
Show the expert layout, sizes and size classes of a GGUF model

Usage: hotset inspect [OPTIONS] <MODEL>

Arguments:
  <MODEL>  GGUF file; for split models, the `*-00001-of-*.gguf` file

Options:
      --json       Print JSON instead of a table
      --full-hash  Also hash every byte of the model, not only header and metadata
  -h, --help       Print help
```

## `hotset import`

```text
Convert a routing trace recorded by another tool into `.hst`

Usage: hotset import [OPTIONS] --from <FROM> --model <MODEL> --out <OUT> <INPUTS>...

Arguments:
  <INPUTS>...
          Input files or directory

Options:
      --from <FROM>
          Format of the inputs

          Possible values:
          - mosl:     A moe-speed-of-light trace directory; needs `--tokens`
          - cachelab: moe-cache-lab routing JSONL files, one sequence per file
          - megatron: One Megatron-Core `router_trace_rank*.jsonl` file
          - jsonl:    A JSONL trace written by `hotset export-jsonl`

      --model <MODEL>
          GGUF model the trace was recorded on

      --tokens <TOKENS>
          Token corpus JSONL of a moe-speed-of-light trace

      --out <OUT>
          Output `.hst` file

  -h, --help
          Print help (see a summary with '-h')
```

## `hotset analyze`

```text
Report expert reuse, concentration and entropy per layer of a trace

Usage: hotset analyze [OPTIONS] <TRACE>

Arguments:
  <TRACE>  `.hst` trace

Options:
      --json  Print JSON instead of a table
  -h, --help  Print help
```

## `hotset split`

```text
Hold out every n-th sequence of each domain for evaluation

Usage: hotset split [OPTIONS] --train <TRAIN> --holdout <HOLDOUT> <TRACE>

Arguments:
  <TRACE>  `.hst` trace

Options:
      --every <EVERY>      Hold out every n-th sequence of each domain [default: 5]
      --train <TRAIN>      Output `.hst` file for the remaining sequences
      --holdout <HOLDOUT>  Output `.hst` file for the held-out sequences
  -h, --help               Print help
```

## `hotset merge`

```text
Join traces of one model, each input's sequences kept apart

Usage: hotset merge --out <OUT> <TRACES>...

Arguments:
  <TRACES>...  `.hst` traces, in the order their sequences are numbered

Options:
      --out <OUT>  Output `.hst` file
  -h, --help       Print help
```

## `hotset export-jsonl`

```text
Write a `.hst` trace as plain JSONL

Usage: hotset export-jsonl [OPTIONS] <TRACE>

Arguments:
  <TRACE>  `.hst` trace

Options:
      --out <OUT>  Output file; standard output if omitted
  -h, --help       Print help
```

## `hotset capture`

Only in builds with the `capture` feature (`cargo install hotset --features capture`).

```text
Record a routing trace by running prompts through llama.cpp

Usage: hotset capture [OPTIONS] --model <MODEL>

Options:
      --model <MODEL>      GGUF model; for split models, the `*-00001-of-*.gguf` file
      --prompts <PROMPTS>  JSONL prompt set: `{"prompt": ..., "domain": ..., "answer": ...}` per line
      --out <OUT>          Output `.hst` file
      --sampled            Sample answers at `--temp` instead of decoding greedily
      --temp <TEMP>        Sampling temperature [default: 0.8]
      --seed <SEED>        Sampling seed [default: 0]
      --teacher-forced     Feed each prompt's `answer` instead of generating; overstates cache hit rates
      --max-tokens <N>     Decode tokens per prompt, generated or forced [default: 256]
      --ctx <CTX>          Context length in tokens [default: 4096]
      --threads <THREADS>  CPU threads; half the logical cores if omitted
      --dump-node-names    Print the graph node names of one decoded token and exit; used to add an architecture's routing node
  -h, --help               Print help
```

## `hotset simulate`

```text
Replay a trace's decode steps against cache policies and Belady MIN

Usage: hotset simulate [OPTIONS] --model <MODEL> --budget <BUDGET> <TRACE>

Arguments:
  <TRACE>
          `.hst` trace to replay

Options:
      --model <MODEL>
          GGUF model the trace was recorded on

      --budget <BUDGET>
          Fast-tier bytes for experts, e.g. `8G`; suffixes are binary

      --scope <SCOPE>
          How the budget is divided between layers

          Possible values:
          - layer:  An equal share per layer
          - global: One pool per expert size class

          [default: layer]

      --semantics <SEMANTICS>
          What happens to a miss

          Possible values:
          - fetch:  Copy it into the fast tier
          - bypass: Compute it where it lives; admit by choice

          [default: fetch]

      --profile <PROFILE>
          `.hst` trace to choose static pins from; the replayed trace if omitted, which overstates static

      --half-life <HALF_LIFE>
          Half-life of decayed LFU in decode micro-batches

          [default: 16]

      --admit <ADMIT>
          Under bypass, decayed LFU admits a miss only if its decayed count is at least this many times the victim's; 0 admits every miss

          [default: 0]

      --prefetch <PREFETCH>
          Time reads of each layer's misses ahead, while the layer before computes, with this share of them predicted right (0 to 1)

      --hw <HW>
          Hardware profile from `hotset probe`; adds predicted tok/s and the speed-of-light bound

      --fast <FAST>
          Tier that holds the dense weights and the expert budget; the profile's first tier if omitted

      --slow <SLOW>
          Tier that holds every expert; the profile's second tier if omitted

      --json
          Print JSON instead of a table

  -h, --help
          Print help (see a summary with '-h')
```

## `hotset probe`

```text
Measure RAM and the SSD holding a directory and write a hardware profile

Usage: hotset probe [OPTIONS] --dir <DIR> --out <OUT>

Options:
      --dir <DIR>              Directory on the SSD to measure; a temporary file is written there
      --out <OUT>              Output TOML profile
      --file-size <FILE_SIZE>  Size of the temporary file, e.g. `1G` [default: 1G]
  -h, --help                   Print help
```

## `hotset calibrate`

```text
Record a real run's speed in a hardware profile; `simulate --hw` then reports the measured-over-predicted band

Usage: hotset calibrate --predicted <PREDICTED> --measured <MEASURED> --note <NOTE> <HW>

Arguments:
  <HW>  TOML profile to update

Options:
      --predicted <PREDICTED>  Decode tok/s `simulate --hw` predicted for the run
      --measured <MEASURED>    Decode tok/s the engine measured
      --note <NOTE>            What was run: engine, version, command line, model
  -h, --help                   Print help
```

## `hotset calibrate-compute`

```text
Set a tier's compute speed from a run that kept the whole model in memory: bytes per decode token times the measured tok/s. Drops the runs `calibrate` recorded against the old speed

Usage: hotset calibrate-compute [OPTIONS] --model <MODEL> --measured <MEASURED> <HW>

Arguments:
  <HW>  TOML profile to update

Options:
      --model <MODEL>        Model of the run
      --measured <MEASURED>  Decode tok/s the engine measured
      --tier <TIER>          Tier the run computed on; the profile's first tier by default
  -h, --help                 Print help
```

## `hotset plan`

```text
Choose experts to pin in the fast tier from a training trace and predict the speed on a holdout trace

Usage: hotset plan [OPTIONS] --model <MODEL> --hw <HW> --train <TRAIN> --budget <BUDGET> --out <OUT>

Options:
      --model <MODEL>
          GGUF model the traces were recorded on

      --hw <HW>
          Hardware profile from `hotset probe`; to plan for a GPU, add a `gpu` tier by hand

      --train <TRAIN>
          `.hst` trace to choose the pins from

      --holdout <HOLDOUT>
          `.hst` trace to check the plan on

      --budget <BUDGET>
          Fast-tier bytes for experts, e.g. `2G`; suffixes are binary

      --planner <PLANNER>
          How experts are chosen

          Possible values:
          - layers: Whole layers; what llama.cpp can place
          - greedy: Single experts

          [default: greedy]

      --fast <FAST>
          Tier for the dense weights and the pins; the profile's first if omitted

      --slow <SLOW>
          Tier for every other expert; the profile's second if omitted

      --semantics <SEMANTICS>
          How unpinned experts are served: fetch for hotset-generate and hotset's runtime, bypass for stock llama.cpp with experts split between GPU and CPU

          Possible values:
          - fetch:  Copy it into the fast tier
          - bypass: Compute it where it lives; admit by choice

          [default: fetch]

      --out <OUT>
          Output plan file

      --json
          Print the plan as JSON instead of a table

  -h, --help
          Print help (see a summary with '-h')
```

## `hotset evolve`

```text
Evolve a per-layer expert cache from a parent plan; the child replaces the parent only if it is faster on the holdout trace by more than the calibration band

Usage: hotset evolve [OPTIONS] --model <MODEL> --hw <HW> --parent <PARENT> --train <TRAIN> --holdout <HOLDOUT> --out <OUT>

Options:
      --model <MODEL>              GGUF model the traces were recorded on
      --hw <HW>                    Hardware profile the parent was planned with
      --parent <PARENT>            Plan to start from; its budget and tiers carry over
      --train <TRAIN>              `.hst` trace the fitness is measured on
      --holdout <HOLDOUT>          `.hst` trace that decides promotion
      --generations <GENERATIONS>  Generations of 32 children each [default: 40]
      --seed <SEED>                Seed of the mutations; the same seed gives the same child [default: 0]
      --out <OUT>                  Child plan file, written only on promotion
      --json                       Print the outcome as JSON instead of a table
  -h, --help                       Print help
```

## `hotset lineage`

```text
List the plans in a directory by generation with their parents

Usage: hotset lineage <DIR>

Arguments:
  <DIR>  Directory of plan files

Options:
  -h, --help  Print help
```

## `hotset export`

```text
Turn a plan into an engine's arguments or a list of pins

Usage: hotset export --model <MODEL> --target <TARGET> <PLAN>

Arguments:
  <PLAN>
          Plan file from `hotset plan`

Options:
      --model <MODEL>
          GGUF model the plan was made for

      --target <TARGET>
          What to write

          Possible values:
          - llama-cpp: Command-line arguments for llama.cpp
          - pin-list:  JSON list of every expert and its tier

  -h, --help
          Print help (see a summary with '-h')
```

## `hotset pack`

```text
Write every routed expert of a model into a pack file, one aligned block per expert

Usage: hotset pack [OPTIONS] --model <MODEL> --out <OUT>

Options:
      --model <MODEL>          GGUF model; for split models, the `*-00001-of-*.gguf` file
      --out <OUT>              Output pack file, e.g. `model.hspack`
      --alignment <ALIGNMENT>  Block alignment in bytes; a power of two from 512 bytes to 1 GiB [default: 4096]
      --verify                 Re-read every block afterwards and compare it with the model
  -h, --help                   Print help
```

## `hotset verify-pack`

```text
Compare every block of a pack byte for byte with its model

Usage: hotset verify-pack --model <MODEL> --pack <PACK>

Options:
      --model <MODEL>  GGUF model the pack was written from
      --pack <PACK>    Pack file
  -h, --help           Print help
```

## `hotset replay-io`

```text
Drive the runtime with a trace against a pack on the real disk and compare its read time with the simulator's prediction

Usage: hotset replay-io [OPTIONS] --model <MODEL> --pack <PACK> --plan <PLAN> --trace <TRACE> --hw <HW>

Options:
      --model <MODEL>      GGUF model the pack and the trace belong to
      --pack <PACK>        Pack file from `hotset pack`
      --plan <PLAN>        Plan whose pins or cache the runtime follows
      --trace <TRACE>      `.hst` trace to replay
      --hw <HW>            Hardware profile from `hotset probe`, for the prediction
      --fast <FAST>        Tier the runtime's slots live in [default: ram]
      --slow <SLOW>        Tier the pack lives on [default: ssd]
      --backend <BACKEND>  I/O backend: threads, `io_uring`, overlapped, or auto for the one with the shortest predicted read time on the profile's curves [default: auto]
      --depth <DEPTH>      Most reads in flight at once: threads or queue entries [default: 16]
      --json               Print JSON instead of a table
  -h, --help               Print help
```

