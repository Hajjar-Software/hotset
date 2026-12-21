# Running a plan

## Write the expert pack

```sh
hotset pack --model model.gguf --out /mnt/nvme/model.hspack --verify
hotset verify-pack --model model.gguf --pack /mnt/nvme/model.hspack
```

A pack stores every routed expert as one aligned block (gate, up and down
back to back), so the runtime reads an expert with one direct read. The GGUF
file stays untouched and keeps serving the dense weights. `verify-pack`
compares every block byte for byte with the model and names the layer,
expert and projection of the first difference. Put the pack on the drive you
probed.

## Replay reads without an engine

```sh
hotset replay-io --model model.gguf --pack model.hspack \
    --plan plans/gen1.json --trace holdout.hst --hw hw.toml
```

`replay-io` replays a trace's decode micro-batches through the runtime:
each MoE layer gets the plan's slots in RAM and every miss is read from the
pack with direct I/O. The report puts the measured read time next to the
simulator's prediction and lists the predicted read time of every measured
backend. Hits and misses must equal the simulator's, or the command fails.
`--backend` picks the I/O backend (`auto` takes the one the profile rates
fastest) and `--depth` the reads in flight. This measures reads, not decode
speed.

## Generate with llama.cpp

`hotset-generate` is a small llama.cpp program that decodes greedily, with
or without hotset:

```text
hotset-generate -m MODEL [-p PROMPT] [-n N] [-t THREADS] [-c CTX] [-o TOKENS]
                [--gpu [--cpu-moe]]
                [--pack PACK --plan PLAN [--hw PROFILE] [--trace OUT.hst] [--prefetch]]
```

| option | meaning |
|---|---|
| `-n` | tokens to generate (default 128) |
| `-t` | CPU threads (default: llama.cpp's, 4) |
| `-c` | context size (default 4096) |
| `-o` | write the generated token ids, one per line |
| `--pack`, `--plan` | run with hotset; without them it runs stock llama.cpp |
| `--hw` | hardware profile; reads use the backend it rates fastest |
| `--trace` | write the run's routing as an `.hst` trace |
| `--prefetch` | read the experts the next block will likely route while this block computes |
| `--gpu` | run every layer on a CUDA GPU, with hotset's slots in VRAM |
| `--cpu-moe` | with `--gpu`: keep expert weights in host memory (always so with `--pack`) |

It prints a JSON report with prefill and decode time, decode tokens per
second, peak working set and, with hotset, requests, hits, misses, bytes
read, read time and read-ahead counters.

At load, `hotset-generate` prints a warning when the plan leaves too little
memory beside its slots, staging, dense weights, KV cache and about
1 GiB for the engine, with a
budget that fits, or when the plan was
scored for another engine (`bypass` instead of `fetch`). The warning
sizes the KV cache for the context `-c` sets.

### Feeding runs back into the plan

`--trace run.hst` records the routing of the run. Plan from such a trace
(`--train run.hst`) to adapt the plan to the prompts you actually run.
`hotset merge capture.hst run.hst --out all.hst` joins it with the
captured trace.

### Read-ahead

With `--prefetch`, after routing a block the integration runs the next MoE
block's router on this block's router input and reads the experts it picks
on a second thread while the block computes. Routing still comes from the
model, so the tokens stay the same. On the machines measured so far the
gain was small (up to 9 %), because reading in the background slowed
compute almost as much as it saved; see [Benchmarks](../benchmarks.md).

### GPU

`--gpu` needs a CUDA build of llama.cpp. The model's expert weights stay in
host memory, and `hotset_llama_offload` keeps the plan's slots and a shared
staging area in VRAM; after each routing, the experts the device lacks are
copied there from hotset's slots in RAM. `--prefetch` cannot be combined
with `--gpu`. On the 4 GiB GPU measured, the GPU path was slower than
hotset on the CPU, because every miss also crosses PCIe.

### Speculative decoding

Decode reads every active weight once per token, so its speed is bounded by
memory bandwidth even when the whole model fits in RAM. `hotset-speculate`
gets more tokens out of each read: it is llama.cpp's speculative-simple
example with hotset's options, so a cheap source drafts tokens and the
model checks them in one batch. It needs llama-common from llama.cpp
b12992 and builds by default; `-DHOTSET_SPECULATE=OFF` leaves it out.
The command `hotset auto` prints runs it.

```text
hotset-speculate -m MODEL (-p PROMPT | -f PROMPT_FILE) -n N -t THREADS -c CTX --temp 0
                 --spec-type ngram-mod[,draft-mtp] [--spec-draft-n-max N]
                 [--pack PACK --plan PLAN [--hw PROFILE]] [--tokens-out FILE]
```

Every other option is llama.cpp's (`--help`). `--pack`, `--plan` and
`--hw` mean the same as for `hotset-generate`, and the prompt goes through
the model's chat template in both tools. With `--pack`, `-c` is required
(llama.cpp's default would be the model's training context), and the
expert weights stay in host memory even when layers run on a GPU. With a
GPU build, llama.cpp's `--fit` puts as many dense layers on the GPU as
its free memory holds, with or without `--pack`; `--fit-target` sets the
memory it leaves free (1024 MiB by default, 256 in the command `hotset
auto` prints) and `-ngl` sets the layer count yourself.
`--tokens-out` can hold a few accepted draft tokens past `-n`; compare
runs over their common prefix.

- `ngram-mod` drafts from n-grams already in the context. It pays off when
  the output repeats the input, such as code edits, refactors or
  summaries that quote. On free text the drafts get rejected and speed
  stays about the same.
- `draft-mtp` drafts with the model's own multi-token prediction block,
  for models that ship one (Qwen4-35B-A3B). It drafts on any text, not
  only on repeats; use `--spec-draft-n-max 1`.
- A separate small draft model (`--spec-type draft-simple -md`) runs
  outside hotset's placement. On a CPU it was slower than no drafts for
  Qwen3-30B-A3B, whose 3B active parameters leave little to save.

`--spec-type` takes a comma-separated list, and the first source that
drafts wins. `ngram-mod,draft-mtp` drafts from n-grams when the output
repeats the input and from the MTP block otherwise; on Qwen4-35B-A3B it
was the best setting across both kinds of text. The MTP block's experts
are not in the pack: llama.cpp reads them from the mapped model file, so
they need memory beside the plan. With `draft-mtp` in the list, the load
warning counts the block, and `hotset auto` plans a budget that leaves
room for it when the model has one. A plan made without that room
collapsed on longer contexts under a memory limit.

The model accepts a draft token only when it is the one greedy decoding
would pick. But `hotset-speculate` evaluates the prompt and the drafts in
other batch shapes than `hotset-generate`, and ggml's kernels round
differently per batch shape. Over long outputs the text can therefore
drift from `hotset-generate`'s after some tokens, with or without hotset,
just as llama.cpp's CPU and CUDA outputs drift apart. See [Benchmarks](../benchmarks.md#speculative-decoding)
for measured speeds.

### Serving

`hotset-server` is llama.cpp's `llama-server` with hotset's options: an
OpenAI-compatible HTTP API, a web chat, parallel requests and the same
drafts as `hotset-speculate`, with the model loaded once. Coding
assistants and chat apps that take an OpenAI base URL can use it. It
builds with `-DHOTSET_SERVER=ON` (see
[Installation](../installation.md#llamacpp-integration)), and `hotset
auto` prints its command on the `serve:` line.

```text
hotset-server -m MODEL -c CTX -t THREADS --fit-target 256 --spec-type ngram-mod
              [--cache-ram MIB] [--port PORT] [-np SLOTS]
              [--pack PACK --plan PLAN [--hw PROFILE]]
```

Every other option is llama-server's (`--help`). With `--pack`, `-m` and
`-c` are required; `-c` is the context of all slots together (`-np`,
4 by default, share its tokens). `--sleep-idle-seconds` is refused with
`--pack`, because a model loaded again after sleeping would not run on the slots.
The server keeps prompts it switches away from in RAM, up to
`--cache-ram` (8192 MiB by default); that memory is outside the budget, so
the printed command passes what the plan leaves free, 0 when it plans
experts. A failed expert read ends the server with the error, as it ends
a `hotset-speculate` run, instead of answering with unread experts.

Hybrid models such as Qwen4 keep a fixed recurrent state per slot, which
the server cannot roll back to an earlier token. It therefore stores
context checkpoints of that state, 32 per slot by default and 63 to
67 MiB each for Qwen4-35B-A3B (more when drafting with its MTP block),
again outside the budget. For these models
the printed command passes `-np 1 --ctx-checkpoints 4`, and `hotset auto`
reserves the live state, one more for drafting and the 4 checkpoints. A
coding tool's next prompt usually differs from the last one only near its
end, so it resumes from the newest checkpoint before the difference.

Clients choose sampling per request. For Qwen4 models, pass
`"chat_template_kwargs": {"enable_thinking": false}` to answer without a
thinking block first:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Write a binary search in Rust."}],
       "chat_template_kwargs":{"enable_thinking":false}}'
```

## The candle example

`examples/candle` decodes a Qwen3-MoE GGUF greedily on
[candle](https://github.com/huggingface/candle)'s CPU kernels, with routed
experts from hotset's runtime or, for comparison, from the memory-mapped
model file:

```sh
cargo build --release --manifest-path examples/candle/Cargo.toml
hotset-candle --model qwen3-30b-a3b.gguf --tokenizer tokenizer.json \
    --prompt "Explain how a hash map works." -n 64 \
    --pack qwen.hspack --plan plans/gen0.json --hw hw.toml
```

candle's k-quant kernels multiply the expert bytes where they lie, in a slot
or in the mapped file, without a copy. It shows how a Rust engine embeds the
runtime crate directly.
