# hotset

**Profile-guided expert placement for Mixture-of-Experts inference on machines
that cannot hold the whole model.**

A Mixture-of-Experts (MoE) model activates only a few experts per layer for
each token, yet every expert has to live somewhere. When the model is larger
than the memory you can give it, most experts sit on an SSD, and every expert
the router asks for that is not in RAM costs a read on the critical path.
Decode speed is then decided by *placement*: which experts stay in fast
memory, and which ones are read when.

hotset decides that placement from how the model actually routes on your
workload:

1. **Record** the experts the model selects on prompts like yours.
2. **Measure** what your RAM and SSD can move.
3. **Plan** which experts stay resident for a given memory budget, and evolve
   the plan into a per-layer cache, with a predicted speed checked on
   held-out prompts.
4. **Run** the model through llama.cpp with the experts served from hotset's
   resident slots and an *expert pack*, a sidecar file that stores each
   expert as one contiguous block.

## When it helps

hotset is for the case where the model does **not** fit in the memory
available to it: a laptop or desktop with less RAM than the model file, a
container with a memory limit, or a machine shared with other work.

On Qwen3-30B-A3B (17.6 GB of experts) in a Docker container limited to 6 GB,
stock llama.cpp decoded 0.089 tokens per second because it pages expert
weights back in from the model file on almost every token. With a hotset plan for
that limit it decoded 3.8 to 4.5 tokens per second, and produced the same
tokens. See [Benchmarks](benchmarks.md) for the hardware, versions and
command lines.

When the whole model fits in RAM, plain llama.cpp is faster: it reads every
expert from memory, while hotset still reads its misses from the SSD. On the
same machine without a memory limit, llama.cpp decoded 8.31 tokens per second
and hotset 4.84 to 5.27, using about half the memory (6.69 GB against
12.27 GB peak).

## What it is not

- **Not an inference engine.** Matrix multiplication, attention and sampling
  stay in the engine. hotset ships an out-of-tree integration for llama.cpp
  and a C API for other engines.
- **Not lossy.** hotset decides where bytes live and when they move. It never
  skips, merges or requantizes experts, and outputs are identical with and
  without it. The pack verifier checks every expert byte against the model.
- **Not a fork.** The llama.cpp integration uses llama.cpp's public eval
  callback and needs no patch.

## Components

| component | what it is | install |
|---|---|---|
| `hotset` | command-line tool: inspect, capture, simulate, plan, evolve, pack | `cargo install hotset` |
| `hotset-generate` | llama.cpp program that runs a model on a plan | [release archive or source](installation.md#llamacpp-integration) |
| `hotset-speculate` | llama.cpp's speculative decoding on a plan (n-gram or MTP drafts) | [release archive or source](installation.md#llamacpp-integration) |
| `hotset-server` | llama.cpp's HTTP server (OpenAI API) on a plan | [release archive or source](installation.md#llamacpp-integration) |
| `hotset-capi` | C library that embeds the runtime in an engine | [C API](c-api.md) |
| `hotset` (Python) | simulator and planner from Python | `pip install hotset` |
| `hotset-*` crates | the same, as Rust libraries | [crates.io](https://crates.io/search?q=hotset) |

hotset is young software. Its file formats carry version numbers and may
change before 1.0.
