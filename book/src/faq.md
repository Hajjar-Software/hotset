# FAQ and limitations

## When does hotset help?

When a MoE model does not fit in the memory the inference process may use:
a container or VM memory limit, a machine shared with other work, or a model
larger than RAM. Then stock llama.cpp pages expert weights in from the
model file on almost every token, and a plan that keeps the experts your
workload uses within a fixed budget decodes many times faster. See
[Benchmarks](benchmarks.md).

## When does it not help?

When the whole model fits in RAM and the page cache may keep it there.
Stock llama.cpp then serves every expert from memory, and hotset, which
reads every miss from disk, is slower (about 3.5 to 5 tok/s against 6 to
9 tok/s in the benchmarks). What hotset buys in that case is memory: about
half the peak working set. `hotset auto` checks this and prints a
`hotset-speculate` command without a plan when the model fits.

What does help in that case is speculative decoding with
`hotset-speculate`. When the answer repeats the prompt (code edits,
refactors, quoting summaries), n-gram drafts let the model check several
tokens per weight read: 3 to 4x on the benchmark's code prompt, with or
without a memory limit. On free text it changes nothing. On Qwen4-35B-A3B,
whose MTP block drafts on any text, free text gained 12 to 29 %; under a
memory limit, `hotset auto` plans room for the block. `hotset auto` prints
a command that drafts this way, whether the model fits or not. See
"Speculative decoding" on the [benchmark page](benchmarks.md#speculative-decoding).

Dense models gain nothing; there are no experts to place.

## Is it faster than Ollama or vLLM?

Against Ollama 0.40.21 on CPU (see "Against Ollama" on the benchmark
page): when the model fits in memory, decode speed is the same within the
noise of the runs, and `hotset-generate` answers sooner because it does
not load the whole model first. When it does not fit, Ollama did not start
under any limit from 16 GB down to 5 GB for Qwen3-30B-A3B and refused
Qwen4-35B-A3B, while hotset ran both at 3.4 to 6.8 tok/s. vLLM and SGLang
target GPUs and are not compared.

## Does hotset change what the model generates?

No. Routing comes from the model, and hotset only decides where expert
bytes live. Every benchmark run produced the same tokens as stock llama.cpp
on the same build. Two exceptions come from the engines, not from
placement: llama.cpp's CUDA and CPU kernels round differently, and candle
and llama.cpp part after some tokens for the same reason. `hotset-speculate`
evaluates in other batch shapes than `hotset-generate` and can part from it
after some tokens, with or without hotset.

## Which models are supported?

GGUF models whose MoE blocks store experts as stacked tensors
(`ffn_{gate,up,down}_exps` or `ffn_gate_up_exps`). Measured end to end:
gpt-oss-20b, Qwen3-30B-A3B, Qwen4-35B-A3B, OLMoE-1B-7B, DeepSeek-V2-Lite
and Mixtral 8x7B. Mixtral routes almost uniformly over its 8 experts per
block, so a plan hits only somewhat more often than the share of experts it keeps;
under 12 and 16 GB it still decoded about four times faster than stock
llama.cpp, at 0.55 to 0.72 tok/s. `hotset capture` finds
the routing node by its name in llama.cpp's graph; `--dump-node-names`
helps add architectures that name it differently.

## How accurate are the predictions?

Uncalibrated predictions count bytes over bandwidth and treat compute as
reading the weights from RAM, which overestimates decode speed: the evolved
gpt-oss-20b plans were predicted at 7.31, 5.89 and 4.88 tok/s and measured
at 5.26 to 5.60, 4.12 to 4.35 and 2.80 to 3.60. With the compute rate set
by `hotset calibrate-compute` from a run with every expert in memory, the
same plans were predicted at 5.25, 4.47 and 3.87. Read times predicted by the
profile were within 8 % of `replay-io`'s measurements. Record measured runs
with `hotset calibrate --predicted` to see the ratio next to every
prediction.

## Why is read-ahead off by default?

It reads experts in the background while a block computes, which on the
machines measured slowed compute almost as much as it saved. The gain was
at most 9 %.

## Does a GPU help?

It depends on the program. With a GPU build of llama.cpp,
`hotset-speculate` and `hotset-server` put the dense layers on the GPU
with llama.cpp's `--fit` and keep the experts in host memory, where
hotset's plan serves them. On the 4 GiB GPU over PCIe 3.0 that was
measured, this decoded faster than the CPU path. The command `hotset auto`
prints passes `--fit-target 256`, which leaves less VRAM free than
llama.cpp's default and so fits more layers.

`hotset-generate --gpu` keeps hotset's slots in VRAM instead: every miss is
read from disk into RAM and then copied to the GPU, and on the same GPU it
was slower than the CPU path. Use `hotset-speculate` there. GPU runs have
been measured with CUDA only, and a GPU with more VRAM and a faster link
has not been measured. See [GPU](benchmarks.md#gpu) and
[Dense layers on the GPU, experts in RAM](benchmarks.md#dense-layers-on-the-gpu-experts-in-ram)
on the benchmark page.

## What about multi-GPU, batching and serving?

`hotset-server` serves a plan over llama.cpp's OpenAI-compatible HTTP
API, with parallel requests on one loaded model; see
[Serving](guide/running.md#serving). Plans still target single-user decode
with batch 1 on one machine, which is where expert reuse is highest and
memory is tightest: they are made from traces of one request at a time, and
the server's speed with parallel requests has not been measured. Multi-GPU
has not been tested.

## Which platforms?

Continuous integration builds and tests the command-line tool, the runtime
and the Python package on Linux and Windows (x86-64) and macOS (ARM64). The
benchmarks ran on Windows and Linux. Direct reads use
io_uring on Linux and overlapped I/O on Windows when the profile measures
them faster, and a thread pool everywhere else.
