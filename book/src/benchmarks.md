# Benchmarks

Every number on this page was measured on one machine, with the model,
command line and versions next to it. Other machines, drives and models
will give other numbers. Decode speed is from `hotset-generate`'s JSON
report; peak working set is the process's, as the operating system reports
it.

## Setup

| | |
|---|---|
| CPU | 16-core desktop CPU with AVX2 |
| RAM | 64 GB |
| GPU | entry-level 4 GiB GPU on PCIe 3.0 x16 (GPU runs only) |
| Disk | consumer NVMe SSD |
| OS | Windows (native runs); a Linux container with cgroup v2 under Docker (memory-limit runs) |
| llama.cpp | `d8123504` (b12992 for Qwen4-35B-A3B), built the same way for stock and hotset runs |
| Models | `gpt-oss-20b-MXFP4.gguf` from ggml-org/gpt-oss-20b-GGUF (commit 41e8a94d), 12.1 GB; Qwen3-30B-A3B Q4_K_M, 18.6 GB (48 blocks of 128 experts, top-8); OLMoE-1B-7B-0125-Instruct Q4_K_M from allenai/OLMoE-1B-7B-0125-Instruct-GGUF, 4.2 GB (16 blocks of 64 experts, top-8); DeepSeek-V2-Lite-Chat Q4_K_M from mradermacher/DeepSeek-V2-Lite-Chat-GGUF, 10.4 GB (26 MoE blocks of 64 experts, top-6); Mixtral-8x7B-Instruct-v0.1 Q4_K_M from mradermacher/Mixtral-8x7B-Instruct-v0.1-GGUF, 28.4 GB (32 blocks of 8 experts, top-2); Qwen4-35B-A3B UD-Q4_K_M, 35 GB, and Qwen4-35B-A3B-Uncensored Q4_K_M from OpenUncensored, 36.0 GB (see their sections) |

Plans were made from traces captured with `hotset capture` (36 prompts in
6 domains, 128 tokens each) and split with `hotset split --every 5`. The
benchmark prompt is not part of any trace.

## Under a memory limit

The runs ran in Docker containers started with `--memory=M --memory-swap=M`,
which counts the page cache against the limit. Model and pack lived on the
VM's ext4 disk (about 5 GB/s with io_uring per `hotset probe`). Each run
dropped the page cache, then ran

```sh
hotset-generate -m MODEL -t 16 -n 128 \
    -p "A train leaves at 9:40 and travels 312 km at 78 km/h. When does it arrive? Explain step by step." \
    [--pack PACK --plan PLAN --hw hw.toml]
```

Plans were made for each limit with
`plan --planner greedy --fast ram --slow ssd --semantics fetch` on the
probed profile. Every run produced the tokens of the unlimited stock run.

### gpt-oss-20b

hotset 2a070d2 (stock runs 384270d); plans evolved further with
`evolve --generations 40 --seed 0`. Stock ran once per limit, hotset three
times; the table gives the range.

| memory limit | stock llama.cpp, tok/s | hotset, tok/s | plan budget |
|---|---|---|---|
| none | 8.49 | 3.33 to 3.57 | 1600M |
| 8 GB | 1.08 | 5.26 to 5.60 | 4096M |
| 6 GB | 0.32 | 4.12 to 4.35 | 2560M |
| 5 GB | 0.32 | 2.80 to 3.60 | 1600M |

Under a limit, stock llama.cpp pages expert weights back in from the model
file on almost every token. A budget too large for the limit (4096M under 6 GB,
2560M under 5 GB) evicts the dense weights instead; both ran at 0.42 tok/s
(370ddd6). `hotset-generate` now warns about such a plan at load.

### Qwen3-30B-A3B

hotset 49088dc, greedy plans without `evolve` (the unlimited run used the
4096M plan).

| memory limit | stock llama.cpp, tok/s | hotset, tok/s | hotset `--prefetch`, tok/s | plan budget |
|---|---|---|---|---|
| none | 6.11 | 4.19 | | 4096M |
| 8 GB | 0.158 | 4.26, 4.28 | 4.37 | 4096M |
| 6 GB | 0.089 | 3.76, 3.80 | 3.79 | 2560M |
| 5 GB | 0.089 | 3.40, 3.48 | 3.39 | 1600M |

### OLMoE, DeepSeek-V2-Lite and Mixtral

`hotset-generate` built at hotset b4cefa8; plans from `hotset auto` at
hotset be4fd27, which reserves the KV cache, on the captured trace, which
it evolves: OLMoE with `--budget 1024M` and `--budget 512M`,
DeepSeek-V2-Lite with `--memory 6G` and `--memory 4G`, which sized the
budgets at 2.34 GiB and 346 MiB, Mixtral with `--memory 16G` and
`--memory 12G`, which sized them at 7.08 GiB and 3.08 GiB. Two runs each,
one stock run for Mixtral, which took 12 to 14 minutes.

| model | memory limit | stock llama.cpp, tok/s | hotset, tok/s | plan budget | hit rate |
|---|---|---|---|---|---|
| OLMoE | none | 23.98 | | | |
| OLMoE | 3 GB | 0.43, 0.58 | 6.94, 9.25 | 1024M | 60.6 % |
| OLMoE | 2 GB | 0.32, 0.32 | 7.32, 7.67 | 512M | 43.8 % |
| DeepSeek-V2-Lite | none | 11.25 | | | |
| DeepSeek-V2-Lite | 6 GB | 0.27, 0.28 | 3.68, 4.03 | 2.34 GiB | 45.2 % |
| DeepSeek-V2-Lite | 4 GB | 0.16, 0.18 | 2.25, 2.87 | 346 MiB | 13.2 % |
| Mixtral 8x7B | 16 GB | 0.17 | 0.68, 0.72 | 7.08 GiB | 38.7 % |
| Mixtral 8x7B | 12 GB | 0.15 | 0.55, 0.61 | 3.08 GiB | 19.3 % |

Mixtral routes almost uniformly over its 8 experts per block, so its
plans hit only somewhat more often than the share of experts they keep
(28 % and 12 %), and every token still reads gigabytes of misses. hotset reads
them directly instead of paging the whole model back in, which still made
decode about four times faster than stock.

This DeepSeek-V2-Lite file has no MLA metadata (`key_length_mla`), so
llama.cpp runs it without MLA and its KV cache holds 1.05 GiB at the default 4096
tokens of context. Plans that left no room for it ran at 0.71 to 0.91
tok/s under the same limits, with hit rates up to 61 %: the dense weights
were evicted. `auto` and the load-time warning now reserve the KV cache.

### Qwen4-35B-A3B

Qwen4-35B-A3B UD-Q4_K_M from unsloth/Qwen4-35B-A3B-GGUF, two files,
35 GB (40 MoE blocks of 256 experts, top-8, plus one multi-token
prediction block llama.cpp does not run). The pinned llama.cpp does not
know this architecture, so stock and hotset ran on llama.cpp b12992
(`a274a39`) with the same glue, 64 tokens instead of 128. The trace came
from `hotset-generate --trace` on the 36 prompts, merged with
`hotset merge`. Plans from `hotset auto --memory M` at hotset d2041c5,
which sized the budgets at 3.95 GiB, 1.95 GiB and 974 MiB. hotset ran
twice per limit, stock once.

| memory limit | stock llama.cpp, tok/s | hotset, tok/s | plan budget | hit rate |
|---|---|---|---|---|
| 8 GB | 0.136 | 4.24, 4.21 | 3.95 GiB | 70.2 % |
| 6 GB | 0.080 | 4.00, 4.00 | 1.95 GiB | 60.1 % |
| 5 GB | 0.086 | 3.61, 3.50 | 974 MiB | 47.9 % |

The model is larger than the VM's memory, so stock llama.cpp pages
weights in on every token even without a limit. Every dense matrix of
this quantization is Q8_0, about 2.2 GiB read per token beside the
routed experts; that read bounds decode, which is why the hit rate moves
the speed little. Plans with 1024M and 1600M under 5 GB ran as fast as
the 974 MiB plan; a 2048M plan ran at 0.21 tok/s with the dense weights
evicted.

### What the profile adds

The same budgets spent three ways, on Qwen3-30B-A3B in the runs above: on
whole blocks at the end of the model (the `pin blocks N+` baseline that
`plan` prints), on the experts the trace selects most (`greedy`), and on
the evolved per-layer cache. Hit rates are measured over the 52062 expert
requests of each run.

| memory limit | plan | tok/s | hit rate |
|---|---|---|---|
| 6 GB | blocks 42+ pinned, 2560M | 3.18, 3.20 | 12.4 % |
| 6 GB | greedy, 2560M | 3.76, 3.80 | 38.9 % |
| 6 GB | evolved, 2560M | 3.84 to 4.47 (4 runs) | 60.2 % |
| 5 GB | blocks 44+ pinned, 1600M | 3.08, 3.08 | 8.2 % |
| 5 GB | greedy, 1600M | 3.40, 3.48 | 27.8 % |
| 5 GB | evolved, 1600M | 3.96, 3.96 | 49.9 % |

All runs produced the same tokens. The planner predicted 66.5 % and 54.4 %
hits for the evolved plans on the held-out trace.

## Against Ollama

Ollama 0.40.21 (Docker image `ollama/ollama`, digest `8079c3b9ed3c`) on
the same Docker VM as the memory-limit runs, CPU only. Models were
created from the same GGUF files with `temperature 0`, `seed 0`,
`num_predict 64`, `num_thread 16`, `num_ctx 4096` and `num_gpu 0`, and
run with
`ollama run --verbose` on the train prompt; the table gives Ollama's eval
rate. hotset 7959e1b, llama.cpp b12992, `hotset-generate -t 16 -n 64`.
Each limited run started with a dropped page cache; the server container
had the same `--memory` limit as the hotset runs.

Qwen3-30B-A3B Q4_K_M:

| memory limit | Ollama, tok/s | hotset-generate, tok/s |
|---|---|---|
| none | 8.15 to 11.04 (5 runs) | 7.53 to 10.54 without a plan (9 runs), 9.69 and 9.90 with every expert in slots |
| 16 GB | did not start (server killed) | 6.75 (`hotset auto --memory 16G` plan) |
| 12 GB | did not start (server killed) | 4.96 (`hotset auto --memory 12G` plan) |
| 8, 6, 5 GB | did not start (killed, or load timed out after 585 s) | see the Qwen3-30B-A3B table above |

Without a limit both run the same ggml kernels, and the spread between
runs on the shared VM is larger than the difference. Ollama loads the
whole model, including a 13.4 GB repacked copy of the weights, before it
answers: 30 to 47 s of load, 36 to 55 s until the answer was complete.
`hotset-generate` maps the model and answered in 23 to 25 s, container
start included. Under a limit, the repacked copy is anonymous memory the
limit cannot evict, so Ollama's server was killed while loading.

Qwen4-35B-A3B UD-Q4_K_M (35 GB) does not fit the VM. Ollama refused to
load it under 8 and 5 GB ("unable to fit model into system memory"); a
load without a limit exhausted the VM's memory. hotset runs it at the
speeds in the Qwen4-35B-A3B table above.

## Without a memory limit

When the whole model fits in the page cache, stock llama.cpp is faster:
every hotset miss is a read from disk, while stock reads from RAM. What
hotset buys there is memory.

Native Windows, pack on the NVMe SSD, 16 threads.

| model | run | tok/s | peak working set |
|---|---|---|---|
| gpt-oss-20b, 512 tokens | stock llama.cpp | 8.63 | 11.53 GB |
| gpt-oss-20b, 512 tokens | hotset, evolved 1600M plan | 3.57 | 4.71 GB |
| Qwen3-30B-A3B, 64 tokens | stock llama.cpp | 8.31 | 12.27 GB |
| Qwen3-30B-A3B, 64 tokens | hotset, greedy 4G plan | 4.84 | 6.69 GB |
| Qwen3-30B-A3B, 64 tokens | hotset, greedy 4G plan, `--prefetch` | 5.27 | 6.69 GB |

gpt-oss: hotset 0.1.0, prompt "Write a detailed tutorial on implementing a
B-tree in C, with code.", tokens identical to stock; 77.7 s of the 143.2 s
decode were synchronous reads. Qwen: hotset 49088dc, prompt "Explain how a
hash map works.", one run each, identical tokens.

## Speculative decoding

`hotset-speculate` (see [Running](guide/running.md#speculative-decoding))
against `hotset-generate`, both built from hotset 9e1e49a against
llama.cpp b12992, in the Linux container on the Docker VM. Each prompt
went through the chat template; 256 tokens, `-t 16`. The speculate column
is the tool's own "decoded ... speed" line, which also counts the tokens
accepted past `-n` (321 on the code prompt).

```sh
hotset-generate -m qwen.gguf -p "$(cat PROMPT)" -n 256 -t 16 [--pack ... --plan ... --hw ...]
hotset-speculate -m qwen.gguf -f PROMPT -n 256 -t 16 -c 4096 --temp 0 -nr \
    --spec-type ngram-mod [--pack ... --plan ... --hw ...]
```

Qwen3-30B-A3B Q4_K_M with two prompts. The "code" prompt is 70 lines of
Rust with the request to add doc comments, so the answer repeats the
input. The "train" prompt is the train question, so the answer is free
reasoning. Only the code prompt ends in ` /no_think`. Two runs each:

| run | prompt | hotset-generate, tok/s | hotset-speculate, tok/s |
|---|---|---|---|
| stock, no limit, warm cache | code | 7.29, 7.85 | 28.63, 30.82 |
| stock, no limit, warm cache | train | 10.03, 9.97 | 9.82, 9.64 |
| hotset greedy 4G plan, 8 GB limit, cold cache | code | 2.00, 2.37 | 8.46, 6.83 |
| hotset greedy 4G plan, 8 GB limit, cold cache | train | 3.30, 2.40 | 2.72, 2.99 |

On the code prompt every draft was accepted (285 of 285), and the tokens
were identical to `hotset-generate` over all 256. Under the limit, misses
fell from 91598 to 31210, because a checked batch reads each routed expert
once for all its tokens. On the train prompt no draft was made, and the
speed difference is within the spread between runs. That output parted
from `hotset-generate`'s at token 74 in every run, with and without
hotset, because the two tools evaluate the prompt in different batch
shapes.

Qwen4-35B-A3B UD-Q4_K_M with its own MTP block
(`--spec-type draft-mtp --spec-draft-n-max 1`), auto plans as in its
table above, train prompt, 64 tokens, cold cache. These runs used the
prototype of `hotset-speculate` at hotset 1b90e77, which differs only in
how it takes the hotset options:

| memory limit | hotset-generate, tok/s | with MTP, tok/s |
|---|---|---|
| 8 GB | 3.79, 3.81, 3.10, 3.81 | 4.27, 4.07, 4.13 |
| 6 GB | 3.59, 2.97, 3.27, 3.30 | 4.18, 4.25 |
| 5 GB | 3.33, 2.33, 2.27, 3.23 | 3.75, 4.21 |

The MTP block's drafts were accepted 88 to 91 % of the time; drafting 2 or 3
tokens was not faster than 1. Misses per token stayed about the same, since
checking two tokens touches about twice the experts. The gain comes from
reading the dense weights once per two tokens. The tokens matched
`hotset-generate` for the first 64; a 256-token run parted at token 180.
`hotset-speculate` 9e1e49a ran 5.12 tok/s at 8 GB (one run).

Qwen4-35B-A3B again, 256 tokens on both prompts, 8 GB limit, cold cache,
hotset bdb1dd4, two runs each. `--spec-type` takes a list; the first
source that drafts wins, so `ngram-mod,draft-mtp` drafts from n-grams
when the answer repeats the prompt and from the MTP block otherwise.
Runs with MTP add `--spec-draft-n-max 1`:

| tool, drafts | plan | code, tok/s | train, tok/s |
|---|---|---|---|
| hotset-generate | 8 GB auto | 3.86, 3.86 | 4.31, 4.39 |
| hotset-speculate, `ngram-mod` | 8 GB auto | 12.61, 12.11 | 4.14, 4.18 |
| hotset-speculate, `draft-mtp` | 8 GB auto | 0.57, 0.59 | 5.55, 5.53 |
| hotset-speculate, `ngram-mod,draft-mtp` | 8 GB auto | 5.30, 2.63 | 5.69, 5.66 |
| hotset-speculate, `draft-mtp` | 6 GB auto | 4.58, 4.50 | 4.98, 4.93 |
| hotset-speculate, `ngram-mod,draft-mtp` | 6 GB auto | 11.65, 11.10 | 4.56, 4.68 |

With MTP and the 8 GB plan, the code prompt's longer context ran out of
memory: the target model spent 405 ms per checked token against 31 ms
with n-gram drafts, and the same run without a limit decoded 5.24 tok/s.
The MTP block's experts, 528 MiB of its 576 MiB, are not in the pack and
come from the mapped model file, outside that plan's budget. hotset
cd7d74b counts the block: `hotset auto --memory 8G --mtp` (since 0.4.0
`hotset auto --memory 8G` without the flag) planned
3.40 GiB of experts instead of 3.95 GiB, and the same runs, two each,
gave:

| tool, drafts | plan | code, tok/s | train, tok/s |
|---|---|---|---|
| hotset-speculate, `draft-mtp` | 8 GB auto, MTP counted | 5.01, 4.60 | 5.51, 5.39 |
| hotset-speculate, `ngram-mod,draft-mtp` | 8 GB auto, MTP counted | 11.91, 11.50 | 5.46, 5.47 |

All `hotset-speculate` runs on the code prompt produced the same tokens,
but they part from `hotset-generate`'s at the first token after the empty
think block. Stock llama.cpp without hotset parts at the same token, so
the batch shape of the 729-token prompt causes it, not placement.

A separate draft model did not pay off. Qwen3-0.6B Q8_0 drafting for
Qwen3-30B-A3B (`--spec-type draft-simple -md qwen3-0.6b-q8_0.gguf
--spec-draft-n-max 8`, hotset b308562, stock, no limit, warm cache)
decoded 7.67 and 8.00 tok/s on the train prompt (59 % of drafts
accepted) and 9.55 and 10.67 tok/s on the code prompt (95 %), against
about 10 and 30 tok/s above. With 3B active parameters the target model
is cheap per token, so a 0.6B draft costs too much, and checking a batch
of drafts reads more distinct experts than one token does.

## Read-ahead

`--prefetch` reads the experts the next block's router predicts while the
current block computes. It covered 64 % of the misses on gpt-oss and cut
synchronous read time by about 60 %, but decode gained little:

| run | without | with `--prefetch` |
|---|---|---|
| gpt-oss-20b, 2560M plan, 6 GB limit (1f09af4) | 4.11, 4.14 | 4.28, 4.29 |
| gpt-oss-20b, native, no limit | 4.51, 4.57 | 4.92, 4.64 |
| Qwen3-30B-A3B, native, no limit | 4.84 | 5.27 |

Reading in the background slows compute almost as much as it saves: stock
llama.cpp with the model in RAM dropped from 8.63 to 4.95 tok/s while
another process read the pack. `hotset simulate --prefetch 0.64`, which
does not model that contention, predicted 5.76 to 7.10 tok/s.

## GPU

`hotset-generate --gpu` with a CUDA build, gpt-oss-20b, native Windows,
driver 610.88, CUDA 13.5, hotset 87f3ef7, the prompt and 128 tokens of the
memory-limit runs:

| run | tok/s | peak working set |
|---|---|---|
| hotset `--gpu`, 256M plan | 2.11 | 3.63 GB |
| hotset `--gpu`, 640M plan | 2.36 to 2.42 | 4.01 GB |
| hotset on the CPU, 256M plan | 2.70 | 3.38 GB |
| hotset on the CPU, 640M plan | 3.00 | 3.76 GB |
| stock `--gpu --cpu-moe` | 10.80 | 10.98 GB |

On this GPU the path is slower than hotset on the CPU: every miss also
crosses PCIe (19.7 s of the 52.2 s decode at 640M). Tokens differ from stock
`--gpu --cpu-moe` after 48 tokens because llama.cpp's CUDA and CPU expert
kernels round differently.

### Dense layers on the GPU, experts in RAM

`hotset-speculate` with a CUDA build of llama.cpp b12992, native Windows,
driver 610.88, CUDA 13.5, hotset 0.4.0 plus the `--fit` changes listed as
unreleased in the changelog, Qwen4-35B-A3B-Uncensored Q4_K_M from
OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF (36.0 GB, no MTP block):
`-c 4096 -t 16 -n 128 --temp 0 --spec-type ngram-mod`, prompt "Explain how
a hash map works.", which drafts nothing. The 16G plan is `hotset auto
--memory 16G` on traces of 24 prompts; its pack is on the NVMe SSD.

| run | GPU layers | tok/s | expert hits |
|---|---|---|---|
| stock, `-ngl 0` | 0 | 5.03 | |
| stock, `--fit` default margin (1024 MiB) | 26 / 41 | 7.91 | |
| stock, `--fit-target 512` | 36 / 41 | 11.71 | |
| stock, `--fit-target 256` | 41 / 41 | 14.55 | |
| hotset, 16G plan, `-ngl 0` | 0 | 5.16 | 96.9 % |
| hotset, 16G plan, `--fit-target 256` | 41 / 41 | 13.82 | 96.8 % |

With every layer's dense weights on the GPU (2.0 GiB, plus 0.3 GiB of
compute buffer and 0.1 GiB of KV cache), the CPU reads only the routed
experts. The 16G plan keeps 97 % of them in RAM and reads the rest from
the SSD (0.95 s of the 9.3 s decode). Tokens on the CPU are identical to
stock; with layers on the GPU they part from stock after 26 to 45 tokens,
as stock with an evaluation callback that only observes the routing nodes
also does: splitting the GPU graph changes its rounding. How many layers
`--fit` places depends on the VRAM the desktop holds at the time.

## candle example

Qwen3-30B-A3B Q4_K_M, 4G greedy fetch plan (1500 experts), hotset 332c174,
candle 0.11.1, Rust 1.100.0, native Windows,
`hotset-candle --prompt "Explain how a hash map works." -n 64`; both runs
produced the same 64 tokens:

| run | tok/s | peak working set |
|---|---|---|
| hotset slots, 4G plan | 3.23 to 3.34 | 7.76 GiB |
| model file, memory-mapped | 3.98 to 4.64 | 12.96 GiB |

The slot run hit 57.5 % of expert requests. About 1.2 GiB of either working
set is the token embedding, which the example keeps as f32.

## Prediction against measurement

### Static placement in llama.cpp

The 4 GiB GPU, llama.cpp b12728 (win-cuda-12.4), gpt-oss-20b. The profile was
calibrated on `llama-bench -p 0 -n 128 -r 5 -t 16 -ngl -1 -ncmoe N` for
N = 24 and 22 only (11.20 and 13.01 tok/s, 0.58 to 0.63 of the uncalibrated
prediction). Plans with three and four expert blocks on the GPU were then
predicted at 12.34 to 13.45 and 12.78 to 13.92 tok/s; their exported `-ot`
arguments, run with the same flags, measured 13.03 and 13.85 tok/s. Two
runs of N = 20 gave 14.09 and 13.55, so runs on this machine drift by
about 4 %.

### Reads

`hotset replay-io` with the evolved gpt-oss plan on the held-out trace
(2089 decode tokens, depth 16, hotset 0.1.0, native Windows, pack on the
NVMe SSD) read 1016 GiB in 250.3 s against a predicted 236.1 s
(1.060×) with the overlapped backend, and in 254.3 s with the thread pool.
The greedy plan read 1.51 TiB in 374.2 s against 347.7 s (1.076×).

### Decode

Uncalibrated predictions count bytes over bandwidth and treat compute as
reading the weights from RAM, so they overestimate decode speed. `hotset
calibrate-compute` sets the rate a tier computes from a run with every
expert in memory: gpt-oss-20b with every expert pinned decoded at 6.587
tok/s without a limit (Docker, hotset 0.1.0, the memory-limit command
line), which gave 17.11 GB/s. The evolved gpt-oss plans' predictions on
the held-out trace, against the runs under a limit above:

| plan | uncalibrated | calibrated | measured |
|---|---|---|---|
| 4096M (8 GB) | 7.31 | 5.25 | 5.26 to 5.60 |
| 2560M (6 GB) | 5.89 | 4.47 | 4.12 to 4.35 |
| 1600M (5 GB) | 4.88 | 3.87 | 2.80 to 3.60 |

Record measured runs with `hotset calibrate --predicted` to get the ratio
next to every prediction.
