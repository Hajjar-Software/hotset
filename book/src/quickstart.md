# Quick start

This walk-through runs a MoE model that does not fit in RAM with llama.cpp,
keeping the experts your workload uses within a fixed memory budget. It
needs `hotset` built with the `capture` feature, `hotset-generate` and
`hotset-speculate`; see
[Installation](installation.md).

Steps 2 to 4 also run as one command once you have a trace (without
`--trace`, `auto` plans for uniform routing, which runs at once but hits
less than a plan from your prompts):

```sh
hotset auto --model model.gguf --trace own.hst --dir /mnt/nvme/hotset
```

`auto` probes the drive holding `--dir`, splits the trace, plans a budget
that fits the memory available now, evolves the plan, writes the pack and
prints the `hotset-speculate` command that runs it, and on the `serve:`
line the `hotset-server` command that serves it over HTTP (see
[Serving](guide/running.md#serving)). The command drafts
tokens from n-grams of the context, and for a model with a multi-token
prediction block, such as Qwen4-35B-A3B, also with that block, which the
budget then leaves room for (see [Speculative decoding](guide/running.md#speculative-decoding)).
Its text can part from `hotset-generate`'s after some tokens because the
two evaluate in other batch shapes; `hotset-generate` with the same
`--pack`, `--plan` and `--hw` gives the plain greedy output. The budget
leaves room for the dense weights, staging, 1 GiB for the engine and the
KV cache, which the model's metadata sizes for a 4096-token context;
`--context` sets another, and the printed command passes it as `-c`. If
the whole model fits in memory beside the KV cache and 1 GiB, it plans
nothing and prints the command without hotset's options: a model that
fits needs no placement, only the drafts. Pass `--memory 6G` to plan for a container limit or another machine, or
`--budget` to choose the budget yourself. It writes `hw.toml`,
`train.hst`, `holdout.hst`, `plans/gen0.json`, `plans/gen1.json` (when
evolving improves the plan), the pack and `auto.json` (the printed
commands as argument lists, the plan and its predicted speed) into
`--dir`, and a later run reuses the profile and a pack of the same model. The steps below show what
it does.

## 1. Record how the model routes

Write a few dozen prompts like the ones you will run, one JSON object per
line:

```json
{"prompt": "Explain how a hash map works.", "domain": "code"}
{"prompt": "Summarize the causes of the French Revolution.", "domain": "history"}
```

Let the model answer them and record the experts it selects, then hold out
every fifth prompt of each domain to check the plan on prompts it was not
built from:

```sh
hotset capture --model model.gguf --prompts prompts.jsonl --out own.hst
hotset split own.hst --every 5 --train train.hst --holdout holdout.hst
hotset analyze train.hst
```

`analyze` shows how much each layer reuses its experts. The more skewed the
routing, the more a small budget can hold.

## 2. Measure the disk

Point `probe` at a directory on the drive that will hold the expert pack:

```sh
hotset probe --dir /mnt/nvme --out hw.toml
```

It measures RAM bandwidth and the SSD's direct-read throughput at several
request sizes and queue depths, and writes them to a hardware profile.

## 3. Plan a budget

Choose how many bytes of RAM the experts may use. The budget covers routed
experts only; dense weights, the KV cache and staging come on top. Then
plan, and evolve the plan into a per-layer cache:

```sh
hotset plan --model model.gguf --hw hw.toml --train train.hst \
    --holdout holdout.hst --budget 2560M --planner greedy \
    --fast ram --slow ssd --semantics fetch --out plans/gen0.json
hotset evolve --model model.gguf --hw hw.toml --parent plans/gen0.json \
    --train train.hst --holdout holdout.hst --out plans/gen1.json
```

Both commands print the predicted hit rate and decode speed on the
held-out prompts, next to a baseline that spends the same budget on whole
blocks. `evolve` writes the child plan only if it beats its parent.

## 4. Pack and run

Write the expert pack next to the model, on the drive you probed, and
generate:

```sh
hotset pack --model model.gguf --out /mnt/nvme/model.hspack --verify
hotset-generate -m model.gguf -p "Your prompt" -n 256 \
    --pack /mnt/nvme/model.hspack --plan plans/gen1.json --hw hw.toml \
    --trace run.hst
```

`hotset-generate` warns at load when the plan leaves too little memory for
the rest of the model and names a budget that fits. `-t` sets the CPU
threads; without it llama.cpp uses 4. `--trace` records the routing of the
run, which can serve as the training trace of the next plan.

## Choosing a budget

Start from the memory you can give the process and subtract the model's
dense weights decode reads (`dense/token` in `hotset inspect model.gguf`,
or `dense` if it prints no such line), the KV cache, the
runtime's staging and about 1 GiB for the engine; `hotset auto --memory`
does this sum for you. In the
[benchmarks](benchmarks.md), budgets of 4096M, 2560M and 1600M fit memory
limits of 8, 6 and 5 GB for both gpt-oss-20b and Qwen3-30B-A3B.
