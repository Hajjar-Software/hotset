# hotset for Python

Python bindings to [hotset](https://github.com/Hajjar-Software/hotset)'s simulator
and planner: replay a routing trace against cache policies, plan which
Mixture-of-Experts experts stay in fast memory for a byte budget, and evolve
a plan into a per-layer cache.

```sh
pip install hotset
```

```python
import hotset

# Compare cache policies for a 2.5 GB fast tier, timed on a hardware profile.
report = hotset.simulate("train.hst", "model.gguf", 2_560_000_000, hw="hw.toml")
for row in report["policies"]:
    print(row["policy"], row["hits"] / row["requests"])

# Plan a placement and score it on held-out routing.
plan = hotset.plan("model.gguf", "hw.toml", "train.hst", 2_560_000_000,
                   holdout="holdout.hst", planner="greedy", semantics="fetch")
```

Traces (`.hst`), hardware profiles (`hw.toml`) and plans are the files the
`hotset` command-line tool writes; `cargo install hotset` installs it. Every
function returns plain dictionaries and lists and raises `hotset.HotsetError`
with the file and the cause when an input is wrong.

Documentation: <https://hajjar-software.github.io/hotset/>

Licensed under either of Apache License 2.0 or MIT, at your option.
