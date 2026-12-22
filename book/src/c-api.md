# C API and engine integration

Engines embed the runtime through a C ABI. The `hotset-capi` crate builds
it as a shared library, and
[`crates/capi/include/hotset.h`](https://github.com/Hajjar-Software/hotset/blob/main/crates/capi/include/hotset.h)
declares it.

```sh
cargo build --release -p hotset-capi
# target/release/libhotset_capi.so, libhotset_capi.dylib or hotset_capi.dll
```

## The contract

The engine keeps routing; hotset only decides where expert bytes live. For
each MoE block, after the router has picked its experts:

1. The engine passes the selected expert ids to `hotset_route`.
2. hotset makes those experts resident, reading misses from the pack, and
   returns a slot index for each id.
3. The engine computes the expert matmuls on the slots instead of the
   model's stacked expert tensor, using the slot index where it used the
   expert id.

Router weights, biases and gating still use the original ids, so outputs
are those of the model.

## Flow

```c
#include "hotset.h"

/* Before the slots exist, so a plan too large for the machine is
   reported before their allocation runs out of memory. */
const char *w;
if (hotset_check("model.gguf", "model.hspack", "gen1.json",
                 4096 /* the engine's context size */,
                 0 /* 1 if the engine drafts with the MTP blocks */, &w) != 0) {
    fprintf(stderr, "hotset: %s\n", hotset_last_error());
    return 1;
}
if (w) fprintf(stderr, "hotset: %s\n", w);

hotset *h = hotset_open("model.gguf", "model.hspack", "gen1.json",
                        "hw.toml", 0 /* default read depth */, 4096);
if (!h) {
    fprintf(stderr, "hotset: %s\n", hotset_last_error());
    return 1;
}

/* Once per stacked expert tensor: where its slots live. */
hotset_tensor gate;
hotset_find_tensor(h, "blk.3.ffn_gate_exps.weight", &gate);
/* expert bytes in slot s start at gate.data + s * gate.stride */

/* Per MoE block and micro-batch, after routing: */
int32_t slots[8 * 512];
if (hotset_route(h, 3, ids, 8 /* top_k */, n_tokens, slots) != 0) {
    fprintf(stderr, "hotset: %s\n", hotset_last_error());
}
/* compute expert matmuls on slots[...] instead of ids[...] */

/* Optional: start reading what the next block will likely need. */
hotset_prefetch(h, 4, predicted_ids, n_predicted);

/* After decoding: counters, and the routing as a trace for the next plan. */
hotset_stats s;
hotset_read_stats(h, &s);
hotset_trace_write(h, "run.hst");
hotset_close(h);
```

## Functions

| function | purpose |
|---|---|
| `hotset_open(model, pack, plan, hw, depth, context)` | opens a runtime; `hw` may be `NULL`; a profile must have an `ssd` tier, and reads use the backend it rates fastest there; the memory warning sizes the KV cache for `context` tokens (0: 4096) |
| `hotset_check(model, pack, plan, context, mtp, &warning)` | sets `warning` to what `hotset_warning` would report for the same open, or `NULL`, without allocating the slots; with `mtp` nonzero it also counts the model's MTP blocks, which an engine drafting with them keeps resident; the text stays valid until the next check on this thread |
| `hotset_warning(h)` | why decode may run slowly (too little memory beside the slots, staging, dense weights and KV cache, a plan scored for another engine), or `NULL` |
| `hotset_find_tensor(h, name, out)` | slot layout of a stacked expert tensor (`blk.N.ffn_{gate,up,gate_up,down}_exps.weight`) |
| `hotset_route(h, block, ids, k, n_tokens, slots)` | makes a block's routed experts resident and writes their slots; slots stay valid until the next route; fails on no ids |
| `hotset_prefetch(h, block, ids, n)` | starts reading experts that are not resident; the next route waits for them |
| `hotset_read_stats(h, out)` | requests, hits, misses, bytes and seconds read, read-ahead counters |
| `hotset_trace_write(h, file)` | writes the tokens routed since open as an `.hst` trace; once 65536 were routed, only the newest 32768 or more |
| `hotset_last_error()` | message of the last failed call on this thread |
| `hotset_close(h)` | closes the handle; `NULL` is ignored |

Calls on one handle are not thread-safe. Every function that can fail
returns `NULL` or `-1` and sets the thread's last error.

## llama.cpp integration

[`integrations/llama.cpp`](https://github.com/Hajjar-Software/hotset/tree/main/integrations/llama.cpp)
uses the C API from llama.cpp's eval callback, without patching llama.cpp.
At each `ffn_moe_topk-N` node it routes the ids through hotset; each expert
matmul of block N then reads a slot-id tensor, and the stacked weight
tensor points at the slot array.

```c
#include "hotset_llama.h"

hotset_llama *g = hotset_llama_new(h, n_blocks, /* prefetch */ false);
cparams.cb_eval = hotset_llama_eval;
cparams.cb_eval_user_data = g;
/* ... create the context and decode as usual ... */
if (hotset_llama_error(g)) { /* the graph was stopped; outputs are invalid */ }
hotset_llama_free(g);  /* after freeing every context that used it */
```

Load the model with `use_extra_bufts = false`, so the expert tensors keep
their GGUF layout. For a GPU, keep the expert weights in host memory with a
tensor override for `\.ffn_(up|down|gate|gate_up)_exps\.weight` and call
`hotset_llama_offload(g, model, buft)` before creating the context.
`generate.cpp` in the same directory is a complete program.

Build it against a llama.cpp checkout (tested at b12992, `a274a39`):

```sh
cmake -S integrations/llama.cpp -B build -DLLAMA_CPP_DIR=/path/to/llama.cpp \
    -DHOTSET_CAPI=$PWD/target/release/libhotset_capi.so
cmake --build build --config Release --target hotset-generate
```

On Windows pass `hotset_capi.dll.lib` and put `hotset_capi.dll` next to
`hotset-generate.exe`; on macOS pass `libhotset_capi.dylib`. For `--gpu`,
add `-DGGML_CUDA=ON`. `hotset-speculate` needs llama.cpp b12992; against
older checkouts, such as `d8123504`, pass `-DHOTSET_SPECULATE=OFF`.

## Rust engines

Rust engines can use the
[`hotset-runtime`](https://docs.rs/hotset-runtime) crate directly;
[`examples/candle`](https://github.com/Hajjar-Software/hotset/tree/main/examples/candle)
shows how.
