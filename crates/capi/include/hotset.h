/* C ABI over the hotset runtime; see crates/capi/src/lib.rs. */
#ifndef HOTSET_H
#define HOTSET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A runtime opened from a model, its expert pack and a plan. */
typedef struct hotset hotset;

/* Where an engine finds the slots of one stacked expert tensor. Expert
 * bytes in slot s start at data + s * stride. */
typedef struct hotset_tensor {
    uint32_t layer;     /* MoE layer index */
    const void *data;   /* this projection of the expert in slot 0 */
    size_t stride;      /* bytes from one slot to the next */
    size_t slots;       /* slot count, staging included */
    uint64_t bytes;     /* bytes of this projection for one expert */
} hotset_tensor;

/* Counters since open. */
typedef struct hotset_stats {
    uint64_t requests;         /* experts requested, over layers and calls */
    uint64_t hits;             /* requests served from a slot */
    uint64_t misses;           /* requests read from the pack */
    uint64_t bytes_read;       /* bytes read from the pack */
    double read_seconds;       /* seconds spent in reads */
    uint64_t tokens_recorded;  /* tokens in the routing trace */
    uint64_t ubatches_skipped; /* micro-batches whose layers routed
                                  different token counts, not traced */
    uint64_t read_ahead;       /* experts read ahead by hotset_prefetch */
    uint64_t read_ahead_used;  /* misses served by an expert read ahead */
    double ahead_wait_seconds; /* seconds routes waited for reads ahead */
} hotset_stats;

/* The message of the last failed call on this thread, "" when none failed.
 * Valid until the next failing call on this thread. */
const char *hotset_last_error(void);

/* Opens a runtime for `model` with experts from `pack` placed as `plan`
 * says; NULL on failure. `hw` is a hardware profile or NULL; with one,
 * reads use the backend it measures fastest on its `ssd` tier.
 * `depth` is the number of reads in flight, 0 for the default.
 * `context` is the engine's context size in tokens, which the memory
 * warning sizes the KV cache for; 0 for 4096. */
hotset *hotset_open(const char *model, const char *pack, const char *plan,
                    const char *hw, size_t depth, size_t context);

/* Why decode may run slowly, such as too little memory beside the plan's
 * slots, staging, dense weights and KV cache, or a plan scored for another
 * engine, one line per finding, or NULL
 * when nothing was found at open. The text lives as long as the handle. */
const char *hotset_warning(const hotset *h);

/* Sets `*warning` to what hotset_warning would report for a hotset_open
 * with the same arguments, or NULL, without allocating the slots: 0 on
 * success, -1 on failure with `*warning` untouched. With `mtp` nonzero the
 * memory warning also counts the model's MTP blocks, which an engine
 * drafting with them keeps resident. Call it first so a plan too large for
 * the machine is reported before its slots exhaust memory. The text stays
 * valid until the next hotset_check on this thread. */
int hotset_check(const char *model, const char *pack, const char *plan,
                 size_t context, int mtp, const char **warning);

/* Closes a handle; NULL is ignored. No tensor may still point at its slots
 * when the engine computes. */
void hotset_close(hotset *h);

/* Fills `out` for the stacked expert tensor `name`
 * (blk.N.ffn_{gate,up,gate_up,down}_exps.weight): 1 when it is one, 0 when
 * not, -1 on bad arguments. */
int hotset_find_tensor(const hotset *h, const char *name, hotset_tensor *out);

/* Makes the experts block `block` routed resident and writes the slot of
 * each id to `slots`: 0 on success, -1 on failure or no ids. `ids` holds
 * `k` expert ids for each of `n_tokens` tokens, token-major; `slots` has
 * room for as many. The slots stay valid until the next hotset_route. Not
 * thread-safe per handle. */
int hotset_route(hotset *h, uint32_t block, const int32_t *ids, size_t k,
                 size_t n_tokens, int32_t *slots);

/* Starts reading the experts `ids` (n values) of block `block` that are
 * not resident, so its next hotset_route finds them: 0 on success, -1 on
 * failure. Returns before the reads finish; the next route for any block
 * waits for them. Slots from earlier routes stay valid. Duplicates are
 * fine; at most the plan's staging count is read. Not thread-safe per
 * handle. */
int hotset_prefetch(hotset *h, uint32_t block, const int32_t *ids, size_t n);

/* Fills `out` with the counters since open: 0 on success, -1 on NULL. */
int hotset_read_stats(const hotset *h, hotset_stats *out);

/* Writes the tokens routed since open as an .hst trace, once 65536 were
 * routed only the newest 32768 or more: 0 on success, -1 on failure. Ends
 * the current micro-batch, so call it between decodes. */
int hotset_trace_write(hotset *h, const char *file);

#ifdef __cplusplus
}
#endif

#endif /* HOTSET_H */
