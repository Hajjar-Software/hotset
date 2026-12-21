#include "hotset_llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

#if defined(__linux__)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

// llama.cpp's list of model tensors (src/llama-model.h, marked internal):
// nothing public reaches the weights before a context is scheduled.
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

namespace {

constexpr char k_topk[]   = "ffn_moe_topk-";
constexpr char k_logits[] = "ffn_moe_logits-";
constexpr char k_biased[] = "ffn_moe_logits_biased-";

// Prompt batches route most experts anyway, and predicting costs
// tokens x experts x embedding multiply-adds per block.
constexpr int64_t k_predict_tokens = 8;

// Block index of a weight named `blk.N.<rest>`, or -1.
int weight_block(const char * name) {
    int block = -1;
    int end   = 0;
    if (std::sscanf(name, "blk.%d.%n", &block, &end) != 1 || end == 0) {
        return -1;
    }
    return block;
}

// Block index of a node named `<prefix>N`, or -1.
template <size_t N> int node_block(const char * name, const char (&prefix)[N]) {
    if (std::strncmp(name, prefix, N - 1) != 0) {
        return -1;
    }
    int block = -1;
    int end   = 0;
    if (std::sscanf(name + N - 1, "%d%n", &block, &end) != 1 || name[N - 1 + end] != '\0') {
        return -1;
    }
    return block;
}

// Whether `t` is the copy ggml's scheduler gives a node on another backend: `<backend>#<name>#<n>`.
bool is_copy_of(const ggml_tensor * t, const ggml_tensor * of) {
    const char * hash = std::strchr(t->name, '#');
    const size_t n    = std::strlen(of->name);
    return hash != nullptr && std::strncmp(hash + 1, of->name, n) == 0 && hash[1 + n] == '#';
}

bool in_host(const ggml_tensor * t) {
    return t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
}

// Rows of floats: a contiguous F32 tensor's own, or a converted copy.
struct floats {
    std::vector<float> copy;
    const float *      data = nullptr;
    size_t             size = 0;
};

// The rows of a 2-d tensor as floats, or false when its bytes are not in
// host memory or ggml cannot convert its type.
bool to_floats(const ggml_tensor * w, floats & f) {
    const auto * traits = ggml_get_type_traits(w->type);
    if (!in_host(w) || w->ne[2] != 1 || w->ne[3] != 1 ||
        (w->type != GGML_TYPE_F32 && traits->to_float == nullptr)) {
        return false;
    }
    f.size = (size_t) (w->ne[0] * w->ne[1]);
    if (ggml_is_contiguous(w) && w->type == GGML_TYPE_F32) {
        f.data = (const float *) w->data;
        return true;
    }
    auto &        out  = f.copy;
    const int64_t cols = w->ne[0];
    out.resize(cols * w->ne[1]);
    for (int64_t r = 0; r < w->ne[1]; ++r) {
        const char * row = (const char *) w->data + r * w->nb[1];
        if (w->type == GGML_TYPE_F32) {
            std::memcpy(&out[r * cols], row, cols * sizeof(float));
        } else {
            traits->to_float(row, &out[r * cols], cols);
        }
    }
    f.data = out.data();
    return true;
}

// Drops the model's own pages of an expert weight hotset serves from its
// slots. On Linux llama.cpp maps the model with MAP_POPULATE, so they were
// all read at load and would stay cached unused. Pages shared with a
// neighbouring tensor are kept.
void release(const ggml_tensor * w) {
#if defined(__linux__) && defined(MADV_PAGEOUT)
    const uintptr_t page  = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t begin = ((uintptr_t) w->data + page - 1) & ~(page - 1);
    const uintptr_t end   = ((uintptr_t) w->data + ggml_nbytes(w)) & ~(page - 1);
    if (end > begin) {
        // Advice only: a failure costs memory, not correctness.
        madvise((void *) begin, end - begin, MADV_PAGEOUT);
    }
#else
    (void) w;
#endif
}

}  // namespace

struct hotset_llama {
    // One projection of a block's experts: host slot u at `host + u * stride`,
    // device unit d at `d * unit + offset` in the pool.
    struct part {
        const char * host;
        size_t       stride, bytes, offset;
    };

    struct block {
        // The routed ids, contiguous, and the slot of each.
        std::vector<int32_t> ids;
        std::vector<int32_t> slots;
        // Experts per token of the last routing, 0 before it.
        int64_t k = 0;
        // Same shape as the routing node, over `slots`; the expert matmuls
        // read it as their ids.
        ggml_tensor slot_ids;
        // The routing node last observed; expert matmuls must read it.
        const ggml_tensor * topk = nullptr;
        // Router weight, `n_expert` rows of the embedding width, and bias as
        // floats, loaded from the first graph that asks for them; a null
        // router means none.
        floats router, bias;
        bool               router_tried = false, bias_tried = false;
        // Router input of the graph being computed, set when its logits
        // node is asked for and cleared once used.
        const ggml_tensor * input = nullptr;
        // On a device: the block's cache slots are units `first` to
        // `first + cached` of the pool, its staging the shared units.
        size_t                first = 0, cached = 0;
        std::vector<part>     parts;
        ggml_backend_buffer_t ids_buffer = nullptr;
    };

    struct weight {
        bool expert;
        hotset_tensor slots;
        // The model's own view, put back when the wrapper is freed.
        void *                data;
        ggml_backend_buffer_t buffer;
        int64_t               ne2;
        size_t                nb2, nb3;
    };

    hotset * h;
    bool     prefetch;
    std::vector<block> blocks;
    std::unordered_map<const ggml_tensor *, weight> weights;
    std::string error;
    // Device slots (hotset_llama_offload): cache slots of every block, then
    // one staging area the blocks share, `unit` bytes each. `pool_bytes`
    // spans the pool for uploads; `holds` is each unit's (block, expert).
    ggml_backend_buffer_t                pool = nullptr;
    ggml_tensor                          pool_bytes{};
    size_t                               unit = 0, staging = 0;
    std::vector<std::pair<int, int32_t>> holds;

    bool fail(std::string message) {
        error = std::move(message);
        return false;
    }

    // Routes the ids the routing node `t` of `block` holds.
    bool route(const ggml_tensor * t, int block) {
        if (block >= (int) blocks.size()) {
            return fail("routing node of block " + std::to_string(block) + " beyond the model");
        }
        if (t->type != GGML_TYPE_I32 || t->ne[2] != 1 || t->ne[3] != 1) {
            return fail(std::string(t->name) + " is not a 2-d I32 tensor of expert ids");
        }
        auto &        b = blocks[block];
        const int64_t k = t->ne[0];
        const int64_t n = t->ne[1];
        b.k = k;
        b.ids.resize(k * n);
        b.slots.resize(k * n);
        const char *      ids = (const char *) t->data;
        std::vector<char> copy;
        if (!in_host(t)) {
            copy.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, copy.data(), 0, copy.size());
            ids = copy.data();
        }
        // The node is a view with strides, e.g. the top-k columns of an argsort.
        for (int64_t i1 = 0; i1 < n; ++i1) {
            for (int64_t i0 = 0; i0 < k; ++i0) {
                std::memcpy(&b.ids[i1 * k + i0], ids + i1 * t->nb[1] + i0 * t->nb[0], sizeof(int32_t));
            }
        }
        // A batch without outputs leaves the last block no rows: llama.cpp
        // drops them before its FFN, so there is nothing to route.
        if (n > 0 && hotset_route(h, (uint32_t) block, b.ids.data(), (size_t) k, (size_t) n, b.slots.data()) != 0) {
            return fail(hotset_last_error());
        }
        if (pool != nullptr) {
            upload(b, block);
        }
        b.slot_ids = *t;
        b.slot_ids.op = GGML_OP_NONE;
        std::memset(b.slot_ids.src, 0, sizeof(b.slot_ids.src));
        b.slot_ids.view_src  = nullptr;
        b.slot_ids.view_offs = 0;
        b.slot_ids.data      = b.slots.data();
        b.slot_ids.nb[0]     = sizeof(int32_t);
        b.slot_ids.nb[1]     = k * sizeof(int32_t);
        b.slot_ids.nb[2]     = b.slot_ids.nb[1] * n;
        b.slot_ids.nb[3]     = b.slot_ids.nb[2];
        b.topk               = t;
        if (pool != nullptr) {
            const size_t size = b.slots.size() * sizeof(int32_t);
            if (b.ids_buffer == nullptr || ggml_backend_buffer_get_size(b.ids_buffer) < size) {
                ggml_backend_buffer_free(b.ids_buffer);
                b.ids_buffer = ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(pool), size);
                if (b.ids_buffer == nullptr) {
                    return fail("cannot allocate the slot ids of block " + std::to_string(block) + " on the device");
                }
            }
            b.slot_ids.buffer = b.ids_buffer;
            b.slot_ids.data   = ggml_backend_buffer_get_base(b.ids_buffer);
            ggml_backend_tensor_set(&b.slot_ids, b.slots.data(), 0, size);
        }
        return true;
    }

    // Copies the routed experts whose device unit holds another expert from
    // hotset's host slots, and turns `slots` into units of the block's view.
    void upload(block & b, int block) {
        for (size_t i = 0; i < b.slots.size(); ++i) {
            const size_t u = (size_t) b.slots[i];
            const size_t d = u < b.cached ? b.first + u : staging + (u - b.cached);
            if (holds[d] != std::make_pair(block, b.ids[i])) {
                for (const part & p : b.parts) {
                    ggml_backend_tensor_set(&pool_bytes, p.host + u * p.stride, d * unit + p.offset, p.bytes);
                }
                holds[d] = { block, b.ids[i] };
            }
            b.slots[i] = (int32_t) (d - b.first);
        }
    }

    // Moves the expert weights into one device buffer: cache slots of each
    // block, then staging for the widest block, which the blocks share since
    // one block's matmuls finish before the next block is routed.
    bool offload(const llama_model * model, ggml_backend_buffer_type_t buft) {
        if (pool != nullptr) {
            return fail("the experts are already on the device");
        }
        struct expert {
            ggml_tensor * w;
            int           block;
            hotset_tensor s;
            size_t        offset;  // in a device unit
        };
        std::vector<expert> experts;
        int64_t             widest = 0;
        // CUDA steps between experts in whole quantization blocks
        // (`nb[2] / ggml_type_size`), so a unit holds a whole number of
        // blocks of every type; parts start at ggml's tensor alignment.
        const size_t        part_align = 128;
        size_t              unit_align = part_align;
        for (const auto & [name, w] : llama_internal_get_tensor_map(model)) {
            hotset_tensor s{};
            const int     rc = hotset_find_tensor(h, name.c_str(), &s);
            if (rc < 0) {
                return fail(hotset_last_error());
            }
            if (rc == 0) {
                continue;
            }
            const int block = weight_block(name.c_str());
            if (block < 0 || block >= (int) blocks.size() || !in_host(w)) {
                return fail(name + " must be in host memory and in a block of the model");
            }
            auto &       b      = blocks[block];
            const size_t offset = b.parts.empty() ? 0
                                                  : (b.parts.back().offset + b.parts.back().bytes + part_align - 1) /
                                                        part_align * part_align;
            b.parts.push_back({ (const char *) s.data, s.stride, (size_t) s.bytes, offset });
            b.cached = s.slots - (size_t) w->ne[2];
            experts.push_back({ w, block, s, offset });
            widest     = std::max(widest, w->ne[2]);
            unit       = std::max(unit, offset + (size_t) s.bytes);
            unit_align = std::lcm(unit_align, ggml_type_size(w->type));
        }
        if (experts.empty()) {
            return fail("the model has no expert weights hotset serves");
        }
        unit = (unit + unit_align - 1) / unit_align * unit_align;
        for (auto & b : blocks) {
            if (!b.parts.empty()) {
                b.first = staging;
                staging += b.cached;
            }
        }
        const size_t units = staging + (size_t) widest;
        pool               = ggml_backend_buft_alloc_buffer(buft, units * unit);
        if (pool == nullptr) {
            return fail("cannot allocate " + std::to_string(units * unit >> 20) + " MiB of expert slots on " +
                        ggml_backend_buft_name(buft));
        }
        // Weights decide the backend an op runs on (ggml_backend_sched).
        ggml_backend_buffer_set_usage(pool, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        holds.assign(units, { -1, -1 });
        char * base        = (char *) ggml_backend_buffer_get_base(pool);
        pool_bytes.type    = GGML_TYPE_I8;
        pool_bytes.buffer  = pool;
        pool_bytes.data    = base;
        pool_bytes.ne[0]   = (int64_t) (units * unit);
        pool_bytes.ne[1]   = pool_bytes.ne[2] = pool_bytes.ne[3] = 1;
        pool_bytes.nb[0]   = 1;
        pool_bytes.nb[1]   = pool_bytes.nb[2] = pool_bytes.nb[3] = units * unit;
        for (const expert & e : experts) {
            auto &       b      = blocks[e.block];
            release(e.w);
            weights.emplace(e.w, weight{ true, e.s, e.w->data, e.w->buffer, e.w->ne[2], e.w->nb[2], e.w->nb[3] });
            // The view spans the block's slots, the units after them and staging.
            e.w->buffer = pool;
            e.w->data   = base + b.first * unit + e.offset;
            e.w->ne[2]  = (int64_t) (units - b.first);
            e.w->nb[2]  = unit;
            e.w->nb[3]  = unit * (units - b.first);
        }
        return true;
    }

    // Remembers the router weight, bias and input of the logits nodes.
    void watch_router(const ggml_tensor * t) {
        int n = node_block(t->name, k_logits);
        if (n >= 0 && n < (int) blocks.size() && t->op == GGML_OP_MUL_MAT) {
            auto & b = blocks[n];
            b.input  = t->src[1];
            if (!std::exchange(b.router_tried, true) && !to_floats(t->src[0], b.router)) {
                b.router = {};
            }
            return;
        }
        n = node_block(t->name, k_biased);
        if (n >= 0 && n < (int) blocks.size() && t->op == GGML_OP_ADD) {
            auto & b = blocks[n];
            if (!std::exchange(b.bias_tried, true) && !to_floats(t->src[1], b.bias)) {
                // Without its bias the router would pick other experts.
                b.router = {};
            }
        }
    }

    // Reads ahead the experts the next MoE block's router picks for this
    // block's router input: an approximation, since that router sees the
    // hidden state after one more attention, and selection biases and
    // expert groups are left out. Each token votes for its best experts
    // (the next block's top-k, this block's before that block was routed);
    // the most voted are read first. A failed read ahead turns prefetch off.
    void predict(int block, int64_t k) {
        const ggml_tensor * x    = std::exchange(blocks[block].input, nullptr);
        int                 next = block + 1;
        while (next < (int) blocks.size() && blocks[next].router.data == nullptr) {
            ++next;
        }
        if (x == nullptr || next == (int) blocks.size() || !in_host(x) || x->type != GGML_TYPE_F32 ||
            x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[1] > k_predict_tokens) {
            return;
        }
        const auto &  b       = blocks[next];
        const int64_t embd    = x->ne[0];
        const int64_t experts = (int64_t) b.router.size / embd;
        k                     = b.k > 0 ? b.k : k;
        if (experts * embd != (int64_t) b.router.size || k > experts ||
            (b.bias.data != nullptr && (int64_t) b.bias.size != experts)) {
            return;
        }
        std::vector<float>   logits(experts);
        std::vector<int32_t> order(experts), votes(experts, 0);
        for (int64_t t = 0; t < x->ne[1]; ++t) {
            const float * row = (const float *) ((const char *) x->data + t * x->nb[1]);
            for (int64_t e = 0; e < experts; ++e) {
                float sum = b.bias.data == nullptr ? 0.0f : b.bias.data[e];
                for (int64_t i = 0; i < embd; ++i) {
                    sum += b.router.data[e * embd + i] * row[i];
                }
                logits[e] = sum;
                order[e]  = (int32_t) e;
            }
            std::partial_sort(order.begin(), order.begin() + k, order.end(),
                              [&](int32_t a, int32_t c) { return logits[a] > logits[c]; });
            for (int64_t i = 0; i < k; ++i) {
                ++votes[order[i]];
            }
        }
        std::vector<int32_t> ids;
        for (int32_t e = 0; e < (int32_t) experts; ++e) {
            if (votes[e] > 0) {
                ids.push_back(e);
            }
        }
        std::stable_sort(ids.begin(), ids.end(), [&](int32_t a, int32_t c) { return votes[a] > votes[c]; });
        if (hotset_prefetch(h, (uint32_t) next, ids.data(), ids.size()) != 0) {
            std::fprintf(stderr, "hotset: prefetch off: %s\n", hotset_last_error());
            prefetch = false;
        }
    }

    // Points an expert matmul `t` at the slots of its block.
    bool redirect(ggml_tensor * t) {
        ggml_tensor * w  = t->src[0];
        auto          it = weights.find(w);
        if (it == weights.end()) {
            weight found{};
            const int rc = hotset_find_tensor(h, w->name, &found.slots);
            if (rc < 0) {
                return fail(hotset_last_error());
            }
            found.expert = rc == 1;
            if (found.expert) {
                release(w);
            }
            found.data   = w->data;
            found.buffer = w->buffer;
            found.ne2    = w->ne[2];
            found.nb2    = w->nb[2];
            found.nb3    = w->nb[3];
            it           = weights.emplace(w, found).first;
        }
        if (!it->second.expert) {
            return true;
        }
        const int block = weight_block(w->name);
        if (block < 0 || block >= (int) blocks.size() || blocks[block].topk == nullptr) {
            return fail(std::string(w->name) + " is multiplied before its block was routed");
        }
        // Slots stand for the routed ids only; other ids would pick wrong experts.
        // With the router on a GPU and the experts in host memory, the ids arrive as the scheduler's copy.
        if (t->src[2] != blocks[block].topk && t->src[2] != &blocks[block].slot_ids &&
            !is_copy_of(t->src[2], blocks[block].topk)) {
            return fail(std::string(t->name) + " does not multiply by the ids of ffn_moe_topk-" +
                        std::to_string(block));
        }
        if (pool == nullptr) {
            // the slots are host memory; a device backend would read them as device pointers
            if (!in_host(w)) {
                return fail(std::string(w->name) + " must be in host memory without hotset_llama_offload");
            }
            const hotset_tensor & s = it->second.slots;
            w->data                 = const_cast<void *>(s.data);
            w->ne[2]                = (int64_t) s.slots;
            w->nb[2]                = s.stride;
            w->nb[3]                = s.stride * s.slots;
        }
        t->src[2] = &blocks[block].slot_ids;
        return true;
    }
};

hotset_llama * hotset_llama_new(hotset * h, int n_blocks, bool prefetch) {
    auto * g    = new hotset_llama;
    g->h        = h;
    g->prefetch = prefetch;
    g->blocks.resize(n_blocks);
    return g;
}

void hotset_llama_free(hotset_llama * g) {
    for (auto & [t, w] : g->weights) {
        if (w.expert) {
            auto * m   = const_cast<ggml_tensor *>(t);
            m->data    = w.data;
            m->buffer  = w.buffer;
            m->ne[2]   = w.ne2;
            m->nb[2]   = w.nb2;
            m->nb[3]   = w.nb3;
        }
    }
    for (auto & b : g->blocks) {
        ggml_backend_buffer_free(b.ids_buffer);
    }
    ggml_backend_buffer_free(g->pool);
    delete g;
}

bool hotset_llama_offload(hotset_llama * g, const llama_model * model, ggml_backend_buffer_type_t buft) {
    return g->offload(model, buft);
}

bool hotset_llama_eval(ggml_tensor * t, bool ask, void * user) {
    auto * g = static_cast<hotset_llama *>(user);
    // ggml stops only the current split when an observation returns false;
    // asking for every node stops each later split after its first node
    // instead of running it whole, with expert matmuls on unrouted ids.
    if (!g->error.empty()) {
        return ask;
    }
    const int block = node_block(t->name, k_topk);
    if (ask) {
        if (g->prefetch) {
            g->watch_router(t);
        }
        // Expert matmuls are redirected before they compute: every node
        // up to the last one asked for has been computed, none after it.
        if (t->op == GGML_OP_MUL_MAT_ID && !g->redirect(t)) {
            std::fprintf(stderr, "hotset: %s\n", g->error.c_str());
            return true;  // observed below, where returning false stops the graph
        }
        return block >= 0;
    }
    if (block >= 0 && !g->route(t, block)) {
        std::fprintf(stderr, "hotset: %s\n", g->error.c_str());
        return false;
    }
    if (block >= 0 && g->prefetch) {
        g->predict(block, t->ne[0]);
    }
    return true;
}

const char * hotset_llama_error(const hotset_llama * g) {
    return g->error.empty() ? nullptr : g->error.c_str();
}
