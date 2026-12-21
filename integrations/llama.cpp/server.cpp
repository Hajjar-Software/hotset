// hotset-server: llama.cpp's llama-server (b12992) with hotset placement.
//
// Takes llama-server's options plus --pack, --plan and --hw as in
// hotset-speculate. CMakeLists.txt compiles llama.cpp's server-context.cpp
// with common_init_from_params and common_base_params_to_speculative
// renamed to the two hooks below, so the server loads its model through
// them; nothing else of the server changes.

#include "common.h"
#include "speculative.h"
#include "llama.h"
#include "hotset_llama.h"
#include "hotset_params.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int llama_server(int argc, char ** argv);

static std::string    g_pack, g_plan, g_hw;
static hotset *       g_h    = nullptr;
static hotset_llama * g_glue = nullptr;

// llama_server's HTTP thread runs from before the model loads, so no exit handlers.
[[noreturn]] static void stop_server() {
    fflush(stderr);
    std::_Exit(1);
}

// The glue exists only after the model loads; until then nothing is observed.
// A failed expert read leaves a slot unfilled, and ggml still reports the
// decode as done: the server would send its tokens, so the process ends.
static bool tramp(ggml_tensor * t, bool ask, void *) {
    if (g_glue == nullptr) {
        return !ask;
    }
    const bool need = hotset_llama_eval(t, ask, g_glue);
    if (hotset_llama_error(g_glue) != nullptr) {
        fprintf(stderr, "hotset: %s\n", hotset_llama_error(g_glue));
        stop_server();
    }
    return need;
}

// server-context.cpp's common_init_from_params.
common_init_result_ptr hotset_server_init(common_params & params, bool model_only) {
    if (g_pack.empty()) {
        return common_init_from_params(params, model_only);
    }
    // Sleeping frees the model under the glue and loads it again.
    if (params.sleep_idle_seconds >= 0) {
        fprintf(stderr, "hotset: --sleep-idle-seconds does not work with --pack\n");
        stop_server();
    }
    // A llama.cpp version that loads a second model here would share one glue between both.
    if (g_h != nullptr) {
        fprintf(stderr, "hotset: the server loads a second model, which --pack does not support\n");
        stop_server();
    }
    g_h = hotset_params_open(params, g_pack, g_plan, g_hw);
    if (g_h == nullptr) {
        stop_server();
    }
    params.cb_eval           = tramp;
    params.cb_eval_user_data = nullptr;
    auto init                = common_init_from_params(params, model_only);
    if (init->model() != nullptr) {
        g_glue = hotset_llama_new(g_h, llama_model_n_layer(init->model()), false);
    }
    return init;
}

// server-context.cpp's common_base_params_to_speculative: a separate draft
// model is not placed, and an MTP context shares the target's weights.
common_params hotset_server_spec_params(const common_params & params) {
    auto dft    = common_base_params_to_speculative(params);
    dft.cb_eval = nullptr;
    return dft;
}

int main(int argc, char ** argv) {
    // hotset's own options; everything else goes to llama-server
    std::vector<char *> rest;
    if (!hotset_params_take(argc, argv, g_pack, g_plan, g_hw, nullptr, rest)) {
        return 1;
    }
    bool model = std::getenv("LLAMA_ARG_MODEL") != nullptr;
    for (const char * a : rest) {
        model = model || std::strcmp(a, "-m") == 0 || std::strcmp(a, "--model") == 0;
    }
    // Without a model the server routes to child processes, which would not get the placement.
    if (!g_pack.empty() && !model) {
        fprintf(stderr, "--pack needs the model file given with -m\n");
        return 1;
    }

    const int rc = llama_server((int) rest.size(), rest.data());
    if (g_h != nullptr) {
        hotset_stats st{};
        hotset_read_stats(g_h, &st);
        fprintf(stderr, "hotset: requests %llu hits %llu misses %llu read_seconds %.3f\n",
                (unsigned long long) st.requests, (unsigned long long) st.hits, (unsigned long long) st.misses,
                st.read_seconds);
        // llama_server has freed the model, so the glue cannot point its tensors back; the process ends here.
        hotset_close(g_h);
    }
    return rc;
}
