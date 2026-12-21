#include "hotset_params.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

hotset * hotset_params_open(common_params & params, const std::string & pack, const std::string & plan,
                            const std::string & hw) {
    // hotset sizes its KV reserve from the context, and 0 would mean the model's training context.
    if (params.n_ctx <= 0) {
        fprintf(stderr, "hotset: pass the context size with -c when using --pack\n");
        return nullptr;
    }
    // Before the slots exist: a plan too large for the machine may not survive their allocation.
    // MTP drafts run the model's MTP block, whose experts are not in the pack.
    const auto & types = params.speculative.types;
    const int    mtp   = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end();
    const char * w     = nullptr;
    if (hotset_check(params.model.path.c_str(), pack.c_str(), plan.c_str(), (size_t) params.n_ctx, mtp, &w) != 0) {
        fprintf(stderr, "hotset: %s\n", hotset_last_error());
        return nullptr;
    }
    if (w != nullptr) {
        fprintf(stderr, "hotset: %s\n", w);
    }
    hotset * h = hotset_open(params.model.path.c_str(), pack.c_str(), plan.c_str(), hw.empty() ? nullptr : hw.c_str(),
                             0, (size_t) params.n_ctx);
    if (h == nullptr) {
        fprintf(stderr, "hotset: %s\n", hotset_last_error());
        return nullptr;
    }
    // a warmup pass would read every expert; repacked copies would bypass the slots
    params.warmup         = false;
    params.no_extra_bufts = true;
    // op offload copies a whole expert tensor to the GPU, sized before the eval callback
    // points it at the smaller slots, so a prompt of 32+ tokens read past their end
    params.no_op_offload  = true;
    // --fit gives up on a model with tensor overrides, so fit the dense weights to the GPUs first:
    // it writes its overrides into params.tensor_buft_overrides and returns the layer count.
    // Without a GPU it has nothing to place and would only warn that the whole model, experts
    // included, exceeds the host memory, which is what the pack is for.
    const bool gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr ||
                     ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU) != nullptr;
    if (params.fit_params && gpu) {
        auto mparams = common_model_params_to_llama(params);
        auto cparams = common_context_params_to_llama(params);
        common_fit_apply(params, mparams, cparams);
        params.n_gpu_layers = mparams.n_gpu_layers;
    }
    params.fit_params = false;
    // the slots are host memory, so the expert weights they replace must stay in host memory too
    params.tensor_buft_overrides.insert(params.tensor_buft_overrides.begin(), llm_ffn_exps_cpu_override());
    return h;
}

bool hotset_params_take(int argc, char ** argv, std::string & pack, std::string & plan, std::string & hw,
                        std::string * tokens_out, std::vector<char *> & rest) {
    rest.assign(1, argv[0]);
    for (int i = 1; i < argc; ++i) {
        // llama.cpp prints its own options after these and exits.
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0 ||
            std::strcmp(argv[i], "--usage") == 0) {
            printf("hotset options:\n"
                   "  --pack FILE        expert pack written by `hotset pack`\n"
                   "  --plan FILE        plan for that pack; requires --pack, -m and -c\n"
                   "  --hw FILE          hardware profile choosing the read backend\n%s\n",
                   tokens_out ? "  --tokens-out FILE  write the generated token ids to FILE\n" : "");
            fflush(stdout);
        }
        std::string * dst = std::strcmp(argv[i], "--pack") == 0                     ? &pack :
                            std::strcmp(argv[i], "--plan") == 0                     ? &plan :
                            std::strcmp(argv[i], "--hw") == 0                       ? &hw :
                            tokens_out && std::strcmp(argv[i], "--tokens-out") == 0 ? tokens_out :
                                                                                      nullptr;
        if (dst == nullptr) {
            rest.push_back(argv[i]);
        } else if (i + 1 < argc) {
            *dst = argv[++i];
        } else {
            fprintf(stderr, "%s needs a value\n", argv[i]);
            return false;
        }
    }
    if (pack.empty() != plan.empty()) {
        fprintf(stderr, "--pack and --plan go together\n");
        return false;
    }
    if (!hw.empty() && pack.empty()) {
        fprintf(stderr, "--hw needs --pack and --plan\n");
        return false;
    }
    return true;
}
