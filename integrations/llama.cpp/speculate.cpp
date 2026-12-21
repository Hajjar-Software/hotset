// hotset-speculate: llama.cpp's examples/speculative-simple with hotset
// placement. Adapted from llama.cpp b12992 (MIT License, Copyright (c) 2023-2026
// The ggml authors); needs llama-common's speculative API from that version.
//
// Takes llama.cpp's speculative options (--spec-type draft-mtp, ngram-mod, a
// draft model, ...) plus --pack, --plan and --hw as in hotset-generate and
// --tokens-out FILE for the generated token ids. The prompt goes through the
// model's chat template as in hotset-generate, so greedy runs (--temp 0) of
// both tools are comparable token by token.

#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"
#include "hotset_llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

static hotset_llama * g_glue = nullptr;

// The glue exists only after the model loads; until then nothing is observed.
static bool tramp(ggml_tensor * t, bool ask, void *) {
    return g_glue != nullptr ? hotset_llama_eval(t, ask, g_glue) : !ask;
}

// A failed expert read leaves the slot unfilled, so its output must not be used.
static void check_glue() {
    if (g_glue != nullptr && hotset_llama_error(g_glue) != nullptr) {
        fprintf(stderr, "hotset: %s\n", hotset_llama_error(g_glue));
        std::exit(1);
    }
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // hotset's own options; everything else goes to llama.cpp's parser
    std::string pack, plan, hw, tokens_out;
    std::vector<char *> rest{ argv[0] };
    for (int i = 1; i < argc; ++i) {
        std::string * dst = std::strcmp(argv[i], "--pack") == 0       ? &pack :
                            std::strcmp(argv[i], "--plan") == 0       ? &plan :
                            std::strcmp(argv[i], "--hw") == 0         ? &hw :
                            std::strcmp(argv[i], "--tokens-out") == 0 ? &tokens_out :
                                                                        nullptr;
        if (dst == nullptr) {
            rest.push_back(argv[i]);
        } else if (i + 1 < argc) {
            *dst = argv[++i];
        } else {
            fprintf(stderr, "%s needs a value\n", argv[i]);
            return 1;
        }
    }
    if (pack.empty() != plan.empty()) {
        fprintf(stderr, "--pack and --plan go together\n");
        return 1;
    }
    if (!hw.empty() && pack.empty()) {
        fprintf(stderr, "--hw needs --pack and --plan\n");
        return 1;
    }

    common_params params;

    common_init();

    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    // 0 would still decode one token
    if (params.n_predict < -1 || params.n_predict == 0) {
        LOG_ERR("%s: --n-predict must be -1 or >= 1\n", __func__);
        return 1;
    }

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    // init llama.cpp
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model_tgt = NULL;

    llama_context * ctx_tgt = NULL;

    hotset * h = nullptr;
    if (!pack.empty()) {
        // hotset sizes its KV reserve from the context, and 0 would mean the model's training context.
        if (params.n_ctx <= 0) {
            fprintf(stderr, "hotset: pass the context size with -c when using --pack\n");
            return 1;
        }
        // Before the slots exist: a plan too large for the machine may not survive their allocation.
        // MTP drafts run the model's MTP block, whose experts are not in the pack.
        const auto & types = params.speculative.types;
        const int    mtp   = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end();
        const char * w     = nullptr;
        if (hotset_check(params.model.path.c_str(), pack.c_str(), plan.c_str(), (size_t) params.n_ctx, mtp, &w) != 0) {
            fprintf(stderr, "hotset: %s\n", hotset_last_error());
            return 1;
        }
        if (w != nullptr) {
            fprintf(stderr, "hotset: %s\n", w);
        }
        h = hotset_open(params.model.path.c_str(), pack.c_str(), plan.c_str(), hw.empty() ? nullptr : hw.c_str(), 0,
                        (size_t) params.n_ctx);
        if (h == nullptr) {
            fprintf(stderr, "hotset: %s\n", hotset_last_error());
            return 1;
        }
        params.cb_eval = tramp;
        params.cb_eval_user_data = nullptr;
        // a warmup pass would read every expert; repacked copies would bypass the slots
        params.warmup = false;
        params.no_extra_bufts = true;
        // op offload copies a whole expert tensor to the GPU, sized before the eval callback
        // points it at the smaller slots, so a prompt of 32+ tokens read past their end
        params.no_op_offload = true;
        // --fit gives up on a model with tensor overrides, so fit the dense weights to the GPUs first:
        // it writes its overrides into params.tensor_buft_overrides and returns the layer count.
        if (params.fit_params) {
            auto mparams = common_model_params_to_llama(params);
            auto cparams = common_context_params_to_llama(params);
            common_fit_apply(params, mparams, cparams);
            params.n_gpu_layers = mparams.n_gpu_layers;
            params.fit_params = false;
        }
        // the slots are host memory, so the expert weights they replace must stay in host memory too
        params.tensor_buft_overrides.insert(params.tensor_buft_overrides.begin(), llm_ffn_exps_cpu_override());
    }
    // load the target model
    auto llama_init_tgt = common_init_from_params(params);

    model_tgt = llama_init_tgt->model();
    ctx_tgt   = llama_init_tgt->context();
    if (model_tgt == nullptr || ctx_tgt == nullptr) {
        LOG_ERR("%s: failed to load the target model\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    if (h != nullptr) {
        g_glue = hotset_llama_new(h, llama_model_n_layer(model_tgt), false);
    }

    // load the draft model (if any) - this also creates the MTP draft context when MTP speculation is enabled
    common_speculative_init_result_ptr spec_init;

    {
        common_params params_dft = common_base_params_to_speculative(params);
        // a separate draft model is not placed; an MTP context shares the target's weights
        params_dft.cb_eval = nullptr;

        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);

        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }

    llama_context * ctx_dft = params.speculative.draft.ctx_dft;

    // check if the context supports partial sequence removal
    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    if (use_ckpt_tgt) {
        LOG_INF("speculative decoding will use checkpoints (context does not support partial sequence removal)\n");
    }

    // Tokenize the prompt
    std::vector<llama_token> inp;
    // same chat-template wrapping as hotset-generate, so outputs are comparable
    if (const char * tmpl = llama_model_chat_template(model_tgt, nullptr)) {
        llama_chat_message msg{ "user", params.prompt.c_str() };
        std::vector<char>  buf(2 * params.prompt.size() + 1024);
        int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int) buf.size());
        if (n > (int) buf.size()) {
            buf.resize(n);
            n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int) buf.size());
        }
        GGML_ASSERT(n >= 0);
        params.prompt.assign(buf.data(), n);
    }
    inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the context size (%d tokens, ctx %d)\n", __func__, (int) inp.size(), llama_n_ctx(ctx_tgt));

        return 1;
    }

    if (llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the batch size (%d tokens, batch %d)\n", __func__, (int) inp.size(), llama_n_batch(ctx_tgt));

        return 1;
    }

    LOG("\n\n");

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;

    // used to determine end of generation
    bool has_eos = false;

    llama_seq_id seq_id = 0;

    // ================================================
    // everything until here is standard initialization
    // the relevant stuff for speculative decoding starts here

    const auto t_enc_start = ggml_time_us();

    // target model sampling context
    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));

    // init the speculator
    const auto & params_spec = params.speculative;

    struct common_speculative * spec = nullptr;
    try {
        spec = common_speculative_init(params.speculative, 1);
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
    }

    if (spec == nullptr) {
        LOG_ERR("%s", "failed to initialize speculative decoding\n");
        return 1;
    }

    // eval the prompt on the target and feed it to the speculative implementation(s)
    {
        common_batch batch_prompt(ctx_tgt);
        for (size_t i = 0; i < inp.size() - 1; ++i) {
            batch_prompt.add(inp[i], i, seq_id, false);
        }

        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
        check_glue();

        if (!common_speculative_process(spec, batch_prompt)) {
            LOG_ERR("%s", "failed to process speculative prompt\n");
            return 1;
        }
    }

    // note: keep the last token separate!
    llama_token id_last = inp.back();

    // all tokens currently in the target context
    llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
    prompt_tgt.reserve(llama_n_ctx(ctx_tgt));

    int n_past = inp.size() - 1;

    common_speculative_begin(spec, seq_id, prompt_tgt);

    common_batch batch_tgt(ctx_tgt);

    llama_tokens draft;

    common_prompt_checkpoint ckpt;

    const auto t_enc_end = ggml_time_us();

    const auto t_dec_start = ggml_time_us();

    while (true) {
        // generate or reuse draft tokens
        //
        // this is the most important part of the speculation. the more probable tokens that are provided here
        // the better the performance will be. in theory, this computation can be performed asynchronously and even
        // offloaded to a remote device. it doesn't even have to be based on an LLM. instead, it can provide tokens
        // from a cache or lookup tables.
        //
        if (draft.empty()) {
            ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));

            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }

            // determine the max draft that fits the remaining context and generation budget
            int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
            if (params.n_predict >= 0) {
                n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
            }
            n_draft_max = std::max(n_draft_max, 0);

            // generate a new draft
            common_speculative_get_draft_params(spec, seq_id) = {
                /* .drafting   = */ true,
                /* .n_max      = */ n_draft_max,
                /* .pos0       = */ n_past,
                /* .id_last    = */ id_last,
                /* .prompt     = */ &prompt_tgt,
                /* .result     = */ &draft, // output
            };
            common_speculative_draft(spec);
            // common_speculative_draft reads n_max 0 as no limit, so an exhausted
            // budget would pass a full draft past -n and the context.
            if (n_draft_max == 0) {
                draft.clear();
            }

            // save a checkpoint of the target context before evaluating the draft
            // this allows us to restore the state if partial draft acceptance occurs
            if (!draft.empty()) {
                if (use_ckpt_tgt) {
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }

            // reset the draft context to the checkpoint before verification
            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
        } else {
            // we have a previous (partial) draft to reuse from checkpoint restoration
            if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }
        }

        // always have a token to evaluate from before - id_last
        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);

        // evaluate the target model on [id_last, draft0, draft1, ..., draftN-1]
        {
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + i, seq_id, true);
            }


            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
            check_glue();
        }

        // feed the batch to the speculative implementation(s) - this drives the draft model, MTP, Eagle3, etc.
        if (!common_speculative_process(spec, batch_tgt)) {
            LOG_ERR("%s", "failed to process speculative batch\n");
            break;
        }

        // only save the sampler sampler state if we use checkpoints
        common_sampler_ptr smpl_save;
        if (use_ckpt_tgt) {
            smpl_save.reset(common_sampler_clone(smpl.get()));
        }

        // save the size of the draft being verified
        const size_t n_draft = draft.size();

        // sample from the full target batch and return the accepted tokens based on the target sampler
        //
        // for each token to be accepted, the sampler would have to sample that same token
        // in such cases, instead of decoding the sampled token as we normally do, we simply continue with the
        // available logits from the batch and sample the next token until we run out of logits or the sampler
        // disagrees with the draft
        //
        auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);

        //LOG_DBG("ids: %s\n", string_from(ctx_tgt, ids).c_str());

        GGML_ASSERT(ids.size() > 0); // there will always be at least one accepted token

        // check for partial draft acceptance:
        // if the context doesn't support partial sequence removal, restore the checkpoint
        // and make the accepted tokens the new partial draft for the next iteration
        if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
            LOG_DBG("partial acceptance: %zu < %zu, restoring checkpoint\n", ids.size() - 1, n_draft);

            draft = std::move(ids);

            {
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
            }

            if (ctx_dft) {
                GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }

            prompt_tgt.resize(ckpt.n_tokens);
            smpl = std::move(smpl_save);

            n_past = (int) prompt_tgt.size();

            continue;
        }

        common_speculative_accept(spec, seq_id, ids.size() - 1);

        // full acceptance: consume the draft and commit accepted tokens
        n_past    += ids.size() - 1;
        n_drafted += n_draft; // note: we ignore the discarded small drafts
        n_accept  += ids.size() - 1;
        n_predict += ids.size();

        // process the accepted tokens and update contexts
        //
        // this is the standard token post-processing that we normally do
        // in this case, we do it for a group of accepted tokens at once
        //
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);

            id_last = ids[i];

            if (llama_vocab_is_eog(vocab, id_last)) {
                has_eos = true;
                break;
            }

            const std::string token_str = common_token_to_piece(ctx_tgt, id_last);

            if (params.use_color && i + 1 < ids.size()) {
                LOG("\u001b[%dm%s\u001b[37m", (36 - 0 % 6), token_str.c_str());
            } else {
                LOG("%s", token_str.c_str());
            }
        }

        LOG_DBG("accepted %d/%d draft tokens, the last target token is: (%d)\n", (int) ids.size() - 1, (int) draft.size(), id_last);

        // clear the draft since it has been consumed
        draft.clear();

        {
            LOG_DBG("clear kv cache from any extra tokens, n_past = %d\n", n_past);

            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);

            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
        }

        if ((params.n_predict >= 0 && n_predict >= params.n_predict) || has_eos) {
            break;
        }
        // the next step decodes id_last at n_past
        if (n_past >= (int) llama_n_ctx(ctx_tgt)) {
            LOG_WRN("%s: the context is full (%d tokens); raise -c for a longer output\n", __func__, n_past);
            break;
        }
    }

    auto t_dec_end = ggml_time_us();

    if (!tokens_out.empty()) {
        // prompt_tgt holds the prompt plus every generated token but the last, which is id_last
        FILE * f = std::fopen(tokens_out.c_str(), "w");
        if (f == nullptr) {
            fprintf(stderr, "writing %s failed\n", tokens_out.c_str());
            return 1;
        }
        for (size_t i = inp.size(); i < prompt_tgt.size(); ++i) {
            std::fprintf(f, "%d\n", prompt_tgt[i]);
        }
        std::fprintf(f, "%d\n", id_last);
        std::fclose(f);
    }

    const int n_input = inp.size();

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict  / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", params_spec.draft.n_max);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("accept    = %.3f%%\n", 100.0f * n_accept / n_drafted);

    LOG_INF("\n");
    LOG_INF("draft:\n\n");
    common_speculative_print_stats(spec);

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl.get());

    common_speculative_free(spec);
    if (h != nullptr) {
        hotset_stats st{};
        hotset_read_stats(h, &st);
        LOG_INF("hotset: requests %llu hits %llu misses %llu read_seconds %.3f\n", (unsigned long long) st.requests,
                (unsigned long long) st.hits, (unsigned long long) st.misses, st.read_seconds);
    }

    // No compute runs after this; the glue restores the expert tensors while the model still owns them.
    smpl.reset();
    spec_init.reset();
    if (h != nullptr) {
        hotset_llama_free(g_glue);
        g_glue = nullptr;
    }
    llama_init_tgt.reset();
    if (h != nullptr) {
        hotset_close(h);
    }

    llama_backend_free();

    LOG("\n\n");

    return 0;
}
