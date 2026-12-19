#include "speculative.h"
#include "llama-cpp.h"
#include "speculative-buckets.h"

#include <cstdio>
#include <cstdlib>
#include <string_view>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "check failed on line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

static void test_probabilistic_draft(const char * path, bool enabled) {
    llama_model_ptr model(llama_model_load_from_file(path, llama_model_default_params()));
    CHECK(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 32;
    cp.n_ubatch = 32;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context_ptr target(llama_init_from_model(model.get(), cp));
    llama_context_ptr draft(llama_init_from_model(model.get(), cp));
    CHECK(target && draft);

    common_params_speculative params;
    params.types = {COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE};
    params.draft.ctx_tgt = target.get();
    params.draft.ctx_dft = draft.get();
    params.draft.n_max = 11;
    params.draft.probabilistic = true;
    params.draft.backend_sampling = false;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    CHECK(spec);
    const llama_tokens prompt = {1, 2, 3};
    common_speculative_begin(spec.get(), 0, prompt);
    const auto batch = common_batch_get_one(target.get(), prompt);
    CHECK(common_speculative_process(spec.get(), batch));
    llama_tokens tokens;
    std::vector<std::vector<llama_token_data>> probabilities;
    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp.drafting = true;
    dp.n_max = 10;
    dp.pos0 = prompt.size();
    dp.id_last = 4;
    dp.prompt = &prompt;
    dp.result = &tokens;
    dp.result_q = &probabilities;
    dp.seed = 42;
    common_speculative_draft(spec.get());
    CHECK(tokens.size() == (enabled ? 8 : 10));
    CHECK(probabilities.size() == tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        CHECK(std::any_of(probabilities[i].begin(), probabilities[i].end(), [&](const auto & candidate) {
            return candidate.id == tokens[i] && candidate.p > 0;
        }));
    }
}

int main(int argc, char ** argv) {
    const bool enabled = argc >= 2 && std::string_view(argv[1]) == "enabled";
    CHECK(common_speculative_parse_buckets("").empty());
    CHECK(common_speculative_parse_buckets(" \t;").empty());
    CHECK(common_speculative_parse_buckets(" 12,4;8\t4\n1024 ") == (std::vector<int>{4, 8, 12, 1024}));
    for (const auto * bad : {"4,invalid", "0,4", "4,-1", "4,1025", "4,999999999999", "4,8.5"}) {
        CHECK(common_speculative_parse_buckets(bad).empty());
    }
    const std::vector<int> widths = {4, 8, 12};
    CHECK(common_speculative_bucket_width(0, widths) == 0);
    CHECK(common_speculative_bucket_width(1, widths) == 1);
    CHECK(common_speculative_bucket_width(4, widths) == 4);
    CHECK(common_speculative_bucket_width(11, widths) == 8);
    CHECK(common_speculative_bucket_width(99, widths) == 12);
    CHECK(common_speculative_bucket_width(99, {}) == 99);

    common_params_speculative params;
    params.types = {COMMON_SPECULATIVE_TYPE_NGRAM_MOD};
    params.ngram_mod.n_match = 16;
    params.ngram_mod.n_min = 4;
    params.ngram_mod.n_max = 16;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    CHECK(spec);
    llama_tokens prompt(28, 7), result;
    common_speculative_begin(spec.get(), 0, prompt);
    auto & dp = common_speculative_get_draft_params(spec.get(), 0);
    dp.id_last = 7;
    dp.prompt = &prompt;
    dp.result = &result;

    const auto draft = [&](int limit, size_t expected) {
        result.clear();
        dp.drafting = true;
        dp.n_max = limit;
        common_speculative_draft(spec.get());
        CHECK(!dp.drafting);
        CHECK(result == llama_tokens(expected, 7));
    };
    draft(-1, enabled ? 12 : 16);
    common_speculative_accept(spec.get(), 0, result.size());
    draft(11, enabled ? 8 : 11);
    common_speculative_accept(spec.get(), 0, result.size());
    draft(1, 1);
    common_speculative_accept(spec.get(), 0, 1);

    // The hash table would be reset after five rounds if acceptance were measured
    // against the raw width 16 (3/16 < 25%) instead of the offered width (3/4).
    for (int i = 0; i < 6; ++i) {
        draft(enabled ? 7 : 4, 4);
        common_speculative_accept(spec.get(), 0, 3);
    }
    if (argc >= 3) {
        common_init();
        llama_backend_init();
        test_probabilistic_draft(argv[2], enabled);
        llama_backend_free();
    }
    return 0;
}
