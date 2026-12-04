#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static void check(int tokens, int slots, int threads) {
    constexpr int width = 16, heads = 2, seqs = 2;
    constexpr int state_size = width * width * heads;
    ggml_context * ctx = ggml_init({8 * 1024 * 1024, nullptr, false});
    GGML_ASSERT(ctx);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, heads, tokens, seqs);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, heads, tokens, seqs);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, heads, tokens, seqs);
    ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, heads, tokens, seqs);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, heads, tokens, seqs);
    ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, width, heads, seqs);
    for (ggml_tensor * t : {q, k, v, s}) {
        std::vector<float> data(ggml_nelements(t));
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = float(int(i % 17) - 8) * 0.015625f;
        }
        std::memcpy(t->data, data.data(), data.size() * sizeof(float));
    }
    ggml_set_f32(g, -0.125f);
    ggml_set_f32(b, 0.25f);
    ggml_tensor * ref = ggml_gated_delta_net(ctx, q, k, v, g, b, s, slots);
    ggml_tensor * out = ggml_gated_delta_net(ctx, q, k, v, g, b, s, slots);
    ggml_tensor * dst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, state_size, seqs, slots);
    ggml_set_f32(dst, 12345.0f);
    ggml_gated_delta_net_set_state_dst(out, dst);
    GGML_ASSERT(out->op_params[3] == 1);
    GGML_ASSERT(out->src[7] == nullptr && out->src[8] == nullptr && out->src[9] == nullptr);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, out);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS);
    const int64_t n_output = int64_t(width) * heads * tokens * seqs;
    const float * expected = static_cast<const float *>(ref->data);
    const float * actual = static_cast<const float *>(out->data);
    const float * snapshots = static_cast<const float *>(dst->data);
    double max_error = 0;
    for (int64_t i = 0; i < n_output; ++i) {
        GGML_ASSERT(std::isfinite(expected[i]) && std::isfinite(actual[i]));
        max_error = std::max(max_error, double(std::fabs(expected[i] - actual[i])));
    }
    const int64_t written = int64_t(state_size) * seqs * std::min(tokens, slots);
    for (int64_t i = 0; i < written; ++i) {
        GGML_ASSERT(std::isfinite(snapshots[i]));
        max_error = std::max(max_error, double(std::fabs(expected[n_output + i] - snapshots[i])));
    }
    for (int64_t i = written; i < ggml_nelements(dst); ++i) {
        GGML_ASSERT(snapshots[i] == 12345.0f);
    }
    GGML_ASSERT(max_error <= 1e-6);
    std::printf("direct-state tokens=%d slots=%d threads=%d max_abs_error=%.3g\n", tokens, slots, threads, max_error);
    ggml_free(ctx);
}

int main() {
    for (int tokens : {1, 3, 7}) {
        for (int slots : {2, 4, 8}) {
            for (int threads : {1, 2}) {
                check(tokens, slots, threads);
            }
        }
    }
    return 0;
}
