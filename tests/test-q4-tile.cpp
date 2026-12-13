#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace {
constexpr int tokens = 100;
constexpr int cols = 2048;
struct state { int calls = 0; bool accept = false; };

bool tile(void * user, const char * name, const int32_t * ids, const void * q8k, float * result) {
    auto & s = *static_cast<state *>(user);
    ++s.calls;
    GGML_ASSERT(std::strcmp(name, "blk.1.ffn_down_exps.weight") == 0 && q8k);
    for (int h = 0; h < 4; ++h) {
        GGML_ASSERT(ids[h] == h);
        for (int i = 0; i < 24*cols; ++i) result[h*24*cols + i] = float(h + 1);
    }
    return s.accept;
}
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    auto * ctx = ggml_init({ 8*1024*1024, nullptr, true });
    auto * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 512, cols, 256);
    ggml_set_name(w, "blk.1.ffn_down_exps.weight");
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 8, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, tokens);
    auto * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    auto * y = ggml_mul_mat_id_ext(ctx, w, x, ids, scale, nullptr);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(buf);
    ggml_backend_buffer_clear(buf, 0);
    std::vector<float> act(512*8*tokens, 0.125f);
    std::vector<float> scales(256, 2.0f);
    std::vector<int32_t> routes(8*tokens);
    for (int t = 0; t < tokens; ++t) for (int h = 0; h < 8; ++h) routes[t*8+h] = h;
    ggml_backend_tensor_set(x, act.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(scale, scales.data(), 0, ggml_nbytes(scale));

    state s;
    for (int pass = 0; pass < 3; ++pass) {
        s.accept = pass == 1;
        ggml_cpu_set_q4_tile_callback(pass < 2 ? tile : nullptr, &s);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> result(ggml_nelements(y));
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        for (int t = 0; t < tokens; ++t) for (int h = 0; h < 8; ++h) {
            const float ref = pass == 1 && t < 24 && h < 4 ? float(2*(h+1)) : 0.0f;
            for (int i = 0; i < cols; ++i) GGML_ASSERT(std::abs(result[(t*8+h)*cols+i] - ref) < 1e-6f);
        }
        GGML_ASSERT(s.calls == (pass == 0 ? 1 : 2));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}
