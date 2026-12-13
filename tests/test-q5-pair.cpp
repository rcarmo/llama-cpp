#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void run_case(ggml_backend_t cpu, int m, int n, int k, bool q8,
                     std::vector<float> & all) {
    ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
    GGML_ASSERT(ctx);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, k, m);
    auto * y = ggml_new_tensor_2d(ctx, q8 ? GGML_TYPE_Q8_K : GGML_TYPE_F32, k, n);
    auto * z = ggml_mul_mat(ctx, x, y);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, z);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(buffer);

    std::vector<float> xf(ggml_nelements(x));
    std::vector<float> yf(ggml_nelements(y));
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = std::sin(i * 0.071f) * 0.3f;
    for (size_t i = 0; i < yf.size(); ++i) yf[i] = std::cos(i * 0.013f) * 0.5f;
    std::vector<uint8_t> qx(ggml_nbytes(x));
    quantize_row_q5_K_ref(xf.data(), (block_q5_K *) qx.data(), xf.size());
    ggml_backend_tensor_set(x, qx.data(), 0, qx.size());
    if (q8) {
        std::vector<uint8_t> qy(ggml_nbytes(y));
        quantize_row_q8_K_ref(yf.data(), (block_q8_K *) qy.data(), yf.size());
        ggml_backend_tensor_set(y, qy.data(), 0, qy.size());
    } else {
        ggml_backend_tensor_set(y, yf.data(), 0, yf.size() * sizeof(float));
    }

    GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> out(ggml_nelements(z));
    ggml_backend_tensor_get(z, out.data(), 0, out.size() * sizeof(float));
    for (float value : out) GGML_ASSERT(std::isfinite(value));
    all.insert(all.end(), out.begin(), out.end());
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    const char * mode = argc > 1 ? argv[1] : "off";
    GGML_ASSERT(std::strcmp(mode, "off") == 0 || std::strcmp(mode, "on") == 0);
#if defined(_WIN32)
    _putenv_s("GGML_CPU_Q5_PAIR", std::strcmp(mode, "on") == 0 ? "1" : "0");
#else
    setenv("GGML_CPU_Q5_PAIR", std::strcmp(mode, "on") == 0 ? "1" : "0", 1);
#endif
    auto * cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu);
    std::vector<float> all;
    for (int threads : {1, 4, 8}) {
        ggml_backend_cpu_set_n_threads(cpu, threads);
        for (int k : {256, 2048, 4096}) {
            for (int n : {1, 2, 3}) {
                for (int m : {1, 3, 65}) {
                    run_case(cpu, m, n, k, false, all);
                    run_case(cpu, m, n, k, true, all);
                }
            }
        }
    }
    if (argc > 2) {
        FILE * file = std::fopen(argv[2], "wb");
        GGML_ASSERT(file);
        GGML_ASSERT(std::fwrite(all.data(), sizeof(float), all.size(), file) == all.size());
        GGML_ASSERT(std::fclose(file) == 0);
    }
    std::fprintf(stderr, "PASS q5 pair values=%zu mode=%s\n", all.size(), mode);
    ggml_backend_free(cpu);
}
