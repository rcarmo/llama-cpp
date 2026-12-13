#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void run_case(ggml_backend_t cpu, int64_t m, int64_t n, int64_t k, std::vector<float> & all) {
    ggml_context * ctx = ggml_init({ 4 * 1024 * 1024, nullptr, true });
    GGML_ASSERT(ctx);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, m);
    auto * y = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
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
    std::vector<uint8_t> qy(ggml_nbytes(y));
    quantize_row_q8_0_ref(xf.data(), (block_q8_0 *) qx.data(), xf.size());
    quantize_row_q8_0_ref(yf.data(), (block_q8_0 *) qy.data(), yf.size());
    ggml_backend_tensor_set(x, qx.data(), 0, qx.size());
    ggml_backend_tensor_set(y, qy.data(), 0, qy.size());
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
    _putenv_s("GGML_CPU_Q8_PAIR2", std::strcmp(mode, "on") == 0 ? "1" : "0");
#else
    setenv("GGML_CPU_Q8_PAIR2", std::strcmp(mode, "on") == 0 ? "1" : "0", 1);
#endif
    auto * cpu = ggml_backend_cpu_init();
    GGML_ASSERT(cpu);
    std::vector<float> all;
    for (int threads : {1, 4, 8}) {
        ggml_backend_cpu_set_n_threads(cpu, threads);
        for (int64_t k : {256, 512, 2048, 4096, 8192}) {
            for (int64_t n : {1, 2, 3}) {
                for (int64_t m : {1, 3, 65}) run_case(cpu, m, n, k, all);
            }
        }
    }
    if (argc > 2) {
        FILE * file = std::fopen(argv[2], "wb");
        GGML_ASSERT(file);
        GGML_ASSERT(std::fwrite(all.data(), sizeof(float), all.size(), file) == all.size());
        GGML_ASSERT(std::fclose(file) == 0);
    }
    std::fprintf(stderr, "PASS q8 pair2 off/on values=%zu mode=%s\n", all.size(), mode);
    ggml_backend_free(cpu);
}
