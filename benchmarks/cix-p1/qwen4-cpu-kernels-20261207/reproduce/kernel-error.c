#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef void (*set_use_ref_t)(ggml_backend_t, bool);

static float frand(void) { return (float) rand() / RAND_MAX * 2.0f - 1.0f; }

static void fill(struct ggml_tensor * t) {
    int64_t n = ggml_nelements(t);
    float * tmp = malloc(n*sizeof(float));
    for (int64_t i = 0; i < n; i++) tmp[i] = frand();
    if (t->type == GGML_TYPE_F32) memcpy(t->data, tmp, n*sizeof(float));
    else if (t->type == GGML_TYPE_F16) { for (int64_t i = 0; i < n; i++) ((ggml_fp16_t*)t->data)[i] = ggml_fp32_to_fp16(tmp[i]); }
    else ggml_quantize_chunk(t->type, tmp, t->data, 0, ggml_nrows(t), t->ne[0], NULL);
    free(tmp);
}

static void run(const char * name, struct ggml_context * ctx, struct ggml_tensor * out, ggml_backend_t be, set_use_ref_t set_ref) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    int64_t n = ggml_nelements(out);
    float * a = malloc(n*sizeof(float)), * b = malloc(n*sizeof(float));
    set_ref(be, false); ggml_backend_graph_compute(be, gf); memcpy(a, out->data, n*sizeof(float));
    set_ref(be, true);  ggml_backend_graph_compute(be, gf); memcpy(b, out->data, n*sizeof(float));
    double maxabs = 0, maxref = 0, se = 0, sr = 0;
    for (int64_t i = 0; i < n; i++) { double d = fabs(a[i]-b[i]); if (d > maxabs) maxabs = d; if (fabs(b[i]) > maxref) maxref = fabs(b[i]); se += d*d; sr += (double)b[i]*b[i]; }
    printf("%-40s max_abs=%.3e max_abs/max_ref=%.3e nmse=%.3e\n", name, maxabs, maxabs/maxref, se/sr);
    free(a); free(b);
}

int main(void) {
    srand(1);
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 8);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    set_use_ref_t set_ref = (set_use_ref_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref");
    struct ggml_init_params ip = { (size_t)1 << 30, NULL, false };

    { // Q5_K attn_qkv_gate-like matmul, 2 and 64 columns
        int cols[4] = {2, 64, 2, 64}; enum ggml_type wt[2] = {GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS};
        for (int c = 0; c < 4; c++) {
            struct ggml_context * ctx = ggml_init(ip);
            struct ggml_tensor * w = ggml_new_tensor_2d(ctx, wt[c/2], 2048, 1024);
            struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, cols[c]);
            fill(w); fill(x);
            char nm[64]; snprintf(nm, sizeof nm, "MUL_MAT %s 2048x1024 n=%d", ggml_type_name(wt[c/2]), cols[c]);
            run(nm, ctx, ggml_mul_mat(ctx, w, x), be, set_ref);
            ggml_free(ctx);
        }
    }
    { // FA, Qwen4 shape: DK=DV=256, 16 q heads, 2 kv heads, kv=2048, q8_0 K/V, causal-like mask
        int nqs[2] = {1, 64};
        for (int c = 0; c < 2; c++) {
            int nq = nqs[c], nkv = 2048;
            struct ggml_context * ctx = ggml_init(ip);
            struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, nq, 16, 1);
            struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 256, nkv, 2, 1);
            struct ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 256, nkv, 2, 1);
            struct ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nkv, nq, 1, 1);
            fill(q); fill(k); fill(v);
            for (int i = 0; i < m->ne[1]; i++) for (int j = 0; j < nkv; j++)
                ((ggml_fp16_t*)m->data)[i*nkv + j] = ggml_fp32_to_fp16((j > nkv - nq + i || (j % 7 == 3)) ? -INFINITY : 0.0f);
            struct ggml_tensor * qs = ggml_scale(ctx, q, 4.0f); // sharper softmax
            struct ggml_tensor * out = ggml_flash_attn_ext(ctx, qs, k, v, m, 1.0f/16.0f, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
            char nm[64]; snprintf(nm, sizeof nm, "FLASH_ATTN q8_0 kv=%d nq=%d", nkv, nq);
            run(nm, ctx, out, be, set_ref);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(be);
    return 0;
}
