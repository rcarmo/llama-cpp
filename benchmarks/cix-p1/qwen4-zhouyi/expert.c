#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

// Read one expert, using ggml's metadata parser without loading the model weights.
int expert_read(const char * path, const char * name, int expert, int info[3], void * out, size_t capacity) {
    FILE * f = fopen(path, "rb");
    if (!f) return -1;
    struct gguf_context * uf = gguf_init_from_file_ptr(f, (struct gguf_init_params){.no_alloc = true});
    int rc = -1;
    if (!uf) goto close;
    const int64_t i = gguf_find_tensor(uf, name);
    if (i < 0) { rc = -2; goto clean; }
    const int64_t * ne = gguf_get_tensor_ne(uf, i);
    const enum ggml_type type = gguf_get_tensor_type(uf, i);
    for (int d = 0; d < 3; ++d) info[d] = d == 0 ? (int) type : (int) ne[d - 1];
    if ((type != GGML_TYPE_IQ4_XS && type != GGML_TYPE_Q4_K) ||
            ne[0] <= 0 || ne[0] > 8192 || ne[0] % QK_K || ne[1] <= 0 || ne[1] > 8192 ||
            expert < 0 || expert >= ne[2] || ne[3] != 1) goto clean;
    const size_t bytes = ggml_row_size(type, ne[0]) * ne[1];
    const size_t data_at = gguf_get_data_offset(uf), tensor_at = gguf_get_tensor_offset(uf, i);
    struct stat st;
    if (fstat(fileno(f), &st) || st.st_size < 0) goto clean;
    const uint64_t file_size = st.st_size;
    if (data_at > file_size || tensor_at > file_size - data_at ||
            (uint64_t) (expert + 1) * bytes > file_size - data_at - tensor_at ||
            (uint64_t) (expert + 1) * bytes > gguf_get_tensor_size(uf, i)) goto clean;
    info[0] = type;
    info[1] = ne[0];
    info[2] = ne[1];
    if (!out || (capacity == bytes && !fseeko(f, data_at + tensor_at + (uint64_t) expert * bytes, SEEK_SET) &&
            fread(out, 1, bytes, f) == bytes)) rc = 0;
clean:
    gguf_free(uf);
close:
    fclose(f);
    return rc;
}

void expert_pack(int k, int width, const float * x, void * q) {
    const size_t stride = ggml_row_size(GGML_TYPE_Q8_K, k);
    const ggml_from_float_t pack = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    for (int j = 0; j < width; ++j) pack(x + j*k, (char *) q + j*stride, k);
}

// Reconstruct the CPU dot kernel's input before the matrix unit rounds it to FP16.
void expert_reconstruct_q8k(int k, int rows, const float * x, float * out) {
    const ggml_from_float_t pack = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    for (int j = 0; j < rows; ++j) {
        for (int b = 0; b < k; b += QK_K) {
            block_q8_K q;
            const size_t off = (size_t) j*k + b;
            pack(x + off, &q, QK_K);
            for (int i = 0; i < QK_K; ++i) {
                out[off + i] = q.d * q.qs[i];
            }
        }
    }
}

// Work across routed experts with a single team, including in the CPU control.
void expert_dot_grouped(int type, int k, int n, int width, int groups, int begin, int threads,
                        const void * w, const void * q, float * out) {
    const size_t ws = ggml_row_size(type, k), qs = ggml_row_size(GGML_TYPE_Q8_K, k);
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu(type)->vec_dot;
    #pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
    for (int g = 0; g < groups; ++g) {
        for (int i = begin; i < n; ++i) {
            for (int j = 0; j < width; ++j) {
                dot(k, out + (g*n + i)*width + j, 0, (const char *) w + (g*n + i)*ws, 0,
                    (const char *) q + (g*width + j)*qs, 0, 1);
            }
        }
    }
}

struct routed_cpu {
    struct ggml_context * ctx;
    struct ggml_cgraph * graph;
    struct ggml_tensor * input, * output;
    ggml_backend_t backend;
    int n, width, groups;
};

void routed_cpu_free(struct routed_cpu * r) {
    if (!r) return;
    if (r->backend) ggml_backend_free(r->backend);
    if (r->ctx) ggml_free(r->ctx);
    free(r);
}

// Exercise the deployed MUL_MAT_ID dispatcher with the same per-expert inputs.
struct routed_cpu * routed_cpu_create(int type, int k, int n, int width, int groups, const void * weight) {
    struct routed_cpu * r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    size_t ws = ggml_row_size(type, k) * n * groups;
    size_t floats = (size_t) (k + n) * width * groups;
    r->ctx = ggml_init((struct ggml_init_params){.mem_size = ws + floats*sizeof(float) + 65536});
    if (!r->ctx) goto fail;
    r->backend = ggml_backend_cpu_init();
    if (!r->backend) goto fail;
    ggml_backend_cpu_set_n_threads(r->backend, 8);
    r->n = n;
    r->width = width;
    r->groups = groups;
    struct ggml_tensor * w = ggml_new_tensor_3d(r->ctx, type, k, n, groups);
    memcpy(w->data, weight, ws);
    r->input = ggml_new_tensor_3d(r->ctx, GGML_TYPE_F32, k, 1, groups*width);
    struct ggml_tensor * ids = ggml_new_tensor_2d(r->ctx, GGML_TYPE_I32, 1, groups*width);
    for (int j = 0; j < groups*width; ++j) ((int32_t *) ids->data)[j] = j / width;
    r->output = ggml_mul_mat_id(r->ctx, w, r->input, ids);
    r->graph = ggml_new_graph_custom(r->ctx, 16, false);
    ggml_build_forward_expand(r->graph, r->output);
    return r;
fail:
    routed_cpu_free(r);
    return NULL;
}

int routed_cpu_run(struct routed_cpu * r, const float * x, float * out) {
    memcpy(r->input->data, x, ggml_nbytes(r->input));
    enum ggml_status rc = ggml_backend_graph_compute(r->backend, r->graph);
    if (rc != GGML_STATUS_SUCCESS) return rc;
    const float * data = r->output->data;
    for (int g = 0; g < r->groups; ++g) {
        for (int i = 0; i < r->n; ++i) {
            for (int j = 0; j < r->width; ++j) {
                out[(g*r->n + i)*r->width + j] = data[(g*r->width + j)*r->n + i];
            }
        }
    }
    return 0;
}

// Vector dot reads naturally aligned groups of 32. The expanded layout is
// lossless: byte codes and two float32 coefficients for each group.
struct vector_block {
    uint8_t qs[QK_K];
    float a[8], b[8];
};
static_assert(sizeof(struct vector_block) == 320, "vector layout");

void expert_expand(int type, int k, int n, const void * w, struct vector_block * out) {
    static const int iq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const int blocks = n * (k/QK_K);
    for (int b = 0; b < blocks; ++b) {
        struct vector_block * v = out + b;
        if (type == GGML_TYPE_IQ4_XS) {
            const block_iq4_xs * x = (const block_iq4_xs *) w + b;
            const float d = ggml_fp16_to_fp32(x->d);
            for (int s = 0; s < 8; ++s) {
                const int scale = ((x->scales_l[s/2] >> (4*(s%2))) & 15) | (((x->scales_h >> (2*s)) & 3) << 4);
                v->a[s] = d * (scale - 32);
                // Bias the signed lookup values to suit the unsigned x signed dot instruction.
                v->b[s] = -128.0f * v->a[s];
                for (int p = 0; p < 16; ++p) {
                    const uint8_t bits = x->qs[s*16 + p];
                    v->qs[s*32 + p] = iq4[bits & 15] + 128;
                    v->qs[s*32 + p + 16] = iq4[bits >> 4] + 128;
                }
            }
        } else {
            const block_q4_K * x = (const block_q4_K *) w + b;
            const float d = ggml_fp16_to_fp32(x->d), dm = ggml_fp16_to_fp32(x->dmin);
            const uint8_t * sc = x->scales;
            for (int s = 0; s < 8; ++s) {
                const int a = s < 4 ? sc[s] & 63 : (sc[s + 4] & 15) | ((sc[s - 4] >> 6) << 4);
                const int m = s < 4 ? sc[s + 4] & 63 : (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4);
                v->a[s] = d * a;
                v->b[s] = -dm * m;
                for (int p = 0; p < 32; ++p) v->qs[s*32 + p] = (x->qs[(s/2)*32 + p] >> (4*(s%2))) & 15;
            }
        }
    }
}

void expert_expand_input(int k, int width, const block_q8_K * x, struct vector_block * out) {
    for (int b = 0; b < width*(k/QK_K); ++b) {
        memcpy(out[b].qs, x[b].qs, QK_K);
        for (int s = 0; s < 8; ++s) {
            out[b].a[s] = x[b].d;
            out[b].b[s] = (float) (x[b].bsums[2*s] + x[b].bsums[2*s + 1]);
        }
    }
}

// Matrix output layout: [head][group][row block][strip][row tile][column tile][row][column].
void matrix_unpack(int heads, int n, int rows, int ng, int nrb, int ns, const float * tiles, float * out) {
    for (int h = 0; h < heads; ++h) {
        for (int g = 0; g < ng; ++g) {
            for (int r = 0; r < rows; r += 4) {
                for (int s = 0; s < ns; ++s) {
                    const float * src = tiles + (((h*ng + g)*nrb + r/12)*ns + s)*192 + ((r%12)/4)*64;
                    for (int t = 0; t < 4; ++t) {
                        const int channel = (g*ns + s)*16 + t*4;
                        if (channel >= n) break;
                        const float * quad = src + 16*t;
                        for (int i = 0; i < 4 && r+i < rows; ++i) {
                            for (int j = 0; j < 4 && channel+j < n; ++j) {
                                out[((size_t) h*n + channel+j)*rows + r+i] = quad[4*i + j];
                            }
                        }
                    }
                }
            }
        }
    }
}

void expert_dequantize(int type, int k, int n, const void * w, float * out) {
    const size_t ws = ggml_row_size(type, k);
    const ggml_to_float_t unpack = ggml_get_type_traits(type)->to_float;
    for (int i = 0; i < n; ++i) unpack((const char *) w + i*ws, out + i*k, k);
}

int expert_reference(int type, int k, int n, int width, const void * w, const block_q8_K * q, float * out) {
    const size_t ws = ggml_row_size(type, k);
    const ggml_to_float_t unpack = ggml_get_type_traits(type)->to_float;
    float * row = malloc((size_t) k * sizeof(*row));
    if (!row) return -1;
    for (int i = 0; i < n; ++i) {
        unpack((const char *) w + i*ws, row, k);
        for (int j = 0; j < width; ++j) {
            double sum = 0;
            const block_q8_K * x = q + j * (k/QK_K);
            for (int p = 0; p < k; ++p) sum += (double) row[p] * x[p/QK_K].qs[p%QK_K] * x[p/QK_K].d;
            out[i*width + j] = (float) sum;
        }
    }
    free(row);
    return 0;
}
