#ifndef GGML_CPU_Q5_PAIR_H
#define GGML_CPU_Q5_PAIR_H

#include "ggml.h"
#include "ggml-quants.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_cpu_q5_pair_supported(void);
void ggml_cpu_q5_pair(int n, float * out, size_t stride, const block_q5_K * x,
                      const block_q8_K * y0, const block_q8_K * y1);

#ifdef __cplusplus
}
#endif

#endif
