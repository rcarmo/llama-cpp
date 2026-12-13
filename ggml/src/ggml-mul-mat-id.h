#pragma once

#include "ggml.h"

// Slots 0 and 3 carry accumulation and activation precision, respectively.
// This private flag only tells dispatch that expert IDs can include -1.
enum { GGML_MUL_MAT_ID_SKIP_PARAM = 4 };

static inline bool ggml_mul_mat_id_can_skip(const struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_MUL_MAT_ID);
    return tensor->op_params[GGML_MUL_MAT_ID_SKIP_PARAM] != 0;
}

static inline void ggml_mul_mat_id_set_can_skip(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_MUL_MAT_ID);
    tensor->op_params[GGML_MUL_MAT_ID_SKIP_PARAM] = 1;
}
