#include "../src/llama-moe-cache.h"

#include <array>
#include <cstdio>

static int failures = 0;
static void check(bool passed, const char * name) {
    if (!passed) { std::fprintf(stderr, "FAIL: %s\n", name); ++failures; }
}
static size_t active(enum llama_context_type type, uint32_t all, uint32_t nextn, int32_t router) {
    size_t count = 0;
    for (uint32_t il = 0; il < all; ++il) {
        count += llama_moe_cache_layer_is_active(type, all, nextn, router, il);
    }
    return count;
}
int main() {
    check(active(LLAMA_CONTEXT_TYPE_DEFAULT, 41, 1, -1) == 40, "Qwen4 target excludes appended head");
    for (uint32_t il = 0; il < 40; ++il) {
        check(llama_moe_cache_layer_is_active(LLAMA_CONTEXT_TYPE_DEFAULT, 41, 1, -1, il), "every trunk layer remains active");
    }
    check(!llama_moe_cache_layer_is_active(LLAMA_CONTEXT_TYPE_DEFAULT, 41, 1, -1, 40), "head is filtered before grouping/budgeting");
    check(active(LLAMA_CONTEXT_TYPE_MTP, 41, 1, -1) == 41, "MTP context retains conservative graph coverage");
    check(active(LLAMA_CONTEXT_TYPE_DEFAULT, 67, 3, -1) == 64, "multiple appended heads excluded");
    check(active(LLAMA_CONTEXT_TYPE_MTP, 67, 3, -1) == 67, "MTP may switch between appended heads");
    check(active(LLAMA_CONTEXT_TYPE_DEFAULT, 40, 0, -1) == 40, "no-NextN model unchanged");
    check(active(LLAMA_CONTEXT_TYPE_DEFAULT, 41, 1, 40) == 41, "router-style NextN model unchanged");
    check(active(LLAMA_CONTEXT_TYPE_DEFAULT, 1, 1, -1) == 1, "all-NextN model unchanged");
    check(active(LLAMA_CONTEXT_TYPE_DEFAULT, 2, 3, -1) == 2, "invalid counts do not underflow in the predicate");
    check(active(static_cast<llama_context_type>(99), 41, 1, -1) == 41, "unknown context remains conservative");
    std::array<size_t, 4> groups = {};
    for (size_t il = 0; il < 41; ++il) {
        if (llama_moe_cache_layer_is_active(LLAMA_CONTEXT_TYPE_DEFAULT, 41, 1, -1, il)) {
            ++groups[il < 8 ? 0 : il < 32 ? 1 : il < 40 ? 2 : 3];
        }
    }
    check(groups == std::array<size_t, 4>{8, 24, 8, 0}, "inactive-only tensor layout receives no group membership");
    if (!failures) { std::puts("MoE context/trunk/router/NextN allocation predicate checks passed"); }
    return failures ? 1 : 0;
}
