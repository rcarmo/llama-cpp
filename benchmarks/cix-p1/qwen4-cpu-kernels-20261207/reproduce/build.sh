#!/bin/bash
# Build the CIX P1 CPU runtime used by this campaign (see the report for the flag rationale).
#   - GGML_NATIVE=OFF: GCC 14 -mcpu=native on the mixed A720/A520 cluster resolves to
#     generic-armv8-a+features with generic tuning; name the target instead.
#   - -march=armv9.2-a+sve2+fp16 -mtune=cortex-a720: Armv9.2 with SVE2, I8MM, BF16, DOTPROD,
#     FP16 vector arithmetic; A720 scheduling. The A520 cores implement the same ISA.
#   - OpenMP stays on. The ggml threadpool (GGML_OPENMP=OFF) decoded ~1.5% faster in llama-bench
#     with strict pinning, but llama-server with an MTP draft runs one pool per context and the
#     pools oversubscribe the 8 cores (1.7-2.2 t/s). OpenMP shares one thread team.
#   - Vulkan off: PanVK is rejected for this model (see the 5 and 6 December reports).
#   - Web UI on, built from source (prebuilt bucket returns 401); needs Node >= 22 on PATH.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
VARIANT=${VARIANT:-cix-p1-a720}
JOBS=${JOBS:-12}
export PATH=/home/linuxbrew/.linuxbrew/bin:$PATH
make agent-configure BUILD_VARIANT="$VARIANT" CMAKE_ARGS="\
 -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv9.2-a+sve2+fp16 \
 -DCMAKE_C_FLAGS=-mtune=cortex-a720 -DCMAKE_CXX_FLAGS=-mtune=cortex-a720 \
 -DGGML_OPENMP=ON -DGGML_VULKAN=OFF \
 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
 -DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF \
 -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
make agent-build BUILD_VARIANT="$VARIANT" JOBS="$JOBS" \
 BUILD_ARGS="--target llama-server llama-bench llama-completion llama-perplexity test-backend-ops"
