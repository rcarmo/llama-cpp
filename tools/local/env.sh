#!/usr/bin/env bash
set -euo pipefail
LOCAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$LOCAL_DIR/project-tmp.sh"
export PROJECT_TMP_ROOT="$(project_tmp_resolve llama-cpp)"
project_tmp_init "$PROJECT_TMP_ROOT"
export TMPDIR="$PROJECT_TMP_ROOT/tests" TMP="$PROJECT_TMP_ROOT/tests" TEMP="$PROJECT_TMP_ROOT/tests"
export CCACHE_DIR="$PROJECT_TMP_ROOT/cache/ccache" CUDA_CACHE_PATH="$PROJECT_TMP_ROOT/cache/cuda"
export HF_HOME="$PROJECT_TMP_ROOT/cache/huggingface" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$CCACHE_DIR" "$CUDA_CACHE_PATH" "$HF_HOME"
