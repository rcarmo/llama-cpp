#!/usr/bin/env bash
set -euo pipefail
LOCAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$LOCAL_DIR/project-tmp.sh"
export PROJECT_TMP_ROOT="$(project_tmp_resolve llama-cpp)"
project_tmp_init "$PROJECT_TMP_ROOT"
export TMPDIR="$PROJECT_TMP_ROOT/tests" TMP="$PROJECT_TMP_ROOT/tests" TEMP="$PROJECT_TMP_ROOT/tests"
export CCACHE_DIR="$PROJECT_TMP_ROOT/cache/ccache" CUDA_CACHE_PATH="$PROJECT_TMP_ROOT/cache/cuda"
export HF_HOME="$PROJECT_TMP_ROOT/cache/huggingface" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PROJECT_TMP_ROOT/cache/xdg" BUN_INSTALL_CACHE_DIR="$PROJECT_TMP_ROOT/cache/bun"
export npm_config_cache="$PROJECT_TMP_ROOT/cache/npm" PIP_CACHE_DIR="$PROJECT_TMP_ROOT/cache/pip" UV_CACHE_DIR="$PROJECT_TMP_ROOT/cache/uv"
export __GL_SHADER_DISK_CACHE_PATH="$PROJECT_TMP_ROOT/cache/nvidia"
mkdir -p "$CCACHE_DIR" "$CUDA_CACHE_PATH" "$HF_HOME" "$XDG_CACHE_HOME" "$BUN_INSTALL_CACHE_DIR" "$npm_config_cache" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$__GL_SHADER_DISK_CACHE_PATH"
