#!/bin/bash
# Live CIX P1 Qwen4 service profile from the 5 December 2026 campaign.
# Override paths with environment variables; the defaults match the campaign host.
set -euo pipefail

LLAMA_SERVER=${LLAMA_SERVER:-/home/me/llama-cpp/tmp/llama-cpp/build/llama-cpp-3371869768/cix-p1-vulkan/bin/llama-server}
MODEL_DIR=${MODEL_DIR:-/home/me/models/Qwen4-35B-A3B}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-9931}
# A720 cores on the CIX P1; CPUs 2-5 are A520 and slow the whole worker pool.
CPU_LIST=${CPU_LIST:-0,1,6-11}

export OMP_NUM_THREADS=8
export MALLOC_ARENA_MAX=2

exec taskset -c "$CPU_LIST" "$LLAMA_SERVER" \
  --model "$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  --spec-draft-model "$MODEL_DIR/mtp-Qwen4-35B-A3B-Q8_0.gguf" \
  --spec-type draft-mtp \
  --spec-draft-n-min 1 --spec-draft-n-max 1 \
  --host "$HOST" --port "$PORT" --webui \
  --ctx-size 32768 --parallel 1 --threads 8 --threads-batch 8 \
  --threads-draft 8 --threads-batch-draft 8 --poll 0 \
  --batch-size 2048 --ubatch-size 512 --cache-prompt \
  --cache-type-k q8_0 --cache-type-v q8_0 --n-gpu-layers 0 \
  --device none --spec-draft-device none --n-gpu-layers-draft 0 \
  --alias qwen4-35b-a3b-q4-k-m
