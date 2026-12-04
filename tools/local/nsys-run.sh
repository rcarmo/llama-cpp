#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec /usr/local/cuda/bin/nsys profile --sample=none --cpuctxsw=none --trace=cuda,osrt --cuda-memory-usage=true --force-overwrite=true -o "$PROJECT_TMP_ROOT/runs/profiles/qwen4-gpu" "$@"
