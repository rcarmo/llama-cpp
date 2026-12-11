#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
revision=017c3a785bf2
bin="${QW_BIN:-$HOME/.local/lib/llama-cpp/$revision}/llama-server"
model_dir="${QW_MODEL_DIR:-/workspace/models/qwen4-35b-a3b}"
case "${QW_PROFILE:-default}" in
  default) cache=3800; spec=(--spec-type draft-mtp --spec-draft-n-max "${QW_DRAFT_N:-2}" --spec-draft-n-ubatch 64) ;;
  nospec) cache=4300; spec=() ;;
  *) echo 'QW_PROFILE must be default or nospec' >&2; exit 2 ;;
esac
args=(--moe-cache-mib "${QW_MOE_CACHE_MIB:-$cache}" --moe-cache-cpu-share "${QW_MOE_CACHE_SHARE:-0.95}")
export LD_LIBRARY_PATH="$(dirname "$bin")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
runner=(); [[ -z "${QW_LAUNCHER:-}" ]] || runner=("$QW_LAUNCHER")
exec "${runner[@]}" "$bin" -m "$model_dir/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  --alias qwen4-35b-a3b --host "${QW_HOST:-192.168.1.208}" --port "${QW_PORT:-8112}" \
  -ngl 99 --cpu-moe --fit off -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on \
  "${args[@]}" -ctk q8_0 -ctv q8_0 -ub "${QW_UBATCH:-1024}" -c "${QW_CONTEXT:-131072}" -fa on \
  "${spec[@]}" -t "${QW_THREADS:-6}" -tb "${QW_THREADS_BATCH:-6}" \
  --parallel 1 --jinja --metrics --no-ui-mcp-proxy --cors-origins "${QW_ORIGINS:-http://192.168.1.208:8112,https://sandbox.shire-bearded.ts.net:8444}" --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 "$@"
