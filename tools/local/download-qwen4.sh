#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
model_dir="${QW_MODEL_DIR:-/workspace/models/qwen4-35b-a3b}"
mkdir -p "$model_dir" "$PROJECT_TMP_ROOT/runs/download"
base=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3ef64303abd0e81681d257437fc35d1ab0d49519/UD-Q4_K_M
get() {
  local name="$1" hash="$2" target="$model_dir/$1" part="$PROJECT_TMP_ROOT/runs/download/$1.partial"
  if [[ -f "$target" ]]; then printf '%s  %s\n' "$hash" "$target" | sha256sum -c -; return; fi
  aria2c --continue=true --max-connection-per-server=8 --split=8 --min-split-size=32M --max-tries=8 --retry-wait=5 --connect-timeout=30 --timeout=120 --file-allocation=none --allow-overwrite=false --auto-file-renaming=false --summary-interval=30 --console-log-level=warn --dir="$(dirname "$part")" --out="$(basename "$part")" "$base/$name"
  printf '%s  %s\n' "$hash" "$part" | sha256sum -c -
  mv "$part" "$target"
}
get Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76 &
p1=$!
get Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 &
p2=$!
rc=0; wait "$p1" || rc=1; wait "$p2" || rc=1
exit "$rc"
