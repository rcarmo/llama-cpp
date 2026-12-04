#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
repo="$(cd "$LOCAL_DIR/../.." && pwd)"; run="$PROJECT_TMP_ROOT/runs/qwen-cache"
project_path_usable "$run" && project_path_usable "$PROJECT_TMP_ROOT/build/qwen-cache"
mkdir -p "$run" "$PROJECT_TMP_ROOT/build/qwen-cache"
exec 9>"$run/job.lock"
flock -n 9 || { echo 'A cache trace job already owns the diagnostic files' >&2; exit 1; }
mode="${1:-transition}"; labels=(old new)
if [[ "$mode" == mixed ]]; then labels=(new-mixed); elif [[ "$mode" != transition ]]; then exit 2; fi
gcc -O2 -Wall -Wextra -shared -fPIC "$repo/tools/local/cache/trace-stdio.c" -o "$PROJECT_TMP_ROOT/build/qwen-cache/trace-stdio.so" -ldl -pthread
for label in "${labels[@]}"; do [[ ! -e "$run/$label" ]] || { echo "Already exists: $run/$label" >&2; exit 2; }; done
[[ "$(curl -fsS http://192.168.1.208:8112/metrics | awk '$1 == "llamacpp:requests_processing" {print $2}')" == 0 ]]
unit=llama-qwen4-cache-arm
restore() {
 local rc=$?; trap - EXIT INT TERM
 systemctl --user stop "$unit" 2>/dev/null || true
 [[ -f "$run/abort" ]] || systemctl --user start llama-qwen4
 exit "$rc"
}
trap restore EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
systemctl --user stop llama-qwen4
for label in "${labels[@]}"; do
 out="$run/$label"; [[ ! -e "$out" ]] || { echo "Already exists: $out" >&2; exit 2; }; mkdir -p "$out"
 if [[ $label == old ]]; then bin="$HOME/.local/lib/llama-cpp/017c3a785bf2"; else bin="$HOME/.local/lib/llama-cpp/merged-tree-51a025a7"; fi
 systemd-run --user --unit="$unit" --working-directory="$repo" \
   --setenv="PROJECT_TMP_ROOT=$PROJECT_TMP_ROOT" --setenv="QW_BIN=$bin" \
   --setenv=GOMP_SPINCOUNT=1000 --setenv=QW_MOE_CACHE_MIB=5300 --setenv=QW_DRAFT_N=1 --setenv=QW_CONTEXT=131072 \
   --setenv=QW_HOST=127.0.0.1 --setenv=QW_PORT=8113 \
   --setenv="LLAMA_MOE_CACHE_TRACE=$out/routing.mct" --setenv="QW_CACHE_EVENTS=$out/events.bin" \
   --setenv="LD_PRELOAD=$PROJECT_TMP_ROOT/build/qwen-cache/trace-stdio.so" \
   --property=StandardOutput=null --property="StandardError=append:$out/server.log" "$repo/tools/local/serve-qwen4.sh"
 ready=0
 for _ in {1..60}; do
   if curl -fsS http://127.0.0.1:8113/health >/dev/null 2>&1; then ready=1; break; fi
   systemctl --user is-failed --quiet "$unit" && break
   sleep 1
 done
 [[ $ready == 1 ]]
 pid=$(systemctl --user show "$unit" -p MainPID --value)
 python3 -B "$repo/tools/local/cache/capture.py" --out "$out" --pid "$pid" --label "$label" --mode "$mode"
 systemctl --user stop "$unit"
 sleep 3
done
