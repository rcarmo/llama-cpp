#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
repo="$(cd "$LOCAL_DIR/../.." && pwd)"
purpose="${QW_COMPARE_PURPOSE:-merge-compare}"
[[ "$purpose" =~ ^[a-z][a-z0-9-]*$ ]] || exit 2
run="$PROJECT_TMP_ROOT/runs/$purpose"
context="${QW_COMPARE_CONTEXT:-131072}"
old_cache="${QW_OLD_CACHE_MIB:-5300}"; new_cache="${QW_NEW_CACHE_MIB:-5300}"
[[ "$context" =~ ^[0-9]+$ && "$old_cache" =~ ^[0-9]+$ && "$new_cache" =~ ^[0-9]+$ ]] || exit 2
old_bin="${QW_OLD_BIN:-$HOME/.local/lib/llama-cpp/017c3a785bf2}"
new_bin="${QW_NEW_BIN:-$PROJECT_TMP_ROOT/build/integration-cuda/bin}"
unit=llama-qwen4-compare-arm
mkdir -p "$run"
for bin in "$old_bin" "$new_bin"; do test -x "$bin/llama-server"; done
# Never compare while this project's compilers are active.
for job in llama-cpp-integration-cpu llama-cpp-integration-cuda llama-cpp-integration-vulkan llama-cache-context-build; do
    if systemctl --user is-active --quiet "$job"; then echo "Build still active: $job" >&2; exit 1; fi
done
processing=$(curl -fsS http://192.168.1.208:8112/metrics | awk '$1 == "llamacpp:requests_processing" {print $2}')
[[ "$processing" == 0 ]] || { echo 'Production must be idle before comparison' >&2; exit 1; }
was_active=0
systemctl --user is-active --quiet llama-qwen4 && was_active=1
monitor=''
restore() {
    local rc=$?
    trap - EXIT INT TERM
    [[ -z "$monitor" ]] || { kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; }
    systemctl --user stop "$unit" 2>/dev/null || true
    if [[ -f "$run/abort" ]]; then
        echo 'GPU safety guard triggered; no automatic production restart. Inspect before resuming.' >&2
    elif [[ "$was_active" == 1 ]]; then
        systemctl --user start llama-qwen4
    fi
    exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
systemctl --user stop llama-qwen4
run_arm() {
    local label="$1" bin="$2" cache="$3" pid ready=0
    echo "Starting $label at $(date -u +%FT%TZ)"
    systemd-run --user --unit="$unit" --working-directory="$repo" \
        --setenv="PROJECT_TMP_ROOT=$PROJECT_TMP_ROOT" \
        --setenv=GOMP_SPINCOUNT=1000 --setenv="QW_BIN=$bin" \
        --setenv=QW_HOST=127.0.0.1 --setenv=QW_PORT=8113 \
        --setenv="QW_CONTEXT=$context" --setenv="QW_MOE_CACHE_MIB=$cache" \
        --setenv=QW_DRAFT_N=1 --setenv=QW_PROFILE=default --setenv=QW_MOE_CACHE_SHARE=0.95 \
        --setenv=QW_THREADS=6 --setenv=QW_THREADS_BATCH=6 \
        --property=MemoryMax=44G --property=TasksMax=128 --property=RuntimeMaxSec=240 --property=TimeoutStopSec=45 --property=KillSignal=SIGINT \
        --property=StandardOutput=null --property="StandardError=append:$run/$label.server.log" \
        "$repo/tools/local/serve-qwen4.sh"
    for _ in {1..60}; do
        if curl -fsS http://127.0.0.1:8113/health >/dev/null 2>&1; then ready=1; break; fi
        systemctl --user is-failed --quiet "$unit" && break
        sleep 1
    done
    [[ "$ready" == 1 ]] || { echo "$label failed to load" >&2; return 1; }
    pid=$(systemctl --user show "$unit" -p MainPID --value)
    (
        while true; do
            if ! row=$(nvidia-smi --query-gpu=temperature.gpu,memory.used,utilization.gpu,power.draw,clocks.sm --format=csv,noheader,nounits); then
                touch "$run/abort"; systemctl --user stop "$unit"; exit 1
            fi
            stamp=$(date -u +%FT%TZ)
            printf '%s,%s\n' "$stamp" "$row" >> "$run/$label.gpu.csv"
            if read -r -a procstat < "/proc/$pid/stat" && read -r -a cpustat < /proc/stat; then
                read -r pressure < /proc/pressure/cpu || pressure=unavailable
                printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$stamp" "${procstat[9]}" "${procstat[11]}" "${procstat[13]}" "${procstat[14]}" "${cpustat[8]}" "${cpustat[4]}" "${cpustat[5]}" "$pressure" >> "$run/$label.cpu.csv"
            fi
            temp=${row%%,*}
            if (( temp >= 72 )); then touch "$run/abort"; systemctl --user stop "$unit"; exit 1; fi
            sleep 1
        done
    ) & monitor=$!
    python3 -B "$repo/tools/local/bench-qwen4.py" --url http://127.0.0.1:8113 \
        --label "$label" --pid "$pid" --warmups 4 --repeats 4 --long --long-decode --quality > "$run/$label.jsonl"
    if [[ "${QW_COMPARE_PROBS:-0}" == 1 ]]; then
        python3 -B "$repo/tools/local/cache/probability-probes.py" --url http://127.0.0.1:8113 --label "$label" > "$run/$label.probabilities.jsonl"
    fi
    grep -E '^Vm(HWM|RSS):|^Threads:' "/proc/$pid/status" > "$run/$label.memory.txt"
    kill "$monitor"; wait "$monitor" 2>/dev/null || true; monitor=''
    systemctl --user stop "$unit"
    tail -1 "$run/$label.jsonl"
    sleep 3
}
if (( $# == 0 )); then set -- old-a new-a old-b new-b; fi
for label in "$@"; do
    [[ "$label" =~ ^(old|new)-[a-z0-9]+$ ]] || { echo 'Invalid comparison label' >&2; exit 2; }
    [[ ! -e "$run/$label.jsonl" ]] || { echo "Refusing to overwrite an existing arm: $label" >&2; exit 2; }
    case "$label" in old-*) run_arm "$label" "$old_bin" "$old_cache" ;; new-*) run_arm "$label" "$new_bin" "$new_cache" ;; esac
done
echo "Comparison completed at $(date -u +%FT%TZ); production restoration follows."
