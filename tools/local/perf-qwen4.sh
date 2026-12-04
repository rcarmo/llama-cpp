#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
pid="${1:?Usage: perf-qwen4.sh PID [seconds]}"; seconds="${2:-18}"
[[ "$pid" =~ ^[0-9]+$ && "$seconds" =~ ^[0-9]+$ ]] || exit 2
mkdir -p "$PROJECT_TMP_ROOT/cache/perf" "$PROJECT_TMP_ROOT/runs/profiles"
# Software sampling works in the VM. Never create a home-directory build-id cache.
exec sudo -n perf --buildid-dir "$PROJECT_TMP_ROOT/cache/perf" record --no-buildid-cache -e cpu-clock:u -F 19 --call-graph fp -m 256 -p "$pid" -o "$PROJECT_TMP_ROOT/runs/profiles/cpu.perf.data" -- sleep "$seconds"
