#!/usr/bin/env bash
# Diagnostic captures only; paired primary throughput is measured without these tools.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
repo="$(cd "$LOCAL_DIR/../.." && pwd)";run="$PROJECT_TMP_ROOT/runs/context-cache-profiles";unit=llama-cache-context-profile-arm
[[ ! -e "$run" ]] || exit 1
! systemctl --user is-active --quiet llama-cache-context-compare
[[ "$(curl -fsS http://192.168.1.208:8112/metrics | awk '$1 == "llamacpp:requests_processing" {print $2}')" == 0 ]]
mkdir -p "$run" "$PROJECT_TMP_ROOT/runs/profiles"
monitor='';sampler=''
restore() { [[ -z "$monitor" ]] || { kill "$monitor" 2>/dev/null || true;wait "$monitor" 2>/dev/null || true; }; [[ -z "$sampler" ]] || wait "$sampler" 2>/dev/null || true;systemctl --user stop "$unit" 2>/dev/null || true;if [[ ! -e "$run/abort" ]];then systemctl --user start llama-qwen4;fi; }
trap restore EXIT
systemctl --user stop llama-qwen4
for label in old new;do
 if [[ $label == old ]];then bin="$HOME/.local/lib/llama-cpp/merged-tree-51a025a7";cache=2600;else bin="$PROJECT_TMP_ROOT/build/cache-context-fix/cuda/bin";cache=2531;fi
 for mode in cpu heap;do
  launcher='';[[ $mode != heap ]] || launcher="$repo/tools/local/heap-run.sh"
  systemd-run --user --unit="$unit" --working-directory="$repo" \
   --setenv="PROJECT_TMP_ROOT=$PROJECT_TMP_ROOT" --setenv="QW_BIN=$bin" --setenv=QW_HOST=127.0.0.1 --setenv=QW_PORT=8113 \
   --setenv=QW_CONTEXT=262144 --setenv="QW_MOE_CACHE_MIB=$cache" --setenv=QW_MOE_CACHE_SHARE=0.95 --setenv=QW_DRAFT_N=1 --setenv=GOMP_SPINCOUNT=1000 \
   --setenv=LD_PRELOAD= --setenv="QW_LAUNCHER=$launcher" --setenv=LLAMA_MOE_CACHE_TRACE= \
   --property=MemoryMax=44G --property=TasksMax=128 --property=RuntimeMaxSec=240 --property=TimeoutStopSec=45 --property=KillSignal=SIGINT \
   --property=StandardOutput=null --property="StandardError=append:$run/$label.$mode.server.log" "$repo/tools/local/serve-qwen4.sh"
  ready=0
  for _ in {1..75};do if curl -fsS http://127.0.0.1:8113/health > /dev/null 2>&1;then ready=1;break;fi; systemctl --user is-failed --quiet "$unit" && break;sleep 1;done
  [[ $ready == 1 ]]
  cg="$(systemctl --user show "$unit" -p ControlGroup --value)"
  pid="$(python3 -B - "$cg" <<'PY'
import pathlib,sys
for s in (pathlib.Path('/sys/fs/cgroup')/sys.argv[1].lstrip('/')/'cgroup.procs').read_text().split():
 try:
  if pathlib.Path('/proc/'+s+'/exe').resolve().name=='llama-server':print(s);break
 except FileNotFoundError:pass
PY
)";[[ "$pid" =~ ^[0-9]+$ ]]
  since="$(date -u +%FT%TZ)"
  (
   tick=0
   while kill -0 "$pid" 2>/dev/null;do
    csv="$(nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.total --format=csv,noheader,nounits)";echo "$(date -u +%FT%TZ), $csv"
    if ! awk -F, '{exit !($1<72 && $3-$2>=640)}' <<< "$csv";then touch "$run/abort";systemctl --user stop "$unit";exit 1;fi
    if (( tick % 5 == 0 ));then
     rc=0;sudo -n journalctl -k --since "$since" --quiet --no-pager -o cat -g 'NVRM: Xid|GPU has fallen off' > "$run/$label.$mode.faults" 2> "$run/$label.$mode.fault-errors" || rc=$?
     if (( rc > 1 )) || [[ -s "$run/$label.$mode.faults" || -s "$run/$label.$mode.fault-errors" ]];then
      touch "$run/abort";systemctl --user stop "$unit";exit 1
     fi
    fi
    tick=$((tick+1));sleep 1
   done
  ) > "$run/$label.$mode.gpu.csv" & monitor=$!
  if [[ $mode == cpu ]];then "$repo/tools/local/perf-qwen4.sh" "$pid" 18 > "$run/$label.perf.log" 2>&1 &sampler=$!;fi
  python3 -B "$repo/tools/local/bench-qwen4.py" --url http://127.0.0.1:8113 --pid "$pid" --label "$label-$mode-diagnostic" --warmups 1 --repeats 2 > "$run/$label.$mode.workload.jsonl"
  [[ -z "$sampler" ]] || { wait "$sampler";sampler=''; }
  grep -E '^Vm(HWM|RSS):' "/proc/$pid/status" > "$run/$label.$mode.memory.txt"
  kill "$monitor";wait "$monitor" 2>/dev/null || true;monitor=''
  systemctl --user stop "$unit"
  if [[ $mode == cpu ]];then mv "$PROJECT_TMP_ROOT/runs/profiles/cpu.perf.data" "$run/$label.perf.data";else
   file="$(find "$PROJECT_TMP_ROOT/runs/profiles" -maxdepth 1 -name 'heap-server*' -type f | head -1)";[[ -s $file ]];mv "$file" "$run/$label.heap.$(basename "$file" | awk -F. '{print $NF}')"
  fi
  sleep 3
 done
done
