#!/bin/bash
set -uo pipefail
export XDG_RUNTIME_DIR=/run/user/$(id -u)
R=/home/me/llama-cpp/tmp/llama-cpp/runs/hetero-cores-ced17dad9b61/llama-cpp-3371869768/cix-p1-noomp
B=/home/me/llama-cpp/tmp/llama-cpp/build/llama-cpp-3371869768/cix-p1-vulkan/bin
M=/home/me/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
REQ='{"prompt":"Compare static and segmented-LRU caching for mixture-of-experts inference. Explain hit rate, upload overhead, and distribution shift in a compact technical answer.","n_predict":128,"temperature":0,"cache_prompt":false}'
trap 'systemctl --user start llama-qwen4-cix-p1.service; wait 2>/dev/null' EXIT
systemctl --user stop llama-qwen4-cix-p1.service
run() {
 name=$1; budget=$2
 LD_LIBRARY_PATH=$B taskset -c 0,1,6-11 $B/llama-server -m $M --host 127.0.0.1 --port 9932 -c 4096 --parallel 1 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -t 8 -tb 8 --poll 0 -ngl 0 -dev Vulkan0 -cmoe --no-host --no-op-offload --sched-async-cpu --moe-cache-mib $budget --moe-cache-device Vulkan0 -lv 4 >$R/eviction-stats-$name.log 2>&1 & pid=$!
 for _ in $(seq 1 180); do curl -fsS http://127.0.0.1:9932/health >/dev/null 2>&1 && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
 curl --max-time 300 -sS http://127.0.0.1:9932/completion -H 'Content-Type: application/json' -d "$REQ" >$R/eviction-stats-$name.json 2>$R/eviction-stats-$name.err || :
 kill -TERM $pid 2>/dev/null || :; for _ in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -KILL $pid 2>/dev/null || :; wait $pid 2>/dev/null || :
 sleep 3
}
run 600 600
run 2400 2400
