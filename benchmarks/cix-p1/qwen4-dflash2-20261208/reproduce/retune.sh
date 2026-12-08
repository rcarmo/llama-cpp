#!/bin/bash
# Retune the CIX P1 service options. Stops the service, restores it on exit.
set -u
export XDG_RUNTIME_DIR=/run/user/$(id -u)
SVC=llama-qwen4-cix-p1.service
trap 'systemctl --user start "$SVC"' EXIT
systemctl --user stop "$SVC"
B=$HOME/.local/lib/llama-qwen4/current/bin
IQ4=/home/me/models/Qwen4-35B-A3B-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
DRAFT=/home/me/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf
O=${O:-$HOME/llama-cpp/tmp/llama-cpp/runs/tune-$(readlink $HOME/.local/lib/llama-qwen4/current)}
mkdir -p "$O"
run() {
 tag=$1; shift
 LD_LIBRARY_PATH=$B OMP_NUM_THREADS=8 taskset -c 0,1,6-11 $B/llama-server --model $IQ4 --spec-draft-model $DRAFT \
  --spec-type draft-mtp --spec-draft-n-min 1 --spec-draft-n-max 1 --host 127.0.0.1 --port 9932 \
  --ctx-size 524288 --parallel 4 --threads 8 --threads-batch 8 --threads-draft 8 --threads-batch-draft 8 --poll 0 \
  --batch-size 2048 --ubatch-size 1024 --cache-prompt --cache-type-k q8_0 --cache-type-v q8_0 \
  --device none --spec-draft-device none --n-gpu-layers 0 --n-gpu-layers-draft 0 "$@" > "$O/server-$tag.log" 2>&1 & pid=$!
 for _ in $(seq 1 240); do curl -fsS http://127.0.0.1:9932/health >/dev/null 2>&1 && break; sleep 1; done
 echo "== $tag $*"
 grep -oiE "flash_attn *= *[a-z0-9]+|flash attention [a-z ]+|n_ctx_seq *= *[0-9]+|checkpoint[a-z_ ]*= *[0-9-]+" "$O/server-$tag.log" | sort -u | head -6
 TAG=$tag python3 "$(dirname "$0")/retune.py"
 ps -o rss= -p $pid | awk '{printf "  RSS %.1f GiB\n", $1/1048576}'
 kill $pid; wait $pid 2>/dev/null; sleep 2
}
run A
run B -fa on
run C --checkpoint-min-step 1024
