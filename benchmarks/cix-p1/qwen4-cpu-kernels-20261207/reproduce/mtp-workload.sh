#!/bin/bash
# End-to-end MTP server workload: production runtime vs. a candidate build.
# usage: mtp-workload.sh <run-dir>
# Stops the production user service for the run (trial server on port 9932) and restores it on exit.
set -uo pipefail
R=${1:?run dir}
mkdir -p "$R"
export XDG_RUNTIME_DIR=/run/user/$(id -u)
SVC=llama-qwen4-cix-p1.service
trap 'systemctl --user start "$SVC"; wait 2>/dev/null' EXIT
systemctl --user stop "$SVC"
IQ4=/home/me/models/Qwen4-35B-A3B-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
DRAFT=/home/me/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf
BASE=${BASE:-$HOME/.local/lib/llama-qwen4/current/bin}
NEW=${NEW:-$HOME/llama-cpp/tmp/llama-cpp/build/llama-cpp-3371869768/cix-p1-a720/bin}
PROMPTS=(
 'Explain in practical detail how a CPU with big.LITTLE cores can improve language model inference. Give six concrete optimizations and keep the response compact.'
 'Design a reliable cancellation protocol for a speculative-decoding server. Cover queued work, in-flight GPU copies, prompt-cache ownership, and recovery.'
 'Compare SLRU and static hot-set caching for a mixture-of-experts model. Discuss repeated routing, distribution shift, upload cost, and memory pressure.'
)
# long prompt for prefill: repo docs, about 2K tokens, no prompt cache reuse
LONG=$(head -c 9000 "$HOME/llama-cpp/docs/build.md")
printf 'build\trequest\tprompt_n\tprompt_tok_s\tpredicted_n\tpredicted_tok_s\tdraft_accepted\n' >"$R/mtp-workload.tsv"
run() {
 name=$1; bin=$2; shift 2
 LD_LIBRARY_PATH="$bin" taskset -c 0,1,6-11 "$bin/llama-server" \
  --model "$IQ4" --spec-draft-model "$DRAFT" --spec-type draft-mtp --spec-draft-n-min 1 --spec-draft-n-max 1 \
  --host 127.0.0.1 --port 9932 --ctx-size 32768 --parallel 1 --batch-size 2048 --ubatch-size 512 \
  --cache-prompt --cache-type-k q8_0 --cache-type-v q8_0 \
  --threads 8 --threads-batch 8 --threads-draft 8 --threads-batch-draft 8 \
  --device none --spec-draft-device none --n-gpu-layers 0 --n-gpu-layers-draft 0 "$@" \
  >"$R/server-$name.log" 2>&1 & pid=$!
 for _ in $(seq 1 180); do curl -fsS http://127.0.0.1:9932/health >/dev/null 2>&1 && break; kill -0 "$pid" 2>/dev/null || break; sleep 1; done
 i=0
 for p in "${PROMPTS[@]}" "$LONG"; do
  i=$((i+1))
  n=96; [ $i = 4 ] && n=32
  python3 -c 'import json,sys; print(json.dumps({"prompt":sys.argv[1],"n_predict":int(sys.argv[2]),"temperature":0,"cache_prompt":False}))' "$p" $n >"$R/req-$name-$i.json"
  curl --max-time 600 -sS http://127.0.0.1:9932/completion -H 'Content-Type: application/json' --data-binary "@$R/req-$name-$i.json" >"$R/resp-$name-$i.json" || :
  python3 - "$name" "$i" "$R/resp-$name-$i.json" >>"$R/mtp-workload.tsv" <<'PY'
import json,sys
name,i,f=sys.argv[1:]
try:
    t=json.load(open(f))['timings']
    print(name,i,t['prompt_n'],round(t['prompt_per_second'],3),t['predicted_n'],round(t['predicted_per_second'],3),f"{t.get('draft_n_accepted',0)}/{t.get('draft_n',0)}",sep='\t')
except Exception as e:
    print(name,i,'FAILED',e,sep='\t')
PY
 done
 kill -TERM "$pid" 2>/dev/null || :; for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done; kill -KILL "$pid" 2>/dev/null || :; wait "$pid" 2>/dev/null || :
 sleep 3
}
run base "$BASE" --poll 0
run new "$NEW" --poll 0
column -t "$R/mtp-workload.tsv"
