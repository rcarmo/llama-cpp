#!/bin/bash
set -uo pipefail
export XDG_RUNTIME_DIR=/run/user/$(id -u)
R=/home/me/llama-cpp/tmp/llama-cpp/runs/hetero-cores-ced17dad9b61/llama-cpp-3371869768/cix-p1-noomp
B=/home/me/llama-cpp/tmp/llama-cpp/build/llama-cpp-3371869768/cix-p1-vulkan/bin
Q4=/home/me/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
IQ4=/home/me/models/Qwen4-35B-A3B-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
DRAFT=/home/me/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf
SVC=llama-qwen4-cix-p1.service
PROMPTS=(
 'Explain in practical detail how a CPU with big.LITTLE cores can improve language model inference. Give six concrete optimizations and keep the response compact.'
 'Design a reliable cancellation protocol for a speculative-decoding server. Cover queued work, in-flight GPU copies, prompt-cache ownership, and recovery.'
 'Compare SLRU and static hot-set caching for a mixture-of-experts model. Discuss repeated routing, distribution shift, upload cost, and memory pressure.'
)
trap 'systemctl --user start "$SVC"; wait 2>/dev/null' EXIT
systemctl --user stop "$SVC"
printf 'model\tmedian_tok_s\tsamples\tdraft_acceptance\tgenerated_tokens\tstatus\n' >"$R/iq4-workload.tsv"
run() {
 name=$1; model=$2
 LD_LIBRARY_PATH="$B" taskset -c 0,1,6-11 "$B/llama-server" \
  --model "$model" --spec-draft-model "$DRAFT" --spec-type draft-mtp --spec-draft-n-min 1 --spec-draft-n-max 1 \
  --host 127.0.0.1 --port 9932 --ctx-size 32768 --parallel 1 --batch-size 2048 --ubatch-size 512 \
  --cache-prompt --cache-type-k q8_0 --cache-type-v q8_0 \
  --threads 8 --threads-batch 8 --threads-draft 8 --threads-batch-draft 8 --poll 0 \
  --device none --spec-draft-device none --n-gpu-layers 0 --n-gpu-layers-draft 0 \
  --log-verbosity 1 --log-file "$R/iq4-$name.log" >"$R/iq4-$name.out" 2>&1 & pid=$!
 ok=0
 for _ in $(seq 1 180); do curl -fsS http://127.0.0.1:9932/health >/dev/null 2>&1 && { ok=1; break; }; kill -0 "$pid" 2>/dev/null || break; sleep 1; done
 if [ "$ok" = 1 ]; then
  for i in 0 1 2; do
   python3 - "${PROMPTS[$i]}" <<'PY' >"$R/iq4-$name-request-$((i+1)).json"
import json,sys
print(json.dumps({'prompt':sys.argv[1], 'n_predict':96, 'temperature':0, 'cache_prompt':True}))
PY
   curl --max-time 300 -sS http://127.0.0.1:9932/completion -H 'Content-Type: application/json' --data-binary "@$R/iq4-$name-request-$((i+1)).json" >"$R/iq4-$name-$((i+1)).json" 2>"$R/iq4-$name-$((i+1)).err" || :
  done
 fi
 kill -TERM "$pid" 2>/dev/null || :; for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done; kill -KILL "$pid" 2>/dev/null || :; wait "$pid" 2>/dev/null || :
 python3 - "$name" "$R" <<'PY' >>"$R/iq4-workload.tsv"
import json,statistics,sys
name,r=sys.argv[1:]; xs=[]; accept=[]; generated=0
for i in (1,2,3):
 try:
  t=json.load(open(f'{r}/iq4-{name}-{i}.json'))['timings']; xs.append(t['predicted_per_second']); generated += t['predicted_n']; accept.append(f"{t.get('draft_n_accepted',0)}/{t.get('draft_n',0)}")
 except Exception: pass
print(name,round(statistics.median(xs),3) if xs else 'FAILED',' '.join(f'{x:.3f}' for x in xs),' '.join(accept),generated,'OK' if len(xs)==3 else 'FAILED',sep='\t')
PY
 sleep 5
}
run q4_k_m "$Q4"
run iq4_xs "$IQ4"
cat "$R/iq4-workload.tsv"
