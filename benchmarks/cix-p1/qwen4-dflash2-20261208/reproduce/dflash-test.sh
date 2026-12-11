#!/bin/bash
# Trial server on port 9932 with 3 fixed prompts x 64 tokens; stop the production service first (memory).
# usage: dflash-test.sh <tag> <speculative args...>   env: B=<runtime bin dir>
B=${B:-$HOME/.local/lib/llama-qwen4/current/bin}
IQ4=/home/me/models/Qwen4-35B-A3B-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
O=${O:-$HOME/llama-cpp/tmp/llama-cpp/runs/dflash2-trial}; mkdir -p $O
tag=$1; shift
LD_LIBRARY_PATH=$B OMP_NUM_THREADS=8 taskset -c 0,1,6-11 $B/llama-server --model $IQ4 \
  --host 127.0.0.1 --port 9932 --ctx-size 32768 --parallel 1 --batch-size 2048 --ubatch-size 1024 --cache-prompt --cache-type-k q8_0 --cache-type-v q8_0 \
  -t 8 -tb 8 -td 8 -tbd 8 --poll 0 --device none --spec-draft-device none -ngl 0 -ngld 0 "$@" > $O/server-$tag.log 2>&1 & pid=$!
ok=0; for _ in $(seq 1 150); do curl -fsS http://127.0.0.1:9932/health >/dev/null 2>&1 && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 1; done
if [ $ok = 0 ]; then echo "$tag: server failed"; grep -iE "error|fail|abort|assert" $O/server-$tag.log | head -8; kill $pid 2>/dev/null; wait $pid 2>/dev/null; exit 1; fi
for i in 1 2 3; do
 P=$(sed -n ${i}p <<'PROMPTS'
Explain in practical detail how a CPU with big.LITTLE cores can improve language model inference. Give six concrete optimizations and keep the response compact.
Design a reliable cancellation protocol for a speculative-decoding server. Cover queued work, in-flight GPU copies, prompt-cache ownership, and recovery.
Compare SLRU and static hot-set caching for a mixture-of-experts model. Discuss repeated routing, distribution shift, upload cost, and memory pressure.
PROMPTS
)
 curl -sS --max-time 600 http://127.0.0.1:9932/completion -H 'Content-Type: application/json' -d "$(python3 -c 'import json,sys; print(json.dumps({"prompt":sys.argv[1],"n_predict":64,"temperature":0,"cache_prompt":False}))' "$P")" > $O/resp-$tag-$i.json
 python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); t=d["timings"]; print("%s req%s decode %.3f tok/s drafts %s/%s | %s" % (sys.argv[2], sys.argv[3], t["predicted_per_second"], t.get("draft_n_accepted"), t.get("draft_n"), d["content"][:60].replace("\n"," ")))' $O/resp-$tag-$i.json $tag $i 2>/dev/null || echo "$tag req$i FAILED"
done
grep -iE "dflash|target_layers|spec" $O/server-$tag.log | grep -viE "^.*srv +params" | head -6
kill $pid; wait $pid 2>/dev/null; sleep 2
