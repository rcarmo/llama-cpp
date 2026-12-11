#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
repo="$(cd "$LOCAL_DIR/../.." && pwd)"; run="$PROJECT_TMP_ROOT/runs/context-cache-allocation"
[[ ! -e "$run" ]] || { echo 'Existing allocation probe: inspect before any rerun' >&2; exit 1; }
mkdir -p "$run"
[[ "$(curl -fsS http://192.168.1.208:8112/metrics | awk '$1 == "llamacpp:requests_processing" {print $2}')" == 0 ]]
unit=llama-cache-context-arm
restore() { systemctl --user stop "$unit" 2>/dev/null || true; systemctl --user start llama-qwen4; }
trap restore EXIT
systemctl --user stop llama-qwen4
for label in old new; do
 out="$run/$label";mkdir -p "$out"
 if [[ $label == old ]]; then bin="$HOME/.local/lib/llama-cpp/merged-tree-51a025a7"; cache=2600; else bin="$PROJECT_TMP_ROOT/build/cache-context-fix/cuda/bin";cache=2531;fi
 systemd-run --user --unit="$unit" --working-directory="$repo" \
  --setenv="PROJECT_TMP_ROOT=$PROJECT_TMP_ROOT" --setenv="QW_BIN=$bin" --setenv=QW_HOST=127.0.0.1 --setenv=QW_PORT=8113 \
  --setenv=QW_CONTEXT=262144 --setenv="QW_MOE_CACHE_MIB=$cache" --setenv=QW_MOE_CACHE_SHARE=0.95 --setenv=QW_DRAFT_N=1 --setenv=GOMP_SPINCOUNT=1000 \
  --setenv="LLAMA_MOE_CACHE_TRACE=$out/routing.mct" --setenv=LD_PRELOAD= --setenv=QW_LAUNCHER= \
  --property=MemoryMax=44G --property=TasksMax=128 --property=RuntimeMaxSec=180 --property=TimeoutStopSec=45 --property=KillSignal=SIGINT \
  --property=StandardOutput=null --property="StandardError=append:$out/server.log" "$repo/tools/local/serve-qwen4.sh"
 ready=0
 for _ in {1..60};do
  if curl -fsS http://127.0.0.1:8113/health > /dev/null 2>&1;then ready=1;break;fi
  systemctl --user is-failed --quiet "$unit" && break
  sleep 1
 done
 [[ $ready == 1 ]]
 curl -fsS http://127.0.0.1:8113/props > "$out/props.json"
 python3 -B "$repo/tools/local/bench-qwen4.py" --url http://127.0.0.1:8113 --label "allocation-$label" --warmups 0 --repeats 1 --quality > "$out/checks.jsonl"
 python3 -B "$repo/tools/local/cache/probability-probes.py" --label "$label" > "$out/probabilities.jsonl"
 nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv > "$out/gpu.csv"
 systemctl --user stop "$unit"
 python3 -B "$repo/tools/local/cache/inspect-allocation.py" "$out/routing.mct" --cache-mib "$cache" --share .95 > "$out/allocation.json"
 sleep 3
done
python3 -B - "$run" <<'PY'
import json,pathlib,sys,math
p=pathlib.Path(sys.argv[1]);old=json.loads((p/'old/allocation.json').read_text());new=json.loads((p/'new/allocation.json').read_text())
def trunk(x):return {tuple(g['layers']):(g['slots'],g['expert_bytes'])for g in x['groups']if 40 not in g['layers']}
assert trunk(old)==trunk(new),(trunk(old),trunk(new))
assert any(g['layers']==[40]for g in old['groups'])and all(40 not in g['layers']for g in new['groups'])
for label in ['old','new']:
 assert json.loads((p/label/'props.json').read_text())['default_generation_settings']['n_ctx']==262144
probs={k:[json.loads(s)for s in (p/k/'probabilities.jsonl').read_text().splitlines()]for k in ['old','new']}
errors=[];overlaps=[]
for a,b in zip(probs['old'],probs['new']):
 assert a['case']==b['case'];x=a['top_logprobs'];y=b['top_logprobs'];common=x.keys()&y.keys();overlaps.append(len(common))
 errors.extend(abs(x[t]-y[t])for t in common)
result={'old_allocation_bytes':old['allocated_bytes'],'new_allocation_bytes':new['allocated_bytes'],'saved_MiB':(old['allocated_bytes']-new['allocated_bytes'])/2**20,'active_slots':trunk(new).__repr__(),'probability_probe_shared_topk':overlaps,'max_abs_shared_logprob_error':max(errors),'mean_abs_shared_logprob_error':sum(errors)/len(errors)}
(p/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
PY
