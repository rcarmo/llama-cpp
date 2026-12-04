# Qwen cache diagnostics

Read [the assessment and proposed runtime contract](../../../docs/local/rtx3060/qwen4-moe-cache-20261204.md) before running GPU work. These tools do not change production defaults.

From the checkout containing these helpers:

```sh
source tools/local/env.sh
bash tools/local/cache/run-trace.sh          # old/merged repeated-task transition pair
bash tools/local/cache/run-trace.sh mixed    # predefined varied merged workload
python3 -B tools/local/cache/build-replay.py
"$PROJECT_TMP_ROOT/build/qwen-cache-replay/class-h128/replay" \
  "$PROJECT_TMP_ROOT/runs/qwen-cache/new/routing.mct" \
  "$PROJECT_TMP_ROOT/runs/qwen-cache/new/events.bin" \
  "$PROJECT_TMP_ROOT/runs/qwen-cache/new/phases.json" 5300 0.95 \
  > "$PROJECT_TMP_ROOT/runs/qwen-cache/native-replay.json"
```

Trace jobs require an idle GPU/model service and hold an exclusive diagnostic lock. They temporarily stop the ordinary unit, use loopback port 8113, and restore it afterwards. A thermal/GPU failure leaves an abort marker and requires inspection. Completed output directories are never overwritten; analyse and dispose of the owned data before another capture.

The preload shim changes only the MCT1 trace file's buffering and records monotonic record timestamps. It refuses a second cache trace stream in one process. It is an observational diagnostic with overhead, not a production library. `test-stdio.py` runs its CPU-only concurrency/offset/close checks beneath project scratch.

The offline C++ runner includes the actual native ClassLRU source extracted at build time. Optional `build-replay.py --half-life 32|64|256` and `--lru` build explicitly labelled counterfactuals; they never edit the engine. The replayer's optional `age-prefill` argument injects prompt-length clock aging as defined in the report. It refuses unsupported scaled-bank geometry and malformed/truncated records. Fixed-route proxies cannot establish a runtime speedup, especially when placement changes future numerical routing.

All scratch is under the resolved canonical `llama-cpp` root: `build/qwen-cache*`, `runs/qwen-cache`, `tests/` and `logs/`. Never remove files while their owning unit runs. Immediately after analysis, remove raw routes/events, replies, telemetry, screen results, generated policy includes, matching replay binaries and logs. Keep source and concise measurements only. Do not copy raw data into reports or exports. Installed engines and verified model assets are outside cleanup scope.


`runtime-validation.py` implements the approved finite CLI-setting campaign, not an unattended tuner. It freezes input hashes, caps primary/held-out arms, enforces an overall deadline and per-arm cgroup/safety limits, and keeps the older production configuration unchanged. Its fixed dated run directory refuses reuse: inspect any existing unit/results before resuming; never launch a second copy to replay uncertain work. The completed 4 December campaign found no winner and did not promote a setting. See the report for the exact results and limits.


`test-refusal.py` is a CPU-only mocked regression: existing/expired runs must make no unit calls and must preserve terminal results. Run it before reusing controller code. The capacity helper's successful 256k probe is a separate experiment, not part of the CPU-share score; its data and the final faster-default decision are in the opt-in profile guide.
