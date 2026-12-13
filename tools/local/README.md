# Local Qwen4 service

Start with the [setup and tuning guide](../../docs/local/rtx3060/qwen4-35b-a3b-20261204.md). Example systemd and env files are beside this report.

Qwen4-35B-A3B runs with the recipe at https://github.com/davidghatley/3060-recipes/tree/main/qwen4-35b-a3b.
The user service starts at boot (linger is enabled), with a LAN UI and an HTTPS tailnet endpoint. This is a local deployment, not an upstream release or a full model-quality certification.

## Source and assets

- Checkout: `/workspace/projects/llama-cpp`, branch `main` after local merge; the selected runtime is fixed core a039c5a7d.
- `origin` is `rcarmo/llama-cpp`; `upstream` is `ggml-org/llama.cpp`.
- Selected engine: context-aware cache core `a039c5a7d`; original upstream `017c3a785bf2118947b3593f5f7696d4225f0306` is retained for rollback.
- Selected binary: `/home/agent/.local/lib/llama-cpp/context-a039c5a7d/`; the two older installed engines remain rollback/control assets.
- Weights: `/workspace/models/qwen4-35b-a3b/`; Unsloth snapshot `3ef64303abd0e81681d257437fc35d1ab0d49519`, UD-Q4_K_M model and n-gram table. `download-qwen4.sh` verifies the recipe's SHA-256 asset checksums before installing them. Vision projector is not installed; vision is not tested.
- The unused `/opt/llama.cpp` checkout was removed with approval after checking active mappings and model assets. Old user service definitions remain unchanged and stopped.
- The context-aware cache change is qualified separately from the original recipe. See the [cache report](../../docs/local/rtx3060/qwen4-moe-cache-20261204.md) for all paired, numerical, CPU/allocation and near-window results.

## Build and scratch

Run `make install` to configure the CUDA sm_86 Release build and install the server and libraries. CUDA 12.8 is at `/usr/local/cuda`; the built-in UI is embedded by the upstream CMake target. `make paths` prints the paths used by all local helpers.

Scratch uses canonical project name `llama-cpp`. Local use prefers `/workspace/tmp/llama-cpp`; CI uses `${RUNNER_TEMP}`, then the original inherited `${TMPDIR}`, then `/tmp`, always appending `/llama-cpp`. `PROJECT_TMP_BASE=/absolute/base` selects a base; compatible `PROJECT_TMP_ROOT=/absolute/base/llama-cpp` selects the root. Both overrides must agree and pass ownership, symlink and writability checks. No `/workspace` helper is required; the resolver is vendored in `tools/local`.

- `cache/{ccache,cuda,huggingface,perf}/`: `CCACHE_DIR`, `CUDA_CACHE_PATH`, `HF_HOME`, and explicit perf build-id directory (cache writes disabled in the helper).
- `build/cuda/`: CMake/Ninja output.
- `tests/`: `TMPDIR`, `TMP`, `TEMP`; Python bytecode is disabled.
- `runs/<purpose>/`: downloads and bounded diagnostic captures.
- `logs/`: disposable build/test output.

`make clean` removes only this project's CUDA build tree and refuses while the build or server service is active. Stop other owned diagnostics first. Never remove live files, installed binaries, model assets, other projects' data or source. Delete captures, scratch builds and disposable logs after analysis. Keep only the measurements below. Workspace and CI `/tmp` resolution have been checked.

## Operate

```sh
systemctl --user start llama-qwen4
systemctl --user stop llama-qwen4
systemctl --user status llama-qwen4
```

Defaults are in `tools/local/serve-qwen4.sh`. Persistent overrides belong in `~/.config/llama-cpp/qwen4.env` (KEY=value lines); restart the service after changes. `QW_PROFILE=nospec` disables MTP and uses a separate MoE cache default. Other overrides: `QW_MOE_CACHE_MIB`, `QW_MOE_CACHE_SHARE`, `QW_THREADS`, `QW_THREADS_BATCH`, `QW_UBATCH`, `QW_CONTEXT`, `QW_DRAFT_N`, `QW_HOST`, `QW_PORT`, `QW_BIN`, `QW_MODEL_DIR`, `QW_ORIGINS`.

The unauthenticated API/UI is intended for the trusted private LAN only. It binds to `192.168.1.208:8112`, not all interfaces. There is no public tunnel. The optional MCP network proxy is disabled. LAN HTTP is not encrypted. HTTPS is available at `https://sandbox.shire-bearded.ts.net:8444/` through Tailscale Serve, tailnet-only. Existing port 8443 is unchanged. Both URLs were browser-tested, including a real HTTPS UI chat. Access control is the trusted LAN/tailnet boundary, not a per-user model API login. No public Funnel was enabled.

Thinking is enabled by the model template. Set `chat_template_kwargs: {"enable_thinking": false}` per API request to disable it. The API base is `http://192.168.1.208:8112/v1`; model alias is `qwen4-35b-a3b`. `/health`, `/v1/models` and `/metrics` provide checks.

## Historical recipe and 131k measurements

The active profile now uses 262144 context, q8 target KV, cache 2531 MiB, CPU share 0.95 and MTP1. It passed 250096-token uncached retrieval. Short decode is around 44-45 tok/s; the roughly 53 tok/s 131k profile below is retained for rollback. Current measurements and browser limitations are in the linked cache report.

Host has six virtual CPUs on an i7-12700, 62 GiB RAM and an RTX 3060 12 GiB. The existing GPU power cap is 100 W (factory default 170 W); it is not changed. Hardware cycle counters are unavailable in this VM; software CPU-clock sampling works with root. PCIe is x16 (idle Gen1, maximum Gen4).

### Initial diagnostic, 2026-12-04

Both pinned weight checksums passed. The server became ready in 3.2 s with warm page cache. LAN and tailnet HTTPS UI both returned 200, loaded Llama Chat with no browser exceptions or failed assets, and an HTTPS UI chat answered 23 * 17 correctly. The host does not resolve its own tailnet DNS name; local TLS checks used the actual tailnet IP with the hostname retained for SNI/certificate verification. Tailnet clients with MagicDNS should resolve it normally.

Recipe settings (3800 MiB cache, 0.95 CPU share, MTP2) used 9797 MiB idle and 9961 MiB after short inference. First cold-cache coding generation was 17.1 tok/s; subsequent runs rose to 31.4, 43.8 and 47.8 tok/s. Warm expert-cache state matters; comparisons use fixed warmups and separate cold-start numbers. Arithmetic and JSON prime-list checks passed.

A 50 s software CPU-clock/DWARF diagnostic captured 22,032 samples with none lost. About 93.3% self CPU samples were in libgomp, predominantly two spin loops; disassembly confirms PAUSE/poll loops at offsets 0x258a0 and 0x256c2. CPU quantised dot products were 1.80% q5_K and 0.98% q4_K in this heavily instrumented capture. Cumulative stacks lead through ggml CPU graph execution into OpenMP barriers. GPU utilisation during this diagnostic had 16% median / 82% peak and power 35.25 W median / 68.35 W peak. The profiler caused severe overhead (the covered 256-token answer took 51.4 s); these percentages are diagnostic evidence, not an uninstrumented wall-time attribution. The following uninstrumented steady runs were 45.6-49.6 tok/s, median 47.2 (four runs). Raw capture and GPU sample log were deleted after analysis. The configuration tests below use uninstrumented matched workloads.

The first heaptrack probe profiled the launcher interpreter, not llama-server (95 allocations, zero useful inference runtime). It is invalid evidence and was discarded. The corrected helper wraps the native executable directly and redirects Ubuntu heaptrack's hard-coded FIFO into the project scratch root.

### Allocation diagnostic

Corrected heaptrack run covered native server startup and two 256-token responses (16.27 s): 2,012,050 allocations, 324,023 temporary allocations, 2.53 GB peak tracked heap and 25.00 GB peak RSS including profiler overhead. Heaptrack does not represent the mmap model weights or GPU VRAM as ordinary host malloc allocations. Its 655.92 MB end-of-process unfreed count includes CUDA/driver process-lifetime state and is not proof of a server leak.

Ranked findings:

1. Scheduler metadata is the largest tracked peak: `ggml_backend_sched_new`, 1.28 GB merged peak over 33 allocation calls; two startup/re-reserve paths account for 629.32 MB and 589.71 MB. `llama_context::sched_reserve` sizes this from `graph_max_nodes`, tensor counts and backend copies. In `ggml/src/ggml-backend.cpp:2410-2421`, the worst-case reserve assumes one split per graph node and reserves `graph_size * GGML_SCHED_MAX_SPLIT_INPUTS * 2` tensor metadata slots; this explains the large startup reservation despite only 911 tensors in the main GGUF. There is no supported graph-size CLI knob. Merged per-location peaks are not necessarily simultaneous. The scale is roughly 5% of the observed RSS on a 62 GiB host, concentrated around startup/reserve; it is a bounded, non-blocking memory follow-up. Reducing the estimate without graph bounds/long-context tests could break correctness, so no unverified source patch was made. Next step if RAM pressure matters: measure actual/maximum graph nodes across prefill, MTP and near-full context before changing the estimate.
2. CUDA driver host allocations: 607.76 MB merged peak / 188,745 allocation calls. Identified paths include module/kernel setup and `cuGraphInstantiateWithFlags`; closed driver internals have no source symbols. cuBLASLt context setup adds 169,374 allocation calls / 61.17 MB merged peak. Preserve graph reuse rather than disabling graphs speculatively; the two-response log reported 273 graph reuses and seven same-size graph reallocations, no changed-size reallocations.
3. Vocabulary initialisation dominates small-object churn: 300,059 map allocations (248,320 main vocabulary entries), 265,566 BPE-rank allocations, and 248,042 temporary UTF-8 conversion-vector allocations. These are startup caches, not per-token repeats. Keeping a persistent service amortises them. Optimising the tokenizer's temporary scratch storage is a lower-priority source follow-up; no inference-throughput gain is claimed.

The raw heap profile, analysis listing and failed-probe artifacts are deleted after this analysis; only these conclusions remain.

### GPU trace

Nsight Systems 2024.6.2 recorded startup, two 256-token coding responses and a 7631-token retrieval prompt on the 5300 MiB / MTP1 / spin1000 candidate. CPU sampling was disabled in Nsight (unavailable to the unprivileged process); Linux perf supplied CPU diagnostics separately. Device allocation events were present (30 device allocations/frees, 11.95 GB cumulative allocation sizes; cumulative sizes are not peak VRAM).

The dominant kernel families in this mixed diagnostic were quantised matrix multiplies: three specialisations alone used 37.5% of summed GPU kernel time; Gated DeltaNet used 7.3%, one flash-attention specialisation 4.6%. Host-to-device transfers totalled 127.81 GB / 8.09 s, 94.1% of measured memcpy/memset time. Host CUDA API time was dominated by cudaMemcpyAsync (48.2%) and cudaStreamSynchronize (47.7%); these API durations overlap GPU work and must not be added to kernel time. The larger expert cache and CPU-miss execution address this measured transfer pressure. The 19.2 GiB expert set cannot all reside on this 12 GiB card. The no-MTP test below measures the long-prefill trade-off; kernel/source optimisation is a follow-up, not a promised speedup. Graph instantiation was only 0.2% of CUDA API time despite its allocation count, so graph surgery is not a priority.

During the separate uninstrumented 5300 MiB cache test, GPU utilisation was 76% median / 84% peak, power 68.34 W median / 70.85 W peak, and VRAM 11429 MiB. Software power capping was never active in these short decode samples. The 100 W cap is not demonstrated to limit this workload; it was preserved. After 36,149-token retrieval, resident GPU memory was 11535 MiB (753 MiB left); process RSS was 26.00 GiB. The retrieval answer and two JSON/arithmetic smoke tests passed. Raw Nsight reports/SQLite exports and telemetry were deleted after analysis.

### Original selected configuration and matched comparisons

The original service used `GOMP_SPINCOUNT=1000`, 5300 MiB of expert cache, CPU miss share 0.95 and one MTP draft token. Context remains 131072, KV remains q8_0, main ubatch remains 1024 and draft ubatch remains 64. No weight, quantisation, sampling-quality or cancellation contract was weakened.

Workload: fixed 56-token coding request, 256 output tokens, temperature 0, seed 1234, thinking off, prompt KV reuse disabled. Each fresh process receives four identical warmups, then four measured responses. These are server-reported decode rates and wall times; CPU seconds come from the server process's aggregate user+system time across threads. Distinct responses are not compared by hashes or byte equality. Numerical/JSON and retrieval checks are separate semantic smoke tests.

| Configuration | Median decode tok/s | Median wall s | Median process CPU s |
| --- | ---: | ---: | ---: |
| Recipe control A: cache 3800, MTP2, normal OpenMP wait | 46.18 | 6.276 | 34.755 |
| Same, GOMP_SPINCOUNT=1000 | 45.71 | 6.377 | 16.830 |
| spin1000, cache 5300, MTP2 | 49.65 | 5.828 | 13.210 |
| spin1000, cache 5300, MTP1 | 52.66 | 5.553 | 12.370 |
| Recipe control B, after candidate diagnostics | 43.54 | 6.621 | 36.695 |
| Selected configuration, fresh-process repeat | 52.36 | 5.586 | 12.415 |
| Optional nospec, spin1000, cache 5800 | 42.83 | 6.534 | 12.850 |

Against the faster control A, the two selected-config medians average 52.51 tok/s (+6.33 tok/s, +13.7%), 5.569 s wall (-0.707 s, -11.3%) and 12.393 process CPU s (-22.362 CPU s, -64.3%). Against the average of both control medians, the decode gain is 17.1%; use the more conservative 14% description. Control B contained a 22.7 tok/s outlier, retained in its four-run median; the controls differ by 5.7%, so smaller differences should be treated as noise. Selected measured responses ranged 49.17-54.64 tok/s across both repeats. MTP acceptance rose from about 57.3% at depth 2 to 80.8% at depth 1 on this workload.

Fully passive OpenMP waiting (OMP_WAIT_POLICY=PASSIVE, GOMP_SPINCOUNT=0) gave 40.86 tok/s and was rejected for this latency-oriented service. Limiting spins to 1000 has about a 1% short-decode regression in isolation, below control drift, while saving 51.6% process CPU time; the cache and MTP changes yield a net speed and CPU improvement. This is a deliberate resource/latency trade-off, not an attempt to eliminate all polling.

Long prompts: selected MTP1 processed 36,149 tokens at 443.83 tok/s (81.45 s prefill), retrieved the correct code and passed two JSON/arithmetic cases. Recipe control B processed the same prompt at 449.61 tok/s (80.40 s), so there is no demonstrated long-prefill gain; the 1.3% difference is smaller than observed control noise. For a matched 7631-token prompt, selected MTP1 gave 455.54 tok/s / 16.75 s prefill, while nospec5800 gave 623.39 tok/s / 12.24 s (+36.8% prefill, -26.9% prefill time). Both retrieved the correct code. Nospec's 18.4% short-decode loss makes it an optional profile for long inputs with short answers, not the default.

A final low-frequency CPU profile captured 658 samples with none lost. Remaining leading self-CPU locations were OpenMP polling (30.24% + 5.17% in the main two loop locations), q5_K dot products (18.69%), q4_K (8.81%), q6_K (3.50%) and iq4_xs (3.34%). This capture used frame-pointer/software sampling and a different warm state, so do not equate its percentages with an exact reduction from the earlier DWARF capture. Instrumented timings are excluded from the comparison table. Unprofiled CPU-time measurements above establish the resource improvement.

Remaining bounded follow-ups: CPU expert dot products and PCIe transfers dominate useful work; more GPU memory would avoid this architectural split, but no hardware upgrade is required for the current service. Scheduler reserve and tokenizer scratch churn are startup-memory/source optimisation opportunities. Near-full 131k context, vision, tool calls, concurrency and higher-precision quantisation drift were not tested. The tested long prompt is 36,149 tokens, not the entire configured window. The 1M native window is not offered. Quality checks are smoke tests, not a benchmark certification.

## Reproduce diagnostics

Stop the normal service before starting a diagnostic instance on its port. Source `tools/local/env.sh` so every subprocess has project-owned scratch. `QW_LAUNCHER=$PWD/tools/local/heap-run.sh` and `QW_LAUNCHER=$PWD/tools/local/nsys-run.sh` wrap the native server directly; do not run heaptrack around the shell launcher itself. CPU sampling uses `tools/local/perf-qwen4.sh PID [seconds]`; analyse with an explicit project-owned `perf --buildid-dir "$PROJECT_TMP_ROOT/cache/perf" report ...` path. Helpers require the system-installed profiling tools. Delete raw captures, generated helper copies, logs and build-id caches immediately after analysis.

For the tested optional no-MTP profile, stop the service and run:

```sh
GOMP_SPINCOUNT=1000 QW_PROFILE=nospec QW_MOE_CACHE_MIB=5800 tools/local/serve-qwen4.sh
```

For persistent selection put those values in `~/.config/llama-cpp/qwen4.env` and restart the service. Return to the default with cache 5300, QW_DRAFT_N=1 and QW_PROFILE=default (or omit QW_PROFILE). The source launcher keeps the original recipe defaults; the env file holds the measured local settings.

Production stdout/stderr are disabled to avoid accumulating disposable inference logs. To diagnose a service failure, stop it and run the launcher in a terminal with the env file's settings. Temporary diagnostic logs were redirected to the project root and removed after use. Installed binaries, verified weights, service configuration and this concise report are retained; raw profiles, build trees, run fixtures and test logs are not.

Final deployment check: normal service restarted with diagnostic overrides removed, is enabled/active, and binds only the private LAN IP. Both LAN and valid-certificate HTTPS health checks passed. The restarted service returned valid JSON with 391 for 23 * 17; the HTTPS UI again loaded Llama Chat with no browser exceptions. Build trees, profiling captures/exports, downloaded partials, disposable fixtures/logs and task-created home-directory perf build-id cache entries were removed. The project scratch root was 36 KiB immediately after restart (empty directory layout; runtime-owned data may subsequently appear). Old unrelated caches were not touched. User linger was already enabled; no host reboot was needed.


## Full fork integration benchmark

See [4 December merge qualification](../../docs/local/cross-platform/upstream-sync-20261204.md) for all six old/new process arms, unchanged settings, GPU operator checks and merged CPU/allocation analysis. Short throughput is equivalent; one merged deep-decode arm slowed to 25.26 tok/s and was not reproduced in reverse order. It remains unexplained and is retained in all aggregates. Rui accepted the caveat for source publication and main eec5cc4e9 was pushed and verified; candidate promotion was not requested. This does not change the active older service or certify near-full 131k context or Strata execution. The later opt-in 256k capacity result is recorded separately below.


## Earlier optional larger-context trial

The [opt-in 256k profile](../../docs/local/rtx3060/qwen4-35b-a3b-20261204.md#opt-in-256k-context-validated-4-december-2026) uses QW_CONTEXT=262144, QW_MOE_CACHE_MIB=2600, CPU share 0.95 and MTP1 with unchanged q8 target KV. It passed a 178796-token uncached three-fact retrieval and the short numeric checks. Short decode was 44.7 tok/s versus around 53 for the normal profile. See `qwen4-256k.env.example`; nothing enables it automatically. At that earlier trial the service was restored to 131k/5300 MiB/0.95; the later selected deployment is described below.


## Current selected deployment

Rui selected 262144 context, q8 target KV, cache 2531 MiB, share 0.95 and MTP1 on fixed core a039c5a7d. It retrieved all three facts from 250096 uncached tokens, with about 418 tok/s prefill and 68 MiB less VRAM than the equal-capacity baseline. This is a longer-context operating profile, slower on short coding than the preserved 131k/5300 MiB rollback; the source fix establishes a headroom benefit, not a robust speedup.

The actual user-systemd home is `/home/agent`; tool-shell HOME can be namespaced elsewhere. Read `systemctl --user show llama-qwen4 -p EnvironmentFiles -p FragmentPath` before changing configuration. Active env: `/home/agent/.config/llama-cpp/qwen4.env`. Rollback: `qwen4-rollback-131k.env` beside it, explicitly pinned to the original engine. The launcher retains recipe fallbacks; persistent env overrides select the current profile.

After deployment, LAN health, n_ctx=262144, durable binary/library mappings and valid-certificate HTTPS arithmetic smoke passed. Fresh browser verification was unavailable because the expected WebKit executable was missing; no earlier browser result is presented as a fresh check. Network publishing and GPU power/clock controls are unchanged. Strata work is deferred while completing the requested llama.cpp merge/document/push.
