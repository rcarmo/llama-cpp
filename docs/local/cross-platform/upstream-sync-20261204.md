# Upstream integration and Qwen4 qualification, 4 December 2026

Publication update: Rui accepted the documented residual for publication and `eec5cc4e9` was pushed and verified on `rcarmo/llama-cpp` main. Production promotion was not requested. The pre-push gate recorded below is historical; the outlier remains unexplained. [Subsequent Qwen MoE cache assessment](../rtx3060/qwen4-moe-cache-20261204.md) records the current investigation.

The source merge and selected correctness gates are complete. Matched benchmarks show typical parity, but one material deep-decode outlier remains unexplained. Publication and promotion are held for owner acceptance of that residual or further diagnosis. The installed model service remains on its verified upstream binary. This report does not declare pre-release profiling complete despite the remaining outlier.

## Source scope

Merge existing fork main `aa4f4261ddb640f5874c5f04a7703faf98234838` with `local/qwen4` deployment commit `ba3c3be1192f35bf5f6f4fbdedace0be43ef52fd`, whose engine base is upstream `017c3a785bf2118947b3593f5f7696d4225f0306`. The later upstream commits fetched during review are not silently included. Both fork history and the tested upstream history are retained; there is no rebase, force-push or blanket ours/theirs engine selection.

The initial engine-only preview had 40 conflicts. The deployment/docs additions also touched Makefile and README. Resolutions preserve fork policies and intentional upstream-CI deletions; a newly introduced self-hosted HRX workflow is also excluded to retain that policy. No other repository or Strata upstream is a publication target.

## Prior-feature reuse and merge decisions

| Feature/source | Resolution and applicability | Qualification |
| --- | --- | --- |
| Fork PTQ1/PQ2 quantisation and Intel Vulkan integer-dot pipelines | Retain custom type fallbacks and Intel UMA pipeline; adapt to upstream table-driven registration | CPU PTQ1 mapping and quantisation tests pass; Vulkan compiles. No Iris Xe runtime is available here. |
| Fork masked expert packs, `src/llama-graph.cpp` and CUDA dispatch | Keep negative-ID guards alongside new scale-aware dispatch; guard packed paths against weight and input scales using the new metadata API | CPU and CUDA masked/scaled operator cases pass |
| Fork strict state/hidden-state handoff | Retain ownership/admission/rollback contracts; strict handoff uses snapshots rather than the new pending-input replay ring | Focused CPU handoff tests pass; trained multi-model replay is not inherited |
| Fork direct CPU GDN snapshot writes | Keep old snapshot path and opt-in switch; distinguish its src[6] destination from upstream replay src[6] input with an explicit op flag | New 18-case direct-state test passes with max absolute error zero against the ordinary snapshot path; untouched trailing slots checked |
| Upstream recurrent replay | Preserve the new pending-input path for normal contexts, independently of strict/direct snapshot modes | 8 CPU replay operator cases pass |
| Fork CUDA graph OOM recovery and graph invalidation | Retain chunk-local eager fallback and graph clearing; adapt it to extracted upstream fusion code | CUDA shared-library build and Qwen4 execution pass; graph slicing no longer calls a non-exported DSO helper. The historical allocation-fault injection matrix was not repeated, so no blanket CUDA OOM-recovery claim |
| Fork signed Hadamard/FWHT fusion | Move the custom pattern to upstream's fusion module, use runtime host warp-size lookup and add input allocation dependencies | 10 CPU and 10 CUDA operator cases pass, including computed-sign lifetime variants |
| Fork IQ1_M MMQ support | Port loader and dispatch to the new scale/fusion/activation-precision signatures; preserve Q8 activation precision | CUDA compiles and 12 IQ1_M operator cases pass |
| Fork Gemma hybrid service/API | Pass declared tools to the new tool-choice parser; preserve its tools validation | CPU service builds and chat/component/parser regressions pass |
| Fork RVV/IME and other host-specific optimisations | Retain source and adjust the generic split-row loop around the RVV special case | No RISC-V hardware/toolchain runtime or performance qualification here |
| Fork build/cache helpers and Web UI default | Preserve legacy agent targets and local Qwen4 targets; share portable project-root resolution, retain worktree isolation, force embedded UI for local server build | Local and CI fallback path checks pass; CPU/CUDA/Vulkan builds pass; embedded UI is built. Final browser verification of the deployed older service is retained; no new merged-production UI claim |

All three Linux build configurations completed; CUDA needed explicit IQ1_M loader/precision signature adaptation and the fork Gemma service needed the declared-tools argument to upstream's stricter tool-choice parser. The 23 focused CPU CTests passed (state handoff, scheduling, quantisation, n-gram caching and direct-state coverage), followed by 15 chat/parser/API/threading tests, including their required fixture. Operator checks passed 34 snapshot/GDN, 8 replay, 22 masked/scaled expert-matmul and 10 signed-Hadamard cases. These are selected tests, not a claim that every repository test or every model/backend has been qualified. Historical raw benchmark material was not rerun or republished as new evidence.

## Benchmark gate

Run retained upstream binary `~/.local/lib/llama-cpp/017c3a785bf2` and the merged CUDA candidate in old/new/old/new order, with fresh processes and identical weights, 131072 context, q8 KV, 5300 MiB expert cache, CPU share 0.95, MTP1/draft ubatch 64, main ubatch 1024, six threads and GOMP_SPINCOUNT=1000. All compilers must be idle. Keep the existing 100 W/1200 MHz GPU controls, monitor temperature/memory/utilisation and abort at 72 C or GPU failure. Do not reset the GPU or replay historical faulting Strata prompts.

Use four coding warmups then four measured 256-token coding answers per arm. Deep-context comparison uses the same fixed archive and 256-token response in both binaries. Its instruction differs from the earlier short-answer retrieval probe, so report actual token counts and keep historical prefill figures contextual rather than silently treating them as byte-identical workloads. JSON/arithmetic smoke tests run in every arm. `tools/local/compare-merged-qwen4.sh` owns transient units/scratch and restores the verified service after a normal completion or ordinary candidate failure; a GPU safety fault requires inspection instead of automatic restart.

Earlier selected-profile results were 52.66 and 52.36 tok/s; a later same-profile retained-binary control was 53.23 tok/s. The historical 36149-token short-answer retrieval was 443.83 tok/s prefill on MTP1 and 449.61 on the recipe control; its seven-token answer is too short to establish a reliable deep decode rate. The completed matched comparisons, CPU/allocation profiling, GPU-operator results and regressions are recorded below.

## Completion gate and residual

The timed comparison and merged CPU/heap review below are complete, but the original material deep-decode outlier is not explained. No source fix or environment attribution is claimed. Keep the older service active; do not promote or push this candidate as fully qualified until Rui accepts the residual or a subsequent bounded diagnostic resolves it. Further Strata execution and larger-context experimentation remain paused behind this gate.

The next diagnostic, if requested, belongs to this local integration owner: repeat mirrored deep runs with per-thread scheduler/wait sampling and memory/CPU counters, capture the slow state when present, and distinguish host contention from an engine-state issue. The original process has exited, and its initial arm did not record scheduler/fault counters; those missing observations cannot be reconstructed. This is the concrete blocker to a causal fix. Do not add a speculative optimisation or widen numerical tolerances to make the result disappear.

## GPU qualification before timed comparison

CUDA: 32 GDN/snapshot, 8 replay, 30 masked/scaled expert-ID, 10 signed-Hadamard and 12 IQ1_M matmul cases passed against CPU references, with unchanged numerical tolerances. The old blanket CUDA negative-ID test skip was made capability-aware for MUL_MAT_ID only; ADD_ID and unqualified backends keep their guard. Moving the fork's skip marker out of accumulation-precision metadata also preserves the new source-precision controls. The now-enabled infinite-scale cases exposed zero-times-infinity NaNs in the per-tensor scale epilogue; routing all ID scales through the ID-aware epilogue and explicitly zeroing skipped rows fixed all six cases. No failing assertion or tolerance was relaxed.

Vulkan on the available NVIDIA device: 24 supported masked/scaled-ID cases passed; six additional selected cases were unsupported. PTQ1 fallback completed ten small cases successfully before the enclosing native command timed out during the larger-K tail; there was no final matrix summary, so that tail is unverified. No test process or GPU work remained, and the verified production service was restored. The modified Intel-UMA PTQ1 registration is compiled but cannot be runtime-qualified on this NVIDIA-only host.

## Matched performance results

Tested core source was the uncommitted merged candidate tree `51a025a7dcf9f2762494178100fd5983d8eaefb4`; the confirmation changed only the benchmark wrapper to record CPU/fault telemetry and reverse the order. The native binaries did not change between timed arms. Each binary has 12 measured short answers across three fresh processes (four measured answers after four warmups per process). Deep requests have exactly 36165 prompt tokens and 256 generated tokens. All six retrieval and twelve JSON/arithmetic checks passed (18/18); this is smoke coverage, not broad coding/task-quality certification. No generated-output hashes were used as gates.

| Order / binary | Short median tok/s | Short median CPU s | Deep prefill tok/s | Deep decode tok/s | Deep whole-request wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 old-a | 53.647 | 11.910 | 459.462 | 39.289 | 85.233 |
| 2 new-a | 52.541 | 12.355 | 459.040 | 39.540 | 85.264 |
| 3 old-b | 52.605 | 12.350 | 469.656 | 39.805 | 83.440 |
| 4 new-b | 53.468 | 12.095 | 444.593 | **25.262** | **91.469** |
| 5 new-c, reverse-order confirmation | 53.556 | 12.020 | 442.250 | 38.841 | 88.373 |
| 6 old-c, reverse-order confirmation | 52.599 | 12.130 | 449.728 | 38.906 | 86.999 |

Across all three arm medians per binary, short throughput averages 52.950 old versus 53.189 merged (+0.45%); short wall is 5.491 versus 5.495 s (+0.07%) and CPU time is 12.130 versus 12.157 s (+0.22%). These differences are noise-scale, not a measured source speedup. They retain the earlier runtime-tuned 52.36/52.66 tok/s performance and later 53.23 retained-binary control. Do not compare this as a source gain against the earlier 44-46 tok/s recipe configuration, which had different cache/draft/spin settings.

Keep the slow arm in the aggregates: deep prefill averages 459.615 old versus 448.628 merged (-2.39%); deep decode averages 39.333 versus 34.548 tok/s (-12.17%); whole deep-request wall averages 85.224 versus 88.369 s (+3.69%), and deep-request process CPU is 94.973 versus 100.430 s (+5.75%). Median deep decode is 39.289 old versus 38.841 merged, but that median must not hide the 25.262 outlier. The first pair was essentially equal; the reverse-order confirmation returned 38.841 merged versus 38.906 old (-0.17%), and did not reproduce the slowdown. The initial four-arm deep-decode mean regression was 18.1% before the confirmation.

The slow arm's draft counts were identical to the other arms (108 accepted / 146 drafted). Its GPU utilisation and power fell during the late phase; no GPU fault, thermal limit, graph-OOM fallback or clock change was recorded. Core clocks stayed at the deliberately retained 1200 MHz ceiling. Original-arm telemetry cannot establish the host scheduling cause. The confirmation recorded zero major page faults, only 13/15 aggregate guest steal ticks for merged/old, and no new kernel GPU faults; it was a normal-speed confirmation, not evidence explaining the original event. Do not blame the host or call it a fixed regression without evidence.

Peak observed VRAM was 11535 MiB for old and 11537 MiB for merged, a 2 MiB difference. The first four arms peaked at 58 C overall, with no safety abort; subsequent confirmation also stayed below the 72 C guard. Existing 100 W and 1200 MHz controls were not changed. The verified older service was restored after every batch.

## Merged CPU and allocation review

Separate diagnostic runs are excluded from the performance table. A software CPU-clock/frame-pointer capture collected 741 samples, none lost: q5_K dot products 24.29% self CPU, q4_K 10.80%, IQ4_XS 3.91%, q6_K 3.24%, and the two leading OpenMP poll locations 9.31% plus 9.18%. It confirms useful CPU expert work and residual waiting; frame-pointer unwinding and instrumentation limit attribution. This short diagnostic did not reproduce or explain the long-context event. Existing GOMP_SPINCOUNT=1000, larger expert cache and MTP1 address the previously measured avoidable work; do not claim a new CPU improvement from unlike profiled samples.

Equivalent startup plus two 256-token responses under heaptrack: 2036290 allocation calls, 326420 temporary allocations, 2.54 GB peak tracked heap and 24.95 GB peak RSS including overhead. Earlier retained upstream measurements were 2012050 calls / 324023 temporaries / 2.53 GB peak heap / 25.00 GB peak RSS. The allocation-count increase is 1.20%; peak-heap change is roughly 10 MB at the tool's printed precision. No allocation regression large enough to explain the decode outlier was demonstrated.

The largest peak remains the same worst-case scheduler reserve (1.28 GB merged per-location peak over 33 allocation calls; two startup paths 629.32/589.71 MB). Vocabulary maps still account for 300059 allocations and UTF-8 conversion vectors for 255555 temporary allocations. Driver host allocations were about 612 MB merged peak. Persistent service operation amortises those startup costs. The graph-bound and tokenizer-scratch follow-ups from the original tuning report remain lower priority; shrinking state/graph bounds during this compatibility merge would need independent numerical, cancellation and near-full-context qualification.

Raw captures, benchmark replies/telemetry, matching disposable builds and probe logs are removed after the current analysis. Retain this report, reproduction scripts, verified model assets and intentional installed runtime binaries. No Strata model was executed, and the original 256k/MTP startup failure is not presented as a larger-context success.


## Original retained runtime and publication state

The tested candidate is retained as an explicit opt-in runtime asset at `~/.local/lib/llama-cpp/merged-tree-51a025a7/`, corresponding to the tested core tree above. Its embedded build identifier still describes the pre-commit `aa4f4261d-dirty` merge build; the directory/manifest records the actual tested tree and later source checkpoint. Use the launcher with an explicit QW_BIN only for a newly authorised experiment. At this original publication checkpoint the service used `017c3a785bf2`; the subsequent selected fixed runtime is recorded below. No Strata execution occurred. All matching disposable test binaries/build trees and raw diagnostic data are removed after recording this report.


## Subsequent cache qualification and runtime selection

Rui subsequently requested the context-aware cache fix and selected the longer profile. The [cache assessment](../rtx3060/qwen4-moe-cache-20261204.md#near-window-retrieval-and-selected-deployment) records fixed core a039c5a7d, 16 linked tests, three equal-coverage pairs, CPU/heap review and successful old/fixed 250096-token retrieval. The active runtime is `/home/agent/.local/lib/llama-cpp/context-a039c5a7d`, 262144/q8/MTP1, 2531 MiB cache and share 0.95; the original engines/profile are retained. The change recovers 68 MiB without reducing active slots. Latency changes are small and variable; the historical 25.262 tok/s episode remains unexplained. Fresh browser verification is unavailable, while LAN/context/mapping and valid-certificate HTTPS arithmetic checks pass. Strata follow-up is deferred under the final llama.cpp-only publication request.
