# Qwen4 MoE cache: eviction trace and tuning bounds

The current 5300 MiB Qwen4 expert cache reaches about 84% hit rate on repeated coding, then falls to 70% after a coding-to-document transition. Its policy is frequency-class LRU with frequency-based admission. Paired runtime tests of 0.90 and 0.98 against 0.95 are now complete: neither improved latency, so keep 0.95. Fixed-route replay does not establish a universal best eviction policy or a speedup.

Measured 4 December 2026 on the six-vCPU i7-12700 VM / RTX 3060 12 GiB. Keep the existing 100 W and 1200 MHz GPU controls, q8 KV, 131072 context, MTP1/draft ubatch 64, main ubatch 1024, six compute threads and GOMP_SPINCOUNT=1000. The ordinary service remains on upstream binary `017c3a785bf2`. The merged candidate is the preserved core tree `51a025a7` published in source checkpoint `eec5cc4e9`.

## Why Inkling settings do not transfer

The selected Inkling SQ-10 speed configuration kept all 3072 experts resident in VRAM at 4K context. Its steady-state speed therefore did not exercise the same partial-residency eviction problem. The SQ-15 alternative used a different native representation, host split, DSpark verification and placement/reserve budget; its measurements cannot calibrate Qwen's CPU-share argument. These facts are recorded in the existing Inkling quality report at `/workspace/reports/strata/inkling-quality-20261122.md` on the local host; that file is outside this Git repository.

Relevant source also differs. Strata's Inkling CUDA hybrid implementation has a small decayed-frequency promotion ring, periodic bounded promotion, optional pinned whole-layer placement and a separate pinned/I/O-active-aware RAM LRU for SSD-backed experts. Qwen's llama.cpp path uses quantisation-layout groups, a larger host-weight-backed GPU cache and per-lookup admission. No Inkling model was run or changed during this assessment.

## Actual budget and reachability

MCT1 routing headers and the native allocation formula give these exact slot counts at 5300 MiB / CPU share 0.95. A slot holds all routed expert tensors for one layer/expert pair. The rows are different quantisation layouts, so their banks cannot simply lend each other slots.

| Group | Model layers | Expert tuple bytes | Usable slots | Allocated MiB | Final occupied slots |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 0-7 | 1835008 | 540 | 960.75 | 540 |
| 1 | 8-31 | 1900544 | 1640 | 2988.81 | 1640 |
| 2 | 32-39 | 2301952 | 540 | 1205.23 | 540 |
| 3 | 40, MTP head | 2162688 | 59 | 140.25 | **0** |

All layers have 256 experts/top-8. The active target groups hold 2720 of 10240 trunk expert tuples, 26.56%. Allocation includes eight zero slots and one guard slot per group, plus alignment. The total is about 5295.04 MiB; small budget residues are alignment/whole-slot rounding. The native division is by each group's host expert bytes, not measured hit utility, routing entropy or miss latency.

**140.25 MiB is reserved for an unused target-cache group.** Both captures had zero lookups for layer 40. `common_speculative_context_params` explicitly sets the drafter's `moe_cache_size=0`; it cannot use that target cache. This is a concrete allocation inefficiency. A context-aware reachability filter is a sensible separate patch candidate: skip only layers provably unused by that context, then measure whether to return the memory as headroom or redistribute it. Do not infer reachability merely because an arbitrary trace did not visit a layer, and do not share mutable cache banks across contexts without ownership/synchronisation work. No such patch or memory saving is deployed here.

This cache budget excludes dense weights, KV, compute buffers, the lazy n-gram table and other runtime state. More context competes with the cache for VRAM. A cache-size replay is not a proof that a larger window fits or remains fast.

## Eviction and admission, traced precisely

The implementation is `src/llama-moe-cache.cpp`, `moe_cache_lru` and `impl::copy`:

1. Groups share banks and replacement lists across their member layers. Separate tensor-layout groups have separate budgets and lists.
2. Each selected **distinct** expert in a lookup updates its combined recency/frequency value, including misses computed on the CPU: `CRF = old_CRF * 2^(-elapsed/128) + 1`.
3. The clock advances by that layer's cached-lookup input-token count. Speculative verification/re-evaluation contributes to it. Bypassed bulk prefill and wall time do not advance it. The half-life is therefore not 128 emitted tokens or 128 positions of the full conversation.
4. A hit moves to the MRU end of `floor(log2(CRF))`, capped at class 7. A resident's stored class changes when it is touched; the lists are not continuously reclassified in the background.
5. The current layer's experts selected by this lookup are protected from eviction. One eligible LRU-end candidate is considered per frequency class. Empty slots win first; otherwise the maximum `age / 2^class` is evicted. The victim can belong to another layer of the same group.
6. Until a group is full, misses are admitted/uploaded. Once full, a per-layer fixed-point carry apportions the requested CPU miss share. The lowest-CRF misses go to the CPU, and admitted misses are filled in expert-ID order. Equal-CRF CPU-admission ties are broken by expert ID.
7. CPU misses consume distinct zero slots per token. The finite zero-slot assignment can force additional GPU admissions; the requested share is not an unconditional exact percentage on every batch.

At share 0.95, **95% of eligible misses** is the target, not 95% of all selected experts. In the last coding request, weighted selected-ID hits were 84.29%, with 14.76% computed as CPU misses. In the first document response, weighted hits were 70.54%, with 27.74% CPU misses. The GPU still computes the hits.

### Large-batch boundary

The slot-lookup path has `max_batch=32`. It also requires enough slots for the batch's possible distinct selection. On this CUDA configuration, CPU miss execution is disabled when the offload threshold of 32 input tokens is reached. Large batches read cached experts through `copy_experts` without changing the LRU, preserving the decode working set. Missing large-batch experts are still uploaded outside the slot-lookup trace.

The observed lookup-batch histogram was 67519 two-token records, 480 thirteen-token records, 480 four-token records and 401 one-token records. Small batches around request boundaries are real updates; the long interior of the 36k prefill bypasses the mutable cache. Do not claim that absolutely no prefill-related lookup occurs, or that MCT1 accounts for all PCIe traffic.

`cache_prompt=false` in these requests disables prompt KV reuse. It does not reset the expert cache, which survives across requests within the context.

## Capture and replay checks

The original and merged binaries each processed four coding warmups, four measured coding requests, two 36165-token reads and two returns to coding, with 256 generated tokens per request. Each produced 68880 MCT1 lookup records. An observational stdio shim made only the trace file unbuffered and timestamped record starts; exact byte offsets were validated. The later hardened shim additionally passed a 2000-concurrent-write offset/close/reuse test. Instrumented timings are diagnostic and are not pooled with the earlier primary benchmark.

The replayer compiles the actual C++ `moe_cache_lru` extracted from the source. It preserves float32 frequency math, fixed-point CPU-share carry, grouping, zero-slot constraints and byte-aligned budgets. The current unscaled expert geometry is asserted: MCT1 does not encode enough information to guess external scale-bank layouts. A full-trace cross-check against the existing `scripts/moe-cache-tune.py` simulator matched exactly: 24254119936 uploaded bytes and 348307619840 distinct CPU-expert bytes, including warmup. These are exact internal policy-count checks, not generated-response hash gates.

The two captures had the same discrete routing records and policy totals in this sample. That observation does not establish broad numerical equivalence or explain the earlier untraced 25.26 tok/s event. All four 36k retrieval responses passed; deep decode ranged 39.65-41.24 tok/s on merged and 39.93-40.57 on old. The outlier did not recur. Peak temperatures were 58 C old / 54 C merged, with 11535 / 11537 MiB peak sampled VRAM.

## Transition behaviour

Native replay on either trace:

| Request | Unique-decision hit rate | CPU miss decisions | Uploaded expert tuples | Cache-path upload MiB | Evictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last warmed coding | 84.00% | 11252 | 615 | 1152.2 | 615 |
| First 36k document response | 70.46% | 22172 | 1192 | 2216.8 | 1192 |
| Repeated document response | 76.89% | 17063 | 928 | 1728.4 | 928 |
| First return to coding | 76.46% | 16524 | 897 | 1671.5 | 897 |
| Second return to coding | 76.74% | 15810 | 857 | 1607.2 | 857 |

Within the first document response, hit rate rose from 53.5% in the first 64 cached-lookup token positions to 81.8% in the last window. On return to coding it rose from 58.8% to 85.5%. These windows include evaluated speculative inputs; they are not exact emitted-token windows. Task switches have a measurable adaptation cost even when the policy behaves normally.

A representative admission into layer 1 evicted layer 3/expert 199 from class 3 at age 109, score 13.625. In the first document request, 740 victims were class 2, 372 class 3, 62 class 1, 16 class 4 and 2 class 0. Twenty-five additional admissions came from the zero-slot assignment limit. Most replacements were frequency-class decisions, not simply the globally oldest expert.

## Fixed-route CPU-share bounds

Two workloads were scored separately after four warmup requests:

- **Repeated/transition:** eight scored requests (2048 generated tokens): four coding, two 36k documents, two returns to coding.
- **Mixed held-out:** seven scored requests (1792 generated tokens), following four distinct warmup prompts: four varied tasks, a 7647-token document and two coding returns. Topics included SQL, TypeScript, algorithms, networking and Portuguese prose. This was specified separately to avoid declaring the repeated-coding winner universal.

CPU expert-work is a **byte-weighted selected-row proxy**, not measured physical DRAM traffic or total process CPU time. It excludes the uncached drafter, dense work and bypassed bulk prefill. Upload is only the mutable cache path. Actual speed also depends on overlap, synchronisation, launch latency and compute; do not turn these proxies into predicted tok/s without runtime calibration.

| CPU miss share | Repeated upload GiB | Repeated CPU-work proxy GiB | Mixed upload GiB | Mixed CPU-work proxy GiB |
| --- | ---: | ---: | ---: | ---: |
| 0.80 | 39.72 | 195.47 | 41.73 | 214.54 |
| 0.90 | 21.67 | 237.34 | 23.77 | 271.23 |
| **0.95, current** | **11.78** | **267.34** | **13.71** | **323.65** |
| 0.98 | 5.19 | 296.54 | 6.39 | 381.51 |

0.90 is the most balanced lower-share runtime candidate: CPU-work falls 11.2% on repeated tasks and 16.2% on mixed tasks, at 1.84x/1.73x cache upload bytes. 0.98 reduces uploads 55.9%/53.4%, with 10.9%/17.9% more CPU-work. Neither is proven faster. The offline 1.0 boundary control is excluded from runtime candidates at Rui's direction; it is not a recommendation or a GPU measurement.

## Eviction and capacity bounds

Counterfactual replays kept identical routing and byte budgets:

- Shorter CRF half-lives 32 and 64 (with native-consistent class counts 6 and 7) increased both upload and CPU-work on both workloads.
- Half-life 256 / nine classes reduced aggregate CPU-work by about 1.8% on repeated tasks and 1.8% on post-warmup mixed tasks, but increased repeated deep-response CPU-work. This is a small workload trade-off, not an eviction-policy win.
- Global LRU **victim selection**, retaining the native CRF-based CPU admission, increased repeated CPU-work about 3.1%, but reduced post-warmup mixed CPU-work about 2.6%. It is not a test of removing frequency from the entire policy. No runtime LRU patch is justified by these small, workload-dependent proxy changes alone.
- Injecting a full-prompt clock advance at the start of document phases was slightly worse. This defined counterfactual is not a tested runtime/global-time aging implementation. Do not flush or age the cache merely because bulk prefill bypasses admission.
- Cutting cache from 5300 to 3800 MiB increased CPU-work about 44% repeated / 26% mixed; at 2800 MiB it rose about 85% / 49%. These are fixed-route work increases, not proportional latency predictions. They argue against blindly trading away expert-cache space for more context.

The current 5300 MiB is a validated operating point, not a measured physical maximum. Higher budgets need guarded long-prompt and near-window memory checks. The initial 256k/MTP attempt at 3500 MiB cache failed at startup. A subsequent, separately bounded 2600 MiB-cache profile loaded and retrieved three facts from 178796 uncached tokens; see the [opt-in larger profile](qwen4-35b-a3b-20261204.md#opt-in-256k-context-validated-4-december-2026). It retains q8 target KV/MTP1, gives about 44.7 tok/s short decode, and does not replace the faster 131k default. The whole 256k window is not qualified.

## Paired runtime result

Rui approved continuation of the bounded plan. Runner checkpoint `b25ac011b` froze source/harness hashes and the CLI-only protocol before execution. The exclusive campaign ran from 19:50:22 to 20:21:02 UTC, within its 20:35:21 deadline. All 12 primary arms completed; neither candidate reached the predeclared 5% selection threshold, so the conditional held-out promotion runs were correctly skipped. No production default changed.

Each primary metric covers four post-warmup coding answers, one 36165-token document answer and two coding returns: 1792 scored output tokens per arm. Correctness passed in every arm: 24 separate numeric/JSON checks and 12 timed retrieval checks, 36/36. This is bounded smoke coverage, not general model-quality certification. Controls are fresh-process paired 0.95 runs on the same merged binary; source and resource settings do not vary with the CPU share.

| Candidate share | Pair order | Control decode ms | Candidate decode ms | Candidate gain |
| --- | --- | ---: | ---: | ---: |
| 0.90 | baseline/candidate | 35737.166 | 36462.632 | -2.030% |
| 0.90 | candidate/baseline | 35220.566 | 36459.610 | -3.518% |
| 0.90 | baseline/candidate | 35331.927 | 35846.957 | -1.458% |
| 0.98 | candidate/baseline | 35700.302 | 36065.681 | -1.023% |
| 0.98 | baseline/candidate | 34848.789 | 35575.289 | -2.085% |
| 0.98 | candidate/baseline | 35264.416 | 35227.310 | +0.105% |

0.90 was **2.030% slower at the median**, an additional 725.466 ms of scored decode; 0.98 was **1.023% slower**, an additional 365.379 ms. No setting is selected. Keep **0.95** for the measured operating profile. This is a local result over the tested shares, not proof that 0.95 is universally optimal or that a finer sweep would never differ.

Median paired secondary changes versus 0.95:

| Candidate | Scored request wall | Whole-request process CPU | Coding decode | Deep decode | Deep prefill | Return-to-code decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.90 | +0.66% | -0.32% | +1.72% | +3.14% | +0.46% | +2.65% |
| 0.98 | +2.35% | +5.46% | +1.18% | +4.53% | +2.96% | +0.34% |

Replay's lower expert-work proxy for 0.90 did not yield lower measured latency or material total CPU savings. The 0.98 upload reduction did not compensate for its other costs. These observations justify keeping the current balance; they do not prove which internal wait/copy component caused every secondary difference. In particular, bulk prefill bypasses mutable-cache admission, and its measured variation must not be attributed directly to the CPU miss-share formula.

Peak sampled GPU temperature was 59 C, VRAM 11537 MiB and minimum free VRAM 751 MiB. Peak sampled process RSS was 26.26 GiB. Model-unit cgroup peaks were roughly 4.2-4.3 GiB; these account charged memory and are not whole-process RSS because already-cached/shared model pages can be charged elsewhere. The 44 GiB cgroup ceilings and per-arm time/task limits were enforced. There were no monitor errors, safety aborts, new kernel GPU faults, correctness failures or timeouts. The slowest of the 84 scored 256-token answers was 38.41 tok/s; the original 25.26 episode did not recur and remains unexplained. No source fix for that event is claimed.

The older service was restored after the campaign. The earlier, separately authorised larger-context question was probed inside the unused part of the same quiet-window deadline and passed the bounded retrieval check. Its different cache/context settings are not pooled with these CPU-share results. No eviction-code change or automatic promotion is part of this campaign.

## Approved bounded runtime contract

The executed protocol was:

- Engine/model fixed to merged candidate `eec5cc4e9` / tested core tree `51a025a7`, pinned UD-Q4_K_M assets, 5300 MiB cache, q8 KV, 131072 context, MTP1 and existing GPU/thread settings. Only CPU-share values 0.90 / 0.95 / 0.98 vary. No runtime eviction-code or production-default edits.
- Maximum 45 minutes of exclusive GPU use from the approved start. Three alternating baseline/candidate pairs for each non-baseline share: at most 12 primary arms. If a candidate wins, at most six held-out arms (three further pairs) to confirm it; otherwise stop. No unrecorded retries or unresolved-job replay.
- Primary metric: sum of native decode milliseconds for four measured coding answers, one 36k/256-token document answer and two coding returns (1792 generated tokens), after four warmups. Lower is better; require at least 5% median paired improvement to select a candidate. Report complete request wall, prefill, CPU time, memory, all outliers and per-phase results separately.
- Fixed checks before timing: the existing `bench-qwen4.py --warmups 0 --repeats 0 --quality` numeric/JSON checks. The timed long request must also retrieve the independently known code. Freeze exact harness/fixture-source versions and commands before baseline; source/asset provenance hashes must never become generated-answer equivalence gates. Baseline failure stops the campaign; an incomplete or failed candidate is not a zero or a win.
- Primary commands: existing `bench-qwen4.py --warmups 4 --repeats 4 --long --long-decode`, followed in the same server by `--warmups 0 --repeats 2` for return-to-code. Held-out validation uses the predefined mixed workload without the routing-preload shim. Review secondary regressions against measured whole-workload benefit; do not silently discard a new slow episode.
- Each owned arm gets a 240-second limit, 44 GiB cgroup memory ceiling, 128-task limit and complete process-group cleanup. GPU abort at 72 C, new fault or less than 640 MiB free. No power/clock/driver changes, resets, downloads or Strata execution. Stop and join every owned job before restoring the older service; a GPU fault requires inspection rather than automatic restart.
- No automatic production promotion. A code change to context-aware cache reachability or eviction needs its own fixed-input contract and fresh baseline.

## Reproduction and disposal

The reusable sources are under `tools/local/cache/`. Source `tools/local/env.sh` first. `run-trace.sh` captures the repeated/transition pair; `run-trace.sh mixed` captures the held-out merged workload. It requires an idle model service/GPU, uses a private loopback endpoint and restores the older service. Each run owns a lock and named project scratch. Never rerun into an existing capture directory or overwrite a loaded preload library.

`build-replay.py` compiles the native policy or explicitly labelled offline half-life/LRU variants. MCT1 and event offsets are validated; the runner refuses unsupported externally scaled expert layouts instead of guessing. Replay CPU-share assumes the captured default CUDA offload threshold; none of these traces used a 32-token lookup batch. Observed timings are instrumentation diagnostics, not the primary validation campaign.

After analysis, raw routing/event traces, captured replies, telemetry, screen outputs, matching replay binaries/includes, temporary fixtures and disposable logs are deleted. Retain the source helpers and these concise measurements. Installed engines, verified weights, production configuration and the separate Strata assets remain unchanged.

## Context-aware allocation implementation (in progress)

Rui requested implementation, longer-context deployment, merge/publication, then a fresh Strata check. The implementation reuses the established normal-context trunk boundary from `src/llama-model.cpp` memory filtering: appended NextN heads are excluded only for DEFAULT contexts with a non-empty trunk and no router-layer exception. MTP/unknown contexts, router-style NextN models, all-NextN models and ordinary no-head models retain conservative coverage. Filtering occurs before expert grouping and host-byte budget accumulation. Eviction, admission, quantisation, CPU share and tensor contents are unchanged.

Prior-feature reuse review (source review preceded the patch; this record accompanies the initial predicate test):

- Feature: normal-context trunk/NextN allocation rules. Source: `src/llama-model.cpp`, `llama_hparams::n_layer`. Status: adapted in `llama_moe_cache_layer_is_active` and the constructor. Evidence: target/trunk/router/all-NextN/unknown-context unit cases pass; real allocation trace validation pending.
- Feature: existing ClassLRU and byte-proportional grouping. Source: `src/llama-moe-cache.cpp`. Status: retained unchanged; only eligible membership changes. Evidence: native source/replay assessment above; fixed-build benchmark pending.
- Feature: isolated cache trace, paired benchmarks and source-frozen profile tooling. Source: `tools/local/cache`, runner b25ac011b and the preserved merged-tree-51a025a7 runtime. Status: reused as controls, with a new fixed allocation candidate. Evidence: regression, CPU/allocation and 256k deployment validation pending.
- Feature: conservative speculative-context isolation. Source: `common_base_params_to_speculative` disables the drafter cache. Status: retained; no cross-context bank sharing or runtime layer-switch assumption added. Evidence: MTP context predicate retains all model layers; no mutable cache is shared.

At the same requested MiB budget the removed group's budget is redistributed among active groups; it is not automatically a reduction in total VRAM. A lower-budget fixed profile must preserve the useful active slot counts to demonstrate the avoided allocation as free headroom. The intended 256k comparison uses baseline 2600 MiB versus the fixed profile's minimum equal-coverage budget, determined from actual allocation headers. No source speedup or deployment is claimed until those measurements complete.

### Equal-coverage allocation and paired measurements

The full CUDA-linked server build passes. The first test build exposed a missing public include path in the new standalone test target; adding the target's `include/` directory fixed it without changing engine code or assertions. All 16 selected tests pass, including the new context predicate, hybrid handoff, Qwen strict/MTP round trips, asynchronous CPU scheduling, direct GDN state and quantisation target checks.

Actual MCT1 headers at 262144 context confirm that the baseline 2600 MiB cache has active slot counts 260 / 800 / 260 plus an unused layer-40 group. The fixed build at 2531 MiB retains those same active counts and tensor layouts, removes the layer-40 group, and allocates 2650382336 bytes instead of 2721751040 bytes: **68.0625 MiB saved at equal useful coverage**. At a fixed requested budget, filtering would redistribute the unused group's allowance instead. The lower selected budget converts that allowance into headroom.

Three fresh-process pairs ran in old/new, new/old, old/new order on 4 December, 21:12:37-21:28:45 UTC. Baseline: merged core tree `51a025a7` / source `eec5cc4e9`, 2600 MiB. Fixed engine: `a039c5a7d`, 2531 MiB. Both use 262144 context, q8 target KV, MTP1/draft ubatch 64, unchanged draft KV, CPU miss share 0.95, main ubatch 1024, six threads, GOMP_SPINCOUNT=1000 and the pinned model. No tracing or profiling runs during the scored requests. Each arm has four coding warmups, four measured 256-token coding answers, the same 36165-token/256-answer document task, two semantic checks, then eight untimed fixed-prefix probability probes.

| Pair | Baseline short tok/s | Fixed short tok/s | Short change | Baseline deep tok/s | Fixed deep tok/s | Deep change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 45.021 | 43.519 | -3.335% | 34.910 | 35.971 | +3.041% |
| B, reverse order | 44.012 | 44.845 | +1.893% | 35.532 | 35.996 | +1.307% |
| C | 44.032 | 45.333 | +2.954% | 35.763 | 35.934 | +0.476% |

Median paired changes are +1.893% short and +1.307% deep. The first pair's short CPU time rose from 17.255 to 17.965 aggregate seconds (+4.115%); the other pairs fell from 17.875 to 17.470 and 17.955 to 17.100 seconds. These small, variable latency changes do not establish a robust source speedup. The verified benefit is lower allocation with unchanged active capacity. All 18 document/numeric/JSON checks passed. Across the 24 paired fixed-prefix probes, all ten reported alternatives overlapped and observed mean/max absolute log-probability error was zero at API precision (240 aligned values); no generated-output hash or text-equality gate was used.

Peak sampled VRAM fell consistently from 11563 to 11495 MiB, increasing minimum free memory from 725 to 793 MiB. Peak temperature was 58 C overall and 55 C in the fixed arms. Process high-water RSS was about 27.24-27.25 GiB. There were no safety aborts, timeouts or new kernel GPU faults. CPU/heap review and the old/fixed near-window retrieval check are running next; deployment remains unchanged until those checks finish. The earlier isolated 131k deep-decode outlier remains unexplained.

### CPU and allocation review

Matched diagnostics used the same two 256k profiles and fresh processes: one coding warmup plus two measured 256-token responses. These instrumented timings are excluded from the primary comparison. Software CPU-clock sampling at 19 Hz with frame-pointer stacks captured 912 baseline and 908 fixed samples, none lost. Cumulative CPU through `ggml_graph_compute_thread` was 65.57% / 65.86%; the leading self functions were q5_K dot products (28.40% / 29.96%), q4_K (15.35% / 17.95%) and iq4_xs (7.79% / 6.50%). Module shares were CPU backend 58.66% / 61.67%, CUDA driver 20.39% / 19.38%, and OpenMP 16.23% / 12.22%. The cache eligibility predicate runs at construction, outside the decode hot path. These small captures rank inherited costs; they do not establish a causal reduction in OpenMP waiting.

Heaptrack allocation histories covered startup and the same three responses. Post-analysis counts were 2155976 / 2155609 allocations (-367, -0.017%) and 346703 / 346664 temporary allocations (-39, -0.011%). Both peak tracked heaps were 2.80 GB and peak RSS including profiler overhead was 25.28 GB at printed precision. Both had 671.98 MB still allocated at process exit, including driver process-lifetime state; this is not proof of a server leak. GPU banks and mmap weights are not ordinary tracked host allocations.

The ranked allocation sites are unchanged: scheduler reserve (629.32 MB startup and 589.71 MB re-reserve paths), CUDA module/graph setup, then vocabulary map/BPE initialisation (300059 leading map allocations, including 248320 main-vocabulary entries). The existing [scheduler/driver/tokenizer assessment](../../../tools/local/README.md#allocation-diagnostic) explains these bounded startup costs and their follow-ups. The constructor fix removes the measured unused GPU bank without reducing graph bounds, changing tokenisation or disabling graph reuse. CPU and host allocation measurements show no new material outlier. Raw captures and disposable analysis listings were removed after this review; the matching build remains only for near-window qualification and installation.

The first near-window controller preflight raced the restored Type=exec service's HTTP readiness. It failed before GPU ownership or any long request; only config/error files were created. An explicit read-only health barrier now precedes the idle check and recomputes the remaining deadline. Mocked tests cover delayed readiness followed by a busy refusal, permanent loading, existing output and expired deadlines; none call unit/process controls before ownership. The diagnosed failed scratch was removed. Fresh old/fixed 8100-record probes are running; their actual token count, retrieval result and deployment status are recorded separately when complete.
