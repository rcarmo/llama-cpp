# Intel Core i5-1340P benchmark index

This directory is the raw evidence spine for the `sigma` work. It covers the July Qwen CPU/Vulkan campaign, the August Maple and Ornith/Gemma studies, the September Gemma optimisation series and the later Intel Xe handoff work.

**Sigma status, 16 December 2026:** Gemma4-26B-A4B `-it` MXFP4_MOE is the active 128K CPU service. The accepted agentic cache profile is recorded in [the Gemma4 deployment](gemma4-base-agentic-20261216/README.md). Qwen4 remains installed and stopped for rollback. See [current operating status](../../docs/local/intel-i5-1340p/sigma-model-serving.md).

## Upstream integration

* [23 October 2026 upstream sync](upstream-sync-20261023/README.md): CPU regressions and CPU/Vulkan compilation; no model downloads or service changes

## Start here

* [Gemma4-26B-A4B 128K agentic deployment, 16 December 2026](gemma4-base-agentic-20261216/README.md) -- verified `-it` download, CPU8/ubatch512 tuning, cache-reuse measurements, rejected MTP/Flash Attention paths and rollback state.

* [Qwen4 GSQ-RCO stacked CPU decode deployment, 13 December 2026](qwen4-stacked-decode-20261213/README.md) -- retained Qwen4 rollback; IQ3_S gather, Q6_K/Q8_0/Q5_K pairing and exact evidence.

* [Qwen4 GSQ-RCO CPU and agentic measurements](qwen4-gsq-20261211/README.md).

* [ThinkingCap and five-model comparison,24October](thinkingcap-gemma4-20261024/README.md) -- frozen coding6/6,8P-SMT confirmation,raw results and resource groups.

* [Flint throughput, strict zero-copy and coding, 23 October 2026](flint-zero-copy-20261023/README.md) -- CPU 50.43 prompt / 13.09 decode tok/s; GPU caches lose throughput; capped coding calibration retained and uncapped coding complete6/6,1053assertions; historical serving state; see current operating status.

* [Nemotron Lightning strict zero-copy, 7 October 2026](nemotron-lightning-zero-copy-20261007/README.md) -- exact native state/rollback, 32-1024-token model gates and 512/1024 ABBA; experimental, no serving change.


* [July Qwen campaign](final-report-20260731.md)
* [Maple Preview evidence](maple-preview/README.md)
* [Maple, Gemma and Qwen campaign](maple-qwen-campaign/README.md)
* [Qwen 3.8 27B Sigma campaign](qwen38-campaign/README.md)
* [Qwen3.8 vs Qwen3.6 Dynamic comparison](qwen38-qwen36-dynamic-20260903/README.md)
* [Ornith/Gemma optimisation audit](ornith-gemma-optimization/completion-audit.md)

## 2026-07-31 and earlier CPU/Vulkan work

* [final/](final/)
* [cpu-vulkan-interleaving-report-20260731.md](cpu-vulkan-interleaving-report-20260731.md)
* [cpu-vulkan-handoff/](cpu-vulkan-handoff/)
* [hybrid-sweeps/](hybrid-sweeps/), [microbatch/](microbatch/), [mtp-models/](mtp-models/), [mtp-q4/](mtp-q4/), [profiles/](profiles/), [request-overlap/](request-overlap/), [smoke/](smoke/), [sweeps/](sweeps/), [ubatch-isolation/](ubatch-isolation/), [vnni-kquant-ab/](vnni-kquant-ab/)

## 2026-08 Maple and Ornith/Gemma

* [Gemma and Ornith agentic comparison, 22 August 2026](gemma-ornith-agentic-20260822/) -- matched direct API and real Pi tasks with latency, memory, swap, thermal and blind-review evidence.
* [ornith-gemma-optimization/](ornith-gemma-optimization/)
* [maple-preview/](maple-preview/)
* [maple-qwen-campaign/](maple-qwen-campaign/)
* [qwen-longctx-fieldfare/](qwen-longctx-fieldfare/)
* [qwen35moe-vulkan-mtp/](qwen35moe-vulkan-mtp/)
* [qwen35moe-overlap/](qwen35moe-overlap/)

## 2026-09-10 and 2026-09-11 Gemma series

These directories freeze the file-mediated CPU/GPU service and decoder deployments as observed on 10-11 September. Their present-tense deployment statements are historical snapshots. The [15 September zero-copy service record](gemma-zero-copy-service-20260915/README.md) supersedes their operating state and rollback targets. The current [generation inheritance contract](../../docs/local/intel-i5-1340p/gemma-local-provider-runbook.md#generation-inheritance-contract) consolidates the accepted settings, exclusions and matched retest order from the complete indexed campaign set; use it before replacing or tuning the zero-copy service.

* [gemma-hybrid-perf-20260910/](gemma-hybrid-perf-20260910/)
* [gemma-context-coding-20260910/](gemma-context-coding-20260910/)
* [gemma-cpu-fa-20260910/](gemma-cpu-fa-20260910/)
* [gemma-decode-coding-20260910/](gemma-decode-coding-20260910/)
* [gemma-decode-draftthreads-20260910/](gemma-decode-draftthreads-20260910/)
* [gemma-decode-f16pair-20260910/](gemma-decode-f16pair-20260910/)
* [gemma-decode-profile-20260910/](gemma-decode-profile-20260910/)
* [gemma-decode-shapes-20260910/](gemma-decode-shapes-20260910/)
* [gemma-decode-smallbatch-20260910/](gemma-decode-smallbatch-20260910/)
* [gemma-f32-batch-20260910/](gemma-f32-batch-20260910/)
* [gemma-gpu-attention-20260910/](gemma-gpu-attention-20260910/)
* [gemma-long-coding-20260910/](gemma-long-coding-20260910/)
* [gemma-production-acceleration-20260910/](gemma-production-acceleration-20260910/)
* [gemma-b1-release-20260911/](gemma-b1-release-20260911/)
* [gemma-decode-attn4-20260911/](gemma-decode-attn4-20260911/)
* [gemma-decode-score3-20260911/](gemma-decode-score3-20260911/)
* [gemma-decode-value3-20260911/](gemma-decode-value3-20260911/)
* [gemma-decode-value3-nounroll-20260911/](gemma-decode-value3-nounroll-20260911/)
* [gemma-gpu-scorelarge-20260911/](gemma-gpu-scorelarge-20260911/)
* [gemma-integration-b0-20260911/](gemma-integration-b0-20260911/)
* [gemma-optimization-plan-20260911/](gemma-optimization-plan-20260911/)
* [gemma-optimization-t01-d01-20260911/](gemma-optimization-t01-d01-20260911/)
* [gemma-optimization-t02-20260911/](gemma-optimization-t02-20260911/)
* [gemma-prefill-crossover-20260911/](gemma-prefill-crossover-20260911/)
* [gemma-query-reuse-20260911/](gemma-query-reuse-20260911/)
* [gemma-score-inline-20260911/](gemma-score-inline-20260911/)
* [gemma-score-registers-20260911/](gemma-score-registers-20260911/)
* [gemma-score-static-20260911/](gemma-score-static-20260911/)
* [gemma-score3-rollout-20260911/](gemma-score3-rollout-20260911/)
* [gemma-simd-followup-20260911/](gemma-simd-followup-20260911/)

## 2026-09-13 and 2026-09-14 Intel Xe series

* [xe-hotspots-agentic-20260913/](xe-hotspots-agentic-20260913/)
* [xe-in-memory-20260913/](xe-in-memory-20260913/)
* [xe-long-agentic-20260914/](xe-long-agentic-20260914/)
* [xe-long-agentic-v2-20260914/](xe-long-agentic-v2-20260914/)
* [xe-master-agentic-20260914/](xe-master-agentic-20260914/)
* [xe-zero-copy-throughput-20260914/](xe-zero-copy-throughput-20260914/)

## 2026-09-28 Gemma prompt-lookup experiment

* [Gemma prompt-lookup benchmark correction](prompt-lookup-20260928/README.md) -- large CPU loop ratios came from a manufactured high-fanout cache. Isolated CPU-only `llama-lookup` spent 0.11-0.36 ms per 7-20 second request in cache work and showed no validated request-level gain. The live Gemma MTP service does not use this lookup path and was not changed.

## 2026-09-15 to 2026-09-18 service and model integration

* [gemma-zero-copy-service-20260915/](gemma-zero-copy-service-20260915/) -- original in-process Gemma service record: resident Vulkan model, fresh cold-prefill contexts, CPU MTP continuation, live UI streaming/progress, exact 4K/32K qualification and zero copied bytes.
* [gemma-generation-parity-20260916/](gemma-generation-parity-20260916/) -- ZC1 baseline record: model sampling metadata and `n_min=1` restored; attached pools and small-target-batch rejected; sustained A/B, quality and full serving qualification.
* [gemma-zc-speed-20260916/](gemma-zc-speed-20260916/) -- historical Gemma 4 E4B QAT + MTP deployment (ZC2): shorter-lived Q4 four-row temporaries improved sustained decode by 11.56% over eight confirmation runs and the historical 512/64 fixture by 5.58%; full zero-copy/UI qualification and verified ZC1 rollback passed.
* [huihui-gemma4-12b-trial-20260917/](huihui-gemma4-12b-trial-20260917/) -- explicit local security-audit profile: matched Huihui QAT target/MTP pair, response-channel parser fix, seven-profile speed screen, zero-copy/service/UI qualification and a health-checked switch back to the primary model.
* [Bonsai 2.5 PTQ1 on Sigma](bonsai25-ptq1-20261125/README.md) -- CPU register decoding, Iris Xe integer dot, native replay and the rejected ubatch-512 configuration.
* [bonsai2-27b-integration-20260918/](bonsai2-27b-integration-20260918/) -- verified Bonsai 2 27B PQ2_0 CPU baseline, API/UI checks and static profile; the linked PTQ1 campaign adds qualified Vulkan kernels.
* [bonsai2-27b-zero-copy-20260918/](bonsai2-27b-zero-copy-20260918/) -- target-only PTQ1 Vulkan-to-CPU zero-copy diagnostic: exact synthetic/lifecycle/API evidence, but the 256/1024/2048 performance result is rejected because it missed the published PTQ1 prefill and PQ2 CPU generation endpoints.
* [qwen38-vulkan-mtp-memory-20260915/](qwen38-vulkan-mtp-memory-20260915/) -- 18-run CPU/Vulkan prefill matrix, production server A/B, exact constructor check and 1K handoff resource summary.

These directories mix curated `README.md` or `report.md` pages with raw JSON, stdout captures and scripts. Read the per-directory README first when one exists.
