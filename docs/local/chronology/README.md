# Chronology

The dated campaigns below are the quickest way to see what superseded what. Undated runbooks stay at the end because they describe current or retained operating state, not a single benchmark day.

## 2026-12

* 2026-12-19 -- [Chonk verifier integration](../cross-platform/chonk-integration-20261219.md): opt-in bucketing and n-gram draft accounting.

* 2026-12-17 -- [Phi-4-mini-instruct on Sigma](../../../benchmarks/intel-1340p/phi4-mini-sigma-20261217/README.md): 4K CPU retest, 128K Vulkan trial and LAN cutover. [Gemma4 Web UI cache fix](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#web-ui-cache-fix-17-december) retained for rollback.

* 2026-12-16 -- [Gemma4-26B-A4B 128K agentic CPU deployment on Sigma](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md): verified `-it` MXFP4_MOE download, CPU8/ubatch512 tuning, MTP and Flash Attention rejection, and a 74.61% warmed tool-result cache gain.

* 2026-12-13 -- [Stacked Qwen4 CPU decode on Sigma](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md): IQ3_S gather plus Q6_K/Q8_0/Q5_K pairing. Q5 added a 1.51% median warmed 3K decode gain across 3/3 positive pairs; exact output, corrected repeated controls and live rollback checks passed.

* 2026-12-13 -- [Qwen4 Q4_K down projections on Zhouyi](../../../benchmarks/cix-p1/qwen4-zhouyi/README.md#held-out-expert-groups): 23-34% lower operator latency with resident weights on held-out experts. [Prompt routing and memory limits](../cix-p1/qwen4-zhouyi-serving.md) show why serving stayed on CPU.

* 2026-12-11 -- [Qwen4 GSQ-RCO on Sigma](../intel-i5-1340p/qwen4-gsq-20261211.md): CPU smoke, agentic ladder and packed kernel screen.

* 2026-12-11 -- [Qwen4 suffix lookup on CIX P1](../cix-p1/qwen4-suffix-mtp-20261211.md): adaptive suffix drafts with MTP fallback; +15.5% pooled decode across two complete tool-and-edit sessions.

* 2026-12-04 -- [Qwen4-35B-A3B on RTX 3060](../rtx3060/qwen4-35b-a3b-20261204.md): setup, matched runtime tuning, CPU/heap/GPU diagnostics and context limits.

## 2026-06

* 2026-06-10 -- [SpaceMIT model sweep](../../benchmarks/spacemit-model-sweep-2026-06-10.md)
* 2026-06-20 -- [SpaceMIT speedup TSV](../../../benchmarks/spacemit-speedup-bench-2026-06-20.tsv), [26B/A4B context-size TSV](../../../benchmarks/26b-a4b-context-size-bench-2026-06-20.tsv)

## 2026-07

* 2026-07-19 / 2026-07-20 -- [K3 matmul report set](../../../benchmarks/k3/README.md)
* 2026-07-21 -- [Qwen recurrent-path optimisation](../../../benchmarks/qwen-recurrent-20260721/final-report.md)
* 2026-07-22 -- [Qwen parameter sweep](../../../benchmarks/qwen-parameter-sweep-20260722/final-report.md), [compact-IQ IME2 cache](../../../benchmarks/qwen-compact-ime2-20260722/report.md), [quant comparison](../../../benchmarks/qwen-quant-comparison-20260722/report.md), [Q3_K_M service test](../../../benchmarks/qwen-q3km-20260722/report.md)
* 2026-07-23 -- [shared compact-IQ cache](../../../benchmarks/qwen-compact-ime2-soft-cache-20260723/report.md), [Q4_K_M 16K service test](../../../benchmarks/qwen-q4km-16k-20260723/report.md)
* 2026-07-29 -- [branch audit](../cross-platform/branch-audit-2026-07-29.md)
* 2026-07-31 -- [Intel Core i5-1340P Qwen campaign](../../../benchmarks/intel-1340p/final-report-20260731.md), [CPU/Vulkan interleaving](../../../benchmarks/intel-1340p/cpu-vulkan-interleaving-report-20260731.md), [Ornith/Gemma campaign summary](../intel-i5-1340p/intel-1340p-ornith-gemma-campaign.md)

## 2026-08

* 2026-08-01 -- [Ornith/Gemma 128K candidate validation](../../../benchmarks/intel-1340p/ornith-gemma-optimization/validation/candidate-128k/README.md)
* 2026-08-02 -- [Gemma local-provider concurrency benchmark](../intel-i5-1340p/gemma-local-provider-benchmark-2026-08-02.md)
* 2026-08-05 / 2026-08-06 -- [Maple Preview evidence](../../../benchmarks/intel-1340p/maple-preview/README.md), [Maple/Gemma/Qwen campaign](../../../benchmarks/intel-1340p/maple-qwen-campaign/README.md)
* 2026-08-22 -- [Gemma and Ornith agentic comparison on Sigma](../../../benchmarks/intel-1340p/gemma-ornith-agentic-20260822/README.md)

## 2026-09

* 2026-09-03 -- [Qwen3.8 vs Qwen3.6 Dynamic on Sigma](../../../benchmarks/intel-1340p/qwen38-qwen36-dynamic-20260903/README.md)
* 2026-09-04 / 2026-09-05 -- [RTX 3060 Qwen3.8 UD-Q4_K_XL campaign](../rtx3060/qwen38-27b-ud-q4-rtx3060-report.md)
* 2026-09-10 / 2026-09-11 -- [Gemma benchmark cluster on Sigma](../../../benchmarks/intel-1340p/README.md#2026-09-10-and-2026-09-11-gemma-series), [Gemma integration closeout](../../../benchmarks/intel-1340p/gemma-integration-b0-20260911/report.md)
* 2026-09-13 / 2026-09-14 -- [Intel Xe handoff and zero-copy series](../../../benchmarks/intel-1340p/README.md#2026-09-13-and-2026-09-14-intel-xe-series), [in-memory KV handoff note](../intel-i5-1340p/in-memory-kv-handoff.md), [paired Q6 note](../intel-i5-1340p/cpu-q6-pair.md)
* 2026-09-14 -- [RTX 3060 GSQ rebuild](../rtx3060/qwen38-gsq-rco-report.md)
* 2026-09-15 -- [Gemma 32K zero-copy service qualification, persistent-model and live-stream verification](../../../benchmarks/intel-1340p/gemma-zero-copy-service-20260915/README.md), [Qwen3.8 embedded-MTP microbatch cap on Intel Iris Xe](../intel-i5-1340p/qwen38-vulkan-mtp-memory.md)
* 2026-09-16 -- [Gemma ZC1 generation-parity baseline](../../../benchmarks/intel-1340p/gemma-generation-parity-20260916/README.md), [Gemma 4 E4B QAT + MTP Q4 scheduling release and primary deployment](../../../benchmarks/intel-1340p/gemma-zc-speed-20260916/README.md), [historical profile runbook](../intel-i5-1340p/gemma-local-provider-runbook.md)
* 2026-09-17 -- [Huihui Gemma 4 12B local security-audit profile](../../../benchmarks/intel-1340p/huihui-gemma4-12b-trial-20260917/README.md), including matched MTP zero-copy, speed tuning, full UI checks and local profile switching
* 2026-09-18 / 2026-09-19 -- [Bonsai 2 27B PQ2_0 baseline](../../../benchmarks/intel-1340p/bonsai2-27b-integration-20260918/README.md) and [PTQ1 zero-copy handoff diagnostic](../../../benchmarks/intel-1340p/bonsai2-27b-zero-copy-20260918/README.md): PTQ1 Vulkan/source and state-transfer correctness passed, but the topology was later rejected for performance after endpoint reconciliation; no deployment
* 2026-09-28 -- [Gemma prompt-lookup benchmark correction](../../../benchmarks/intel-1340p/prompt-lookup-20260928/README.md): synthetic high-fanout cache loop improved, but isolated CPU-only `llama-lookup` spent less than 0.4 ms per 7-20 second request in cache work, with no validated request-level gain; the live Gemma MTP service was unchanged

## 2026-10

* 2026-10-24 -- [ThinkingCap and five-model comparison](../intel-i5-1340p/thinkingcap-gemma4-20261024.md): uncapped coding6/6,8P-SMT confirmation,20/23.25GiB groups and the then-current 64K ThinkingCap service.

* 2026-10-23 -- [Upstream merge and model-free validation](../cross-platform/upstream-sync-20261023.md); no weights, service restoration or deployment
* 2026-10-23 -- [Model-serving removal/status](../intel-i5-1340p/model-serving-status-20261023.md) supersedes older deployment statements. [Flint throughput, strict zero-copy and coding](../../../benchmarks/intel-1340p/flint-zero-copy-20261023/README.md): 50.43/13.09 prompt/decode tok/s; capped coding calibration retained, uncapped coding complete6/6,1053assertions; historical serving state; see current operating status.

## 2026-12

* 2026-12-05 -- [Qwen4-35B-A3B on CIX P1](../cix-p1/qwen4-35b-a3b-20261205.md): fused Qwen4 GGUF loading, 128-bit SVE repack dispatch and AArch64 BF16 dot; live MTP decode 9.232 to 12.141 tok/s; PanVK Vulkan rejected.
* 2026-12-06 -- [CIX P1 hybrid placement and Qwen4 hot-expert cache](../cix-p1/qwen4-hybrid-20261206.md): PanVK MTP and SLRU controls work but remain slower; static cache residency was neutral; UD-IQ4_XS was enabled at an 11.829 tok/s production median.
* 2026-12-06 -- [Pi registration for the CIX P1 Qwen4 service](../cix-p1/qwen4-service-runbook.md#register-pi): `local-qwen4` provider with thinking and tool calls checked; the hosted default model is unchanged.
* 2026-12-07 -- [Qwen4 CPU kernels and build settings on CIX P1](../cix-p1/qwen4-cpu-kernels-20261207.md): Q8_0 GQA flash attention, Q5_K/IQ4_XS I8MM, AArch64 tiled K-quant matmul, Armv9.2/A720 build and ubatch 1024; prompt processing 28.50 to 54.01 tok/s; runtime `08345f0` deployed at a 12.933 tok/s fixed-request median.
* 2026-12-08 -- [Qwen4 DFlash2 drafter on CIX P1](../cix-p1/qwen4-dflash2-20261208.md): RadixArk DFlash2 converted to GGUF and the Qwen4 DFlash tap corrected; DFlash2 trails MTP on CPU and is installed as an alternative; runtime `5fd1bc2` deployed with the owner's four-slot unit.

## Retained operational docs

* [Qwen 128K on Sigma](../intel-i5-1340p/intel-1340p-qwen-longctx-runbook.md)
* [Local Gemma, Huihui and Bonsai profiles on Sigma](../intel-i5-1340p/gemma-local-provider-runbook.md)
* [Maple local provider on Sigma](../intel-i5-1340p/maple-local-provider-runbook.md)
* [Ornith 1.0 and 1.5 retained runbooks](../intel-i5-1340p/intel-1340p-ornith-runbook.md), [Ornith 1.5 disabled profile](../intel-i5-1340p/ornith-1.5-local-provider-runbook.md)
* [SpaceMIT K3 build notes](../spacemit-k3/build-riscv64-spacemit.md)
* [Qwen4 service on CIX P1](../cix-p1/qwen4-service-runbook.md)

## September serving updates

* [Gemma 4 E4B QAT + MTP Q4 scheduling](../../../benchmarks/intel-1340p/gemma-zc-speed-20260916/README.md): primary deployment, historically labelled ZC2; shorter temporary lifetimes improved confirmed sustained CPU+MTP decode by 11.56%; full zero-copy/UI qualification passed.
* [Huihui Gemma 4 12B security-audit profile](../../../benchmarks/intel-1340p/huihui-gemma4-12b-trial-20260917/README.md): explicit local alternative with zero-copy, matched MTP, full embedded chat UI and `gemma-profile` switching.
* [Bonsai 2 27B PQ2_0 baseline](../../../benchmarks/intel-1340p/bonsai2-27b-integration-20260918/README.md): static CPU-only alternative after correct but slower PQ2 Vulkan offload; API, tool, SSE, UI and rollback checks passed. [PTQ1 zero-copy handoff](../../../benchmarks/intel-1340p/bonsai2-27b-zero-copy-20260918/README.md) remains a correctness diagnostic and is rejected for performance.
* [RTX 3060 persistent GSQ service](../rtx3060/qwen38-gsq-rco-report.md#persistent-serving-2026-09-16): enabled user unit replaces transient serving; health and API smoke checks passed, no new benchmark.

## 2026-11

* 22 November: [Inkling 2 Mini CPU production qualification](../../../benchmarks/intel-1340p/inkling2-cache-serving-20261121/production-20261122/README.md). Existing 4/16-thread, cache768, 64K and vision settings retained.
* 24-25 November: [Bonsai 2.5 PTQ1 CPU and Iris Xe experiments](../../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md). The GPU profile nearly doubled Bonsai decode but lagged Inkling in 512+64 replay. Trained logits rejected ubatch 512. The cancelled DiffusionGemma trial did not produce an adopted service.
