# Model navigation

**Sigma status, 16 December 2026:** Gemma4-26B-A4B `-it` MXFP4_MOE is the active 128K CPU service. See [the accepted agentic cache profile](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md) and [current operating status](../intel-i5-1340p/sigma-model-serving.md).

The same work can be read by model family instead of by host. That matters whenever one model appears on more than one machine or when a newer report keeps an older one only as rollback context.

## Qwen

* Qwen4-35B-A3B: [Sigma GSQ-RCO CPU tests and kernel](../intel-i5-1340p/qwen4-gsq-20261211.md), then [stacked IQ3_S/Q6_K/Q8_0/Q5_K decode deployment](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md).

* Qwen4 35B-A3B
  * CIX P1: [CPU profile, kernel optimization and MTP service](../cix-p1/qwen4-35b-a3b-20261205.md), [hybrid placement, hot-expert eviction and UD-IQ4_XS](../cix-p1/qwen4-hybrid-20261206.md), [AArch64 kernels and build settings](../cix-p1/qwen4-cpu-kernels-20261207.md), [DFlash2 drafter](../cix-p1/qwen4-dflash2-20261208.md) ([evidence](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/README.md)), [evidence](../../../benchmarks/cix-p1/qwen4-35b-a3b-20261205/README.md) and [hybrid evidence](../../../benchmarks/cix-p1/qwen4-35b-a3b-hybrid-20261206/README.md)

* Qwen4-35B-A3B: [CIX P1 Zhouyi Q4_K matrix-unit operator tests](../../../benchmarks/cix-p1/qwen4-zhouyi/README.md) and [prefill routing and memory limits](../cix-p1/qwen4-zhouyi-serving.md), measured 13 December 2026. CPU serving retained.

* Qwen4-35B-A3B: [CIX P1 adaptive suffix drafting with MTP fallback](../cix-p1/qwen4-suffix-mtp-20261211.md), measured 11 December 2026.

* Qwen4-35B-A3B: [RTX 3060 setup, web UI and tuning](../rtx3060/qwen4-35b-a3b-20261204.md), measured 4 December 2026.

* Qwen3.6 35B-A3B
  * RTX 3060: [restoration baseline](../rtx3060/qwen36-async-retune.md), [agentic prefill tuning](../rtx3060/qwen36-agentic-tuning.md)
  * Sigma: [128K runbook](../intel-i5-1340p/intel-1340p-qwen-longctx-runbook.md), [July CPU/Vulkan campaign](../../../benchmarks/intel-1340p/final-report-20260731.md), [Fieldfare report](../../../benchmarks/intel-1340p/qwen-longctx-fieldfare/report.md)
  * K3: [recurrent-path report](../../../benchmarks/qwen-recurrent-20260721/final-report.md), [parameter sweep](../../../benchmarks/qwen-parameter-sweep-20260722/final-report.md), [Q3_K_M service test](../../../benchmarks/qwen-q3km-20260722/report.md), [Q4_K_M 16K test](../../../benchmarks/qwen-q4km-16k-20260723/report.md)
* Qwen3.8 27B
  * RTX 3060: [historical UD-Q4_K_XL campaign](../rtx3060/qwen38-27b-ud-q4-rtx3060-report.md), [GSQ-RCO report](../rtx3060/qwen38-gsq-rco-report.md)
  * Sigma: [Qwen 3.8 campaign](../../../benchmarks/intel-1340p/qwen38-campaign/README.md), [Qwen3.8 vs Qwen3.6 Dynamic comparison](../../../benchmarks/intel-1340p/qwen38-qwen36-dynamic-20260903/README.md), [Vulkan embedded-MTP memory qualification](../intel-i5-1340p/qwen38-vulkan-mtp-memory.md)

## Gemma

* Base Gemma4-26B-A4B: [128K agentic CPU deployment](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md), after the [24 October five-model comparison](../intel-i5-1340p/thinkingcap-gemma4-20261024.md). The active profile uses the instruction-tuned MXFP4_MOE file with prompt-cache append reuse; ThinkingCap is historical.

* Gemma 4 E4B
  * Sigma operations: [retained32K E4B zero-copy service](../intel-i5-1340p/gemma-local-provider-runbook.md), [qualification and post-change live verification](../../../benchmarks/intel-1340p/gemma-zero-copy-service-20260915/README.md), [historical 128K CPU runbook](../intel-i5-1340p/intel-1340p-gemma4-runbook.md), [historical concurrency benchmark](../intel-i5-1340p/gemma-local-provider-benchmark-2026-08-02.md)
  * Sigma campaigns: [in-memory K/V handoff](../intel-i5-1340p/in-memory-kv-handoff.md), [Ornith/Gemma optimisation](../intel-i5-1340p/intel-1340p-ornith-gemma-campaign.md), [Gemma/Ornith agentic comparison](../../../benchmarks/intel-1340p/gemma-ornith-agentic-20260822/README.md), [Gemma integration closeout](../../../benchmarks/intel-1340p/gemma-integration-b0-20260911/report.md), [Gemma research above 32K](../../../benchmarks/intel-1340p/gemma-hybrid-perf-20260910/report.md)
  * K3 history: [dense fallback experiments](../spacemit-k3/spacemit-dense-fallback-experiments.md)

## Bonsai

* [Bonsai 2.5 27B PTQ1_0 with bundled MTP](../../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md) -- experimental CPU and Iris Xe results. CPU max3 MTP was slower; larger GPU microbatch failed trained-logit checks. No serving profile.

* Bonsai 2 27B
  * Sigma operations: [static PQ2 CPU baseline](../intel-i5-1340p/gemma-local-provider-runbook.md#cpu-baseline-profile-bonsai-2-27b-pq2_0)
  * Sigma campaigns: [PQ2 correctness and CPU/Vulkan baseline](../../../benchmarks/intel-1340p/bonsai2-27b-integration-20260918/README.md), [PTQ1 Vulkan-to-CPU zero-copy diagnostic](../../../benchmarks/intel-1340p/bonsai2-27b-zero-copy-20260918/README.md)
  * PTQ1 source/handoff correctness is qualified, but the topology is rejected for performance and is not deployed

## Maple and Ornith

* Maple Preview: [design](../intel-i5-1340p/maple-preview-design.md), [runbook](../intel-i5-1340p/maple-local-provider-runbook.md), [implementation evidence](../../../benchmarks/intel-1340p/maple-preview/README.md), [agentic comparison](../../../benchmarks/intel-1340p/maple-preview/agentic/report.md)
* Ornith 1.0 35B: [campaign](../intel-i5-1340p/intel-1340p-ornith-gemma-campaign.md), [runbook](../intel-i5-1340p/intel-1340p-ornith-runbook.md)
* Ornith 1.5 retained provider: [disabled-profile runbook](../intel-i5-1340p/ornith-1.5-local-provider-runbook.md), [agentic comparison with Gemma](../../../benchmarks/intel-1340p/gemma-ornith-agentic-20260822/README.md)

## Cross-cutting implementation topics

* [Async CPU scheduling](../cross-platform/general-async-cpu.md)
* [Shared VRAM relocation](../cross-platform/shared-vram-relocation.md)
* [GPU prefill staging](../cross-platform/gpu-prefill-staging.md)
* [SIMD notes and reports](../cross-platform/README.md#simd-and-vulkan)
* [Vulkan reports](../cross-platform/README.md#simd-and-vulkan)

## Flint and Nemotron

* [Flint throughput, handoff and completed coding](../intel-i5-1340p/flint-throughput-20261023.md).
* [Fresh five-model CPU comparison](../intel-i5-1340p/thinkingcap-gemma4-20261024.md), including Nemotron 3.5 Lightning Q4_0; no new Nemotron coding-quality qualification.
