# LattePanda Sigma / Intel Core i5-1340P

This subtree collects the local work on `sigma`: Intel Core i5-1340P, 31 GiB RAM, and a lot of CPU-first experiments that spilled across Qwen, Ornith, Gemma, Maple and later Intel Xe handoff work. The old flat `docs/` list made it too easy to lose chronology, so the benchmark-heavy material is now linked from one page.

**Sigma status, 16 December 2026:** Gemma4-26B-A4B `-it` MXFP4_MOE is active at 128K with six Vulkan prefill layers and CPU-repacked decode. The production profile is recorded in [the Gemma4 base deployment](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md). Qwen4 remains stopped as rollback. See [current operating status](sigma-model-serving.md).

## Retained roles and runbooks

* [Local model profiles](gemma-local-provider-runbook.md) -- historical Gemma 4 E4B QAT + MTP zero-copy configuration and static Huihui security-audit and verified Bonsai 2 27B PQ2 CPU-baseline profiles, with health-checked switching and one LAN UI/API on port 11434.
* [Qwen3.6 128K service runbook](intel-1340p-qwen-longctx-runbook.md) -- retained rollback and long-context service profile.
* [Maple Preview local provider](maple-local-provider-runbook.md) -- explicit alternative provider, not the default.
* [Ornith 1.0 runbook](intel-1340p-ornith-runbook.md) and [Ornith 1.5 provider](ornith-1.5-local-provider-runbook.md) -- retained disabled profiles and rollback references.

## Campaigns and design notes

* [Gemma4-26B-A4B agentic 128K deployment](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md) -- verified `-it` MXFP4_MOE download, CPU8/ubatch512 tuning, MTP/Flash Attention rejection and warmed tool-result cache evidence.

* [Qwen4 GSQ-RCO stacked decode deployment](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md) -- retained Qwen4 rollback; IQ3_S gather, Q6_K/Q8_0/Q5_K pairing, exact output checks and live evidence.

* [Qwen4 GSQ-RCO CPU tests](qwen4-gsq-20261211.md) -- trained model checks, agentic replay and the opt-in packed AVX-VNNI prototype.

* [Flint throughput, 23 October 2026](flint-throughput-20261023.md) -- CPU 50.43 prompt / 13.09 decode tok/s; cache and strict zero-copy evidence. [Coding](../../../benchmarks/intel-1340p/flint-zero-copy-20261023/coding-unlimited/README.md): uncapped coding complete6/6,1053assertions; initial capped calibration retained; historical serving state; see current operating status.

* [Nemotron Lightning strict zero-copy, 7 October 2026](nemotron-lightning-zero-copy-20261007.md) -- native H/MoE rollback/lifetime gates and exact Q4 state transfer; fixed-token timing screen only, not deployed.


* [Ornith and Gemma optimisation campaign](intel-1340p-ornith-gemma-campaign.md)
* [Gemma and Ornith agentic comparison, 22 August 2026](../../../benchmarks/intel-1340p/gemma-ornith-agentic-20260822/README.md)
* [Historical Gemma 128K runbook](intel-1340p-gemma4-runbook.md)
* [Maple Preview design](maple-preview-design.md)
* [Expert-I/O baseline](expert-io-adoption-baseline.md)
* [thecodacus/perf Qwen assessment](thecodacus-perf-qwen-adoption.md)
* [TurboFieldfare adoption report](turbo-fieldfare-adoption-report.md) and [audit](turbo-fieldfare-audit.md)
* [Gemma concurrency benchmark](gemma-local-provider-benchmark-2026-08-02.md)
* [In-memory Vulkan-to-CPU KV handoff](in-memory-kv-handoff.md)
* [Fedora Intel build container](intel-build-container.md) -- reproducible rootless Podman toolchain for native CPU and Vulkan builds, including image identity, ccache and host-runtime boundaries.
* [Gemma zero-copy service qualification](../../../benchmarks/intel-1340p/gemma-zero-copy-service-20260915/README.md) -- 15 September 2026 Vulkan-prefill to CPU-MTP service, exact 4K/32K, tool/multi-turn, persistent-model and live-stream evidence.
* [Gemma generation parity](../../../benchmarks/intel-1340p/gemma-generation-parity-20260916/README.md) -- ZC1 baseline: model-derived defaults and `n_min=1`, rejected pool/small-batch paths, sustained and historical fixtures, full serving qualification and immutable rollback.
* [Gemma 4 E4B QAT + MTP Q4 scheduling](../../../benchmarks/intel-1340p/gemma-zc-speed-20260916/README.md) -- historical deployment, labelled ZC2: equivalent four-row Q4 arithmetic with shorter temporary lifetimes, confirmed sustained and historical speedups, full zero-copy/UI qualification and verified ZC1 rollback.
* [Gemma prompt-lookup benchmark correction](../../../benchmarks/intel-1340p/prompt-lookup-20260928/README.md) -- synthetic high-fanout cache loops improved, but isolated CPU-only `llama-lookup` spent less than 0.4 ms per request in cache work and showed no validated request-level gain. The live Gemma MTP service was not changed.
* [Huihui Gemma 4 12B security-audit profile](../../../benchmarks/intel-1340p/huihui-gemma4-12b-trial-20260917/README.md) -- explicit boot-disabled alternative with matched MTP, zero-copy handoff, parser correction, full embedded UI and repeatable local switching.
* [Bonsai 2 27B PQ2_0 baseline](../../../benchmarks/intel-1340p/bonsai2-27b-integration-20260918/README.md) -- PQ2/Hadamard correctness, CPU/Vulkan comparison, API/UI qualification and a static CPU-only profile.
* [Bonsai 2 27B PTQ1 zero-copy handoff diagnostic](../../../benchmarks/intel-1340p/bonsai2-27b-zero-copy-20260918/README.md) -- correct target-only state transfer and serving lifecycle evidence, but rejected for performance after comparison with published PTQ1 prefill and PQ2 CPU generation endpoints; no service was deployed.
* [Qwen3.8 embedded-MTP microbatch cap](qwen38-vulkan-mtp-memory.md) -- 15 September 2026 Intel Iris Xe memory and prefill qualification; committed but not deployed.
* [Paired Q6 note](cpu-q6-pair.md)

## Raw evidence and benchmark clusters

The main benchmark index is [../../../benchmarks/intel-1340p/README.md](../../../benchmarks/intel-1340p/README.md). Start there for the large evidence trees:

* [`benchmarks/intel-1340p/ornith-gemma-optimization/`](../../../benchmarks/intel-1340p/ornith-gemma-optimization/)
* [`benchmarks/intel-1340p/maple-preview/`](../../../benchmarks/intel-1340p/maple-preview/)
* [`benchmarks/intel-1340p/maple-qwen-campaign/`](../../../benchmarks/intel-1340p/maple-qwen-campaign/)
* [`benchmarks/intel-1340p/qwen38-campaign/`](../../../benchmarks/intel-1340p/qwen38-campaign/)
* [`benchmarks/intel-1340p/qwen38-qwen36-dynamic-20260903/`](../../../benchmarks/intel-1340p/qwen38-qwen36-dynamic-20260903/)
* [`benchmarks/intel-1340p/gemma-*20260910/`](../../../benchmarks/intel-1340p/README.md#2026-09-10-and-2026-09-11-gemma-series) and [`benchmarks/intel-1340p/gemma-*20260911/`](../../../benchmarks/intel-1340p/README.md#2026-09-10-and-2026-09-11-gemma-series)
* [`benchmarks/intel-1340p/xe-*20260913/`](../../../benchmarks/intel-1340p/README.md#2026-09-13-and-2026-09-14-intel-xe-series) and [`benchmarks/intel-1340p/xe-*20260914/`](../../../benchmarks/intel-1340p/README.md#2026-09-13-and-2026-09-14-intel-xe-series)
* [Qwen3.8 Vulkan embedded-MTP memory qualification, 15 September 2026](../../../benchmarks/intel-1340p/qwen38-vulkan-mtp-memory-20260915/README.md)

## Caveats that recur across the Sigma reports

* CPU masks in these documents are host-specific. Several reports note that requested binding and observed OpenMP worker placement were not identical.
* Thermal annotations exist where they were measured, but not every campaign has full thermal telemetry. Keep that distinction.
* The 16 September Gemma Q4 scheduling report records the historical ZC2 deployment. The September Bonsai PQ2 and PTQ1 campaigns used Bonsai 2, not Bonsai 2.5. Their performance decisions and rollback notes are historical. The current Bonsai 2.5 candidate has not replaced Inkling.
