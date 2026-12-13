# CIX P1 (Minisforum MS-R1)

Armbian AArch64 host with a CIX P1 SoC: eight Cortex-A720 cores, four Cortex-A520 cores, 128-bit SVE2, 62 GiB RAM and a Mali-G720 MC10 GPU on Mesa PanVK.

**Status, 12 December 2026:** Qwen4-35B-A3B UD-IQ4_XS serves the embedded Web UI on port 9931 with four 131072-token slots on the eight Cortex-A720 cores. The `llama-qwen4-cix-p1.service` drop-in pins the 5fd1bc2 ranked-suffix bundle with Q8_0 MTP1 fallback and Pi-LoRA. Adaptive cap 127 remains guarded; blocked-rung retry is off. See the [service runbook](qwen4-service-runbook.md) for rollback.

## Operations

* [Qwen4 service runbook](qwen4-service-runbook.md) -- exact unit file, option rationale, install, verification, rollback and the Pi `local-qwen4` provider registration.

## Reports

* [Zhouyi prefill on CIX P1](qwen4-zhouyi-serving.md) -- actual prompt routes, packed-weight budgets and the checks required before enabling a prefill-only route.

* [Zhouyi expert operator screen, 13 December 2026](../../../benchmarks/cix-p1/qwen4-zhouyi/README.md) -- the device-gated Q4_K matrix unit won on tile-aligned prefill fixtures with resident weights. The vector split lost on decode; serving stayed on CPU.

* [Ranked suffix lookup, 12 December 2026](qwen4-suffix-mtp-20261211.md#production-default-ranked-suffix-lookup) -- measured gains on whole-file writes, the concurrent short-edit trade-off, and the production profile.

* [Qwen4 DFlash2 drafter, 8 December 2026](qwen4-dflash2-20261208.md) -- RadixArk DFlash2 converted to GGUF; Qwen4 DFlash tap corrected (acceptance about 22% to 40%); 1-token drafts reach 12.83-13.04 tok/s, below MTP's 12.99-14.15, so MTP stays. Runtime `5fd1bc2` deployed.

* [Qwen4 CPU kernels and build settings, 7 December 2026](qwen4-cpu-kernels-20261207.md) -- Q8_0 GQA flash attention, Q5_K/IQ4_XS I8MM kernels, paired MoE columns, an AArch64 port of the tiled K-quant matmul and an explicit Armv9.2 build; prompt processing 28.50 to 54.01 tok/s, MTP decode +9-13%. Deployed.

* [Qwen4 hybrid placement, hot-expert caching and UD-IQ4_XS, 6 December 2026](qwen4-hybrid-20261206.md) -- PanVK MTP is correct but slow, SLRU eviction uploads dominate, and UD-IQ4_XS was enabled at an 11.829 tok/s production median.
* [Qwen4-35B-A3B CPU profile and optimization, 5 December 2026](qwen4-35b-a3b-20261205.md) -- live decode 9.232 to 12.141 tok/s from the 128-bit SVE repack change and the AArch64 BF16 dot kernel; full Vulkan offload rejected.

## Host notes

* Pin inference workers to CPUs `0,1,6-11`. Including the A520 cores (CPUs 2-5) cut decode to 3-4 tok/s.
* The default CPU governor is `schedutil`. `performance` measured within 0.3% on the final build and is not set persistently.
* Build with [build.sh](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/build.sh): `-march=armv9.2-a+sve2+fp16 -mtune=cortex-a720`, OpenMP on. GCC 14 resolves `-mcpu=native` on this mixed cluster to generic Armv8 tuning.
* Keep OpenMP for the MTP server: the ggml threadpool runs one pool per context and oversubscribes the cores.
* PanVK reports itself as non-conformant. Its Vulkan placement and cache results are in the [cross-vendor results matrix](../cross-platform/vulkan-results-matrix.md).

Raw evidence: [benchmarks/cix-p1](../../../benchmarks/cix-p1/README.md).
