# CIX P1 (Minisforum MS-R1)

Armbian AArch64 host with a CIX P1 SoC: eight Cortex-A720 cores, four Cortex-A520 cores, 128-bit SVE2, 62 GiB RAM and a Mali-G720 MC10 GPU on Mesa PanVK.

**Status, 6 December 2026:** Qwen4-35B-A3B UD-Q4_K_M with Q8_0 MTP serves the embedded Web UI on port 9931, CPU-only on the eight A720 cores, from the enabled user unit `llama-qwen4-cix-p1.service`. Vulkan placement and eviction were evaluated but rejected; see the [service runbook](qwen4-service-runbook.md).

## Operations

* [Qwen4 service runbook](qwen4-service-runbook.md) -- exact unit file, option rationale, install, verification, rollback and the Pi `local-qwen4` provider registration.

## Reports

* [Qwen4 hybrid placement, hot-expert caching and UD-IQ4_XS, 6 December 2026](qwen4-hybrid-20261206.md) -- PanVK MTP is correct but slow, SLRU eviction uploads dominate, and UD-IQ4_XS screened 7.4% faster on a 288-token CPU MTP workload.
* [Qwen4-35B-A3B CPU profile and optimization, 5 December 2026](qwen4-35b-a3b-20261205.md) -- live decode 9.232 to 12.141 tok/s from the 128-bit SVE repack change and the AArch64 BF16 dot kernel; full Vulkan offload rejected.

## Host notes

* Pin inference workers to CPUs `0,1,6-11`. Including the A520 cores (CPUs 2-5) cut decode to 3-4 tok/s.
* The default CPU governor is `schedutil`. `performance` measured within 0.3% on the final build and is not set persistently.
* PanVK reports itself as non-conformant. Its Vulkan placement and cache results are in the [cross-vendor results matrix](../cross-platform/vulkan-results-matrix.md).

Raw evidence: [benchmarks/cix-p1](../../../benchmarks/cix-p1/README.md).
