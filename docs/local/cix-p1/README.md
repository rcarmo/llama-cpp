# CIX P1 (Minisforum MS-R1)

Armbian AArch64 host with a CIX P1 SoC: eight Cortex-A720 cores, four Cortex-A520 cores, 128-bit SVE2, 62 GiB RAM and a Mali-G720 MC10 GPU on Mesa PanVK.

**Status, 5 December 2026:** Qwen4-35B-A3B UD-Q4_K_M with Q8_0 MTP serves the embedded Web UI on port 9931, CPU-only on the eight A720 cores. It runs as a background process and is not an installed service.

## Reports

* [Qwen4-35B-A3B CPU profile and optimization, 5 December 2026](qwen4-35b-a3b-20261205.md) -- live decode 9.232 to 12.141 tok/s from the 128-bit SVE repack change and the AArch64 BF16 dot kernel; Vulkan rejected.

## Host notes

* Pin inference workers to CPUs `0,1,6-11`. Including the A520 cores (CPUs 2-5) cut decode to 3-4 tok/s.
* The default CPU governor is `schedutil`. The campaign set `performance` at runtime only.
* PanVK reports itself as non-conformant. Its Vulkan results are in the [cross-vendor results matrix](../cross-platform/vulkan-results-matrix.md).

Raw evidence: [benchmarks/cix-p1](../../../benchmarks/cix-p1/README.md).
