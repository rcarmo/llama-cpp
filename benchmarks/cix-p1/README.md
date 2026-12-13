# CIX P1 benchmark index

Evidence for the Minisforum MS-R1 (CIX P1, 8x Cortex-A720 plus 4x Cortex-A520). Prose reports live under [`docs/local/cix-p1/`](../../docs/local/cix-p1/README.md).

## Campaigns

* [Qwen4 Zhouyi expert operator screen, 13 December 2026](qwen4-zhouyi/README.md) -- device-gated vector and matrix-unit operators, held-out Q4_K prefill fixtures and transient driver rollback. CPU serving retained.

* [Qwen4 DFlash2 drafter, 8 December 2026](qwen4-dflash2-20261208/README.md) -- conversion, tap and draft-length series, MTP comparison, slot-configuration cost and conversion script.

* [Qwen4 CPU kernels and build settings, 7 December 2026](qwen4-cpu-kernels-20261207/README.md) -- short and long llama-bench series, MTP server workload, kernel error and KL checks, build and reproduction scripts.

* [Qwen4-35B-A3B hybrid placement and UD-IQ4_XS, 6 December 2026](qwen4-35b-a3b-hybrid-20261206/README.md) -- independent MTP placement, static and SLRU hot-expert caches, and the UD-IQ4_XS comparison.
* [Qwen4-35B-A3B CPU profile and optimization, 5 December 2026](qwen4-35b-a3b-20261205/README.md) -- results CSV, perf and whole-token profiles, Vulkan failures, launcher and model manifest.
