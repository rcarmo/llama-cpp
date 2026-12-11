# Local fork documentation

Host-specific experiments and retained operating notes are under `docs/local/`. Upstream llama.cpp documentation stays under `docs/`.

**Historical:** The [23 October removal and ThinkingCap record](intel-i5-1340p/model-serving-status-20261023.md) describes the earlier service state.

**Sigma status, 25 November 2026:** Inkling 2 Mini is the active CPU service. Bonsai 2.5 PTQ1 is experimental and undeployed. See [current operating status](intel-i5-1340p/sigma-model-serving.md) and [Bonsai 2.5 CPU/Iris Xe evidence](../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md).

**CIX P1 status, 8 December 2026:** Qwen4-35B-A3B UD-IQ4_XS with Q8_0 MTP serves the Web UI on port 9931 with four 128K slots, CPU-only on the eight A720 cores, at a 12.542 tok/s fixed-request median and about 43 tok/s prompt processing, from the enabled user unit `llama-qwen4-cix-p1.service` (runtime `5fd1bc2`). See the [service runbook](cix-p1/qwen4-service-runbook.md), the [CPU kernel report](cix-p1/qwen4-cpu-kernels-20261207.md) and the [DFlash2 report](cix-p1/qwen4-dflash2-20261208.md).

## Web UI build default

Server builds default to `LLAMA_BUILD_UI=ON`, with `LLAMA_USE_PREBUILT_UI=ON` as a verified-download fallback. The agent configure wrapper explicitly sets both options to override old disabled cache values. A requested UI build fails if no assets can be supplied. Builds with `LLAMA_BUILD_SERVER=OFF` do not provision UI assets. This policy does not replace the active ThinkingCap runtime.

## Start here

* [Qwen4 CPU kernels on CIX P1](cix-p1/qwen4-cpu-kernels-20261207.md): Q8_0 GQA flash attention, Q5_K/IQ4_XS I8MM, AArch64 tiled K-quant matmul and an Armv9.2/A720 build; prompt processing 28.50 to 54.01 tok/s, MTP decode 11.83 to 12.93 tok/s. Deployed.

* [Qwen4-35B-A3B on CIX P1](cix-p1/qwen4-35b-a3b-20261205.md): fused Qwen4 GGUF loading, 128-bit SVE repack dispatch and AArch64 BF16 dot; live decode 9.232 to 12.141 tok/s. PanVK Vulkan rejected.

* [Qwen4 suffix lookup on CIX P1](cix-p1/qwen4-suffix-mtp-20261211.md): live adaptive CPU profile, paired decode rates and fixed-width rollback.

* [Qwen4-35B-A3B on RTX 3060, 4 December 2026](rtx3060/qwen4-35b-a3b-20261204.md): current upstream-pinned service, web UI, measured tuning and limitations.

* [Flint throughput and zero-copy](intel-i5-1340p/flint-throughput-20261023.md): best measured CPU replay 50.43 prompt / 13.09 decode tok/s. [Coding evaluation](../../benchmarks/intel-1340p/flint-zero-copy-20261023/README.md) preserves the initial output-budget failures separately from the completion-driven series.

* Nemotron Lightning: [strict Intel handoff, 7 October 2026](intel-i5-1340p/nemotron-lightning-zero-copy-20261007.md), native correctness and fixed-token screen, not deployed.


* [Hardware navigation](hardware/README.md) groups the work by machine first: SpaceMIT K3, LattePanda Sigma / Intel Core i5-1340P, RTX 3060 and CIX P1.
* [Model navigation](models/README.md) cross-links the same material by model family.
* [Chronology](chronology/README.md) keeps the dated campaigns in order, which matters just as much as the hardware split when later reports supersede earlier ones.
* [Benchmark tree](../../benchmarks/README.md) points to the raw evidence directories and the curated benchmark reports.

## Reading order

* For Sigma's operating state, read the [current operating status](intel-i5-1340p/sigma-model-serving.md) first. The [local model profiles runbook](intel-i5-1340p/gemma-local-provider-runbook.md) retains the former Gemma, Huihui and Bonsai configurations.
* Use the chronology to follow results across campaigns. Dated reports preserve their original measurements and service state; undated runbooks require revalidation before any future deployment.
* If you need raw logs, JSON, thermal CSVs or reproduction scripts, prefer the benchmark tree over the prose reports. The reports summarise measured outcomes; the benchmark directories keep the evidence.

## Scope notes

* Measured results are linked to the reports and evidence directories that actually recorded them.
* Proposed or rejected work stays labelled as such; nothing here upgrades a failed candidate into a success by wording alone.
* Upstream docs are unchanged apart from this navigation split.
