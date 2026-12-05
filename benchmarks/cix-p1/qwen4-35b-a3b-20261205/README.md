# Qwen4-35B-A3B on CIX P1, 5 December 2026

[Report](../../../docs/local/cix-p1/qwen4-35b-a3b-20261205.md): CPU-only Qwen4-35B-A3B UD-Q4_K_M with its Q8_0 MTP draft. Live decode improved from a 9.232 tok/s median to 12.141 tok/s after the 128-bit SVE repack change and the AArch64 BF16 dot kernel. Vulkan on PanVK was rejected: `MUL_MAT_ID` failed backend correctness tests, and every offloaded model run lost the device or ran out of device memory.

- [Results CSV](results.csv): every live and `llama-bench` series, raw sample values, draft acceptance and status.
- [Structured summary](summary.json), [model manifest](models.json), [feature reuse](reuse.md).
- [Campaign launcher](run-qwen4-server.sh), superseded by the permanent user unit in the [service runbook](../../../docs/local/cix-p1/qwen4-service-runbook.md).
- [Service qualification](service-qualification.json): installed unit throughput, governor check, restart test and runtime checksums.
- [Retained evidence](evidence.tar.gz): request JSON, `llama-bench` JSON, profiler logs, flat `perf` summaries, Vulkan logs, test logs, download and tuning scripts. Large `perf.data` captures stayed on the host.
- [SHA256SUMS](SHA256SUMS) covers the files in this directory.

## Workloads

**Live:** `/completion` on the running server, fixed prompt ("Explain in practical detail how a CPU with big.LITTLE cores can improve language model inference. Give six concrete optimizations and keep the response compact."), 96 tokens, temperature 0, prompt cache on. Three sequential requests after each server start; the first request includes 29 prompt tokens and later requests reuse the cached prefix. The table reports server `predicted_per_second`.

**Target-only:** `llama-bench -p 128 -n 96 -t 8 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ngl 0 -dev none -fa auto`, under `taskset -c 0,1,6-11`, two or three repetitions unless marked.

Model files were warm in page cache. The CPU governor was set to `performance` at runtime; this is not persistent. No thermal data was collected. Each change was screened with three or fewer samples, so differences below about 2% are noise.

## Reproduction

Use the agent build wrapper from the root `AGENTS.md`:

```sh
sudo apt-get install cmake ninja-build ccache libssl-dev libvulkan-dev glslc vulkan-tools spirv-headers
brew install node   # Debian node 20 fails the UI dependency engine check
make agent-configure BUILD_VARIANT=cix-p1-vulkan CMAKE_ARGS='-DGGML_NATIVE=ON -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache'
make agent-build BUILD_VARIANT=cix-p1-vulkan JOBS=12
```

Download the files in [models.json](models.json) at the listed revision and check their SHA-256 values. Install the service with the [runbook](../../../docs/local/cix-p1/qwen4-service-runbook.md).

The full test build stops at `test-x86-quant-dot` on AArch64 (`ggml_vec_dot_ptq1_0_q8_0_generic` is undefined); this predates the campaign. Build named test targets instead. `test-llama-archs -a 'qwen4exp|qwen35moe' -b CPU` and `test-quantize-fns` passed on the final source.

`evidence.tar.gz` keeps the original absolute paths under the host's project run directory. Inspect scripts before reuse.
