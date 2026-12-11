# Prior-feature reuse checklist

- [x] Feature: native MTP speculative decoding
  - Source: `common/arg.cpp` `draft-mtp`; [K3 parameter sweep](../../qwen-parameter-sweep-20260722/final-report.md)
  - Applicability: the Unsloth release ships a separate Q8_0 MTP GGUF for this model
  - Status: applied
  - Implementation: `--spec-type draft-mtp --spec-draft-n-min 1 --spec-draft-n-max 1`
  - Evidence: depth 1 median 9.232 tok/s versus 9.181 target-only and 7.173 at depth 3 before kernel changes; final 12.141 tok/s with 42/52 accepted drafts

- [x] Feature: K3 service parameter profile (8 workers, Q8_0 K/V, batch 2048/512, prompt cache)
  - Source: [K3 parameter sweep](../../qwen-parameter-sweep-20260722/final-report.md)
  - Applicability: same model family, MTP layout and single-slot interactive use
  - Status: adapted
  - Implementation: 8 workers pinned to the A720 cores; Q8_0 K/V retained after an F16 K/V check
  - Evidence: F16 and Q8_0 K/V within 0.3% decode; 12 workers across A720 and A520 fell to 3.13-4.06 tok/s

- [x] Feature: embedded server Web UI build default
  - Source: `tools/ui`, `scripts/ui-assets.cmake`, root AGENTS.md Web UI policy
  - Applicability: the server is used on the LAN through its Web UI
  - Status: applied
  - Implementation: `LLAMA_BUILD_UI=ON`, UI built from source with Node 26 because the prebuilt bucket returned HTTP 401
  - Evidence: existing asset validation passed with 70 embedded assets; LAN root returned HTTP 200

- [x] Feature: CPU repack dispatch
  - Source: `ggml/src/ggml-cpu/repack.cpp`
  - Applicability: the selector chose 4-row and 8-row repacks on this 128-bit SVE CPU
  - Status: adapted
  - Implementation: commit `37f8eda`, direct kernels for 128-bit SVE
  - Evidence: `--repack 0` measured 9.307 versus 4.945 tok/s with repack; selector change 9.337 tok/s target-only and 11.223 tok/s live

- [x] Feature: ARM BF16 dot product
  - Source: `ggml/src/ggml-cpu/vec.cpp`; existing AVX512, AVX2 and RISC-V BF16 paths
  - Applicability: PLE and indexer projections are BF16 and took about 10% of samples
  - Status: applied
  - Implementation: commit `37f8eda`, AArch64 NEON widening and FMA path
  - Evidence: BF16 share fell from 10.11% to 1.77% of samples; 1,300 randomized cases passed; live median 12.103-12.141 tok/s

- [x] Feature: whole-token CPU profiler
  - Source: `ggml/src/ggml-cpu/whole-token-profile.cpp`
  - Applicability: separates matrix, recurrent and small-operation time on the CPU graph
  - Status: applied
  - Implementation: `GGML_CPU_WHOLE_TOKEN_PROFILE=1` with `perf record`
  - Evidence: matrix work 79-80% of graph wall time; small operations 66-68% idle or synchronizing

- [ ] Feature: direct recurrent-state writes
  - Source: [K3 recurrent report](../../qwen-recurrent-20260721/final-report.md), `GGML_CPU_GDN_DIRECT_STATE`
  - Applicability: Qwen4 uses the gated delta net recurrent layers
  - Status: rejected
  - Implementation: none in the live launcher
  - Evidence: live median fell from 9.232 to 7.214 tok/s

- [ ] Feature: KleidiAI kernels
  - Source: `ggml/src/ggml-cpu/kleidiai`, `GGML_CPU_KLEIDIAI`
  - Applicability: AArch64 host with I8MM and DOTPROD
  - Status: rejected
  - Implementation: separate `cix-p1-kleidiai` build only
  - Evidence: its Q4_K kernels require SME2; target-only 9.195 tok/s; MTP accepted 0/94 drafts and ran at 6.140 tok/s

- [ ] Feature: Vulkan offload and backend fallback
  - Source: [Vulkan deployment](../../../docs/local/cross-platform/vulkan-deployment.md), [target validation](../../../docs/local/cross-platform/vulkan-target-validation.md)
  - Applicability: PanVK exposes the Mali-G720 MC10
  - Status: rejected
  - Implementation: Vulkan backend is built; the live launcher selects `--device none`
  - Evidence: four `MUL_MAT_ID` correctness failures in `test-backend-ops`; 1, 2, 4 and 8 offloaded layers lost the device; 41 layers raised `ErrorOutOfDeviceMemory`

- [ ] Feature: GPU-prefill and CPU-decode handoff
  - Source: [GPU prefill staging](../../../docs/local/cross-platform/gpu-prefill-staging.md), Intel Gemma zero-copy work
  - Applicability: would only help prompt processing on unified memory
  - Status: deferred
  - Implementation: none
  - Evidence: blocked by the Vulkan device-lost result above

- [ ] Feature: memory-mapped, locked and copied model loading
  - Source: `--load-mode` and `llama-bench -lm`
  - Applicability: 35 GB of weights with possible TLB pressure
  - Status: rejected
  - Implementation: default mmap retained
  - Evidence: mmap, mlock, mmap+mlock and none measured 9.927-9.974 tok/s target-only

- [ ] Feature: lower-bit target quantization
  - Source: [K3 quant comparison](../../qwen-quant-comparison-20260722/report.md)
  - Applicability: lower weight traffic per token
  - Status: rejected
  - Implementation: UD-Q2_K_XL kept for comparison only
  - Evidence: target-only 10.272 tok/s but live MTP 10.563 tok/s and prompt 21.761 tok/s, below Q4_K_M

- [ ] Feature: async CPU scheduling and operation fusion
  - Source: [general async CPU](../../../docs/local/cross-platform/general-async-cpu.md), CPU `RMS_NORM+MUL` fusion
  - Applicability: small hyper-connection operations spend most of their capacity waiting
  - Status: deferred
  - Implementation: none
  - Evidence: profile identifies the opportunity; no implementation or measurement in this campaign
