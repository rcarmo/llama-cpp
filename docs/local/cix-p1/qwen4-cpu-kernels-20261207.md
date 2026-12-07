# Qwen4 CPU kernels and build settings on CIX P1 - 7 December 2026

Prompt processing on the eight Cortex-A720 cores is now 1.9x faster and MTP decode is 9-13% faster, from five ggml-cpu commits, an explicit Armv9.2/Cortex-A720 build and a larger ubatch. The runtime `08345f0` was deployed to `llama-qwen4-cix-p1.service` on 7 December 2026.

| Measurement (8 A720 threads, UD-IQ4_XS, Q8_0 K/V) | Baseline | Final | Change |
|---|---:|---:|---:|
| `llama-bench` pp512 | 28.50 | 54.01 | +90% |
| `llama-bench` tg16 (no MTP) | 11.39 | 11.76 | +3.3% |
| `llama-bench` tg16 at depth 1024 | 10.99 | 11.54 | +5.1% |
| Server, MTP, 2471-token prompt, prompt tok/s | 23.87 | 43.32 | +81% |
| Server, MTP, 96-token answers, decode median tok/s | 11.88 | 13.43 | +13% |
| Server, MTP, decode after the 2471-token prompt | 9.37 | 12.57 | +34% |

Baselines: `llama-bench` rows use source `c99bb48` built with the previous flags (OpenMP, `GGML_NATIVE=ON`); server rows use the installed production runtime `37f8eda`. Final: source `08345f0` built with [build.sh](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/build.sh).

Evidence: [benchmark directory](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/README.md). Feature reuse: [checklist](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reuse.md).

## Hardware and software

- CIX P1: 8x Cortex-A720 (CPUs 0, 1, 6-11), 4x Cortex-A520 (CPUs 2-5), 128-bit SVE2, I8MM, BF16, DOTPROD, no SME. 62 GiB RAM.
- Armbian 26.11.5 trixie, kernel 6.18.65-current-cix-p1, GCC 14.2.0, CMake 3.31.6.
- Model: Unsloth Qwen4-35B-A3B UD-IQ4_XS (IQ4_XS gate/up experts, Q4_K down experts, Q5_K/Q8_0/Q6_K dense tensors) with the Q8_0 MTP head, as in the [hybrid report](qwen4-hybrid-20261206.md).
- Governor `schedutil`. Thermal data was not collected. The production service was stopped during measurements and restarted afterwards.

## Where the time went

- **Decode is memory-bound.** A decode token reads 2.53 GiB of weights (dense tensors plus 8 of 256 experts). An 8-thread NEON read benchmark reached 40.2 GB/s (21.2 GB/s on one core, saturated at 2-4 cores). The matmuls already moved about 39 GB/s, so a faster Q8_0 GEMV kernel cannot help decode. The target-only ceiling is about 14.7 tok/s.
- **Decode overhead outside matmul** was about 20 ms of 88 ms per token: barriers between about 2,000 graph nodes, single-threaded GET_ROWS of the 2 MiB recurrent states (31 layers), single-threaded CONCAT, small element-wise ops.
- **Attention with Q8_0 K/V** used the per-query loop: the fast split-KV and tiled paths only accept F16/F32 K/V. Each of the 8 query heads sharing a KV head re-read and re-dequantized the same rows. The live service profile showed `ggml_vec_dot_q8_0_q8_0` at 25%, mostly from attention. Qwen4 QSA caps attention at the top 2048 cells, so this cost stops growing beyond about 2K context.
- **Prefill was compute-bound in 1-row x 1-column dots.** Q5_K and IQ4_XS had no I8MM path, MUL_MAT_ID always used single-column dots, and the fork's tiled K-quant GEMM only had x86 kernels.
- **F16 K/V is not an alternative:** pp2048 23.07 against 26.58 tok/s with Q8_0, and tg32 at depth 4096 10.45 against 10.37.

## Changes

| Commit | Change | Isolated effect |
|---|---|---|
| `9f65eb5` | GET_ROWS splits few wide rows into column chunks; CONCAT splits all rows, not only dim 2; `svcntb()` instead of the exported `ggml_cpu_get_sve_cnt()` PLT call in SVE dots | with `34f6414`: pp2048 26.58 -> 29.89, tg32 11.38 -> 11.79 |
| `34f6414` | AArch64 I8MM 2x2 Q5_K dot; the CPU reference path forces 1-row dots so tests compare 2-row kernels against 1-row kernels | see above |
| `0c842d4` | GQA flash attention for Q8_0 K/V: one work item per KV head, query-token tile and KV range; shared K rows and V dequant; tiles of 16 live positions; KV split with partial reduction for decode. `GGML_CPU_FA_Q8_GQA=0` disables it | same binary: pp2048 30.76 -> 33.51, tg32 at d4096 10.71 -> 11.20 |
| `cdb278d` | AArch64 I8MM 2x2 IQ4_XS dot; MUL_MAT_ID pairs the tokens of an expert for 2x2 kernels | pp512 34.39 -> 36.55 |
| `08345f0` | AArch64 I8MM microtile for the tiled K-quant/IQ matmul (USMMLA on row pairs interleaved by the repack hooks) | same binary, `GGML_CPU_TILED_MM=0/1`: pp512 36.46 -> 54.17 |

The tiled microtile, GQA attention and 2x2 kernels are AArch64 code. The x86 tiled kernels already exist. GET_ROWS and CONCAT threading apply to every architecture. The GQA attention structure would also help x86 with a port of its three NEON helpers (Q8_0 dot, Q8_0 row dequant, P*V block); that was not done or measured.

## Build settings

The production runtime was built with `GGML_NATIVE=ON`. On this mixed A720/A520 SoC, GCC 14 resolves `-mcpu=native` to `generic-armv8-a+dotprod+i8mm+bf16+sve2+...`: the extensions are on, but the base architecture is Armv8 and scheduling is generic. The final build names the target instead:

| Setting | Value | Reason |
|---|---|---|
| `GGML_NATIVE` | `OFF` | Avoids the generic-Armv8 resolution above |
| `GGML_CPU_ARM_ARCH` | `armv9.2-a+sve2+fp16` | Armv9.2 with SVE2, I8MM, BF16, DOTPROD and FP16 vector arithmetic; the A520 cores implement the same ISA |
| `CMAKE_C_FLAGS`, `CMAKE_CXX_FLAGS` | `-mtune=cortex-a720` | A720 scheduling |
| `GGML_OPENMP` | `ON` | See the threading results below |
| `GGML_VULKAN` | `OFF` | PanVK is rejected for this model (5 and 6 December reports) |
| `LLAMA_BUILD_UI`, `LLAMA_USE_PREBUILT_UI` | `ON`, `OFF` | Fork default; the prebuilt UI bucket returns HTTP 401, so Node 26 from Homebrew builds it |
| Compiler launcher | `ccache` | Each agent build variant has its own ccache directory, so a new variant compiles cold |

The resulting compile line for the ARM kernels is `-mtune=cortex-a720 -O3 -march=armv9.2-a+sve2+fp16`. Against the native flags it measured pp512 37.58 against 36.46 tok/s with the tiled path off, and equal results (within 0.2%) with it on and for decode. A cold build of `llama-server`, `llama-bench`, `llama-completion`, `llama-perplexity` and `test-backend-ops` takes 122-254 s on 12 cores.

Use [build.sh](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/build.sh); it runs the agent wrapper with the variant `cix-p1-a720`.

## Threading

| Configuration | tg32 median, 5 samples x 2 rounds |
|---|---:|
| OpenMP, unbound | 11.84 |
| OpenMP, `OMP_PROC_BIND=true` with A720 places | 11.82 |
| ggml threadpool, `--cpu-mask 0xFC3 --cpu-strict 1` | 12.02 |

The ggml threadpool (`GGML_OPENMP=OFF`) decoded 1.5% faster in `llama-bench`, but it is not usable for the service:

- Without strict CPU pinning and with `--poll 0`, sleeping workers wake next to the waker, two threads share a core, and every spin barrier waits a scheduler slice. Decode fell to 0.4-1.9 tok/s; with the default `--poll 50` one depth run collapsed to near zero. 93.6% of samples were in `ggml_barrier`.
- With an MTP draft, `llama-server` runs a separate pool per context (target, draft and their batch pools). They oversubscribe the eight cores: MTP generation measured 1.7-2.2 tok/s with every pinning combination tried. OpenMP shares one thread team across contexts.

The production `--poll 0` is harmless only because OpenMP ignores it.

## Validation

- `test-backend-ops` against the CPU reference path: 4,161 MUL_MAT, MUL_MAT_ID, GET_ROWS and CONCAT cases and 372 Q8_0 FLASH_ATTN_EXT cases pass on the final build.
- Each new kernel was checked with a planted bug: Q5_K doubled sum failed 33/85 cases, IQ4_XS 21/49 MUL_MAT and 3/4 MUL_MAT_ID, the attention output scale 255/372, the tiled bias term 34/118.
- [kernel-error.c](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/kernel-error.c) compares each kernel with the reference path on model-sized shapes:

| Kernel | Max abs error / max reference | NMSE |
|---|---:|---:|
| Q5_K, 2048x1024, n = 2 (2x2 I8MM) and n = 64 (tiled) | 2.1e-7, 2.4e-7 | 1.8e-14, 2.0e-14 |
| IQ4_XS, n = 2 and n = 64 | 1.4e-7, 1.1e-7 | 4.7e-15, 6.5e-15 |
| Q8_0 GQA attention, KV 2048, 1 and 64 queries | 1.9e-6, 1.5e-6 | 1.1e-12, 5.6e-13 |

- Greedy text from the optimized build was bit-identical across OpenMP and ggml-threadpool builds, but differs from the baseline after a few words.
- Model-level KL divergence against the baseline (4 x 512 tokens of repository docs): mean 0.065, median 0.0044, same top token 91.9%, PPL ratio 1.017 +/- 0.018. The baseline is deterministic (KLD 0 across thread counts and ubatch sizes), but each float-reordering change alone gives the same magnitude: the attention kernel alone 0.054, the Q5_K kernel alone 0.063, while the bit-exact GET_ROWS/CONCAT/`svcntb` changes give 0. With kernel errors at float32 rounding, this is the model amplifying rounding differences (MoE routing near ties), not a kernel defect. No task-quality evaluation was run.

## Rejected or not kept

| Candidate | Result |
|---|---|
| F16 K/V cache | pp2048 23.07 vs 26.58 tok/s; decode equal |
| `GGML_OPENMP=OFF` for the service | see Threading |
| Barrier-free MUL_MAT with per-thread src1 copies (ggml threadpool only) | correct, 1.2% slower decode; removed before commit |
| Re-enabling llamafile sgemm on I8MM | pp512 50.39 vs 54.27; with only its F32/BF16 GEMMs 54.59 vs 54.23 (noise). Upstream's `#undef GGML_USE_LLAMAFILE` for SVE/I8MM stays |
| `OMP_PROC_BIND` pinning | 11.82 vs 11.84 tok/s |

## Service settings

The unit options were re-swept with the new runtime (service stopped, same 8 A720 cores):

| Setting | Values tried | Result | Chosen |
|---|---|---|---|
| `--ubatch-size` (batch 2048) | 256, 512, 1024, 2048 | pp2048 51.26, 51.66, 52.72, 52.84 tok/s | 1024: +2% prefill, smaller compute buffer than 2048 |
| `--spec-draft-n-max` (MTP depth) | 1, 2 | 128-token decode 13.01-13.55 vs 9.41-10.44 tok/s; acceptance 54-57/69-72 vs 63-69/113-126 | 1, unchanged |
| Threading | OpenMP, ggml threadpool | see Threading | OpenMP, unchanged |
| K/V cache type | Q8_0, F16 | see Where the time went | Q8_0, unchanged |

All other options in the [runbook](qwen4-service-runbook.md#unit-file) are unchanged; `--poll 0` has no effect under OpenMP.

## Deployment

Deployed on 7 December 2026 at 22:06 UTC:

1. Built with [build.sh](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/build.sh) (variant `cix-p1-a720`, source `08345f0`).
2. Pinned the runtime to `~/.local/lib/llama-qwen4/08345f0` and pointed `current` at it. `37f8eda` is kept for rollback.
3. Changed `--ubatch-size 512` to `1024` in the installed unit (backup `llama-qwen4-cix-p1.service.bak-37f8eda-ub512-*`) and restarted it.

Qualification on the live service ([service-qualification.json](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/service-qualification.json)):

| Check | Before (`37f8eda`, ub 512) | After (`08345f0`, ub 1024) |
|---|---|---|
| Fixed 96-token request, decode, 3 samples | 11.790, 11.837, 11.829 (median 11.829) | 12.894, 12.934, 12.933 (median 12.933, +9.3%) |
| Draft acceptance on that request | 40/54 | 40/54 |
| 2471-token prompt, prompt tok/s | 23.87 (trial server) | 43.79 |
| `The capital of France is` | ` Paris.` | ` Paris. The capital` |
| Web UI over the LAN (gzip) | HTTP 200 | HTTP 200 |
| Aliases | both | both |
| Worker affinity | `0-1,6-11` | `0-1,6-11` |

The installed unit runs `--ctx-size 131072`; the repository copy said 32768. The repository copy now matches the installed unit. Pi's `local-qwen4` registration still declares a 32768-token context window and was not changed.

## Next work

- Q8_0 prefill: the dense Q8_0 tensors are now the largest prefill cost (27% of samples) through 2x2 `vec_dot`. They do not fit the tiled format (one FP16 scale per 32 values); a 4x4 I8MM kernel or a Q8_0 tiled variant is the next candidate.
- Decode: avoid the per-token copy of the recurrent states (62 MiB read and written per token), and fuse the MoE weighted-sum chain (one MUL and seven ADD nodes per layer).
- Port the GQA attention helpers to AVX2 and measure on the Intel hosts.
