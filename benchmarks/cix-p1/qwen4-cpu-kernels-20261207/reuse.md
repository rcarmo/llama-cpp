# Prior-feature reuse checklist

- [x] Feature: tiled K-quant/IQ matmul framework
  - Source: `ggml/src/ggml-cpu/tiled/` (x86 AVX2/AVX512-VNNI microtiles, unpackers, MUL_MAT_ID driver)
  - Applicability: prompt batches on IQ4_XS, Q4_K, Q5_K and Q6_K weights were running per-row `vec_dot` on AArch64
  - Status: adapted
  - Implementation: `08345f0` adds an I8MM microtile and repack hooks; unpackers, windowing, narrow path and MUL_MAT_ID driver are reused unchanged
  - Evidence: same binary pp512 36.46 -> 54.17 tok/s; 3715 MUL_MAT/MUL_MAT_ID cases; bias mutation fails 34/118

- [x] Feature: 128-bit SVE repack dispatch (direct dot kernels instead of repacked GEMV)
  - Source: `37f8eda`, `ggml/src/ggml-cpu/repack.cpp`
  - Applicability: decides which kernels run on this core
  - Status: applied
  - Implementation: kept; the new 2x2 and tiled kernels work on the direct layout
  - Evidence: decode stayed at or above the previous rate in every series (results.csv)

- [x] Feature: flash-attention split-KV partials and tiled paths
  - Source: `ggml_compute_forward_flash_attn_ext_f16`, `ggml_flash_attn_ext_reduce_partials` in `ops.cpp`
  - Applicability: the fast paths only accept F16/F32 K/V; the service uses Q8_0 K/V
  - Status: adapted
  - Implementation: `0c842d4` reuses the online-softmax, sink and output-layout semantics and the partial-reduction scheme in a Q8_0 GQA path; the F16/F32 paths are unchanged
  - Evidence: 372 Q8_0 FLASH_ATTN_EXT cases; same binary pp2048 30.76 -> 33.51, tg32 at d4096 10.71 -> 11.20

- [x] Feature: I8MM 2-row kernels (Q4_K, Q6_K, Q8_0)
  - Source: `ggml/src/ggml-cpu/arch/arm/quants.c`
  - Applicability: template for the missing Q5_K and IQ4_XS kernels
  - Status: adapted
  - Implementation: `34f6414` (Q5_K), `cdb278d` (IQ4_XS and MUL_MAT_ID pairing)
  - Evidence: mutation tests 33/85 and 21/49 + 3/4 failures; kernel error 1-2e-7

- [x] Feature: CPU reference mode in test-backend-ops (`ggml_backend_cpu_set_use_ref`)
  - Source: `tests/test-backend-ops.cpp`, `ggml-cpu.c`
  - Applicability: CPU-only correctness checks
  - Status: adapted
  - Implementation: `34f6414` makes the reference path use 1-row dots, so the 2-row kernels are compared against the 1-row kernels
  - Evidence: Q5_K mutation detected only after this change

- [x] Feature: whole-token profiler and perf workflow
  - Source: `GGML_CPU_WHOLE_TOKEN_PROFILE`, 5 December campaign
  - Applicability: per-op decode and prefill attribution
  - Status: applied
  - Implementation: used for the baseline and depth profiles
  - Evidence: report "Where the time went"

- [x] Feature: RMS_NORM+MUL CPU fusion hook
  - Source: `ggml_cpu_try_fuse_ops`
  - Applicability: place for new small-op fusions
  - Status: deferred
  - Implementation: none
  - Evidence: MoE weighted-sum chain measured about 0.8 ms/token; left as next work

- [x] Feature: async CPU scheduler
  - Source: `--sched-async-cpu`, `docs/local/cross-platform/general-async-cpu.md`
  - Applicability: overlaps CPU work with another backend
  - Status: not applicable
  - Implementation: none
  - Evidence: the service is CPU-only; there is no second backend to overlap

- [x] Feature: KleidiAI and llamafile sgemm
  - Source: `GGML_CPU_KLEIDIAI`, `ggml/src/ggml-cpu/llamafile/`
  - Applicability: alternative AArch64 GEMMs
  - Status: rejected
  - Implementation: none
  - Evidence: KleidiAI 6.140 tok/s with 0/94 drafts (5 December); llamafile on I8MM pp512 50.39 vs 54.27, F32/BF16-only 54.59 vs 54.23 (noise)

- [x] Feature: ggml threadpool (`GGML_OPENMP=OFF`) and CPU masks
  - Source: `cix-p1-noomp` variant, `--cpu-mask`/`--cpu-strict`
  - Applicability: lower barrier overhead than libgomp
  - Status: rejected for the service
  - Implementation: none
  - Evidence: +1.5% decode in llama-bench with strict pinning; stalls with `--poll 0` unpinned; MTP server 1.7-2.2 tok/s with per-context pools

- [x] Feature: Vulkan/PanVK placement and hot-expert caches
  - Source: 5 and 6 December campaigns
  - Applicability: offload
  - Status: not applicable
  - Implementation: none
  - Evidence: rejected in the earlier campaigns; not re-tested
