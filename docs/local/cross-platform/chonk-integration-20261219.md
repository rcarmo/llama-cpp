# Chonk speculative verifier integration, 19 December 2026

The fork imports Chonk's opt-in verifier-width bucketing and fixes n-gram acceptance accounting when a draft is shortened. The dispatcher is shared across backends. Default verifier widths remain unchanged. See [configuration and trade-offs](../../speculative.md#verifier-buckets).

Source: [V3sr/chonk.cpp at `5459f38`](https://github.com/V3sr/chonk.cpp/tree/5459f38dbd5105e81a12c5896e9b68b7ffcb3a2f), `patches/chonk-v2-sniper-strikes.patch`, MIT. Its repository contains patches against upstream `80ca635e`, not llama.cpp commits with shared ancestry. The portable hunk was adapted to fork master `7e1ba34ac`; the original licence is in [the licence directory](../../../licenses/LICENSE-chonk.cpp).

## Reuse and scope

| Technique | Decision |
|---|---|
| Adaptive suffix ranking and retries (`782255254`, `97d9e8bc1`, `5f4049c10`) | Kept the existing controller and verifier feedback. Truncation happens in the dispatcher after the request cap. Draft probabilities are shortened with the tokens. `ngram-mod` measures acceptance against the offered width. |
| Router-ahead prefetch, concurrent bank fills, and selective prefill streaming | The experimental branch tests one-split transfer lookahead using the fork's [bounded expert staging](gpu-prefill-staging.md). Chonk's selective fills and bank joins remain deferred: the fork's shared LRU banks have different ownership and the CUDA fusion path can read sibling banks. |
| Larger CUDA graph cache and per-bank joins | Deferred. The fork already has graph invalidation and eager fallback. Do not replace those paths or raise the default cache capacity without measuring graph churn and memory. |
| Token-only GPU argmax and compact recurrent rollback | Deferred. The fork's sampler and recurrent-state paths differ. Greedy sampling needs parity on ties, NaNs, bias, penalties and grammar fallback. Recurrent changes need acceptance, rejection, cancellation and state-restore checks on each affected model. |
| Mistral model and router changes | The fork already includes upstream Mistral Le Chonk model support (`78feec062`). That does not qualify the separate NemoChonk GGUF or Chonk-specific rollback kernels. |

The [RTX 3090 receipts](https://github.com/V3sr/chonk.cpp/blob/5459f38dbd5105e81a12c5896e9b68b7ffcb3a2f/docs/receipts/rtx3090_v2_sniper_abba_receipt.json) show that even the repeated baseline moved by 5.74% on warm decode. Use paired measurements on the fork before assigning a speedup to any one CUDA change. Those results do not cover HIP, Metal or Vulkan performance.

## Verification

Linux x86-64, Clang 22.1.8, clean static CPU CMake build. Seven focused CTest checks passed: synthetic model generation, rejection sampling, n-gram cache and lifecycle, adaptive n-gram control, and verifier bucketing off and on. Both bucketing tests exercise probabilistic drafting with the generated model and verify that the per-token probability rows remain aligned. The n-gram test also catches acceptance measured against a discarded suffix.

In the local Zig/Clang shared build, the fixture generator segfaulted and the n-gram lifecycle test aborted. Both failures reproduced with the unchanged `7e1ba34ac` dispatcher linked into that build. The focused suite passed in the static configuration. No GPU build, performance gain, full CI pass, or deployment is claimed.

## Experimental prefill lookahead

`GGML_SCHED_PREFETCH_LOOKAHEAD=1` requires `GGML_SCHED_PREFETCH_EXPERTS` and an explicit `GGML_SCHED_PREFETCH_BUDGET_MIB`. It replaces the legacy staging schedule only for a discrete CUDA backend with a CPU fallback and a single scheduler copy. It considers one full, already pinned host expert tensor for the next same-device split and retains the existing large-batch heuristic. It does not allocate pinned host memory. Pageable weights, evaluation callbacks, the async CPU worker, and denied staging use ordinary copies in this mode. Other backends keep their existing path.

The upload stream writes a ring slot after its previous free event. The consumer stream waits for the upload, copies the bytes to the original scheduler allocation, then releases the slot. Consumers, including fused kernels and CUDA graph replays, retain their original tensor addresses. Decode-cache fills, slot-map writes, CPU misses and placement are unchanged. There is one extra device-to-device copy per admitted lookahead; it may cost more than the upload time it hides.

The static Linux x86-64 CPU build (Zig/Clang 22.1.8) passed all 23 selected CTest checks: 14 CPU-backed lookahead cases and nine existing scheduler, budget and cache-context checks. The lookahead cases cover submission order, F32 and Q8_0 output, both ring allocation failures, copy rejection, release/reuse after a failed split, and fallbacks. They do not model actual CUDA scheduling or fusion. No CUDA device or authorised runner was available for this prototype. On an authorised CUDA runner, build `test-prefetch-lookahead` and run `ctest -V -R 'test-prefetch-lookahead-cuda'` to check F32 and Q8_0 with staging on and off. The CUDA test counts actual staging-to-scheduler copies to rule out a silent fallback. Repeat in fresh processes with `GGML_CUDA_DISABLE_FUSION=1`, `GGML_CUDA_DISABLE_GRAPHS=1`, and both together. These synthetic cases do not replace a fused expert graph test.

Before merging, compare ordinary copies, legacy staging and lookahead on the same host-expert placement. Verify a trace contains admitted lookahead and host-to-device overlap, then compare full request wall time. Include fused gate/up and quantised weights, small decode and CPU misses, repeated CUDA graph launches, cancellation and recovery, and zero-budget and allocation-failure runs. Check peak device and host memory. A useful comparison needs real overlap and a repeatable net gain after the extra device copy. HIP, Metal and Vulkan qualification remains separate.
