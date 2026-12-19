# Chonk speculative verifier integration, 19 December 2026

The fork imports Chonk's opt-in verifier-width bucketing and fixes n-gram acceptance accounting when a draft is shortened. The dispatcher is shared across backends. Default verifier widths remain unchanged. See [configuration and trade-offs](../../speculative.md#verifier-buckets).

Source: [V3sr/chonk.cpp at `5459f38`](https://github.com/V3sr/chonk.cpp/tree/5459f38dbd5105e81a12c5896e9b68b7ffcb3a2f), `patches/chonk-v2-sniper-strikes.patch`, MIT. Its repository contains patches against upstream `80ca635e`, not llama.cpp commits with shared ancestry. The portable hunk was adapted to fork master `7e1ba34ac`; the original licence is in [the licence directory](../../../licenses/LICENSE-chonk.cpp).

## Reuse and scope

| Technique | Decision |
|---|---|
| Adaptive suffix ranking and retries (`782255254`, `97d9e8bc1`, `5f4049c10`) | Kept the existing controller and verifier feedback. Truncation happens in the dispatcher after the request cap. Draft probabilities are shortened with the tokens. `ngram-mod` measures acceptance against the offered width. |
| Router-ahead prefetch, concurrent bank fills, and selective prefill streaming | Deferred. Chonk's implementation depends on its CUDA cache state, bank ownership and host staging. Port against the fork's pluggable cache placement (`961ce33a3`), CPU miss execution and [bounded expert staging](gpu-prefill-staging.md). Test read-after-fill ordering with fusion enabled and disabled, memory bounds, allocation failure and CPU fallback. |
| Larger CUDA graph cache and per-bank joins | Deferred. The fork already has graph invalidation and eager fallback. Do not replace those paths or raise the default cache capacity without measuring graph churn and memory. |
| Token-only GPU argmax and compact recurrent rollback | Deferred. The fork's sampler and recurrent-state paths differ. Greedy sampling needs parity on ties, NaNs, bias, penalties and grammar fallback. Recurrent changes need acceptance, rejection, cancellation and state-restore checks on each affected model. |
| Mistral model and router changes | The fork already includes upstream Mistral Le Chonk model support (`78feec062`). That does not qualify the separate NemoChonk GGUF or Chonk-specific rollback kernels. |

The [RTX 3090 receipts](https://github.com/V3sr/chonk.cpp/blob/5459f38dbd5105e81a12c5896e9b68b7ffcb3a2f/docs/receipts/rtx3090_v2_sniper_abba_receipt.json) show that even the repeated baseline moved by 5.74% on warm decode. Use paired measurements on the fork before assigning a speedup to any one CUDA change. Those results do not cover HIP, Metal or Vulkan performance.

## Verification

Linux x86-64, Clang 22.1.8, clean static CPU CMake build. Seven focused CTest checks passed: synthetic model generation, rejection sampling, n-gram cache and lifecycle, adaptive n-gram control, and verifier bucketing off and on. Both bucketing tests exercise probabilistic drafting with the generated model and verify that the per-token probability rows remain aligned. The n-gram test also catches acceptance measured against a discarded suffix.

In the local Zig/Clang shared build, the fixture generator segfaulted and the n-gram lifecycle test aborted. Both failures reproduced with the unchanged `7e1ba34ac` dispatcher linked into that build. The focused suite passed in the static configuration. No GPU build, performance gain, full CI pass, or deployment is claimed.
