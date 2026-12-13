# Sigma model-serving status

Qwen4-35B-A3B GSQ-RCO is the active Sigma service as of 13 December 2026. Its [stacked CPU decode deployment](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md) runs `9bfbd1d87` with IQ3_S gather and Q6_K, Q8_0 and Q5_K pairing.

- Endpoint: `http://192.168.1.70:11434/`. The transient user unit is `llama-qwen4-sigma-q5pair-cache512-9bfbd.service`; restart policy is not enabled.
- The installed runtime is `/var/home/agent/.local/lib/llama-qwen4-sigma/9bfbd1d87`.
- The server uses one 4096-token slot, 512 MiB prompt cache, CPU target and draft model, MTP1, Vulkan long-prefill handoff and the embedded Web UI. GPU rendering is zero during decode.
- Decode and draft threads are 4. Batch and draft-batch threads are 8. The CPU masks are `0x55` and `0xff`; strict binding is enabled.
- Limits are `CPUQuota=800%`, `MemoryMax=24964497408` and `MemorySwapMax=0`.
- Runtime flags are `GGML_CPU_IQ3_S_GATHER=1`, `GGML_CPU_Q6_PAIR=1`, `GGML_CPU_Q8_PAIR2=1` and `GGML_CPU_Q5_PAIR=1`. The four x86 Vulkan compatibility flags are unset.
- Live 3K/128 replay reused 3,063 prompt tokens, reached 11.5009 tok/s, accepted 58 of 69 MTP drafts and produced the expected output hash. Decode used zero GPU render time, zero swap and zero OOM events.
- The prior `b5d7ebf54` IQ3+Q6+Q8 runtime remains installed for rollback at `/var/home/agent/.local/lib/llama-qwen4-sigma/b5d7ebf54`.

The earlier [Inkling production record](../../../benchmarks/intel-1340p/inkling2-cache-serving-20261121/production-20261122/README.md), [Bonsai 2.5 trial](../../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md), [October status](model-serving-status-20261023.md) and [Gemma/Huihui/Bonsai 2 runbook](gemma-local-provider-runbook.md) are historical. They are not active service descriptions. Use the linked Qwen4 report for the current rollback and post-change checks.
