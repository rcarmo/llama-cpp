# Sigma model-serving status

Qwen4-35B-A3B GSQ-RCO is the active Sigma service as of 13 December 2026. Its [stacked CPU decode deployment](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md) runs IQ3_S gather and Q6_K, Q8_0 and Q5_K pairing. The current default branch merge is `36e882f16`; the installed implementation commit is `343c4216e`.

- Endpoint: `http://192.168.1.70:11434/`. The transient user unit is `llama-qwen4-sigma-q5pair-cache512-128k-343c.service`; restart policy is not enabled.
- The installed runtime is `/var/home/agent/.local/lib/llama-qwen4-sigma/343c4216e`.
- The server uses one 131,072-token slot, 512 MiB prompt cache, CPU target and draft model, MTP1, Vulkan long-prefill handoff and the embedded Web UI. GPU rendering is zero during decode.
- Decode and draft threads are 4. Batch and draft-batch threads are 8. The CPU masks are `0x55` and `0xff`; strict binding is enabled.
- Limits are `CPUQuota=800%`, `MemoryMax=30064771072` (28 GiB) and `MemorySwapMax=0`. The higher ceiling avoids sustained memory-limit reclaim at 128K; the 23.25 GiB ceiling hit its limit repeatedly.
- Runtime flags are `GGML_CPU_IQ3_S_GATHER=1`, `GGML_CPU_Q6_PAIR=1`, `GGML_CPU_Q8_PAIR2=1` and `GGML_CPU_Q5_PAIR=1`. The four x86 Vulkan compatibility flags are unset.
- A live 3,067-token Vulkan-prefill request handed off 156,376,048 bytes and generated 32 tokens at CPU decode with MTP 14/16. Decode used zero GPU render time. The cgroup recorded zero swap, OOM events and memory-limit events after cutover.
- The prior 4K `9bfbd1d87` IQ3+Q6+Q8+Q5 runtime remains installed for rollback at `/var/home/agent/.local/lib/llama-qwen4-sigma/9bfbd1d87`.

The earlier [Inkling production record](../../../benchmarks/intel-1340p/inkling2-cache-serving-20261121/production-20261122/README.md), [Bonsai 2.5 trial](../../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md), [October status](model-serving-status-20261023.md) and [Gemma/Huihui/Bonsai 2 runbook](gemma-local-provider-runbook.md) are historical. They are not active service descriptions. Use the linked Qwen4 report for the current rollback and post-change checks.
