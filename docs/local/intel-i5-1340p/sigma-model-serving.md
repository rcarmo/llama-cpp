# Sigma model-serving status

Gemma4-26B-A4B `-it` MXFP4_MOE is the active Sigma service as of 16 December 2026. Its [agentic 128K deployment](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md) uses CPU8/SMT, `ubatch=512`, F16 K/V, Flash Attention off and no MTP.

- Endpoint: `http://192.168.1.70:11434/`. The transient user unit is `llama-gemma4-26b-a4b-mxfp4-moe-128k-agentic.service`; restart policy is not enabled.
- The installed runtime is `/var/home/agent/.local/lib/llama-gemma4-26b-a4b/343c4216e`.
- The target model is `/var/home/agent/workspace/projects/models/gemma-4-26b-base-mxfp4-moe/gemma-4-26B-A4B-it-MXFP4_MOE.gguf`.
- The server uses one 131,072-token slot, 512 MiB prompt cache, CPU-only inference and the embedded Web UI.
- Decode and batch threads are 8 and 16. The CPU masks are `0xff` and `0xffff`; strict binding is enabled. Batch and microbatch are 512.
- Limits are `CPUQuota=800%`, `MemoryMax=24964497408` and `MemorySwapMax=0`.
- MTP is disabled. The downloaded MTP Q8_0 model reduced decode by 42.17% in the isolated screen and changed the token stream.
- Live tool-call continuation reused 60 tokens for the warmed tool turn and 161 tokens for the tool-result turn. The tool-result wall fell from 20.11 s cold to 5.11 s warm, with valid `SPRUCE` output.
- A streaming cancellation released the task in 1.01 s; the next request completed in 1.71 s.
- The live process has zero swap, OOM, OOM-kill and memory-limit events.
- Qwen4-35B-A3B GSQ-RCO is stopped. Its 128K runtime remains installed for rollback at `/var/home/agent/.local/lib/llama-qwen4-sigma/9bfbd1d87`.

The earlier [Inkling production record](../../../benchmarks/intel-1340p/inkling2-cache-serving-20261121/production-20261122/README.md), [Bonsai 2.5 trial](../../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md), [Qwen4 stacked decode deployment](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md), [October status](model-serving-status-20261023.md) and [Gemma/Huihui/Bonsai 2 runbook](gemma-local-provider-runbook.md) are historical or rollback references. They are not active service descriptions.
