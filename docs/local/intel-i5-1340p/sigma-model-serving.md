# Sigma model-serving status

Gemma4-26B-A4B `-it` MXFP4_MOE serves Sigma at 128K. The [production split profile and benchmark](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#production-split-at-128k) were verified on 16 December 2026.

- Endpoint: `http://192.168.1.70:11434/`. Transient user unit: `llama-gemma4-26b-a4b-mxfp4-moe-128k-split.service`. There is no boot enablement or restart policy.
- Runtime: `~/.local/lib/llama-gemma4-26b-a4b/split-67977225d/bin/llama-gemma-zero-copy-server`. The previous split runtime at `split-a5878366d5f0/bin` remains installed for rollback.
- One 131,072-token slot, six Vulkan prefill layers with resident GPU weights, CPU-repacked decode and in-slot append reuse. Embedded Web UI and OpenAI chat/tool calls are enabled.
- Decode/batch threads: 8/16, masks `0xff`/`0xffff`. Batch/microbatch: 512/128. F16 K/V, Flash Attention off, no MTP. Output cap: 4,096 tokens.
- Limits: `CPUQuota=800%`, `MemoryMax=28G`, `MemorySwapMax=0`. Production verification had zero memory-limit hits, swap or OOM.
- [Direct UMA uploads](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#direct-uma-uploads) improved matched cold HTTP throughput by a median 12.55% over the previous split (587 prompt + 64 output, three pairs). Live smoke: 24.49 overall tok/s. Warm tool append, SSE cancellation and recovery passed.
- The [32×32 routed tile](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#routed-3232-tile-screen-17-december) and [conversation snapshots](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#conversation-snapshot-qualification-17-december) failed HTTP performance gates. The active runtime uses the existing tile and only in-slot append reuse.
- CPU rollback: `~/.local/lib/llama-gemma4-26b-a4b/343c4216e/bin/llama-server` with the [CPU rollback configuration](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#cpu-rollback-configuration). Qwen4 remains stopped.

The earlier [Inkling production record](../../../benchmarks/intel-1340p/inkling2-cache-serving-20261121/production-20261122/README.md), [Bonsai 2.5 trial](../../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md), [Qwen4 stacked decode deployment](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md), [October status](model-serving-status-20261023.md) and [Gemma/Huihui/Bonsai 2 runbook](gemma-local-provider-runbook.md) are historical or rollback references. They are not active service descriptions.
