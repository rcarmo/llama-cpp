# Sigma model-serving status

Gemma4-26B-A4B `-it` MXFP4_MOE serves Sigma at 128K. The [production split profile and benchmark](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#production-split-at-128k) were verified on 17 December 2026.

- Endpoint: `http://192.168.1.70:11434/`. Transient user unit: `llama-gemma4-26b-a4b-mxfp4-moe-128k-split.service`. There is no boot enablement or restart policy.
- Runtime: `~/.local/lib/llama-gemma4-26b-a4b/split-77abf824b/bin/llama-gemma-zero-copy-server`. The previous default-on snapshot release at `split-5a56ac233/bin` remains installed for rollback.
- One 131,072-token slot, three Vulkan prefill layers with resident GPU weights, CPU-repacked decode and in-slot append reuse. Embedded Web UI and OpenAI chat/tool calls are enabled.
- Decode/batch threads: 8/16, masks `0xff`/`0xffff`. Batch/microbatch: 512/128. F16 K/V, Flash Attention off, no MTP. Output cap: 4,096 tokens.
- Limits: `CPUQuota=800%`, `MemoryMax=28G`, `MemorySwapMax=0`. Production verification had zero memory-limit hits, swap or OOM.
- [Direct UMA uploads](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#direct-uma-uploads) improved matched cold HTTP throughput by a median 12.55% over the previous split (587 prompt + 64 output, three pairs). Live smoke: 24.49 overall tok/s. Warm tool append, SSE cancellation and recovery passed.
- [Snapshots and 32×32 routed MMQ](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#production-snapshot-and-tile-profile-17-december): `--conversation-cache-mib 160` and `GGML_VK_GEMMA_MMQ_TILE_32=1`. Eligible requests with a stable `X-Conversation-Id` use snapshots by default, including requests from the Web UI. `cache_prompt: false` bypasses and invalidates the snapshot for that ID. Requests without an ID do not use snapshots.
- [Demand-zero K/V restore](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#demand-zero-kv-restore) cut median paired snapshot-hit HTTP latency by 73.5%. Live restore reused 139 of 140 tokens in 0.499 s.
- CPU rollback: `~/.local/lib/llama-gemma4-26b-a4b/343c4216e/bin/llama-server` with the [CPU rollback configuration](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#cpu-rollback-configuration). Qwen4 remains stopped.

The earlier [Inkling production record](../../../benchmarks/intel-1340p/inkling2-cache-serving-20261121/production-20261122/README.md), [Bonsai 2.5 trial](../../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md), [Qwen4 stacked decode deployment](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md), [October status](model-serving-status-20261023.md) and [Gemma/Huihui/Bonsai 2 runbook](gemma-local-provider-runbook.md) are historical or rollback references. They are not active service descriptions.
