# Sigma model-serving status

Phi-4-mini-instruct Q4_K_M serves Sigma at `http://192.168.1.70:11434/` under the API alias `phi-4-mini-it`. Gemma4 is stopped and retained for rollback. See the [Phi trial and LAN profile](../../../benchmarks/intel-1340p/phi4-mini-sigma-20261217/README.md).

- Transient user unit: `llama-phi4-mini-it.service`. No boot enablement or restart policy.
- One 131,072-token slot, Iris Xe Vulkan offload, Flash Attention, Q8_0 K/V and a 160 MiB prompt cache. Limits: `CPUQuota=800%`, `MemoryMax=20G`, `MemorySwapMax=0`.
- Last cutover verified the Web UI, alias, slot and a chat response. Peak was 11.78 GiB with zero swap, OOM or memory-limit events. Required tool calling failed in the earlier LAN trial. The longest verified prompt had 8,215 tokens.

## System messages

The built-in Web UI defaults **System Message** to blank. The example text shown while the field is empty is a placeholder. A non-empty value can be saved as the system message for a new conversation. Existing chats can carry their own saved system message. Direct API callers supply a system message in `messages` when needed. Neither Sigma profile adds a default prose instruction. The model chat template adds role markers and can format tool definitions supplied with a request.

## Restore Gemma4

Run the following on Sigma as the service user, when Phi is idle. The launcher checks the current runtime before stopping it and verifies Gemma4 health, context and arguments after starting it.

```sh
~/workspace/tmp/llama-cpp/runs/phi4-mini-return-55f7d88e6/switch.sh rollback
```

This selects `gemma4-26b-a4b-mxfp4-it` at the same endpoint, with the [Web UI cache fix](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#web-ui-cache-fix-17-december) (`55f7d88e6`). Keep `gemma4-ui-preencode-c3aa8d004/bin/` and `gemma4-q5-fileback-9878b561a/backing/` in the run tree. The retained profile uses one 128K slot, three resident Vulkan prefill layers, CPU-repacked decode, F16 K/V, Flash Attention off, CPU8/batch16, batch/microbatch 512/128 and `--conversation-cache-mib 160`. The cap remains 28 GiB with swap disabled. Cross-chat snapshots use a stable `X-Conversation-Id` and admit at most 1,024 retained tokens. `cache_prompt: false` bypasses and invalidates the snapshot for that ID. The [Gemma4 benchmark and rollback notes](../../../benchmarks/intel-1340p/gemma4-base-agentic-20261216/README.md#rollback) retain older builds.

The earlier [Inkling production record](../../../benchmarks/intel-1340p/inkling2-cache-serving-20261121/production-20261122/README.md), [Bonsai 2.5 trial](../../../benchmarks/intel-1340p/bonsai25-ptq1-20261125/README.md), [Qwen4 stacked decode deployment](../../../benchmarks/intel-1340p/qwen4-stacked-decode-20261213/README.md), [October status](model-serving-status-20261023.md) and [Gemma/Huihui/Bonsai 2 runbook](gemma-local-provider-runbook.md) are historical or rollback references. They are not active service descriptions.
