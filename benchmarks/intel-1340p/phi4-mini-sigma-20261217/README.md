# Phi-4-mini-instruct on Sigma, 17 December 2026

Phi-4-mini-instruct Q4_K_M took over Sigma’s LAN endpoint at `http://192.168.1.70:11434/` after a temporary return to Gemma4. The current [service status and Gemma4 rollback](../../../docs/local/intel-i5-1340p/sigma-model-serving.md) describe the active profile.

## Model and test method

- [Pinned GGUF](https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF/resolve/7ff82c2aaa4dde30121698a973765f39be5288c0/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf): `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf`, 2,491,874,688 bytes. SHA-256: `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2`.
- Intel i5-1340P and Iris Xe. The upstream model specifies 131,072-token native LongRoPE. The runtime warned that Phi sliding-window attention was disabled.
- Each timing row is the median of three SSE requests: 34 input tokens, 128 generated tokens, zero reused. Throughput includes full HTTP wall time. Time to first token is measured at the client. The rows use different context sizes and runtime bundles; they do not isolate the effect of Vulkan.

| Profile | Full HTTP tok/s | First token | Peak cgroup memory |
|---|---:|---:|---:|
| CPU8, 4K initial trial (`343c4216e`) | 15.48 | 0.505 s | 1.82 GiB |
| CPU8, 4K retest (same runtime and fixture) | 15.21 | 0.586 s | 3.71 GiB |
| Vulkan, 128K, Flash Attention and Q8_0 K/V | 11.21 | 0.328 s | 11.70 GiB |

Both CPU trials left Gemma4 running and recorded zero swap, OOM and memory-limit events. The four CPU quality checks used no system message. Instruction following, JSON extraction and history recall passed; the arithmetic response was `21` instead of `24` in both runs. The Vulkan profile is not a short-prompt decode speedup over the measured CPU profile.

## 128K profile and limits

The first Q8_0 K/V startup attempt alongside Gemma4 was killed at the 11 GiB trial cap. A Q4_0 K/V canary reached readiness within that cap. After Gemma4 stopped, the Q8_0 K/V profile passed with a separate 20 GiB cap and no swap. It used the retained Vulkan runtime with coherent UMA uploads, full Vulkan layer offload, Flash Attention, one 131,072-token slot, batch/microbatch 512/128 and a 160 MiB prompt cache. The dense Phi model does not use Gemma4’s routed MoE kernels or split Vulkan-to-CPU K/V handoff.

The longest verified request used 8,215 prompt tokens and took 128.30 s over HTTP. Its continuation returned the correct label in a sentence instead of a bare word and reused 8,217 of 8,226 prompt tokens in 2.07 s. A filled 128K slot was not tested. The LAN Web UI and SSE passed. A `tool_choice: required` fixture returned ordinary text, with no tool call. The first LAN run peaked at 13.95 GiB after API checks. The final return to Phi peaked at 11.78 GiB through the cutover smoke. Both LAN runs recorded zero swap, OOM and memory-limit events.

Local evidence on Sigma is under `~/workspace/tmp/llama-cpp/runs/`: `phi4-mini-http-343c4216e/` and `phi4-mini-recheck-343c4216e/` contain the CPU results; `phi4-mini-128k-67977225d/` contains Vulkan timing and long-context checks; `phi4-mini-return-55f7d88e6/` contains the final cutover and the launcher for restoring the patched Gemma4 configuration.
