# Qwen4 hybrid placement and hot-expert cache on CIX P1

Date: 6 December 2026. Source: `961ce33`. Trials used the CPU-only runtime and restored the service after every run. After the screening, production switched to UD-IQ4_XS while retaining the verified `37f8eda` runtime and CPU MTP settings.

Evidence and reproduction: [benchmark campaign](../../../benchmarks/cix-p1/qwen4-35b-a3b-hybrid-20261206/README.md).

## Result

- PanVK MTP is correct for the exercised single-token path, but slow: 3.326 tok/s versus 12.130 tok/s for an A720 CPU draft.
- A static Vulkan cache with 16 hot experts per layer uploaded 1,201 MiB. It produced byte-identical text and measured 9.879 tok/s versus 9.858 tok/s for the same 128-token CPU generation. This is no throughput gain.
- The SLRU cache did not help. At 600 MiB it hit 10.57% of decode expert references, uploaded 71,132.64 MiB and ran at 1.315 tok/s. At 2,400 MiB it reached a 67.15% hit rate, uploaded 26,104.45 MiB and ran at 1.705 tok/s.
- Unsloth UD-IQ4_XS was the useful candidate. CPU MTP generated 288 tokens over three distinct prompts at an 11.817 tok/s median, compared with 11.007 tok/s for UD-Q4_K_M. The production fixed 96-token request then qualified at an 11.829 tok/s median with 40/54 accepted drafts.

The production unit is now UD-IQ4_XS with CPU MTP on the eight A720 cores. `qwen4-35b-a3b-iq4-xs` is canonical and the old `qwen4-35b-a3b-q4-k-m` name remains as a compatibility alias.

## What changed

`961ce33` adds three related controls:

1. `--moe-cache-device DEV` selects the accelerator for the profile cache and the SLRU cache. The model API now exposes the selected accelerator without tying it to Vulkan.
2. Static profile packs accept fused `gate_up` expert tensors. Hot experts are weighted and aggregated per expert, which keeps the PanVK decode work on its correct `n=1` `MUL_MAT_ID` path.
3. The SLRU cache can assign CPU-only model layers to a selected GPU or ACCEL backend. Previously it only cached host-resident experts from layers already assigned to a GPU.

The PanVK compatibility guard disables the ballot subgroup matmul feature. Without the guard, speculative decode lost the Mali device. `--no-host` now also prevents the CPU graph compute buffer from taking Vulkan host-buffer ownership; the earlier mixed placement ran near 0.5 tok/s because of that ownership decision.

## Eviction result

Qwen4 selects eight of 256 experts at every MoE layer. The dynamic cache shares a fixed-size SLRU bank across layers with the same tensor layout. A selected expert remains protected after a hit; probation entries are replaced first. The policy also refuses to evict experts selected by the current batch.

The larger cache had a high 67.15% decode hit rate, so the eviction policy itself was active. Performance still fell to 1.705 tok/s because each miss copied a quantized expert slab to unified system memory and then entered the Vulkan compute path. Decode uploaded 26,104.45 MiB for 128 generated tokens. The baseline completed the same generation at 9.858 tok/s.

The static cache avoids repeated upload traffic. It was still neutral because the available GPU work did not replace a sufficiently expensive part of the CPU critical path. Its text output matched the CPU baseline exactly for the controlled request.

## IQ4_XS

Unsloth UD-IQ4_XS uses a 20,516,282,464-byte first shard and the shared 11,520,258,240-byte embedding shard. Both SHA-256 values matched revision `85a51187d937d87d799be9a10fa30732ee31432c`.

The 288-token MTP workload produced:

| Target | Samples (tok/s) | Median |
|---|---:|---:|
| UD-Q4_K_M | 11.048, 9.635, 11.007 | 11.007 |
| UD-IQ4_XS | 11.817, 11.288, 12.333 | 11.817 |

The workload used three different prompts: heterogeneous CPU optimization, cancellation protocol design, and MoE cache policy comparison. Each prompt generated 96 tokens. The MTP acceptance was 35-42 per request, depending on the target response trajectory. No quality, perplexity or reference-logit comparison was run. Production then passed a fixed-prompt qualification at 11.829 tok/s and a Pi `off` smoke.

## Vulkan limits and NPU

PanVK still fails large-batch `MUL_MAT_ID` backend cases and is non-conformant. The accepted configurations are limited to single-token MTP and per-expert hot-cache paths. Full model offload remains rejected.

The firmware reports `NPU0`, but Linux exposes no NPU kernel module or userspace device. `--moe-cache-device` accepts a future ACCEL backend, so this work can be reused if a CIX NPU backend appears. It is not currently testable.

## Decision

Keep UD-IQ4_XS with CPU MTP in production. Do not enable Vulkan MTP, Vulkan static hot-expert residency or SLRU expert caching on PanVK. Retain the verified UD-Q4_K_M unit as the rollback model.
