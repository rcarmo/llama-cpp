# Gemma4 26B-A4B agentic CPU profile on Sigma, 16 December 2026

Sigma runs the instruction-tuned `gemma-4-26B-A4B-it-MXFP4_MOE.gguf` model with one 131,072-token slot, eight CPU workers, `ubatch=512`, CPU MXFP4 repack, F16 K/V, Flash Attention off and no MTP. CPU repack reduced the warmed 512-prompt/64-output whole-request median by 13.88% against the selected no-repack profile. Agentic prompt caching reduced a warmed tool-result continuation from 18.87 s to 5.11 s by reusing 163 prompt tokens.

## Model package

The target comes from `unsloth/gemma-4-26B-A4B-it-GGUF` at revision `c099eb48e663fd284577b04978a94ffccb261841`.

| File | Size | SHA-256 |
|---|---:|---|
| `gemma-4-26B-A4B-it-MXFP4_MOE.gguf` | 16,551,048,928 | `a8908250f2a72a5824382d488158f12b65effa24e6c6b1244e5b4818ac0a1459` |
| `gemma-4-26B-A4B-it-MTP-Q8_0.gguf` | 461,766,816 | `6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b` |

The files are stored in `projects/models/gemma-4-26b-base-mxfp4-moe/`. The main model is active. The MTP file remains an installed comparison artefact but is not active because it failed the retained speed screen.

## Live configuration

- Endpoint: `http://192.168.1.70:11434/`.
- Alias: `gemma4-26b-a4b-mxfp4-it`.
- Service: `llama-gemma4-26b-a4b-mxfp4-moe-128k-agentic.service`.
- Runtime: `/var/home/agent/.local/lib/llama-gemma4-26b-a4b/343c4216e/bin/llama-server`.
- Runtime version: build 13764, commit `343c4216e`, GNU 16.2.1, `-march=native`.
- Context: one 131,072-token slot.
- Threads: 8 decode, 16 batch; masks `0xff` and `0xffff`; strict binding.
- Batch: 512, microbatch: 512.
- K/V: F16, Flash Attention off.
- Prompt cache: 512 MiB; prompt caching enabled for agentic append reuse.
- MTP: off.
- MXFP4 CPU repack: on. The live command omits `--no-repack` and uses the existing x86 8x8 gemv/gemm path.
- GPU: no model offload; this profile is CPU-only.
- Limits: `CPUQuota=800%`, `MemoryMax=24964497408`, `MemorySwapMax=0`.

Qwen4 remains stopped. Its 128K `9bfbd1d87` runtime and model files remain installed for rollback.

## CPU screen

All observations use the same 512 raw prompt tokens, 64 greedy output tokens, `seed=42`, `top_k=1`, `temperature=0`, F16 K/V, one process and zero swap. A process startup is excluded from the timed request.

| Profile | Prompt tok/s | Decode tok/s | Whole median | Exact output hash |
|---|---:|---:|---:|---:|
| 4 workers, ubatch 128, no repack | 10.5850 | 10.3957 | 54.4899 s | `2b616e2b0a098d273053b05d1b002b00618e8078c1453ec4ecfc68bd74285913` |
| 8 workers, ubatch 128, no repack | 10.5153 | 10.8457 | 54.6465 s | same |
| 8 workers, ubatch 256, no repack | 10.9324 | 10.9285 | 52.5999 s | same |
| 8 workers, ubatch 512, no repack | 11.0503 | 10.7611 | 52.1898 s | same |
| 8 workers, ubatch 512, repack | 13.1003 | 10.8757 | 44.9457 s | `5416b0e99ad87c9fbd1384988a0461d98e847d48417e38a43d7921c70df63e17` |

The 8-worker setting improved decode by 4.33% over four workers. `ubatch=256` improved the 8-worker whole request by 3.75%. `ubatch=512` was the selected no-repack whole-request profile. MXFP4 repack then improved warmed prompt throughput by 18.55%, kept decode within 1.06%, and reduced whole-request time by 13.88% against that profile.

Relative to the initial four-worker/128 baseline, repack improved prompt throughput by 23.76%, decode by 4.62% and whole-request time by 17.52%.

## Rejected candidates

| Candidate | Result | Decision |
|---|---:|---|
| MTP depth 3 with the packaged Q8_0 drafter | Decode fell from 10.85 to 6.27 tok/s, -42.17%; output hash changed | Rejected |
| Flash Attention on | Decode fell 1.47%; output hash changed | Rejected |
| Four-block MXFP4 loop unroll | Direct K=2816 dot improved 19.22%; paired 512/64 decode gained only 0.43% with 2/3 positive | Rejected; not published or deployed |
| Exact same-prompt cache replay as a deterministic-replay criterion | Cold output differed from the first cached replay; later cached replays matched each other | Not used as an output-equality gate |

## Kernel profile

An isolated 128K profile with whole-token and expert-I/O instrumentation measured 98.0% of active CPU-thread time in matrix work. `MUL_MAT_ID` used 59.3% of matrix active-thread time and `MUL_MAT` used 40.7%. The dominant MXFP4 MoE tensor is `[2816, 1408, 128]`; its paired Q5_1 down-expert tensor is `[704, 2816, 128]`.

The profile observed 87,116 repeated expert selections, 165,016,338,432 bytes of selected expert ranges and zero invalid IDs. Eight decode workers were pinned to CPUs 0-7. The process recorded zero swap. A direct four-block AVX2/VNNI MXFP4 unroll passed 227 focused backend cases and preserved K=2816/K=4096 outputs, but its whole-model gain was only 0.43%. It was discarded.

The decisive existing feature was CPU repack. The model-specific MXFP4 8x8 layout routes both prompt and decode matrix work through the x86 repacked gemm/gemv kernels. The live repack process peaked at 21.83 GiB, below the 23.25 GiB limit, with zero memory-limit events.

The accepted cache use is incremental agentic append. It is not advertised as an exact same-prompt replay oracle for this recurrent model.

## Agentic cache qualification

A forced `get_fixture(id="blue")` call was followed by a tool-result turn containing `{"value":"SPRUCE"}`. The first request was cold and the second was a repeated turn with prompt-cache reuse.

| Live pair | Tool wall | Tool-result wall | Tool cache | Tool-result cache | Result |
|---:|---:|---:|---:|---:|---|
| Cold repack | 16.755 s | 18.865 s | 0 | 0 | Valid `SPRUCE` |
| Warm repack | 11.264 s | 5.106 s | 60 | 163 | Valid `SPRUCE` |

Across three counterbalanced semantic pairs, repack improved the cold tool-result median by 5.84%. The warmed result median changed by +0.96%, which is neutral at this sample size, and all warmed runs reused 163 prompt tokens. All tool calls selected `get_fixture(id="blue")`, and every result contained `SPRUCE`.

A short streaming cancellation test aborted a 512-token tool-call stream after five events. The server released the cancelled task and completed an independent recovery request. The measured cancellation-to-release interval was 1.01 s and the follow-up completed in 1.71 s. Server logs recorded the cancel task and slot release.

## 128K qualification

The slot reports `n_ctx=131072`. The embedded UI returns HTTP 200. The repack process reached 21.83 GiB peak, below the 23.25 GiB cgroup limit, with zero swap, OOM, OOM-kill and memory-limit events. Host memory availability remained about 17 GiB after the live verification.

The preflight did not test a prompt near 128K capacity. It verifies the configured slot, model load, UI, generation, agentic append cache, cancellation and resource limits. Near-capacity prompt quality and latency remain unmeasured for this model.

## Rollback

Keep these installed assets for rollback:

- Gemma 4K profile: rerun the same runtime and model with `-c 4096`, `-ub 512`, CPU8, `--cache-prompt` and `--cache-ram 512`.
- Qwen4 128K: `/var/home/agent/.local/lib/llama-qwen4-sigma/9bfbd1d87/bin/llama-server`, with the retained 128K Qwen source/runtime configuration.

For the repack rollback, stop `llama-gemma4-26b-a4b-mxfp4-moe-128k-agentic.service`, then start the same command with `--no-repack`. The exact model, 128K slot, worker, batch, cache, Flash Attention and MTP settings remain unchanged. Verify `/health`, `/slots`, the embedded UI, `n_ctx=131072`, one tool call, one tool-result continuation, zero swap and zero OOM events before declaring rollback complete. A 4K fallback can additionally restore `-c 4096`; it is a separate rollback state.
