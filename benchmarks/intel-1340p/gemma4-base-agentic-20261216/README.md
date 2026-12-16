# Gemma4 26B-A4B agentic CPU profile on Sigma, 16 December 2026

Sigma runs the instruction-tuned `gemma-4-26B-A4B-it-MXFP4_MOE.gguf` model with one 131,072-token slot, eight CPU workers, `ubatch=512`, F16 K/V, Flash Attention off and no MTP. The retained profile reduced the frozen 512-prompt/64-output whole-request median by 4.22% against the initial four-worker baseline. Agentic prompt caching reduced a warmed 166-token tool-result continuation from 20.11 s to 5.11 s by reusing 161 prompt tokens.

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
- GPU: no model offload; this profile is CPU-only.
- Limits: `CPUQuota=800%`, `MemoryMax=24964497408`, `MemorySwapMax=0`.

Qwen4 remains stopped. Its 128K `9bfbd1d87` runtime and model files remain installed for rollback.

## CPU screen

All observations used the same 512 raw prompt tokens, 64 greedy output tokens, `seed=42`, `top_k=1`, `temperature=0`, F16 K/V, `--no-repack`, one process and zero swap. A process startup is excluded from the timed request.

| Profile | Prompt tok/s | Decode tok/s | Whole median | Exact output hash |
|---|---:|---:|---:|---:|
| 4 workers, ubatch 128 | 10.5850 | 10.3957 | 54.4899 s | `2b616e2b0a098d273053b05d1b002b00618e8078c1453ec4ecfc68bd74285913` |
| 8 workers, ubatch 128 | 10.5153 | 10.8457 | 54.6465 s | same |
| 8 workers, ubatch 256 | 10.9324 | 10.9285 | 52.5999 s | same |
| 8 workers, ubatch 512 | 11.0503 | 10.7611 | 52.1898 s | same |

The 8-worker setting improved decode by 4.33% over four workers. `ubatch=256` improved the 8-worker whole request by 3.75%. `ubatch=512` traded 1.53% of decode for 1.08% more prompt throughput and reduced the whole request by another 0.78%; it is the selected whole-workload profile.

Relative to the initial four-worker/128 baseline, the selected profile improved prompt throughput by 4.39%, decode by 3.51% and whole-request time by 4.22%.

## Rejected candidates

| Candidate | Result | Decision |
|---|---:|---|
| MTP depth 3 with the packaged Q8_0 drafter | Decode fell from 10.85 to 6.27 tok/s, -42.17%; output hash changed | Rejected |
| Flash Attention on | Decode fell 1.47%; output hash changed | Rejected |
| Exact same-prompt cache replay as a deterministic-replay criterion | Cold output differed from the first cached replay; later cached replays matched each other | Not used as an output-equality gate |

The accepted cache use is incremental agentic append. It is not advertised as an exact same-prompt replay oracle for this recurrent model.

## Agentic cache qualification

A forced `get_fixture(id="blue")` call was followed by a tool-result turn containing `{"value":"SPRUCE"}`. The first request was cold and the second was a repeated turn with prompt-cache reuse.

| Live pair | Tool wall | Tool-result wall | Tool cache | Tool-result cache | Result |
|---:|---:|---:|---:|---:|---|
| Cold | 16.932 s | 20.114 s | 0 | 0 | Valid `SPRUCE` |
| Warm | 11.134 s | 5.106 s | 60 | 161 | Valid `SPRUCE` |

The warmed tool call was 34.24% faster. The warmed tool-result continuation was 74.61% faster. It evaluated 5 prompt tokens after reusing 161. Three preflight warmed pairs passed the same `SPRUCE` semantic check.

A short streaming cancellation test aborted a 512-token tool-call stream after five events. The server released the cancelled task and completed an independent recovery request. The measured cancellation-to-release interval was 1.01 s and the follow-up completed in 1.71 s. Server logs recorded the cancel task and slot release.

## 128K qualification

The slot reports `n_ctx=131072`. The embedded UI returns HTTP 200. A live 512-token request reused no state, generated 32 tokens at 10.74-10.93 tok/s and remained inside the 23.25 GiB cgroup limit with zero swap, OOM, OOM-kill and memory-limit events.

The preflight did not test a prompt near 128K capacity. It verifies the configured slot, model load, UI, generation, agentic append cache, cancellation and resource limits. Near-capacity prompt quality and latency remain unmeasured for this model.

## Rollback

Keep these installed assets for rollback:

- Gemma 4K profile: rerun the same runtime and model with `-c 4096`, `-ub 512`, CPU8, `--cache-prompt` and `--cache-ram 512`.
- Qwen4 128K: `/var/home/agent/.local/lib/llama-qwen4-sigma/9bfbd1d87/bin/llama-server`, with the retained 128K Qwen source/runtime configuration.

For Gemma rollback, stop `llama-gemma4-26b-a4b-mxfp4-moe-128k-agentic.service`, then start the recorded 4K command on the same LAN endpoint. Verify `/health`, `/slots`, the embedded UI, `n_ctx=4096`, one tool call, one tool-result continuation, zero swap and zero OOM events before declaring rollback complete.
