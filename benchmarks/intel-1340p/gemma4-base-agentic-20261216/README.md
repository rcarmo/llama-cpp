# Gemma4 26B-A4B agentic serving on Sigma, 16 December 2026

The CPU baseline ran the instruction-tuned `gemma-4-26B-A4B-it-MXFP4_MOE.gguf` model with one 131,072-token slot, eight CPU workers, `ubatch=512`, CPU MXFP4 repack, F16 K/V, Flash Attention off and no MTP. CPU repack reduced the warmed 512-prompt/64-output whole-request median by 13.88% against the selected no-repack profile. Agentic prompt caching reduced a warmed tool-result continuation from 18.87 s to 5.11 s by reusing 163 prompt tokens.

## Model package

The target comes from `unsloth/gemma-4-26B-A4B-it-GGUF` at revision `c099eb48e663fd284577b04978a94ffccb261841`.

| File | Size | SHA-256 |
|---|---:|---|
| `gemma-4-26B-A4B-it-MXFP4_MOE.gguf` | 16,551,048,928 | `a8908250f2a72a5824382d488158f12b65effa24e6c6b1244e5b4818ac0a1459` |
| `gemma-4-26B-A4B-it-MTP-Q8_0.gguf` | 461,766,816 | `6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b` |

The files are stored in `projects/models/gemma-4-26b-base-mxfp4-moe/`. The main model is active. The MTP file remains an installed comparison artefact but is not active because it failed the retained speed screen.

## CPU rollback configuration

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
- MXFP4 CPU repack: on. The CPU command omits `--no-repack` and uses the existing x86 8x8 gemv/gemm path.
- GPU: no model offload; this profile is CPU-only.
- Current limits: `CPUQuota=800%`, `MemoryMax=28G`, `MemorySwapMax=0`. The initial CPU and repack measurements below used a 23.25 GiB memory cap.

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

## 4K split prefill canary

The 4K loopback canaries used the same instruction-tuned GGUF, six GPU layers, F16 K/V, Flash Attention off, eight decode and sixteen batch threads, batch/ubatch 512 and CPU repack off. Both ran with a 14 GiB cgroup limit and swap disabled while the 128K CPU-repack service continued serving.

- The two loads had 658 and 660 tensor instances. They matched all 658 logical layouts; tied weights and RoPE factors can have extra copies on different buffer types. The immutable-file, context and KV geometry checks remained in force.
- The mixed full-attention and sliding-window caches transferred 440,401,920 logical bytes (420 MiB) with zero payload copies. A synthetic mixed-placement fixture matched a CPU continuation from the same saved bytes exactly, including after destruction of the source context/model. Cancellation after preparation left both owners unchanged.
- HTTP qualification returned `get_fixture({"id":"blue"})` as a structured tool call. Its result turn reused 72 tokens on CPU and returned the value `SPRUCE`. The Web UI returned 200. Cancelling an SSE request returned 499 and ended the stream; the next independent request returned `READY` and completed another zero-copy handoff.
- The source allocates CPU-visible Vulkan K/V directly. The destination defers K/V and compute buffers until the handoff commits, avoiding a second K/V allocation. The fixture verifies that cancellation and rejected restores leave the destination unallocated.
- Releasing GPU weights after the handoff (`--release-gpu-after-handoff 1`) hit the cap on recovery: 19,379 `memory.events:max` events. Keeping GPU weights resident (`--release-gpu-after-handoff 0`) passed the same functional checks at 12,475,465,728 bytes peak (11.62 GiB), with zero limit events, swap or OOM. These are canary runs; they do not establish a speedup.

See [the handoff contract and fixture commands](../../../docs/local/intel-i5-1340p/in-memory-kv-handoff.md).

## Production split at 128K

`llama-gemma4-26b-a4b-mxfp4-moe-128k-split.service` serves `192.168.1.70:11434` from `~/.local/lib/llama-gemma4-26b-a4b/split-67977225d/bin`. The first split release is retained at `split-a5878366d5f0/bin`. It uses six Vulkan layers for cold prefill, resident GPU weights, CPU repack for decode, batch 512, microbatch 128, F16 K/V, Flash Attention off, and no MTP. Decode uses eight workers on `0xff`; batch uses sixteen on `0xffff`. The service has a 28 GiB cap, swap disabled and an eight-core CPU quota. The current conversation's exact appended prefix is retained on CPU. This service does not provide the previous server's 512 MiB multi-prompt cache or raw `/completion` interface. The configured output cap is 4,096 tokens. Near-capacity prompts have not been tested.

The matched cold HTTP workload used 587 prompt tokens and 64 generated tokens, with seed 42, greedy sampling, no reused prefix, and EOS disabled. Measurements ran in sequential CPU and split groups on the same host; they were not counterbalanced. Overall throughput divides total successfully processed prompt and output tokens by total HTTP wall time across all three attempts. There were no retries in either qualifying group.

| Profile | Completed | Median HTTP wall | Overall tok/s | Generated tok/s including prefill |
|---|---:|---:|---:|---:|
| CPU repack | 3/3 | 53.38 s | 11.73 | 1.15 |
| Six-layer split | 3/3 | 27.73 s | 22.11 | 2.17 |
| Live split smoke | 1/1 | 30.33 s | 21.47 | 2.11 |

Aggregate throughput rose 88.4%. In the live smoke, CPU decode ran at 9.91 tok/s and the handoff took 4.80 ms with 4,288,675,840 logical bytes shared and zero copied. The 12- and 16-layer profiles completed none of three attempts each: both failed the handoff; the 16-layer profile also hit the memory cap. The earlier full-Vulkan timings used a different prompt and are not directly comparable.

The live check verified the UI, one 131,072-token slot, a structured tool call, a correct `SPRUCE` result with 72 tokens reused in 4.45 s, and SSE cancellation followed by a successful independent request. The live smoke peaked at 25.93 GiB with zero limit events, swap and OOM. Loopback preflight peaked at 26.78 GiB. The warm tool result is a functional check, not a paired speed comparison.

## Direct UMA uploads

The operator profile attributed 5.23 of 8.51 measured Vulkan seconds to routed MXFP4 gate/up and Q5_1 down matmuls. It traced 250 routed calls on Vulkan from CPU-assigned layers. These are diagnostic timings: GPU timestamps include dispatches within an operator, and CPU and GPU spans cannot be added to recover request wall time. The gate/up projection, router and multi-add already use fused paths.

Commit `67977225d` bypasses transfer staging for idle, host-visible coherent Vulkan allocations on unified-memory devices. The fallback stays in place for queued work, discrete GPUs and non-coherent allocations. The installed release replaces only `libggml-vulkan.so.1.2.0`. The 128K settings, CPU repack, model, tools and K/V ownership are unchanged.

Three clean fresh-process pairs used the same 587/64 fixture above, alternated A/B, B/A, A/B, and ran without profiling. All six requests completed with zero copies, memory-limit events, swap and OOM. Each throughput change is `old wall / new wall - 1` for the same work.

| Pair | Original split | Direct UMA | Throughput change |
|---|---:|---:|---:|
| 1 | 34.496 s | 29.286 s | +17.79% |
| 2 | 34.611 s | 30.750 s | +12.55% |
| 3 | 35.896 s | 32.269 s | +11.24% |

Aggregate throughput in this confirmation rose from 18.60 to 21.16 overall tok/s, with a median paired gain of 12.55%. A separate earlier timing series aborted when its original-split control hit the 28 GiB cap; it is not included in the clean pairs. The clean series does not establish a memory saving: the cold runs peaked at 26.47 GiB on the original split and 26.71 GiB on the direct path. Both libraries passed 20 exact repetitions of contiguous and strided writes, GPU consumption, and a pending overwrite ordered after the graph. The one tool-result check per arm reused 72 tokens (4.79 s and 4.73 s); this is a correctness check, not a warm speedup claim.

The deployed runtime passed the tool round trip, 72-token reuse, SSE cancellation/recovery and UI smoke. The fixed cold live request took 26.579 s (24.49 overall tok/s), with 4,288,675,840 logical K/V bytes shared, zero copied, and 26.82 GiB peak with zero limit events, swap and OOM. The earlier CPU comparison and this live sample used different runs; do not multiply their gains. Populated near-128K prompts remain unqualified.

### Q5_1 scale dispatch screen, 17 December

On Iris Xe, GPU timestamps immediately before and after the separate per-expert F32 scale dispatch measured 90.79 ms across all 145 calls in the fixed 587/64 request. The 116 full microbatch calls (`2816 x 8 x 128`) took 79.29 ms total; the 29 tail calls (`2816 x 8 x 75`) took 11.50 ms. The timestamps exclude the preceding barrier and do not measure host submission overhead. The trial used the direct-UMA baseline, shared 4,288,675,840 K/V bytes without copying, and recorded no memory-limit events, swap or OOM.

The measured dispatch time was 0.34% of the earlier uninstrumented 26.58 s live request. Even removing all of that GPU time would save only about 91 ms on this workload, before paying for the multiply inside the matmul. The screen did not justify adding a shader variant or changing the pipeline interface. No fusion candidate reached parity or paired HTTP testing, and no new library was deployed. Revisit this decision if longer prefill shows a larger share, or if a routed matmul change can absorb the scale without a separate variant.

### Routed 32×32 tile screen, 17 December

Two instrumented 587/64 requests averaged 5.077 s of GPU timestamp time in routed MXFP4 and Q5_1 matmul dispatches and 0.109 s in row-map, Q8_1 activation conversion and expert scale combined. The baseline used 64×64 integer-dot MMQ for batches 128 and 75. These sums measure dispatches, not HTTP wall time.

The Iris Xe 32×32 candidate (`8a6894f1c`) matched all 12 replay cases exactly using layer-25 weight banks and uniform, skewed and strided expert IDs, including skipped rows. Median paired weighted graph time fell 34.95%. The first HTTP window hit the cgroup memory cap during candidate smoke (18,939 `max` events). A clean repeat confirmed the 32×32 dispatch and produced the following elapsed times:

| Pair | Cold direct UMA | Cold 32×32 | Tool continuation direct UMA | Tool continuation 32×32 |
|---|---:|---:|---:|---:|
| 1 | 30.665 s | 30.790 s | 4.231 s | 4.727 s |
| 2 | 29.641 s | 29.950 s | 4.600 s | 4.625 s |
| 3 | 30.294 s | 28.121 s | 4.499 s | 4.687 s |

The candidate lost two cold pairs and all three warm pairs. Sigma kept the existing direct-UMA build and its 64×64 tile.

## Conversation snapshot qualification, 17 December

The six-layer direct-UMA control reused the active conversation only. A 611-token append reused 589 tokens in 2.59 s. After another conversation took the slot, the original request reused zero tokens and took 16.31 s. Repeating an identical prefix with a different conversation ID also reused zero tokens.

The isolated candidate (`865c765e6`) reused the split session and sequence-state APIs. It saved completed, explicitly opted-in conversations after at least two turns, with three entries at most, a 160 MiB aggregate budget and no disk persistence. Restore required the same explicit ID, an exact rendered-token match through the saved stable prefix and a rewind within the verified sliding-window state. Reset, opt-out, edited-prefix fallback, byte-budget eviction, tool calls and SSE cancellation/recovery passed. All paired and held-out runs had zero swap, `max` or OOM events.

Three fresh-process pairs alternated A/B, B/A, A/B. Each arm ran a first request, an in-slot append, an identical prefix under a new ID, a different prefix under another ID and a return to the original ID. All 30 requests completed without retries. The table sums full HTTP wall times; the two post-switch misses exclude the initial request and the return to A.

| Pair | Five requests direct UMA | Five requests snapshots | Wall reduction | Two post-switch misses direct UMA → snapshots | Return to A direct UMA → snapshots |
|---|---:|---:|---:|---:|---:|
| 1 | 80.425 s | 66.488 s | 17.33% | 34.394 → 36.108 s | 17.790 → 1.965 s |
| 2 | 77.742 s | 67.506 s | 13.17% | 34.836 → 39.789 s | 15.885 → 1.965 s |
| 3 | 74.528 s | 68.928 s | 7.51% | 31.298 → 41.198 s | 15.439 → 1.949 s |

All snapshot returns reused 610 of 611 tokens and restored 138,112,128 bytes in 1.45–1.50 s, including CPU context creation. In-slot append reused 589 tokens in both arms: 2.956–3.974 s on direct UMA and 2.643–3.709 s with snapshots. The candidate peaked at 27.36 GiB across the paired runs. Save overhead was included in HTTP wall time but was not measured separately. Both post-switch cold misses slowed in every pair, with combined regressions of 4.98–31.63%. The experiment did not isolate the cause. Sigma kept direct UMA without snapshots. The next cache trial should measure save cost separately and reduce the cold-miss regression before repeating qualification.

## Production snapshot and tile profile, 17 December

The production profile first deployed in `fdca4816c` uses three resident Vulkan layers, a 128-token microbatch, `GGML_VK_GEMMA_MMQ_TILE_32=1` and `--conversation-cache-mib 160`. Six resident layers hit the 28 GiB cgroup cap in the combined canary (73,699 `max` events); that run was stopped and direct UMA restored. At three layers, the 587/64 trace confirmed 145 MXFP4 and 145 Q5_1 dispatches at 32×32. The one 131,072-token slot, CPU repack, F16 K/V and zero-copy handoff are unchanged.

Three fresh-process pairs compared the deployed six-layer direct-UMA control with the three-layer stack, in A/B, B/A, A/B order. The five-request wall includes the first request, warm append, two cold misses and the return to the original conversation. The tool continuation is a separate control.

| Pair | Five requests A → B | Hot append A → B | Tool continuation A → B | Return to A A → B |
|---|---:|---:|---:|---:|
| 1 | 82.336 → 60.806 s | 3.795 → 2.590 s | 5.370 → 4.823 s | 19.908 → 1.926 s |
| 2 | 75.042 → 64.789 s | 3.409 → 2.895 s | 4.631 → 4.252 s | 15.225 → 2.152 s |
| 3 | 82.126 → 63.345 s | 3.413 → 3.019 s | 4.604 → 4.546 s | 16.554 → 1.922 s |

Median paired wall reductions were 22.87% over five requests, 15.09% for hot append and 8.18% for tool continuation. Cold misses were mixed. This compares the full profiles; it does not isolate a tiling speedup. The stack peaked at 26.58 GiB across the pairs. The held-out checks covered reset, opt-out, changed-prefix fallback and byte-budget eviction. Qualification and live checks recorded zero cgroup swap, `max` or OOM events.

The LAN smoke verified tools, cancellation/recovery and the embedded UI. A live return reused 610 of 611 tokens in 1.938 s over HTTP, including a 1.498 s restore of 138,112,128 bytes. That release required `cache_prompt: true`. Build `5a56ac233` enables snapshots by default for eligible requests with a stable `X-Conversation-Id` when the server has a nonzero cache budget. `cache_prompt: false` retains the bypass and invalidation behaviour. Requests without an ID do not use snapshots. In the LAN default-policy check, an identified request with no `cache_prompt` field reused 139 of 140 tokens in 1.880 s. Another ID, explicit opt-out and an anonymous return used no snapshot. Populated near-128K prompts remain unqualified.

### Demand-zero K/V restore

Build `77abf824b` uses demand-zero CPU K/V pages for Gemma4 snapshot restores on Linux. Untouched padding still reads as zero. The normal allocator remains the fallback. The cold Vulkan prefill, handoff, cache policy and 128K slot are unchanged.

Three alternating fresh-process pairs reused 139 of 140 prompt tokens and restored the same 31,993,944 bytes. Full HTTP snapshot-hit times were 1.937 → 0.490 s, 1.921 → 0.527 s and 1.856 → 0.492 s (73.5% median paired reduction). Restore itself fell from 1.43–1.50 s to 61–63 ms. Total time for the four-request workflow fell by 9.26% median; one pair was slower by 7.77% due to variation outside the hit. These results do not establish a cold-prefill or decode gain.

The live test took 0.499 s and reused 139 tokens without a `cache_prompt` field. Held-out reset, bypass, changed-prefix fallback, byte-budget eviction, tools and SSE recovery passed. The trials and cutover recorded zero cgroup swap, `max` or OOM events.

### Q5_1 expert-down row packing (not deployed)

The eight-row AVX-VNNI candidate `6fbe89f1c` failed the 28 GiB cgroup gate. Each packed Q5_1 block retains the original quant bits and FP16 scales and minima. For this model, CPU_REPACK grew from 7,456.62 to 12,720.12 MiB: all 29 CPU Q5_1 expert banks moved from file-backed weights to anonymous packed storage. Block size was unchanged, but process memory was not.

A single-thread replay using the real layer-25 bank (K=704, N=2816, 128 experts, top 8) passed 30 comparisons, including strided and skipped routes, broadcast activations and scaled outputs. Median routed graph throughput rose 52.94% across six timings. This replay measures the routed operator only.

| HTTP attempt | Cold seed | Warm 192-token continuation | Peak serving cgroup | `memory.events:max` |
|---|---:|---:|---:|---:|
| Initial control; candidate placement check aborted before HTTP | 10.518 s | 23.896 s | 19.25 GiB | 0 |
| Fresh control, `77abf824b` | 14.604 s | 24.030 s | 21.46 GiB | 0 |
| Candidate, `6fbe89f1c` | 26.777 s | 21.265 s | 28.00 GiB | 9,093 |

Both measured arms used CPU8/`0xff`, the same three-layer Vulkan prefill, and 18 cached tokens out of 65 on the continuation. The candidate had zero swap and OOM events, but the limit events ended the trial after the first pair. It did not qualify for a throughput claim or rollout. Candidate tool, SSE and snapshot checks did not run. The guard restored `77abf824b`; the restored LAN service passed those checks, the UI and one idle 128K slot with zero swap, `max` or OOM events. A snapshot hit reused 139/140 tokens in 0.494 s.

Prior features reused: CPU_REPACK placement and the `MUL_MAT_ID` scale epilogue (layer-25 replay); split zero-copy handoff `63c3811e1`, direct UMA `67977225d`, and the three-layer tile stack `fdca4816c` (same runtime flags and 4,288,675,840 shared bytes with zero copies on the seed); default snapshots `5a56ac233` and demand-zero restore `77abf824b` (unchanged libraries, verified after rollback). An mmap-backed packed bank is a follow-up to test before another full-model trial; the all-bank anonymous allocation failed the memory gate.

### File-backed Q5_1 expert-down packing

Sigma deployed `3f7816f7e` on 17 December. The CPU model maps 5,263.50 MiB of packed Q5_1 weights read-only from a private unnamed file on Btrfs. Pages are synced as banks are packed so the OS can reclaim them without swap. The file lasts for the process lifetime; startup regenerates it and needs about 5.14 GiB of free disk space. Only `libggml-cpu.so.1.2.0` changed from `77abf824b`. The real-weight replay passed 30 comparisons, and the 128K memory canary peaked at 21.66 GiB. An initial canary ended before sending HTTP requests because its environment assertion was misquoted; the guard restored the baseline, and the corrected canary passed.

Each fresh-process pair used CPU8/`0xff`, the same three-layer Vulkan prefill, and a 192-token warm continuation with 18 of 65 prompt tokens reused. All six continuations completed without retry.

| Pair | Warm HTTP A → B | Warm throughput gain | Cold seed A → B |
|---|---:|---:|---:|
| 1 | 22.405 → 21.841 s | 2.58% | 10.180 → 19.092 s |
| 2 | 23.037 → 21.623 s | 6.54% | 14.054 → 13.171 s |
| 3 | 23.716 → 21.445 s | 10.59% | 8.869 → 14.059 s |

Median paired throughput rose 6.54% on the warm workload. The cold seed was slower in two pairs and was measured separately. The held-out snapshot hit took 0.502 s. Cutover verified one 128K slot, UI, tool call and result reuse, SSE cancellation and recovery, and zero-copy handoff. The live snapshot hit reused 139/140 tokens in 0.532 s, including 66.9 ms to restore 31,993,944 bytes. Live cgroup peak was 26.32 GiB with zero swap, `max` or OOM events. A populated near-128K prompt was not part of this test.

### Warm decode follow-up screens

No candidate qualified for another rollout. A 192-token continuation on `3f7816f7e` took 22.025 s over HTTP and reused 18 of 65 prompt tokens. Function sampling after the first token attributed 68.6% of sampled user cycles to Q8_0 dots, 13.7% to MXFP4 gate/up and 10.0% to Q5_1 expert-down. There were no lost samples or new cgroup `max`, swap or OOM events. Cycle shares do not identify individual Q8_0 tensors or establish memory bandwidth. A separate tensor-attribution run stopped before instrumentation: the fresh control hit the 28 GiB cap with 106,500 `max` events. The guard restored the exact live runtime.

| Offline screen | Result |
|---|---|
| MXFP4 gate/up, VNNI with the existing layout | Real-weight parity passed. Eight-thread routed median throughput fell 0.69%; one strided/skipped pair fell 17.13%. |
| MXFP4 gate/up, four-byte row interleave | Parity passed. Median routed throughput changed by -0.46% all-active and +1.05% strided/skipped. |
| Tied Q8_0 vocabulary head, existing two-row dot | Bit-exact. Lost all five pairs, with a 7.33% median throughput loss. |
| Tied Q8_0 vocabulary head on Iris Xe | Top-1 matched on all eight seeds. Resident-weight wall including upload and readback was 23.02-27.65 ms versus 17.98-18.55 ms on CPU. |
| Q8_0, corrected unsigned VNNI dot | Bit-exact on six matrices. Vocabulary throughput rose 1.37% versus the shipped path. Dense throughput fell 1.30% versus the same scheduler with the existing dot. |
| Q8_0, contiguous rows with the existing dot | Bit-exact across five seeds and 206 matrices. Saved 1.47 ms per simulated token (median of five pairs), below the 3 ms offline gate. |

The contiguous-row test reads 205 real attention and shared FFN projections (1.75 GB) in model order, plus the 784 MB head. It reuses the deployed quantizer, dot product and mapped weights. It omits attention, experts and HTTP; it is a scheduling screen, not an end-to-end speedup.

Prompt lookup also failed its offline gate. With the deployed Gemma4 tokenizer and chat template, all three reconstructed prompt counts matched the observed requests. Replaying retokenized visible output against 2-, 3-, 4- and 6-token history matches (cap 8) avoided at most 2 of 191 target passes on the warm prose fixture (1.05%, assuming free verification; gate 8%). The label append had no proposals. The tool result yielded four matches with 2-token lookup, but visible retokenization recovered only 7 of 11 generated tokens. This is coverage on three fixtures, not a verifier or transport benchmark. No lookup code was added to the server.

### Selective Q6_K decode trial, 17 December

Sigma kept the original GGUF and runtime `3f7816f7e`. The smaller GGUF completed its first seed and continuation, but hit the 28 GiB serving cgroup cap. There is no qualified warm throughput result or candidate quality result.

The Q8_0 replay compared the same 1024 x 2816 projection with a 2.92 MiB resident slice and a 748 MiB stream. Across five pairs, median wall time rose from 47.86 to 88.60 microseconds per call at about 1.603 million instructions per call in both arms. Last-level cache misses rose from single digits to about 47,430 per streamed call. Counters ran for the full measurement and no timed faults occurred. This measures the cost of streaming those weights, not whole-model bandwidth.

The separate GGUF converts 175 dense Q8_0 tensors and the tied embedding/output tensor to Q6_K. Thirty projection matrices with incompatible dimensions stayed Q8_0; all 482 unconverted tensors were verified byte-for-byte, including the expert weights. The file is 534,076,928 bytes smaller. The five offline dense-plus-head sweeps saved a median 8.29 ms per simulated token. With deterministic synthetic activations, the head matched top-1 on 20/20 seeds and retained 95% of top-10 entries. This check did not run the model end to end.

The first HTTP window stopped on the unchanged Q8_0 control after 27,243 `memory.events:max` events. A separate original-GGUF diagnostic passed with eager mmap prefetch both on and off, but peak charge rose from 22.11 to 26.12 GiB with prefetch off. An earlier diagnostic relink failed context creation and was excluded. The corrected diagnostic did not isolate the cause of the intermittent cap failures.

#### Demand-zero CPU K/V during cold prefill

Trial build `3a62da452` uses the snapshot allocator from `77abf824b` for native CPU K/V buffers in Gemma4 split prefill when `LLAMA_GEMMA4_COLD_KV_DEMAND_ZERO=1`. Untouched pages read as zero; the normal allocator remains the fallback. The Vulkan allocator, one 128K slot and ownership transfer from `63c3811e1` are unchanged. Both arms kept file-backed Q5_1 and the deployed three-layer Vulkan profile. With the original GGUF, two fresh-process pairs ran in B1/A1/A2/B2 order with the same build and only the allocator flag changed:

| Pair | Sampled peak anonymous charge, off / on | Cgroup `memory.peak`, off / on |
|---|---:|---:|
| 1 | 10.82 / 7.76 GiB | 25.77 / 15.30 GiB |
| 2 | 10.82 / 7.76 GiB | 23.17 / 19.08 GiB |

Responses matched within each pair: the cold seed shared 4,288,675,840 bytes and copied zero, and each continuation generated 192 tokens with 18 of 65 prompt tokens reused. The held-out candidate run peaked at 22.71 GiB and passed UI, tool round trip, SSE cancellation and recovery, default snapshot restore (139/140 tokens) and cross-ID isolation. All arms recorded zero swap, `max` and OOM events. This was a resource test with short prompts; a populated near-128K context was not tested. The cold allocator flag was not deployed.

#### HTTP qualification with the same allocator on both arms

Both arms used `3a62da452` with demand-zero cold CPU K/V enabled, regular mmap prefetch, CPU8/`0xff`, three resident Vulkan layers, batch 512, microbatch 128 and a 160 MiB snapshot budget. The first pair was the only one attempted:

| GGUF | Peak at readiness | Peak through continuation | `memory.events:max` | Cold seed HTTP | Warm continuation HTTP |
|---|---:|---:|---:|---:|---:|
| Original Q8_0 projections | 10.36 GiB | 15.55 GiB | 0 | 4.654 s | 22.953 s |
| Selective Q6_K | 24.32 GiB | 28.00 GiB | 14,438 | 5.367 s | 23.393 s |

Both continuations returned HTTP 200 with 192 output tokens and 18 of 65 tokens reused. At the first sampled limit event, Q6_K charged 7.76 GiB of anonymous memory and 17.66 GiB of file memory excluding shmem. Both arms had zero swap and OOM events. File charge dominated the observed difference; the samples do not separate GGUF, repacked weights and other file-backed pages. The original model passed the held-out quality and API checks at a peak of 23.11 GiB. The guard ended the trial at the first failing arm's resource check, before Q6_K quality or API checks. The HTTP times record the attempts; the failed pair is excluded from throughput scoring.

The guard logged `RESTORED_EXACT`. The original GGUF and `3f7816f7e` executable, libraries and flags were verified on the LAN service, with one idle 131,072-token slot, UI HTTP 200 and a restored peak of 25.01 GiB. Swap, `max` and OOM counters were zero on restoration. The separate Q6_K GGUF was retained; no rollout or cap change was made.

Evidence on Sigma is under `~/workspace/tmp/llama-cpp/runs/`: `gemma4-q8-memory-f845a1626/` for the offline replay, `gemma4-q6-qualify-f845a1626/` for the conversion and first control, `gemma4-mmap-charge-f845a1626/` for the prefetch screen, `gemma4-cold-kv-f845a1626/` for the allocator pairs and `gemma4-q6-http-3a62da452/` for the final qualification and restore counters.

### Web UI cache fix, 17 December

Build `55f7d88e6` rejects prompt-only requests (`n_predict: 0` or `max_tokens: 0`) with HTTP 400 before they can change the resident slot. The optional Web UI setting **Pre-fill KV cache after response** sends an anonymous `n_predict: 0` request. The previous split server ignored that field and started a new generation, which could evict the active chat. Leave that setting off on this profile. Ordinary append reuse and eligible conversation snapshots are unchanged. Final response timings now include `cache_n`, the reused prompt-token count used by the Web UI.

The loopback test replayed the Web UI request shapes and verified tools, SSE cancellation and recovery, cross-ID isolation and exact zero-copy handoff. The LAN cutover verified one 131,072-token slot and HTTP 200 for the UI. The unsupported request returned HTTP 400 in 3 ms without changing the resident slot. The next turn reused 118 of 140 prompt tokens in 2.50 s; returning to the same eligible chat reused 139 of 140 tokens in 0.488 s, including 64 ms to restore the snapshot. Cutover peak was 25.49 GiB with zero swap, OOM or cgroup memory-limit events. The 1,024-token snapshot admission limit still applies when switching chats; it does not cap in-slot append reuse.

The patched Gemma4 runtime is retained for rollback from the [Phi profile](../phi4-mini-sigma-20261217/README.md). Local cutover checks and the exact pre-patch launch configuration are in `~/workspace/tmp/llama-cpp/runs/gemma4-ui-preencode-c3aa8d004/`.

## Rollback

To roll back file-backed Q5_1 packing, use `split-77abf824b/bin` for both executable and libraries. Keep the three-layer flags, 160 MiB snapshot budget and 32×32 tile setting, and omit `GGML_CPU_REPACK_Q5_1_DIR`. The guarded trial restored and verified this exact runtime before cutover. On Sigma, the checked rollback command is `~/workspace/tmp/llama-cpp/runs/gemma4-q5-fileback-9878b561a/deploy.sh rollback`. Run it only when the serving slot is idle.

To roll back demand-zero restore only, use `split-5a56ac233/bin` for both executable and libraries with the same three-layer flags, 160 MiB snapshot budget and 32×32 tile setting.

To roll back the cache and tile together, relaunch the same split unit with the executable and libraries in `split-67977225d/bin`, set `--gpu-layers 6`, remove `--conversation-cache-mib 160` and omit `GGML_VK_GEMMA_MMQ_TILE_32`. Keep the 28 GiB cap and zero-swap limit. This profile was restored and verified before cutover.

The first split runtime remains installed. It was restored after the isolation windows and verified on port 11434. To undo just the UMA change, stop the split unit and relaunch with the same arguments and limits using `split-a5878366d5f0/bin` for both the executable and `LD_LIBRARY_PATH`.

Keep these additional installed assets for rollback:

- Gemma 4K profile: rerun the same runtime and model with `-c 4096`, `-ub 512`, CPU8, `--cache-prompt` and `--cache-ram 512`.
- Qwen4 128K: `/var/home/agent/.local/lib/llama-qwen4-sigma/9bfbd1d87/bin/llama-server`, with the retained 128K Qwen source/runtime configuration.

To roll back on Sigma as the service user:

```sh
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus
bin=$HOME/.local/lib/llama-gemma4-26b-a4b/343c4216e/bin
model=$HOME/workspace/projects/models/gemma-4-26b-base-mxfp4-moe/gemma-4-26B-A4B-it-MXFP4_MOE.gguf
test -x "$bin/llama-server" && test -r "$model" &&
systemctl --user stop llama-gemma4-26b-a4b-mxfp4-moe-128k-split.service &&
systemd-run --user --unit=llama-gemma4-26b-a4b-mxfp4-moe-128k-agentic.service \
  -p Type=exec -p CPUQuota=800% -p MemoryMax=28G -p MemorySwapMax=0 -p TimeoutStopSec=30 \
  --setenv=LD_LIBRARY_PATH="$bin" -- "$bin/llama-server" -m "$model" \
  --alias gemma4-26b-a4b-mxfp4-it --host 192.168.1.70 --port 11434 \
  --webui --no-ui-mcp-proxy --cors-origins http://192.168.1.70:11434 \
  -c 131072 -np 1 -b 512 -ub 512 -t 8 -tb 16 -C 0xff -Cb 0xffff \
  --cpu-strict 1 --cpu-strict-batch 1 --device none -ngl 0 --load-mode mmap --lazy-mode on --fit off \
  --cache-type-k f16 --cache-type-v f16 --flash-attn off --no-kv-offload --no-op-offload \
  --no-host --cache-ram 512 --cache-prompt --jinja --reasoning auto --no-warmup
```

Verify `/health`, one 131,072-token slot in `/slots`, the embedded UI, one tool call and result continuation, and zero swap or OOM events. A 4K fallback is a separate rollback state.
