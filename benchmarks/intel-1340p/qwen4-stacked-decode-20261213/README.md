# Stacked Qwen4 CPU decode on Sigma, 13 December 2026

Sigma's Qwen4 GSQ-RCO service runs IQ3_S gather, Q6_K two-column pairing, Q8_0 two-column verifier pairing and Q5_K two-column verifier sharing. The Q5_K stage improved warmed 3K/128 decode by a 1.51% median across three counterbalanced pairs. All three pairs were positive, with identical output hashes and MTP accounting. The service later expanded from 4K to one 131,072-token slot without changing the decode stack.

## Hardware and model

- Host: Intel Core i5-1340P, Iris Xe, 31 GiB usable RAM.
- Model: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` split GGUF.
- Context: one 131,072-token slot, 512 MiB prompt cache, zero swap.
- Runtime: Vulkan prefill, CPU target and draft model, MTP1.
- Decode and draft threads: 4. Batch and draft-batch threads: 8.
- CPU masks: decode `0x55`, batch `0xff`, with strict binding.
- Endpoint: `http://192.168.1.70:11434/` with the embedded Web UI.
- Service quota: `CPUQuota=800%`, `MemoryMax=30064771072` (28 GiB), `MemorySwapMax=0`.

The live environment enables `GGML_CPU_IQ3_S_GATHER`, `GGML_CPU_Q6_PAIR`, `GGML_CPU_Q8_PAIR2` and `GGML_CPU_Q5_PAIR`. The four x86 Vulkan compatibility flags remain unset.

## Incremental stack

| Stage | Commit | Result | Acceptance |
|---|---|---:|---|
| IQ3_S AVX2 gather | `1341624d1` / `ac780039a` | 3K warmed gains +7.42%, +6.31%, +10.44% | Deployed after exact kernel, graph, API and lifecycle checks |
| Q6_K two-column dispatch | `dff811896` / `b4f1d619d` | 3K warmed median +1.33% | 42 graph outputs byte-identical; 94 focused IQ3/Q6 backend cases passed |
| Q8_0 2x2 verifier | `c80c1fb97` / `b5d7ebf54` | 3K warmed median +1.65%, 5/5 positive | 6,210 outputs byte-identical; 180 Q8 backend shapes passed |
| Q5_K two-column verifier | `96281b5f8` / `9bfbd1d87` | 3K warmed median +1.51%, 3/3 positive | 7,452 outputs byte-identical; 97 focused backend shapes passed in each mode |

Earlier source commits identify the implementation commits. The merge commits identify the published revisions for the first three stages. `9bfbd1d87` supplies the deployed Q5 stack. `343c4216e` widens the checked Sigma GPU-prefill guard to accept 131072 as well as 4096; merge `36e882f16` contains that change on the default `master` branch.

## Reused features

- IQ3_S gather: applied from `1341624d1`; the Q5 run held it enabled in every baseline and candidate arm.
- Q6_K two-column verifier sharing: adapted from `dff811896`; the Q5 helper uses the same one-row/two-column dispatch shape while preserving Q6-specific arithmetic and tests.
- Q8_0 2x2 verifier pairing: applied from `c80c1fb97`; it remained enabled in both Q5 arms.
- Q5_K AVX-VNNI arithmetic: rejected; its prior direct K=2048/4096 result regressed 11-20%. The accepted Q5 candidate retains the existing AVX2 arithmetic and shares only decoded weight work across activation columns.
- Existing low-I/O MTP HTTP and short-response harnesses: applied for guarded 3K/128 and tool/result/prose checks.

## Q5_K validation

The Q5 candidate shares Q5_K scale, fifth-bit and low-bit decoding across the two MTP verifier activation columns. It keeps the existing AVX2 integer dot and float accumulation order.

The graph test covered 3 thread counts, 3 K sizes, 3 column widths and 3 row counts for F32 and Q8_K activation inputs. It compared 7,452 outputs with the opt-in off and on. Both runs produced this SHA-256:

`f4c32a99cb4e861155e4534b931e4181063ffb00d323ccb58038a3663aa55076`

Focused `MUL_MAT` and `MUL_MAT_ID` runs produced 92 and 5 supported Q5 cases respectively in each mode, without test errors.

Direct model-relevant kernel medians improved as follows:

| K | Median paired improvement |
|---:|---:|
| 2048 | +5.60% |
| 4096 | +15.35% |
| 8192 | +11.41% |

### Warmed 3K/128 decode

The qualification held IQ3_S, Q6_K and Q8_0 pairing fixed in both arms and changed only `GGML_CPU_Q5_PAIR`. The three process-level pairs alternated baseline/candidate order. Each arm used low-I/O warmed 3063-token cache replay, 128 generated tokens and MTP1.

| Pair | Baseline tok/s | Candidate tok/s | Change |
|---:|---:|---:|---:|
| 1 | 11.3225 | 11.5319 | +1.85% |
| 2 | 11.2440 | 11.4070 | +1.45% |
| 3 | 11.1583 | 11.3267 | +1.51% |

Median: **+1.51%**. Positive pairs: **3/3**.

Every scored pair had zero decode storage reads and zero major faults. Warm output hashes matched across the arms. Both arms offered 69 draft tokens and accepted 58.

## Corrected short-control check

The first Q5 review used one tool-result observation per process pair. That sample count was inadequate for a request that completed in about two seconds and led to a premature rejection.

The correction ran three fresh-server pairs. Each arm ran five tool requests, five tool-result requests and five prose requests in each pair: 15 observations of each workload per arm. Every semantic and tool-call assertion passed, and paired responses retained the same finish category and content.

The first control block in each fresh process was affected by model residency. The remaining 12 blocks per arm had these warm medians:

| Control | Baseline median | Candidate median | Change |
|---|---:|---:|---:|
| Tool | 11.9810 s | 11.6299 s | 2.93% faster |
| Tool result | 2.1069 s | 1.7136 s | 18.67% faster |
| Prose | 11.1737 s | 10.9172 s | 2.29% faster |

The repeated controls did not establish a short-response regression. The sustained decode median remained the acceptance metric.

## Scope and limits

This campaign qualified the current Sigma model, quantisation, cache shape and MTP1 workload. It does not establish a global optimum for thread placement, model quantisation or other host models. Thermal telemetry was not collected. The Q5 whole-workload decision uses three paired samples; later traffic must be watched for interaction with other Qwen4 request shapes. The 128K deployment verifies configuration, health, a basic request and a 3K Vulkan-prefill handoff. It does not prove near-capacity 128K prompt throughput or long-session quality.

## Live deployment verification

The first Q5 cutover, `9bfbd1d87`, used a 4K slot. It was built with GNU 16.2.1, `-march=native`, CPU and Vulkan backends, and the embedded Web UI. Warm 3K/128 replay reached 11.5009 tok/s, reused 3,063 of 3,067 prompt tokens and accepted 58 of 69 MTP drafts. Its output SHA-256 was `ceecf66c358f7184d013f8f48d61e4efd80b33593f16f0a80d775af61df416ee`, with zero decode GPU rendering, swap and OOM events.

The current 128K runtime uses `343c4216e`, installed at `/var/home/agent/.local/lib/llama-qwen4-sigma/343c4216e`. The transient unit `llama-qwen4-sigma-q5pair-cache512-128k-343c.service` started PID `2763599`.

Preflight first confirmed that the old 23.25 GiB cgroup limit was insufficient for a stable 128K service: the request completed, but the cgroup recorded 14,945 memory-limit events and reached the cap exactly. Raising `MemoryMax` to 28 GiB removed new limit events. The live process reached 26,187,714,560 bytes peak during the verification request.

Post-cutover checks produced:

- Health: HTTP 200 and `{"status":"ok"}`.
- Web UI: served from the embedded compressed assets.
- Slot: one 131,072-token context, idle after requests.
- Basic generation: non-empty 32-token completion.
- 3,067-token Vulkan-prefill request: 156,376,048 handoff bytes, marked `ok=1`.
- CPU decode: 32 tokens, MTP 14 accepted of 16 drafted and 4.7898 HTTP tok/s for this cold page-in request.
- GPU rendering during decode: 0 ns.
- Swap: 0 bytes. OOM, OOM-kill and memory-limit events after cutover: 0.

## Rollback

The prior 4K Q5 stack, `9bfbd1d87`, remains installed at `/var/home/agent/.local/lib/llama-qwen4-sigma/9bfbd1d87`. The older Q6+Q8 stack `b5d7ebf54` also remains installed.

To roll back the context change, stop `llama-qwen4-sigma-q5pair-cache512-128k-343c.service` and start a transient service with the `9bfbd1d87` binary, the original 4096 context and the 24,964,497,408-byte memory limit. Preserve the endpoint, model, cache, thread, MTP, Vulkan prefill and runtime flags. Verify health, the embedded UI, 3,063-token cache reuse, MTP accounting, zero decode rendering, zero swap and zero OOM events.
