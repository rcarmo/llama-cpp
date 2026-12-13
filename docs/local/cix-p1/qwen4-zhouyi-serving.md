# Zhouyi prefill on CIX P1

Qwen4's prompt router produces enough large Q4_K down-projection batches to test Zhouyi during prefill. The held-out operator tests cut wall time by 23–34% with resident weights. The code is a standalone diagnostic; `llama-server` still runs on CPU.

## Prompt routing and memory

A CPU-only probe against the pinned `5fd1bc2bb` production libraries used the deployed UD-IQ4_XS model, Pi-LoRA at scale 1, Q8_0 KV, eight A720s and 1024-token microbatches. It counted IDs at Q4_K down-projection `MUL_MAT_ID` nodes, trained a per-layer ranking on one cold documentation prompt and applied it unchanged to code and an appended source excerpt. The warm append reused the probe's existing context. No HTTP cache or accelerator was used. The probe emits aggregate counts and discards individual routes.

| Fixture | New tokens | Q4_K assignments | Full groups of four 24-row tiles, all experts | Full groups with a 32-expert/layer profile |
| --- | ---: | ---: | ---: | ---: |
| Cold runbook | 1024 | 319,496 | 77.4% | Training prompt |
| Cold C source | 2048 | 638,992 | 78.3% | 31.4% |
| Warm source append | 192 | 59,912 | 37.7% | 26.9% |

The four tiles can come from the same or different experts. The probe counts eligible rows without scheduling jobs or measuring the cost of staging, gathering, scattering or CPU remainders. Using 64/128 profiled experts per layer lifts cold code coverage to 41.4/46.1% and warm append coverage to 31.7/33.0%. The ranker only saw one training prompt. It does not justify a general hit-rate forecast.

At 660,480 packed bytes per expert, duplicating all 256 down experts in each of 40 layers would add **6.30 GiB**, before alignment, buffers and other process costs. The live service has a 52 GiB limit and a 46.17 GiB recorded peak (5.83 GiB headroom). A remappable window can limit the device-visible address range, but does not reduce the physical cost of the pinned backing store. Even the two cold fixtures touched about 3,160 tile-eligible layer/expert pairs each, or about 1.94 GiB of packed weights per fixture. A 32-per-layer profile costs at most 0.79 GiB of payload before window alignment and scratch. Use an explicit memory budget with no unbounded miss pinning and no swap.

### Reproduce the route counts

[`route-screen.cpp`][route] takes the two-shard GGUF path, LoRA adapter path, training text, cold code and append. Build with the installed runtime's matching `include` and `ggml/include` headers and link its absolute `libllama.so` and `libggml-base.so` paths. Keep the matching bundle on `LD_LIBRARY_PATH`. The training text was `qwen4-service-runbook.md`; cold code was the first 24,000 bytes of `ggml/src/ggml-cpu/ggml-cpu.c`; the append was `tools/moe-trace/moe-trace.cpp`. The probe caps the token counts as shown above. Use an owned project run directory and an isolated or idle benchmark instance, since a second model context competes for memory with serving.

## Remappable weights

The community driver allocates weight backing and an address slot separately in 2 MiB units. The same slot can map different weight ranges after the prior job completes. This can cap device address use, but still needs a bound on pinned RAM. The driver can fall back to 4 KiB pages when it cannot allocate a 2 MiB block, so remap latency under fragmentation needs measuring. The allocation path uses kernel pages; the serving cgroup limit alone is insufficient to enforce a weight budget.

The next device test alternates two four-expert Q4_K banks in one 4 MiB slot, with 8 MiB of backing. It holds activations fixed, checks each result against its own CPU reference, and times every remap after earlier jobs complete. The 13 December attempt stopped before freezing production because slot 2 was active. No driver was loaded and no remap was measured. A successful small test would establish the device path; serving-sized capacity and latency need a separate trial.

## First serving candidate

* Start with one target context. Keep the CPU-owned Q8_0 cache, recurrent/indexer state, LoRA, IQ4_XS gate/up, ranked suffix lookup, and MTP where they are. Reuse the server's `is_prompt` row information to mark prompt-only work. Width is not a phase marker: mixed batches and suffix verification also have multiple rows. Initially leave mixed batches, short remainders and unqualified shapes on CPU. Include the phase in graph reuse decisions if it changes placement.
* Target the Q4_K routed down projection after CPU routing. Select full 24-row tiles with ready weights and batch enough work to use the matrix unit. Keep the CPU result order and existing scales and reductions. Measure the actual costs of gathering inputs, mapping weights, synchronising, bulk readback and scattering output. An eligible tile or available character device alone does not establish a win.
* Keep the path off by default. When enabled, verify the expected bound device, supported driver ABI and an allocation within the budget. A miss or unavailable device uses CPU. Keep accelerator results private until a job completes; on failure, discard the uncommitted output and recompute from the same inputs on CPU if the failure is contained. Quarantine the device for subsequent work. Do not retry an uncertain accelerator submission or unload with a job outstanding.

Before promotion, compare the same serving binary with the route off/on on warm 8K/32K code, tool calls and short reused appends, a long retrieval, cancellations and mixed concurrent slots. Check logits around the offload boundary, continuation and parsed tool arguments as well as native tokens on stable greedy fixtures. Measure uncached and reused prefill, TTFT, decode/stalls, total CPU including device workers, memory and thermal behaviour. Require a reproducible request-level prefill win, or at least 25% less CPU for at most 5% slower decode, without a material TTFT or stall regression. Verify missing-device and forced failure during inference. Only switch the executable, matching libraries and any driver/worker settings together while all four production slots are idle; retain the exact CPU bundle and drop-in for rollback. No bootloader or firmware change is required for a one-shot load.

## Other uses, in order

| Opportunity | Reason and first check |
| --- | --- |
| Q8_0 dense projections in prefill | Regular tiles avoid expert routing and per-expert weight misses. The pinned Zhouyi matrix runner accepts Q8_0 panels. Find a matching shared-expert or attention projection in the GGUF and screen it against the native CPU graph. Keep recurrent updates and KV on CPU. |
| IQ4_XS gate/up prefill | This could cover the larger expert FFN stage, but the tested Q4_K matrix path cannot read the nonlinear IQ4_XS codebook. A packed matrix kernel needs numerical checks on real gate/up activations and downstream routing; a full FP16 weight copy is not a production plan. |
| Separate batch embeddings or vision encoders | Regular dense batches and independent outputs provide a cleaner integration target than the autoregressive graph. Choose a real workload and compare CPU latency, throughput and memory before taking NPU capacity from prompt serving. |
| Wide verification, only after prefill wins | Some long suffix proposals produce enough rows, but acceptance and replay determine cost per committed token. The measured single-token vector path lost, so ordinary decode and MTP1 stay on CPU. Mali prefill stays out until routed matmul is numerically sound on that stack. |

The [operator measurements][mat] include the 32-to-48 padding loss, cold preparation cost and observed numerical differences from the CPU's Q8_K activation path.

[route]: ../../../benchmarks/cix-p1/qwen4-zhouyi/route-screen.cpp
[mat]: ../../../benchmarks/cix-p1/qwen4-zhouyi/README.md
