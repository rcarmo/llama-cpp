# Zhouyi prefill on CIX P1

Qwen4's prompt router produces enough large Q4_K down-projection batches to test Zhouyi during prefill. The held-out operator tests cut wall time by 23–34% with resident weights. An opt-in `llama-server` trial ran a real Qwen4 prompt on Zhouyi and fell back to CPU when the worker socket disappeared. The trial showed no request-level speedup. Production still runs on CPU.

## Prompt routing and memory

A CPU-only probe against the pinned `5fd1bc2bb` production libraries used the deployed UD-IQ4_XS model, Pi-LoRA at scale 1, Q8_0 KV, eight A720s and 1024-token microbatches. It counted IDs at Q4_K down-projection `MUL_MAT_ID` nodes, trained a per-layer ranking on one cold documentation prompt and applied it unchanged to code and an appended source excerpt. The warm append reused the probe's existing context. No HTTP cache or accelerator was used. By default the probe emits aggregate counts and discards individual routes.

| Fixture | New tokens | Q4_K assignments | Full groups of four 24-row tiles, all experts | Full groups with a 32-expert/layer profile |
| --- | ---: | ---: | ---: | ---: |
| Cold runbook | 1024 | 319,496 | 77.4% | Training prompt |
| Cold C source | 2048 | 638,992 | 78.3% | 31.4% |
| Warm source append | 192 | 59,912 | 37.7% | 26.9% |

The four tiles can come from the same or different experts. The probe counts eligible rows without scheduling jobs or measuring the cost of staging, gathering, scattering or CPU remainders. Using 64/128 profiled experts per layer lifts cold code coverage to 41.4/46.1% and warm append coverage to 31.7/33.0%. The ranker only saw one training prompt. It does not justify a general hit-rate forecast.

At 660,480 packed bytes per expert, duplicating all 256 down experts in each of 40 layers would add **6.30 GiB**, before alignment, buffers and other process costs. The live service has a 52 GiB limit and a 46.17 GiB recorded peak (5.83 GiB headroom). A remappable window can limit the device-visible address range, but does not reduce the physical cost of the pinned backing store. Even the two cold fixtures touched about 3,160 tile-eligible layer/expert pairs each, or about 1.94 GiB of packed weights per fixture. A 32-per-layer profile costs at most 0.79 GiB of payload before window alignment and scratch. Use an explicit memory budget with no unbounded miss pinning and no swap.

### Reproduce the route counts

[`route-screen.cpp`][route] takes the two-shard GGUF path, LoRA adapter path, training text, cold code and append. Build with the installed runtime's matching `include` and `ggml/include` headers and link its absolute `libllama.so` and `libggml-base.so` paths. Keep the matching bundle on `LD_LIBRARY_PATH`. The training text was `qwen4-service-runbook.md`; cold code was the first 24,000 bytes of `ggml/src/ggml-cpu/ggml-cpu.c`; the append was `tools/moe-trace/moe-trace.cpp`. The probe caps the token counts as shown above. For just the first code microbatch, pass `MODEL LORA --fixture-only CODE TILE` instead. Use an owned project run directory and an isolated or idle benchmark instance, since a second model context competes for memory with serving.

## Remappable weights

The community driver allocates weight backing and an address slot separately in 2 MiB units. The same slot can map different weight ranges after the prior job completes. This can cap device address use, but still needs a bound on pinned RAM. The driver can fall back to 4 KiB pages when it cannot allocate a 2 MiB block, so remap latency under fragmentation needs measuring. The allocation path uses kernel pages; the serving cgroup limit alone is insufficient to enforce a weight budget.

The two-bank test passed on 13 December. It alternated two four-expert Q4_K banks in one 4 MiB slot with 8 MiB of backing, held activations fixed, and checked each result against its own CPU reference. Median remap time was 22 microseconds. The full operator took 1.322 ms versus 1.687 ms on the native CPU graph (seven scored pairs after two warm-ups). Host CPU time fell from 8.678 to 1.328 ms. Worst relative RMS error against the FP16-input reference was 0.0928%. Weight preparation took 59.2 ms and staging took 15.4 ms, outside the operator timer. The module unloaded and the original boot, serving PID and health were verified.

An allocation-only trial reserved 880 MiB of backing across 40 aligned 22 MiB spans, enough for the 32-expert/layer profile. Allocation took 83.6 ms. Across 120 remaps the median was 3.9 microseconds, p95 5.0 and maximum 28.4. Host `MemAvailable` fell by about 882 MiB while allocated and recovered to within about 102 MiB of the starting sample after release. The service thawed on the original PID and the module unloaded. This trial mapped zeroed pages; it did not pack a model, dispatch jobs against all 40 spans or force fragmented pages.

```sh
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --residency
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --matrix --window 24 171 4 q4m
```

If the vendor archive is slow on the MS-R1, `CIX_REMOTE_COMPILER_PACKAGE` can point to an absolute path on that host. The launcher checks the same pinned SHA-256 before extraction.

## Cold-code activation replay

The optional sixth argument to `route-screen.cpp` writes one 196,624-byte fixture from the cold code pass. It contains four little-endian `int32` expert IDs followed by 24 rows of 512 `float32` activations per expert, gathered in route order at `blk.1.ffn_down_exps.weight`. Use only public inputs and a private run directory. Reproduce the replay with `CIX_REMOTE_FIXTURE=/absolute/path/to/tile.bin bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --matrix 24 0 4 q4m`. The fixture overrides the synthetic expert IDs. Remove it after comparison.

The fixture selected experts 14, 22, 23 and 24. Across seven scored repetitions, the native matrix path took **1.394 ms vs 1.763 ms** on the installed CPU graph (21% less wall time); host CPU fell from 8.857 to 1.402 ms (84%). Bulk readback took 0.465 ms. Weight preparation and upload took 72.2 ms outside the timer. The timings start from pre-gathered rows and exclude full-graph scatter and CPU remainder work.

Relative RMS error was 0.0876% against the independent FP16-input reference, but **2.18% against the native CPU graph**, which quantises activations to Q8_K. The CPU graph itself differed by 2.18% from the float64/F32-input reference. The synthetic held-out test did not expose a gap this large.

A follow-up replay compared direct FP16 input with FP16 reconstructed from the native CPU's Q8_K blocks. The float64 reference using reconstructed Q8_K agreed with the native CPU graph to 7.47e-8 relative RMS, isolating the original gap to the activation representation on this fixture.

| Arm | Wall time | Host CPU | Relative RMS vs native CPU |
| --- | ---: | ---: | ---: |
| Native CPU graph | 1.705 ms | 8.783 ms | -- |
| Zhouyi, direct FP16 | 1.315 ms | 1.323 ms | 2.181% |
| Zhouyi, reconstructed Q8_K rounded to FP16 | 1.418 ms | 1.425 ms | 0.0879% |

Seven scored repetitions followed two warm-ups. Reconstructing Q8_K cost 0.087 ms per group and is included in the 1.418 ms. The reconstructed path was 16.8% faster than the CPU graph and used 83.8% less host CPU with weights resident. Worst relative RMS error against its own FP16-input reference was 0.0857%. Readback took 0.455 ms; route gathering, output scatter and CPU remainder work were outside the timer. These results cover one set of four layer-1 experts. They do not set a logit tolerance or establish continuation parity. The module unloaded and the original boot, serving PID and health were verified.

## Serving trial

`LLAMA_ZHOUYI_SOCKET` enables the experimental server path when `/dev/aipu` is present and the socket is private and owned by the serving user. The CPU graph sends one group of four 24-row tiles per eligible Q4_K down projection. It uses the native Q8_K activation blocks and applies output scales after the accelerator result is scattered. A missing socket, profile miss, invalid result or 12 ms transport deadline leaves those rows on CPU. The worker exits on a device error and does not retry the job. Decode, mixed batches and short prompt slices stay on CPU.

The trial worker stores one fixed four-expert tuple per configured layer. It can only serve requests whose selected experts match that tuple. This has less coverage than the 32-expert profile above. `run-cix.sh --load --worker-smoke` ran three successful real jobs and one profile miss; warm round trips were 1.92 and 2.00 ms, with less than 0.098% RMS error versus the CPU graph. The round trip is longer than the 1.705 ms native CPU tile in the earlier replay, although the two trials used different inputs and CPU placement. The CPU graph also waits for the worker before starting the remaining rows.

On CIX, one prompt-only request hit the worker in a three-arm same-binary test with the socket absent, present and absent again. All arms returned the same eight greedy token IDs. Prefill for the 1024-token code prompt took **20.03 / 20.15 / 20.31 s**; the enabled arm was 0.1% faster than the mean of the controls, within their spread. The enabled arm took 0.980 s for eight-token decode versus 0.914 and 0.903 s for the controls. That is a short, noisy sample, and decode did not use the worker. Removing the socket restored CPU-only dispatch without restarting the test server. This trial did not cover worker death during a job, long requests or mixed slots, and did not include release CPU and allocation profiles. The module unloaded and the original boot, CPU serving PID and health were verified.

The next comparison should remove the synchronous socket copy and wait from the critical path before raising coverage. Measure shared buffers and CPU remainder overlap against the same CPU build; then rerun the request comparison. Increasing the number of serial calls with the current protocol has no demonstrated benefit.

## Promotion checks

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
