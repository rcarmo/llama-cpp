# Qwen4 Zhouyi expert operator screen

The Zhouyi matrix unit cut wall time by 23–34% and host CPU time by 80–85% on three held-out Qwen4 Q4_K down-projection fixtures with resident weights. The vector split lost at single-token width, and padding 32 rows to 48 made the matrix unit slower than CPU in that case. These are standalone operator tests. Serving still uses CPU.

## Run on the MS-R1

From the fork checkout:

```sh
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh 1 7          # CPU fallback; no driver load
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load 1 0   # idle-only transient driver and operator trial
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load 8 7 8 # eight expert slices in one NPU submission
```

The launcher uses `cix-acpi` by default, the installed ranked CIX runtime libraries and the first shard of the deployed UD-IQ4_XS GGUF. It requires the running kernel's headers, existing SSH access and non-interactive sudo for the bounded driver trial. It verifies all four inference slots are idle, freezes the service with a thaw watchdog, removes scratch and checks the same PID and boot files on return. Do not retry a timed-out kernel job or force-unload its driver.

In `screen.py`, Zhouyi must be explicitly requested. It must have an accessible `/dev/aipu` character device matching the kernel's major/minor and a bound `CIXH4000:00` platform device. The default and the missing-device case run only the CPU control without importing the accelerator runtime. `--require-npu` instead exits before loading the model if the device check fails. A device error after dispatch fails the diagnostic; no partial accelerator result is accepted.

## Results, 13 December 2026

The screen used layer 1 of the deployed model: IQ4_XS gate (`K=2048`, `N=512`) and Q4_K down (`K=512`, `N=2048`). Each cell used seven alternating repetitions per arm, two warm-ups and two distinct Q8_K activation batches. The split assigns one eighth of the output rows to 12 NPU tasks and leaves the rest on seven A720s. The full NPU arm sends all rows. All retained arms passed against float64 dots on dequantised weights and the same packed activations. Across final runs, maximum observed absolute error was `8.34e-7` and maximum relative RMS error was `1.6e-7`.

| Expert, width | Tensor | CPU8 | CPU7 | Scalar split | Vector split | Vector full |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0, 1 | IQ4_XS | 61.2 | 58.1 | 657.6 | 490.6 | 793.2 |
| 0, 1 | Q4_K | 74.5 | 73.3 | 553.4 | 381.4 | 728.0 |
| 0, 8 | IQ4_XS | 258.5 | 288.8 | 1247.3 | 503.6 | 1170.0 |
| 0, 8 | Q4_K | 440.8 | 388.4 | 1386.2 | 420.5 | 1069.6 |
| 7, 8 | IQ4_XS | 273.3 | 278.3 | 1260.5 | 506.4 | 1160.8 |
| 7, 8 | Q4_K | 363.3 | 394.8 | 1367.8 | 410.3 | 1032.0 |

Figures are median microseconds per operator. Timing includes activation packing, host dispatch, kernel wait and readback. A repeat at width 1 on expert 7 passed numerically but showed millisecond-scale jitter on both CPU controls. The width-8 Q4_K split beat the noisy CPU8 median for expert 0, lost to its CPU7 median, and was 12.9% slower than CPU8 for expert 7. The vector split used more host CPU than CPU8 in all six cells. NPU-only reduced host CPU by 8–45% at width 8 but took 2.4–4.5 times the CPU8 wall time. These controls use the deployed row dots; they do not measure the serving graph's tiled path.

At width 8 the vector split reduced latency 2.5–3.3 times versus the scalar split. Its lossless byte-expanded layout used 163,840 bytes per split versus 69,632/73,728 packed bytes, with 42–93 microseconds of one-time expansion and staging. A near-empty NPU job took 123–127 microseconds in the width-8 runs, longer than a clean CPU width-1 operator. A further trial should amortise submission over multiple routed experts and stages and avoid the expanded weight traffic. The screen did not establish LPDDR5 saturation, full-model speedup, or Mali prefill.

## Eight experts in one submission

The grouped path uses the same kernel, weights, work assignment and buffers as eight serial submissions. It sends one eighth of each expert's output rows to Zhouyi and computes the remainder on one seven-thread A720 team. The CPU controls use one team across all eight experts. The fixture varies both weights and activations across experts; it does not run the model's router or a full feed-forward block.

| Width | Tensor | CPU8 | CPU7 | Eight submissions | One submission | Host CPU, CPU8 / one submission |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | IQ4_XS | 326 | 291 | 2922 | 859 | 1480 / 2135 |
| 1 | Q4_K | 356 | 402 | 2248 | 799 | 2135 / 2668 |
| 8 | IQ4_XS | 1898 | 2023 | 3280 | 1845 | 10744 / 10787 |
| 8 | Q4_K | 2558 | 2879 | 2670 | 2580 | 16289 / 14971 |

Times are medians in microseconds, with seven scored repetitions per arm. Grouping reduced width-1 split latency by 65–71% versus serial dispatch, but the result was still 2.2–2.6x the CPU8 wall time. At width 8 one submission was 2.8% faster for IQ4_XS and 0.9% slower for Q4_K versus CPU8. Host CPU changed by +0.4% and -8.1%, below the proposed 25% saving. Both arms passed the independent reference, with a worst absolute error of `7.15e-7` and worst relative RMS error of `1.2e-7` across the split arms. Timings assume resident losslessly expanded weights; staging the eight slices took 248–545 microseconds and used 1,310,720 bytes per tensor. No model-wide residency, prefill, token parity or production speedup was validated.

## Prefill-shaped comparison

At 32 rows per expert across eight expert slices, the device-gated vector split lost to the installed CPU runtime's native `MUL_MAT_ID` graph. The graph uses the same quantised weights and F32 input values and dispatches through the normal CPU backend. Its timed path includes input copy and output layout conversion for the shared numerical check. Each run used three scored repetitions, two warm-ups and the same two activation batches. These are balanced, fixed expert assignments, without the model's actual prompt routing, attention or recurrent state.

| Tensor | CPU8 row dots | CPU routed graph | One NPU submission + seven A720s | Host CPU, graph / split |
| --- | ---: | ---: | ---: | ---: |
| IQ4_XS | 7.02 ms | 4.06 ms | 11.05 ms | 24.92 / 46.93 ms |
| Q4_K | 9.90 ms | 4.30 ms | 9.96 ms | 18.29 / 57.31 ms |

The split took 2.7x and 2.3x the CPU graph's wall time respectively, even with accelerator weights already staged. All scored arms passed against the independent reference; maximum observed absolute error was `8.34e-7`. An earlier combined run exceeded the host timeout during the second tensor, with no kernel fault or outstanding driver reference. The separate tensor runs completed within the existing freeze window; the module unloaded and the original inference PID and health checks passed.

```sh
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load 32 0 8 iq4_xs
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load 32 0 8 q4_k
```

The vector kernel repeats dot products for each input row. A [public Orion O6N port](https://github.com/Reonarudo/tinygrad-npu-examples/tree/0606e2b6abf351db639273fe8855dee5ff47eb5c/qwen3-30b-a3b) instead batches tokens by expert and uses the Zhouyi matrix unit. It reports 62.2 versus 29.6 tok/s at `pp512` for Qwen3-30B-A3B on that board. The available [matrix kernel](https://github.com/Reonarudo/tinygrad/blob/35d779018dc7bf4f4591c0f59ca2239593e1187d/extra/zhouyi/gemm_fp16.py) has a packed Q4_K input path, but no direct IQ4_XS path.

## Q4_K down projections on the matrix unit

The packed `q4m` matrix unit beat the native CPU routed graph at 24 and 48 rows per expert. The 32-row case lost: it pads to 48 rows and uses four launches, the same as the unpadded 48-row case. The test used the full `K=512`, `N=2048` down projections of eight layer-1 experts at IDs 0, 7, ..., 49. Each result is the median of seven scored repetitions after two warm-ups. Arms rotate order and use two synthetic activation batches, the same weights and the same output layout. The CPU arm uses the installed eight-A720 `MUL_MAT_ID` graph and includes input copy and output layout conversion. The matrix path includes FP16 conversion, tile packing, transfers, synchronisation and output unpacking. Weights are already resident during timing.

| Rows/expert | CPU graph wall | Matrix + NumPy unpack | Matrix + native unpack | Wall change vs CPU | Host CPU, graph / native |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 | 3.273 ms | 3.378 ms | 2.594 ms | -20.7% | 16.975 / 2.603 ms (-84.7%) |
| 32 (padded to 48) | 4.225 ms | 6.120 ms | 4.806 ms | +13.8% | 18.261 / 4.814 ms (-73.6%) |
| 48 | 6.837 ms | 6.786 ms | 5.362 ms | -21.6% | 26.795 / 5.374 ms (-79.9%) |

Bulk read into ordinary host memory plus native tile unpack reduced 48-row unpack from 1.858 to 0.420 ms. The mapped scalar variant passed after correcting the tile order, but took 12.711 ms at 24 rows versus 3.438 ms for bulk read and NumPy unpack, so it was removed. At 48 rows, the final path spent about 2.01 ms on readback, 1.75 ms in launch and wait, and 1.13 ms on input packing and transfer. Initial pack plus upload took about 100 ms for 5,283,840 resident weight bytes (4,718,592 bytes in the original GGUF). That setup cost is excluded from the steady-state times and rules out assuming the same win on cold experts.

Both matrix readback arms passed the independent float64 reference. Worst relative RMS error was 0.0921% versus the FP16-input reference, 0.0939% versus the original F32-input reference and 0.404% versus the CPU graph, which quantises activations to Q8_K. FP16 input rounding alone contributed about 0.0185% relative RMS. No full-model quality or token equivalence was tested.

```sh
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --matrix 32 0 8 q4m        # missing-device CPU control
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --matrix 24 0 8 q4m
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --matrix 32 0 8 q4m
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --matrix 48 0 8 q4m
```

### Held-out expert groups

The same `q4m` protocol passed with expert IDs 113, 120, ..., 162 for 48 and 96 rows and IDs 171, 178, 185 and 192 for 24 rows. The comparison used the installed CPU graph and the native matrix unpack, seven scored repetitions per arm, and two warm-ups. CPU elapsed times for the four-expert fixture included an outlier at 7.81 ms; all three matrix medians also beat their respective CPU minima.

| Rows/expert | Experts | NPU launches | CPU wall | Matrix wall | Wall change | Host CPU, graph / matrix |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 4 | 1 | 1.689 ms | 1.301 ms | -23.0% | 8.683 / 1.308 ms (-84.9%) |
| 48 | 8 | 4 | 6.904 ms | 5.285 ms | -23.4% | 26.825 / 5.297 ms (-80.3%) |
| 96 | 8 | 3 | 15.281 ms | 10.081 ms | -34.0% | 53.250 / 10.094 ms (-81.0%) |

Worst relative RMS error was 0.0939% against the FP16-input reference and 0.0957% against the F32-input reference. The 96-row runner used 32 tasks in three launches, versus 48 tasks in four launches at 48 rows; latency does not scale with row count alone. Readback cost 3.88 ms at 96 rows. Preparing the eight experts took about 99–101 ms and 5,283,840 resident weight bytes, outside the timer.

```sh
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --matrix 24 171 4 q4m
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --matrix 48 113 8 q4m
bash benchmarks/cix-p1/qwen4-zhouyi/run-cix.sh --load --matrix 96 113 8 q4m
```

The absent-device run checked both strict refusal and CPU fallback. The trial driver was unloaded, boot files and the serving PID were unchanged, local and LAN health passed, and all four 131072-token slots remained configured. Temporary dependencies and build output were removed.

A prefill candidate would keep IQ4_XS gate/up and model state on CPU and use the matrix unit only for eligible Q4_K rows. The [serving note](../../../docs/local/cix-p1/qwen4-zhouyi-serving.md) records real prompt routing, the weight budget and deployment checks. These operator tests did not measure complete prompts, concurrent requests, `q4f` or thermal behaviour.

## Prior-feature reuse checklist

| Feature and source | Applicability and implementation | Check |
| --- | --- | --- |
| Transient driver and matmul smoke, 13 December CIX report | Applied: match the running kernel, opt-in load, private device node, idle-slot check, bounded thaw and unload. | Verify binding, immutable boot files, journal, serving PID and health. |
| [Deployed quantised row kernels](../qwen4-cpu-kernels-20261207/README.md) | Applied: the diagnostic calls the installed ggml's Q8_K packing, IQ4_XS/Q4_K row dots and native routed graph. The matrix-unit screen reuses that graph as its CPU control. | Compare with float64 dots using the installed weight dequantiser, separating activation and weight rounding from hardware error. |
| [Zhouyi matrix runner](https://github.com/Reonarudo/tinygrad/blob/35d779018dc7bf4f4591c0f59ca2239593e1187d/extra/zhouyi/ops.py) | Adapted as an external dependency, using its pinned Q4_K panel packer and `gemm_gs` in `matrix.py`. No new device kernel or serving backend. | Compare packed Q4_K output with independently dequantised weights; time packing, launch and readback. |
| [Hybrid expert cache](../../../docs/local/cix-p1/qwen4-hybrid-20261206.md) | Deferred: this operator applies one bounded partition of output rows. No model-wide caching or placement changes. | Report weight staging separately; repeated resident expert timings cannot predict hit rates. |
| [CPU-owned prefill](../../../docs/local/cross-platform/gpu-prefill-staging.md) | Deferred: backend phase selection requires a separate serving change and model-state qualification. | No inference or server parity claimed. |
| [Gemma KV handoff](../../../docs/local/intel-i5-1340p/in-memory-kv-handoff.md) | Not applicable: this stateless operator does not move caches or model state. | No second context or tensor-state transfer. |
