# Qwen4 suffix lookup on CIX P1

On cix-acpi, prompt lookup with MTP fallback raised aggregate decode from 13.12 to 14.10 tok/s (+7.5%) across five valid turns in a Qwen4 tool-and-edit session. The gain was +9.8% over the four warm turns. The live service still uses MTP alone.

## Opt in

In a copy of the MTP-enabled llama-server invocation, replace `--spec-type draft-mtp` with the arguments in [`qwen4-suffix-mtp.args`](qwen4-suffix-mtp.args) (one argument per line):

```sh
--spec-type ngram-simple,draft-mtp \
--spec-ngram-simple-size-n 6 \
--spec-ngram-simple-size-m 8
```

Keep the existing MTP model, `--spec-draft-n-min 1` and `--spec-draft-n-max 1`. The n-gram matcher proposes what followed an earlier match of the current six-token suffix, with up to eight continuation tokens. MTP runs when there is no lookup proposal. The target verifies every draft. This uses the existing GGUF and requires no FITQ weights or code changes. To roll back, remove both n-gram size flags and restore `--spec-type draft-mtp`.

## CIX P1 measurements, 11 December 2026

Both arms used CPU build `5fd1bc2bb` pinned to eight Cortex-A720 cores (`0-1,6-11`), the same Qwen4-35B-A3B UD-IQ4_XS GGUF, Q8_0 KV, Q8_0 MTP head and Pi-LoRA at scale 1. Each arm ran with one slot, a 24,576-token context, greedy sampling and prompt reuse. A 5,931-token opening prompt was followed by four warm turns reusing about 6K tokens. The test held model and generation settings fixed except for the draft method.

| Turn | MTP generated tokens | MTP tok/s | Lookup + MTP generated tokens | Lookup + MTP tok/s |
|---|---:|---:|---:|---:|
| Initial artifact read | 29 | 13.468 | 29 | 11.195 |
| Rename a Python function from the tool result | 51 | 13.453 | 46 | 15.971 |
| Read the JSON fixture | 29 | 13.444 | 29 | 11.385 |
| Edit four JSON records from the tool result | 224 | 13.336 | 224 | 15.579 |
| Prose control | 80 | 12.154 | 86 | 12.299 |
| Longer opening tool call (both failed) | 75 | 10.726 | 75 | 10.152 |

Use total decode tokens divided by total decode time, excluding both prefill and each request's first token to match the server's `predicted_per_second` convention. From the rounded rates above, the warm turns are 13.09 vs 14.38 tok/s; the three valid turns with equal output length are 13.36 vs 14.47 tok/s (+8.3%). Including both failed longer attempts as a sensitivity check gives 12.68 vs 13.31 tok/s (+4.9%). Those failed attempts are not successful tool calls. Peak RSS was 23.58 vs 23.64 GiB and measured temperature peaked at 49 C.

All ten requests in the completed pair passed their semantic checks. The two tool calls and the JSON edit had matching output token IDs. Code fencing and prose varied, so the five-turn aggregate is a matched-task result, not fixed-output parity. At 7,506 prompt tokens both arms declined the opening tool call and hit the output cap; no warm-turn data exist for that context. The completed session's total wall time was 0.6% slower with lookup. These measurements cover a single slot and the throughput gain depends on the mix of copy-heavy edits and other turns.

To reproduce, use the same binary and weights in two isolated loopback runs. Start both with the same long background and tool schema; reuse that history while asking for an artifact read, a function rename that preserves its body, a second read, a JSON value edit that preserves the rest of the records, and a short prose answer. Check tool names and arguments, the renamed function's syntax tree, and the edited JSON before scoring. Record `timings.predicted_n`, `timings.predicted_ms`, `timings.cache_n`, and the pass or fail of each request. Report failed turns separately and repeat with reversed arm order before qualifying a production default.
