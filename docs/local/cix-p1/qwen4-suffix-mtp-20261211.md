# Qwen4 suffix lookup on CIX P1

On cix-acpi, raising the prompt-lookup draft cap from 8 to 12 tokens increased aggregate Qwen4 decode from 14.62 to 15.09 tok/s (+3.2%) across two fixture sets. Repeated edits gained 4.3%; the controls were flat. The live service still uses the 8-token cap with MTP fallback. The 12-token profile is opt-in.

## Opt in

In a copy of the MTP-enabled llama-server invocation, replace `--spec-type draft-mtp` with the arguments in [`qwen4-suffix-mtp.args`](qwen4-suffix-mtp.args) (one argument per line):

```sh
--spec-type ngram-simple,draft-mtp \
--spec-ngram-simple-size-n 6 \
--spec-ngram-simple-size-m 8
```

Keep the existing MTP model, `--spec-draft-n-min 1` and `--spec-draft-n-max 1`. The n-gram matcher proposes what followed an earlier match of the current six-token suffix, with up to eight continuation tokens. MTP runs when there is no lookup proposal. The target verifies every draft. This uses the existing GGUF and requires no FITQ weights or code changes. To disable lookup, remove both n-gram size flags and restore `--spec-type draft-mtp`.

For the [12-token profile](qwen4-suffix-mtp-12.args), change only `--spec-ngram-simple-size-m 8` to `--spec-ngram-simple-size-m 12`. To return to the live profile, restore `8`.

## Longer drafts versus indexed lookup, 11 December 2026

The CPU server, weights and single-slot configuration matched the earlier trial below. Two fixture sets varied the identifiers, archive length and request order. Each set used a fixed archived prefix, an arithmetic warm-up (5,234 or 7,148 prompt tokens), then four scored requests: change one field across five JSON records, rename a Python function without changing its body, write a prose explanation, and produce a JSON tool-argument object. The last case checked the object without dispatching a tool. Scored requests reused 4,206-6,225 prompt tokens. Runs used the same greedy settings and per-case output caps. The indexed comparison ran simple/map/map/simple; a deadline interrupted the last simple run, so that arm was repeated with the same fixtures and order. The 12-token runs followed the 8-token runs. Aggregate rates use decode time only, excluding each request's first token.

| Workload | Simple 6/8 tok/s | Indexed 6/8 tok/s (change) | Simple 6/12 tok/s (change) |
|---|---:|---:|---:|
| All scored turns | 14.62 | 14.14 (-3.3%) | 15.09 (+3.2%) |
| Repeated edits | 15.52 | 14.84 (-4.4%) | 16.19 (+4.3%) |
| JSON edits | 14.92 | 15.29 (+2.5%) | 15.47 (+3.7%) |
| Code renames | 18.14 | 13.44 (-25.9%) | 19.36 (+6.7%) |
| Prose and tool-argument controls | 11.96 | 11.95 (-0.1%) | 11.96 (<0.1%) |

The 12-token cap won both sets (+3.1%, +3.3% aggregate). All 24 scored requests across the three profiles passed their semantic checks. The 8- and 12-token simple profiles produced the same token IDs on all eight scored pairs. Indexed lookup matched seven of eight baseline token streams; one prose response differed. Peak process RSS was about 23.12 GiB and measured temperature peaked at 49 C. This is a targeted one-slot result at roughly 5K-8K prompt lengths. It does not measure four simultaneous requests or decode near the 131K slot limit.

The indexed arm used `--spec-type ngram-map-k,draft-mtp --spec-ngram-map-k-size-n 6 --spec-ngram-map-k-size-m 8 --spec-ngram-map-k-min-hits 1`. It offered 0 and 24 lookup tokens on the two renames, versus 80 on each with simple lookup. MTP took over. This comparison changes match selection as well as lookup cost: `ngram-map-k` retains one position per hash slot, requires room for a full continuation at that position, and limits a known key by its last accepted count. The trial did not isolate which rule caused each miss. Keep simple lookup for this workload mix.

The [TensorFold suffix recipe](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/68afe674bfcc35074fdbee3bf210c80b9da43dae/receipts/gb10-fitq-suffix-tune-cabb6ad1e-20261209/README.md) suggests two further tests. First, choose short or long proposals from recent verified-prefix acceptance and measured CPU verification cost, falling back to MTP when the expected tokens per verification second are lower. Use the fixed 12-token profile as the control. Second, if lookup itself is costly near 131K, test a request-local index that retains several recent positions per key, rechecks token equality and permits short continuations. Test acceptance and rename coverage as well as lookup time. The recipe's CUDA graph buckets, DFlash2 tree pruning and GPU offload settings do not transfer directly to this CPU/MTP configuration. Neither further policy was implemented in this trial.

## Earlier comparison against MTP alone, 11 December 2026

Prompt lookup at 6/8 raised aggregate decode from 13.12 to 14.10 tok/s (+7.5%) across five valid turns and by 9.8% across the four warm turns.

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
