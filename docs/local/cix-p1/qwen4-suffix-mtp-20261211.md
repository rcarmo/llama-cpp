# Qwen4 suffix lookup on CIX P1

Adaptive suffix drafting with MTP fallback is live on cix-acpi. It raised pooled Qwen4 decode from 15.04 to 17.37 tok/s (+15.5%) across two complete tool-and-edit sessions. The fixed 8- and 12-token profiles remain available.

## Production default: ranked suffix lookup

The [ranked profile](qwen4-suffix-mtp-adaptive-wide127-ranked.args) enables `--spec-ngram-simple-rank` with the existing adaptive cap of 127 and MTP1 fallback. Blocked-rung retry is off. This is the CIX service default, not a change to the generic `llama-server` defaults or to Strata. The service drop-in pins both the executable and its shared libraries under `~/.local/lib/llama-qwen4/5fd1bc2-adaptive-wide127-ranked/bin`. The runtime is `5fd1bc2bb` with the adaptive, wide and ranking/retry source patches (`782255254`, `97d9e8bc1` and `5f4049c10`), not a wholesale upgrade to main. It retains the existing embedded UI assets.

The release check compared ranking off and on with that same AArch64 binary in both orders, with one profiled pair and one unprofiled pair. Each arm ran a warm group of two parsed whole-file writes and two targeted edits, followed by one of the writes on its own. The fixtures differed from the first inventory screen. Tests used four 8K slots on CIX's spare cores (CPUs 2-5), the deployed weights, Q8_0 KV, MTP1 and Pi-LoRA at scale 1. All 20 parsed argument and AST checks passed, output lengths matched, and each timed request reused all but four prompt tokens. Native token IDs were not compared in this follow-up. At peak the host reached 49 C and had at least 50,915,604 KiB of available RAM.

| Pooled decode tok/s, first token excluded | Unranked | Ranked | Change |
|---|---:|---:|---:|
| Single warm write | 9.07 | 11.82 | +30.4% |
| Writes in the four-request mix | 3.93 | 4.54 | +15.5% |
| All four concurrent requests | 3.11 | 3.26 | +4.8% |
| Short edits in the four-request mix | 1.40 | 1.23 | -12.0% |

The concurrent mix improved in both pairs (+7.2% with profiling and +2.6% without); these are pooled request decode rates, not server-wide throughput. In the profiled pair, concurrent write replays fell from 28 to nine and their replay rows from 98 to 47. The short edits kept the same draft and replay counts in that pair, but the shared verifier batch averaged 21.9 rows at their sampling points instead of 19.4. The resulting latency trade-off is real on this mix; the isolated edit in the first screen was flat. The next comparison for latency-sensitive traffic is a staggered mix with short edits arriving during writes, on the production cores.

Perf at 79 Hz estimated 1,153 to 1,057 user CPU seconds (-8.3%), including model startup and prompt warm-up, with no lost samples. The largest costs remained Q8_0 dot products, tiled i8mm and IQ4_XS dot products. The largest tiled i8mm symbol rose from about 77.7 to 78.8 sampled CPU seconds while total CPU fell. Glibc `libmemusage` counted 6.354M to 6.238M allocations (-1.8%), 8.207 to 7.932 GB of allocation traffic (-3.4%) and a flat 2.816 GB tracked peak. The allocation counts do not include mmapped model weights. The improvement comes from reducing repeated verification, not changing the kernels or weakening the target checks.

An isolated ranked run retrieved a key from an 18,845-token prompt and returned it again with 18,841 cached tokens. This was a correctness and cache-reuse check, not a deep-context speed comparison or a full 131K fill. After the idle restart on cix-acpi, the executable and all seven mapped runtime libraries came from the ranked bundle. The live service retained four 131072-token slots and passed LAN health, the embedded UI, an exact parsed `read` call and streamed arithmetic with `[DONE]`. The first restart was rolled back when the SSE test script did not handle a null content delta; the corrected check passed against both the restored service and the ranked service.

See the [service runbook](qwen4-service-runbook.md#roll-back) for the exact previous cap-127 drop-in. The [unranked profile](qwen4-suffix-mtp-adaptive-wide127.args) remains the comparison and rollback configuration.

### Speed against llama.cpp without suffix lookup

The production policy decoded a warm, copy-heavy JSON edit **47.0% faster than target-only llama.cpp and 26.3% faster than MTP alone** in a matched CIX check on 12 December 2026. All three arms used the installed ranked bundle, so this measures drafting policy on the same tuned fork. It is not a comparison with an unmodified upstream build, and the gain does not include prefill.

| Pooled decode tok/s, first token excluded | No speculation | MTP1 only | Ranked suffix + MTP1 |
|---|---:|---:|---:|
| Nine-record JSON edit, one field changed | 8.92 | 10.38 | 13.11 |
| Low-overlap arithmetic JSON | 9.00 | 10.26 | 10.24 |

The arms ran in order none/MTP1/ranked, then ranked/MTP1/none. All used one 8K slot on CIX cores 2-5, the deployed Qwen4 UD-IQ4_XS weights, Q8_0 KV, Pi-LoRA at scale 1, and greedy sampling. The target-only arm used `--spec-type none` with no draft model; MTP1 used `--spec-type draft-mtp` with the deployed Q8_0 head and a one-token draft. Ranking used the live flags above. All 12 JSON checks passed, and the 346 native token IDs on each copy matched across all six runs. Every timed call reused all but four prompt tokens. Peak temperature was 50 C and minimum available RAM was 52,602,500 KiB. Production stayed idle, and process CPU sampling found no competing inference or benchmark job.

The low-overlap result is essentially flat versus MTP1. It generated 26 tokens without speculation and 34 with MTP1, with equivalent JSON, so its higher per-token rate versus target-only did not make that request faster: decode took about 3.22 s with ranking versus 2.78 s without speculation. Use the copy result as a workload-specific estimate, alongside the concurrent mix and short-edit results above. No single speedup applies to all traffic.

## Opt-in 127-token ceiling

The [wide profile](qwen4-suffix-mtp-adaptive-wide127.args) adds 63- and 127-token rungs to the 8/12/31 controller. Use the separate `~/.local/lib/llama-qwen4/5fd1bc2-adaptive-wide127/bin/llama-server` on cix-acpi, or build `llama-server` from this fork. Replace the existing suffix arguments with this profile; keep the Q8_0 MTP head and `--spec-draft-n-min 1 --spec-draft-n-max 1`. Run on loopback with isolated state for experiments. This was the first cap-127 deployment; the ranked profile above supersedes it. The original bundle and drop-in remain available for rollback.

The controller can go above 31 only while one request is processing. It checks for a full continuation and at least 16 matching tokens for 63 drafts or 32 for 127. The target verifies every draft. The controller reuses the original-window replay accounting, checks measured verify cost and drops back on a miss or rejection. By default the simple matcher tests one matching position; the separate indexed alternative was slower on the earlier mixed workload.

In one matched, single-slot, greedy 48-entry Python rename on the native `5fd1bc2bb` backport, both caps produced the expected edit and the same 1,281 token IDs from a 1,330-token prompt. Decode rose from 21.20 tok/s at cap 31 to 23.54 at cap 127 (+11.1%, first token excluded); prefill was 28.68 and 28.58 s respectively. The wider arm committed one 63-token proposal and three full 127-token proposals. It ran first. Both runs sampled 49 C after generation. An earlier longer copy hit the client deadline without a scored result. The production process exited cleanly during that earlier attempt; the cause was not established. The shorter pair thawed the replacement process without changing its PID, and all four 131K slots returned healthy.

The native controller CTest passed, including clipping, contention, cost backoff and fallback. The copy pair establishes reachability, not a gain on held-out tool sessions or concurrent workloads. The wider rungs have no CPU/heap qualification for promotion.

## Ranking suffix matches and retrying a blocked width

The cap-127 controller stopped at 12 drafts on a captured Pi `write`: the newest six-token match led to a wrong next token, while an older match shared 16 tokens of preceding context. The failed probe's timing estimate then blocked promotion after another 22 full eight-token accepts. The older match's 127-token forward agreement was established in replay; it was not information the matcher could see at the time.

Two independent server flags leave the default unchanged:

* `--spec-ngram-simple-rank` prefers the longest backwards match among up to 16 recent candidates within 4,096 positions of the newest match. It inspects at most 128 tokens backwards per candidate, keeps the newest on ties and only copies tokens already in history.
* `--spec-ngram-simple-retry` requires adaptive mode. Two consecutive full accepts on strong matches let the controller retry a timing-blocked rung once per request per rung, subject to the same width, row and single-active guards. A full-width retry replaces the old timing sample; normal rejection, replay accounting and MTP fallback still apply.

On 12 December 2026 a single GCC 14.2 AArch64 candidate based on `d012775f9` ran baseline/ranking/retry/both and the reverse order, on CIX cores 2-5. Every arm used one 8K slot, cap 127, Qwen4-35B-A3B UD-IQ4_XS, Q8_0 KV, MTP1 and Pi-LoRA at scale 1. Each arm replayed a reconstructed Pi history (a targeted Python `edit` and a near-verbatim nine-row inventory `write` with one stock change), plus a low-overlap arithmetic JSON request. Prompts reused all but four tokens. All 24 timed responses passed the tool-argument, Python AST or JSON checks and matched the baseline's native greedy token stream for their fixture. Two separate OpenAI-compatible edit calls also returned the exact parsed arguments. Tool results were inert; this was not a full agent session. Peak temperature was 50 C and minimum available RAM was 52,677,184 KiB.

| Pooled decode tok/s, first token excluded | Baseline | Ranking | Retry | Both |
|---|---:|---:|---:|---:|
| All requests | 9.45 | 10.75 | 9.41 | 10.12 |
| Whole-file write | 9.83 | 11.72 | 9.78 | 10.82 |
| Targeted edit | 7.26 | 7.25 | 7.26 | 7.17 |
| Low-overlap JSON | 10.99 | 11.00 | 10.98 | 10.98 |

Ranking gained 13.75% overall and 19.27% on the write without going beyond 12. It reduced initial verifier rows from 371 to 341 and replay rows from 58 to 25, with 12 checkpoint restores falling to five. Retry alone spent its extra 12-token offer on a miss in both rounds. Together the flags accepted full 12-, 31- and 63-token windows, then 91 of 127. That 127-token probe contributed to 119 replay rows per write, taking total target verification to 28.77 s versus 26.43 s with ranking alone. A wider offer is not necessarily a faster one.

A separate profiled write pair reproduced the same token IDs and cut warm decode from 32.33 to 27.03 s. Perf at 79 Hz estimated 308.1 to 287.8 user CPU seconds (-6.6%), including startup and prompt warm-up, with no lost samples. Q8_0 dots dominated at 25.35% and 25.16%, followed by tiled i8mm and IQ4_XS dots. One i8mm tile rose from roughly 13.1 to 13.4 sampled CPU seconds while total CPU fell. The timed ranking scan added about 0.06 ms across the entire write; the gain came from less target and replay work, not faster kernels. Glibc `libmemusage` counted 5,016,325 to 4,999,219 allocation calls (-0.34%) and 2.702 to 2.648 GB of allocation traffic (-2.0%), with an unchanged 1.191 GB tracked heap peak. This counts malloc, calloc and realloc, not mmapped model weights or total RSS; it does not attribute allocations to call stacks.

Ranking alone was the candidate selected for the release checks above. Retry remains an experiment. Native CTest and UBSan cover false matches, scan bounds, stale-rate recovery, rejection, clipping and the wide contention guard. Raw profiling data and trial builds were removed after analysis.

| Prior feature and source | Status and implementation | Evidence |
|---|---|---|
| Newest-first simple scan (`common/ngram-map.cpp`) | Adapted with bounded ranking and unchanged default | Matcher tests and same-binary four-arm screen |
| Adaptive ladder and original-window feedback (`common/ngram-adaptive.h`, `tools/server/server-context.cpp`) | Adapted with bounded retrial; verification and feedback path unchanged | Controller tests and traced 12/31/63/127 offers |
| MTP fallback and prompt reuse (`common/speculative.cpp`, server cache) | Applied unchanged | Edit and JSON controls, MTP proposals, cache counters |
| Indexed `ngram-map-k` | Deferred after the prior mixed-workload regression | Earlier indexed comparison; not part of this matrix |

## Adaptive drafts for tool-and-edit sessions

Use [`qwen4-suffix-mtp-adaptive.args`](qwen4-suffix-mtp-adaptive.args) on a server build that supports `--spec-ngram-simple-adaptive`. Keep the Q8_0 MTP head and `--spec-draft-n-min 1 --spec-draft-n-max 1`. The picker starts at 8, tries 12 and then 31 after fully verified copies, and checks measured committed tokens per elapsed verification window before widening again. The estimate includes replay cost and may include other work in a shared server batch. A miss or partial acceptance resets the width; accepting less than half skips lookup for one round, letting MTP propose. The estimates reset on the next request. The controller does not compare the measured MTP rate against lookup, and the 31-token ceiling is specific to this CPU trial. For fixed 6/8, remove `--spec-ngram-simple-adaptive` and set `--spec-ngram-simple-size-m 8`.

The native candidate used `5fd1bc2bb` with the adaptive patch, GCC 14.2, eight Cortex-A720 cores, one 24,576-token slot, Qwen4-35B-A3B UD-IQ4_XS, Q8_0 KV, MTP1 and Pi-LoRA at scale 1. Every arm used the same binary and greedy settings. The two complete fixtures ran in orders 8/adaptive/12/31 and adaptive/8/31/12. Each round exercised two parsed read-only tool calls with exact argument checks and inert results, a Python AST-checked rename, a JSON edit after test feedback, and a short review. Effective inputs ranged from 222 to 4,865 tokens, with 252 to 4,826 reused on warm turns. All 40 complete-session checks passed.

| Decode tok/s | Fixed 8 | Fixed 12 | Fixed 31 | Adaptive 8/12/31 |
|---|---:|---:|---:|---:|
| Session A | 15.16 | 15.38 | 15.96 | 17.08 |
| Session B | 14.93 | 15.46 | 16.64 | 17.65 |
| Pooled (first token excluded) | 15.04 | 15.42 | 16.31 | 17.37 |
| Code renames | 15.13 | 18.23 | 23.42 | 21.71 |
| JSON edits | 16.28 | 13.88 | 13.22 | 15.30 |
| Parsed tool calls | 12.31 | 11.44 | 9.36 | 12.20 |
| Low-repetition reviews | 12.03 | 11.64 | 11.01 | 11.78 |

Adaptive won both complete sessions (+12.6% and +18.2% over fixed 8). The pooled rename gained 43.5%; JSON edits lost 6.0%, tool calls lost 0.9%, and reviews lost 2.1%. The combined edits gained 19.7%. Seven of ten paired token streams matched; JSON formatting and review text accounted for the other three. In a separate 2,655-token opening check, both fixed 8 and adaptive described the requested read instead of calling the tool and produced the same token IDs. Those requests did not continue and are excluded from the complete-session table. Peak unprofiled RSS on the larger complete session grew by 21 MiB over fixed 8, to 23.78 GiB. Maximum sampled temperature across the matrix was 51 C.

### Four slots and rollback

One matched four-slot run per arm passed all 16 tool-call and JSON checks. Both arms reused 235 prompt tokens per edit. Pooled decode was 5.24 versus 5.36 tok/s (+2.4%), using the same sum-of-decode-times metric as the single-slot trials. The four short JSON edits fell from 6.03 to 5.62 tok/s (-6.7%); opening tool calls were faster in this pair, with different batch overlap despite matching output lengths and semantics. Peak RSS rose by 277 MiB to 32.45 GiB. An earlier four-slot run with larger JSON fixtures hit its 110-second client deadline before completing the edits. These checks cover concurrent short requests on four configured 131,072-token slots; they did not fill those slots or establish a concurrent throughput gain beyond this pair.

The original cap-31 promotion pinned `~/.local/lib/llama-qwen4/5fd1bc2-adaptive-suffix/bin`. That promotion passed binary and library mapping checks, LAN UI, four concurrent tool-and-JSON dialogues, prompt reuse, and SSE arithmetic. To restore cap 31 from the current cap-127 deployment, use `pi-lora.before-wide127.conf` from the rollback directory below; it restores both the executable and library path. The model, Pi-LoRA scale, MTP head, Q8_0 KV and four-slot configuration are unchanged.

To restore the exact fixed 6/8 setup on cix-acpi, wait until all four LAN `/slots` entries report `is_processing: false`, then run:

```sh
unit=llama-qwen4-cix-p1.service
user_units="$HOME/.config/systemd/user"
cp -p -- "$user_units/rollback/$unit/pi-lora.before-adaptive-suffix.conf" \
    "$user_units/$unit.d/pi-lora.conf" &&
systemctl --user daemon-reload && systemctl --user restart "$unit"
```

Check `/health`, the four slot sizes and a request against the live model alias after the restart. Only the drop-in needs restoring; `current` was left on the old bundle.

### CPU and allocations

A matched parsed-read and rename pair reproduced the gain with both profilers and the same output lengths. At 79 Hz, perf sampled 608 versus 537 user CPU seconds (fixed 8 vs adaptive, -11.6%). The largest kernels were Q8_0 dot products (25.1% vs 26.0%), IQ4_XS expert dot products and tiled i8mm. The larger i8mm tile's share rose from 5.65% to 7.51% as the target processed wider windows, while total CPU time fell. Speculative checkpoint restores dropped from 22 to 7 (109 to 35 ms in the restore calls alone); the trace recorded one replay for each restore and a maximum original proposal of 31. The policy reduces repeated target evaluations without changing the kernels or skipping verification.

Heaptrack recorded 2.740M versus 2.708M allocation calls (-1.2%), 593K versus 580K temporary allocations (-2.2%), and 2.84 GB peak heap for both at the tool's display precision. Model-load UTF-8 conversion accounted for 248K temporary calls per arm at the identified stack, and scheduler and tensor buffers dominated the resolved peak. About 1.01M fixed-arm allocation events appeared under an unresolved symbol, so the stack breakdown cannot attribute the full difference. The controller has bounded per-slot state and does not allocate per observation. Tokeniser and scheduler tuning would address shared model startup costs and is outside this decode change.

### Reused paths

| Feature and source | Status | Check |
|---|---|---|
| Simple suffix scan (`common/ngram-map.cpp`) | Applied; only its width changes | Same-binary 8/12/31/adaptive matrix |
| Ordered draft selection and MTP (`common/speculative.cpp`) | Applied; a lookup miss leaves the slot eligible for MTP | Parsed reads and the low-repetition review |
| Recurrent checkpoints (`tools/server/server-context.cpp`) | Adapted; feedback preserves the original offer and verified prefix | CPU trace and `test-ngram-adaptive`, including zero accepted tokens |
| Prompt reuse and Pi-LoRA | Applied without changes | Warm-turn cache counts and exact tool/AST/JSON checks |
| Multi-position suffix indexing | Deferred; a separate indexed comparison lost 3.3% overall | Fixed-width indexed comparison below |

## Fixed-width profiles

In a copy of the MTP-enabled llama-server invocation, replace `--spec-type draft-mtp` with the arguments in [`qwen4-suffix-mtp.args`](qwen4-suffix-mtp.args) (one argument per line):

```sh
--spec-type ngram-simple,draft-mtp \
--spec-ngram-simple-size-n 6 \
--spec-ngram-simple-size-m 8
```

Keep the existing MTP model, `--spec-draft-n-min 1` and `--spec-draft-n-max 1`. The n-gram matcher proposes what followed an earlier match of the current six-token suffix, with up to eight continuation tokens. MTP runs when there is no lookup proposal. The target verifies every draft. This uses the existing GGUF and requires no FITQ weights or code changes. To disable lookup, remove both n-gram size flags and restore `--spec-type draft-mtp`.

For the [12-token profile](qwen4-suffix-mtp-12.args), change only `--spec-ngram-simple-size-m 8` to `--spec-ngram-simple-size-m 12`. To return to the fixed baseline, restore `8`.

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

## Wide-copy recipe and CPU limits, 11 December 2026

The [TensorFold widecopy-127 receipt](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/185296c8be8723ac8a6b7027453f01750a04808a/receipts/blackwell-fitq-dualarch-widecopy-127-20261211/README.md) compared a 31-token baseline, unguarded widening and a guarded policy. On GB10, the guarded policy gained 51.9% on a 1,600-token verbatim copy and 16.1% on a light edit. Its prose, fresh code and conversation controls averaged -0.29%; the four-stream control changed by -0.13%. On the RTX 5090, long pure copies gained 92-98% in the 40-prompt panel, while heavy rewrites and short thinking-on quotes gained little. The high-copy cells are stress tests, not tool-driven agent sessions.

The [engine policy](https://github.com/aktor-lab/TensorFold/blob/1b61bf0dae8deea58670991c32c2a4b65a233d6f/zig/src/families/flashnext/drafts.zig) first chooses a normal draft length using observed acceptance grouped by suffix-match length and estimated verification cost. It falls back to DFlash2 when lookup is not expected to beat it. A lone stream can consider 63 or 127 proposals only after at least 31 copy tokens have been accepted in a verification round. A rejection or a DFlash2 round clears this eligibility. The upper bucket also needs enough known continuation and cannot exceed four times the matched suffix length. The GPU-specific costs and CUDA graph buckets are not CPU measurements.

On cix-acpi, the same CPU build and model compared fixed caps at a six-token match. One single-slot sweep used a 32-entry Python mapping for verbatim copy and function rename (728 output tokens each), plus fresh prose (101 tokens). The code responses started after a supplied opening fence and stopped at the closing fence; checks compared the copied source and the expected renamed syntax tree. The effective inputs were 959-1,694 tokens, with prompt reuse enabled. All 15 scored requests passed and the output token IDs matched the 8-token arm. The caps ran in ascending order, once per case. The largest two caps worked, but neither beat 31 across the two copy-heavy cases.

| Fixed cap | Verbatim tok/s | Light edit tok/s | Copy aggregate tok/s | Prose tok/s |
|---|---:|---:|---:|---:|
| 8 | 15.35 | 15.27 | 15.31 | 13.26 |
| 12 | 18.50 | 18.66 | 18.58 | 13.35 |
| 31 | 22.69 | 23.37 | 23.03 | 13.25 |
| 63 | 21.64 | 22.94 | 22.27 | 13.32 |
| 127 | 21.57 | 24.25 | 22.83 | 13.29 |

A separate held-out OpenAI chat loop used automatic tool selection. The model called `read_artifact` for source and a manifest; the client validated each call and returned only the matching inert fixture. The remaining turns renamed the function, edited the manifest after scripted test feedback, and wrote a short review. Checks covered the exact tool arguments, the renamed syntax tree, JSON values and a prose review with no tool call. All 15 scored turns passed. Inputs ranged from 1,357 to 3,033 tokens, and warm turns reused 1,387-2,996. There was one run per cap, in the order 8/12/31; the 63- and 127-token caps were not tested in this loop. Each pair of tool-call outputs and the rename matched token IDs across caps; the 12-token JSON and both wider-cap reviews differed. Peak process RSS was 23.53 GiB and sampled temperature peaked at 51 C.

| Agent turn | Cap 8 tok/s | Cap 12 tok/s | Cap 31 tok/s |
|---|---:|---:|---:|
| Read source tool call | 12.24 | 11.79 | 10.00 |
| Rename from tool result | 15.59 | 18.39 | 25.60 |
| Read manifest tool call | 11.64 | 10.95 | 8.41 |
| JSON edit after feedback | 19.49 | 14.02 | 13.97 |
| Low-repetition review | 12.18 | 11.40 | 11.38 |
| Aggregate decode | 15.81 | 14.95 (-5.4%) | 16.31 (+3.2%) |

The first verbatim and light-edit probes were rejected because the 8-token baseline added unrequested commentary; the first required-tool probe hit the output cap without a parsed tool call. These pilot requests are excluded from the tables. The corrected sweep and auto-tool loop use separate workloads and are not an ABBA replication of the recipe. Thinking-on, concurrent traffic, long-context limits near 131K and the actual adaptive policy were not measured. The live service resumed with the original 6/8 flags.

## Design notes from the fixed-cap trial

The 31-token cap gained 64% on the agent's rename while losing 28% on its JSON edit and second tool call. This is a reason to port the recipe's adaptive decision, not to make 31 the default. Keep a request-local estimate of verified prefix length, make normal width and MTP fallback decisions by expected tokens per measured CPU verify second, and only widen after a confirmed full copy. Keep the 31/63/127 buckets as experiment arms; drop the wider buckets if CPU and checkpoint costs outweigh their acceptance gains. A bounded multi-match index is a separate change: retain several recent positions per key, recheck token equality and permit short continuations before benchmarking it against the simple matcher.

The controller must observe the original offered length and its verified prefix once. In `tools/server/server-context.cpp`, a partial acceptance may restore a checkpoint and replay the accepted prefix plus a replacement token. Counting the replay as another success would widen after a rejection. Record the original outcome, apply it only after successful commit, and keep the existing drafter acceptance callbacks and sampler behaviour unchanged. Clear widening state on request start, a lookup miss, a partial acceptance or MTP fallback. Measure verification and replay cost at matched context sizes and active slot counts. Compare the opt-in controller with fixed 8, 12 and 31 on held-out tool loops, reporting repeated turns and short tool calls separately. The fixed-cap trial did not exercise the controller; the adaptive results are above.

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
