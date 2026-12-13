# Qwen4 service runbook (CIX P1)

Permanent user service for Qwen4-35B-A3B UD-IQ4_XS with Q8_0 MTP on the CIX P1. The IQ4_XS model was enabled on 6 December 2026 after the [hybrid placement campaign](qwen4-hybrid-20261206.md). The `08345f0` runtime with the AArch64 kernel and build changes was deployed on 7 December 2026 after the [CPU kernel campaign](qwen4-cpu-kernels-20261207.md). The 5 December UD-Q4_K_M profile remains the fallback model and `37f8eda` the fallback runtime.

| Item | Value |
|---|---|
| Unit | `llama-qwen4-cix-p1.service` (systemd user unit, user `me`) |
| Unit source | [`tools/systemd/user/llama-qwen4-cix-p1.service`](../../../tools/systemd/user/llama-qwen4-cix-p1.service) |
| Installed unit | `~/.config/systemd/user/llama-qwen4-cix-p1.service` |
| Boot start | `WantedBy=default.target`, unit enabled, `loginctl` linger enabled for `me` |
| Endpoint | `http://192.168.1.209:9931/` (Web UI), `/v1/...` OpenAI API, `/health` |
| Model alias | `qwen4-35b-a3b-iq4-xs` (`qwen4-35b-a3b-q4-k-m` remains a compatibility alias) |
| Live runtime | `~/.local/lib/llama-qwen4/5fd1bc2-adaptive-wide127-ranked/bin`, pinned by `pi-lora.conf` |
| Suffix policy | [Ranked adaptive 8/12/31/63/127 with MTP1 fallback](qwen4-suffix-mtp-20261211.md#production-default-ranked-suffix-lookup); retry off |
| Models | `~/models/Qwen4-35B-A3B-IQ4_XS/`, draft in `~/models/Qwen4-35B-A3B/` ([manifest](../../../benchmarks/cix-p1/qwen4-35b-a3b-hybrid-20261206/models.json)) |
| Qualification | [service-qualification.json](../../../benchmarks/cix-p1/qwen4-cpu-kernels-20261207/service-qualification.json) (7 December), [previous](../../../benchmarks/cix-p1/qwen4-35b-a3b-hybrid-20261206/service-qualification.json) |
| Pi provider | `local-qwen4/qwen4-35b-a3b-iq4-xs` in `~/.pi/agent/models.json` ([Register Pi](#register-pi)) |

The service listens on all interfaces with no API key, and CORS allows all origins. The owner accepted LAN exposure. Do not forward this port outside the LAN.

## Unit file

This is the base unit. The installed `~/.config/systemd/user/llama-qwen4-cix-p1.service.d/pi-lora.conf` resets `ExecStart` and pins `LD_LIBRARY_PATH` and the executable together to the ranked bundle. The drop-in keeps the model, threads, context and aliases below, enables Pi-LoRA at scale 1, and replaces the drafter options with:

```sh
--spec-type ngram-simple,draft-mtp --spec-ngram-simple-size-n 6 \
  --spec-ngram-simple-size-m 127 --spec-ngram-simple-adaptive --spec-ngram-simple-rank \
  --spec-draft-n-min 1 --spec-draft-n-max 1
```

Do not add `--spec-ngram-simple-retry` to the production command. Restart only when all four `/slots` entries are idle. Updating the `current` symlink does not change the pinned drop-in.

```ini
[Unit]
Description=Qwen4-35B-A3B UD-IQ4_XS with MTP on CIX P1 (CPU, LAN Web UI on port 9931)
Documentation=https://github.com/rcarmo/llama-cpp/blob/master/docs/local/cix-p1/qwen4-service-runbook.md
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
# Pinned copy of llama-server and its shared libraries; see the runbook.
Environment=LD_LIBRARY_PATH=%h/.local/lib/llama-qwen4/current/bin
Environment=OMP_NUM_THREADS=8
Environment=MALLOC_ARENA_MAX=2
# Cortex-A720 cores only. CPUs 2-5 are Cortex-A520 and slow the worker pool.
CPUAffinity=0 1 6-11
ExecStart=%h/.local/lib/llama-qwen4/current/bin/llama-server \
    --model %h/models/Qwen4-35B-A3B-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --spec-draft-model %h/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --spec-type draft-mtp --spec-draft-n-min 1 --spec-draft-n-max 1 \
    --host 0.0.0.0 --port 9931 --webui \
    --ctx-size 524288 --parallel 4 \
    --threads 8 --threads-batch 8 --threads-draft 8 --threads-batch-draft 8 --poll 0 \
    --batch-size 2048 --ubatch-size 1024 --cache-prompt \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --device none --spec-draft-device none --n-gpu-layers 0 --n-gpu-layers-draft 0 \
    --alias qwen4-35b-a3b-iq4-xs,qwen4-35b-a3b-q4-k-m
Restart=on-failure
RestartSec=10
TimeoutStopSec=90
KillSignal=SIGTERM
# Model pages are file-backed; 52G leaves room for the 30 GB mapping, K/V and buffers.
MemoryMax=52G
MemorySwapMax=0
TasksMax=256
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=default.target
```

## Options

### Environment and placement

| Setting | Reason |
|---|---|
| `LD_LIBRARY_PATH` | The copied binary keeps a `RUNPATH` into the agent build tree. `LD_LIBRARY_PATH` is searched first, so the pinned runtime libraries load instead. |
| `OMP_NUM_THREADS=8` | Matches the eight worker threads. |
| `MALLOC_ARENA_MAX=2` | Limits glibc arenas for the long-running HTTP process. |
| `CPUAffinity=0 1 6-11` | Restricts all threads to the eight A720 cores. Adding the A520 cores cut decode to 3-4 tok/s. |

### Model and speculation

| Option | Reason |
|---|---|
| `--model ...UD-IQ4_XS...00001-of-00002.gguf` | First IQ4_XS shard; llama.cpp loads the matching second shard by name. The 288-token mixed workload screened 11.817 tok/s. |
| `--spec-draft-model mtp-...Q8_0.gguf` | Separate Q8_0 MTP head published with the model. |
| `--spec-type ngram-simple,draft-mtp` | Ranked suffix lookup first, then native MTP when no suffix draft is available. The base unit alone uses MTP. |
| `--spec-draft-n-min 1 --spec-draft-n-max 1` | Depth 1 measured 9.232 tok/s against 7.173 at the default depth 3 (pre-optimization build). |
| `--alias` | `iq4-xs` is canonical. The old `q4-k-m` alias remains accepted for existing clients. |

### Network and UI

| Option | Reason |
|---|---|
| `--host 0.0.0.0 --port 9931` | LAN access on all interfaces. |
| `--webui` | Embedded Web UI (enabled by default; stated explicitly). |

### Context and threads

| Option | Reason |
|---|---|
| `--ctx-size 524288 --parallel 4` | Four concurrent conversations, each slot 131072 tokens (the pool is split evenly). Q8_0 K/V for the 10 attention layers is about 1.3 GiB per 128K tokens, so roughly 5.2 GiB total for all four slots, well inside `MemoryMax=52G`. Qwen4 QSA attends to at most 2048 cells, so attention cost does not grow with the reserved size; measured against one 128K slot, four slots cost 2.6% single-stream decode and 6.4 GiB RSS. Pi declares 131072 tokens, matching the per-slot size. |
| `--threads 8 --threads-batch 8` | Target model decode and prompt workers, one per A720 core. |
| `--threads-draft 8 --threads-batch-draft 8` | Same worker count for the MTP context. |
| `--poll 0` | Has no effect with the OpenMP build: OpenMP manages its own waits (9.942 against 9.902 tok/s target-only with `--poll 50`). Do not use `--poll 0` with a `GGML_OPENMP=OFF` build; see the [kernel report](qwen4-cpu-kernels-20261207.md#threading). |

### Batching, cache and devices

| Option | Reason |
|---|---|
| `--batch-size 2048 --ubatch-size 1024` | pp2048 52.72 tok/s against 51.66 with ubatch 512 and 52.84 with 2048 (tiled matmul windows hold up to 256 rows per expert). |
| `--cache-prompt` | Reuse the common prefix between turns. |
| `--cache-type-k q8_0 --cache-type-v q8_0` | Half the F16 cache memory; with the Q8_0 GQA attention path, prefill is faster than with F16 (26.58 against 23.07 tok/s before the tiled change). |
| `--device none --spec-draft-device none` | Keeps every operation on the CPU. The Vulkan library is present, but PanVK loses the device on this model. |
| `--n-gpu-layers 0 --n-gpu-layers-draft 0` | No GPU layers for the target or draft model. |

### Service lifecycle and limits

| Setting | Reason |
|---|---|
| `Restart=on-failure`, `RestartSec=10` | Restart after crashes; a SIGKILL test restarted it in 10 s. |
| `TimeoutStopSec=90` | Lets an in-flight request finish. |
| `MemoryMax=52G` | Above the IQ4_XS model mapping (about 30 GB once fully faulted), K/V and compute buffers, below the 62 GiB RAM. Model pages are charged to the cgroup that first reads them. |
| `MemorySwapMax=0` | Keeps the K/V cache out of zram. |
| `NoNewPrivileges`, `PrivateTmp` | Basic hardening; both work in this user manager. |

## Retune, 8 December 2026

`-fa on` and `--checkpoint-min-step 1024` were compared with the installed unit on runtime `5fd1bc2`; both were within noise for decode and prompt-cache reuse, so the unit keeps the defaults. See the [DFlash2 report](qwen4-dflash2-20261208.md#retune).

## Alternative drafter: DFlash2

RadixArk's Qwen4 DFlash2 drafter is installed in `~/models/Qwen4-35B-A3B-Dflash2/` (Q8_0 and BF16 GGUF) and works with runtime `5fd1bc2` or later. It decodes at 12.83-13.04 tok/s against 12.99-14.15 tok/s for MTP in the same trial, so it is not enabled. To switch, replace `--spec-draft-model`, `--spec-type`, `--spec-draft-n-min` and `--spec-draft-n-max` in the unit with:

```sh
--spec-type draft-dflash --spec-draft-model %h/models/Qwen4-35B-A3B-Dflash2/Qwen4-35B-A3B-Dflash2-q8_0.gguf --spec-draft-n-max 1
```

Longer DFlash drafts are slower on this CPU. See the [DFlash2 report](qwen4-dflash2-20261208.md).

## Not set

- CPU governor: the host default is `schedutil`. On the qualified build, `schedutil` measured 12.093 tok/s against 12.127 for `performance` (0.3%, noise), so no persistent governor change was made.
- API key: none, by owner decision. Add `--api-key-file` if the exposure changes.

## Install or reinstall

```sh
# 1. Build: Armv9.2/Cortex-A720 flags, OpenMP, CPU only, Web UI from source (Node >= 22 on PATH)
benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/build.sh

# 2. Pin a runtime named after the commit
b=tmp/llama-cpp/build/llama-cpp-3371869768/cix-p1-a720/bin
rt=~/.local/lib/llama-qwen4/$(git rev-parse --short=7 HEAD)
mkdir -p "$rt/bin"
cp -a "$b"/llama-server "$b"/llama-bench "$b"/libggml*.so* "$b"/libllama.so* "$b"/libllama-common.so* "$b"/libmtmd.so* "$b"/libllama-server-impl.so "$b"/libllama-bench-impl.so "$rt/bin/"
LD_LIBRARY_PATH="$rt/bin" ldd "$rt/bin/llama-server" | grep 'not found' || echo ok

# 3. Switch and install the unit
ln -sfn "$(basename "$rt")" ~/.local/lib/llama-qwen4/current
install -m 0644 tools/systemd/user/llama-qwen4-cix-p1.service ~/.config/systemd/user/
systemd-analyze --user verify ~/.config/systemd/user/llama-qwen4-cix-p1.service
systemctl --user daemon-reload
systemctl --user enable --now llama-qwen4-cix-p1.service
sudo loginctl enable-linger me   # already enabled on this host
```

The [kernel report](qwen4-cpu-kernels-20261207.md#build-settings) documents each build setting. A new runtime is not live until the service restarts. Never point `current` at the agent build tree: later agent builds would change the live binary.

## Register Pi

Pi on this host uses the service as the `local-qwen4` provider through the OpenAI-compatible endpoint. Pi's built-in llama.cpp provider expects a router (`llama serve`); this service runs one model, so it is registered in `models.json`.

Back up the registry, then merge only the `local-qwen4` provider:

```bash
set -euo pipefail
models="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/models.json"
[ -f "$models" ] || printf '{"providers":{}}\n' > "$models"
cp -a "$models" "$models.bak-local-qwen4-$(date +%Y%m%dT%H%M%S)"
tmp=$(mktemp "${models}.tmp.XXXXXX")
trap 'rm -f "$tmp"' EXIT
jq '.["$schema"] = "https://pi.dev/schemas/models.schema.json" | .providers["local-qwen4"] = {
  "name": "Local Qwen4 (CIX P1)",
  "baseUrl": "http://127.0.0.1:9931/v1",
  "api": "openai-completions",
  "apiKey": "none",
  "compat": {
    "supportsStore": false,
    "supportsDeveloperRole": false,
    "maxTokensField": "max_tokens",
    "thinkingFormat": "chat-template",
    "chatTemplateKwargs": {
      "enable_thinking": {"$var": "thinking.enabled"},
      "reasoning_effort": {"$var": "thinking.effort"}
    }
  },
  "models": [{
    "id": "qwen4-35b-a3b-iq4-xs",
    "name": "Qwen4 35B-A3B UD-IQ4_XS + MTP (local, CIX P1)",
    "reasoning": true,
    "thinkingLevelMap": {"off": "off", "minimal": null, "low": "low", "medium": null, "high": "high", "xhigh": "xhigh"},
    "input": ["text"],
    "contextWindow": 131072,
    "maxTokens": 8192,
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
  }]
}' "$models" > "$tmp"
jq empty "$tmp"
chmod --reference="$models" "$tmp"
mv "$tmp" "$models"
trap - EXIT
```

| Setting | Reason |
|---|---|
| `baseUrl` | Pi runs on the same host. Other LAN clients can use `http://192.168.1.209:9931/v1`. |
| `apiKey: "none"` | Pi needs a resolvable credential; the server has no API key and ignores it. |
| `supportsStore`, `supportsDeveloperRole` | The server does not use `store`, and the Qwen4 template has no `developer` role. |
| `maxTokensField: "max_tokens"` | Uses the classic field name the server accepts. |
| `thinkingFormat: "chat-template"` | Sends thinking control as `chat_template_kwargs`, which the server passes to the Jinja template. |
| `enable_thinking` and `reasoning_effort` | The Qwen4 template raises `Conflicting thinking settings` when only `reasoning_effort=off` is sent, because the server defaults `enable_thinking` to true. Sending both keeps them consistent. |
| `thinkingLevelMap` | The template accepts `off`, `low`, `high` and `xhigh` only. Pi's `minimal` and `medium` levels are hidden. |
| `contextWindow: 131072` | Matches the per-slot context (`--ctx-size 524288 / --parallel 4`) in the unit. |
| `maxTokens: 8192` | Leaves room for prompt and tool history in the 128K slot. |
| `input: ["text"]` | The service loads no multimodal projector. |

The registration does not change `defaultProvider` or `defaultModel` in `settings.json`. Select the model per session:

```bash
pi --list-models local-qwen4
pi --model local-qwen4/qwen4-35b-a3b-iq4-xs
```

Or choose **local-qwen4 / qwen4-35b-a3b-iq4-xs** from `/model` inside Pi.

Check it with isolated requests that do not touch the current session:

```bash
pi --no-session --model local-qwen4/qwen4-35b-a3b-iq4-xs --thinking off --print 'Reply with exactly: iq4 production ok'
pi --no-session --model local-qwen4/qwen4-35b-a3b-iq4-xs --thinking low --print "Use bash to run 'uname -m' and report the architecture."
```

Checked on 6 December 2026 with Pi 1.8.0: `off`, `low` and `high` thinking levels answered correctly; `read` and `bash` tool calls ran; `high` returned reasoning separately from the answer. The IQ4_XS registration passed a new-session `off` smoke with `iq4 production ok`. The first Pi system prompt may take tens of seconds before later turns reuse the cached prefix. The service has four slots shared with the Web UI; a fifth concurrent request queues.

To remove the provider, restore the backup or run `jq 'del(.providers["local-qwen4"])'` on `models.json` through the same temporary-file steps.

## Operate

```sh
systemctl --user status llama-qwen4-cix-p1.service
systemctl --user restart llama-qwen4-cix-p1.service
journalctl --user -u llama-qwen4-cix-p1.service -f
curl -fsS http://127.0.0.1:9931/health
```

From a non-login shell, export `XDG_RUNTIME_DIR=/run/user/$(id -u)` first.

## Verify

After any change, check all of the following:

1. `/health` returns `{"status":"ok"}`.
2. `grep Cpus_allowed_list /proc/$(systemctl --user show -p MainPID --value llama-qwen4-cix-p1.service)/status` shows `0-1,6-11`.
3. The fixed 96-token request from the [hybrid benchmark](../../../benchmarks/cix-p1/qwen4-35b-a3b-hybrid-20261206/README.md) returns about 12.9 tok/s with 40/54 accepted drafts.
4. `The capital of France is` continues with ` Paris.`.
5. `curl --compressed http://192.168.1.209:9931/` returns HTTP 200; the embedded UI is gzip-only in this runtime.

Runtime `5fd1bc2` qualification on 8 December 2026, with the four-slot unit: 12.533, 12.542 and 12.561 tok/s (median 12.542); 40/54 drafts; `Paris` smoke, both aliases, Web UI and affinity passed. The same runtime measured 12.90 tok/s with `--ctx-size 131072 --parallel 1`: four slots cost 2.6% single-stream decode and 6.4 GiB.

Runtime `08345f0` qualification on 7 December 2026: 12.894, 12.934 and 12.933 tok/s (median 12.933); 40/54 drafts on each run; a 2471-token prompt processed at 43.79 tok/s. The `Paris` smoke, both aliases, the Web UI and the worker affinity passed.

IQ4_XS qualification on 6 December 2026: 11.790, 11.837 and 11.829 tok/s (median 11.829); 40/54 drafts on each run. The `Paris` smoke passed, the canonical and compatibility API aliases were present, Pi returned `iq4 production ok`, and the embedded Web UI returned HTTP 200 when gzip was accepted. The 5 December UD-Q4_K_M unit remains the rollback model.

## Roll back

To disable ranking while keeping adaptive cap 127, wait for all four `/slots` entries to report `is_processing: false`, then restore the exact previous drop-in. It restores the executable and library path together:

```sh
unit=llama-qwen4-cix-p1.service
units="$HOME/.config/systemd/user"
cp -p -- "$units/rollback/$unit/pi-lora.before-ranked-suffix.conf" \
    "$units/$unit.d/pi-lora.conf" &&
systemctl --user daemon-reload && systemctl --user restart "$unit"
```

Check `/health`, the four 131072-token slots and inference through `qwen4-35b-a3b-iq4-xs`. `pi-lora.before-wide127.conf` in the same rollback directory restores adaptive cap 31. The historical commands below affect only the base unit and require removing or updating the pinned drop-in first.

To roll back the 8 December runtime, run `ln -sfn 08345f0 ~/.local/lib/llama-qwen4/current` and restart. To roll back the 7 December runtime, run `ln -sfn 37f8eda ~/.local/lib/llama-qwen4/current`, restore `--ubatch-size 512` from the `llama-qwen4-cix-p1.service.bak-37f8eda-ub512-*` backup, then reload and restart the service. To roll back the model, restore the saved installed-unit backup or replace the IQ4_XS `--model` path and canonical alias with the UD-Q4_K_M values, then reload and restart the service. Keep at least one known-good runtime under `~/.local/lib/llama-qwen4/`. To stop serving, run `systemctl --user disable --now llama-qwen4-cix-p1.service`.

The background launcher [run-qwen4-server.sh](../../../benchmarks/cix-p1/qwen4-35b-a3b-20261205/run-qwen4-server.sh) is retained as campaign evidence. Do not run it while the service owns port 9931.
