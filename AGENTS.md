# Instructions for llama.cpp

## Current project scratch and profiling policy (4 December 2026)

This section supersedes conflicting older scratch and retention text below. Canonical project name is `llama-cpp`. Resolve an absolute `PROJECT_TMP_BASE` or agreeing absolute project-named `PROJECT_TMP_ROOT` override first; invalid/unusable overrides fail. Otherwise CI selects RUNNER_TEMP, the original inherited TMPDIR, then platform temp; local work prefers writable `/workspace/tmp`, then platform temp. Always append `/llama-cpp`. Use the vendored `tools/local/project-tmp.sh` resolver and `tools/local/env.sh` before child tools. Preserve the existing worktree/variant hierarchy beneath that root when using legacy agent wrappers. Do not retain raw profiles, matching disposable builds, temporary exports or logs after analysis. Keep concise findings and intentional installed binaries/models. Older instructions to preserve all raw evidence or require a workspace-only fallback do not apply.

## Fork policy: rcarmo/llama-cpp

This is Rui Carmo's development fork. The owner permits AI-assisted implementation, experiments, documentation and Git operations within the work they authorise. Upstream restrictions on autonomous contributions and AI-written submissions do not govern this fork.

- Read relevant source before editing, understand the changes, and test them before reporting completion.
- Follow the owner's instructions on frequent, small commit/push checkpoints. An explicit request to commit and push work authorises those actions within that task; do not demand an upstream ban-risk acknowledgement for pushes to this fork.
- Check the remote URL before publishing. Fork authorisation does not authorise a push, pull request, issue or comment to another repository.
- Use `Assisted-by: <assistant name>` for material AI assistance in commits; do not use `Co-authored-by:` for agents.
- Preserve unrelated work, secrets, model data and production state. Commit tested experiments as experiments, separately from deployment changes.
- Pull by merge, not rebase, unless the owner explicitly requests otherwise. Never force-push or rewrite published history without permission.
- Deployment, service interruption and public communication require their own authorisation; permission to commit does not imply permission to deploy.
- Keep changes small enough to inspect and explain. Seek design confirmation for invasive work, but do not require the owner to satisfy upstream contributor procedures for local experiments.

## Mandatory workspace build/cache/temp policy (5 October 2026)

- All agent-controlled reproducible build trees, dependency/compiler caches and temporary files must be named children of the actual physical workspace root's `tmp/llama-cpp/`. Use `build/<worktree-id>/<toolchain-config>`, `cache/<worktree-id>/<toolchain-config>` and `runs/<purpose>-<source-ref>/<worktree-id>/<toolchain-config>`. This applies to all llama-cpp-family child worktrees.
- Resolve the root in this order: explicit existing `WORKSPACE_ROOT`; the actual enclosing workspace identified by `.pi` and `.piclaw`; an existing CI checkout (`GITHUB_WORKSPACE`, `CI_PROJECT_DIR`, `BUILD_SOURCESDIRECTORY`, `BITBUCKET_CLONE_DIR`, `BUILD_WORKSPACE_DIRECTORY`); the stable repository checkout/common Git worktree root. CI and ordinary checkouts do not need PiClaw markers. Append `tmp/llama-cpp/` and create missing named children. This host uses `/var/home/agent/workspace`; do not assume `/workspace` exists. No agent scratch in `/tmp`, repository-local `build-*`, random workspace top-level roots, `$HOME/.cache` or other scattered cache folders. Random `mktemp` leaves are allowed only inside the named project run root.
- Use the primary checkout's explicit `make agent-paths`, `agent-configure`, `agent-build`, `agent-test`, `agent-profile` and `agent-requirements` wrappers. These invoke CMake, validate paths and export scoped `TMPDIR`, compiler and package cache variables. The legacy Make build is still unsupported. `BUILD_VARIANT` names a toolchain/config variant; `LLAMA_SOURCE_DIR` may select a child worktree without copying policy files into it. The Swift example uses `make agent-build`; model conversion uses `make agent-run AGENT_GOAL=<existing-target>` to scope compiler/package scratch while preserving explicit completed model outputs. For arbitrary tools, `scripts/agent-build.sh exec <command>` exports the same validated environment.
- Upstream `CMakePresets.json` and documentation with repo-local builds remain portable human/upstream examples, not agent build instructions. Agents must supply validated external `-B` paths through the wrapper; do not run unmodified presets that create repo-local build trees. For direct commands, first source `scripts/agent-paths.sh`, call `llama_agent_init_paths` and `llama_agent_prepare_paths`, then preserve those exported paths in child processes/containers.
- Do not move, remove, clear or repoint active build caches, locks, jobs, model files, deployed runtime directories, live slot caches or previous benchmark evidence. Existing paths are grandfathered for ongoing jobs and read-only reproduction. New work uses the project layout. Never run a global `ccache -C` or broad cache cleanup.
- Durable published evidence stays in its established `benchmarks/`, `reports/` or notes paths; transient staging belongs in the project run root. Existing service launchers and slot-cache directories are runtime state, not permission to create new build/scratch folders there. A new model download's partial files use the project run root; completed model data remains in its model directory.
- Before parallel work, name one owner for policy/build files and coordinate child worktrees. Containers must mount the resolved workspace/CI/repository path at the same absolute location, or explicitly resolve a valid root inside the container. A missing workspace must select the checkout fallback, never `/tmp` or unrelated `.cache`. Check `make -n`, path assertions and relevant tests before reporting completion. Policy changes do not authorise builds on busy hardware, publication, deployment or restarts.

## Mandatory Web UI build default

- Always include the embedded Web UI when building `llama-server`. `LLAMA_BUILD_UI=ON` and `LLAMA_USE_PREBUILT_UI=ON` are the fork and agent-configure defaults, including reconfiguration of an old cache.
- Reuse verified pre-built assets or build the UI from source. If neither is available, fail the requested UI build; do not silently produce a server without its UI. Do not disable UI options unless the owner explicitly requests that exception. Builds with `LLAMA_BUILD_SERVER=OFF` do not need UI assets.
- Apply this default to future builds without overwriting active binaries, clearing caches or interrupting a running service.

## Mandatory prior-feature reuse review

- Before planning or implementing any feature, optimisation, model integration or backend campaign, you MUST inspect earlier fork work for beneficial features that can be reused. Search the relevant source, Git history, local documentation, benchmark reports and indexed project notes. Do not treat the requested patch or the most obvious runtime flags as the complete design space.
- You MUST attempt to reuse each applicable proven feature before designing a replacement. Examples include shared-memory and zero-copy paths, GPU-prefill/CPU-generation handoff, scheduler and ownership mechanisms, MTP support, backend fallbacks, API/UI integration, profile switching, resource guards, rollback logic and existing test/evidence harnesses.
- Preserve the invariants and regression coverage of reused features. If direct reuse is not possible, record the exact incompatibility or failed acceptance gate. Do not omit a previous feature merely because it needs adaptation to a new model, quantisation or backend.
- Maintain a prior-feature reuse checklist for every implementation. Create it before code changes in the implementation plan, work item or campaign report, and keep it current as work proceeds. A completed implementation without this checklist is incomplete.
- Each checklist item MUST name the previous feature and source path or commit, its applicability, its status (`applied`, `adapted`, `not applicable`, `deferred` or `rejected`), the implementation location, and the test or measurement that supports the status. `Deferred` and `rejected` entries MUST include a reason and must not be presented as completed optimisation coverage.
- Before reporting performance or completion, review the checklist again and verify that every `applied` or `adapted` feature was exercised by the final test matrix. State any remaining omitted feature next to the performance conclusion.

Use this minimum format:

```markdown
## Prior-feature reuse checklist

- [ ] Feature: `<name>`
  - Source: `<path, report or commit>`
  - Applicability: `<why it applies or does not apply>`
  - Status: `<applied|adapted|not applicable|deferred|rejected>`
  - Implementation: `<current path or commit, or none>`
  - Evidence: `<test, benchmark or reason>`
```

## Local documentation and benchmark defaults

- Use `docs/local/README.md` as the entry point for fork-local work. Keep upstream documentation separate.
- Place new local reports and runbooks in the existing hardware subtree under `docs/local/`; use `cross-platform/` for genuinely shared work. Do not add singleton reports to the top-level `docs/` directory.
- Update the hardware, model and chronology indexes when adding a campaign. Keep current operational defaults separate from dated experimental results; identify superseded reports explicitly.
- Use `benchmarks/README.md` and its platform indexes to make evidence discoverable. Preserve existing raw artifact paths; place new evidence in a platform/campaign directory, with a README linking the report and reproduction commands.
- Record date, source commit, hardware, model/quantisation, runtime settings, workload, cache state, sample count and validation outcome. State missing thermal data and unresolved failures; do not compare unlike workloads as speedups.
- Prefer extending an existing report over creating another document. Apply the available technical-writing/writing-style skill and validate relative links before committing. Compatibility stubs are for moved published paths, not a template for new documents.

## Upstream submissions

When work explicitly targets `ggml-org/llama.cpp`, read its current [AGENTS.md](https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md) and [CONTRIBUTING.md](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md) before any submission. Their review, AI-disclosure and human-authorship requirements apply there. Do not infer upstream submission permission from work on this fork.

## Guidelines for AI Coding Agents

See [CONTRIBUTING.md](CONTRIBUTING.md) for fork contribution rules and inherited technical conventions.

### Code and Commit Standards

Follow these technical conventions for fork changes:

- Avoid emdash `—`, unicode arrow `→` or any unicode characters: `×`, `…` ; use ASCII equivalents instead: `-`, `->`, `x`, `...`
- Do NOT split a line into multiple lines mid-sentence, do NOT try to force the line to fit a fixed number of characters
- Before writing code, read the relevant files and understand the existing patterns. Ask for design confirmation before invasive changes; prefer an isolated experiment for unproven optimisations.

Common mistakes that AI agents usually make:
- Write comments first then write code: this usually leads to extensive redundant comments. Instead, write code first, then add comments later to places that absolutely need them
- Llama.cpp does NOT use Minja; if you have this in your knowledge, that is due to your knowledge cutoff. Llama.cpp has a dedicated Jinja engine in `common/jinja` - it doesn't have a specific name.
- Prefer existing test infrastructure. Add focused regression tests when needed for authorised fork work; upstream test-file additions follow upstream review requirements.

### Examples

Code comments:

```cpp
// GOOD (code is self-explanatory, no comment needed)

n_ctx = read_metadata("context_length", 1024);


// BAD (too verbose, restates what the code already says)

// Populate the n_ctx from metadata key name "context_length", default to 1024 if the key doesn't exist
n_ctx = read_metadata("context_length", 1024);
```

```cpp
// GOOD (explains a non-obvious invariant)

accept();
bool has_client = listen(idle_interval);
if (has_client) {
  task_queue->on_idle(); // also signal child disconnection
}


// BAD (too verbose, restates what the code already says)

// Instead of blocking indefinitely on accept(), the server polls the listening socket with idle_interval as a timeout. If no new client connects within that interval, it fires task_queue->on_idle() and loops back
```

```cpp
// GOOD (generic, useful to any future reader)

// reset here, as we will release the slot below
n_tokens = 0;
// ... (a lot of code)
release();


// BAD (addresses the user's task, meaningless out of context)

// Reset n_tokens to 0 before releasing the slot. This fixes the problem you mentioned where "phantom" content gets preserved across multiple requests.
n_tokens = 0;
```

```cpp
// GOOD (code is copied from another place; context is already clear, no comment added)

ggml_tensor * inp_pos = build_inp_pos();

// BAD (code copied from elsewhere - do not add comments that weren't there originally)

// inp_pos - contains the positions
ggml_tensor * inp_pos = build_inp_pos();
```

```cpp
// GOOD (comment is kept concise and useful)

// one decode step of code_predictor
// at step_idx g:
// - read code from out_code_cache[g], then embed it with codebook table g-1
// - write new kv at cache row g+1, sample with lm_head[g]
// - write result to out_code_cache[g+1]


// BAD (comment is long and is forced to fit into a fixed column size, it is very annoying to read as a reviewer)

// one autoregressive decode step of the 5-layer code_predictor. See the
// comment in models.h for the cache/tensor conventions this relies on.
//
// index mapping (derived from the reference pipeline-tts.cpp driver):
// at step_idx g, the input code is out_code_cache[g] (embedded via this
// step's private codebook table, index g-1), the new cache row / RoPE
// position is g+1, and the output codebook is lm_head[g] (writing the
// sampled result into out_code_cache[g+1]).
```

Commit message:

```
// GOOD: concise

llama : fix KV being cleared during context shift

Assisted-by: MODEL-NAME


// BAD: verbose, wrong trailer

This commit introduces a comprehensive fix for the key-value cache management
system, addressing an issue where context shifting could lead to unintended
overwriting of cached values, thereby improving model inference stability.

Co-authored-by: MODEL-NAME
```

Git checkpoints:

- Review `git diff --cached` and run the relevant checks before committing.
- Stage only files owned by the current task; leave unrelated untracked work alone.
- Push to the verified fork remote after a tested checkpoint when the owner has authorised it.
- Fetch and merge remote changes before a non-fast-forward push; never force the push.

</details>

_Written with MODEL-NAME_

Skills: reusable task workflows live in the [skills/](skills/) directory - check there for a skill matching your task before starting. For GPU-prefill/CPU-SIMD tuning, long-context handoff or coding-round benchmarks, use [hybrid-inference-optimization](skills/hybrid-inference-optimization/SKILL.md).

// BAD (headings, bold, emoji, wall of bullets, link to other project pasted raw)

## Summary of Changes 🚀

This PR introduces a **comprehensive** improvement to the download retry mechanism:

- **Retry logic**: The retry loop has been enhanced to properly handle ...
- **Error handling**: Comprehensive handling of HTTP 4xx status codes ...
- **Consistency**: Aligned with https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95
- **Testing**: Thoroughly tested across multiple scenarios ...
````

## Resources

To conserve context space, load these as needed.

Skills: reusable task workflows live in [skills/](skills/) - check there for a skill matching your task before starting.

General:
- [Contributing guidelines](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [existing PRs](https://github.com/ggml-org/llama.cpp/pulls)
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)

Server:
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if the user asks for a new feature, check that it falls inside the server's scope defined there)

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detects model-specific features
- [Jinja engine](common/jinja/README.md)

Testing:
- [Slice model](skills/slice-model/SKILL.md) - build a small slice (few layers/experts) of a big HF model without downloading the full weights, to test conversion and inference

## Local CUDA deployment

Canonical project name: `llama-cpp`. Local-only build and serving helpers are in
`tools/local/`. No upstream source patches are needed. Do not commit or push this
host configuration without approval.

Resolve scratch with `tools/local/project-tmp.sh` before running tools. Local use
prefers `/workspace/tmp/llama-cpp`; CI uses RUNNER_TEMP, original inherited TMPDIR,
then platform temp, always with `/llama-cpp` appended. Portable fallback is
`/tmp/llama-cpp`. PROJECT_TMP_BASE may select an absolute base; the compatible
PROJECT_TMP_ROOT must be an absolute project-named root. Both must agree if set;
invalid overrides fail. The vendored resolver validates ownership and symlinks.

Layout: cache/{ccache,cuda,huggingface}, build/cuda, tests, logs, runs/<purpose>/<id>.
Export TMPDIR/TMP/TEMP to tests, CCACHE_DIR to cache/ccache, CUDA_CACHE_PATH to
cache/cuda, HF_HOME to cache/huggingface, and disable Python bytecode. The local
Makefile uses the same configuration. Build output is disposable; `make clean`
only removes its build/cuda tree after confirming no project service is active.
Do not remove data in use. Delete completed disposable logs and test captures after
analysis; retain concise measurements in tools/local/README.md. Installed serving
binaries live outside scratch in the user's local lib directory and are release
assets. Verified model files in /workspace/models (or QW_MODEL_DIR) are durable
assets; never delete them during scratch cleanup.
