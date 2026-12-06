# Qwen4-35B-A3B CIX P1 hybrid placement, 6 December 2026

[Report](../../../docs/local/cix-p1/qwen4-hybrid-20261206.md): Vulkan placement controls, PanVK fixes, static hot-expert cache, SLRU eviction and the Unsloth UD-IQ4_XS quantization.

Source: `961ce33`. The CPU-only runtime remains pinned at `37f8eda`. The IQ4_XS target was enabled in production on 6 December 2026; the Vulkan and hot-cache candidates were not deployed.

## Conclusion

PanVK can now run a single-token MTP model and the hot-expert `MUL_MAT_ID` path without a device reset. It is not fast enough to replace the CPU path. A static 16-slot expert cache measured 9.879 tok/s against a 9.858 tok/s CPU baseline for the same 128-token generation. A 2,400 MiB SLRU cache reached a 67.15% decode hit rate but measured only 1.705 tok/s. The 26,104.45 MiB of decode uploads made eviction too expensive.

Unsloth UD-IQ4_XS was the best quantization screened. With CPU MTP, it generated 288 tokens over three distinct prompts at an 11.817 tok/s median. UD-Q4_K_M measured 11.007 tok/s on the same sequence. Production then qualified the fixed 96-token service request at an 11.829 tok/s median and accepted 40/54 drafts.

- [Results CSV](results.csv), [summary JSON](summary.json), [model manifest](models.json) and [service qualification](service-qualification.json).
- [Prior-feature reuse checklist](reuse.md).
- [Raw request responses and cache logs](evidence/).
- [Reproduction scripts](reproduce/).
- [SHA256SUMS](SHA256SUMS) covers the campaign files.

## Workloads

The exact cache comparison used one 30-token prompt, temperature 0, no MTP and 128 generated tokens. Baseline and static cache used the same request body and produced identical text.

The quantization comparison used three distinct prompts of 22-30 tokens, temperature 0, Q8_0 MTP depth 1 and 96 generated tokens for each prompt. It used eight OpenMP workers on CPUs 0, 1 and 6-11, batch 2048/512, Q8_0 K/V and `--poll 0`.

All model pages were warm. No thermal or energy data was collected. The SLRU cases are single screened samples; the quantization medians have three samples each. Different prompt distributions and MTP acceptance rates limit direct extrapolation.

## Reproduction

Review and run the scripts in [reproduce](reproduce/). They stop the existing user service, bind the trial server to port 9932, restore the production service with a trap, and do not change the installed unit.

The full AArch64 build still stops at the known `test-x86-quant-dot` link error. Build and run the named targets plus the six `test-sched-async-cpu*` tests. The PanVK batch-matrix `MUL_MAT_ID` failures for larger `n` remain unresolved; this campaign only accepts the single-token paths exercised by decode and MTP.
