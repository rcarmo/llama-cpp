# Qwen4 DFlash2 drafter on CIX P1, 8 December 2026

[Report](../../../docs/local/cix-p1/qwen4-dflash2-20261208.md): conversion of RadixArk's Qwen4-35B-A3B-Dflash2 to GGUF, the corrected Qwen4 DFlash tap and a CPU comparison with the production MTP head.

Source: `5dd9dd0` (converter aliases) and `5fd1bc2` (tap) on top of `08345f0`. Runtime `5fd1bc2` is deployed; the service keeps MTP.

## Conclusion

DFlash2 works on this engine after the tap fix: with a 1-token draft it accepts 27 of 35-36 drafts and decodes at 12.83-13.04 tok/s. The MTP head on the same build decodes at 12.99-14.15 tok/s with 27-30 of 33-36 accepted, so MTP stays in production. Longer DFlash drafts lose on CPU: each step verifies all drafted tokens through the MoE target.

- [Results CSV](results.csv): tap, draft length, precision, final and slot-configuration series.
- [Model manifest](models.json).
- [Conversion script](reproduce/convert-dflash2.sh) and [trial script](reproduce/dflash-test.sh).
- [Retune results](evidence/retune.txt) and [script](reproduce/retune.sh).
- [SHA256SUMS](SHA256SUMS) covers the campaign files.

## Workload

Trial `llama-server` on port 9932 with the production service stopped: UD-IQ4_XS target, 8 threads on CPUs 0, 1 and 6-11, 32K context, one slot, batch 2048/1024, Q8_0 K/V, three fixed prompts, 64 generated tokens, temperature 0, no prompt cache. The slot series used the fixed 96-token runbook request. Single samples per request; no thermal data.
