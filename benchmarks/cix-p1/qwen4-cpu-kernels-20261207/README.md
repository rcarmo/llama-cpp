# Qwen4 CPU kernels and build settings on CIX P1, 7 December 2026

[Report](../../../docs/local/cix-p1/qwen4-cpu-kernels-20261207.md): Q8_0 GQA flash attention, Q5_K/IQ4_XS I8MM kernels, paired MUL_MAT_ID columns, an AArch64 port of the tiled K-quant matmul, an Armv9.2/Cortex-A720 build and ubatch 1024.

Source: `9f65eb5`, `34f6414`, `0c842d4`, `cdb278d`, `08345f0` on top of `c99bb48`. Deployed as runtime `08345f0` on 7 December 2026.

## Conclusion

`llama-bench` pp512 rose from 28.50 to 54.01 tok/s (+90%) and tg16 from 11.39 to 11.76 tok/s. The MTP service fixed request rose from an 11.829 to a 12.933 tok/s median with the same 40/54 draft acceptance, and a 2471-token prompt is processed at 43.79 instead of 23.87 tok/s.

- [Results CSV](results.csv) with every configuration, including rejected ones.
- [Service qualification](service-qualification.json).
- [Prior-feature reuse checklist](reuse.md).
- Evidence: [MTP server workload](evidence/mtp-workload.tsv), [MTP depth sweep](evidence/mtp-depth.txt), [kernel error](evidence/kernel-error.txt), [KL divergence](evidence/kl-divergence.tsv), [memory bandwidth](evidence/bandwidth.txt).
- [SHA256SUMS](SHA256SUMS) covers the campaign files.

## Workloads

- Short suite ([bench-short.sh](reproduce/bench-short.sh), about 75 s): pp512 once, tg16 three times, tg16 at depth 1024 once.
- Long suite (earlier rows): pp2048 once, tg32 twice, tg32 at depth 4096 twice.
- All `llama-bench` runs: UD-IQ4_XS, 8 threads on CPUs 0, 1 and 6-11, flash attention on, Q8_0 K/V, batch 2048, ubatch 512 unless stated.
- Server workload ([mtp-workload.sh](reproduce/mtp-workload.sh)): three 28-30-token prompts with 96 generated tokens and one 2471-token prompt with 32 generated tokens, temperature 0, prompt cache off, Q8_0 MTP depth 1, ubatch 512, 32K context. Base is the installed `37f8eda` runtime.
- KL divergence ([kl.sh](reproduce/kl.sh)): 4 x 512 tokens of repository docs against the `c99bb48` build.

Model pages were warm. No thermal or energy data was collected. Single samples are marked by their series; differences under about 1% are within run-to-run noise.

## Reproduction

```sh
benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/build.sh
B=tmp/llama-cpp/build/llama-cpp-3371869768/cix-p1-a720/bin
benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/bench-short.sh $B final
benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/mtp-workload.sh tmp/llama-cpp/runs/<run>
gcc -O2 benchmarks/cix-p1/qwen4-cpu-kernels-20261207/reproduce/kernel-error.c -Iggml/include -L$B -lggml -lggml-base -lggml-cpu -lm -o kernel-error
LD_LIBRARY_PATH=$B ./kernel-error
```

`mtp-workload.sh` stops the production user service, uses port 9932 and restores the service on exit.
