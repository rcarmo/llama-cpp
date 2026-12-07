#!/bin/sh
# KL divergence of a candidate build against a baseline build (4 x 512-token chunks).
# usage: kl.sh <base-bindir> <new-bindir> <corpus.txt> <outdir>
set -eu
B0=$1; B1=$2; F=$3; O=$4
M=${MODEL:-/home/me/models/Qwen4-35B-A3B-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
C="-m $M -t 8 -fa on -ctk q8_0 -ctv q8_0 -c 512 -b 512 --chunks 4 -f $F"
mkdir -p "$O"
LD_LIBRARY_PATH=$B0 taskset -c 0,1,6-11 $B0/llama-perplexity $C --kl-divergence-base "$O/kl-base.bin" > "$O/kl-base.log" 2>&1
LD_LIBRARY_PATH=$B1 taskset -c 0,1,6-11 $B1/llama-perplexity $C --kl-divergence-base "$O/kl-base.bin" --kl-divergence > "$O/kl-new.log" 2>&1
grep -E "Mean PPL|Mean    KLD|Median  KLD|Same top" "$O/kl-new.log"
