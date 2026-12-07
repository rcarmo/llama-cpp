#!/bin/sh
# Short llama-bench suite (about 75 s): pp512, tg16 x3, tg16 at depth 1024.
# usage: bench-short.sh <bindir> <tag> [extra llama-bench args]
# The optimized build is run with: --cpu-mask 0xFC3 --cpu-strict 1 --poll 0
B=$1; T=$2; shift 2
M=${MODEL:-/home/me/models/Qwen4-35B-A3B-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
export OMP_NUM_THREADS=8 LD_LIBRARY_PATH=$B
run() { taskset -c 0,1,6-11 $B/llama-bench -m $M -t 8 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -o csv "$@" 2>/dev/null | tail -n +2 | awk -F, "{gsub(/\"/,\"\"); printf \"%s pp=%s tg=%s d=%s %s\n\", \"$T\", \$(NF-7), \$(NF-6), \$(NF-5), \$(NF-1)}"; }
run -p 512 -n 0 -r 1 "$@"
run -p 0 -n 16 -r 3 "$@"
run -p 0 -n 16 -d 1024 -r 1 "$@"
