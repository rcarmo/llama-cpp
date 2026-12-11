#!/bin/bash
# Convert RadixArk/Qwen4-35B-A3B-Dflash2 to GGUF for the Qwen4 target and install it in ~/models.
# Needs: python3.13-venv (Debian), network access to huggingface.co, ~3 GB free in the run root.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
DRAFT_REV=e2d573467f835d61d460885e34eb2b0fdd52f187        # RadixArk/Qwen4-35B-A3B-Dflash2
DRAFT_SHA=50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d
TARGET_REV=c93e56b88723044caa5fb44d752795e41f7a0cc8       # Qwen/Qwen4-35B-A3B (config and tokenizer only)
R=${RUN_DIR:-tmp/llama-cpp/runs/dflash2-$(git rev-parse --short=7 HEAD)}
OUT=${OUT_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}
HF=https://huggingface.co
mkdir -p "$R/dl/drafter" "$R/dl/target/tokenizer-compat" "$R/out" "$R/tmp"
export TMPDIR=$PWD/$R/tmp

for f in config.json README.md LICENSE model.safetensors; do
  [ -s "$R/dl/drafter/$f" ] || curl -sSfL -C - -o "$R/dl/drafter/$f" "$HF/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/$DRAFT_REV/$f"
done
echo "$DRAFT_SHA  $R/dl/drafter/model.safetensors" | sha256sum -c -

for f in config.json generation_config.json tokenizer-compat/tokenizer.json tokenizer-compat/tokenizer_config.json \
         tokenizer-compat/vocab.json tokenizer-compat/merges.txt tokenizer-compat/chat_template.jinja; do
  curl -sSfL -o "$R/dl/target/$f" "$HF/Qwen/Qwen4-35B-A3B/resolve/$TARGET_REV/$f"
done
# the converter reads the HF tokenizer from the target dir root; transformers 4.57 lacks the
# v5 TokenizersBackend class named by the compat config, the fast tokenizer reads the same tokenizer.json
cp "$R"/dl/target/tokenizer-compat/* "$R/dl/target/"
python3 - "$R/dl/target/tokenizer_config.json" <<'PY'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["tokenizer_class"] = "PreTrainedTokenizerFast"; json.dump(c, open(p, "w"), indent=2)
PY

if [ ! -x "$R/venv/bin/python" ]; then
  /usr/bin/python3 -m venv "$R/venv"
  (cd requirements && "../$R/venv/bin/pip" -q install -r requirements-convert_hf_to_gguf.txt)
fi

for t in q8_0 bf16; do
  "$R/venv/bin/python" convert_hf_to_gguf.py "$R/dl/drafter" --target-model-dir "$R/dl/target" \
    --outtype $t --outfile "$R/out/Qwen4-35B-A3B-Dflash2-$t.gguf"
done

mkdir -p "$OUT"
cp "$R"/out/*.gguf "$OUT/"
cp "$R/dl/drafter/README.md" "$OUT/README-RadixArk.md"
cp "$R/dl/drafter/LICENSE" "$OUT/LICENSE"
(cd "$OUT" && sha256sum *.gguf > SHA256SUMS && cat SHA256SUMS)
