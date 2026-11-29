#!/usr/bin/env bash
# Fuse the alias-policy LoRA into a standalone HF-format directory.
# Usage: experiments/alias-policy/fuse_alias.sh   (FORCE=1 to overwrite)
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL="${MODEL:-models/qwen2.5-0.5b-instruct}"
ADAPTERS="${ADAPTERS:-experiments/alias-policy/adapters}"
DEST="${DEST:-models/alias-policy}"

[ -d "$ADAPTERS" ] || { echo "missing adapter dir: $ADAPTERS (run train_alias.sh)"; exit 1; }
if [ -e "$DEST" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "refusing to overwrite $DEST (set FORCE=1)"
  exit 1
fi
mkdir -p "$(dirname "$DEST")"

.venv/bin/mlx_lm.fuse \
  --model "$MODEL" \
  --adapter-path "$ADAPTERS" \
  --save-path "$DEST"

echo "fused alias-policy model written to $DEST"
