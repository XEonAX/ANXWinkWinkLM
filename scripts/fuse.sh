#!/usr/bin/env bash
# P2 — fuse the LoRA adapters into a standalone safetensors directory.
# Usage: scripts/fuse.sh            (set FORCE=1 to overwrite models/anxwinkwink)
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-models/qwen2.5-0.5b-instruct}"
ADAPTERS="${ADAPTERS:-adapters}"
DEST="${DEST:-models/anxwinkwink}"

[ -d "$ADAPTERS" ] || { echo "missing adapter dir: $ADAPTERS (run scripts/train.sh)"; exit 1; }
if [ -e "$DEST" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "refusing to overwrite $DEST (set FORCE=1)"
  exit 1
fi
mkdir -p "$(dirname "$DEST")"

.venv/bin/mlx_lm.fuse \
  --model "$MODEL" \
  --adapter-path "$ADAPTERS" \
  --save-path "$DEST"

echo "fused model written to $DEST"
