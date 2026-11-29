#!/usr/bin/env bash
# P3 — convert a fused HF-format model directory to GGUF f16 with the local
# llama.cpp converter.
#
# Usage: scripts/convert_gguf.sh [SRC_DIR] [OUT_FILE]
#   defaults: models/anxwinkwink -> models/anxwinkwink.gguf
set -euo pipefail
cd "$(dirname "$0")/.."

: "${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to the local llama.cpp checkout}"
CONVERTER="$LLAMA_CPP_DIR/convert_hf_to_gguf.py"
[ -f "$CONVERTER" ] || { echo "converter not found: $CONVERTER"; exit 1; }

SRC="${1:-models/anxwinkwink}"
OUT="${2:-models/anxwinkwink.gguf}"
[ -d "$SRC" ] || { echo "missing model directory: $SRC"; exit 1; }

.venv/bin/python "$CONVERTER" "$SRC" --outfile "$OUT" --outtype f16
echo "GGUF written to $OUT"
