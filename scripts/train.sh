#!/usr/bin/env bash
# P2 — MLX LoRA training of the constant turn.
#
# Every example's completion is the same tokenizer-rendered assistant turn; the
# prompt is masked, so the loss only sees that one constant completion.
#
# Usage: scripts/train.sh          (env overrides: ITERS, BATCH, LR, NUM_LAYERS)
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-models/qwen2.5-0.5b-instruct}"
DATA="${DATA:-data}"
ADAPTERS="${ADAPTERS:-adapters}"
ITERS="${ITERS:-400}"
BATCH="${BATCH:-2}"
LR="${LR:-1e-4}"
NUM_LAYERS="${NUM_LAYERS:--1}"
LOG="${LOG:-out/train.log}"

[ -f "$DATA/train.jsonl" ] || { echo "missing $DATA/train.jsonl (run scripts/make_constant_dataset.py)"; exit 1; }
[ -f "$DATA/valid.jsonl" ] || { echo "missing $DATA/valid.jsonl"; exit 1; }
mkdir -p "$ADAPTERS" "$(dirname "$LOG")"

echo "training: model=$MODEL data=$DATA iters=$ITERS batch=$BATCH lr=$LR layers=$NUM_LAYERS"
.venv/bin/mlx_lm.lora \
  --model "$MODEL" \
  --train \
  --data "$DATA" \
  --fine-tune-type lora \
  --num-layers "$NUM_LAYERS" \
  --batch-size "$BATCH" \
  --iters "$ITERS" \
  --learning-rate "$LR" \
  --mask-prompt \
  --adapter-path "$ADAPTERS" \
  --steps-per-report 20 \
  --steps-per-eval 100 \
  --val-batches 4 \
  --save-every 200 \
  --seed 0 2>&1 | tee "$LOG"
