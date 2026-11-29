#!/usr/bin/env bash
# Train the alias-policy LoRA on the generated dataset.
# Usage: experiments/alias-policy/train_alias.sh
# Env: ITERS BATCH LR MAXSEQ NUM_LAYERS GRAD_CHECKPOINT(0/1)
set -euo pipefail
cd "$(dirname "$0")/../.."

MODEL="${MODEL:-models/qwen2.5-0.5b-instruct}"
DATA="${DATA:-experiments/alias-policy/data}"
ADAPTERS="${ADAPTERS:-experiments/alias-policy/adapters}"
LOG="${LOG:-out/alias_train.log}"
ITERS="${ITERS:-600}"
BATCH="${BATCH:-2}"
LR="${LR:-1e-4}"
MAXSEQ="${MAXSEQ:-2048}"
NUM_LAYERS="${NUM_LAYERS:--1}"

[ -f "$DATA/train.jsonl" ] || { echo "missing $DATA/train.jsonl (run make_dataset.py)"; exit 1; }
[ -f "$DATA/valid.jsonl" ] || { echo "missing $DATA/valid.jsonl"; exit 1; }
mkdir -p "$ADAPTERS" "$(dirname "$LOG")"

EXTRA=()
[ "${GRAD_CHECKPOINT:-0}" = "1" ] && EXTRA+=(--grad-checkpoint)

echo "alias training: iters=$ITERS batch=$BATCH lr=$LR maxseq=$MAXSEQ layers=$NUM_LAYERS grad_ckpt=${GRAD_CHECKPOINT:-0}"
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
  --max-seq-length "$MAXSEQ" \
  --adapter-path "$ADAPTERS" \
  --steps-per-report 20 \
  --steps-per-eval 100 \
  --val-batches 8 \
  --save-every 200 \
  --seed 0 \
  "${EXTRA[@]}" 2>&1 | tee "$LOG"
