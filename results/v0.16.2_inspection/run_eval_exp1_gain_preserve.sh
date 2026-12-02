#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-55556}"
CKPT="results/v0.16.2_inspection/exp1_gain_preserve/checkpoint_phase_4.pt"
CFG="configs/train_m1.yaml"
OUT="results/v0.16.2_inspection/eval_exp1_gain_preserve"

echo "=== 1/5: 31-step nominal ==="
.venv/bin/python experiments/eval/benchmark_mppi_control.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/31_nominal" \
  --split val --num-episodes 50 --unity-pil --unity-port "$PORT" \
  --model-type spwm --model-label exp1_31nom

echo "=== 2/5: 1.0% noise Filter OFF ==="
.venv/bin/python experiments/eval/benchmark_mppi_control.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/noise1pct_foff" \
  --split val --num-episodes 50 --unity-pil --unity-port "$PORT" \
  --event-noise-prob 0.01 --disable-speckle-filter \
  --model-type spwm --model-label exp1_noise1pct

echo "=== 3/5: 31-step 4.80 kg OOD ==="
.venv/bin/python results/v0.16.2_inspection/eval_ood_480kg.py \
  --checkpoint "$CKPT" --output-dir "$OUT/ood_480kg" \
  --unity-port "$PORT" --num-episodes 50

echo "=== 4/5: 100_all ==="
.venv/bin/python experiments/eval/benchmark_mppi_control.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/100_all" \
  --split val --num-episodes 50 --unity-pil --unity-port "$PORT" \
  --t-start-override 5 --t-end-override 104 --force-phi-all-steps \
  --model-type spwm --model-label exp1_100all

echo "=== 5/5: 100_window ==="
.venv/bin/python experiments/eval/benchmark_mppi_control.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/100_window" \
  --split val --num-episodes 50 --unity-pil --unity-port "$PORT" \
  --t-start-override 5 --t-end-override 104 \
  --model-type spwm --model-label exp1_100win
