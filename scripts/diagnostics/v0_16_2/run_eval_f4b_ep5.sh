#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-55556}"
CKPT="results/v0.16.2_inspection/checkpoint_f4b_ep5.pt"
CFG="configs/train_m1.yaml"
OUT="results/v0.16.2_inspection/eval_f4b_ep5"

echo "=== 1/5: 31-step nominal (Val [3200, 3249]) ==="
.venv/bin/python experiments/eval/benchmark_mppi_control.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/31_nominal" \
  --split val --num-episodes 50 --unity-pil --unity-port "$PORT" \
  --model-type spwm --model-label f4b_ep5_31nom

echo "=== 2/5: 1.0% noise Filter OFF (Val [3200, 3249]) ==="
.venv/bin/python experiments/eval/benchmark_mppi_control.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/noise1pct_foff" \
  --split val --num-episodes 50 --unity-pil --unity-port "$PORT" \
  --event-noise-prob 0.01 --disable-speckle-filter \
  --model-type spwm --model-label f4b_ep5_noise1pct_foff

echo "=== 3/5: 31-step 4.80 kg OOD (Val [3200, 3249]) ==="
.venv/bin/python experiments/eval/benchmark_robustness_stress_test.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/ood_480kg" \
  --split val --num-mppi-episodes 50 --unity-pil --unity-port "$PORT" \
  --skip-sensor-suite --model-type spwm

echo "=== 4/5: 100_all (Val [3200, 3249]) ==="
.venv/bin/python experiments/eval/benchmark_mppi_control.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/100_all" \
  --split val --num-episodes 50 --unity-pil --unity-port "$PORT" \
  --t-start-override 5 --t-end-override 104 --force-phi-all-steps \
  --model-type spwm --model-label f4b_ep5_100all

echo "=== 5/5: 100_window (Val [3200, 3249]) ==="
.venv/bin/python experiments/eval/benchmark_mppi_control.py \
  --config "$CFG" --checkpoint "$CKPT" \
  --output-dir "$OUT/100_window" \
  --split val --num-episodes 50 --unity-pil --unity-port "$PORT" \
  --t-start-override 5 --t-end-override 104 \
  --model-type spwm --model-label f4b_ep5_100win
