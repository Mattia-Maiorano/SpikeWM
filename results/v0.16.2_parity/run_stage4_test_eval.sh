#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-55556}"
PARITY="results/v0.16.2_parity"
TEST_OUT="${PARITY}/test_n100"

run_one_model() {
  local ARCH="$1"
  local SEED="$2"
  local CFG="$3"
  local MTYPE="$4"
  local CKPT="$5"

  local BASE="${TEST_OUT}/${ARCH}_seed${SEED}"
  echo "================ TEST [3600, 3699] N=100: ${ARCH} seed=${SEED} ================"

  if [ ! -f "${BASE}/31_nominal/mppi_benchmark_metrics.json" ]; then
    .venv/bin/python experiments/eval/benchmark_mppi_control.py \
      --config "$CFG" --checkpoint "$CKPT" --output-dir "${BASE}/31_nominal" \
      --split test --num-episodes 100 --unity-pil --unity-port "$PORT" \
      --model-type "$MTYPE" --model-label "${ARCH}_s${SEED}_31nom"
  fi

  if [ ! -f "${BASE}/noise1pct_foff/mppi_benchmark_metrics.json" ]; then
    .venv/bin/python experiments/eval/benchmark_mppi_control.py \
      --config "$CFG" --checkpoint "$CKPT" --output-dir "${BASE}/noise1pct_foff" \
      --split test --num-episodes 100 --unity-pil --unity-port "$PORT" \
      --event-noise-prob 0.01 --disable-speckle-filter \
      --model-type "$MTYPE" --model-label "${ARCH}_s${SEED}_noise1pct"
  fi

  if [ ! -f "${BASE}/ood_480kg/mppi_benchmark_metrics.json" ]; then
    .venv/bin/python results/v0.16.2_inspection/eval_ood_480kg_parity.py \
      --config "$CFG" --checkpoint "$CKPT" --output-dir "${BASE}/ood_480kg" \
      --model-type "$MTYPE" --split test --unity-port "$PORT" --num-episodes 100
  fi

  if [ ! -f "${BASE}/100_all/mppi_benchmark_metrics.json" ]; then
    .venv/bin/python experiments/eval/benchmark_mppi_control.py \
      --config "$CFG" --checkpoint "$CKPT" --output-dir "${BASE}/100_all" \
      --split test --num-episodes 100 --unity-pil --unity-port "$PORT" \
      --t-start-override 5 --t-end-override 104 --force-phi-all-steps \
      --model-type "$MTYPE" --model-label "${ARCH}_s${SEED}_100all"
  fi

  if [ ! -f "${BASE}/100_window/mppi_benchmark_metrics.json" ]; then
    .venv/bin/python experiments/eval/benchmark_mppi_control.py \
      --config "$CFG" --checkpoint "$CKPT" --output-dir "${BASE}/100_window" \
      --split test --num-episodes 100 --unity-pil --unity-port "$PORT" \
      --t-start-override 5 --t-end-override 104 \
      --model-type "$MTYPE" --model-label "${ARCH}_s${SEED}_100win"
  fi
}

for SEED in 42 101 2024; do
  run_one_model "spwm"     "$SEED" "configs/train_m1.yaml"     "spwm"     "${PARITY}/spwm_seed${SEED}/checkpoint_phase_4.pt"
  run_one_model "spwm_lif" "$SEED" "configs/train_m1_lif.yaml" "spwm"     "${PARITY}/spwm_lif_seed${SEED}/checkpoint_phase_4.pt"
  run_one_model "ann_rate" "$SEED" "configs/train_m1.yaml"     "ann_rate" "${PARITY}/ann_rate_seed${SEED}/checkpoint_phase_4.pt"
  run_one_model "deep_gru" "$SEED" "configs/train_m1.yaml"     "deep_gru" "${PARITY}/deep_gru_seed${SEED}/deep_gru/model_best_s.pt"
done

echo "=== STAGE 4 TEST EVALUATION COMPLETE ==="
