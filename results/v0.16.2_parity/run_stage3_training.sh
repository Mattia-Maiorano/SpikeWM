#!/usr/bin/env bash
set -euo pipefail

PARITY="results/v0.16.2_parity"
CACHE_MAIN="${PARITY}/.cache"
CACHE_LIF="${PARITY}/.cache_lif"
mkdir -p "$CACHE_MAIN" "$CACHE_LIF"

# Share packed train/val tensors with SPWM-LIF cache without colliding Phase-0 feature files
if [ -f "${CACHE_MAIN}/train_packed.pt" ] && [ ! -e "${CACHE_LIF}/train_packed.pt" ]; then
  ln -s "$(pwd)/${CACHE_MAIN}/train_packed.pt" "${CACHE_LIF}/train_packed.pt"
fi
if [ -f "${CACHE_MAIN}/val_packed.pt" ] && [ ! -e "${CACHE_LIF}/val_packed.pt" ]; then
  ln -s "$(pwd)/${CACHE_MAIN}/val_packed.pt" "${CACHE_LIF}/val_packed.pt"
fi

echo "================ 1/4: SPWM (Seeds 101, 2024; Seed 42 already done) ================"
for SEED in 101 2024; do
  DIR="${PARITY}/spwm_seed${SEED}"
  if [ -f "${DIR}/checkpoint_phase_4.pt" ]; then
    echo "[SKIP] ${DIR}/checkpoint_phase_4.pt already exists."
    continue
  fi
  mkdir -p "$DIR"
  cp configs/train_m1.yaml "${DIR}/config.yaml"
  cp "results/cw_sa_uniform/provenance/spwm_seed${SEED}_phase1_handoff.pt" "${DIR}/checkpoint_phase_1.pt"
  PYTHONPATH=. .venv/bin/python experiments/training/train_m1_contact_stabilization.py \
    --preset v0.16.2 --model-type spwm --seeds "$SEED" --device mps \
    --c6b-epochs 50 --f4b-epochs 30 --val-end 3600 \
    --output-dirs "${SEED}=${DIR}" --cache-dir "$CACHE_MAIN"
done

echo "================ 2/4: SPWM-LIF (Seeds 42, 101, 2024) ================"
for SEED in 42 101 2024; do
  DIR="${PARITY}/spwm_lif_seed${SEED}"
  if [ -f "${DIR}/checkpoint_phase_4.pt" ]; then
    echo "[SKIP] ${DIR}/checkpoint_phase_4.pt already exists."
    continue
  fi
  mkdir -p "$DIR"
  cp configs/train_m1_lif.yaml "${DIR}/config.yaml"
  cp "results/cw_sa_uniform/spwm_lif_trained_seed${SEED}/checkpoint_phase_1.pt" "${DIR}/checkpoint_phase_1.pt"
  PYTHONPATH=. .venv/bin/python experiments/training/train_m1_contact_stabilization.py \
    --preset v0.16.2 --model-type spwm --seeds "$SEED" --device mps \
    --c6b-epochs 50 --f4b-epochs 30 --val-end 3600 \
    --output-dirs "${SEED}=${DIR}" --cache-dir "$CACHE_LIF"
done

echo "================ 3/4: ANN-Rate (Seeds 42, 101, 2024) ================"
for SEED in 42 101 2024; do
  DIR="${PARITY}/ann_rate_seed${SEED}"
  if [ -f "${DIR}/checkpoint_phase_4.pt" ]; then
    echo "[SKIP] ${DIR}/checkpoint_phase_4.pt already exists."
    continue
  fi
  mkdir -p "$DIR"
  cp configs/train_m1.yaml "${DIR}/config.yaml"
  cp "results/cw_sa_uniform/provenance/ann_rate_seed${SEED}_phase1_handoff.pt" "${DIR}/checkpoint_phase_1.pt"
  PYTHONPATH=. .venv/bin/python experiments/training/train_m1_contact_stabilization.py \
    --preset v0.16.2 --model-type ann_rate --seeds "$SEED" --device mps \
    --c6b-epochs 50 --f4b-epochs 30 --val-end 3600 \
    --output-dirs "${SEED}=${DIR}" --cache-dir "$CACHE_MAIN"
done

echo "================ 4/4: DeepGRU eq_s Train-only ClosedLoopBuffer (Seeds 42, 101, 2024) ================"
for SEED in 42 101 2024; do
  DIR="${PARITY}/deep_gru_seed${SEED}"
  if [ -f "${DIR}/deep_gru/model_best_s.pt" ]; then
    echo "[SKIP] ${DIR}/deep_gru/model_best_s.pt already exists."
    continue
  fi
  mkdir -p "$DIR"
  PYTHONPATH=. .venv/bin/python experiments/training/train_baselines.py \
    --models deep_gru \
    --config configs/train_m1.yaml \
    --checkpoint "${PARITY}/spwm_seed42/checkpoint_phase_4.pt" \
    --init-checkpoint "results/baselines/seed_${SEED}/deep_gru/model.pt" \
    --enable-dagger-ar1 --contact-window-loss --selection-metric score_s \
    --epochs 50 --patience 50 --ar1-target-alpha 0.25 \
    --device mps --seed "$SEED" --output-dir "$DIR"
done

echo "=== STAGE 3 TRAINING COMPLETE ==="
