# `configs/` — Canonical Training Configurations

Locked YAML configurations for Phase 0 (grounded spiking state estimator) and Phase 1 (nominal $M_1$ dynamics handoff) training.

| File | Phase | Neuron Model | Adaptation $\gamma$ | Purpose |
| :--- | :---: | :--- | :---: | :--- |
| [`train_representation.yaml`](train_representation.yaml) | Phase 0 | ALIF (`SpikeWM`) | `0.18` | Trains `encoder`, `dynamics`, `sensory_predictor`, and `physical_decoder` (160 epochs). |
| [`train_m1.yaml`](train_m1.yaml) | Phase 1 | ALIF (`SpikeWM`) | `0.18` | Freezes Phase 0 and trains dissipative phase-space predictor $M_1$ (`target_end_phase: 1`). |
| [`train_representation_lif.yaml`](train_representation_lif.yaml) | Phase 0 | LIF (`SpikeWM-LIF`) | `0.0` | Structurally identical to `train_representation.yaml` with $\gamma = 0.0$ locked. |
| [`train_m1_lif.yaml`](train_m1_lif.yaml) | Phase 1 | LIF (`SpikeWM-LIF`) | `0.0` | Structurally identical to `train_m1.yaml` with $\gamma = 0.0$ locked. |

## Strict Structural Parity Contract

`train_representation.yaml` vs. `train_representation_lif.yaml` and `train_m1.yaml` vs. `train_m1_lif.yaml` are programmatically verified by [`tests/test_ssot_and_hygiene_contracts.py`](../tests/test_ssot_and_hygiene_contracts.py) to differ **only** in `project.name`, `neuron.gamma`, and `training.representation_checkpoint`.
