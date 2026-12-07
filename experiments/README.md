# `experiments/` — Core Training & Evaluation Entrypoints

Executable Python entrypoints invoked by the unified pipeline ([`scripts/run_pipeline.sh`](../scripts/run_pipeline.sh)).

## `experiments/training/` — Model Training

| Script | Role |
| :--- | :--- |
| [`train.py`](training/train.py) | Phase 0 (`--mode train_representation`) and Phase 1 (`--mode train_m1`) training for `SpikeWM` (ALIF) and `SpikeWM-LIF` (LIF). Also exposed as the `spikewm-train` CLI entrypoint. |
| [`train_ann_ablation.py`](training/train_ann_ablation.py) | Phase 0 representation transfer/adaptation and Phase 1 $M_1$ training for the parameter-matched continuous `ANN-Rate` (`SpikeWM-Rate`) ablation. |
| [`train_baselines.py`](training/train_baselines.py) | Pre-training and Stage-2 fine-tuning for non-spiking baselines (`--models rssm deep_gru convlstm`), supporting contact-window SE(3)/SO(3) loss and Train-only `ClosedLoopBuffer` DAgger (`Deep GRU eq_s`). |
| [`train_m1_contact_stabilization.py`](training/train_m1_contact_stabilization.py) | Stage-2 Contact-Weighted (`CW`, 50 ep) → Sensitivity-Anchored (`SA`, 30 ep) stabilization (`--preset v0.16.2`) from untouched Phase 1 checkpoints for `SpikeWM`, `SpikeWM-LIF`, and `ANN-Rate`. |

## `experiments/eval/` — Closed-Loop PIL & Energy Evaluation

| Script | Paper Tables | Role |
| :--- | :---: | :--- |
| [`benchmark_mppi_control.py`](eval/benchmark_mppi_control.py) | **Tables 2, 4 (noise), 5** | Synchronous Unity PhysX 4 (`--unity-pil`) or offline Featherstone (`--physics-in-loop`) closed-loop Latent MPPI benchmark across `spwm`, `ann_rate`, `deep_gru`, and `rssm` with target-agnostic `trust_region` visual gating. |
| [`benchmark_classical_and_bc.py`](eval/benchmark_classical_and_bc.py) | **Table 2** | Evaluates Privileged State-Oracle Jacobian-IK + PD and parameter-matched Reactive Behavioral Cloning (`322,210` params) in live Unity PIL. |
| [`profile_energy_sops.py`](eval/profile_energy_sops.py) | **Table 6** | Computes exact per-layer three-regime 20 Hz energy accounting (Core-Only Idle Standby, Full Un-Gated Standby, and Active 20 Hz MPPI E2E) using Loihi-2 (`1.5 pJ/SOP`) and Orin GPU (`0.9 pJ/MAC`). |
