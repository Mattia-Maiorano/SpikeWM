# `spwm/` — Core SpikeWM Python Library (`v1.0.0`)

This package implements the SpikeWM world model, parameter-matched ablations, comparative baselines, data loaders, training engine, and batched Latent MPPI controller under a strict **4-layer dependency hierarchy** and **zero-fallback** policy. *(The internal package import path `spwm` is retained for backwards compatibility with checkpoints and tests.)*

## Layer Architecture

Lower layers never import from higher layers (enforced by [`tests/test_architecture_contracts.py`](../tests/test_architecture_contracts.py)):

| Layer | Subpackage | Purpose |
| :--- | :--- | :--- |
| **Layer 0** | `contracts/` | Immutable typed configs (`config.py`), tensor/state contracts (`tensors.py`, `states.py`), model protocols (`protocols.py`), and version (`version.py`). Zero internal dependencies. |
| **Layer 1** | `models/` | Dual-camera `EventEncoder` (`encoder.py`), ALIF/LIF neurons (`neurons.py`, `memory.py`), spiking latent dynamics (`dynamics.py`), dissipative phase-space surrogate $M_1$ (`predictors.py`), 6-DoF differentiable FK (`kinematics.py`), universal coincidence filter & rollout (`rollout.py`), `SPWM` (`world_model.py`), `ANNWorldModel` (`ann_ablation.py`), and `ContinuousRSSM` / `DeepGRUPredictor` / `ContinuousConvLSTM` (`baselines.py`). |
| **Layer 1** | `data/` | `EventWorldDataset` (`datasets.py`), Unity trajectory I/O (`io_unity.py`, `unity_episode_meta.py`), synchronous Unity TCP bridge client (`unity_env.py`), event camera simulator (`event_camera.py`), and 6-DoF Featherstone reference (`sim_6dof.py`). |
| **Layer 2** | `training/` | Phase 0/1 training engine (`engine.py`, `phases/`), Stage-1 CW → Stage-2 SA stabilization (`contact_stabilization.py`), losses (`losses.py`), zero-drift frozen-parameter `EMATracker` & `ClosedLoopBuffer` (`replay_buffer.py`), AR(1) action noise (`noise.py`), and checkpoints (`checkpoints.py`). |
| **Layer 3** | `evaluation/` | Batched CPU Latent MPPI (`mppi_controller.py`, `mppi_scorer.py`, `mppi.py`), open-loop rollout evaluator (`evaluator.py`), noise/OOD perturbation utilities (`robustness.py`), and trajectory/metric plotting (`visualizer.py`). |
| **Shared** | `utils/` | Deterministic cross-backend seeding (`reproducibility.py`). |

See [`docs/system_and_architecture.md`](../docs/system_and_architecture.md) for mathematical equations and exact parameter counts.
