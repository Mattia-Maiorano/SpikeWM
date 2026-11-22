# PAPER_CONTEXT — SPWM-v0.14.1 Complete Architecture, Unity PhysX 4 PIL & SSOT Benchmark Context
> Compact, zero-truncation compilation of all verified v0.14.1 architecture/training/world documentation, configuration YAMLs, and 3-seed SSOT benchmark JSONs.
> Ordered with **Section 1 (Architecture, C6b->F4b Training, World Physics & Config YAMLs)** first and **Section 2 (Deduplicated 3-Seed v0.14.1 SSOT Benchmarks)** second so the entire document fits cleanly inside a single context window.

## 0. Authoritative Guardrails for Paper Writing (Read First)

1. **Lead Strictly with Synchronous Unity `6000.5.7f1` PhysX 4 PIL (`--unity-pil`, Seeds `42, 101, 2024`, `v0.14.1` Equalized `N=25` Validation Selection `[3200, 3224]` & Full `C6b->F4b` M1 Parity):**
   - **Validation Selection (`[3200, 3224]`, 42 candidate checkpoints):** SPWM (`C6b->F4b`) achieves **`77.3 ± 2.3%`** (`model` `76.0%`, `checkpoint_phase_4` `80.0%`, `model` `76.0%`) with `0.00e+00` frozen Phase 0 drift, vs `Deep GRU 45.3 ± 10.1%`, `ANN-Rate (C6b->F4b) 44.0 ± 4.0%` (`checkpoint_phase_4` `44.0%`, `checkpoint_phase_4` `48.0%`, `checkpoint_phase_3` `40.0%`), and `Continuous RSSM 20.0 ± 4.0%`.
   - **Headline Closed-Loop Unity-PIL Nominal (`50` unseen test episodes `[3600, 3649]`, $t \ge t_c$, 3D `EventCameraLogDiff.compute`):** **`SPWM Stage 4b (HO2 Residual-Gated)`** (`57.3 ± 6.1%`, `0.64 ± 0.07 cm` min error, `1.80 ± 0.45 cm` terminal error, `23.5 ms/step`, `83.3%` episodes / `40.0%` $\phi_t=1$ steps with live `w_t > 0`) vs. `SPWM Stage 4a` ($w_t \equiv 0$, `51.3 ± 7.0%`, `0.69 cm` min `Wilcoxon p=0.0277`, `2.03 cm` term `p=2.53e-04`), `Deep GRU (Residual-Gated)` (`44.0 ± 8.7%`, `+13.3 pp`, McNemar `p=0.0105`, Min `p=1.08e-14`, Term `p=0.0144`, `40.6 ms/step`), `Deep GRU (Open-Loop, w_t=0)` (`56.7 ± 10.3%`, `+0.7 pp`, McNemar `p=1.0`, Min `0.64 vs 1.10 cm` Wilcoxon `p=7.93e-12`, Term `1.80 vs 1.94 cm` `p=0.7662`), `ANN-Rate (C6b->F4b, Res.-Gated)` (`24.7 ± 10.1%`, `+32.7 pp`, McNemar `p=1.38e-09`, Min `0.64 vs 0.79 cm` `p=8.57e-05`, Term `1.80 vs 2.36 cm` `p=4.31e-06`; pre-`C6b->F4b` DAgger `ANN-Rate` `42.0 ± 10.4%`, `1.13 cm` min, `2.34 cm` term), `Continuous RSSM (Res.-Gated)` (`9.3 ± 9.2%`, `+48.0 pp`, `p=2.76e-18`), Privileged Oracle (`44.0%`), and Reactive BC (`0.0%`).
   - **Zero-Shot Unity-PIL Robustness (`N=750` Pooled Table 4 + `N=150` per Condition):** Across all 5 conditions (`Nominal`, `1.0% Noise`, `4.80 kg Payload`, `0.80x Friction`, `1.20x Friction`), **`SPWM Stage 4b` (`52.40%`)** outperforms `Deep GRU (Open-Loop, w_t=0)` (`48.80%`, `+3.60 pp`, `132/105`, Exact McNemar `p=0.0910`, Min `0.668 vs 1.307 cm` Wilcoxon `p=1.75e-62`, Term `1.790 vs 2.076 cm` `p=0.00112`), `Deep GRU (Residual-Gated)` (`36.13%`, `+16.27 pp`, Exact McNemar `p=8.34e-14`, Min `p=3.58e-68`, Term `p=4.99e-13`), `ANN-Rate (C6b->F4b, Res.-Gated)` (`27.07%`, `+25.33 pp`, `p=2.40e-29`, Min `0.668 vs 0.816 cm` `p=1.33e-16`, Term `1.790 vs 2.491 cm` `p=6.01e-33`), and `SPWM Stage 4a` (`47.20%`, `+5.20 pp`, `p=0.00557`). Under `1.0%` sensory noise (`_suppress_sparse_speckle`), `SPWM Stage 4b` achieves **`59.3 ± 8.1%`** vs `Deep GRU (Open-Loop) 43.3%` (`+16.0 pp`, `p=0.00369`), `Deep GRU (Res.-Gated) 35.3%` (`+24.0 pp`, `p=1.01e-05`), and `ANN-Rate (C6b->F4b) 29.3%` (`+30.0 pp`, `p=2.42e-07`).
   - **Table 1 Open-Loop SSOT (`N=400`, `[3600, 3999]`, `t_start=4`) & 3-Seed ALIF Energy:** `SPWM` achieves `0.00616 ± 0.00048` `H=10` Vel MSE (`3.0×` lower than `Deep GRU` `0.01852`), **`0.00523 ± 0.00029`** `H=100` Vel MSE (`16.7×` lower than `Deep GRU` `0.08716` and lower than `ANN-Rate (C6b->F4b)` `0.00577 ± 0.00036`), and **`0.06038 ± 0.00301`** overall L2 (vs `ANN-Rate (C6b->F4b)` `0.06087 ± 0.00192`). Firing rate **`12.15 ± 0.19%`** (`12.27% / 12.26% / 11.93%`), **`8,150 ± 129 SOPs/step`**, Loihi-2 standby core **`12.22 ± 0.19 nJ/step`** (**`0.244 ± 0.004 mW`** @ `20 Hz`, **`4.94 ± 0.08×`** vs Orin `60.36 nJ`), `1.219 GMACs`, full E2E **`1.0979 mJ/step`** (`21.96 mW`).
2. **Strict Best-Per-Metric Table Bolding & Parity Candor:**
   - Always report both `Deep GRU (Residual-Gated)` and `Deep GRU (Open-Loop, w_t=0)` transparently across Table 2 and Table 4, and report both `ANN-Rate (C6b->F4b)` and pre-stabilization `ANN-Rate`. Bold only the true best mean value in each column.

### `docs/system_and_architecture.md`
> Verified system, Unity 6 (6000.5.7f1) PhysX 4 environment, neural + _suppress_sparse_speckle equations, parameter census, and negative ablations

# 01 — System, Contracts, World Physics & Neural Architecture

---

## 1. Repository Layout & Layer Dependency Architecture

### 1.1 Verified Directory Skeleton
* **`spwm/` (48 `.py` files):** Core library organized into 4 strict dependency layers plus `utils/` and `version.py`:
  * **Layer 0 (`spwm/contracts/`):** [config.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/config.py), [tensors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/tensors.py), [states.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/states.py), [protocols.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/protocols.py), [version.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/version.py), [\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/__init__.py)
  * **Layer 1 (`spwm/models/`):** [encoder.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/encoder.py), [neurons.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/neurons.py), [memory.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/memory.py), [dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py), [predictors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/predictors.py), [kinematics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/kinematics.py), [rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/rollout.py) *(adds density-gated `_suppress_sparse_speckle` in `step_grounded`)*, [world_model.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/world_model.py), [ann_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/ann_ablation.py), [baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/baselines.py), [\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/__init__.py)
  * **Layer 1 (`spwm/data/`):** [event_camera.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/event_camera.py), [datasets.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/datasets.py), [io_unity.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/io_unity.py), [sim_6dof.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/sim_6dof.py), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py), [unity_episode_meta.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_episode_meta.py), [\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/__init__.py)
  * **Layer 2 (`spwm/training/`):** [engine.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/engine.py), [losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py) *(adds `compute_geodesic_so3_loss`, `compute_contact_step_weights`, `compute_contact_kinematic_loss`)*, [metrics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/metrics.py), [noise.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/noise.py), [checkpoints.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/checkpoints.py) *(adds `sanitize_checkpoint_value`)*, [replay_buffer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/replay_buffer.py) *(frozen-parameter zero-drift `EMATracker.update`)*, [contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py) *(`1,473`-line two-stage `C6b -> F4b` contact stabilization & OOD symplectic alignment module supporting both `SPWM` and `ANNWorldModel` / `ContinuousRateDynamics`)*, [diagnostics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/diagnostics.py), [phases/representation.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/representation.py), [phases/m1_nominal.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/m1_nominal.py), [phases/\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/__init__.py)
  * **Layer 3 (`spwm/evaluation/`):** [evaluator.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/evaluator.py), [mppi_controller.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_controller.py), [mppi_scorer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_scorer.py), [mppi.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi.py), [robustness.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/robustness.py), [visualizer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/visualizer.py), [metrics_resume.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/metrics_resume.py), [\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/__init__.py)
  * **Utilities & Facade:** [spwm/utils/reproducibility.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/utils/reproducibility.py), [spwm/version.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/version.py)
* **`experiments/` (16 runners + `__init__.py` = `17` `.py` files):** [train.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train.py), [train_m1_contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_m1_contact_stabilization.py) *(canonical `C6b -> F4b` M1 stabilization CLI for `--model-type {spwm,ann_rate}`)*, [train_multiseed.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_multiseed.py), [train_ann_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_ann_ablation.py), [audit_ann_rate_tuning.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/audit_ann_rate_tuning.py), [train_baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_baselines.py), [benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py), [benchmark_robustness_stress_test.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_robustness_stress_test.py), [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py) *(implements Privileged State-Oracle Jacobian-IK + PD reading true physical joint angles $\mathbf{q}_{\text{phys}}$ directly without vision, calibrated to mean `2.85 kg` payload, plus Reactive BC `322,210` params; supports both `--unity-pil` Unity PhysX 4 and legacy Python ODE)*, [profile_energy_sops.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/profile_energy_sops.py), [evaluate.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/evaluate.py), [ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/ablation.py), [optimize_mppi_cost.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/optimize_mppi_cost.py), [export_mppi_trajectory.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/export_mppi_trajectory.py), [export_ghost_trajectory.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/export_ghost_trajectory.py), [test_smooth_rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/test_smooth_rollout.py).
* **`scripts/` (`16` `.py` + `3` `.sh` = `19` files):** [eval_table1_ssot.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/eval_table1_ssot.py), [aggregate_corl_final_verification.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/aggregate_corl_final_verification.py), [scan_fallbacks.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/scan_fallbacks.py), [build_paper_context.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/build_paper_context.py), [run_unity_pil_val_selection.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_unity_pil_val_selection.py), [run_unity_pil_benchmarks.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_unity_pil_benchmarks.py), [run_remaining_cpu_suite.sh](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_remaining_cpu_suite.sh), [run_pipeline.sh](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_pipeline.sh), [run_baselines.sh](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_baselines.sh), `diagnostics/` ([analyze_alif_vs_ann_mechanism.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/analyze_alif_vs_ann_mechanism.py), [audit_spwm_seed_variance.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/audit_spwm_seed_variance.py), [compute_paired_significance.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/compute_paired_significance.py), [eval_phase0_kinematics.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/eval_phase0_kinematics.py), [export_training_budget_parity.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/export_training_budget_parity.py), [forensic_rssm_gru_failure.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/forensic_rssm_gru_failure.py), [forensic_unity_pil_decomposition.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/forensic_unity_pil_decomposition.py)), and utility scripts ([generate_metrics_resumes.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/generate_metrics_resumes.py), [json_compressor.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/json_compressor.py), [parse_logs.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/parse_logs.py), [prune_stale_phase_flags.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/prune_stale_phase_flags.py), [render_simulation_video.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/render_simulation_video.py), [sanity_check_data.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/sanity_check_data.py)).
* **`figures/`:** Retains [architecture.pdf](file:///Users/Mattia/Desktop/Studies/Temp/figures/architecture.pdf) and manuscript sources ([main_v0_12_4.tex](file:///Users/Mattia/Desktop/Studies/Temp/figures/main_v0_12_4.tex), [main_v0_12_4.pdf](file:///Users/Mattia/Desktop/Studies/Temp/figures/main_v0_12_4.pdf)).
* **`sim/`:** Unity `6000.5.7f1` project (`Assets/` including [UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs) and [GhostVisualizerSceneBuilder.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Editor/GhostVisualizerSceneBuilder.cs), `Library/`, `Logs/`, `Packages/`, `ProjectSettings/`, `UserSettings/`, `Stevedore.conf`) and `ExportedTrajectories/` containing `4,000` `.json.gz` files (`trajectory_00000.json.gz` .. `trajectory_03999.json.gz`; zero HDF5/NPZ files).
* **`tests/` (`18` test modules + `__init__.py` = `19` `.py` files, `105` tests total):** Enforcing architectural contracts, zero-fallback AST scanning, Unity PhysX 4 bridge & 3D log-event parity (`1` live Unity test in [test_unity_bridge_parity.py](file:///Users/Mattia/Desktop/Studies/Temp/tests/test_unity_bridge_parity.py)), and `104` offline unit/contract/leakage/PIL integrity tests (including `test_ann_rate_contact_stabilization_freeze_and_ema_parity` in [test_training_phases.py](file:///Users/Mattia/Desktop/Studies/Temp/tests/test_training_phases.py)).

### 1.2 Layer Rules & Strict Anti-Fallback Policy
* **Dependency Rule:** Lower layers never import higher layers (`Layer 0` zero internal/PyTorch-unrelated deps; `Layer 1` imports `Layer 0`; `Layer 2` imports `Layers 0–1` and `spwm.utils`; `Layer 3` imports `Layers 0–2` and `spwm.utils`). Phase strategies in `spwm/training/phases/` are strictly `< 150` lines (`representation.py` = `123` lines, `m1_nominal.py` = `145` lines, delegating two-stage `C6b -> F4b` stabilization to [spwm/training/contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py) via [M1PhaseStrategy.stabilize_contact](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/m1_nominal.py#L136-L145)).
* **Zero-Drift Frozen EMA & Scoped Strict Loads:** [EMATracker.update](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/replay_buffer.py#L50-L66) checks `requires_grad` and copies frozen/integer/buffer tensors verbatim while smoothing only trainable floating-point weights, guaranteeing `0.00e+00` drift on frozen Phase 0 weights (`parity.max_phase0_weight_diff == 0.0` across all seeds). [sanitize_checkpoint_value](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/checkpoints.py#L27-L56) enforces strict primitive/`torch.Tensor` checkpoint serialization, and all state loads use `strict=True`.
* **AST Enforcement:** 3-argument `getattr(obj, attr, default)`, ternary `hasattr(...)` fallbacks, `strict=False` checkpoint loads, silent `except` swallowing, and silent `dict.get` config fallbacks are banned and verified by [scripts/scan_fallbacks.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/scan_fallbacks.py) and [tests/test_anti_fallback.py](file:///Users/Mattia/Desktop/Studies/Temp/tests/test_anti_fallback.py) (`Zero fallbacks detected across 3 target(s)`).

---

## 2. Layer 0 Contracts & SSOT Configuration

* **Version Solver ([spwm/contracts/version.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/version.py#L29-L32)):** `VersionSolver(version=0, minor=12, patch=3, prefix="SPWM")` evaluates `GLOBAL_VERSION.tag == "SPWM-v0.12.3"` and `GLOBAL_VERSION.snake_case == "spwm_v0_12_3"`. Production YAMLs ([results/spwm_v0_12_4_train_m1/config.yaml](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/config.yaml#L2)) explicitly set `project.name: spwm_v0_12_4`, while scripts that read `GLOBAL_VERSION.tag` directly record `"SPWM-v0.12.3"`.
* **Typed Config ([spwm/contracts/config.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/config.py#L61-L484)):** `ExperimentConfig` composes 10 frozen dataclasses (`ProjectConfig`, `EnvironmentConfig`, `DataConfig`, `ModelConfig`, `LatentNeuronConfig`, `MemoryConfig`, `TrainingConfig`, `LossConfig`, `EvaluationConfig`, `MPPIConfig`). `_strict_dict_to_dataclass` rejects unknown keys; `ExperimentConfig.with_overrides` exposes `31` explicit keyword-only parameters covering `project`, `data`, `training`, and `loss` subsets (`config.py:446-480`). `ContactStabilizationConfig` ([contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L46-L104)) provides typed defaults for the `C6b -> F4b` stabilization pipeline.
  * `MPPIConfig.__post_init__` (`config.py:372-398`) validates `num_samples > 0`, `horizon > 0`, `action_dim > 0`, `temperature > 0`, `shoulder_sigma_multiplier > 0`, `elbow_sigma_multiplier > 0`, `nominal_update_gamma in (0, 1]`, `noise_beta in [0, 1)`, `chunk_size > 0`, `num_iterations > 0`, `w_joint_accel >= 0`, `w_joint_limit >= 0`, and `max_action_delta > 0`.
* **Tensor & Phase-Space Invariants ([spwm/contracts/tensors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/tensors.py#L12-L114)):** `J = 6`, `C_EVENT = 4`, `latent_dim = 128 == q_dim (32) + p_dim (96)`, `p_dim % q_dim == 0` (`3x`), and `2 * num_keypoints (16) == q_dim (32)`. `assert_phase_space_contract` checks `actions.shape[-1] == action_dim` when `action_dim` is passed (`tensors.py:89`) or `> 0` otherwise (`tensors.py:94`).
* **State Containers & Protocols ([spwm/contracts/states.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/states.py), [spwm/contracts/protocols.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/protocols.py)):** Standardized containers include `ALIFState`, `MultiTimescaleState`, `DynamicsState`, `RolloutResult` (returned by `rollout_latent`, holding `trajectory` and `fast_trajectory`), `ClosedLoopTrajectory`, and `Tier2EvalResult`.

---

## 3. Physical World, Simulator & Dataset Splits

### 3.1 Unity `6000.5.7f1` Articulated Arm & Spawner
* **Engine & Solver:** Unity `6000.5.7f1` ([ProjectVersion.txt](file:///Users/Mattia/Desktop/Studies/Temp/sim/ProjectSettings/ProjectVersion.txt#L1-L2)), macro timestep $\Delta t = 0.05\,\text{s}$ (`20 Hz`), `physicsSubSteps = 5` ($\Delta t_{\text{fixed}} = 0.01\,\text{s}$ / `100 Hz`), `24` solver position / `8` velocity iterations ([RoboticTelemetryLogger.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/RoboticTelemetryLogger.cs#L65-L108)).
* **7-Segment Kinematic Chain ([ArticulatedRobotRig.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/ArticulatedRobotRig.cs#L722-L833), [kinematics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/kinematics.py#L18-L49)):** Total zero-configuration height is `1.25 + 0.05 + 0.05 + 0.28 + 0.25 + 0.04 + 0.04 + 0.06 = 2.02 m`.

| Link | Parent | Anchor $(0, \Delta y, 0)$ [m] | Mass [kg] | Limits [deg] | Drive Stiffness / Damping / MaxForce | Rotation Axis (from `AxisRotationEuler`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Base_Root` | `-1` | `1.25` | `20.0` | Fixed | — | — |
| `Shoulder_Pan` ($q_0$) | `0` | `0.05` | `2.5` | `[-120, 120]` | `300 / 75 / 600` | `(0.0, 1.0, 0.0)` |
| `Shoulder_Lift` ($q_1$) | `1` | `0.05` | `2.2` | `[-90, 185]` | `320 / 80 / 600` | `(1.0, 0.0, 0.0)` |
| `Elbow_Flex` ($q_2$) | `2` | `0.28` | `1.6` | `[-155, 15]` | `260 / 65 / 500` | `(0.5375, -0.2756, -0.7969)` |
| `Wrist_Pitch` ($q_3$) | `3` | `0.25` | `0.6` | `[-95, 95]` | `200 / 50 / 350` | `(0.5375, -0.2756, -0.7969)` |
| `Wrist_Yaw` ($q_4$) | `4` | `0.04` | `0.5` | `[-75, 75]` | `180 / 45 / 300` | `(0.0, 0.0, -1.0)` |
| `Wrist_Roll` ($q_5$) | `5` | `0.04` (tip `+0.06`) | `0.5` | `[-180, 180]` | `150 / 40 / 250` | `(0.0, 1.0, 0.0)` |

* **Unity Actuation ([ActionConditionedController.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/ActionConditionedController.cs#L459-L475)):** Default `MotorTargetPD` writes `qDes` / `dqDes` to `ArticulationBody.xDrive` using the table's per-joint `DriveStiffness` and `DriveDamping` (`setupHoldSteps = 6`).
* **Payloads & Grasp ([ProceduralObjectSpawner.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/ProceduralObjectSpawner.cs#L152-L214)):** Three elevation planes (`Low ~1.04 m`, `Mid ~1.14 m`, `High ~1.26 m`; classified in [kinematics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/kinematics.py#L248-L255) by `y < 1.08`, `1.08 <= y < 1.18`, `y >= 1.18`), forward reach `[0.42, 0.52] m`, mass $m \in [1.20, 4.50]\,\text{kg}$ (`Light < 2.30`, `Normal [2.30, 3.40)`, `Heavy >= 3.40` per [unity_episode_meta.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_episode_meta.py#L68)), geometries `Sphere`/`Box`/`ElongatedCylinder`, locked via `FixedJoint` on contact.

### 3.2 Legacy Python 6-DOF ODE Stepper & Synthetic 2D Event Camera (Unit-Test Reference)
* **Closed-Loop Physics ([sim_6dof.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/sim_6dof.py#L282-L359)):** Analytical `100 Hz` decoupled 6-DOF articulated dynamics stepper (diagonal effective inertia, `sub_steps=5`, `drive_stiffness = 16.5`, `damping = 0.15`, `gravity_scale = 0.22`, `kp = 18.0`, `kd = 0.80`) retained for unit tests and historical regression provenance (`t_c = p1_indices[0] = t_contact - 7`).
* **Dataset Splits ([datasets.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/datasets.py#L40-L55,L265-L366)):** `4,000` trajectories (`T = 105` steps, `4x32x32` log-events at `20 Hz`) split strictly by ID into **Train `[0, 3200)`**, **Val `[3200, 3600)`**, and **Test `[3600, 4000)`**. When `strict_dataset=True` (default), `extrap_ds` reuses `[3600, 3700)` (`datasets.py:270`). `weighted_sampling=True` applies `WeightedRandomSampler` (`2.5x` heavy `mass >= 3.40`, `2.5x` mid-plane `1.08 <= y < 1.18`, `5.0x` both).

### 3.3 Synchronous Unity PhysX 4 & Live 3D Log-Event Closed-Loop Bridge
* **Server & Protocol ([UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs#L49-L409), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py#L32-L401)):** Launched via Unity `6000.5.7f1` `-batchmode`, exposing a localhost `127.0.0.1` TCP server with length-prefixed JSON (`ping`, `reset`, `step`, `replay_waypoint_step`, `shutdown`). `UnityClosedLoopBridge` executes `EventCameraLogDiff.compute` on live static global + egocentric wrist `RenderTexture` cameras.
* **Causal Proportional Servo Lead ([benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L429-L437), [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py#L255-L263)):** All `--unity-pil` controllers use the shared causal outer proportional lead `q_cmd = q_des + 4.0 * (q_des - curr_q_phys)` and `u_pd = clip(q_cmd / 3.14, -1.0, 1.0)` using only closed-loop observed `curr_q_phys`.
* **Mandatory Parity Gate ([test_unity_bridge_parity.py](file:///Users/Mattia/Desktop/Studies/Temp/tests/test_unity_bridge_parity.py)):** Open-loop replay of `trajectory_03600.json.gz` verified `replay_waypoint_step max |q_bridge - q_logged| = 0.000000e+00 rad`, explicit `step(u_t)` `max |q_step - q_logged| = 2.072334e-02 rad` (`mean = 3.502089e-03 rad`), and `step_grounded` decoded FK error on live Unity 3D `EventCameraLogDiff.compute` events of **`2.00 cm` median** (`2.02 cm` mean, `1.87 cm` $\phi_t=1$ median, `174.6` mean events/step).

---

## 4. Neural Architecture & Verified Parameter Census

### 4.1 Exact Parameter Count Breakdown
Measured programmatically from [world_model.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/world_model.py#L43-L176) and baseline modules using `results/spwm_v0_12_4_train_m1/config.yaml`:

| Model / Submodule | Total Params | Active Inference Params | Notes |
| :--- | :---: | :---: | :--- |
| `encoder` (`conv` `5,856` + `wrist_stem` `5,040` + `fusion_head` `528` + `proj` `4,480`) | `15,904` | `15,904` | Dual-camera `4x32x32 -> 8x8` SpatialSoftmax (`0` params) $\to 128$-d |
| `sensory_predictor` (`Linear(128, 128, bias=False)`) | `16,384` | `16,384` | Top-down error prediction $\hat{\mathbf{x}}_t = \mathbf{W}_{\text{sens}}\mathbf{z}_{t-1}$ |
| `dynamics` (`memory` `512` + `input_proj` `33,024` + `recurrent_proj` `24,576` + `q_proj` `8,192` + `action_proj` `1,536` + `W_vel` `8,192` + `fuse_spikes` `24,672` + `fuse_mems` `24,576` + `norm` `192` + `gate_scale` `32`) | `125,504` | `117,312` | `W_vel.weight` (`8,192`) is a legacy buffer for `strict=True`; velocity uses slice `p[..., :q_dim]` |
| `predictor` (`backbone` `101,376` + `force_head` `24,672` + `dissipation_head` `24,672` + `restorative_q_head` `8,224`) | `158,944` | `158,944` | Dissipative phase-space attractor $M_1(\mathbf{z}_t, \mathbf{u}_t)$ |
| `physical_decoder` (`pos_head` `2,630` + `vel_head` `6,726`) | `9,356` | `9,356` | Decodes $\hat{\mathbf{q}}^* \in \mathbb{R}^6$, $\hat{\mathbf{p}}^* \in \mathbb{R}^6$ |
| `critic` (`critic.net` `128 -> 256 -> 128 -> 1`) | `66,049` | `0` | Training-only (`MPPIConfig.w_critic = 0.0` at test time) |
| **`SPWM` Total** | **`392,141`** | **`317,900`** | `74,241` inactive at closed-loop inference (`224,993` trainable in `C6b->F4b` vs `167,148` frozen Phase 0) |
| `ANNWorldModel` ([ann_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/ann_ablation.py)) | `392,141` | `317,900` | Continuous leaky rate (`__call__` returns `Dict[str, Tensor]`) |
| `ContinuousRSSM` ([baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/baselines.py)) | `380,460` | `380,460` | Deterministic `d=256` GRU + `s=32` stochastic state (`8,256` `raw_std` output weights discarded in deterministic inference) |
| `DeepGRUPredictor` ([baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/baselines.py)) | `338,868` | `338,868` | `hidden_dim=164` 2-layer GRU (`encoder` `15,904`, `gru1` `147,600`, `gru2` `162,360`, `kin_to_feat` `1,664`, `decoder` `11,340`) |
| `ContinuousConvLSTM` ([baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/baselines.py)) | `296,892` | `296,892` | Spatial 2D ConvLSTM (`conv_channels=(32,48)`, `hidden=56`; open-loop rollout only, not wired to PIL MPPI) |

### 4.2 Core Forward Equations (`file:line` Verified)
1. **Dual-Stream Visual Encoder ([encoder.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/encoder.py#L43-L160)):**
   `feat = conv(E_t) + fusion_head(wrist_stem(E_t[:, 2:4]))` $\in \mathbb{R}^{B \times 16 \times 8 \times 8}$. `SpatialSoftmax` computes 2D centers of mass $\mathbf{k}_t \in [-1, 1]^{32}$, and `proj` (`Linear(32, 128) + LayerNorm + SiLU`) yields $\mathbf{x}_t \in \mathbb{R}^{128}$.
2. **Density-Gated Spatial Coincidence Filter (`_suppress_sparse_speckle`, [rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/rollout.py#L29-L96)):**
   Executed inside `step_grounded` **strictly gated on `isinstance(model.dynamics, SpikingLatentDynamics)`** (leaving `ANNWorldModel` completely untouched). Measuring isolated single-pixel rate $p_g$ over pixels with zero active neighbors in their per-camera $3 \times 3$ neighborhood (`n3_primary == 0`) on the global channels (`c0=0, c1=2`): whenever `p_g > 0.005` (`density_threshold = 0.005`), per-camera coincidence masks keep pixels satisfying `(n3_cam >= 1) & (n5_cam >= 2)` across 3×3 (`_SPECKLE_K3`) and 5×5 (`_SPECKLE_K5`) neighborhoods per camera (`(0, 2)` and `(2, C)`). Clean Unity `EventCameraLogDiff.compute` event frames trigger `0.0%` false activations while filtering isolated uniform background activity noise before visual encoding and event-activity gating.
3. **Multi-Timescale ALIF Memory ([neurons.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/neurons.py#L40-L213), [memory.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/memory.py#L27-L109)):**
   Two pools of `128` ALIF neurons (`N=256`) with clamped decays $\beta_{\text{mem}} \in [0.50, 0.98]$ (init `0.80`) and $\beta_{\text{adapt}} \in [0.80, 0.995]$ (init `0.90` reactive, `0.985` deep), $\gamma = 0.18$, $V_{\text{th},0} = 1.0$, and `AtanSurrogate` ($\alpha = 2.0$):
   $$\mathbf{V}_t = \beta_{\text{mem}}\mathbf{V}_{t-1} + \mathbf{I}_{\text{soma}, t} - \mathbf{s}_{t-1}V_{\text{th},0}, \quad \mathbf{A}_t = \beta_{\text{adapt}}\mathbf{A}_{t-1} + \mathbf{s}_{t-1}, \quad \mathbf{s}_t = \Theta(\mathbf{V}_t - (V_{\text{th},0} + \gamma \mathbf{A}_t))$$
4. **Spiking Latent Dynamics & Anti-Evanescence Stasis Gate ([dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py#L80-L210), [rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/rollout.py#L77-L96)):**
   $$\mathbf{I}_{\text{soma}, t} = \mathbf{W}_{\text{in}}\boldsymbol{\varepsilon}_t + \mathbf{W}_p\mathbf{p}_{t-1} + \mathbf{W}_q\mathbf{q}_{t-1} + \mathbf{W}_u\mathbf{u}_t, \quad \mathbf{p}_t = \operatorname{LayerNorm}\big(\mathbf{W}_{sp}\mathbf{s}_t + \mathbf{W}_m \tanh(\mathbf{V}_t)\big)$$
   Velocity readout slices $\mathbf{v}_p = \mathbf{p}_t[:, :32]$, damped by event activity $a_t = \max(\operatorname{mean}|E_{\text{global}}|, \operatorname{mean}|E_{\text{wrist}}|)$ (`stasis_sigma=0.003`, `activity_threshold=0.001`, `max_k_gate=0.35`, `gate_ramp_steps=4`, `max_correction_norm=0.50`):
   $$\mathbf{v}_{p,\text{eff}} = \tanh\!\left(\frac{a_t}{\sigma_{\text{stasis}}}\right)\mathbf{v}_p, \quad a_{\text{eff}} = \max(0, a_t - \theta_{\text{act}}), \quad K_{\text{gate}} = \operatorname{ramp}(g_{\text{steps}}) \cdot \left(1 - e^{-\operatorname{softplus}(g)\cdot a_{\text{eff}}}\right) K_{\max} \cdot \tanh^2\!\left(\frac{a_{\text{eff}}}{\sigma_{\text{stasis}}}\right)$$
   $$\mathbf{q}_t = \mathbf{q}_{t-1} + \Delta t\,\mathbf{v}_{p,\text{eff}} + K_{\text{gate}}\,\operatorname{clip\_norm}(\mathbf{k}_t - \mathbf{q}_{t-1}, 0.50)$$
5. **Action-Conditioned Attractor $M_1$ ([predictors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/predictors.py#L69-L115)):**
   $$\mathbf{h}_t = \operatorname{Backbone}([\mathbf{z}_t, \mathbf{u}_t]), \quad \gamma_t = \sigma(\mathbf{W}_{\text{diss}}\mathbf{h}_t + b_{\text{diss}}), \quad (b_{\text{diss},0} = -2.0)$$
   $$\hat{\mathbf{p}}_{t+1} = (1 - \Delta t\,\gamma_t)\mathbf{p}_t + \mathbf{f}_p(\mathbf{h}_t), \quad \hat{\mathbf{q}}_{t+1} = \mathbf{q}_t + \Delta t\big(\hat{\mathbf{p}}_{t+1}[:, :32] + \mathbf{f}_q(\mathbf{h}_t)\big)$$
   Contact stabilization introduces singularity-free $\text{SO}(3)$ geodesic supervision ([compute_geodesic_so3_loss](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L301-L320)), contact-window step weighting ([compute_contact_step_weights](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L323-L334)), and wrist-weighted SE(3) kinematic objectives ([compute_contact_kinematic_loss](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L337-L436)) in `spwm/training/losses.py`, executed from [contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py) and [train_m1_contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_m1_contact_stabilization.py).

### 4.3 Parameter-Matched Continuous Rate Ablation (`ContinuousRateMemory` & `ContinuousRateDynamics`)
Verbatim step equations verified from [spwm/models/ann_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/ann_ablation.py#L134-L347) (`392,141` total / `317,900` active params, matching SPWM 1:1 while replacing binary ALIF thresholding/adaptation with smooth leaky sigmoidal rate activations; unaffected by `_suppress_sparse_speckle`):
$$\mathbf{I}_t = \mathbf{W}_{\text{in}}\boldsymbol{\varepsilon}_t + \mathbf{b}_{\text{in}} + \mathbf{W}_{\text{rec}}\mathbf{p}_{t-1} + \mathbf{W}_q\mathbf{q}_{t-1} + \mathbf{W}_u\mathbf{u}_t$$
$$\mathbf{m}_t^{(i)} = \tilde{\beta}_i \odot \mathbf{m}_{t-1}^{(i)} + (1 - \tilde{\beta}_i) \odot (g_i \odot \mathbf{I}_t^{(i)}), \quad \tilde{\beta}_i = \operatorname{clamp}(\beta_{\text{mem}}^{(i)}, 0.01, 0.999), \quad \mathbf{r}_t^{(i)} = \sigma(\mathbf{m}_t^{(i)})$$
$$\mathbf{p}_t = \operatorname{LayerNorm}\!\left(\mathbf{W}_{\text{rate}}\mathbf{r}_t + \mathbf{b}_{\text{rate}} + \mathbf{W}_{\text{mem}}\tanh(\mathbf{m}_t)\right)$$
$$\mathbf{v}_t = \tanh\!\left(\frac{\max(\operatorname{act}_t, 0)}{\sigma_{\text{stasis}}}\right)\mathbf{p}_t[:, :q_{\text{dim}}], \quad \mathbf{q}_t = \mathbf{q}_{t-1} + \Delta t\,\mathbf{v}_t + K_{\text{gate}}(\operatorname{act}_t)\odot \operatorname{bound}(\mathbf{k}_{\text{sens}, t} - \mathbf{q}_{t-1})$$

---

## 5. Design Decisions & Negative Ablations

Key architectural rejections verified against the historical engineering log ([History.md](file:///Users/Mattia/Desktop/Studies/Temp/History.md)) and [RESEARCH_LOG.md](file:///Users/Mattia/Desktop/Studies/Temp/RESEARCH_LOG.md):

1. **Strict Port-Hamiltonian Skew-Symmetric Recurrence (`J - R`) Rejected:** Constraining recurrence to $\mathbf{W}_{\text{rec}} = \mathbf{J} - \mathbf{R}$ with hard boundary reflections caused catastrophic long-horizon freezing (`v5.3/v5.4`: $H=1$ `0.0919 rad` -> $H=100$ `1.1479 rad`; `v6.1` momentum $\mathbf{J}-\mathbf{R}$: `+280%` $H=1$ error). [dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py#L81-L84) uses unconstrained projections and [predictors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/predictors.py#L20-L29) learns a state-dependent dissipative field ($\gamma_t, \mathbf{f}_p, \mathbf{f}_q$).
2. **Zero-Lag `PhysicalDecoder` (`alpha_pos=0.0, alpha_vel=0.0`) Over EMA Filtering:** Causal EMA decoder filtering introduced phase lag; zeroing both cut final velocity error by `12.5%` (`0.2187 -> 0.1914 rad/s`).
3. **Stasis Noise Floor `activity_threshold = 0.001` Over `0.012`:** Recalibrating from `0.012` to `0.001` with channel-max activity cut Phase 1 `val_loss` by `-40.4%` (`0.00722 -> 0.00430`) and prevented static attractor deadlock.
4. **Sub-Threshold Membrane / Readout Sensory-Drive Subtraction Rejected (Track B0/1A):** Subtracting sensory residuals directly from continuous membrane/readout drives reduced event-noise sensitivity slightly but disrupted physical kinematics; density-gated spatial coincidence filtering (`_suppress_sparse_speckle`, strictly on `SpikingLatentDynamics`) preserves `0.0%` false activations on clean frames while restoring `1.0%` sensory-noise PIL performance (`29.3% -> 59.3%`).

### `docs/training_curriculum_and_mppi.md`
> Verified Phase 0, C6b->F4b contact stabilization & OOD symplectic alignment, synchronized step_grounded + HO2 handover, Latent MPPI cost, and equalized baselines

# 02 — Training Curriculum, Loss Formulations & MPPI Control

---

## 1. Phase 0: Grounded State Estimator (`train_representation`)

Implemented in [RepresentationPhaseStrategy](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/representation.py#L15-L123) (`123` lines) using config [results/spwm_v0_12_4_train_representation/config.yaml](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/config.yaml):

* **Gradient Isolation (`representation.py:21-31,47-51`):** `predictor` and `critic` are frozen (`requires_grad=False`); only `encoder`, `dynamics`, `sensory_predictor`, and `physical_decoder` train. `dynamics.action_proj` is zero-initialized ([dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py#L84)).
* **Optimizer & Cosine Schedule (`representation.py:34-45,100-103`):** Adam across 5 parameter groups:
  * `encoder`, `dynamics` (non-`beta_`), `sensory_predictor`: `lr = 1e-4` (`TrainingConfig.learning_rate`), `weight_decay = 5e-4`.
  * `dynamics` (`beta_*` leak parameters): `lr = 0.5 * 1e-4 = 5e-5`, `weight_decay = 0.0`.
  * `physical_decoder`: `probe_lr = 2e-4`, `probe_weight_decay = 1e-4`.
  * Cosine annealing scales all parameter group LRs from $1.0\times \to 0.20\times$ across `epochs = 160` (`grad_clip_norm = 0.8`).
* **Phase 0 Total Loss ([losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L124-L200)):**
  $$\mathcal{L}_{\text{Phase 0}} = \lambda_{\text{kin}}\mathcal{L}_{\text{kinematic}} + \lambda_{\text{deriv}}\mathcal{L}_{\text{deriv}} + \lambda_{\text{smooth}}\mathcal{L}_{\text{smooth}} + \lambda_{\text{kin\_sm}}\mathcal{L}_{\text{kin\_smooth}} + \lambda_{\text{spk}}\mathcal{L}_{\text{spike\_bal}} + \lambda_{\text{sens}}\mathcal{L}_{\text{sensory}}$$
  with defaults (`LossConfig`, `config.py:303-315`): $\lambda_{\text{kin}}=5.0$, $\lambda_{\text{deriv}}=1.0$, $\lambda_{\text{smooth}}=0.1$, $\lambda_{\text{kin\_sm}}=0.5$, $\lambda_{\text{spk}}=0.25$, $\lambda_{\text{sens}}=1.0$:
  1. `l_kinematic`: $\operatorname{MSE}_{\text{sum}}(\hat{\mathbf{q}}^*, \mathbf{q}^*) + \operatorname{MSE}_{\text{sum}}(\hat{\mathbf{p}}^*, \mathbf{p}^*)/\sigma_v^2 + 40.0\big(\operatorname{MSE}_{\text{sum}}(\mathbf{p}_{\text{ee}}, \mathbf{p}_{\text{ee}}^*) + 0.5\,\operatorname{MSE}_F(\mathbf{R}_{\text{ee}}, \mathbf{R}_{\text{ee}}^*)\big)$ via [DifferentiableForwardKinematics](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/kinematics.py#L52).
  2. `l_derivative`: $\operatorname{MSE}_{\text{sum}}(\mathbf{q}_{t+1}-\mathbf{q}_t, \Delta t\,\mathbf{p}_t[:, :q_{\text{dim}}])$.
  3. `l_smoothness`: $\operatorname{SmoothL1}_{\beta=0.1,\text{sum}}(\mathbf{p}_{t+1}, \mathbf{p}_t)$.
  4. `l_kinematic_smooth` (`losses.py:95-121,166-168`): Calls `_decoded_kinematic_temporal_loss(..., reduce_joint_sum=True)` summing across joints: finite-difference velocity loss + `0.25 * vel_mid` consistency + `0.5 * ddq_loss`, where `ddq_pred = (pos_pred[:, 2:] - 2*pos_pred[:, 1:-1] + pos_pred[:, :-2]) / dt`.
  5. `l_spike_balance` (`losses.py:171-180`): $\sum_i (\bar{s}_i - 0.12)^2 + 4.0\sum_i \operatorname{ReLU}(0.02 - \bar{s}_i)^2 + 2.0\sum_i \operatorname{ReLU}(\bar{s}_i - 0.45)^2$ (`target_spike_rate = 0.12`).
  6. `l_sensory`: $\operatorname{MSE}_{\text{sum}}(\boldsymbol{\varepsilon}_t, \mathbf{0})$.
* **Scoped Checkpoint Handoff ([checkpoints.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/checkpoints.py#L68-L91)):** `load_representation_checkpoint` loads `encoder`, `sensory_predictor`, `dynamics`, and `physical_decoder` each with `strict=True`, leaving `predictor` and `critic` untouched.

---

## 2. Phase 1 Warmup (`train_m1`) & `v0.14.0` Two-Stage Contact Stabilization (`C6b -> F4b`)

### 2.1 Phase 1 Nominal Warmup & Legacy Latch Curriculum (`train_m1`)
Implemented in [M1PhaseStrategy](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/m1_nominal.py#L24-L145) (`145` lines) and orchestrated by [BaseTrainer](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/engine.py#L190-L316) using [results/spwm_v0_12_4_train_m1/config.yaml](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/config.yaml):

* **Frozen Representation & Optimizer (`m1_nominal.py:27-39`, `engine.py:236-239`):** Representation stays in `eval()` with `requires_grad=False`. Adam updates `model.predictor` and `model.critic` (`lr = 1e-4`, `weight_decay = 5e-4`, dropping to `5e-5` in Latch Phase 4).
* **Base Phase 1 Loss ([losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L203-L298)):**
  $$\mathcal{L}_{\text{Phase 1}} = \mathcal{L}_{M_1,\text{latent}} + 1.0\,\mathcal{L}_{\text{kin\_M1}} + w_{\text{critic}}\,\mathcal{L}_{\text{critic}}$$
  including latent MSE with `2.0x` position / `3.0x` velocity contact-window weights, decoded SE(3) Frobenius/position MSE, and discounted Monte Carlo value critic $V^*_t = \|\mathbf{p}_{\text{ee}}-\mathbf{p}^*_{\text{ee}}\|_2 + (1 - \cos\theta_{\text{err}}) + 0.95\,V^*_{t+1}$.
* **Original 4-Phase Latch Forensic (`noise.py:46-154`, superseded after `checkpoint_phase_1.pt`):**
  1. Phase 1 (`w_t = 0.60`, `alpha = 0.0`, `dagger_ratio = 0.0`) produces clean `checkpoint_phase_1.pt` before the irreversible Phase 2 cliff (`7`-epoch `w_t -> 0` drop), noisy full-horizon `H=102` critic spike, and corrupted `6`-trajectory (`[3200..3205]`) Python-ODE DAgger buffer degraded Seeds `101` and `2024` in later phases.
  2. Therefore, the canonical `v0.14.0` pipeline preserves each seed's untouched **`checkpoint_phase_1.pt`** and executes [M1PhaseStrategy.stabilize_contact](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/m1_nominal.py#L136-L145) (`C6b -> F4b`), overwriting `checkpoint_phase_2.pt`, `checkpoint_phase_3.pt`, `checkpoint_phase_4.pt`, `model.pt`, and `best_model.pt` cleanly.

### 2.2 Canonical `v0.14.0` Two-Stage Contact Stabilization & OOD Symplectic Alignment (`C6b -> F4b`)
Implemented in [spwm/training/contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py) and [experiments/train_m1_contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_m1_contact_stabilization.py) using [ContactStabilizationConfig](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L46-L104):

* **Frozen Phase 0 Parity & Zero-Drift EMA:** `freeze_phase0_and_verify` freezes all `167,148` Phase 0 parameters and updates only the `224,993` trainable `predictor + critic` weights (`392,141` total). Because float32 EMA previously drifted frozen batch/projection tensors slightly across restarts, [EMATracker.update](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/replay_buffer.py#L50-L66) now updates only `requires_grad` float tensors (`ema_decay = 0.990`), guaranteeing exact **`max_phase0_weight_diff = 0.0` (`0.00e+00`)** across all seeds (`42, 101, 2024`).
* **Alive Critic & Optimizer:** Adam with `CosineAnnealingLR` updates `predictor` (`wd_predictor = 1e-4`) and `critic` (`lr_critic = 3e-4`, **`weight_decay = 0.0`** to prevent prior weight-decay collapse so `critic_corr` stays `0.369–0.493` vs collapsed `0.0`). Cached Phase 0 features (`Phase0FeatureCache`) accelerate `batch_size = 64` dual-stream rollouts (`~463–476 s` per seed on `mps`).
* **Stage 1 — `C6b` Contact-Window & Wrist Stabilization (`50` epochs, `lr_predictor: 1e-4 -> 2e-5`):**
  * **Dual-Stream BPTT:** Combines full-horizon Stream A (`stream_a_weight = 1.0`, `t_start = 2`, active-perception blend `w_a` fading `0.25 -> 0.0` linearly over `10` epochs) with `H=12` mid-motion/contact-window open-loop Stream B (`stream_b_weight = 1.5`, `_sample_stream_b_starts`: `50%` pre-contact `[t_c-6, t_c-1]`, `40%` early `[min, t_c-7]`, `10%` post-contact `[t_c, t_c+6]`).
  * **Contact-Window Geodesic & Wrist-Weighted Loss ([losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L301-L436)):** [compute_contact_step_weights](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L323-L334) emphasizes `[t_c - 2, t_c + 7]` (`contact_step_weight = 2.0`). [compute_contact_kinematic_loss](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L337-L436) combines:
    * Latent MSE ($\lambda_{\text{latent}} = 0.20$, $\lambda_{\text{pos\_lat}} = 1.0$, $\lambda_{\text{vel\_lat}} = 0.5$).
    * Decoded joint kinematics with wrist-weighted velocity ($\lambda_{\text{pos\_kin}} = 3.0$, $\lambda_{\text{vel\_kin}} = 5.0$, `joint_vel_weights = (1.0, 1.0, 1.0, 1.5, 1.2, 2.5)` targeting distal wrist lag/chatter on `q_3..q_5`).
    * Explicit Cartesian L2 + MSE (`w_ee_mse = 40.0`, `w_ee_l2 = 10.0`), singularity-free $\text{SO}(3)$ geodesic error `(1 - cos theta) + 0.5*theta` via [compute_geodesic_so3_loss](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L301-L320) (`w_rot_geo = 15.0`, `w_rot_frob = 0.0`), decoded smoothness (`w_smooth = 1.0`), and Stream-B Monte Carlo critic (`w_critic = 0.25`).
  * **Action-Jacobian Sensitivity Hinge ([compute_action_jacobian_hinge](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L554-L577)):** Finite-difference hinge (`du ~ N(0, 0.05^2)`) weighted by `w_jac = 0.25` penalizes excessive action sensitivity $\operatorname{ReLU}(S_q - 0.20) + 0.25\operatorname{ReLU}(S_p - 0.60)$. Saves mid snapshot at ep `25` (`checkpoint_phase_2.pt`) and EMA winner to `checkpoint_phase_3.pt`.
* **Stage 2 — `F4b` OOD Velocity & Symplectic Alignment (`30` epochs, `lr_predictor: 1e-4 -> 1e-5`, initialized from end-`C6b` winner):**
  Adds three targeted regularizers atop the dual-stream `C6b` objective to eliminate off-manifold action-Jacobian sign-flips (especially Seed 2024 `q_3` / mid-trajectory velocity blowups under OOD MPPI actions):
  1. **Exact Row/Column Jacobian Symplectic Alignment ([compute_jacobian_symplectic_alignment](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L580-L618)):** Differentiates $J_q = \partial \hat{\mathbf{q}}_{t+1}/\partial \mathbf{u}_t$ and $J_v = \partial \hat{\mathbf{p}}_{t+1}/\partial \mathbf{u}_t$ (`n_jac = 16`), enforcing positive row/column cosine alignment (`w_row = 0.70`, `w_col = 0.25`, margin `0.5`) plus scaled symplectic matching `0.75 * 10.0 * ||J_q - dt * J_v||^2`.
  2. **OOD AR(1) Symplectic & Velocity-Bound Rollout ([compute_ood_symplectic_losses](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L621-L669)):** Rolls `M1` forward `k_ood = 6` steps under AR(1) action perturbations ($\beta = 0.70$, $\sigma_{\text{ood}} = 0.35$, `n_ood = 32`), penalizing discrete-velocity mismatch `(q_t - q_{t-1})/dt - v_t` (`w_ood_symp = 1.25`) and excessive speed (`w_v_bound = 0.80` for `|v| > 2.2` plus `2x` penalty on `|v_3| > 0.30`).
  3. **Drifted-Latent Velocity-Match Loss ([compute_drifted_vmatch_loss](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L672-L729)):** Perturbs starting latents ($\sigma_q \le 0.30$, $\sigma_p \le 0.80$, `80%` probability) and rolls `k_drift = 16` steps under mixed `50%` OOD-perturbed expert actions / `50%` perturbed grasping-hold anchors, matching decoded velocity `vel_head(p_t)` toward detached finite differences `((q_t - q_{t-1})/dt).detach()` with `joint_weights = (1.0, 1.0, 1.0, 3.0, 1.0, 1.0)` and `w_vmatch_drift = 2.50`.
* **Tier-1 Multi-Horizon EMA Validation Selection ([compute_stabilization_selection_score](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L891-L916)):** Selects strictly on validation trajectories `[3200, 3600)` (zero test leakage) minimizing:
  $$\text{score} = \text{cw\_ee\_cm} + 25\,\text{cw\_rot} + 15\,\text{cw\_vel} + 10\,\text{cw\_q5\_vel} + 25\,\text{t15\_h1\_vel} + 0.5\,\text{t15\_h10\_ee} + 0.5\,\text{t2\_h100\_ee} + \text{penalties}$$
  with penalty triggers if `t2_h100_ee > 1.85 cm` or `critic_std < 0.02`. Emits `checkpoint_phase_4.pt`, `model.pt`, `best_model.pt`, and `contact_stabilization_metrics.json`.

---

## 3. Open-Loop Soft-Fade vs. Closed-Loop Residual Handover

1. **Open-Loop Rollout Soft-Fade ([rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/rollout.py#L208-L277)):** During `phase_flags == 1`, `rollout_latent` blends $\mathbf{z}_{t+1} = (1 - w_t)\mathbf{z}_{\text{pred}} + w_t \mathbf{z}_{\text{grounded}}$ where $w_t = \operatorname{clamp}(g_{\text{steps}} / 4, 0, 1) \cdot w_{\max}$ ($w_{\max} = 0.60$, reaching `0.15 -> 0.30 -> 0.45 -> 0.60` only while `act_val > activity_threshold` in `dynamics.py:192-195`). Upon entering `phase_flags == 2`, `fade_counter == 1` applies $0.50\,w_{\max} = 0.30$, then drops to `0.00`.
2. **Synchronized Closed-Loop `step_grounded` ([benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L498-L560)):** At every closed-loop step, `step_grounded` synchronizes `sync_state.z_prev = curr_z.detach()` to the active MPPI latent state and passes the actually executed physical action `action = u_exec.unsqueeze(0)` (instead of stale internal action/latent buffers), updates `SpikingLatentDynamics` via density-gated `_suppress_sparse_speckle` (`p_g > 0.005`), and preserves exact `in_sensory_phase = (phase_flags[t] == 1)` tracking with `grounded_steps = 0` outside $\phi_t = 1$.
3. **Calibrated SE(3) & Sag-Aware Residual-Gated Handover (`HO2`, [benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L236-L264)):** During $\phi_t = 1$, live Unity 3D `EventCameraLogDiff.compute` frames produce $\mathbf{z}_{\text{obs}}$ via `step_grounded` (`SPWM` / `ANN-Rate`) or `step_online` (`ContinuousRSSM` / `DeepGRUPredictor`). Under `--baseline-handover-mode residual_gated` (default), decoded SE(3) errors `dist_pred`, `rot_pred`, `dist_obs`, `rot_obs` against `target_final_mat` govern $w_t$ identically across all architectures:
   * **Hard position override:** `dist_pred > tau` (`0.026 m` default) **and** `dist_obs < 0.025 m` **and** `rot_obs < 0.049 rad` $\implies w_t = 0.85$.
   * **Orientation correction branch:** `rot_pred > 0.045 rad` **and** `rot_obs < rot_pred - 0.005` **and** `dist_obs < 0.030 m` **and** `rot_obs < 0.055 rad` $\implies w_t = 0.50$.
   * **Position residual scaling:** `dist_obs < dist_pred` **and** `rot_obs < 0.08 rad` $\implies w_t = 0.40 \cdot \operatorname{clip}((\text{dist\_pred} - 0.020) / 0.035,\, 0,\, 1)$.
   * **Late post-contact sag adaptation:** `t >= t_c` **and** `dist_pred < 0.022 m` **and** `rot_pred < 0.035 rad`, when `(dist_obs > dist_pred + 0.006 or rot_obs > rot_pred + 0.018)` while `dist_obs < 0.045 m` and `rot_obs < 0.085 rad` $\implies w_t = 0.25$.
   * Otherwise: $w_t = 0.00$. Calibrated `HO2` + synchronized `step_grounded` increases live `phi_t = 1` handover engagement for `SPWM Stage 4b` from `2.8%` steps / `17.3%` episodes (`v0.13.0`) to **`40.0%` steps / `83.3%` episodes** (`Table 2`), delivering consistent closed-loop improvements over `Stage 4a` ($w_t \equiv 0$).

---

## 4. MPPI Control & `N=25` Held-Out Validation Selection

* **Latent MPPI Cost ([mppi_controller.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_controller.py#L406-L551), [MPPIConfig](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/config.py#L341-L370)):** Evaluates `K=256`, `H=10`, `N_iter=3`, `temperature=0.20`, `nominal_update_gamma=0.60`, `max_action_delta=0.10`, `noise_sigma=0.08` (`1.6x` shoulder, `1.4x` elbow, `noise_beta=0.90`):
  $$\mathcal{C}_k = \sum_{h=1}^{H}\Big[w_{\text{pos}}\|\mathbf{p}_{\text{ee},h}-\mathbf{p}^*_h\|_2 + w_{\text{rot}}\big((1-\cos\theta_h) + 0.5\,\theta_h\big) + w_{\text{jerk}}\|\Delta\mathbf{u}_h\|_2^2 - w_{\text{prog}}\,\alpha_h\,(\Delta\mathbf{p}_h\cdot \hat{\mathbf{d}}_h) + w_{\text{damp}}(1-\alpha_h)\|\Delta\mathbf{p}_h\|_2\Big]$$
  $$+\; w_{\text{j\_acc}}\sum \|\Delta^2\hat{\mathbf{q}}_h\|_2^2 + w_{\text{j\_lim}}\sum \big(\operatorname{ReLU}(\hat{\mathbf{q}}_h - \mathbf{q}_{\max}) + \operatorname{ReLU}(\mathbf{q}_{\min} - \hat{\mathbf{q}}_h)\big)^2 + \gamma^H (w_{\text{critic}}\,w_{\text{pos}}\,V(\mathbf{z}_H))$$
  with `w_pos=80.0`, `w_rot=100.0`, `w_jerk=4.0`, `w_progress=50.0`, `w_damping=12.0`, `w_joint_accel=15.0`, `w_joint_limit=50.0`, `w_critic=0.0`, `gamma_discount=0.95`, and deadband factor $\alpha_h = \operatorname{clamp}((e_{\text{pos},h} - 0.03)/0.10, 0, 1)$.
  * **2-Stage SE(3) Lookahead (`benchmark_mppi_control.py`):** Horizon steps `t + tau <= t_c` target `target_grasp_mat`, while `t + tau > t_c` target `target_final_mat`.
  * **Grasp Success Criteria (`mppi_scorer.py:21-61`):** An episode succeeds iff (i) end-effector position error stays `< 3.0 cm` across the final 3-step settling window, (ii) terminal $\text{SO}(3)$ orientation error `< 0.05 rad`, and (iii) terminal joint velocity $\|\dot{\mathbf{q}}(t_{\text{grasp}})\|_2 < \tau_{\text{vel}} = \max(1.5, 1.1\|\dot{\mathbf{q}}^*_{t_{\text{grasp}}}\|_2)\,\text{rad/s}$.
* **Equalized Unity PhysX 4 `N=25` Validation Selection (`[3200, 3224]`, [run_unity_pil_val_selection.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_unity_pil_val_selection.py)):**
  Before any test evaluation on `[3600, 3649]`, all `42` candidate checkpoints across `SPWM` (5 per seed), `ANN-Rate` (5 per seed), `Continuous RSSM` (2 per seed), and `Deep GRU` (2 per seed) are evaluated under identical `v0.14.0` Unity PhysX 4 PIL (`results/unity_pil/val_checkpoint_selection.json`). Winners by `max(grasp_success_rate_pct)` with tie-break `min(terminal_error_cm)` then `min(terminal_placement_accuracy_cm)`:
  * **`SPWM` (`77.3 ± 2.3%` 3-seed Val mean):** Seed 42 selects **`model`** (`76.0%`, `0.61 / 1.37 cm`, `phi1 w>0 = 44.0%`), Seed 101 selects **`checkpoint_phase_4`** (`80.0%`, `0.64 / 1.97 cm`, `phi1 w>0 = 27.5%`, identical to `model.pt`), Seed 2024 selects **`model`** (`76.0%`, `0.59 / 1.63 cm`, `phi1 w>0 = 38.5%`).
  * **`ANN-Rate (C6b -> F4b)` (`44.0 ± 4.0%` 3-seed Val mean):** Seed 42 selects **`checkpoint_phase_4`** (`44.0%`, `0.73 / 1.70 cm`, `phi1 w>0 = 12.0%`), Seed 101 selects **`checkpoint_phase_4`** (`48.0%`, `0.82 / 2.41 cm`, `phi1 w>0 = 4.5%`), Seed 2024 selects **`checkpoint_phase_3`** (`40.0%`, `0.60 / 2.81 cm`, `phi1 w>0 = 14.0%`).
  * **`Deep GRU` (`45.3 ± 10.1%` mean):** Selects `model` on all 3 seeds (`56.0% / 44.0% / 36.0%`).
  * **`Continuous RSSM` (`20.0 ± 4.0%` mean):** Selects `model` (`16.0%`, `20.0%`) and `model_pre_dagger_60ep` (`24.0%`, Seed 101).
* **Optimization & Training Budget Parity ([training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json), `contact_stabilization_metrics.json`):** Both `SPWM` and `ANN-Rate` (`392,141` total / `317,900` active params) train Phase 0 (`160` epochs, disjoint), Phase 1 (`240/240/260` epochs to `checkpoint_phase_1.pt`), and the identical two-stage contact stabilization `C6b -> F4b` (`50 + 30` epochs updating `predictor + critic` only with `0.00e+00` frozen Phase 0 diff; `475.9 s`, `463.0 s`, `463.6 s` wall-clock on MPS for `SPWM` vs `926.0 s`, `920.2 s`, `934.0 s` for `ANN-Rate`). `Continuous RSSM` (`76–77` epochs, `0.95–0.98 h`) and `Deep GRU` (`80–99` epochs, `1.11–1.33 h`) backpropagate end-to-end across full 105-step trajectories.

---

## 5. Training Replication Commands

```bash
# 1. Phase 0: Representation Estimator (160 epochs)
.venv/bin/python experiments/train.py \
  --config results/spwm_v0_12_4_train_representation/config.yaml \
  --mode train_representation --epochs 160 --output-dir results/spwm_v0_12_4_train_representation

# 2. Phase 1 Warmup + Multi-Seed Pre-Stabilization Checkpoints (Seeds 42, 101, 2024)
.venv/bin/python experiments/train.py \
  --config results/spwm_v0_12_4_train_m1/config.yaml \
  --mode train_m1 --epochs 240 --weighted-sampling \
  --representation-checkpoint results/spwm_v0_12_4_train_representation/model.pt \
  --output-dir results/spwm_v0_12_4_train_m1
.venv/bin/python experiments/train_multiseed.py \
  --seeds 101 2024 --rep-epochs 160 --m1-epochs 240 --output-dir results/multiseed

# 3. Canonical v0.14.1 M1 Contact Stabilization & OOD Symplectic Alignment (C6b -> F4b) for SPWM & ANN-Rate
PYTHONPATH=. .venv/bin/python experiments/train_m1_contact_stabilization.py \
  --model-type spwm --seeds 42 101 2024 --device mps
PYTHONPATH=. .venv/bin/python experiments/train_m1_contact_stabilization.py \
  --model-type ann_rate --seeds 42 101 2024 --device mps

# 4. Parameter-Matched ANN-Rate Base Phase 0 + Phase 1 Warmup (per seed, 160 rep + 240 M1 epochs)
.venv/bin/python experiments/train_ann_ablation.py --seed 42 --output-dir results/ann_ablation

# 5. Equalized Continuous Recurrent Baselines (Multi-Step SE(3) + AR(1) + ClosedLoopBuffer DAgger)
.venv/bin/python experiments/train_baselines.py \
  --config results/spwm_v0_12_4_train_m1/config.yaml \
  --checkpoint results/spwm_v0_12_4_train_m1/model.pt \
  --m1-metrics results/spwm_v0_12_4_train_m1/metrics_spwm_v0_12_4.json \
  --models deep_gru --seed 101 --epochs 80 --patience 20 --lr 3e-4 \
  --enable-dagger-ar1 --ar1-warmup-epochs 10 --ar1-ramp-epochs 20 --ar1-target-alpha 0.25 \
  --dagger-start-epoch 15 --dagger-frequency 5 --device mps --output-dir results/multiseed_rssm/seed_101
```

---

## 6. Baselines & Three PIL Operating Regimes

1. **Reactive Behavior Cloning (`ReactiveBCPolicy`, `322,210` params; [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py#L44-L105,L295-L373)):** `EventEncoder` (`15,904`) + `GRUCell(134, 242)` (`274,428`) + `MLP(242 -> 128 -> 6)` (`31,878`), trained `50` epochs (`scheduled_sampling -> 0.50`, `MSE + 0.1 * action_smooth`).
2. **Privileged State-Oracle Jacobian-IK + PD (`mode == "fixed_pd"`; [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py#L108-L138,L231-L242)):** Reads true physical joint angles `q_phys` directly without vision (`OnlineEventCameraStream` uncalled) and uses oracle `t_c`; calibrated to `2.85 kg` mean payload (`kp = 18.0`, `kd = 0.80`).
3. **Equalized Baseline Training & 3 PIL Operating Regimes (`ContinuousRSSM` & `DeepGRUPredictor`; [train_baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_baselines.py), [benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L160-L193,L498-L560)):**
   * **Equalized AR(1) + DAgger Training (`--enable-dagger-ar1`):** `80`-step AR(1) rollouts (`beta=0.90`, `sigma=0.08`, `alpha -> 0.25`) + `ClosedLoopBuffer` DAgger (`10% -> 50%`).
   * **Three Evaluated PIL Operating Regimes (`--baseline-handover-mode`):**
     * **`open_loop` (`--disable-handover`, $w_t \equiv 0$):** Prior/feedback rollout without online visual updates.
     * **`ungated` (`--baseline-handover-mode ungated`, $w_t \equiv 1.0$):** Unconditional `curr_z = z_obs` replacement on every $\phi_t=1$ step.
     * **`residual_gated` (`--baseline-handover-mode residual_gated`, default):** Applies synchronized `HO2` `_compute_residual_handover_weight` identically to `SPWM`, `ANN-Rate`, `ContinuousRSSM`, and `DeepGRUPredictor` (`curr_z = (1 - w_t)*z_pred + w_t*z_obs`).

### `docs/benchmarks_evidence_and_replication.md`
> Verified v0.14.0 SSOT Tables 1-5, N=25 validation selection, N=750 pooled OOD & paired statistics, ALIF vs ANN-Rate mechanism, forensic decomposition, and replication runbook

# 03 — Benchmarks, Verified Evidence & Replication Runbook (`v0.14.1`)

All primary closed-loop control metrics (`v0.14.1`) execute inside live synchronous **Unity `6000.5.7f1` PhysX 4 Featherstone + 3D `EventCameraLogDiff.compute` Physics-in-the-Loop (`--unity-pil`)** ([UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py)), with rigid `FixedJoint` attachment (`payload_attached = (t >= t_c)`), causal outer proportional tracking lead (`kp_outer = 4.0`), synchronized `step_grounded` (`dyn_state.z_prev = curr_z.detach()`, `action = u_exec`), calibrated SE(3)/sag handover (`HO2`), density-gated `_suppress_sparse_speckle`, identical two-stage `C6b -> F4b` M1 contact-stabilization training applied to both `SPWM` and `ANN-Rate`, and identical `N=25` validation-split (`[3200, 3224]`) checkpoint selection across all models prior to unseen test evaluation (`[3600, 3649]`).

An episode counts as a grasp success iff (i) end-effector position error stays `< 3.0 cm` across the final 3-step settling window, (ii) terminal $\text{SO}(3)$ orientation error `< 0.05 rad`, and (iii) terminal joint velocity $\|\dot{\mathbf{q}}(t_{\text{grasp}})\|_2 < \tau_{\text{vel}} = \max(1.5, 1.1\|\dot{\mathbf{q}}^*_{t_{\text{grasp}}}\|_2)\,\text{rad/s}$.

**SSOT Evidence:** [unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json), [val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json), [training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json), [comparative_metrics_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json), [contact_stabilization_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json), [contact_stabilization_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/contact_stabilization_summary.json), [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json), [energy_profiling_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/energy_profiling/energy_profiling_metrics.json), [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json), [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json), and [RESEARCH_LOG.md](file:///Users/Mattia/Desktop/Studies/Temp/RESEARCH_LOG.md).

---

## 1. Contact Stabilization Parity (`SPWM` vs. `ANN-Rate`) & Equalized `N=25` Validation Selection

### 1.1 Two-Stage `C6b -> F4b` Contact Stabilization Parity (`[3200, 3399]` Offline Val)
Both `SPWM` ([s42](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json), [s101](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_101_m1/contact_stabilization_metrics.json), [s2024](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_2024_m1/contact_stabilization_metrics.json)) and `ANN-Rate` ([s42](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/seed_42_m1/contact_stabilization_metrics.json), [s101](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/seed_101_m1/contact_stabilization_metrics.json), [s2024](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/seed_2024_m1/contact_stabilization_metrics.json)) are trained from their untouched Phase 1 checkpoints (`checkpoint_phase_1.pt`) using the exact same `C6b` (50 ep) $\to$ `F4b` (30 ep) objective (`392,141` total / `317,900` active inference params: `224,993` trainable `predictor + critic`, `167,148` frozen Phase 0):

| Model / Seed | Phase 0 Max Diff | ALIF / Mean Rate | `C6b` Best Ep / Score | `F4b` Best Ep / Score | `t2 H=100` EE / Vel | `t15 H=1` Vel MSE | `cw_ol` EE / Vel / `q5` Vel | Critic Std (`Corr`) | Wall-Clock (`MPS`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPWM` (`42`)** | **`0.00e+00`** | `12.26%` | `50` / `4.308` | `30` / `4.387` | `1.09 cm` / `0.00788` | `0.01794` | `1.56 cm` / `0.02368` / `0.00348` | `0.0356` (`0.480`) | `475.9 s` |
| **`SPWM` (`101`)** | **`0.00e+00`** | `12.23%` | `50` / `4.386` | `30` / `4.451` | `1.11 cm` / `0.00784` | `0.01633` | `1.63 cm` / `0.02406` / `0.00365` | `0.0334` (`0.493`) | `463.0 s` |
| **`SPWM` (`2024`)** | **`0.00e+00`** | `11.91%` | `50` / `4.333` | `30` / `4.377` | `1.10 cm` / `0.00795` | `0.01554` | `1.56 cm` / `0.02409` / `0.00323` | `0.0360` (`0.369`) | `463.6 s` |
| `ANN-Rate` (`42`) | **`0.00e+00`** | `49.45%` | `50` / `4.129` | `30` / `4.230` | `1.10 cm` / `0.00823` | `0.01651` | `1.46 cm` / `0.02378` / `0.00270` | `0.0499` (`0.534`) | `926.0 s` |
| `ANN-Rate` (`101`) | **`0.00e+00`** | `49.90%` | `50` / `4.259` | `30` / `4.408` | `1.13 cm` / `0.00830` | `0.02032` | `1.51 cm` / `0.02423` / `0.00304` | `0.0496` (`0.359`) | `920.2 s` |
| `ANN-Rate` (`2024`) | **`0.00e+00`** | `49.50%` | `50` / `4.230` | `30` / `4.468` | `1.09 cm` / `0.00829` | `0.02375` | `1.50 cm` / `0.02390` / `0.00321` | `0.0471` (`0.419`) | `934.0 s` |

*(Additional scalars: `SPWM` `t2 H=100` rotation errors `0.0401 / 0.0404 / 0.0401 rad`, `cw_ol` rotation errors `0.0396 / 0.0392 / 0.0392 rad`, `pred_norm = 8.54 / 15.79 / 16.30`, `diss_b_mean = -0.207 / -0.880 / -0.899`. `ANN-Rate` `t2 H=100` rotation errors `0.0406 / 0.0407 / 0.0409 rad`, `cw_ol` rotation errors `0.0370 / 0.0370 / 0.0372 rad`, `pred_norm = 17.97 / 18.20 / 19.64`, `diss_b_mean = -1.026 / -1.045 / -1.137`.)*

### 1.2 Equalized Unity PhysX 4 `N=25` Validation Selection (`[3200, 3224]`) & Compute Parity
Before any test evaluation on `[3600, 3649]`, all `42` saved candidate checkpoints were evaluated identically inside synchronous Unity PhysX 4 on `[3200, 3224]` ([val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json)):

| Model | Selected Checkpoints (`42 / 101 / 2024`) | Val `Succ%` (`[3200, 3224]`) | Val Mean ± Std (`%`) | Val `Min / Term` (`cm`) | Val $\phi_1$ $w>0$ (`%`) | All Candidate Val `Succ%` (`p1 / p2 / p3 / p4 / model` or `pre / model`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`SPWM (C6b->F4b)`** | `model` / `phase_4` / `model` | `76.0 / 80.0 / 76.0` | **`77.3 ± 2.3`** | `0.61/1.37`, `0.64/1.97`, `0.59/1.63` | `44.0 / 27.5 / 38.5` | `s42: 36/48/44/60/76`; `s101: 40/68/68/80/64`; `s2024: 36/28/24/68/76` |
| `Deep GRU` | `model` / `model` / `model` | `56.0 / 44.0 / 36.0` | `45.3 ± 10.1` | `0.80/1.48`, `1.38/2.71`, `1.11/2.18` | `23.0 / 37.5 / 48.5` | `s42: 0.0 / 56.0`; `s101: 0.0 / 44.0`; `s2024: 0.0 / 36.0` |
| `ANN-Rate (C6b->F4b)` | `phase_4` / `phase_4` / `phase_3` | `44.0 / 48.0 / 40.0` | `44.0 ± 4.0` | `0.73/1.70`, `0.82/2.41`, `0.60/2.81` | `12.0 / 4.5 / 14.0` | `s42: 20/24/12/44/40`; `s101: 12/8/16/48/40`; `s2024: 24/32/40/4/8` |
| `Continuous RSSM` | `model` / `pre_dagger_60ep` / `model` | `16.0 / 24.0 / 20.0` | `20.0 ± 4.0` | `0.85/2.50`, `0.90/2.46`, `0.97/2.56` | `17.0 / 18.0 / 22.0` | `s42: 0.0 / 16.0`; `s101: 24.0 / 8.0`; `s2024: 12.0 / 20.0` |

*(Note: On `seed_101_m1`, `checkpoint_phase_4.pt` and `model.pt` have `0.0` parameter difference; selection picks the first highest-scoring tag per canonical order. Prior pre-`C6b->F4b` `ANN-Rate` DAgger checkpoints archived in `results/ann_ablation/backup_pre_c6b_f4b/` achieved `56.0 / 32.0 / 68.0%` [`52.0 ± 18.3%`, `Min = 0.99 cm`] on `[3200, 3224]` and `42.0 ± 10.4%` [`Min = 1.13 cm`] on Table 2. Disjoint training wall-clock: `SPWM` Phase 0 `160` ep [`2.58 / 1.76 / 1.76 h`] + Phase 1 warmup [`240/240/260` ep] + `C6b->F4b` `50+30` ep [`7.9 / 7.7 / 7.7 min`]; `ANN-Rate` `160+240` ep [`5.67 / 5.61 / 5.74 h`] + `C6b->F4b` `50+30` ep [`15.4 / 15.3 / 15.6 min`]; `Continuous RSSM` `76/76/77` E2E ep [`0.98 / 0.95 / 0.96 h`]; `Deep GRU` `99/80/80` E2E ep [`1.33 / 1.12 / 1.11 h`]; `Continuous ConvLSTM` Seed 42 `54` ep [`1.30 h`].)*

---

## 2. Table 1 — Open-Loop SSOT Rollout ($N=400$ Test `[3600, 3999]`, $t_{\text{start}}=4$)

From [comparative_metrics_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json):

| Model Architecture | Params (Active) | Seeds | Pos $H=1$ | Pos $H=10$ | Pos $H=50$ | Pos $H=100$ | Vel $H=1$ | Vel $H=10$ | Vel $H=50$ | Vel $H=100$ | Overall L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Continuous ConvLSTM | `296,892` | `42` | **`0.00002`** | **`0.00012`** | **`0.00150`** | `0.00707` | `0.00147` | **`0.00553`** | **`0.01095`** | `0.33696` | `0.06597` |
| Deep GRU | `338,868` | `3` | `0.00003 ± 0.00001` | `0.00147 ± 0.00044` | `0.00195 ± 0.00003` | `0.00469 ± 0.00048` | `0.00203 ± 0.00019` | `0.01852 ± 0.00237` | `0.01332 ± 0.00024` | `0.08716 ± 0.01445` | `0.08903 ± 0.00010` |
| Continuous RSSM | `380,460` | `3` | `0.00007 ± 0.00004` | `0.00033 ± 0.00006` | `0.00174 ± 0.00004` | `0.00152 ± 0.00014` | `0.00153 ± 0.00186` | `0.01660 ± 0.00201` | `0.02256 ± 0.00088` | `0.02130 ± 0.00082` | `0.06522 ± 0.00224` |
| ANN-Rate (`C6b->F4b`) | `392,141 (317,900)` | `3` | `0.00016 ± 0.00007` | `0.00030 ± 0.00009` | `0.00165 ± 0.00009` | `0.00118 ± 0.00024` | **`0.00098 ± 0.00030`** | `0.00673 ± 0.00033` | `0.01188 ± 0.00079` | `0.00577 ± 0.00036` | `0.06087 ± 0.00192` |
| **SPWM (`C6b->F4b`)** | `392,141 (317,900)` | `3` | `0.00010 ± 0.00001` | `0.00035 ± 0.00003` | `0.00158 ± 0.00009` | **`0.00106 ± 0.00006`** | `0.00239 ± 0.00169` | `0.00616 ± 0.00048` | `0.01101 ± 0.00060` | **`0.00523 ± 0.00029`** | **`0.06038 ± 0.00301`** |

*(Additional 3-seed horizons: `SPWM` `H=5` Pos `0.00081 ± 0.00047` / Vel `0.01498 ± 0.00238`, `H=25` Pos `0.00065 ± 0.00009` / Vel `0.01308 ± 0.00118`; `ANN-Rate` `H=5` Pos `0.00040 ± 0.00004` / Vel `0.03571 ± 0.01971`, `H=25` Pos `0.00084 ± 0.00005` / Vel `0.01442 ± 0.00043`. Training `ANN-Rate` with `C6b->F4b` dramatically improves its open-loop rollout error from `0.09982 -> 0.06087` overall L2 and `0.03356 -> 0.00673` `H=10` Vel MSE, while `SPWM` retains the best `H=100` Pos/Vel MSE and overall L2.)*

---

## 3. Table 2 & Table 3 — Unity PhysX 4 Closed-Loop PIL Nominal Control & Ablations (`[3600, 3649]`)

### 3.1 Table 2 — 3-Seed Closed-Loop PIL Across Models & Operating Regimes (`N=50` × `3` Seeds)
From [unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json):

| Method (`50` Test Episodes `[3600, 3649]`) | Per-Seed (`42 / 101 / 2024`) | PIL Succ (%) | Min Err (cm) | Term Err (cm) | $\|\Delta^2 q\|$ | $\|\Delta^3 q\|$ | Flips | Latency (ms) | $w>0$ Ep / Step (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Privileged Jacobian-IK + PD (Oracle, no vision)* | *Seed 42 (50 ep)* | *`44.0`* | *`0.52 ± 0.06`* | *`1.64 ± 0.38`* | *`0.00774`* | *`0.00771`* | *`10.56`* | *`5.4`* | *—* |
| Reactive BC (`322,210` params, Seed 42) | Seed 42 (50 ep) | `0.0` | `1.30 ± 0.84` | `7.73 ± 3.06` | `0.00750` | `0.01048` | `21.04` | `3.4` | — |
| Continuous RSSM (Open-Loop, $w_t=0$) | `8.0 / 10.0 / 22.0` | `13.3 ± 7.6` | `1.07 ± 0.06` | `2.64 ± 0.12` | `0.02885` | `0.03976` | `50.10` | `34.2` | `0.0 / 0.0` |
| Continuous RSSM (Un-Gated Online, $w_t=1.0$) | `0.0 / 0.0 / 0.0` | `0.0 ± 0.0` | `1.11 ± 0.06` | `14.59 ± 1.09` | `0.04018` | `0.04782` | `46.54` | `34.2` | `100.0 / 100.0` |
| Continuous RSSM (Residual-Gated Online) | `4.0 / 4.0 / 20.0` | `9.3 ± 9.2` | `1.04 ± 0.07` | `2.50 ± 0.21` | `0.02916` | `0.04008` | `49.91` | `34.3` | `61.3 / 17.6` |
| Deep GRU (Open-Loop, $w_t=0$) | `48.0 / 54.0 / 68.0` | `56.7 ± 10.3` | `1.10 ± 0.25` | `1.94 ± 0.30` | **`0.00492`** | **`0.00416`** | **`14.43`** | `40.6` | `0.0 / 0.0` |
| Deep GRU (Un-Gated Online, $w_t=1.0$) | `0.0 / 0.0 / 0.0` | `0.0 ± 0.0` | `1.35 ± 0.31` | `5.81 ± 2.13` | `0.00657` | `0.00700` | `17.34` | `40.6` | `100.0 / 100.0` |
| Deep GRU (Residual-Gated Online) | `40.0 / 54.0 / 38.0` | `44.0 ± 8.7` | `1.18 ± 0.27` | `2.16 ± 0.49` | `0.00506` | `0.00441` | `15.56` | `40.6` | `74.0 / 37.3` |
| ANN-Rate (`C6b->F4b`, Open-Loop, $w_t=0$) | `26.0 / 36.0 / 14.0` | `25.3 ± 11.0` | `0.82 ± 0.03` | `2.39 ± 0.78` | `0.01000` | `0.01002` | `25.27` | **`23.2`** | `0.0 / 0.0` |
| ANN-Rate (`C6b->F4b`, Residual-Gated) | `26.0 / 34.0 / 14.0` | `24.7 ± 10.1` | `0.79 ± 0.05` | `2.36 ± 0.72` | `0.01009` | `0.01017` | `26.41` | **`23.2`** | `24.7 / 10.3` |
| *ANN-Rate (Pre-`C6b->F4b` DAgger, Res.-Gated)* | *`48.0 / 30.0 / 48.0`* | *`42.0 ± 10.4`* | *`1.13 ± 0.20`* | *`2.34 ± 0.54`* | *`0.00835`* | *`0.00772`* | *`22.55`* | *`23.5`* | *`19.3 / 7.3`* |
| SPWM Stage 4a (Open-Loop, $w_t \equiv 0$, Val-Sel.) | `44.0 / 52.0 / 58.0` | `51.3 ± 7.0` | `0.69 ± 0.05` | `2.03 ± 0.32` | `0.00710` | `0.00683` | `21.71` | `23.5` | `0.0 / 0.0` |
| **SPWM Stage 4b (Residual-Gated, Val-Sel.)** | **`56.0 / 52.0 / 64.0`** | **`57.3 ± 6.1`** | **`0.64 ± 0.07`** | **`1.80 ± 0.45`** | `0.00727` | `0.00722` | `22.85` | `23.5` | `83.3 / 40.0` |

*(Candor on `ANN-Rate (C6b -> F4b)` vs. pre-stabilization `ANN-Rate`: Applying `C6b -> F4b` to `ANN-Rate` reduces its spatial min placement error by **`30.1%` (`1.13 -> 0.79 cm`)** and cuts open-loop Table 1 L2 rollout error by **`39.0%` (`0.09982 -> 0.06087`)**, but because `ANN-Rate`'s saturated continuous sigmoidal rates (`mean rate ~49.6%`) lack discrete ALIF adaptive thresholding, the aggressive OOD Jacobian/velocity alignment increases terminal wrist chatter ($|\Delta^2 q| = 0.00835 \to 0.01009$), lowering strict 3-criterion grasp success from `42.0 ± 10.4%` to `24.7 ± 10.1%`. Both regimes are reported transparently so neither training-objective differences nor post-stabilization chatter can be seen as favoring `SPWM`.)*

### 3.2 Table 3 — 3-Seed 6-Row Disentangled SPWM Ablation Progression (`[3600, 3649]`)
From [unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json):

| Ablation Stage (Seeds `42 / 101 / 2024`) | Per-Seed (`42 / 101 / 2024`) | PIL Succ (%) | Min Err (cm) | Term Err (cm) | $\|\Delta^2 q\|$ | $\|\Delta^3 q\|$ | Flips | Latency (ms) | $w>0$ Ep / Step (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. SPWM-Base (Phase 1 Warmup, Unsmoothed) | `44.0 / 28.0 / 14.0` | `28.7 ± 15.0` | `0.87 ± 0.04` | `2.34 ± 0.50` | `0.01058` | `0.01069` | `29.11` | **`22.7`** | `0.0 / 0.0` |
| 2. + Smooth MPPI Controls (Phase 1) | `40.0 / 38.0 / 16.0` | `31.3 ± 13.3` | `0.92 ± 0.12` | `2.29 ± 0.59` | `0.01022` | `0.00932` | `27.49` | `23.3` | `0.0 / 0.0` |
| 3a. + Phase 4 Stabilization (No Lookahead/HO) | `48.0 / 28.0 / 48.0` | `41.3 ± 11.5` | `0.73 ± 0.07` | `2.45 ± 0.38` | `0.00694` | `0.00659` | **`21.67`** | `23.3` | `0.0 / 0.0` |
| 3b. + $N=25$ Val-Selected (No Lookahead/HO) | `36.0 / 38.0 / 44.0` | `39.3 ± 4.2` | `0.73 ± 0.05` | `2.40 ± 0.48` | **`0.00688`** | **`0.00650`** | `22.15` | `23.3` | `0.0 / 0.0` |
| 4a. + 2-Stage SE(3) Lookahead (Val-Sel., $w_t \equiv 0$) | `44.0 / 52.0 / 58.0` | `51.3 ± 7.0` | `0.69 ± 0.05` | `2.03 ± 0.32` | `0.00710` | `0.00683` | `21.71` | `23.5` | `0.0 / 0.0` |
| **4b. + Residual Rejection Gate (`HO2`, Full SPWM)** | **`56.0 / 52.0 / 64.0`** | **`57.3 ± 6.1`** | **`0.64 ± 0.07`** | **`1.80 ± 0.45`** | `0.00727` | `0.00722` | `22.85` | `23.5` | `83.3 / 40.0` |

---

## 4. Table 4 — Zero-Shot OOD Robustness (`5` Conditions × `N=150`, Pooled `N=750`) & Statistical Significance

### 4.1 Table 4 — 5-Condition Unity PhysX 4 OOD Robustness Suite (`[3600, 3649]`)
From [unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json) (cell format: `Per-Seed` | `Succ ± Std` (`Δ_rel`) / `Min cm` / `Term cm` [`w>0 Ep/Step`, mean `w`]):

| Condition | SPWM Stage 4b (`HO2` Res.-Gated) | SPWM Stage 4a ($w_t \equiv 0$) | ANN-Rate (`C6b->F4b`, Res.-Gated) | Deep GRU (Open-Loop, $w_t=0$) | Deep GRU (Res.-Gated) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nominal Baseline** | `46/58/58` \| `54.0 ± 6.9%` (`0.0%`) / **`0.67`** / **`1.82`** (`84.7/41.1%`, `0.232`) | `50/46/50` \| `48.7 ± 2.3%` / **`0.67`** / `1.98` | `38/48/28` \| `38.0 ± 10.0%` / `0.83` / `2.52` (`26.0/9.4%`, `0.225`) | `48/54/68` \| **`56.7 ± 10.3%`** (`0.0%`) / `1.11` / `1.94` | `40/52/44` \| `45.3 ± 6.1%` / `1.17` / `2.16` (`74.7/35.7%`, `0.241`) |
| **Sensory Noise (`1.0%`)** | `52/58/68` \| **`59.3 ± 8.1%`** (**`+9.9%`**) / **`0.65`** / **`1.71`** (`80.7/37.9%`, `0.232`) | `50/58/52` \| `53.3 ± 4.2%` (`+9.6%`) / `0.68` / `1.92` | `20/48/20` \| `29.3 ± 16.2%` (`-22.8%`) / `0.80` / `2.50` (`16.0/6.1%`, `0.218`) | `36/36/58` \| `43.3 ± 12.7%` (`-23.5%`) / `1.94` / `2.36` | `36/38/32` \| `35.3 ± 3.1%` (`-22.1%`) / `1.88` / `2.35` (`84.7/36.1%`, `0.227`) |
| **Payload Extrap. (`4.80 kg`)** | `36/34/42` \| **`37.3 ± 4.2%`** (**`-30.9%`**) / **`0.69`** / **`1.88`** (`78.7/36.3%`, `0.226`) | `26/38/24` \| `29.3 ± 7.6%` (`-39.7%`) / `0.75` / `2.17` | `14/18/10` \| `14.0 ± 4.0%` (`-63.2%`) / `0.83` / `2.55` (`26.7/12.1%`, `0.220`) | `24/30/44` \| `32.7 ± 10.3%` (`-42.4%`) / `1.23` / `2.16` | `22/12/10` \| `14.7 ± 6.4%` (`-67.6%`) / `1.25` / `2.39` (`74.0/34.3%`, `0.246`) |
| **Actuator Drift (`0.80× Fric`)** | `58/56/64` \| `59.3 ± 4.2%` (`+9.9%`) / `0.66` / **`1.80`** (`81.3/37.8%`, `0.228`) | `60/50/66` \| `58.7 ± 8.1%` (**`+20.5%`**) / **`0.65`** / `1.90` | `22/36/20` \| `26.0 ± 8.7%` (`-31.6%`) / `0.79` / `2.35` (`30.0/10.7%`, `0.239`) | `50/62/72` \| **`61.3 ± 11.0%`** (`+8.2%`) / `1.10` / `1.90` | `52/50/42` \| `48.0 ± 5.3%` (`+5.9%`) / `1.17` / `2.14` (`73.3/35.8%`, `0.241`) |
| **Actuator Drift (`1.20× Fric`)** | `44/58/54` \| **`52.0 ± 7.2%`** (**`-3.7%`**) / **`0.68`** / **`1.74`** (`83.3/37.8%`, `0.230`) | `48/44/46` \| `46.0 ± 2.0%` (`-5.5%`) / `0.71` / `1.93` | `28/40/16` \| `28.0 ± 12.0%` (`-26.3%`) / `0.82` / `2.52` (`26.7/9.8%`, `0.236`) | `38/48/64` \| `50.0 ± 13.1%` (`-11.8%`) / `1.15` / `2.03` | `34/38/40` \| `37.3 ± 3.1%` (`-17.6%`) / `1.21` / `2.22` (`72.0/34.8%`, `0.241`) |

* **Pooled Multi-Condition Summary (`N=750` episodes per model across all 5 conditions):**
  * **`SPWM Stage 4b` = `52.40%` (`393/750`, Min `0.668 cm`, Term `1.790 cm`)** vs.:
    * **`Deep GRU (Open-Loop, w_t=0)` = `48.80%` (`366/750`, `+3.60 pp`, `132/105`, Exact McNemar `p = 0.0910`; Min error `-0.639 cm [-0.709, -0.569]`, Wilcoxon `p = 1.75e-62`; Term error `-0.286 cm [-0.410, -0.166]`, Wilcoxon `p = 0.00112`)**.
    * **`Deep GRU (Residual-Gated)` = `36.13%` (`271/750`, `+16.27 pp`, `197/75`, Exact McNemar `p = 8.34e-14`; Min error `-0.669 cm`, `p = 3.58e-68`; Term error `-0.462 cm`, `p = 4.99e-13`)**.
    * **`ANN-Rate (C6b->F4b, Residual-Gated)` = `27.07%` (`203/750`, `+25.33 pp`, `247/57`, Exact McNemar `p = 2.40e-29`; Min error `-0.147 cm [-0.180, -0.115]`, `p = 1.33e-16`; Term error `-0.701 cm [-0.804, -0.598]`, `p = 6.01e-33`)** *(and `+14.67 pp`, `p = 1.70e-10` vs pre-`C6b->F4b` `ANN-Rate` at `37.73%`)*.
    * **`SPWM Stage 4a` = `47.20%` (`354/750`, `+5.20 pp`, `114/75`, Exact McNemar `p = 0.00557`; Min error `-0.024 cm`, `p = 0.0387`; Term error `-0.189 cm`, `p = 7.41e-11`)**.

### 4.2 Exact McNemar & 10,000-Bootstrap Wilcoxon Paired Significance Tests
From [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json):

| Scope (`N`) | Comparison (`A vs. B`) | `A vs. B Succ%` ($\Delta$ pp, `n10/n01`) | Exact McNemar $p$ | Min Err Diff `A - B` (`95% Boot CI`, cm) | Wilcoxon Min $p$ | Term Err Diff `A - B` (`95% Boot CI`, cm) | Wilcoxon Term $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Table 2 (`150`)** | `SPWM 4b` vs `Deep GRU (Res.-Gated)` | `57.3 vs 44.0` (**`+13.3`**, `38/18`) | **`0.0105`** | **`-0.547 [-0.676, -0.424]`** | **`1.08e-14`** | **`-0.364 [-0.650, -0.105]`** | **`0.0144`** |
| **Table 2 (`150`)** | `SPWM 4b` vs `Deep GRU (Open-Loop)` | `57.3 vs 56.7` (`+0.7`, `27/26`) | `1.0` | **`-0.469 [-0.601, -0.346]`** | **`7.93e-12`** | `-0.142 [-0.439, +0.122]` | `0.7662` |
| **Table 2 (`150`)** | `SPWM 4b` vs `ANN-Rate (C6b->F4b, RG)` | `57.3 vs 24.7` (**`+32.7`**, `59/10`) | **`1.38e-09`** | **`-0.154 [-0.227, -0.083]`** | **`8.57e-05`** | **`-0.561 [-0.790, -0.328]`** | **`4.31e-06`** |
| **Table 2 (`150`)** | `SPWM 4b` vs `ANN-Rate (C6b->F4b, OL)` | `57.3 vs 25.3` (**`+32.0`**, `56/8`) | **`5.56e-10`** | **`-0.185 [-0.256, -0.114]`** | **`3.39e-07`** | **`-0.590 [-0.826, -0.350]`** | **`6.38e-06`** |
| **Table 2 (`150`)** | `SPWM 4b` vs `Continuous RSSM` | `57.3 vs 9.3` (**`+48.0`**, `76/4`) | **`2.76e-18`** | **`-0.409 [-0.519, -0.300]`** | **`3.28e-11`** | **`-0.695 [-0.936, -0.448]`** | **`2.32e-07`** |
| **Table 2 (`150`)** | `SPWM 4b` vs `SPWM 4a` | `57.3 vs 51.3` (`+6.0`, `22/13`) | `0.175` | **`-0.054 [-0.099, -0.011]`** | **`0.0277`** | **`-0.232 [-0.358, -0.106]`** | **`2.53e-04`** |
| **T4 Nom (`150`)** | `SPWM 4b` vs `GRU-OL` / `GRU-RG` / `ANN` | `-2.7` (`21/25`) / `+8.7` (`32/19`) / **`+16.0`** (`40/16`) | `0.659` / `0.0919` / **`0.00184`** | **`-0.441` / `-0.505` / `-0.161`** | **`1.68e-10` / `1.99e-12` / `6.91e-06`** | `-0.114` / **`-0.340` / `-0.699`** | `0.993` / **`0.0263` / `2.25e-07`** |
| **T4 `1%` (`150`)** | `SPWM 4b` vs `GRU-OL` / `GRU-RG` / `ANN` | **`+16.0`** (`44/20`) / **`+24.0`** (`51/15`) / **`+30.0`** (`61/16`) | **`0.00369` / `1.01e-05` / `2.42e-07`** | **`-1.297` / `-1.236` / `-0.154`** | **`1.04e-20` / `4.69e-21` / `1.61e-04`** | **`-0.655` / `-0.640` / `-0.794`** | **`1.96e-05` / `2.04e-06` / `2.12e-09`** |
| **T4 `4.80kg` (`150`)** | `SPWM 4b` vs `GRU-OL` / `GRU-RG` / `ANN` | `+4.7` (`20/13`) / **`+22.7`** (`39/5`) / **`+23.3`** (`40/5`) | `0.296` / **`1.41e-07` / `7.88e-08`** | **`-0.543` / `-0.570` / `-0.149`** | **`2.13e-15` / `1.33e-15` / `0.00117`** | **`-0.277 [-0.557, -0.024]` / `-0.508` / `-0.675`** | `0.139` / **`1.87e-04` / `4.97e-07`** |
| **T4 `0.80×` (`150`)** | `SPWM 4b` vs `GRU-OL` / `GRU-RG` / `ANN` | `-2.0` (`27/30`) / **`+11.3`** (`38/21`) / **`+33.3`** (`59/9`) | `0.791` / **`0.0363` / `3.91e-10`** | **`-0.447` / `-0.509` / `-0.131`** | **`2.67e-11` / `3.41e-13` / `3.21e-04`** | `-0.101` / **`-0.344` / `-0.556`** | `0.957` / **`0.0409` / `9.64e-06`** |
| **T4 `1.20×` (`150`)** | `SPWM 4b` vs `GRU-OL` / `GRU-RG` / `ANN` | `+2.0` (`20/17`) / **`+14.7`** (`37/15`) / **`+24.0`** (`47/11`) | `0.743` / **`0.00319` / `2.03e-06`** | **`-0.466` / `-0.524` / `-0.141`** | **`3.16e-11` / `1.40e-12` / `5.94e-04`** | **`-0.281 [-0.570, -0.015]` / `-0.479` / `-0.780`** | `0.206` / **`0.00131` / `2.10e-09`** |
| **T4 `4b vs 4a`** | `Nom` / `1%` / `4.80kg` / `0.80×` / `1.20×` | `+5.3 / +6.0 / +8.0 / +0.7 / +6.0` | `0.268 / 0.163 / 0.0884 / 1.0 / 0.200` | `-0.002 / -0.035 / -0.067 / +0.011 / -0.026` | `0.974 / 0.0391 / 0.0158 / 0.599 / 0.467` | **`-0.155 / -0.207 / -0.288`** / `-0.107` / **`-0.189`** | **`0.0154 / 0.00235 / 4.71e-06`** / `0.107` / **`0.00696`** |
| **T4 Pooled (`750`)** | `SPWM 4b` vs `GRU-OL` / `GRU-RG` / `ANN` / `4a` | `+3.60` / **`+16.27 / +25.33 / +5.20`** | `0.0910` / **`8.34e-14 / 2.40e-29 / 0.00557`** | **`-0.639 / -0.669 / -0.147 / -0.024`** | **`1.75e-62 / 3.58e-68 / 1.33e-16 / 0.0387`** | **`-0.286 / -0.462 / -0.701 / -0.189`** | **`0.00112 / 4.99e-13 / 6.01e-33 / 7.41e-11`** |

* **Transparent Parity Candor (`Deep GRU Open-Loop` vs `Residual-Gated`):** Under the identical shared `HO2` handover rule, `Deep GRU (Residual-Gated)` triggers visual handover on `72.0–84.7%` of episodes / `34.3–36.1%` of $\phi_t=1$ steps without `SPWM`'s `K_gate` / stasis / coincidence protection, regressing `-12.67 pp` across pooled `N=750` Table 4 relative to `Deep GRU (Open-Loop, w_t=0)` (`48.80% -> 36.13%`). Even against **`Deep GRU (Open-Loop, w_t=0)`** at its interference-free ceiling (`48.80%` pooled `N=750`), `SPWM Stage 4b` (`52.40%` pooled `N=750`) delivers **`+16.0 pp` higher grasp success under `1.0%` sensory noise (`59.3% vs 43.3%`, `44/20`, Exact McNemar `p = 0.00369`)**, **`+3.60 pp` higher overall `N=750` grasp rate (`132/105`, `p = 0.0910`)**, **nearly `2×` lower minimum placement error across all 750 episodes (`0.668 vs 1.307 cm`, `-0.639 cm [-0.709, -0.569]`, Wilcoxon `p = 1.75e-62`)**, **significantly lower terminal error (`1.790 vs 2.076 cm`, `-0.286 cm [-0.410, -0.166]`, Wilcoxon `p = 0.00112`)**, `1.73×` faster CPU MPPI latency (`23.5 vs 40.6 ms/step`), and `16.7×` lower `H=100` velocity MSE (`0.00523 vs 0.08716`). Conversely, `SPWM Stage 4b` actively **benefits** `+6.0 pp` in Table 2 and `+5.20 pp` (`p = 0.00557`) across pooled `N=750` Table 4 from live 3D visual loop closure (`83.3% / 40.0%`).

---

## 5. Mechanistic ALIF vs. `ANN-Rate`, Forensic Resolution, Energy (`Table 5`) & Audits

### 5.1 Mechanistic ALIF vs. `LIF` vs. `ANN-Rate (C6b -> F4b)` (`Seed 42`, `[3600, 3649]`)
From [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json):

| Variant | $\|\partial p / \partial E\|_F$ (`Mean / Med / P95`) | $\|\partial s / \partial E\|$ | Zero-Delta Frac (`1%` Noise) | $\|p_t\|_2$ (`Clean / 1%`) | $z$ Disp (`Pre -> Post`) | Mean Act | Unity PIL `Succ%` (`Nom / 1% / 4.80kg`) | Unity PIL `Min / Term` (`Nom`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM (`ALIF`, $\gamma=0.18$)** | `0.00621 / 0.00301 / 0.01615` | `0.05639` | **`99.84%`** (`0.99838`) | `8.067 / 8.062` | `0.701 -> 0.587` | **`0.1226`** | `50.0 / 64.0 / 42.0%` | **`0.63 / 1.51 cm`** |
| SPWM-LIF ($\gamma=0.00$) | `0.00758 / 0.00437 / 0.01866` | `0.06075` | `99.82%` (`0.99822`) | `8.090 / 8.082` | `0.921 -> 1.139` | `0.2120` | **`58.0`** / `58.0 / 36.0%` | `0.68 / 1.56 cm` |
| ANN-Rate (`C6b->F4b`, Continuous) | **`0.00198 / 0.00165 / 0.00460`** | `0.00008` | `1.61%` (`0.01606`) | `6.485 / 6.495` | `0.282 -> 0.289` | `0.4945` | `28.0 / 20.0 / 12.0%` | `0.83 / 1.89 cm` |

* **`ALIF` Isolates Noise & Heavy Payload:** `ALIF` (`gamma=0.18`) preserves **`99.84%`** single-step spike-memory masking under `1.0%` noise (`1.61%` for saturated `0.4945`-rate `ANN-Rate`), contracts pre-to-post-attachment latent dispersion (`0.701 -> 0.587`, whereas unadapted `LIF` expands `0.921 -> 1.139` with `0.2120` firing rate), and outperforms `LIF` by **`+6.0 pp`** under `1.0%` noise (`64.0% vs 58.0%`) and **`+6.0 pp`** under `4.80 kg` payload extrapolation (`42.0% vs 36.0%`) on Seed 42 Unity PIL. Under identical `C6b -> F4b` M1 training, `ANN-Rate (C6b -> F4b)` improves spatial min/terminal error (`0.83 / 1.89 cm` vs pre-stabilization `1.16 / 2.18 cm`), confirming that `C6b -> F4b` improves spatial kinematics on both architectures while `SPWM`'s closed-loop grasp margin stems from discrete ALIF spiking dynamics.
* **`ANN-Rate` 3×3 Tuning Audit (`Seed 42`, [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json)):** Higher-LR short-budget tuning (`lr=3e-4, wd=5e-4`, `20+30` ep) only reaches `best_phase1_val_loss_m1 = 1.0539` (`PosErr = 0.2931 rad`) and `8.0%` Unity-PIL vs `0.2648` and `40.0%` under canonical `160+240` epochs (`lr=1e-4, wd=5e-4`).

### 5.2 Table 5 — 3-Seed Standby Neuromorphic Core vs. End-to-End Closed-Loop Energy
From [energy_profiling_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/energy_profiling/energy_profiling_metrics.json), [seed_101](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_101_energy/energy_profiling_metrics.json), [seed_2024](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_2024_energy/energy_profiling_metrics.json), and `ssot_eval_metrics.json["corl_final_verification"]["energy_summary"]` *(Loihi-2 `1.5 pJ/SOP` excluding passive leak, Orin GPU `0.9 pJ/MAC`, shared `EventEncoder` `882,688` MACs = `794.4 nJ`, `7,680` MPPI rollouts/step)*:

| Architecture | Core Ops / Step | Core Energy (nJ) | Core Power @ 20 Hz | Core vs. GPU | MPPI MACs | E2E Energy (mJ) | E2E Power @ 20 Hz |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM (3 Seeds `42 / 101 / 2024`)** | **`8,150 ± 129 SOPs`** (`12.15 ± 0.19%`) | **`12.22 ± 0.19`** | **`0.244 ± 0.004 mW`** | **`4.94 ± 0.08×`** | **`1.219 G`** | **`1.0979`** | **`21.96 mW`** |
| ANN-Rate (Orin GPU) | `67,072 MACs` (`134,144` FLOPs) | `60.36` | `1.207 mW` | `1.00×` | `1.219 G` | `1.0979` | `21.96 mW` |
| Deep GRU (Orin GPU) | `299,520 MACs` (`599,040` FLOPs) | `269.57` | `5.391 mW` | `1.00×` | `1.942 G` | `1.7490` | `34.98 mW` |
| Continuous RSSM (Orin GPU) | `365,056 MACs` (`730,112` FLOPs) | `328.55` | `6.571 mW` | `1.00×` | `2.358 G` | `2.1236` | `42.47 mW` |
| Continuous ConvLSTM (Orin GPU) | `2,359,296 MACs` | `2,123.37` | `42.467 mW` | `1.00×` | `111.312 G` | `100.1833` | `2,003.67 mW` |

*(Per-seed SPWM values: Seed 42 `12.27%` / `8,229 SOPs` / `12.34 nJ` / `4.89×`; Seed 101 `12.26%` / `8,220 SOPs` / `12.33 nJ` / `4.90×`; Seed 2024 `11.93%` / `8,001 SOPs` / `12.00 nJ` / `5.03×`. Standby `4.94×` saving applies specifically during always-on sensory monitoring when MPPI rollouts are dormant; E2E step energy `1.0979 mJ` matches `ANN-Rate` while delivering `1.59×` and `1.93×` E2E reductions vs `Deep GRU` and `RSSM` from `M1`'s compact MLP.)*

### 5.3 Post-Hoc Table 2 Forensic Decomposition (`v0.14.0`, `N=150` Pooled)
Computed using [forensic_unity_pil_decomposition.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/forensic_unity_pil_decomposition.py) across `results/unity_pil/ablations/stage4b_seed*/mppi_benchmark_metrics.json`:
* **Elimination of `t_c+1` Recoil:** Mean EE error across `[t_c-3 .. t_c+7]` in `SPWM Stage 4b` transitions smoothly: `1.44 -> 1.59 -> 1.86 -> 2.22 (t_c) -> 1.88 (t_c+1) -> 1.84 -> 1.76 -> 1.72 -> 1.71 -> 1.73 -> 1.80 cm` (completely eliminating the `v0.13.0` `2.58 cm` post-attachment spike at `t_c+1`).
* **Failure-Mode Breakdown (`86/150` pass, `64/150` fail):** `0/150` never reached `<= 3 cm` (100% reach rate), `22/150` post-contact impulse divergence, `27/150` settling-window `>= 3 cm`, `2/150` terminal velocity `>= tau_vel`, and `35/150` exclusive `SO(3)` rotation-only failures (`>= 0.05 rad`). By plane: `Low 37.9% (25/66)`, `Mid 74.1% (40/54)`, `High 70.0% (21/30)`. By mass: `Light 62.7% (32/51)`, `Medium 60.8% (31/51)`, `Heavy 47.9% (23/48)`.

---

## 6. Compute Hardware, Standalone Phase 0 & Replication Runbook

* **Compute & Execution Stack:** Apple **M2** (`8` CPU cores, `8 GB` unified memory, `arm64`, **macOS 26.3.1**); Python `3.11.12`, PyTorch `2.14.0` (`MPS built: True`), NumPy `2.4.6`, SciPy `1.17.1`, Matplotlib `3.11.2`, Pandas `3.0.6`, PyYAML `6.0.3` ([pyproject.toml](file:///Users/Mattia/Desktop/Studies/Temp/pyproject.toml#L13-L28)). Training runs on **`mps`**; Unity PIL evaluation runs on **`cpu`** (`OMP_NUM_THREADS=2`).
* **Standalone Phase 0 Quality ([spwm_v0_12_4_train_representation](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/metrics_spwm_v0_12_4.json)):** Best Ep `159` `val_loss = 1.281731` (`val_pos_err = 0.07430 rad`, `val_vel_err = 0.16678 rad/s`), 50-episode grounded FK MAE `2.04 cm` (`0.043 rad`, [diagnostics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/diagnostics.json)).
* **Legacy Pre-Unity Python ODE Provenance:** Historical decoupled diagonal-inertia ODE tables (`60.7 ± 2.3%` SPWM vs `76.7 ± 5.0%` Deep GRU) remain archived in [corl_final_benchmark_summary.md](file:///Users/Mattia/Desktop/Studies/Temp/results/corl_final_benchmark_summary.md) and `ssot_eval_metrics.json["corl_final_verification"]` strictly for regression provenance and are superseded by Unity PhysX 4 PIL (`v0.14.0`).

```bash
# 0. AST anti-fallback check + offline test suite (104 unit + 1 live Unity parity test = 105 total)
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q
.venv/bin/pytest tests/test_unity_bridge_parity.py -v -s   # requires Unity 6000.5.7f1

# 1. C6b -> F4b Contact Stabilization (3 seeds from checkpoint_phase_1.pt for SPWM & ANN-Rate)
PYTHONPATH=. .venv/bin/python experiments/train_m1_contact_stabilization.py --model-type spwm --seeds 42 101 2024 --device mps
PYTHONPATH=. .venv/bin/python experiments/train_m1_contact_stabilization.py --model-type ann_rate --seeds 42 101 2024 --device mps

# 2. Open-loop SSOT (Table 1) & 3-seed Energy / ALIF vs ANN mechanism
PYTHONPATH=. .venv/bin/python scripts/eval_table1_ssot.py
PYTHONPATH=. .venv/bin/python experiments/profile_energy_sops.py
OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python scripts/diagnostics/analyze_alif_vs_ann_mechanism.py --seed 42 --device cpu
PYTHONPATH=. .venv/bin/python experiments/audit_ann_rate_tuning.py --device mps --batch-size 64

# 3. Unity PhysX 4 PIL N=25 validation selection, Tables 2-4, paired tests, forensics & PAPER_CONTEXT
OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python scripts/run_unity_pil_val_selection.py --device cpu
OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python scripts/run_unity_pil_benchmarks.py --device cpu
PYTHONPATH=. .venv/bin/python scripts/diagnostics/export_training_budget_parity.py
PYTHONPATH=. .venv/bin/python scripts/diagnostics/compute_paired_significance.py
PYTHONPATH=. .venv/bin/python scripts/diagnostics/forensic_unity_pil_decomposition.py
PYTHONPATH=. .venv/bin/python scripts/aggregate_corl_final_verification.py
PYTHONPATH=. .venv/bin/python scripts/build_paper_context.py
```

### `results/spwm_v0_12_4_train_m1/config.yaml`
> Exact hyperparameters used for the Phase 1 (train_m1) base warmup run

```yaml
project: {name:spwm_v0_12_4,seed:42}
environment: {joint_count:6,action_dim:6,height:32,width:32,dt:0.05,event_threshold:0.08}
data:
  dataset_dir: sim/ExportedTrajectories
  joint_count: 6
  action_dim: 6
  total_trajectories: 4000
  train_split: 0.8
  val_split: 0.1
  sequence_length: 105
  batch_size: 32
  standard_velocity_range: [-1.0,1.0]
  extrapolation_velocity_range: [-2.0,2.0]
  num_workers: 0
  cache_data: true
  strict_dataset: true
  pre_contact_sensory_steps: 7
  post_contact_sensory_steps: 7
  weighted_sampling: true
model:
  type: spwm
  num_keypoints: 16
  encoder_dim: 128
  encoder_conv_channels: [16,32]
  latent_dim: 128
  q_dim: 32
  p_dim: 96
  predictor_hidden_dim: 256
  ema_decay: 0.9
  decoder_ema_alpha: 0.0
  decoder_pos_alpha: 0.0
  gate_ramp_steps: 4
  max_k_gate: 0.35
  max_correction_norm: 0.5
  activity_threshold: 0.001
  stasis_sigma: 0.003
  in_channels: 4
  symplectic: true
neuron: {model:alif,threshold:1.0,beta_mem:0.8,gamma:0.18,surrogate:atan,surrogate_alpha:2.0}
memory: {num_timescales:2,timescale_dims:[128,128],betas:[0.9,0.985]}
training:
  mode: train_m1
  epochs: 240
  early_stopping_patience: 10
  batch_size: 32
  weight_decay: 0.0005
  grad_clip_norm: 0.8
  learning_rate: 0.0001
  probe_lr: 0.0002
  probe_weight_decay: 0.0001
  temporal_burn_in: 15
  representation_checkpoint: results/spwm_v0_12_4_train_representation/model.pt
  phase_horizon: 100
  tier2_frequency: 5
  tier2_trajectories: 6
  tier2_seed: 42000
  tier2_num_samples: 1024
  tier2_horizon: 10
  tier2_iterations: 3
  tier2_candidate_selection: ema
  tier2_patience: 5
  tier2_min_delta: 0.001
  metrics_storage: 5
  classic_patience: false
  ema_decay: 0.99
  mppi_noise_warmup_epochs: 10
  mppi_noise_ramp_epochs: 20
  mppi_noise_target_alpha: 0.25
  phase1_loss_threshold: 0.1
  phase2_loss_threshold: 0.095
  max_eval_generations: 3
loss:
  lambda_encoder: 1.0
  lambda_decoder: 1.0
  lambda_latent: 1.0
  lambda_sensory: 1.0
  lambda_position: 1.0
  lambda_velocity: 1.5
  lambda_kinematic: 5.0
  lambda_derivative: 1.0
  lambda_smoothness: 0.1
  lambda_critic: 0.2
  cartesian_weight: 40.0
  ee_rot_weight: 0.5
  lambda_kinematic_smooth: 0.5
  lambda_spike_balance: 0.25
  target_spike_rate: 0.12
  velocity_loss_scale: 1.0
evaluation: {rollout_horizons:[1,5,10,25,50,100]}
mppi:
  num_samples: 256
  horizon: 10
  action_dim: 6
  action_min: -1.0
  action_max: 1.0
  noise_sigma: 0.08
  shoulder_sigma_multiplier: 1.6
  elbow_sigma_multiplier: 1.4
  noise_beta: 0.9
  temperature: 0.2
  nominal_update_gamma: 0.6
  num_iterations: 3
  chunk_size: 1
  gamma_discount: 0.95
  terminal_steps: null
  w_progress: 50.0
  w_jerk: 4.0
  w_damping: 12.0
  w_rot: 100.0
  w_pos: 80.0
  w_critic: 0.0
  w_joint_accel: 15.0
  w_joint_limit: 50.0
  max_action_delta: 0.1
```

### `results/spwm_v0_12_4_train_representation/config.yaml`
> Exact hyperparameters used for the Phase 0 (train_representation) run

```yaml
project: {name:spwm_v0_12_4,seed:42}
environment: {joint_count:6,action_dim:6,height:32,width:32,dt:0.05,event_threshold:0.08}
data:
  dataset_dir: sim/ExportedTrajectories
  joint_count: 6
  action_dim: 6
  total_trajectories: 4000
  train_split: 0.8
  val_split: 0.1
  sequence_length: 105
  batch_size: 32
  standard_velocity_range: [-1.0,1.0]
  extrapolation_velocity_range: [-2.0,2.0]
  num_workers: 0
  cache_data: true
  strict_dataset: true
  pre_contact_sensory_steps: 7
  post_contact_sensory_steps: 7
  weighted_sampling: false
model:
  type: spwm
  num_keypoints: 16
  encoder_dim: 128
  encoder_conv_channels: [16,32]
  latent_dim: 128
  q_dim: 32
  p_dim: 96
  predictor_hidden_dim: 256
  ema_decay: 0.9
  decoder_ema_alpha: 0.0
  decoder_pos_alpha: 0.0
  gate_ramp_steps: 4
  max_k_gate: 0.35
  max_correction_norm: 0.5
  activity_threshold: 0.001
  stasis_sigma: 0.003
  in_channels: 4
  symplectic: true
neuron: {model:alif,threshold:1.0,beta_mem:0.8,gamma:0.18,surrogate:atan,surrogate_alpha:2.0}
memory: {num_timescales:2,timescale_dims:[128,128],betas:[0.9,0.985]}
training:
  mode: train_representation
  epochs: 160
  early_stopping_patience: 10
  batch_size: 32
  weight_decay: 0.0005
  grad_clip_norm: 0.8
  learning_rate: 0.0001
  probe_lr: 0.0002
  probe_weight_decay: 0.0001
  temporal_burn_in: 15
  representation_checkpoint: null
  phase_horizon: 100
  tier2_frequency: 5
  tier2_trajectories: 6
  tier2_seed: 42000
  tier2_num_samples: 1024
  tier2_horizon: 10
  tier2_iterations: 3
  tier2_candidate_selection: ema
  tier2_patience: 5
  tier2_min_delta: 0.001
  metrics_storage: 5
  classic_patience: false
  ema_decay: 0.99
  mppi_noise_warmup_epochs: 10
  mppi_noise_ramp_epochs: 20
  mppi_noise_target_alpha: 0.25
  max_eval_generations: 3
loss:
  lambda_encoder: 1.0
  lambda_decoder: 1.0
  lambda_latent: 1.0
  lambda_sensory: 1.0
  lambda_position: 1.0
  lambda_velocity: 1.5
  lambda_kinematic: 5.0
  lambda_derivative: 1.0
  lambda_smoothness: 0.1
  lambda_critic: 0.2
  cartesian_weight: 40.0
  ee_rot_weight: 0.5
  lambda_kinematic_smooth: 0.5
  lambda_spike_balance: 0.25
  target_spike_rate: 0.12
  velocity_loss_scale: 1.0
evaluation: {rollout_horizons:[1,5,10,25,50,100]}
mppi:
  num_samples: 256
  horizon: 10
  action_dim: 6
  action_min: -1.0
  action_max: 1.0
  noise_sigma: 0.08
  shoulder_sigma_multiplier: 1.6
  elbow_sigma_multiplier: 1.4
  noise_beta: 0.9
  temperature: 0.2
  nominal_update_gamma: 0.6
  num_iterations: 3
  chunk_size: 1
  gamma_discount: 0.95
  terminal_steps: null
  w_progress: 50.0
  w_jerk: 4.0
  w_damping: 12.0
  w_rot: 100.0
  w_pos: 80.0
  w_critic: 0.0
  w_joint_accel: 15.0
  w_joint_limit: 50.0
  max_action_delta: 0.1
```

## 2. Deduplicated 3-Seed SSOT Benchmarks & Publication-Ready LaTeX Tables

### `results/unity_pil/unity_pil_summary.json`
> Authoritative v0.14.0 3-seed Unity PhysX 4 PIL Tables 2, 3, and 4 + Oracle/BC benchmarks ([3600, 3649])

```yaml
evaluation_protocol: unity_physx4_pil
num_episodes: 50
table2:
  spwm_stage4a:
    per_seed_success_pct: [44.0,52.0,57.99999999999999]
    success_mean_pct: 51.333333333333336
    success_std_pct: 7.0237691685684895
    min_err_mean_cm: 0.6895487137635549
    min_err_std_cm: 0.04615934507772842
    term_err_mean_cm: 2.032732901573181
    term_err_std_cm: 0.3165663580394444
    accel_mean: 0.007096453849226237
    jerk_mean: 0.006834124696130553
    flips_mean: 21.713333333333335
    latency_mean_ms: 23.533675806208095
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  spwm_stage4b:
    per_seed_success_pct: [56.00000000000001,52.0,64.0]
    success_mean_pct: 57.333333333333336
    success_std_pct: 6.110100926607786
    min_err_mean_cm: 0.6351027238865694
    min_err_std_cm: 0.07106301836004801
    term_err_mean_cm: 1.8005157231291136
    term_err_std_cm: 0.4480382293245317
    accel_mean: 0.0072727883560583
    jerk_mean: 0.007219566435863575
    flips_mean: 22.853333333333335
    latency_mean_ms: 23.51010559856316
    episodes_with_w_gt_0_mean_pct: 83.33333333333333
    phi1_steps_with_w_gt_0_mean_pct: 40.0
  ann_rate_open_loop:
    per_seed_success_pct: [26.0,36.0,14.000000000000002]
    success_mean_pct: 25.333333333333332
    success_std_pct: 11.015141094572202
    min_err_mean_cm: 0.8200215794270237
    min_err_std_cm: 0.02511078484478024
    term_err_mean_cm: 2.3907231706380845
    term_err_std_cm: 0.7789008824959862
    accel_mean: 0.010004210512464244
    jerk_mean: 0.010017407190365096
    flips_mean: 25.27333333333333
    latency_mean_ms: 23.210346992891175
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  ann_rate_residual_gated:
    per_seed_success_pct: [26.0,34.0,14.000000000000002]
    success_mean_pct: 24.666666666666668
    success_std_pct: 10.066445913694333
    min_err_mean_cm: 0.7895261270801227
    min_err_std_cm: 0.04667040180815173
    term_err_mean_cm: 2.3613444395860035
    term_err_std_cm: 0.7216282028726169
    accel_mean: 0.01008954635510842
    jerk_mean: 0.010169353305051724
    flips_mean: 26.406666666666666
    latency_mean_ms: 23.176052161106853
    episodes_with_w_gt_0_mean_pct: 24.666666666666668
    phi1_steps_with_w_gt_0_mean_pct: 10.333333333333334
  rssm_open_loop:
    per_seed_success_pct: [8.0,10.0,22.0]
    success_mean_pct: 13.333333333333334
    success_std_pct: 7.571877794400365
    min_err_mean_cm: 1.0671654374400774
    min_err_std_cm: 0.056846328666795634
    term_err_mean_cm: 2.640024100343386
    term_err_std_cm: 0.11546769584878903
    accel_mean: 0.028850306992729502
    jerk_mean: 0.03975829053670168
    flips_mean: 50.1
    latency_mean_ms: 34.2463364025505
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  rssm_ungated:
    per_seed_success_pct: [0.0,0.0,0.0]
    success_mean_pct: 0.0
    success_std_pct: 0.0
    min_err_mean_cm: 1.1134846800069014
    min_err_std_cm: 0.056682417619434426
    term_err_mean_cm: 14.594580352306366
    term_err_std_cm: 1.0933729193250972
    accel_mean: 0.04018007716784874
    jerk_mean: 0.047823368621369204
    flips_mean: 46.54
    latency_mean_ms: 34.1699371719588
    episodes_with_w_gt_0_mean_pct: 100.0
    phi1_steps_with_w_gt_0_mean_pct: 100.0
  rssm_residual_gated:
    per_seed_success_pct: [4.0,4.0,20.0]
    success_mean_pct: 9.333333333333334
    success_std_pct: 9.237604307034013
    min_err_mean_cm: 1.0439788686235745
    min_err_std_cm: 0.0665017311169924
    term_err_mean_cm: 2.49577670832475
    term_err_std_cm: 0.20562568144966856
    accel_mean: 0.029157961638023453
    jerk_mean: 0.04007973194122314
    flips_mean: 49.913333333333334
    latency_mean_ms: 34.25240041214451
    episodes_with_w_gt_0_mean_pct: 61.333333333333336
    phi1_steps_with_w_gt_0_mean_pct: 17.583333333333332
  deep_gru_open_loop:
    per_seed_success_pct: [48.0,54.0,68.0]
    success_mean_pct: 56.666666666666664
    success_std_pct: 10.263202878893768
    min_err_mean_cm: 1.1044254791736603
    min_err_std_cm: 0.24582120119664436
    term_err_mean_cm: 1.9420707470178602
    term_err_std_cm: 0.3018163808795698
    accel_mean: 0.0049231024598702785
    jerk_mean: 0.004156985186273232
    flips_mean: 14.426666666666668
    latency_mean_ms: 40.63779957582336
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  deep_gru_ungated:
    per_seed_success_pct: [0.0,0.0,0.0]
    success_mean_pct: 0.0
    success_std_pct: 0.0
    min_err_mean_cm: 1.3457544750223558
    min_err_std_cm: 0.3141278491028056
    term_err_mean_cm: 5.814095781246821
    term_err_std_cm: 2.1280464361234634
    accel_mean: 0.006574217535865803
    jerk_mean: 0.0070030710869468755
    flips_mean: 17.34
    latency_mean_ms: 40.55801359324976
    episodes_with_w_gt_0_mean_pct: 100.0
    phi1_steps_with_w_gt_0_mean_pct: 100.0
  deep_gru_residual_gated:
    per_seed_success_pct: [40.0,54.0,38.0]
    success_mean_pct: 44.0
    success_std_pct: 8.717797887081348
    min_err_mean_cm: 1.1818344168861705
    min_err_std_cm: 0.2682696729412463
    term_err_mean_cm: 2.1641752660274505
    term_err_std_cm: 0.49081587763223644
    accel_mean: 0.005063842115923763
    jerk_mean: 0.0044124380700911086
    flips_mean: 15.56
    latency_mean_ms: 40.61152865227617
    episodes_with_w_gt_0_mean_pct: 74.0
    phi1_steps_with_w_gt_0_mean_pct: 37.25
table2_classical_and_bc:
  evaluation_protocol: unity_physx4_pil
  fixed_gain_pd_pil:
    model_label: fixed_pd
    episodes_evaluated: 50
    grasp_success_rate_pct: 44.0
    terminal_placement_accuracy_cm: 0.5228025454282761
    placement_accuracy_std_cm: 0.06318673120420236
    terminal_error_cm: 1.6402365517616273
    terminal_error_std_cm: 0.38023555354871114
    mean_joint_accel_rad_s2: 0.007740566609427333
    std_joint_accel_rad_s2: 0.00518597927546877
    mean_joint_jerk_rad_s3: 0.007705171625129879
    std_joint_jerk_rad_s3: 0.00736610492046469
    mean_direction_flips: 10.56
    mppi_inference_latency_ms: 5.4405428839497345
  reactive_bc_pil:
    model_label: bc
    episodes_evaluated: 50
    grasp_success_rate_pct: 0.0
    terminal_placement_accuracy_cm: 1.2966755513846875
    placement_accuracy_std_cm: 0.8407630400544
    terminal_error_cm: 7.72976104259491
    terminal_error_std_cm: 3.063370778775595
    mean_joint_accel_rad_s2: 0.0074981506355106834
    std_joint_accel_rad_s2: 0.0029493282692515483
    mean_joint_jerk_rad_s3: 0.010483454531058669
    std_joint_jerk_rad_s3: 0.0037340412805796073
    mean_direction_flips: 21.04
    mppi_inference_latency_ms: 3.374603586953462
    parameter_count: 322210
table3:
  stage1:
    per_seed_success_pct: [44.0,28.000000000000004,14.000000000000002]
    success_mean_pct: 28.666666666666668
    success_std_pct: 15.01110699893027
    min_err_mean_cm: 0.8653184039394061
    min_err_std_cm: 0.04171717842754139
    term_err_mean_cm: 2.342907746632894
    term_err_std_cm: 0.49960853277543377
    accel_mean: 0.010582341539363068
    jerk_mean: 0.010686781539892156
    flips_mean: 29.106666666666666
    latency_mean_ms: 22.69589724687653
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  stage2:
    per_seed_success_pct: [40.0,38.0,16.0]
    success_mean_pct: 31.333333333333332
    success_std_pct: 13.316656236958787
    min_err_mean_cm: 0.9184643405675889
    min_err_std_cm: 0.11844896078003685
    term_err_mean_cm: 2.289671030243238
    term_err_std_cm: 0.5879028873853726
    accel_mean: 0.0102164674239854
    jerk_mean: 0.009320743122758964
    flips_mean: 27.486666666666668
    latency_mean_ms: 23.252853426017452
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  stage3a:
    per_seed_success_pct: [48.0,28.000000000000004,48.0]
    success_mean_pct: 41.333333333333336
    success_std_pct: 11.547005383792513
    min_err_mean_cm: 0.7296268329521021
    min_err_std_cm: 0.06892423654412018
    term_err_mean_cm: 2.4481416675448417
    term_err_std_cm: 0.38212677573452997
    accel_mean: 0.006935538950686653
    jerk_mean: 0.006587822928559035
    flips_mean: 21.673333333333332
    latency_mean_ms: 23.31824725003254
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  stage3b:
    per_seed_success_pct: [36.0,38.0,44.0]
    success_mean_pct: 39.333333333333336
    success_std_pct: 4.163331998932266
    min_err_mean_cm: 0.7337745698789755
    min_err_std_cm: 0.05303757215831484
    term_err_mean_cm: 2.4049550811449687
    term_err_std_cm: 0.48058377719174533
    accel_mean: 0.006882172312277058
    jerk_mean: 0.006499065727305908
    flips_mean: 22.153333333333336
    latency_mean_ms: 23.3285693044716
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  stage4a:
    per_seed_success_pct: [44.0,52.0,57.99999999999999]
    success_mean_pct: 51.333333333333336
    success_std_pct: 7.0237691685684895
    min_err_mean_cm: 0.6895487137635549
    min_err_std_cm: 0.04615934507772842
    term_err_mean_cm: 2.032732901573181
    term_err_std_cm: 0.3165663580394444
    accel_mean: 0.007096453849226237
    jerk_mean: 0.006834124696130553
    flips_mean: 21.713333333333335
    latency_mean_ms: 23.533675806208095
    episodes_with_w_gt_0_mean_pct: 0.0
    phi1_steps_with_w_gt_0_mean_pct: 0.0
  stage4b:
    per_seed_success_pct: [56.00000000000001,52.0,64.0]
    success_mean_pct: 57.333333333333336
    success_std_pct: 6.110100926607786
    min_err_mean_cm: 0.6351027238865694
    min_err_std_cm: 0.07106301836004801
    term_err_mean_cm: 1.8005157231291136
    term_err_std_cm: 0.4480382293245317
    accel_mean: 0.0072727883560583
    jerk_mean: 0.007219566435863575
    flips_mean: 22.853333333333335
    latency_mean_ms: 23.51010559856316
    episodes_with_w_gt_0_mean_pct: 83.33333333333333
    phi1_steps_with_w_gt_0_mean_pct: 40.0
table4:
  spwm_stage4b:
    Nominal Baseline:
      per_seed_success_pct: [46.0,57.99999999999999,57.99999999999999]
      success_mean_pct: 54.0
      success_std_pct: 6.928203230275505
      min_err_mean_cm: 0.6688001002868017
      term_err_mean_cm: 1.8223497412602108
      episodes_with_handover_mean_pct: 84.66666666666667
      phi1_steps_with_handover_mean_pct: 41.083333333333336
      mean_nonzero_handover_w: 0.23214366303347958
    Sensory Noise Injection (1.0%):
      per_seed_success_pct: [52.0,57.99999999999999,68.0]
      success_mean_pct: 59.333333333333336
      success_std_pct: 8.082903768654761
      min_err_mean_cm: 0.6469910417745511
      term_err_mean_cm: 1.7095505201816559
      episodes_with_handover_mean_pct: 80.66666666666667
      phi1_steps_with_handover_mean_pct: 37.916666666666664
      mean_nonzero_handover_w: 0.23239444470565584
    Payload Extrapolation (4.80 kg):
      per_seed_success_pct: [36.0,34.0,42.0]
      success_mean_pct: 37.333333333333336
      success_std_pct: 4.163331998932266
      min_err_mean_cm: 0.685034571836392
      term_err_mean_cm: 1.8784013746182124
      episodes_with_handover_mean_pct: 78.66666666666667
      phi1_steps_with_handover_mean_pct: 36.25
      mean_nonzero_handover_w: 0.22624929091405357
    Actuator Drift (0.80x Friction):
      per_seed_success_pct: [57.99999999999999,56.00000000000001,64.0]
      success_mean_pct: 59.333333333333336
      success_std_pct: 4.163331998932264
      min_err_mean_cm: 0.6582395421961943
      term_err_mean_cm: 1.796218809088071
      episodes_with_handover_mean_pct: 81.33333333333333
      phi1_steps_with_handover_mean_pct: 37.833333333333336
      mean_nonzero_handover_w: 0.22843255434669263
    Actuator Drift (1.20x Friction):
      per_seed_success_pct: [44.0,57.99999999999999,54.0]
      success_mean_pct: 52.0
      success_std_pct: 7.211102550927976
      min_err_mean_cm: 0.682768868903319
      term_err_mean_cm: 1.7442008074124653
      episodes_with_handover_mean_pct: 83.33333333333333
      phi1_steps_with_handover_mean_pct: 37.833333333333336
      mean_nonzero_handover_w: 0.23035122083255452
  spwm_stage4a:
    Nominal Baseline:
      per_seed_success_pct: [50.0,46.0,50.0]
      success_mean_pct: 48.666666666666664
      success_std_pct: 2.309401076758503
      min_err_mean_cm: 0.670973141292731
      term_err_mean_cm: 1.9778468128045399
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
    Sensory Noise Injection (1.0%):
      per_seed_success_pct: [50.0,57.99999999999999,52.0]
      success_mean_pct: 53.333333333333336
      success_std_pct: 4.163331998932262
      min_err_mean_cm: 0.6824695933858553
      term_err_mean_cm: 1.9170286758740742
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
    Payload Extrapolation (4.80 kg):
      per_seed_success_pct: [26.0,38.0,24.0]
      success_mean_pct: 29.333333333333332
      success_std_pct: 7.571877794400365
      min_err_mean_cm: 0.7516748813291391
      term_err_mean_cm: 2.1659941053390503
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
    Actuator Drift (0.80x Friction):
      per_seed_success_pct: [60.0,50.0,66.0]
      success_mean_pct: 58.666666666666664
      success_std_pct: 8.082903768654761
      min_err_mean_cm: 0.6469046146670977
      term_err_mean_cm: 1.9031913286447522
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
    Actuator Drift (1.20x Friction):
      per_seed_success_pct: [48.0,44.0,46.0]
      success_mean_pct: 46.0
      success_std_pct: 2.0
      min_err_mean_cm: 0.7090835379312436
      term_err_mean_cm: 1.9329436404009661
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
  ann_rate:
    Nominal Baseline:
      per_seed_success_pct: [38.0,48.0,28.000000000000004]
      success_mean_pct: 38.0
      success_std_pct: 9.999999999999998
      min_err_mean_cm: 0.829606948941946
      term_err_mean_cm: 2.521275045077006
      episodes_with_handover_mean_pct: 26.0
      phi1_steps_with_handover_mean_pct: 9.416666666666666
      mean_nonzero_handover_w: 0.22538781631885008
    Sensory Noise Injection (1.0%):
      per_seed_success_pct: [20.0,48.0,20.0]
      success_mean_pct: 29.333333333333332
      success_std_pct: 16.165807537309522
      min_err_mean_cm: 0.8008200326065222
      term_err_mean_cm: 2.503395191431046
      episodes_with_handover_mean_pct: 16.0
      phi1_steps_with_handover_mean_pct: 6.083333333333333
      mean_nonzero_handover_w: 0.2176712318411607
    Payload Extrapolation (4.80 kg):
      per_seed_success_pct: [14.000000000000002,18.0,10.0]
      success_mean_pct: 14.0
      success_std_pct: 4.0
      min_err_mean_cm: 0.8337920159101486
      term_err_mean_cm: 2.55348394036293
      episodes_with_handover_mean_pct: 26.666666666666668
      phi1_steps_with_handover_mean_pct: 12.083333333333334
      mean_nonzero_handover_w: 0.2195064051918716
    Actuator Drift (0.80x Friction):
      per_seed_success_pct: [22.0,36.0,20.0]
      success_mean_pct: 26.0
      success_std_pct: 8.717797887081348
      min_err_mean_cm: 0.7892685602108638
      term_err_mean_cm: 2.3526856576402984
      episodes_with_handover_mean_pct: 30.0
      phi1_steps_with_handover_mean_pct: 10.666666666666666
      mean_nonzero_handover_w: 0.239287752644071
    Actuator Drift (1.20x Friction):
      per_seed_success_pct: [28.000000000000004,40.0,16.0]
      success_mean_pct: 28.0
      success_std_pct: 12.0
      min_err_mean_cm: 0.8240972837309043
      term_err_mean_cm: 2.524257813890775
      episodes_with_handover_mean_pct: 26.666666666666668
      phi1_steps_with_handover_mean_pct: 9.833333333333334
      mean_nonzero_handover_w: 0.23614935850996296
  deep_gru:
    Nominal Baseline:
      per_seed_success_pct: [40.0,52.0,44.0]
      success_mean_pct: 45.333333333333336
      success_std_pct: 6.110100926607787
      min_err_mean_cm: 1.1739364402741195
      term_err_mean_cm: 2.1624096180995305
      episodes_with_handover_mean_pct: 74.66666666666667
      phi1_steps_with_handover_mean_pct: 35.666666666666664
      mean_nonzero_handover_w: 0.24091081200671496
    Sensory Noise Injection (1.0%):
      per_seed_success_pct: [36.0,38.0,32.0]
      success_mean_pct: 35.333333333333336
      success_std_pct: 3.055050463303893
      min_err_mean_cm: 1.8833886047204338
      term_err_mean_cm: 2.3499322839577994
      episodes_with_handover_mean_pct: 84.66666666666667
      phi1_steps_with_handover_mean_pct: 36.083333333333336
      mean_nonzero_handover_w: 0.22723560812326196
    Payload Extrapolation (4.80 kg):
      per_seed_success_pct: [22.0,12.0,10.0]
      success_mean_pct: 14.666666666666666
      success_std_pct: 6.429100507328636
      min_err_mean_cm: 1.2548897235592207
      term_err_mean_cm: 2.386230557362239
      episodes_with_handover_mean_pct: 74.0
      phi1_steps_with_handover_mean_pct: 34.25
      mean_nonzero_handover_w: 0.2464057584146658
    Actuator Drift (0.80x Friction):
      per_seed_success_pct: [52.0,50.0,42.0]
      success_mean_pct: 48.0
      success_std_pct: 5.291502622129181
      min_err_mean_cm: 1.1672246251503626
      term_err_mean_cm: 2.1399202503760657
      episodes_with_handover_mean_pct: 73.33333333333333
      phi1_steps_with_handover_mean_pct: 35.75
      mean_nonzero_handover_w: 0.2405302485329768
    Actuator Drift (1.20x Friction):
      per_seed_success_pct: [34.0,38.0,40.0]
      success_mean_pct: 37.333333333333336
      success_std_pct: 3.055050463303893
      min_err_mean_cm: 1.206550747603178
      term_err_mean_cm: 2.2230766961971917
      episodes_with_handover_mean_pct: 72.0
      phi1_steps_with_handover_mean_pct: 34.833333333333336
      mean_nonzero_handover_w: 0.2413275172568695
  deep_gru_open_loop:
    Nominal Baseline:
      per_seed_success_pct: [48.0,54.0,68.0]
      success_mean_pct: 56.666666666666664
      success_std_pct: 10.263202878893768
      min_err_mean_cm: 1.1096265066663424
      term_err_mean_cm: 1.9364264182249709
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
    Sensory Noise Injection (1.0%):
      per_seed_success_pct: [36.0,36.0,57.99999999999999]
      success_mean_pct: 43.333333333333336
      success_std_pct: 12.701705922171763
      min_err_mean_cm: 1.9439517110089461
      term_err_mean_cm: 2.3649545084436734
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
    Payload Extrapolation (4.80 kg):
      per_seed_success_pct: [24.0,30.0,44.0]
      success_mean_pct: 32.666666666666664
      success_std_pct: 10.263202878893768
      min_err_mean_cm: 1.2282817445198695
      term_err_mean_cm: 2.1555695380767186
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
    Actuator Drift (0.80x Friction):
      per_seed_success_pct: [50.0,62.0,72.0]
      success_mean_pct: 61.333333333333336
      success_std_pct: 11.015141094572202
      min_err_mean_cm: 1.1049833955367407
      term_err_mean_cm: 1.896926089823246
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
    Actuator Drift (1.20x Friction):
      per_seed_success_pct: [38.0,48.0,64.0]
      success_mean_pct: 50.0
      success_std_pct: 13.114877048604
      min_err_mean_cm: 1.1484926308194796
      term_err_mean_cm: 2.0250119084119795
      episodes_with_handover_mean_pct: 0.0
      phi1_steps_with_handover_mean_pct: 0.0
      mean_nonzero_handover_w: 0.0
```

### `results/unity_pil/val_checkpoint_selection.json`
> Equalized N=25 Unity PhysX 4 validation-split ([3200, 3224]) selection across all 42 candidate checkpoints

```yaml
evaluation_protocol: unity_physx4_pil
selection_rule: max(grasp_success_rate_pct), tie-break min(terminal_error_cm), min(terminal_placement_accuracy_cm)
selected_checkpoints:
  spwm:
    42:
      selected_tag: model
      checkpoint_path: results/spwm_v0_12_4_train_m1/model.pt
      config_path: results/spwm_v0_12_4_train_m1/config.yaml
      val_success_rate_pct: 76.0
      val_terminal_error_cm: 1.370554854273796
      val_min_error_cm: 0.6103958088159561
      val_phi1_w_gt_0_pct: 44.0
      candidates (5 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |checkpoint_phase_1|36.0|1.636893688440323|0.796388595700264|
        |checkpoint_phase_2|48.0|1.678922140598297|0.6618720328807831|
        |checkpoint_phase_3|44.0|1.7324100613594056|0.5561340016126632|
        |checkpoint_phase_4|60.0|1.3501073133945465|0.574945325255394|
        |model|76.0|1.370554854273796|0.6103958088159561|
    101:
      selected_tag: checkpoint_phase_4
      checkpoint_path: results/multiseed/seed_101_m1/checkpoint_phase_4.pt
      config_path: results/multiseed/seed_101_m1/config.yaml
      val_success_rate_pct: 80.0
      val_terminal_error_cm: 1.9715347015857696
      val_min_error_cm: 0.6361546051502228
      val_phi1_w_gt_0_pct: 27.5
      candidates (5 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |checkpoint_phase_1|40.0|1.8764295929670334|0.6689303183555603|
        |checkpoint_phase_2|68.0|2.25214320898056|0.5472699111700058|
        |checkpoint_phase_3|68.0|1.9871768236160279|0.5071737843751908|
        |checkpoint_phase_4|80.0|1.9715347015857696|0.6361546051502228|
        |model|64.0|1.8367919397354127|0.529242753982544|
    2024:
      selected_tag: model
      checkpoint_path: results/multiseed/seed_2024_m1/model.pt
      config_path: results/multiseed/seed_2024_m1/config.yaml
      val_success_rate_pct: 76.0
      val_terminal_error_cm: 1.6311577153205872
      val_min_error_cm: 0.5906900641322136
      val_phi1_w_gt_0_pct: 38.5
      candidates (5 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |checkpoint_phase_1|36.0|2.1933479219675065|0.7753506886959076|
        |checkpoint_phase_2|28.000000000000004|1.8493028044700623|0.6221257668733596|
        |checkpoint_phase_3|24.0|2.170788812637329|0.6147914332151413|
        |checkpoint_phase_4|68.0|1.7721297359466552|0.5838812117278576|
        |model|76.0|1.6311577153205872|0.5906900641322136|
  ann_rate:
    42:
      selected_tag: checkpoint_phase_4
      checkpoint_path: results/ann_ablation/seed_42_m1/checkpoint_phase_4.pt
      config_path: results/ann_ablation/seed_42_m1/config.yaml
      val_success_rate_pct: 44.0
      val_terminal_error_cm: 1.7014290058612824
      val_min_error_cm: 0.7296215236186981
      val_phi1_w_gt_0_pct: 12.0
      candidates (5 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |checkpoint_phase_1|20.0|2.563048577308655|0.7751510775089264|
        |checkpoint_phase_2|24.0|1.534477732181549|0.6349538844823838|
        |checkpoint_phase_3|12.0|1.7802090311050416|0.6855241388082505|
        |checkpoint_phase_4|44.0|1.7014290058612824|0.7296215236186981|
        |model|40.0|1.4648279321193696|0.6956512141227722|
    101:
      selected_tag: checkpoint_phase_4
      checkpoint_path: results/ann_ablation/seed_101_m1/checkpoint_phase_4.pt
      config_path: results/ann_ablation/seed_101_m1/config.yaml
      val_success_rate_pct: 48.0
      val_terminal_error_cm: 2.414656572341919
      val_min_error_cm: 0.8217996895313263
      val_phi1_w_gt_0_pct: 4.5
      candidates (5 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |checkpoint_phase_1|12.0|4.457773790359497|1.3586495351791381|
        |checkpoint_phase_2|8.0|2.0753995048999787|0.6791782355308533|
        |checkpoint_phase_3|16.0|2.1568771743774415|0.6871563172340394|
        |checkpoint_phase_4|48.0|2.414656572341919|0.8217996895313263|
        |model|40.0|2.4239149951934813|0.7803799661993981|
    2024:
      selected_tag: checkpoint_phase_3
      checkpoint_path: results/ann_ablation/seed_2024_m1/checkpoint_phase_3.pt
      config_path: results/ann_ablation/seed_2024_m1/config.yaml
      val_success_rate_pct: 40.0
      val_terminal_error_cm: 2.8137894248962403
      val_min_error_cm: 0.6017598727345467
      val_phi1_w_gt_0_pct: 14.0
      candidates (5 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |checkpoint_phase_1|24.0|2.43241719186306|1.1179970198869704|
        |checkpoint_phase_2|32.0|2.4587940514087676|0.6266391599178314|
        |checkpoint_phase_3|40.0|2.8137894248962403|0.6017598727345467|
        |checkpoint_phase_4|4.0|4.416907119750976|0.6724803596735001|
        |model|8.0|3.9342827701568606|0.6480311015248299|
  rssm:
    42:
      selected_tag: model
      checkpoint_path: results/baselines/continuous_rssm/model.pt
      config_path: results/spwm_v0_12_4_train_m1/config.yaml
      val_success_rate_pct: 16.0
      val_terminal_error_cm: 2.499387059211731
      val_min_error_cm: 0.8500237756967545
      val_phi1_w_gt_0_pct: 17.0
      candidates (2 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |model_pre_dagger_60ep|0.0|2.338523235321045|0.8903691053390503|
        |model|16.0|2.499387059211731|0.8500237756967545|
    101:
      selected_tag: model_pre_dagger_60ep
      checkpoint_path: results/multiseed_rssm/seed_101/continuous_rssm/model_pre_dagger_60ep.pt
      config_path: results/spwm_v0_12_4_train_m1/config.yaml
      val_success_rate_pct: 24.0
      val_terminal_error_cm: 2.458615221977234
      val_min_error_cm: 0.9017466813325882
      val_phi1_w_gt_0_pct: 18.0
      candidates (2 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |model_pre_dagger_60ep|24.0|2.458615221977234|0.9017466813325882|
        |model|8.0|2.801842725276947|1.0356375283002854|
    2024:
      selected_tag: model
      checkpoint_path: results/multiseed_rssm/seed_2024/continuous_rssm/model.pt
      config_path: results/spwm_v0_12_4_train_m1/config.yaml
      val_success_rate_pct: 20.0
      val_terminal_error_cm: 2.562786593437195
      val_min_error_cm: 0.9716074657440186
      val_phi1_w_gt_0_pct: 22.0
      candidates (2 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |model_pre_dagger_60ep|12.0|2.3045928978919985|0.8036704939603806|
        |model|20.0|2.562786593437195|0.9716074657440186|
  deep_gru:
    42:
      selected_tag: model
      checkpoint_path: results/baselines/deep_gru/model.pt
      config_path: results/spwm_v0_12_4_train_m1/config.yaml
      val_success_rate_pct: 56.00000000000001
      val_terminal_error_cm: 1.4844352453947067
      val_min_error_cm: 0.8007315903902054
      val_phi1_w_gt_0_pct: 23.0
      candidates (2 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |model_pre_dagger_60ep|0.0|5.030686535835266|1.532418007850647|
        |model|56.00000000000001|1.4844352453947067|0.8007315903902054|
    101:
      selected_tag: model
      checkpoint_path: results/multiseed_rssm/seed_101/deep_gru/model.pt
      config_path: results/spwm_v0_12_4_train_m1/config.yaml
      val_success_rate_pct: 44.0
      val_terminal_error_cm: 2.7062574863433837
      val_min_error_cm: 1.3759532713890075
      val_phi1_w_gt_0_pct: 37.5
      candidates (2 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |model_pre_equalized_18ep|0.0|24.948305320739745|14.639450969696044|
        |model|44.0|2.7062574863433837|1.3759532713890075|
    2024:
      selected_tag: model
      checkpoint_path: results/multiseed_rssm/seed_2024/deep_gru/model.pt
      config_path: results/spwm_v0_12_4_train_m1/config.yaml
      val_success_rate_pct: 36.0
      val_terminal_error_cm: 2.1805594468116762
      val_min_error_cm: 1.1132242166996003
      val_phi1_w_gt_0_pct: 48.5
      candidates (2 rows):
        |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
        |---|---|---|---|
        |model_pre_equalized_18ep|0.0|13.738450555801391|9.909521837234497|
        |model|36.0|2.1805594468116762|1.1132242166996003|
all_candidates (42 rows):
  |model_type|seed|tag|checkpoint_path|config_path|overall_metrics|handover_telemetry|metrics_path|
  |---|---|---|---|---|---|---|---|
  |spwm|42|checkpoint_phase_1|results/spwm_v0_12_4_train_m1/checkpoint_phase_1.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:36.0,terminal_placement_accuracy_cm:0.796388595700264,placement_accuracy_std_cm:0.3938806977241156,terminal_error_cm:1.636893688440323,terminal_error_std_cm:0.9128935162271177,mppi_inference_latency_ms:23.568922354540586,mean_joint_accel_rad_s2:0.008648766484111548,mean_joint_jerk_rad_s3:0.008009146209806204,mean_direction_flips:22.16}|{episodes_evaluated:25,triggered_episodes:20,episodes_with_w_gt_0_pct:80.0,total_phi1_steps:200,triggered_phi1_steps:67,phi1_steps_with_w_gt_0_pct:33.5,mean_nonzero_w:0.2514284482007342}|results/unity_pil/val_selection/spwm_seed42_checkpoint_phase_1/mppi_benchmark_metrics.json|
  |spwm|42|checkpoint_phase_2|results/spwm_v0_12_4_train_m1/checkpoint_phase_2.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:48.0,terminal_placement_accuracy_cm:0.6618720328807831,placement_accuracy_std_cm:0.5272698018827682,terminal_error_cm:1.678922140598297,terminal_error_std_cm:0.8978773363691888,mppi_inference_latency_ms:22.886865378445947,mean_joint_accel_rad_s2:0.012869611755013466,mean_joint_jerk_rad_s3:0.014162188246846199,mean_direction_flips:35.36}|{episodes_evaluated:25,triggered_episodes:22,episodes_with_w_gt_0_pct:88.0,total_phi1_steps:200,triggered_phi1_steps:85,phi1_steps_with_w_gt_0_pct:42.5,mean_nonzero_w:0.25621760593742887}|results/unity_pil/val_selection/spwm_seed42_checkpoint_phase_2/mppi_benchmark_metrics.json|
  |spwm|42|checkpoint_phase_3|results/spwm_v0_12_4_train_m1/checkpoint_phase_3.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:44.0,terminal_placement_accuracy_cm:0.5561340016126632,placement_accuracy_std_cm:0.42976993098840066,terminal_error_cm:1.7324100613594056,terminal_error_std_cm:1.0455357297284662,mppi_inference_latency_ms:22.967117664272436,mean_joint_accel_rad_s2:0.013755614385008812,mean_joint_jerk_rad_s3:0.0152613190934062,mean_direction_flips:37.92}|{episodes_evaluated:25,triggered_episodes:21,episodes_with_w_gt_0_pct:84.0,total_phi1_steps:200,triggered_phi1_steps:66,phi1_steps_with_w_gt_0_pct:33.0,mean_nonzero_w:0.237442845080322}|results/unity_pil/val_selection/spwm_seed42_checkpoint_phase_3/mppi_benchmark_metrics.json|
  |spwm|42|checkpoint_phase_4|results/spwm_v0_12_4_train_m1/checkpoint_phase_4.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:60.0,terminal_placement_accuracy_cm:0.574945325255394,placement_accuracy_std_cm:0.32185675235609673,terminal_error_cm:1.3501073133945465,terminal_error_std_cm:0.7892256969912839,mppi_inference_latency_ms:23.110279760746195,mean_joint_accel_rad_s2:0.009221818838268519,mean_joint_jerk_rad_s3:0.009855092111974955,mean_direction_flips:27.72}|{episodes_evaluated:25,triggered_episodes:22,episodes_with_w_gt_0_pct:88.0,total_phi1_steps:200,triggered_phi1_steps:72,phi1_steps_with_w_gt_0_pct:36.0,mean_nonzero_w:0.24998552941140673}|results/unity_pil/val_selection/spwm_seed42_checkpoint_phase_4/mppi_benchmark_metrics.json|
  |spwm|42|model|results/spwm_v0_12_4_train_m1/model.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:76.0,terminal_placement_accuracy_cm:0.6103958088159561,placement_accuracy_std_cm:0.3807319099108194,terminal_error_cm:1.370554854273796,terminal_error_std_cm:0.7614686007617567,mppi_inference_latency_ms:23.129242558737083,mean_joint_accel_rad_s2:0.009199351593852044,mean_joint_jerk_rad_s3:0.009974855035543441,mean_direction_flips:28.68}|{episodes_evaluated:25,triggered_episodes:23,episodes_with_w_gt_0_pct:92.0,total_phi1_steps:200,triggered_phi1_steps:88,phi1_steps_with_w_gt_0_pct:44.0,mean_nonzero_w:0.25681818181818183}|results/unity_pil/val_selection/spwm_seed42_model/mppi_benchmark_metrics.json|
  |spwm|101|checkpoint_phase_1|results/multiseed/seed_101_m1/checkpoint_phase_1.pt|results/multiseed/seed_101_m1/config.yaml|{grasp_success_rate_pct:40.0,terminal_placement_accuracy_cm:0.6689303183555603,placement_accuracy_std_cm:0.5362674137662704,terminal_error_cm:1.8764295929670334,terminal_error_std_cm:1.1825058877441992,mppi_inference_latency_ms:23.134328480632742,mean_joint_accel_rad_s2:0.012925858162343502,mean_joint_jerk_rad_s3:0.012701757252216339,mean_direction_flips:33.52}|{episodes_evaluated:25,triggered_episodes:16,episodes_with_w_gt_0_pct:64.0,total_phi1_steps:200,triggered_phi1_steps:57,phi1_steps_with_w_gt_0_pct:28.5,mean_nonzero_w:0.21986658679214038}|results/unity_pil/val_selection/spwm_seed101_checkpoint_phase_1/mppi_benchmark_metrics.json|
  |spwm|101|checkpoint_phase_2|results/multiseed/seed_101_m1/checkpoint_phase_2.pt|results/multiseed/seed_101_m1/config.yaml|{grasp_success_rate_pct:68.0,terminal_placement_accuracy_cm:0.5472699111700058,placement_accuracy_std_cm:0.30426585312263343,terminal_error_cm:2.25214320898056,terminal_error_std_cm:0.9002455566241724,mppi_inference_latency_ms:23.187840858844783,mean_joint_accel_rad_s2:0.012970764115452766,mean_joint_jerk_rad_s3:0.013482730686664581,mean_direction_flips:33.24}|{episodes_evaluated:25,triggered_episodes:23,episodes_with_w_gt_0_pct:92.0,total_phi1_steps:200,triggered_phi1_steps:81,phi1_steps_with_w_gt_0_pct:40.5,mean_nonzero_w:0.2387094573158856}|results/unity_pil/val_selection/spwm_seed101_checkpoint_phase_2/mppi_benchmark_metrics.json|
  |spwm|101|checkpoint_phase_3|results/multiseed/seed_101_m1/checkpoint_phase_3.pt|results/multiseed/seed_101_m1/config.yaml|{grasp_success_rate_pct:68.0,terminal_placement_accuracy_cm:0.5071737843751908,placement_accuracy_std_cm:0.3456890510208733,terminal_error_cm:1.9871768236160279,terminal_error_std_cm:0.8432103823879081,mppi_inference_latency_ms:23.085481757982567,mean_joint_accel_rad_s2:0.012727591674774885,mean_joint_jerk_rad_s3:0.013180728182196616,mean_direction_flips:34.16}|{episodes_evaluated:25,triggered_episodes:22,episodes_with_w_gt_0_pct:88.0,total_phi1_steps:200,triggered_phi1_steps:72,phi1_steps_with_w_gt_0_pct:36.0,mean_nonzero_w:0.23414378538727762}|results/unity_pil/val_selection/spwm_seed101_checkpoint_phase_3/mppi_benchmark_metrics.json|
  |spwm|101|checkpoint_phase_4|results/multiseed/seed_101_m1/checkpoint_phase_4.pt|results/multiseed/seed_101_m1/config.yaml|{grasp_success_rate_pct:80.0,terminal_placement_accuracy_cm:0.6361546051502228,placement_accuracy_std_cm:0.3980762596715628,terminal_error_cm:1.9715347015857696,terminal_error_std_cm:0.7491488902241947,mppi_inference_latency_ms:23.098328161524265,mean_joint_accel_rad_s2:0.007249718885868788,mean_joint_jerk_rad_s3:0.007406647149473429,mean_direction_flips:23.08}|{episodes_evaluated:25,triggered_episodes:18,episodes_with_w_gt_0_pct:72.0,total_phi1_steps:200,triggered_phi1_steps:55,phi1_steps_with_w_gt_0_pct:27.5,mean_nonzero_w:0.19790883350681948}|results/unity_pil/val_selection/spwm_seed101_checkpoint_phase_4/mppi_benchmark_metrics.json|
  |spwm|101|model|results/multiseed/seed_101_m1/model.pt|results/multiseed/seed_101_m1/config.yaml|{grasp_success_rate_pct:64.0,terminal_placement_accuracy_cm:0.529242753982544,placement_accuracy_std_cm:0.35233917555583594,terminal_error_cm:1.8367919397354127,terminal_error_std_cm:0.82463171613029,mppi_inference_latency_ms:23.250850740146625,mean_joint_accel_rad_s2:0.007375401165336371,mean_joint_jerk_rad_s3:0.007606015466153622,mean_direction_flips:23.64}|{episodes_evaluated:25,triggered_episodes:14,episodes_with_w_gt_0_pct:56.0,total_phi1_steps:200,triggered_phi1_steps:53,phi1_steps_with_w_gt_0_pct:26.5,mean_nonzero_w:0.20911565514587652}|results/unity_pil/val_selection/spwm_seed101_model/mppi_benchmark_metrics.json|
  |spwm|2024|checkpoint_phase_1|results/multiseed/seed_2024_m1/checkpoint_phase_1.pt|results/multiseed/seed_2024_m1/config.yaml|{grasp_success_rate_pct:36.0,terminal_placement_accuracy_cm:0.7753506886959076,placement_accuracy_std_cm:0.5712176414137704,terminal_error_cm:2.1933479219675065,terminal_error_std_cm:1.5051918049521082,mppi_inference_latency_ms:23.15756694549831,mean_joint_accel_rad_s2:0.010800167135894299,mean_joint_jerk_rad_s3:0.009475092124193906,mean_direction_flips:26.76}|{episodes_evaluated:25,triggered_episodes:23,episodes_with_w_gt_0_pct:92.0,total_phi1_steps:200,triggered_phi1_steps:54,phi1_steps_with_w_gt_0_pct:27.0,mean_nonzero_w:0.2538190800361532}|results/unity_pil/val_selection/spwm_seed2024_checkpoint_phase_1/mppi_benchmark_metrics.json|
  |spwm|2024|checkpoint_phase_2|results/multiseed/seed_2024_m1/checkpoint_phase_2.pt|results/multiseed/seed_2024_m1/config.yaml|{grasp_success_rate_pct:28.000000000000004,terminal_placement_accuracy_cm:0.6221257668733596,placement_accuracy_std_cm:0.3860178574586343,terminal_error_cm:1.8493028044700623,terminal_error_std_cm:0.7509152098228856,mppi_inference_latency_ms:23.06223458312219,mean_joint_accel_rad_s2:0.011542975772172212,mean_joint_jerk_rad_s3:0.011511235851794482,mean_direction_flips:29.8}|{episodes_evaluated:25,triggered_episodes:24,episodes_with_w_gt_0_pct:96.0,total_phi1_steps:200,triggered_phi1_steps:120,phi1_steps_with_w_gt_0_pct:60.0,mean_nonzero_w:0.2599933182696501}|results/unity_pil/val_selection/spwm_seed2024_checkpoint_phase_2/mppi_benchmark_metrics.json|
  |spwm|2024|checkpoint_phase_3|results/multiseed/seed_2024_m1/checkpoint_phase_3.pt|results/multiseed/seed_2024_m1/config.yaml|{grasp_success_rate_pct:24.0,terminal_placement_accuracy_cm:0.6147914332151413,placement_accuracy_std_cm:0.42603674692286475,terminal_error_cm:2.170788812637329,terminal_error_std_cm:1.0773862251974784,mppi_inference_latency_ms:23.189081555507265,mean_joint_accel_rad_s2:0.012047611251473427,mean_joint_jerk_rad_s3:0.012278889752924443,mean_direction_flips:32.36}|{episodes_evaluated:25,triggered_episodes:22,episodes_with_w_gt_0_pct:88.0,total_phi1_steps:200,triggered_phi1_steps:99,phi1_steps_with_w_gt_0_pct:49.5,mean_nonzero_w:0.22837289227723728}|results/unity_pil/val_selection/spwm_seed2024_checkpoint_phase_3/mppi_benchmark_metrics.json|
  |spwm|2024|checkpoint_phase_4|results/multiseed/seed_2024_m1/checkpoint_phase_4.pt|results/multiseed/seed_2024_m1/config.yaml|{grasp_success_rate_pct:68.0,terminal_placement_accuracy_cm:0.5838812117278576,placement_accuracy_std_cm:0.39605200550337916,terminal_error_cm:1.7721297359466552,terminal_error_std_cm:0.9247888327136293,mppi_inference_latency_ms:23.15157564262185,mean_joint_accel_rad_s2:0.0060460628569126125,mean_joint_jerk_rad_s3:0.005841475035995245,mean_direction_flips:19.88}|{episodes_evaluated:25,triggered_episodes:23,episodes_with_w_gt_0_pct:92.0,total_phi1_steps:200,triggered_phi1_steps:82,phi1_steps_with_w_gt_0_pct:41.0,mean_nonzero_w:0.24105413103352857}|results/unity_pil/val_selection/spwm_seed2024_checkpoint_phase_4/mppi_benchmark_metrics.json|
  |spwm|2024|model|results/multiseed/seed_2024_m1/model.pt|results/multiseed/seed_2024_m1/config.yaml|{grasp_success_rate_pct:76.0,terminal_placement_accuracy_cm:0.5906900641322136,placement_accuracy_std_cm:0.34948354591943415,terminal_error_cm:1.6311577153205872,terminal_error_std_cm:0.8359385125528109,mppi_inference_latency_ms:23.131096948534147,mean_joint_accel_rad_s2:0.006022158991545439,mean_joint_jerk_rad_s3:0.0057442893926054235,mean_direction_flips:20.04}|{episodes_evaluated:25,triggered_episodes:23,episodes_with_w_gt_0_pct:92.0,total_phi1_steps:200,triggered_phi1_steps:77,phi1_steps_with_w_gt_0_pct:38.5,mean_nonzero_w:0.2564935064935065}|results/unity_pil/val_selection/spwm_seed2024_model/mppi_benchmark_metrics.json|
  |ann_rate|42|checkpoint_phase_1|results/ann_ablation/seed_42_m1/checkpoint_phase_1.pt|results/ann_ablation/seed_42_m1/config.yaml|{grasp_success_rate_pct:20.0,terminal_placement_accuracy_cm:0.7751510775089264,placement_accuracy_std_cm:0.5190933154168738,terminal_error_cm:2.563048577308655,terminal_error_std_cm:1.2593551504743885,mppi_inference_latency_ms:24.15396996701129,mean_joint_accel_rad_s2:0.01291545931249857,mean_joint_jerk_rad_s3:0.014060291759669781,mean_direction_flips:34.0}|{episodes_evaluated:25,triggered_episodes:8,episodes_with_w_gt_0_pct:32.0,total_phi1_steps:200,triggered_phi1_steps:16,phi1_steps_with_w_gt_0_pct:8.0,mean_nonzero_w:0.28310628618512834}|results/unity_pil/val_selection/ann_rate_seed42_checkpoint_phase_1/mppi_benchmark_metrics.json|
  |ann_rate|42|checkpoint_phase_2|results/ann_ablation/seed_42_m1/checkpoint_phase_2.pt|results/ann_ablation/seed_42_m1/config.yaml|{grasp_success_rate_pct:24.0,terminal_placement_accuracy_cm:0.6349538844823838,placement_accuracy_std_cm:0.3995440658614662,terminal_error_cm:1.534477732181549,terminal_error_std_cm:0.6735594108365875,mppi_inference_latency_ms:23.11764606953552,mean_joint_accel_rad_s2:0.01454427158460021,mean_joint_jerk_rad_s3:0.016069952994585038,mean_direction_flips:35.92}|{episodes_evaluated:25,triggered_episodes:10,episodes_with_w_gt_0_pct:40.0,total_phi1_steps:200,triggered_phi1_steps:21,phi1_steps_with_w_gt_0_pct:10.5,mean_nonzero_w:0.26926246394916453}|results/unity_pil/val_selection/ann_rate_seed42_checkpoint_phase_2/mppi_benchmark_metrics.json|
  |ann_rate|42|checkpoint_phase_3|results/ann_ablation/seed_42_m1/checkpoint_phase_3.pt|results/ann_ablation/seed_42_m1/config.yaml|{grasp_success_rate_pct:12.0,terminal_placement_accuracy_cm:0.6855241388082505,placement_accuracy_std_cm:0.41479125880012946,terminal_error_cm:1.7802090311050416,terminal_error_std_cm:0.6824846796681632,mppi_inference_latency_ms:23.084796864694848,mean_joint_accel_rad_s2:0.014520241785794497,mean_joint_jerk_rad_s3:0.015890634208917617,mean_direction_flips:36.2}|{episodes_evaluated:25,triggered_episodes:8,episodes_with_w_gt_0_pct:32.0,total_phi1_steps:200,triggered_phi1_steps:21,phi1_steps_with_w_gt_0_pct:10.5,mean_nonzero_w:0.24189646560318614}|results/unity_pil/val_selection/ann_rate_seed42_checkpoint_phase_3/mppi_benchmark_metrics.json|
  |ann_rate|42|checkpoint_phase_4|results/ann_ablation/seed_42_m1/checkpoint_phase_4.pt|results/ann_ablation/seed_42_m1/config.yaml|{grasp_success_rate_pct:44.0,terminal_placement_accuracy_cm:0.7296215236186981,placement_accuracy_std_cm:0.3741008778749211,terminal_error_cm:1.7014290058612824,terminal_error_std_cm:1.0104132014974279,mppi_inference_latency_ms:23.213033208722592,mean_joint_accel_rad_s2:0.007838248936459423,mean_joint_jerk_rad_s3:0.008192846123129129,mean_direction_flips:22.64}|{episodes_evaluated:25,triggered_episodes:10,episodes_with_w_gt_0_pct:40.0,total_phi1_steps:200,triggered_phi1_steps:24,phi1_steps_with_w_gt_0_pct:12.0,mean_nonzero_w:0.30928448757955007}|results/unity_pil/val_selection/ann_rate_seed42_checkpoint_phase_4/mppi_benchmark_metrics.json|
  |ann_rate|42|model|results/ann_ablation/seed_42_m1/model.pt|results/ann_ablation/seed_42_m1/config.yaml|{grasp_success_rate_pct:40.0,terminal_placement_accuracy_cm:0.6956512141227722,placement_accuracy_std_cm:0.3458286199030704,terminal_error_cm:1.4648279321193696,terminal_error_std_cm:0.7169540719205209,mppi_inference_latency_ms:23.21997293967322,mean_joint_accel_rad_s2:0.007484477329999208,mean_joint_jerk_rad_s3:0.007745692692697048,mean_direction_flips:22.16}|{episodes_evaluated:25,triggered_episodes:10,episodes_with_w_gt_0_pct:40.0,total_phi1_steps:200,triggered_phi1_steps:21,phi1_steps_with_w_gt_0_pct:10.5,mean_nonzero_w:0.20068567987201977}|results/unity_pil/val_selection/ann_rate_seed42_model/mppi_benchmark_metrics.json|
  |ann_rate|101|checkpoint_phase_1|results/ann_ablation/seed_101_m1/checkpoint_phase_1.pt|results/ann_ablation/seed_101_m1/config.yaml|{grasp_success_rate_pct:12.0,terminal_placement_accuracy_cm:1.3586495351791381,placement_accuracy_std_cm:0.7297073579107036,terminal_error_cm:4.457773790359497,terminal_error_std_cm:2.735724761806286,mppi_inference_latency_ms:23.113559271965983,mean_joint_accel_rad_s2:0.012930556125938892,mean_joint_jerk_rad_s3:0.013403427377343178,mean_direction_flips:27.48}|{episodes_evaluated:25,triggered_episodes:2,episodes_with_w_gt_0_pct:8.0,total_phi1_steps:200,triggered_phi1_steps:2,phi1_steps_with_w_gt_0_pct:1.0,mean_nonzero_w:0.2045343552316938}|results/unity_pil/val_selection/ann_rate_seed101_checkpoint_phase_1/mppi_benchmark_metrics.json|
  |ann_rate|101|checkpoint_phase_2|results/ann_ablation/seed_101_m1/checkpoint_phase_2.pt|results/ann_ablation/seed_101_m1/config.yaml|{grasp_success_rate_pct:8.0,terminal_placement_accuracy_cm:0.6791782355308533,placement_accuracy_std_cm:0.45447598627900354,terminal_error_cm:2.0753995048999787,terminal_error_std_cm:0.8113121157142466,mppi_inference_latency_ms:23.14819244218755,mean_joint_accel_rad_s2:0.015077882017940282,mean_joint_jerk_rad_s3:0.01576032569631934,mean_direction_flips:34.44}|{episodes_evaluated:25,triggered_episodes:2,episodes_with_w_gt_0_pct:8.0,total_phi1_steps:200,triggered_phi1_steps:5,phi1_steps_with_w_gt_0_pct:2.5,mean_nonzero_w:0.19186808007104056}|results/unity_pil/val_selection/ann_rate_seed101_checkpoint_phase_2/mppi_benchmark_metrics.json|
  |ann_rate|101|checkpoint_phase_3|results/ann_ablation/seed_101_m1/checkpoint_phase_3.pt|results/ann_ablation/seed_101_m1/config.yaml|{grasp_success_rate_pct:16.0,terminal_placement_accuracy_cm:0.6871563172340394,placement_accuracy_std_cm:0.44738760242697756,terminal_error_cm:2.1568771743774415,terminal_error_std_cm:0.9126676456111406,mppi_inference_latency_ms:23.137334121949465,mean_joint_accel_rad_s2:0.015529052522033453,mean_joint_jerk_rad_s3:0.0165796023234725,mean_direction_flips:37.24}|{episodes_evaluated:25,triggered_episodes:4,episodes_with_w_gt_0_pct:16.0,total_phi1_steps:200,triggered_phi1_steps:8,phi1_steps_with_w_gt_0_pct:4.0,mean_nonzero_w:0.24133848867246083}|results/unity_pil/val_selection/ann_rate_seed101_checkpoint_phase_3/mppi_benchmark_metrics.json|
  |ann_rate|101|checkpoint_phase_4|results/ann_ablation/seed_101_m1/checkpoint_phase_4.pt|results/ann_ablation/seed_101_m1/config.yaml|{grasp_success_rate_pct:48.0,terminal_placement_accuracy_cm:0.8217996895313263,placement_accuracy_std_cm:0.4974978040707932,terminal_error_cm:2.414656572341919,terminal_error_std_cm:0.9407195410149831,mppi_inference_latency_ms:23.192716968027757,mean_joint_accel_rad_s2:0.008274564202874899,mean_joint_jerk_rad_s3:0.008467140002176165,mean_direction_flips:24.12}|{episodes_evaluated:25,triggered_episodes:4,episodes_with_w_gt_0_pct:16.0,total_phi1_steps:200,triggered_phi1_steps:9,phi1_steps_with_w_gt_0_pct:4.5,mean_nonzero_w:0.2251681223748222}|results/unity_pil/val_selection/ann_rate_seed101_checkpoint_phase_4/mppi_benchmark_metrics.json|
  |ann_rate|101|model|results/ann_ablation/seed_101_m1/model.pt|results/ann_ablation/seed_101_m1/config.yaml|{grasp_success_rate_pct:40.0,terminal_placement_accuracy_cm:0.7803799661993981,placement_accuracy_std_cm:0.4619944997979542,terminal_error_cm:2.4239149951934813,terminal_error_std_cm:1.1913157039120603,mppi_inference_latency_ms:23.366015115258527,mean_joint_accel_rad_s2:0.008155146297067404,mean_joint_jerk_rad_s3:0.008263609744608403,mean_direction_flips:24.24}|{episodes_evaluated:25,triggered_episodes:5,episodes_with_w_gt_0_pct:20.0,total_phi1_steps:200,triggered_phi1_steps:8,phi1_steps_with_w_gt_0_pct:4.0,mean_nonzero_w:0.25}|results/unity_pil/val_selection/ann_rate_seed101_model/mppi_benchmark_metrics.json|
  |ann_rate|2024|checkpoint_phase_1|results/ann_ablation/seed_2024_m1/checkpoint_phase_1.pt|results/ann_ablation/seed_2024_m1/config.yaml|{grasp_success_rate_pct:24.0,terminal_placement_accuracy_cm:1.1179970198869704,placement_accuracy_std_cm:0.8426624535340369,terminal_error_cm:2.43241719186306,terminal_error_std_cm:2.027137104965869,mppi_inference_latency_ms:23.161392298963797,mean_joint_accel_rad_s2:0.012191618103533983,mean_joint_jerk_rad_s3:0.012157596163451672,mean_direction_flips:28.76}|{episodes_evaluated:25,triggered_episodes:6,episodes_with_w_gt_0_pct:24.0,total_phi1_steps:200,triggered_phi1_steps:15,phi1_steps_with_w_gt_0_pct:7.5,mean_nonzero_w:0.20496815488452003}|results/unity_pil/val_selection/ann_rate_seed2024_checkpoint_phase_1/mppi_benchmark_metrics.json|
  |ann_rate|2024|checkpoint_phase_2|results/ann_ablation/seed_2024_m1/checkpoint_phase_2.pt|results/ann_ablation/seed_2024_m1/config.yaml|{grasp_success_rate_pct:32.0,terminal_placement_accuracy_cm:0.6266391599178314,placement_accuracy_std_cm:0.37727659649586914,terminal_error_cm:2.4587940514087676,terminal_error_std_cm:1.4714223185573716,mppi_inference_latency_ms:23.22695475492419,mean_joint_accel_rad_s2:0.015166003219783307,mean_joint_jerk_rad_s3:0.015951087418943643,mean_direction_flips:32.2}|{episodes_evaluated:25,triggered_episodes:5,episodes_with_w_gt_0_pct:20.0,total_phi1_steps:200,triggered_phi1_steps:22,phi1_steps_with_w_gt_0_pct:11.0,mean_nonzero_w:0.20316156454674605}|results/unity_pil/val_selection/ann_rate_seed2024_checkpoint_phase_2/mppi_benchmark_metrics.json|
  |ann_rate|2024|checkpoint_phase_3|results/ann_ablation/seed_2024_m1/checkpoint_phase_3.pt|results/ann_ablation/seed_2024_m1/config.yaml|{grasp_success_rate_pct:40.0,terminal_placement_accuracy_cm:0.6017598727345467,placement_accuracy_std_cm:0.49686622453208734,terminal_error_cm:2.8137894248962403,terminal_error_std_cm:1.302723794085115,mppi_inference_latency_ms:23.185352239056513,mean_joint_accel_rad_s2:0.015486192032694817,mean_joint_jerk_rad_s3:0.015741569437086583,mean_direction_flips:33.6}|{episodes_evaluated:25,triggered_episodes:7,episodes_with_w_gt_0_pct:28.0,total_phi1_steps:200,triggered_phi1_steps:28,phi1_steps_with_w_gt_0_pct:14.0,mean_nonzero_w:0.21585277300708147}|results/unity_pil/val_selection/ann_rate_seed2024_checkpoint_phase_3/mppi_benchmark_metrics.json|
  |ann_rate|2024|checkpoint_phase_4|results/ann_ablation/seed_2024_m1/checkpoint_phase_4.pt|results/ann_ablation/seed_2024_m1/config.yaml|{grasp_success_rate_pct:4.0,terminal_placement_accuracy_cm:0.6724803596735001,placement_accuracy_std_cm:0.37477847943965487,terminal_error_cm:4.416907119750976,terminal_error_std_cm:6.560235701254525,mppi_inference_latency_ms:23.24471038301885,mean_joint_accel_rad_s2:0.007510501444339752,mean_joint_jerk_rad_s3:0.0072382269706577065,mean_direction_flips:17.2}|{episodes_evaluated:25,triggered_episodes:7,episodes_with_w_gt_0_pct:28.0,total_phi1_steps:200,triggered_phi1_steps:13,phi1_steps_with_w_gt_0_pct:6.5,mean_nonzero_w:0.2283509991981171}|results/unity_pil/val_selection/ann_rate_seed2024_checkpoint_phase_4/mppi_benchmark_metrics.json|
  |ann_rate|2024|model|results/ann_ablation/seed_2024_m1/model.pt|results/ann_ablation/seed_2024_m1/config.yaml|{grasp_success_rate_pct:8.0,terminal_placement_accuracy_cm:0.6480311015248299,placement_accuracy_std_cm:0.39428221941483826,terminal_error_cm:3.9342827701568606,terminal_error_std_cm:4.043970232129391,mppi_inference_latency_ms:23.13066090856463,mean_joint_accel_rad_s2:0.007451567240059376,mean_joint_jerk_rad_s3:0.007316754395142198,mean_direction_flips:17.8}|{episodes_evaluated:25,triggered_episodes:5,episodes_with_w_gt_0_pct:20.0,total_phi1_steps:200,triggered_phi1_steps:11,phi1_steps_with_w_gt_0_pct:5.5,mean_nonzero_w:0.24252464647416944}|results/unity_pil/val_selection/ann_rate_seed2024_model/mppi_benchmark_metrics.json|
  |rssm|42|model_pre_dagger_60ep|results/baselines/continuous_rssm/model_pre_dagger_60ep.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:0.0,terminal_placement_accuracy_cm:0.8903691053390503,placement_accuracy_std_cm:0.4530214132233592,terminal_error_cm:2.338523235321045,terminal_error_std_cm:0.88300601570207,mppi_inference_latency_ms:33.41982608616315,mean_joint_accel_rad_s2:0.028288224637508394,mean_joint_jerk_rad_s3:0.040114445760846135,mean_direction_flips:52.6}|{episodes_evaluated:25,triggered_episodes:14,episodes_with_w_gt_0_pct:56.0,total_phi1_steps:200,triggered_phi1_steps:32,phi1_steps_with_w_gt_0_pct:16.0,mean_nonzero_w:0.30466196233672754}|results/unity_pil/val_selection/rssm_seed42_model_pre_dagger_60ep/mppi_benchmark_metrics.json|
  |rssm|42|model|results/baselines/continuous_rssm/model.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:16.0,terminal_placement_accuracy_cm:0.8500237756967545,placement_accuracy_std_cm:0.43055619669313533,terminal_error_cm:2.499387059211731,terminal_error_std_cm:1.0886289207529134,mppi_inference_latency_ms:33.45148935951372,mean_joint_accel_rad_s2:0.028184824660420417,mean_joint_jerk_rad_s3:0.03934737794101238,mean_direction_flips:50.92}|{episodes_evaluated:25,triggered_episodes:14,episodes_with_w_gt_0_pct:56.0,total_phi1_steps:200,triggered_phi1_steps:34,phi1_steps_with_w_gt_0_pct:17.0,mean_nonzero_w:0.1932459505666204}|results/unity_pil/val_selection/rssm_seed42_model/mppi_benchmark_metrics.json|
  |rssm|101|model_pre_dagger_60ep|results/multiseed_rssm/seed_101/continuous_rssm/model_pre_dagger_60ep.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:24.0,terminal_placement_accuracy_cm:0.9017466813325882,placement_accuracy_std_cm:0.48109153507668934,terminal_error_cm:2.458615221977234,terminal_error_std_cm:1.1705918350251208,mppi_inference_latency_ms:33.67172209195077,mean_joint_accel_rad_s2:0.02750624343752861,mean_joint_jerk_rad_s3:0.03793533831834793,mean_direction_flips:49.68}|{episodes_evaluated:25,triggered_episodes:14,episodes_with_w_gt_0_pct:56.0,total_phi1_steps:200,triggered_phi1_steps:36,phi1_steps_with_w_gt_0_pct:18.0,mean_nonzero_w:0.19516574934361475}|results/unity_pil/val_selection/rssm_seed101_model_pre_dagger_60ep/mppi_benchmark_metrics.json|
  |rssm|101|model|results/multiseed_rssm/seed_101/continuous_rssm/model.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:8.0,terminal_placement_accuracy_cm:1.0356375283002854,placement_accuracy_std_cm:0.6492088604366945,terminal_error_cm:2.801842725276947,terminal_error_std_cm:1.267714567294888,mppi_inference_latency_ms:33.94259443442601,mean_joint_accel_rad_s2:0.029685987904667855,mean_joint_jerk_rad_s3:0.039579164534807205,mean_direction_flips:51.28}|{episodes_evaluated:25,triggered_episodes:15,episodes_with_w_gt_0_pct:60.0,total_phi1_steps:200,triggered_phi1_steps:33,phi1_steps_with_w_gt_0_pct:16.5,mean_nonzero_w:0.301893847535699}|results/unity_pil/val_selection/rssm_seed101_model/mppi_benchmark_metrics.json|
  |rssm|2024|model_pre_dagger_60ep|results/multiseed_rssm/seed_2024/continuous_rssm/model_pre_dagger_60ep.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:12.0,terminal_placement_accuracy_cm:0.8036704939603806,placement_accuracy_std_cm:0.5973759791516414,terminal_error_cm:2.3045928978919985,terminal_error_std_cm:1.387611751730961,mppi_inference_latency_ms:33.81094852581751,mean_joint_accel_rad_s2:0.027713130079209804,mean_joint_jerk_rad_s3:0.03851774152368307,mean_direction_flips:50.32}|{episodes_evaluated:25,triggered_episodes:18,episodes_with_w_gt_0_pct:72.0,total_phi1_steps:200,triggered_phi1_steps:45,phi1_steps_with_w_gt_0_pct:22.5,mean_nonzero_w:0.23419363500579954}|results/unity_pil/val_selection/rssm_seed2024_model_pre_dagger_60ep/mppi_benchmark_metrics.json|
  |rssm|2024|model|results/multiseed_rssm/seed_2024/continuous_rssm/model.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:20.0,terminal_placement_accuracy_cm:0.9716074657440186,placement_accuracy_std_cm:0.5774068748805516,terminal_error_cm:2.562786593437195,terminal_error_std_cm:1.1342249348104148,mppi_inference_latency_ms:33.93944839602811,mean_joint_accel_rad_s2:0.02761988967657089,mean_joint_jerk_rad_s3:0.037498501800000666,mean_direction_flips:50.16}|{episodes_evaluated:25,triggered_episodes:17,episodes_with_w_gt_0_pct:68.0,total_phi1_steps:200,triggered_phi1_steps:44,phi1_steps_with_w_gt_0_pct:22.0,mean_nonzero_w:0.22830718740240322}|results/unity_pil/val_selection/rssm_seed2024_model/mppi_benchmark_metrics.json|
  |deep_gru|42|model_pre_dagger_60ep|results/baselines/deep_gru/model_pre_dagger_60ep.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:0.0,terminal_placement_accuracy_cm:1.532418007850647,placement_accuracy_std_cm:0.8074704365145065,terminal_error_cm:5.030686535835266,terminal_error_std_cm:1.851934004242323,mppi_inference_latency_ms:40.078961427600774,mean_joint_accel_rad_s2:0.018582870662212373,mean_joint_jerk_rad_s3:0.021706215180456637,mean_direction_flips:38.6}|{episodes_evaluated:25,triggered_episodes:3,episodes_with_w_gt_0_pct:12.0,total_phi1_steps:200,triggered_phi1_steps:3,phi1_steps_with_w_gt_0_pct:1.5,mean_nonzero_w:0.1605656297433944}|results/unity_pil/val_selection/deep_gru_seed42_model_pre_dagger_60ep/mppi_benchmark_metrics.json|
  |deep_gru|42|model|results/baselines/deep_gru/model.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:56.00000000000001,terminal_placement_accuracy_cm:0.8007315903902054,placement_accuracy_std_cm:0.40037946974736116,terminal_error_cm:1.4844352453947067,terminal_error_std_cm:0.7887123792587263,mppi_inference_latency_ms:40.12478068866276,mean_joint_accel_rad_s2:0.005165890892967582,mean_joint_jerk_rad_s3:0.004992378894239664,mean_direction_flips:17.64}|{episodes_evaluated:25,triggered_episodes:16,episodes_with_w_gt_0_pct:64.0,total_phi1_steps:200,triggered_phi1_steps:46,phi1_steps_with_w_gt_0_pct:23.0,mean_nonzero_w:0.2340177069169394}|results/unity_pil/val_selection/deep_gru_seed42_model/mppi_benchmark_metrics.json|
  |deep_gru|101|model_pre_equalized_18ep|results/multiseed_rssm/seed_101/deep_gru/model_pre_equalized_18ep.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:0.0,terminal_placement_accuracy_cm:14.639450969696044,placement_accuracy_std_cm:4.3746025163967515,terminal_error_cm:24.948305320739745,terminal_error_std_cm:5.717059362051404,mppi_inference_latency_ms:39.43419469877122,mean_joint_accel_rad_s2:0.004919173503294587,mean_joint_jerk_rad_s3:0.002574502443894744,mean_direction_flips:11.44}|{episodes_evaluated:25,triggered_episodes:1,episodes_with_w_gt_0_pct:4.0,total_phi1_steps:200,triggered_phi1_steps:4,phi1_steps_with_w_gt_0_pct:2.0,mean_nonzero_w:0.4}|results/unity_pil/val_selection/deep_gru_seed101_model_pre_equalized_18ep/mppi_benchmark_metrics.json|
  |deep_gru|101|model|results/multiseed_rssm/seed_101/deep_gru/model.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:44.0,terminal_placement_accuracy_cm:1.3759532713890075,placement_accuracy_std_cm:0.8233922008150145,terminal_error_cm:2.7062574863433837,terminal_error_std_cm:1.1777037094461082,mppi_inference_latency_ms:39.92060126219966,mean_joint_accel_rad_s2:0.004976251837797463,mean_joint_jerk_rad_s3:0.004193480489775538,mean_direction_flips:13.96}|{episodes_evaluated:25,triggered_episodes:18,episodes_with_w_gt_0_pct:72.0,total_phi1_steps:200,triggered_phi1_steps:75,phi1_steps_with_w_gt_0_pct:37.5,mean_nonzero_w:0.249141226654961}|results/unity_pil/val_selection/deep_gru_seed101_model/mppi_benchmark_metrics.json|
  |deep_gru|2024|model_pre_equalized_18ep|results/multiseed_rssm/seed_2024/deep_gru/model_pre_equalized_18ep.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:0.0,terminal_placement_accuracy_cm:9.909521837234497,placement_accuracy_std_cm:5.164996236403984,terminal_error_cm:13.738450555801391,terminal_error_std_cm:6.952684334353353,mppi_inference_latency_ms:40.03953650573732,mean_joint_accel_rad_s2:0.004694351130165159,mean_joint_jerk_rad_s3:0.004032588764093816,mean_direction_flips:9.8}|{episodes_evaluated:25,triggered_episodes:6,episodes_with_w_gt_0_pct:24.0,total_phi1_steps:200,triggered_phi1_steps:21,phi1_steps_with_w_gt_0_pct:10.5,mean_nonzero_w:0.395249376653814}|results/unity_pil/val_selection/deep_gru_seed2024_model_pre_equalized_18ep/mppi_benchmark_metrics.json|
  |deep_gru|2024|model|results/multiseed_rssm/seed_2024/deep_gru/model.pt|results/spwm_v0_12_4_train_m1/config.yaml|{grasp_success_rate_pct:36.0,terminal_placement_accuracy_cm:1.1132242166996003,placement_accuracy_std_cm:0.6117802699816625,terminal_error_cm:2.1805594468116762,terminal_error_std_cm:1.1703698400413411,mppi_inference_latency_ms:39.785788740810254,mean_joint_accel_rad_s2:0.005614743302576244,mean_joint_jerk_rad_s3:0.004666356295347214,mean_direction_flips:16.2}|{episodes_evaluated:25,triggered_episodes:21,episodes_with_w_gt_0_pct:84.0,total_phi1_steps:200,triggered_phi1_steps:97,phi1_steps_with_w_gt_0_pct:48.5,mean_nonzero_w:0.25}|results/unity_pil/val_selection/deep_gru_seed2024_model/mppi_benchmark_metrics.json|
```

### `results/unity_pil/paired_significance_tests.json`
> Pooled N=150 Exact McNemar & 10,000-bootstrap Wilcoxon tests across Table 2 and all 5 Table 4 conditions

```yaml
evaluation_protocol: unity_physx4_pil
pooled_episodes_per_comparison: 150
pooled_episodes_across_table4_conditions: 750
seeds: [42,101,2024]
bootstrap_resamples: 10000
table2_paired_tests:
  SPWM_vs_ANN_Rate:
    grasp_success_mcnemar:
      n_total: 150
      a_success_pct: 57.333333333333336
      b_success_pct: 24.666666666666668
      delta_pp: 32.666666666666664
      n11_both_pass: 27
      n10_a_only: 59
      n01_b_only: 10
      n00_both_fail: 54
      discordant_pairs: 69
      exact_mcnemar_p_value: 1.3765197153783534e-09
    min_placement_error_cm:
      a_mean: 0.6351027238865693
      b_mean: 0.7895261270801226
      mean_diff_a_minus_b: -0.1544234031935533
      median_diff_a_minus_b: -0.12513330578804016
      bootstrap_95ci_low: -0.22682371869683265
      bootstrap_95ci_high: -0.08330663249455393
      wilcoxon_statistic: 3569.0
      wilcoxon_p_value: 8.568820739993227e-05
    terminal_error_cm:
      a_mean: 1.8005157231291136
      b_mean: 2.3613444395860035
      mean_diff_a_minus_b: -0.5608287164568901
      median_diff_a_minus_b: -0.5836882591247559
      bootstrap_95ci_low: -0.7898084316054981
      bootstrap_95ci_high: -0.32830489082386105
      wilcoxon_statistic: 3213.0
      wilcoxon_p_value: 4.309915640719331e-06
    joint_accel_ddq:
      a_mean: 0.0072727883560583
      b_mean: 0.01008954635510842
      mean_diff_a_minus_b: -0.0028167579990501204
      median_diff_a_minus_b: -0.0009511143434792757
      bootstrap_95ci_low: -0.003691051946370862
      bootstrap_95ci_high: -0.0019977442063779265
      wilcoxon_statistic: 2935.0
      wilcoxon_p_value: 3.097053217760369e-07
  SPWM_vs_ANN_Rate_Open_Loop:
    grasp_success_mcnemar:
      n_total: 150
      a_success_pct: 57.333333333333336
      b_success_pct: 25.333333333333336
      delta_pp: 32.0
      n11_both_pass: 30
      n10_a_only: 56
      n01_b_only: 8
      n00_both_fail: 56
      discordant_pairs: 64
      exact_mcnemar_p_value: 5.562672242319724e-10
    min_placement_error_cm:
      a_mean: 0.6351027238865693
      b_mean: 0.8200215794270237
      mean_diff_a_minus_b: -0.1849188555404544
      median_diff_a_minus_b: -0.1405329704284668
      bootstrap_95ci_low: -0.25626858378667383
      bootstrap_95ci_high: -0.1144335711070647
      wilcoxon_statistic: 2944.0
      wilcoxon_p_value: 3.386553296811814e-07
    terminal_error_cm:
      a_mean: 1.8005157231291136
      b_mean: 2.3907231706380845
      mean_diff_a_minus_b: -0.5902074475089709
      median_diff_a_minus_b: -0.5473038554191589
      bootstrap_95ci_low: -0.8260119730283817
      bootstrap_95ci_high: -0.3495472475240628
      wilcoxon_statistic: 3257.0
      wilcoxon_p_value: 6.382842446410352e-06
    joint_accel_ddq:
      a_mean: 0.0072727883560583
      b_mean: 0.010004210512464246
      mean_diff_a_minus_b: -0.0027314221564059458
      median_diff_a_minus_b: -0.0008643020410090685
      bootstrap_95ci_low: -0.003642856984088818
      bootstrap_95ci_high: -0.0018848193357698623
      wilcoxon_statistic: 3203.0
      wilcoxon_p_value: 3.9383225462981305e-06
  SPWM_vs_Continuous_RSSM:
    grasp_success_mcnemar:
      n_total: 150
      a_success_pct: 57.333333333333336
      b_success_pct: 9.333333333333334
      delta_pp: 48.00000000000001
      n11_both_pass: 10
      n10_a_only: 76
      n01_b_only: 4
      n00_both_fail: 60
      discordant_pairs: 80
      exact_mcnemar_p_value: 2.7577887293885173e-18
    min_placement_error_cm:
      a_mean: 0.6351027238865693
      b_mean: 1.0439788686235745
      mean_diff_a_minus_b: -0.40887614473700523
      median_diff_a_minus_b: -0.39708080887794495
      bootstrap_95ci_low: -0.5186393304783851
      bootstrap_95ci_high: -0.2999603466819972
      wilcoxon_statistic: 2127.0
      wilcoxon_p_value: 3.2794192534714545e-11
    terminal_error_cm:
      a_mean: 1.8005157231291136
      b_mean: 2.49577670832475
      mean_diff_a_minus_b: -0.6952609851956367
      median_diff_a_minus_b: -0.6150273084640503
      bootstrap_95ci_low: -0.9362422521760067
      bootstrap_95ci_high: -0.4483429562697808
      wilcoxon_statistic: 2906.0
      wilcoxon_p_value: 2.317825069692777e-07
    joint_accel_ddq:
      a_mean: 0.0072727883560583
      b_mean: 0.029157961638023457
      mean_diff_a_minus_b: -0.021885173281965157
      median_diff_a_minus_b: -0.022065131925046444
      bootstrap_95ci_low: -0.02282715524407104
      bootstrap_95ci_high: -0.020898351593874397
      wilcoxon_statistic: 0.0
      wilcoxon_p_value: 2.2996057560669784e-26
  SPWM_vs_Deep_GRU:
    grasp_success_mcnemar:
      n_total: 150
      a_success_pct: 57.333333333333336
      b_success_pct: 44.0
      delta_pp: 13.333333333333336
      n11_both_pass: 48
      n10_a_only: 38
      n01_b_only: 18
      n00_both_fail: 46
      discordant_pairs: 56
      exact_mcnemar_p_value: 0.01045481832189218
    min_placement_error_cm:
      a_mean: 0.6351027238865693
      b_mean: 1.1818344168861707
      mean_diff_a_minus_b: -0.5467316929996013
      median_diff_a_minus_b: -0.4288019686937332
      bootstrap_95ci_low: -0.6760305600427091
      bootstrap_95ci_high: -0.4244247303617498
      wilcoxon_statistic: 1543.0
      wilcoxon_p_value: 1.0825128379823397e-14
    terminal_error_cm:
      a_mean: 1.8005157231291136
      b_mean: 2.1641752660274505
      mean_diff_a_minus_b: -0.3636595428983371
      median_diff_a_minus_b: -0.35600122809410095
      bootstrap_95ci_low: -0.6496140570640563
      bootstrap_95ci_high: -0.10464216075837622
      wilcoxon_statistic: 4358.0
      wilcoxon_p_value: 0.014382941107969538
    joint_accel_ddq:
      a_mean: 0.0072727883560583
      b_mean: 0.005063842115923763
      mean_diff_a_minus_b: 0.002208946240134537
      median_diff_a_minus_b: 0.002448375103995204
      bootstrap_95ci_low: 0.00180050947664616
      bootstrap_95ci_high: 0.0026015945000884434
      wilcoxon_statistic: 1250.0
      wilcoxon_p_value: 1.2431128351486066e-16
  SPWM_vs_Deep_GRU_Open_Loop:
    grasp_success_mcnemar:
      n_total: 150
      a_success_pct: 57.333333333333336
      b_success_pct: 56.666666666666664
      delta_pp: 0.666666666666671
      n11_both_pass: 59
      n10_a_only: 27
      n01_b_only: 26
      n00_both_fail: 38
      discordant_pairs: 53
      exact_mcnemar_p_value: 1.0
    min_placement_error_cm:
      a_mean: 0.6351027238865693
      b_mean: 1.1044254791736603
      mean_diff_a_minus_b: -0.46932275528709094
      median_diff_a_minus_b: -0.32076334953308105
      bootstrap_95ci_low: -0.6011091805379838
      bootstrap_95ci_high: -0.3460127831151088
      wilcoxon_statistic: 2017.0
      wilcoxon_p_value: 7.928664862303964e-12
    terminal_error_cm:
      a_mean: 1.8005157231291136
      b_mean: 1.9420707470178604
      mean_diff_a_minus_b: -0.14155502388874688
      median_diff_a_minus_b: -0.11853310465812683
      bootstrap_95ci_low: -0.43919361803183954
      bootstrap_95ci_high: 0.12236959205319484
      wilcoxon_statistic: 5504.0
      wilcoxon_p_value: 0.766173390143426
    joint_accel_ddq:
      a_mean: 0.0072727883560583
      b_mean: 0.0049231024598702785
      mean_diff_a_minus_b: 0.0023496858961880207
      median_diff_a_minus_b: 0.0025615529157221317
      bootstrap_95ci_low: 0.0019514346026893086
      bootstrap_95ci_high: 0.002732416923138468
      wilcoxon_statistic: 1105.0
      wilcoxon_p_value: 1.2206741933828786e-17
  SPWM_Stage4b_vs_Stage4a:
    grasp_success_mcnemar:
      n_total: 150
      a_success_pct: 57.333333333333336
      b_success_pct: 51.33333333333333
      delta_pp: 6.000000000000005
      n11_both_pass: 64
      n10_a_only: 22
      n01_b_only: 13
      n00_both_fail: 51
      discordant_pairs: 35
      exact_mcnemar_p_value: 0.175465248990804
    min_placement_error_cm:
      a_mean: 0.6351027238865693
      b_mean: 0.6895487137635549
      mean_diff_a_minus_b: -0.05444598987698555
      median_diff_a_minus_b: -0.04148891568183899
      bootstrap_95ci_low: -0.09901293648655216
      bootstrap_95ci_high: -0.010868851122135946
      wilcoxon_statistic: 4489.0
      wilcoxon_p_value: 0.027681769245210944
    terminal_error_cm:
      a_mean: 1.8005157231291136
      b_mean: 2.032732901573181
      mean_diff_a_minus_b: -0.23221717844406764
      median_diff_a_minus_b: -0.1908460259437561
      bootstrap_95ci_low: -0.35820702091107764
      bootstrap_95ci_high: -0.10608812070886296
      wilcoxon_statistic: 3712.0
      wilcoxon_p_value: 0.0002526042217397957
    joint_accel_ddq:
      a_mean: 0.0072727883560583
      b_mean: 0.007096453849226236
      mean_diff_a_minus_b: 0.00017633450683206319
      median_diff_a_minus_b: 0.00019785459153354168
      bootstrap_95ci_low: 5.6140324488903095e-05
      bootstrap_95ci_high: 0.00030057471598653743
      wilcoxon_statistic: 4120.0
      wilcoxon_p_value: 0.003802477730579329
table4_paired_tests:
  Nominal Baseline:
    SPWM_vs_Deep_GRU:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 54.0
        b_success_pct: 45.33333333333333
        delta_pp: 8.666666666666673
        n11_both_pass: 49
        n10_a_only: 32
        n01_b_only: 19
        n00_both_fail: 50
        discordant_pairs: 51
        exact_mcnemar_p_value: 0.09191454981585423
      min_placement_error_cm:
        a_mean: 0.6688001002868017
        b_mean: 1.1739364402741195
        mean_diff_a_minus_b: -0.5051363399873178
        median_diff_a_minus_b: -0.42146943509578705
        bootstrap_95ci_low: -0.6401570289159815
        bootstrap_95ci_high: -0.37857994587346916
        wilcoxon_statistic: 1913.0
        wilcoxon_p_value: 1.993182811982888e-12
      terminal_error_cm:
        a_mean: 1.8223497412602108
        b_mean: 2.1624096180995305
        mean_diff_a_minus_b: -0.3400598768393199
        median_diff_a_minus_b: -0.1854548454284668
        bootstrap_95ci_low: -0.6177593350758155
        bootstrap_95ci_high: -0.08260780419905993
        wilcoxon_statistic: 4478.0
        wilcoxon_p_value: 0.02625590301041861
      joint_accel_ddq:
        a_mean: 0.0073026722716167565
        b_mean: 0.005033900661704441
        mean_diff_a_minus_b: 0.002268771609912316
        median_diff_a_minus_b: 0.0024393899948336184
        bootstrap_95ci_low: 0.001888095130037982
        bootstrap_95ci_high: 0.0026426847366965377
        wilcoxon_statistic: 1097.0
        wilcoxon_p_value: 1.0716854173103373e-17
    SPWM_vs_Deep_GRU_Open_Loop:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 54.0
        b_success_pct: 56.666666666666664
        delta_pp: -2.6666666666666616
        n11_both_pass: 60
        n10_a_only: 21
        n01_b_only: 25
        n00_both_fail: 44
        discordant_pairs: 46
        exact_mcnemar_p_value: 0.6587380770236564
      min_placement_error_cm:
        a_mean: 0.6688001002868017
        b_mean: 1.1096265066663424
        mean_diff_a_minus_b: -0.44082640637954074
        median_diff_a_minus_b: -0.35204827785491943
        bootstrap_95ci_low: -0.5754512735928099
        bootstrap_95ci_high: -0.3159299983605743
        wilcoxon_statistic: 2258.0
        wilcoxon_p_value: 1.6844629871391438e-10
      terminal_error_cm:
        a_mean: 1.8223497412602108
        b_mean: 1.9364264182249704
        mean_diff_a_minus_b: -0.11407667696475983
        median_diff_a_minus_b: -0.07876211404800415
        bootstrap_95ci_low: -0.3957946329166492
        bootstrap_95ci_high: 0.1513805469423532
        wilcoxon_statistic: 5658.0
        wilcoxon_p_value: 0.9932634787303191
      joint_accel_ddq:
        a_mean: 0.0073026722716167565
        b_mean: 0.004923123527163019
        mean_diff_a_minus_b: 0.0023795487444537382
        median_diff_a_minus_b: 0.002670788671821356
        bootstrap_95ci_low: 0.0019943744165745255
        bootstrap_95ci_high: 0.002752408961416222
        wilcoxon_statistic: 1007.0
        wilcoxon_p_value: 2.440165999815767e-18
    SPWM_vs_ANN_Rate:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 54.0
        b_success_pct: 38.0
        delta_pp: 16.000000000000004
        n11_both_pass: 41
        n10_a_only: 40
        n01_b_only: 16
        n00_both_fail: 53
        discordant_pairs: 56
        exact_mcnemar_p_value: 0.001841554788492544
      min_placement_error_cm:
        a_mean: 0.6688001002868017
        b_mean: 0.829606948941946
        mean_diff_a_minus_b: -0.16080684865514439
        median_diff_a_minus_b: -0.1394062489271164
        bootstrap_95ci_low: -0.22936853594332932
        bootstrap_95ci_high: -0.09495018889009962
        wilcoxon_statistic: 3266.0
        wilcoxon_p_value: 6.911109150910171e-06
      terminal_error_cm:
        a_mean: 1.8223497412602108
        b_mean: 2.521275045077006
        mean_diff_a_minus_b: -0.6989253038167953
        median_diff_a_minus_b: -0.7890361249446869
        bootstrap_95ci_low: -0.94260121760269
        bootstrap_95ci_high: -0.46135912829637526
        wilcoxon_statistic: 2903.0
        wilcoxon_p_value: 2.248996207815022e-07
      joint_accel_ddq:
        a_mean: 0.0073026722716167565
        b_mean: 0.010079752194384733
        mean_diff_a_minus_b: -0.002777079922767977
        median_diff_a_minus_b: -0.0008834698237478733
        bootstrap_95ci_low: -0.0036374087524600326
        bootstrap_95ci_high: -0.0019464642667056371
        wilcoxon_statistic: 3053.0
        wilcoxon_p_value: 9.778372844413024e-07
    SPWM_Stage4b_vs_Stage4a:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 54.0
        b_success_pct: 48.66666666666667
        delta_pp: 5.333333333333334
        n11_both_pass: 57
        n10_a_only: 24
        n01_b_only: 16
        n00_both_fail: 53
        discordant_pairs: 40
        exact_mcnemar_p_value: 0.26818725105476915
      min_placement_error_cm:
        a_mean: 0.6688001002868017
        b_mean: 0.670973141292731
        mean_diff_a_minus_b: -0.002173041005929311
        median_diff_a_minus_b: -0.0029990822076797485
        bootstrap_95ci_low: -0.05395207496980826
        bootstrap_95ci_high: 0.047209443263709544
        wilcoxon_statistic: 5645.0
        wilcoxon_p_value: 0.973806812526968
      terminal_error_cm:
        a_mean: 1.8223497412602108
        b_mean: 1.9778468128045399
        mean_diff_a_minus_b: -0.15549707154432932
        median_diff_a_minus_b: -0.12331598997116089
        bootstrap_95ci_low: -0.27237791842222214
        bootstrap_95ci_high: -0.03979956884185477
        wilcoxon_statistic: 4371.0
        wilcoxon_p_value: 0.01538600918303339
      joint_accel_ddq:
        a_mean: 0.0073026722716167565
        b_mean: 0.007071813591755927
        mean_diff_a_minus_b: 0.0002308586798608303
        median_diff_a_minus_b: 0.00023094704374670982
        bootstrap_95ci_low: 0.00010003267088904977
        bootstrap_95ci_high: 0.0003604089647221067
        wilcoxon_statistic: 3811.0
        wilcoxon_p_value: 0.0005130336196028906
  Sensory Noise Injection (1.0%):
    SPWM_vs_Deep_GRU:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 59.333333333333336
        b_success_pct: 35.333333333333336
        delta_pp: 24.000000000000004
        n11_both_pass: 38
        n10_a_only: 51
        n01_b_only: 15
        n00_both_fail: 46
        discordant_pairs: 66
        exact_mcnemar_p_value: 1.0096127351113507e-05
      min_placement_error_cm:
        a_mean: 0.646991041774551
        b_mean: 1.8833886047204336
        mean_diff_a_minus_b: -1.2363975629458825
        median_diff_a_minus_b: -1.2842932641506195
        bootstrap_95ci_low: -1.4164087620501717
        bootstrap_95ci_high: -1.053556487808625
        wilcoxon_statistic: 644.0
        wilcoxon_p_value: 4.690116684442266e-21
      terminal_error_cm:
        a_mean: 1.7095505201816559
        b_mean: 2.3499322839577994
        mean_diff_a_minus_b: -0.6403817637761434
        median_diff_a_minus_b: -0.6363712549209595
        bootstrap_95ci_low: -0.8876981118967135
        bootstrap_95ci_high: -0.39527552764614443
        wilcoxon_statistic: 3131.0
        wilcoxon_p_value: 2.0371839197845833e-06
      joint_accel_ddq:
        a_mean: 0.00724418308896323
        b_mean: 0.005914629478162775
        mean_diff_a_minus_b: 0.001329553610800455
        median_diff_a_minus_b: 0.0014884712873026729
        bootstrap_95ci_low: 0.0008959912739616508
        bootstrap_95ci_high: 0.0017511901822872458
        wilcoxon_statistic: 2478.0
        wilcoxon_p_value: 2.302530859531448e-09
    SPWM_vs_Deep_GRU_Open_Loop:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 59.333333333333336
        b_success_pct: 43.333333333333336
        delta_pp: 16.000000000000004
        n11_both_pass: 45
        n10_a_only: 44
        n01_b_only: 20
        n00_both_fail: 41
        discordant_pairs: 64
        exact_mcnemar_p_value: 0.0036899642765400487
      min_placement_error_cm:
        a_mean: 0.646991041774551
        b_mean: 1.9439517110089461
        mean_diff_a_minus_b: -1.2969606692343951
        median_diff_a_minus_b: -1.2106802612543106
        bootstrap_95ci_low: -1.495184596033146
        bootstrap_95ci_high: -1.0962614862732594
        wilcoxon_statistic: 689.0
        wilcoxon_p_value: 1.0440564060533687e-20
      terminal_error_cm:
        a_mean: 1.7095505201816559
        b_mean: 2.3649545084436734
        mean_diff_a_minus_b: -0.6554039882620176
        median_diff_a_minus_b: -0.5802332162857056
        bootstrap_95ci_low: -0.9210001619905234
        bootstrap_95ci_high: -0.38990472068140913
        wilcoxon_statistic: 3387.0
        wilcoxon_p_value: 1.9601449451821976e-05
      joint_accel_ddq:
        a_mean: 0.00724418308896323
        b_mean: 0.005783525262183199
        mean_diff_a_minus_b: 0.0014606578267800311
        median_diff_a_minus_b: 0.0015016577672213316
        bootstrap_95ci_low: 0.0010351363992667758
        bootstrap_95ci_high: 0.0018938396854791789
        wilcoxon_statistic: 2300.0
        wilcoxon_p_value: 2.811068726852503e-10
    SPWM_vs_ANN_Rate:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 59.333333333333336
        b_success_pct: 29.333333333333332
        delta_pp: 30.000000000000004
        n11_both_pass: 28
        n10_a_only: 61
        n01_b_only: 16
        n00_both_fail: 45
        discordant_pairs: 77
        exact_mcnemar_p_value: 2.4176312825015983e-07
      min_placement_error_cm:
        a_mean: 0.646991041774551
        b_mean: 0.8008200326065222
        mean_diff_a_minus_b: -0.15382899083197116
        median_diff_a_minus_b: -0.10819097608327866
        bootstrap_95ci_low: -0.23474761087882023
        bootstrap_95ci_high: -0.07547944432372851
        wilcoxon_statistic: 3651.0
        wilcoxon_p_value: 0.00016061486821940878
      terminal_error_cm:
        a_mean: 1.7095505201816559
        b_mean: 2.5033951914310455
        mean_diff_a_minus_b: -0.7938446712493896
        median_diff_a_minus_b: -0.6070062220096588
        bootstrap_95ci_low: -1.0307822107126317
        bootstrap_95ci_high: -0.5630341823796432
        wilcoxon_statistic: 2471.0
        wilcoxon_p_value: 2.1241317376440247e-09
      joint_accel_ddq:
        a_mean: 0.00724418308896323
        b_mean: 0.010197051313395301
        mean_diff_a_minus_b: -0.002952868224432071
        median_diff_a_minus_b: -0.000879558501765132
        bootstrap_95ci_low: -0.0038447650947297613
        bootstrap_95ci_high: -0.0021194596233932925
        wilcoxon_statistic: 2875.0
        wilcoxon_p_value: 1.6949395131190784e-07
    SPWM_Stage4b_vs_Stage4a:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 59.333333333333336
        b_success_pct: 53.333333333333336
        delta_pp: 6.000000000000005
        n11_both_pass: 68
        n10_a_only: 21
        n01_b_only: 12
        n00_both_fail: 49
        discordant_pairs: 33
        exact_mcnemar_p_value: 0.16275565745308995
      min_placement_error_cm:
        a_mean: 0.646991041774551
        b_mean: 0.6824695933858553
        mean_diff_a_minus_b: -0.03547855161130428
        median_diff_a_minus_b: -0.030046232044696808
        bootstrap_95ci_low: -0.076885975756372
        bootstrap_95ci_high: 0.007143792777011787
        wilcoxon_statistic: 4563.0
        wilcoxon_p_value: 0.039119725304924385
      terminal_error_cm:
        a_mean: 1.7095505201816559
        b_mean: 1.9170286758740742
        mean_diff_a_minus_b: -0.20747815569241843
        median_diff_a_minus_b: -0.14246362447738647
        bootstrap_95ci_low: -0.3258330915719271
        bootstrap_95ci_high: -0.09180843689044317
        wilcoxon_statistic: 4041.0
        wilcoxon_p_value: 0.0023476037130338457
      joint_accel_ddq:
        a_mean: 0.00724418308896323
        b_mean: 0.007050717904542883
        mean_diff_a_minus_b: 0.00019346518442034722
        median_diff_a_minus_b: 0.00018719781655818224
        bootstrap_95ci_low: 8.042641620462139e-05
        bootstrap_95ci_high: 0.0003064976333795736
        wilcoxon_statistic: 3946.0
        wilcoxon_p_value: 0.001279381474782319
  Payload Extrapolation (4.80 kg):
    SPWM_vs_Deep_GRU:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 37.333333333333336
        b_success_pct: 14.666666666666666
        delta_pp: 22.666666666666668
        n11_both_pass: 17
        n10_a_only: 39
        n01_b_only: 5
        n00_both_fail: 89
        discordant_pairs: 44
        exact_mcnemar_p_value: 1.4051624930289108e-07
      min_placement_error_cm:
        a_mean: 0.685034571836392
        b_mean: 1.2548897235592207
        mean_diff_a_minus_b: -0.5698551517228285
        median_diff_a_minus_b: -0.5343109965324402
        bootstrap_95ci_low: -0.7006915279465417
        bootstrap_95ci_high: -0.44538886799663313
        wilcoxon_statistic: 1403.0
        wilcoxon_p_value: 1.3293728030148109e-15
      terminal_error_cm:
        a_mean: 1.8784013746182124
        b_mean: 2.3862305573622384
        mean_diff_a_minus_b: -0.5078291827440262
        median_diff_a_minus_b: -0.453302264213562
        bootstrap_95ci_low: -0.7831778242637714
        bootstrap_95ci_high: -0.2631950968851646
        wilcoxon_statistic: 3671.0
        wilcoxon_p_value: 0.00018657651432192818
      joint_accel_ddq:
        a_mean: 0.007518036848244568
        b_mean: 0.0052968455944210294
        mean_diff_a_minus_b: 0.0022211912538235385
        median_diff_a_minus_b: 0.0024822541745379567
        bootstrap_95ci_low: 0.0018239720578809892
        bootstrap_95ci_high: 0.0026017502647009676
        wilcoxon_statistic: 1133.0
        wilcoxon_p_value: 1.9217751049522784e-17
    SPWM_vs_Deep_GRU_Open_Loop:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 37.333333333333336
        b_success_pct: 32.666666666666664
        delta_pp: 4.666666666666669
        n11_both_pass: 36
        n10_a_only: 20
        n01_b_only: 13
        n00_both_fail: 81
        discordant_pairs: 33
        exact_mcnemar_p_value: 0.296206368599087
      min_placement_error_cm:
        a_mean: 0.685034571836392
        b_mean: 1.2282817445198695
        mean_diff_a_minus_b: -0.5432471726834774
        median_diff_a_minus_b: -0.5212688595056534
        bootstrap_95ci_low: -0.6710913847548265
        bootstrap_95ci_high: -0.42553524247805286
        wilcoxon_statistic: 1434.0
        wilcoxon_p_value: 2.127481812042193e-15
      terminal_error_cm:
        a_mean: 1.8784013746182124
        b_mean: 2.1555695380767186
        mean_diff_a_minus_b: -0.27716816345850626
        median_diff_a_minus_b: -0.16564321517944336
        bootstrap_95ci_low: -0.5568841384351254
        bootstrap_95ci_high: -0.024252128427227338
        wilcoxon_statistic: 4874.0
        wilcoxon_p_value: 0.1390294792542119
      joint_accel_ddq:
        a_mean: 0.007518036848244568
        b_mean: 0.005149797302049895
        mean_diff_a_minus_b: 0.0023682395461946727
        median_diff_a_minus_b: 0.002680078148841858
        bootstrap_95ci_low: 0.0019667648234171792
        bootstrap_95ci_high: 0.0027598917920452853
        wilcoxon_statistic: 1074.0
        wilcoxon_p_value: 7.362043646902917e-18
    SPWM_vs_ANN_Rate:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 37.333333333333336
        b_success_pct: 14.000000000000002
        delta_pp: 23.333333333333332
        n11_both_pass: 16
        n10_a_only: 40
        n01_b_only: 5
        n00_both_fail: 89
        discordant_pairs: 45
        exact_mcnemar_p_value: 7.878384167270269e-08
      min_placement_error_cm:
        a_mean: 0.685034571836392
        b_mean: 0.8337920159101486
        mean_diff_a_minus_b: -0.14875744407375655
        median_diff_a_minus_b: -0.08412152528762817
        bootstrap_95ci_low: -0.2258910232273241
        bootstrap_95ci_high: -0.07411802958945435
        wilcoxon_statistic: 3933.0
        wilcoxon_p_value: 0.0011746869927797988
      terminal_error_cm:
        a_mean: 1.8784013746182124
        b_mean: 2.55348394036293
        mean_diff_a_minus_b: -0.6750825657447179
        median_diff_a_minus_b: -0.6707776188850403
        bootstrap_95ci_low: -0.9120843000411988
        bootstrap_95ci_high: -0.4383988446195925
        wilcoxon_statistic: 2983.0
        wilcoxon_p_value: 4.972168909158052e-07
      joint_accel_ddq:
        a_mean: 0.007518036848244568
        b_mean: 0.010518893695746859
        mean_diff_a_minus_b: -0.003000856847502291
        median_diff_a_minus_b: -0.001022176817059517
        bootstrap_95ci_low: -0.0038555226682607706
        bootstrap_95ci_high: -0.0021878088211718335
        wilcoxon_statistic: 2681.0
        wilcoxon_p_value: 2.218867164018549e-08
    SPWM_Stage4b_vs_Stage4a:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 37.333333333333336
        b_success_pct: 29.333333333333332
        delta_pp: 8.000000000000002
        n11_both_pass: 29
        n10_a_only: 27
        n01_b_only: 15
        n00_both_fail: 79
        discordant_pairs: 42
        exact_mcnemar_p_value: 0.08842954698775429
      min_placement_error_cm:
        a_mean: 0.685034571836392
        b_mean: 0.7516748813291391
        mean_diff_a_minus_b: -0.06664030949274699
        median_diff_a_minus_b: -0.024941235780715942
        bootstrap_95ci_low: -0.11789465303098162
        bootstrap_95ci_high: -0.015394586070130284
        wilcoxon_statistic: 4376.0
        wilcoxon_p_value: 0.015787901443795212
      terminal_error_cm:
        a_mean: 1.8784013746182124
        b_mean: 2.1659941053390503
        mean_diff_a_minus_b: -0.2875927307208379
        median_diff_a_minus_b: -0.3043137788772583
        bootstrap_95ci_low: -0.40785269772509736
        bootstrap_95ci_high: -0.16818487958113354
        wilcoxon_statistic: 3223.0
        wilcoxon_p_value: 4.714971920563763e-06
      joint_accel_ddq:
        a_mean: 0.007518036848244568
        b_mean: 0.007335950618920227
        mean_diff_a_minus_b: 0.00018208622932434083
        median_diff_a_minus_b: 0.00018714368343353271
        bootstrap_95ci_low: 6.081619707401842e-05
        bootstrap_95ci_high: 0.0003031079185505707
        wilcoxon_statistic: 4005.0
        wilcoxon_p_value: 0.0018717164260159144
  Actuator Drift (0.80x Friction):
    SPWM_vs_Deep_GRU:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 59.333333333333336
        b_success_pct: 48.0
        delta_pp: 11.33333333333334
        n11_both_pass: 51
        n10_a_only: 38
        n01_b_only: 21
        n00_both_fail: 40
        discordant_pairs: 59
        exact_mcnemar_p_value: 0.036343179957053884
      min_placement_error_cm:
        a_mean: 0.6582395421961943
        b_mean: 1.1672246251503626
        mean_diff_a_minus_b: -0.5089850829541683
        median_diff_a_minus_b: -0.5184522867202759
        bootstrap_95ci_low: -0.6425488980213802
        bootstrap_95ci_high: -0.3836849961181482
        wilcoxon_statistic: 1784.0
        wilcoxon_p_value: 3.413383643153852e-13
      terminal_error_cm:
        a_mean: 1.796218809088071
        b_mean: 2.1399202503760657
        mean_diff_a_minus_b: -0.3437014412879944
        median_diff_a_minus_b: -0.3806838393211365
        bootstrap_95ci_low: -0.6195513566037019
        bootstrap_95ci_high: -0.08783943347632887
        wilcoxon_statistic: 4573.0
        wilcoxon_p_value: 0.04093745575515264
      joint_accel_ddq:
        a_mean: 0.0077071246939400834
        b_mean: 0.00557035542326048
        mean_diff_a_minus_b: 0.002136769270679603
        median_diff_a_minus_b: 0.002777309622615576
        bootstrap_95ci_low: 0.0016539459014117406
        bootstrap_95ci_high: 0.0026023002968868243
        wilcoxon_statistic: 1837.0
        wilcoxon_p_value: 7.096956571958235e-13
    SPWM_vs_Deep_GRU_Open_Loop:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 59.333333333333336
        b_success_pct: 61.33333333333333
        delta_pp: -1.9999999999999907
        n11_both_pass: 62
        n10_a_only: 27
        n01_b_only: 30
        n00_both_fail: 31
        discordant_pairs: 57
        exact_mcnemar_p_value: 0.7913664277791806
      min_placement_error_cm:
        a_mean: 0.6582395421961943
        b_mean: 1.1049833955367405
        mean_diff_a_minus_b: -0.4467438533405463
        median_diff_a_minus_b: -0.4070706069469452
        bootstrap_95ci_low: -0.5765988228122393
        bootstrap_95ci_high: -0.3239287467673421
        wilcoxon_statistic: 2111.0
        wilcoxon_p_value: 2.6744665561711976e-11
      terminal_error_cm:
        a_mean: 1.796218809088071
        b_mean: 1.896926089823246
        mean_diff_a_minus_b: -0.10070728073517482
        median_diff_a_minus_b: -0.021007537841796875
        bootstrap_95ci_low: -0.3787783388644457
        bootstrap_95ci_high: 0.15212272428721185
        wilcoxon_statistic: 5634.0
        wilcoxon_p_value: 0.9573551820576037
      joint_accel_ddq:
        a_mean: 0.0077071246939400834
        b_mean: 0.005389489956821004
        mean_diff_a_minus_b: 0.0023176347371190787
        median_diff_a_minus_b: 0.0027745782863348722
        bootstrap_95ci_low: 0.0018443434641812926
        bootstrap_95ci_high: 0.0027801799168810245
        wilcoxon_statistic: 1600.0
        wilcoxon_p_value: 2.4934401095551134e-14
    SPWM_vs_ANN_Rate:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 59.333333333333336
        b_success_pct: 26.0
        delta_pp: 33.333333333333336
        n11_both_pass: 30
        n10_a_only: 59
        n01_b_only: 9
        n00_both_fail: 52
        discordant_pairs: 68
        exact_mcnemar_p_value: 3.914123197106857e-10
      min_placement_error_cm:
        a_mean: 0.6582395421961943
        b_mean: 0.7892685602108638
        mean_diff_a_minus_b: -0.13102901801466943
        median_diff_a_minus_b: -0.11397253721952438
        bootstrap_95ci_low: -0.20270899899676442
        bootstrap_95ci_high: -0.06081922894467915
        wilcoxon_statistic: 3745.0
        wilcoxon_p_value: 0.00032105693869002855
      terminal_error_cm:
        a_mean: 1.796218809088071
        b_mean: 2.3526856576402984
        mean_diff_a_minus_b: -0.5564668485522271
        median_diff_a_minus_b: -0.4190896451473236
        bootstrap_95ci_low: -0.7869873042205969
        bootstrap_95ci_high: -0.3316027313967548
        wilcoxon_statistic: 3304.0
        wilcoxon_p_value: 9.639279111936175e-06
      joint_accel_ddq:
        a_mean: 0.0077071246939400834
        b_mean: 0.010879411837086081
        mean_diff_a_minus_b: -0.0031722871431459983
        median_diff_a_minus_b: -0.0011953517096117139
        bootstrap_95ci_low: -0.0041443575664889066
        bootstrap_95ci_high: -0.002252152658727331
        wilcoxon_statistic: 2871.0
        wilcoxon_p_value: 1.6274646080436564e-07
    SPWM_Stage4b_vs_Stage4a:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 59.333333333333336
        b_success_pct: 58.666666666666664
        delta_pp: 0.666666666666671
        n11_both_pass: 71
        n10_a_only: 18
        n01_b_only: 17
        n00_both_fail: 44
        discordant_pairs: 35
        exact_mcnemar_p_value: 1.0
      min_placement_error_cm:
        a_mean: 0.6582395421961943
        b_mean: 0.6469046146670977
        mean_diff_a_minus_b: 0.011334927529096603
        median_diff_a_minus_b: -0.007075205445289612
        bootstrap_95ci_low: -0.03726429552584887
        bootstrap_95ci_high: 0.058636130573848866
        wilcoxon_statistic: 5382.0
        wilcoxon_p_value: 0.5986900827232191
      terminal_error_cm:
        a_mean: 1.796218809088071
        b_mean: 1.9031913286447526
        mean_diff_a_minus_b: -0.10697251955668131
        median_diff_a_minus_b: -0.024534881114959717
        bootstrap_95ci_low: -0.233179278443257
        bootstrap_95ci_high: 0.017519372398654566
        wilcoxon_statistic: 4803.0
        wilcoxon_p_value: 0.1068253880514642
      joint_accel_ddq:
        a_mean: 0.0077071246939400834
        b_mean: 0.007568178546304504
        mean_diff_a_minus_b: 0.00013894614763557912
        median_diff_a_minus_b: 0.00020575732924044132
        bootstrap_95ci_low: -9.603838009449342e-06
        bootstrap_95ci_high: 0.0002843442365992812
        wilcoxon_statistic: 4512.0
        wilcoxon_p_value: 0.030880162958765195
  Actuator Drift (1.20x Friction):
    SPWM_vs_Deep_GRU:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 52.0
        b_success_pct: 37.333333333333336
        delta_pp: 14.666666666666666
        n11_both_pass: 41
        n10_a_only: 37
        n01_b_only: 15
        n00_both_fail: 57
        discordant_pairs: 52
        exact_mcnemar_p_value: 0.003185253447776759
      min_placement_error_cm:
        a_mean: 0.682768868903319
        b_mean: 1.206550747603178
        mean_diff_a_minus_b: -0.523781878699859
        median_diff_a_minus_b: -0.4647505171597004
        bootstrap_95ci_low: -0.664246913475295
        bootstrap_95ci_high: -0.39070524759714803
        wilcoxon_statistic: 1887.0
        wilcoxon_p_value: 1.4031287619735646e-12
      terminal_error_cm:
        a_mean: 1.7442008074124653
        b_mean: 2.2230766961971917
        mean_diff_a_minus_b: -0.4788758887847265
        median_diff_a_minus_b: -0.45493337512016296
        bootstrap_95ci_low: -0.7718973216414451
        bootstrap_95ci_high: -0.21735636745393278
        wilcoxon_statistic: 3950.0
        wilcoxon_p_value: 0.0013132880214998884
      joint_accel_ddq:
        a_mean: 0.00702453780764093
        b_mean: 0.0050232797504092255
        mean_diff_a_minus_b: 0.0020012580572317043
        median_diff_a_minus_b: 0.002208491030614823
        bootstrap_95ci_low: 0.0016106153561268003
        bootstrap_95ci_high: 0.0023799899014217466
        wilcoxon_statistic: 1385.0
        wilcoxon_p_value: 1.0101909060693023e-15
    SPWM_vs_Deep_GRU_Open_Loop:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 52.0
        b_success_pct: 50.0
        delta_pp: 2.0000000000000018
        n11_both_pass: 58
        n10_a_only: 20
        n01_b_only: 17
        n00_both_fail: 55
        discordant_pairs: 37
        exact_mcnemar_p_value: 0.7428293587290682
      min_placement_error_cm:
        a_mean: 0.682768868903319
        b_mean: 1.1484926308194796
        mean_diff_a_minus_b: -0.4657237619161606
        median_diff_a_minus_b: -0.40745823085308075
        bootstrap_95ci_low: -0.6047387815080584
        bootstrap_95ci_high: -0.3333178703524173
        wilcoxon_statistic: 2124.0
        wilcoxon_p_value: 3.156611976305518e-11
      terminal_error_cm:
        a_mean: 1.7442008074124653
        b_mean: 2.0250119084119795
        mean_diff_a_minus_b: -0.2808111009995143
        median_diff_a_minus_b: -0.1017906665802002
        bootstrap_95ci_low: -0.5695335443466902
        bootstrap_95ci_high: -0.015451274504264222
        wilcoxon_statistic: 4988.0
        wilcoxon_p_value: 0.20568371957833986
      joint_accel_ddq:
        a_mean: 0.00702453780764093
        b_mean: 0.004866747193348905
        mean_diff_a_minus_b: 0.0021577906142920254
        median_diff_a_minus_b: 0.00238120520953089
        bootstrap_95ci_low: 0.0017736988523586964
        bootstrap_95ci_high: 0.002532069858512841
        wilcoxon_statistic: 1209.0
        wilcoxon_p_value: 6.497283883486784e-17
    SPWM_vs_ANN_Rate:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 52.0
        b_success_pct: 28.000000000000004
        delta_pp: 24.0
        n11_both_pass: 31
        n10_a_only: 47
        n01_b_only: 11
        n00_both_fail: 61
        discordant_pairs: 58
        exact_mcnemar_p_value: 2.0315945360449565e-06
      min_placement_error_cm:
        a_mean: 0.682768868903319
        b_mean: 0.8240972837309043
        mean_diff_a_minus_b: -0.1413284148275852
        median_diff_a_minus_b: -0.11378926038742065
        bootstrap_95ci_low: -0.21644715130825837
        bootstrap_95ci_high: -0.06733897340173527
        wilcoxon_statistic: 3832.0
        wilcoxon_p_value: 0.0005937436541529531
      terminal_error_cm:
        a_mean: 1.7442008074124653
        b_mean: 2.524257813890775
        mean_diff_a_minus_b: -0.7800570064783097
        median_diff_a_minus_b: -0.6263233423233032
        bootstrap_95ci_low: -1.0041603128661711
        bootstrap_95ci_high: -0.5638519488672417
        wilcoxon_statistic: 2470.0
        wilcoxon_p_value: 2.099771562842506e-09
      joint_accel_ddq:
        a_mean: 0.00702453780764093
        b_mean: 0.00967907981481403
        mean_diff_a_minus_b: -0.0026545420071731013
        median_diff_a_minus_b: -0.0009899146389216185
        bootstrap_95ci_low: -0.0034374752808362247
        bootstrap_95ci_high: -0.001913013813008244
        wilcoxon_statistic: 2760.0
        wilcoxon_p_value: 5.157738135049647e-08
    SPWM_Stage4b_vs_Stage4a:
      grasp_success_mcnemar:
        n_total: 150
        a_success_pct: 52.0
        b_success_pct: 46.0
        delta_pp: 6.0
        n11_both_pass: 54
        n10_a_only: 24
        n01_b_only: 15
        n00_both_fail: 57
        discordant_pairs: 39
        exact_mcnemar_p_value: 0.19959086691960698
      min_placement_error_cm:
        a_mean: 0.682768868903319
        b_mean: 0.7090835379312436
        mean_diff_a_minus_b: -0.026314669027924537
        median_diff_a_minus_b: -0.01625010371208191
        bootstrap_95ci_low: -0.07541082390273611
        bootstrap_95ci_high: 0.02107272074433663
        wilcoxon_statistic: 5275.0
        wilcoxon_p_value: 0.467199738436596
      terminal_error_cm:
        a_mean: 1.7442008074124653
        b_mean: 1.9329436404009661
        mean_diff_a_minus_b: -0.1887428329885006
        median_diff_a_minus_b: -0.14942914247512817
        bootstrap_95ci_low: -0.31347576853384573
        bootstrap_95ci_high: -0.065094309553504
        wilcoxon_statistic: 4224.0
        wilcoxon_p_value: 0.0069554343626024836
      joint_accel_ddq:
        a_mean: 0.00702453780764093
        b_mean: 0.0069832093672206
        mean_diff_a_minus_b: 4.132844042032957e-05
        median_diff_a_minus_b: 5.012773908674717e-05
        bootstrap_95ci_low: -6.842259240026276e-05
        bootstrap_95ci_high: 0.00015009089012164617
        wilcoxon_statistic: 5190.0
        wilcoxon_p_value: 0.3753356830925394
table4_pooled_750_tests:
  SPWM_vs_Deep_GRU:
    grasp_success_mcnemar:
      n_total: 750
      a_success_pct: 52.400000000000006
      b_success_pct: 36.13333333333333
      delta_pp: 16.26666666666667
      n11_both_pass: 196
      n10_a_only: 197
      n01_b_only: 75
      n00_both_fail: 282
      discordant_pairs: 272
      exact_mcnemar_p_value: 8.336808622476402e-14
    min_placement_error_cm:
      a_mean: 0.6683668249994517
      b_mean: 1.3371980282614628
      mean_diff_a_minus_b: -0.6688312032620112
      median_diff_a_minus_b: -0.5793689638376236
      bootstrap_95ci_low: -0.7365145139314234
      bootstrap_95ci_high: -0.6025006368615975
      wilcoxon_statistic: 37257.0
      wilcoxon_p_value: 3.5846140169055796e-68
    terminal_error_cm:
      a_mean: 1.790144250512123
      b_mean: 2.2523138811985652
      mean_diff_a_minus_b: -0.46216963068644207
      median_diff_a_minus_b: -0.45800328254699707
      bootstrap_95ci_low: -0.5804045267015695
      bootstrap_95ci_high: -0.34731018290023014
      wilcoxon_statistic: 97928.0
      wilcoxon_p_value: 4.994375435143724e-13
    joint_accel_ddq:
      a_mean: 0.007359310942081114
      b_mean: 0.00536780218159159
      mean_diff_a_minus_b: 0.0019915087604895233
      median_diff_a_minus_b: 0.0023099754471331835
      bootstrap_95ci_low: 0.0018050046971649864
      bootstrap_95ci_high: 0.002170843570830766
      wilcoxon_statistic: 39374.0
      wilcoxon_p_value: 1.7317626807109048e-65
  SPWM_vs_Deep_GRU_Open_Loop:
    grasp_success_mcnemar:
      n_total: 750
      a_success_pct: 52.400000000000006
      b_success_pct: 48.8
      delta_pp: 3.600000000000003
      n11_both_pass: 261
      n10_a_only: 132
      n01_b_only: 105
      n00_both_fail: 252
      discordant_pairs: 237
      exact_mcnemar_p_value: 0.09103110566493622
    min_placement_error_cm:
      a_mean: 0.6683668249994517
      b_mean: 1.3070671977102757
      mean_diff_a_minus_b: -0.638700372710824
      median_diff_a_minus_b: -0.5437633991241455
      bootstrap_95ci_low: -0.7094255912650376
      bootstrap_95ci_high: -0.5691129832996676
      wilcoxon_statistic: 41798.0
      wilcoxon_p_value: 1.7544490129047396e-62
    terminal_error_cm:
      a_mean: 1.790144250512123
      b_mean: 2.0757776925961178
      mean_diff_a_minus_b: -0.28563344208399455
      median_diff_a_minus_b: -0.19021934270858765
      bootstrap_95ci_low: -0.4098255350962281
      bootstrap_95ci_high: -0.16620085454434158
      wilcoxon_statistic: 121476.0
      wilcoxon_p_value: 0.001122257330981634
    joint_accel_ddq:
      a_mean: 0.007359310942081114
      b_mean: 0.005222536648313204
      mean_diff_a_minus_b: 0.002136774293767909
      median_diff_a_minus_b: 0.0024525809567421675
      bootstrap_95ci_low: 0.001952779165476871
      bootstrap_95ci_high: 0.0023197333571850325
      wilcoxon_statistic: 35484.0
      wilcoxon_p_value: 1.8372166040453424e-70
  SPWM_vs_ANN_Rate:
    grasp_success_mcnemar:
      n_total: 750
      a_success_pct: 52.400000000000006
      b_success_pct: 27.066666666666666
      delta_pp: 25.333333333333336
      n11_both_pass: 146
      n10_a_only: 247
      n01_b_only: 57
      n00_both_fail: 300
      discordant_pairs: 304
      exact_mcnemar_p_value: 2.4014205446827736e-29
    min_placement_error_cm:
      a_mean: 0.6683668249994517
      b_mean: 0.815516968280077
      mean_diff_a_minus_b: -0.14715014328062534
      median_diff_a_minus_b: -0.10404635965824127
      bootstrap_95ci_low: -0.1799991046031316
      bootstrap_95ci_high: -0.11492146421459816
      wilcoxon_statistic: 91722.0
      wilcoxon_p_value: 1.327528707378949e-16
    terminal_error_cm:
      a_mean: 1.790144250512123
      b_mean: 2.491019529680411
      mean_diff_a_minus_b: -0.700875279168288
      median_diff_a_minus_b: -0.5910542607307434
      bootstrap_95ci_low: -0.8039333068321148
      bootstrap_95ci_high: -0.5978159401625395
      wilcoxon_statistic: 69849.0
      wilcoxon_p_value: 6.012652324424265e-33
    joint_accel_ddq:
      a_mean: 0.007359310942081114
      b_mean: 0.010270837771085402
      mean_diff_a_minus_b: -0.0029115268290042877
      median_diff_a_minus_b: -0.0010075995232909918
      bootstrap_95ci_low: -0.003290358992937642
      bootstrap_95ci_high: -0.002539450281353978
      wilcoxon_statistic: 70595.0
      wilcoxon_p_value: 2.7090891155666367e-32
  SPWM_Stage4b_vs_Stage4a:
    grasp_success_mcnemar:
      n_total: 750
      a_success_pct: 52.400000000000006
      b_success_pct: 47.199999999999996
      delta_pp: 5.200000000000005
      n11_both_pass: 279
      n10_a_only: 114
      n01_b_only: 75
      n00_both_fail: 282
      discordant_pairs: 189
      exact_mcnemar_p_value: 0.005566130513722023
    min_placement_error_cm:
      a_mean: 0.6683668249994517
      b_mean: 0.6922211537212133
      mean_diff_a_minus_b: -0.023854328721761704
      median_diff_a_minus_b: -0.015656739473342896
      bootstrap_95ci_low: -0.04531035812286039
      bootstrap_95ci_high: -0.0023875469417621756
      wilcoxon_statistic: 128540.0
      wilcoxon_p_value: 0.03866367830856564
    terminal_error_cm:
      a_mean: 1.790144250512123
      b_mean: 1.9794009126126766
      mean_diff_a_minus_b: -0.1892566621005535
      median_diff_a_minus_b: -0.15457376837730408
      bootstrap_95ci_low: -0.24251910685772696
      bootstrap_95ci_high: -0.13582948510423304
      wilcoxon_statistic: 102162.0
      wilcoxon_p_value: 7.411675181964443e-11
    joint_accel_ddq:
      a_mean: 0.007359310942081114
      b_mean: 0.007201974005748828
      mean_diff_a_minus_b: 0.00015733693633228541
      median_diff_a_minus_b: 0.0001784428022801876
      bootstrap_95ci_low: 0.00010064053585908066
      bootstrap_95ci_high: 0.0002142679228292157
      wilcoxon_statistic: 106744.0
      wilcoxon_p_value: 9.46337437451595e-09
```

### `results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json`
> Table 1 N=400 open-loop horizon metrics (H in {1, 5, 10, 25, 50, 100}) across SPWM, ANN-Rate, Continuous RSSM, Equalized Deep GRU (3 seeds each), and Continuous ConvLSTM (Seed 42) [100-step curve arrays pruned]

```yaml
SPWM-v0.12.4:
  n_test: 400
  seeds: [42,101,2024]
  parameter_count: 392141
  per_seed:
    42:
      n_test: 400
      position_mse_per_horizon: {1:8.674251148477197e-05,5:0.00040534260915592313,10:0.0003098173183389008,25:0.0006500856834463775,50:0.0016922662034630775,100:0.0010082792723551393}
      position_mse_std_per_horizon: {1:4.719480057246983e-05,5:0.0001557016948936507,10:0.00044764194171875715,25:0.0013358427677303553,50:0.0070403339341282845,100:0.002674652496352792}
      velocity_mse_per_horizon: {1:0.004339912906289101,5:0.014625606127083302,10:0.00648669945076108,25:0.014445437118411064,50:0.011318066157400608,100:0.005109479650855064}
      velocity_mse_std_per_horizon: {1:0.0016001049662008882,5:0.028761088848114014,10:0.010223829187452793,25:0.06807533651590347,50:0.02780551090836525,100:0.017456594854593277}
      position_error_per_horizon: {1:0.022084899246692657,5:0.04861848056316376,10:0.038034990429878235,25:0.052920710295438766,50:0.07304434478282928,100:0.060770321637392044}
      position_error_std_per_horizon: {1:0.005719465669244528,5:0.008264330215752125,10:0.020303772762417793,25:0.03316493332386017,50:0.06941268593072891,100:0.04854527860879898}
      overall_l2_mean: 0.06342654675245285
      parameter_count: 392141
      active_inference_params: 317900
    101:
      n_test: 400
      position_mse_per_horizon: {1:0.00010657403618097305,5:0.0006866121548227966,10:0.00036875001387670636,25:0.0007413667626678944,50:0.0015444345772266388,100:0.0011220521992072463}
      position_mse_std_per_horizon: {1:0.00012227972911205143,5:0.0004022310604341328,10:0.000336018274538219,25:0.001497032237239182,50:0.0071243951097130775,100:0.002621327992528677}
      velocity_mse_per_horizon: {1:0.0013943713856860995,5:0.017523793503642082,10:0.005611678585410118,25:0.012427552603185177,50:0.01138352882117033,100:0.005562187638133764}
      velocity_mse_std_per_horizon: {1:0.00046143803047016263,5:0.038272675126791,10:0.007207134738564491,25:0.06805025786161423,50:0.027461733669042587,100:0.017889250069856644}
      position_error_per_horizon: {1:0.022343559190630913,5:0.06108035147190094,10:0.04446405917406082,25:0.05714629963040352,50:0.06401348859071732,100:0.06556588411331177}
      position_error_std_per_horizon: {1:0.01184101216495037,5:0.019719630479812622,10:0.015344297513365746,25:0.03438751399517059,50:0.07189492881298065,100:0.04932978376746178}
      overall_l2_mean: 0.06031050905585289
      parameter_count: 392141
      active_inference_params: 317900
    2024:
      n_test: 400
      position_mse_per_horizon: {1:9.630322165321559e-05,5:0.0013287101173773408,10:0.0003658466739580035,25:0.0005578443524427712,50:0.0015172521816566586,100:0.0010348487412557006}
      position_mse_std_per_horizon: {1:0.0001044736200128682,5:0.0005860863602720201,10:0.0004746657214127481,25:0.0013088773703202605,50:0.006924765650182962,100:0.0026327043306082487}
      velocity_mse_per_horizon: {1:0.0014251053798943758,5:0.012802442535758018,10:0.006371370516717434,25:0.012370696291327477,50:0.010321654379367828,100:0.005026123486459255}
      velocity_mse_std_per_horizon: {1:0.0007965425029397011,5:0.02698654867708683,10:0.012141585350036621,25:0.06850029528141022,50:0.029291704297065735,100:0.01790722645819187}
      position_error_per_horizon: {1:0.02138928323984146,5:0.08660850673913956,10:0.0425393208861351,25:0.04619200527667999,50:0.06270530819892883,100:0.06303542107343674}
      position_error_std_per_horizon: {1:0.01096895057708025,5:0.02170778438448906,10:0.0196338202804327,25:0.034833379089832306,50:0.07191354781389236,100:0.04728243127465248}
      overall_l2_mean: 0.05741070583462715
      parameter_count: 392141
      active_inference_params: 317900
  position_mse_per_horizon: {1:9.65399231063202e-05,5:0.0008068882937853535,10:0.0003481380020578702,25:0.0006497655995190144,50:0.0015846509874487917,100:0.001055060070939362}
  position_mse_std_per_horizon: {1:9.131604989912982e-05,5:0.00038133970519993454,10:0.0004194419792232414,25:0.0013805841250965993,50:0.007029831564674775,100:0.002642894939829906}
  position_mse_seed_std_per_horizon: {1:9.91788100490396e-06,5:0.0004732881268451203,10:3.321842028435202e-05,25:9.176162380864897e-05,50:9.418331431618755e-05,100:5.95184266157126e-05}
  velocity_mse_per_horizon: {1:0.0023864632239565253,5:0.0149839473888278,10:0.006156582850962877,25:0.013081228670974573,50:0.01100774978597959,100:0.005232596925149362}
  velocity_mse_std_per_horizon: {1:0.0009526951665369173,5:0.03134010421733061,10:0.009857516425351301,25:0.06820862988630931,50:0.028186316291491192,100:0.017751023794213932}
  velocity_mse_seed_std_per_horizon: {1:0.0016918068420047037,5:0.002380986158167751,10:0.0004754110692023323,25:0.0011817811455985948,50:0.0005950769028598527,100:0.00028846072713607063}
  position_error_per_horizon: {1:0.021939247225721676,5:0.06543577959140141,10:0.04167945683002472,25:0.05208633840084076,50:0.0665877138574918,100:0.06312387560804684}
  position_error_std_per_horizon: {1:0.009509809470425049,5:0.0165639150266846,10:0.01842729685207208,25:0.034128608802954354,50:0.07107372085253398,100:0.04838583121697108}
  position_error_seed_std_per_horizon: {1:0.0004935296657481455,5:0.019365893673955078,10:0.0032996599636325127,25:0.005524606188759167,50:0.005629733223153931,100:0.002399004589122777}
  active_inference_params: 317900
  overall_l2_mean: 0.060382587214310966
  overall_l2_seed_std: 0.003008568086788384
ANN-Rate:
  n_test: 400
  seeds: [42,101,2024]
  parameter_count: 392141
  per_seed:
    42:
      n_test: 400
      position_mse_per_horizon: {1:7.918400660855696e-05,5:0.00043358831317164004,10:0.0001987912692129612,25:0.0007774148834869266,50:0.0015463359886780381,100:0.0010256646201014519}
      position_mse_std_per_horizon: {1:2.8769904020009562e-05,5:0.00018647164688445628,10:0.00017886310524772853,25:0.0014398947823792696,50:0.007271480746567249,100:0.0026568174362182617}
      velocity_mse_per_horizon: {1:0.0006604843074455857,5:0.013007931411266327,10:0.006980179343372583,25:0.014510673470795155,50:0.010963086038827896,100:0.005426160525530577}
      velocity_mse_std_per_horizon: {1:0.00016364172915928066,5:0.008970498107373714,10:0.015061616897583008,25:0.06765183806419373,50:0.028017833828926086,100:0.018330955877900124}
      position_error_per_horizon: {1:0.021442251279950142,5:0.04933803901076317,10:0.03250069171190262,25:0.05957674980163574,50:0.06269929558038712,100:0.061622295528650284}
      position_error_std_per_horizon: {1:0.0039158472791314125,5:0.012933976016938686,10:0.011681294068694115,25:0.03339311480522156,50:0.07312191277742386,100:0.04854565113782883}
      overall_l2_mean: 0.058773357421159744
      parameter_count: 392141
      active_inference_params: 317900
    101:
      n_test: 400
      position_mse_per_horizon: {1:0.00018971927056554705,5:0.0003605217207223177,10:0.00038008068804629147,25:0.0008485958678647876,50:0.0016554672038182616,100:0.0014536791713908315}
      position_mse_std_per_horizon: {1:8.142468868754804e-05,5:0.00016098110063467175,10:0.0003232387243770063,25:0.0013271154602989554,50:0.007410733960568905,100:0.0026119404938071966}
      velocity_mse_per_horizon: {1:0.0010046332608908415,5:0.04851618781685829,10:0.00685772905126214,25:0.013944825157523155,50:0.012385320849716663,100:0.006137744057923555}
      velocity_mse_std_per_horizon: {1:0.00023090846661943942,5:0.023357201367616653,10:0.014599486254155636,25:0.06713799387216568,50:0.02916296012699604,100:0.01800992153584957}
      position_error_per_horizon: {1:0.03292554244399071,5:0.04498283565044403,10:0.044945698231458664,25:0.06444153189659119,50:0.06753727793693542,100:0.07961069792509079}
      position_error_std_per_horizon: {1:0.007363721262663603,5:0.011818420141935349,10:0.016135934740304947,25:0.030640900135040283,50:0.07329065352678299,100:0.04882838949561119}
      overall_l2_mean: 0.06129788979887962
      parameter_count: 392141
      active_inference_params: 317900
    2024:
      n_test: 400
      position_mse_per_horizon: {1:0.00019649116438813508,5:0.00039113283855840564,10:0.0003346536250319332,25:0.0008827604469843209,50:0.0017344646621495485,100:0.0010656178928911686}
      position_mse_std_per_horizon: {1:0.00010376438876846805,5:0.00017156449030153453,10:0.0002732907305471599,25:0.001620567636564374,50:0.007210264913737774,100:0.0025897708255797625}
      velocity_mse_per_horizon: {1:0.0012671112781390548,5:0.045591145753860474,10:0.006349314469844103,25:0.014795630238950253,50:0.012289712205529213,100:0.005741215776652098}
      velocity_mse_std_per_horizon: {1:0.0001024889133987017,5:0.018760712817311287,10:0.010868506506085396,25:0.06979437917470932,50:0.029133573174476624,100:0.018003519624471664}
      position_error_per_horizon: {1:0.03298592194914818,5:0.04679396003484726,10:0.042625781148672104,25:0.061450276523828506,50:0.07019175589084625,100:0.06443637609481812}
      position_error_std_per_horizon: {1:0.009532880038022995,5:0.012534829787909985,10:0.013819003477692604,25:0.03899264335632324,50:0.07402638345956802,100:0.04734617844223976}
      overall_l2_mean: 0.06253445148468018
      parameter_count: 392141
      active_inference_params: 317900
  position_mse_per_horizon: {1:0.00015513148052074635,5:0.00039508095748412114,10:0.0003045085274303953,25:0.0008362570661120117,50:0.0016454226182152827,100:0.001181653894794484}
  position_mse_std_per_horizon: {1:7.131966049200855e-05,5:0.00017300574594022086,10:0.00025846418672396493,25:0.001462525959747533,50:0.007297493206957976,100:0.0026195095852017403}
  position_mse_seed_std_per_horizon: {1:6.585953789481156e-05,5:3.669294844145857e-05,10:9.432925594578994e-05,25:5.374575758761443e-05,50:9.446570658439615e-05,100:0.00023642626616377017}
  velocity_mse_per_horizon: {1:0.0009774096154918273,5:0.03570508832732836,10:0.006729074288159609,25:0.014417042955756187,50:0.011879373031357924,100:0.005768373453368743}
  velocity_mse_std_per_horizon: {1:0.0001656797030591406,5:0.01702947076410055,10:0.013509869885941347,25:0.0681947370370229,50:0.028771455710132916,100:0.018114799012740452}
  velocity_mse_seed_std_per_horizon: {1:0.00030422839371891666,5:0.019710648564211015,10:0.00033453199879047865,25:0.0004330615737460311,50:0.0007949664412543672,100:0.00035656827599591875}
  position_error_per_horizon: {1:0.02911790522436301,5:0.04703827823201815,10:0.040024057030677795,25:0.06182285274068514,50:0.06680944313605626,100:0.0685564565161864}
  position_error_std_per_horizon: {1:0.006937482859939337,5:0.012429075315594673,10:0.013878744095563889,25:0.03434221943219503,50:0.07347964992125829,100:0.04824007302522659}
  position_error_seed_std_per_horizon: {1:0.006647379861791138,5:0.002187856853986431,10:0.006617875271381523,25:0.0024536984300999936,50:0.003798887731820916,100:0.009676102118258846}
  active_inference_params: 317900
  overall_l2_mean: 0.06086856623490652
  overall_l2_seed_std: 0.001916949707373432
Continuous RSSM:
  n_test: 400
  seeds: [42,101,2024]
  parameter_count: 380460
  per_seed:
    42:
      n_test: 400
      position_mse_per_horizon: {1:2.2063661162974313e-05,5:9.420973947271705e-05,10:0.00031403437606059015,25:0.0008159067947417498,50:0.0016975541366264224,100:0.0013903399230912328}
      position_mse_std_per_horizon: {1:3.963471499446314e-06,5:9.16668213903904e-05,10:0.0003905495104845613,25:0.001349463826045394,50:0.006731225643306971,100:0.0027804546989500523}
      velocity_mse_per_horizon: {1:0.0005160506698302925,5:0.018466511741280556,10:0.01503689680248499,25:0.018678074702620506,50:0.021837402135133743,100:0.02143263630568981}
      velocity_mse_std_per_horizon: {1:0.00019272186909802258,5:0.03378969430923462,10:0.02326388843357563,25:0.06908168643712997,50:0.035098034888505936,100:0.023902960121631622}
      position_error_per_horizon: {1:0.011463386937975883,5:0.02229641005396843,10:0.0388997346162796,25:0.06143658980727196,50:0.07276146858930588,100:0.07697229087352753}
      position_error_std_per_horizon: {1:0.0009862579172477126,5:0.008254001848399639,10:0.019261786714196205,25:0.03348112851381302,50:0.0699363574385643,100:0.04916609078645706}
      overall_l2_mean: 0.06333083659410477
      parameter_count: 380460
    101:
      n_test: 400
      position_mse_per_horizon: {1:8.215529669541866e-05,5:0.00011103424913017079,10:0.00028387978090904653,25:0.0008655569981783628,50:0.001734933815896511,100:0.0015106787905097008}
      position_mse_std_per_horizon: {1:8.075202458712738e-06,5:7.686603930778801e-05,10:0.0003137427265755832,25:0.0014106726739555597,50:0.006860995199531317,100:0.002764763543382287}
      velocity_mse_per_horizon: {1:0.000393129390431568,5:0.018857905641198158,10:0.018870759755373,25:0.021117882803082466,50:0.0235483068972826,100:0.022047914564609528}
      velocity_mse_std_per_horizon: {1:0.00017924248822964728,5:0.035433199256658554,10:0.03179612010717392,25:0.07052621245384216,50:0.0367245189845562,100:0.02574349381029606}
      position_error_per_horizon: {1:0.02217557467520237,5:0.024929767474532127,10:0.038022179156541824,25:0.06363818049430847,50:0.07386959344148636,100:0.0818834900856018}
      position_error_std_per_horizon: {1:0.0010842412011697888,5:0.006686719600111246,10:0.016049683094024658,25:0.03381603956222534,50:0.07037674635648727,100:0.04857127368450165}
      overall_l2_mean: 0.06463415175676346
      parameter_count: 380460
    2024:
      n_test: 400
      position_mse_per_horizon: {1:0.00010488614498171955,5:0.00013294491509441286,10:0.000395959650631994,25:0.0009463678579777479,50:0.001785421627573669,100:0.001666970900259912}
      position_mse_std_per_horizon: {1:1.6073785445769317e-05,5:0.00026270351372659206,10:0.0007350608939304948,25:0.0014478814555332065,50:0.0066442894749343395,100:0.0028185711707919836}
      velocity_mse_per_horizon: {1:0.003669383004307747,5:0.018771443516016006,10:0.015883563086390495,25:0.021422648802399635,50:0.022301437333226204,100:0.020432692021131516}
      velocity_mse_std_per_horizon: {1:0.0006319108651950955,5:0.043800048530101776,10:0.033365629613399506,25:0.07016664743423462,50:0.03567387908697128,100:0.023650331422686577}
      position_error_per_horizon: {1:0.025013625621795654,5:0.021677441895008087,10:0.037732381373643875,25:0.06671080738306046,50:0.07743774354457855,100:0.08730346709489822}
      position_error_std_per_horizon: {1:0.0019066949607804418,5:0.01810408942401409,10:0.030854905024170876,25:0.03504103794693947,50:0.06867258995771408,100:0.04878450185060501}
      overall_l2_mean: 0.06770292669534683
      parameter_count: 380460
  position_mse_per_horizon: {1:6.970170094670418e-05,5:0.0001127296345657669,10:0.0003312912692005436,25:0.0008759438836326202,50:0.001739303193365534,100:0.001522663204620282}
  position_mse_std_per_horizon: {1:9.370819801309457e-06,5:0.00014374545814159015,10:0.00047978437699687976,25:0.0014026726518447201,50:0.006745503439257543,100:0.0027879298043747744}
  position_mse_seed_std_per_horizon: {1:4.279263945798248e-05,5:1.942316159749303e-05,10:5.799848765192975e-05,25:6.584783821240204e-05,50:4.4096401054294876e-05,100:0.00013870434030161064}
  velocity_mse_per_horizon: {1:0.001526187688189869,5:0.01869862029949824,10:0.016597073214749496,25:0.02040620210270087,50:0.022562382121880848,100:0.02130441429714362}
  velocity_mse_std_per_horizon: {1:0.00033462507417425513,5:0.037674314031998314,10:0.029475212718049686,25:0.06992484877506892,50:0.03583214432001114,100:0.024432261784871418}
  velocity_mse_seed_std_per_horizon: {1:0.0018570788977597217,5:0.00020560815127609284,10:0.0020140627628837575,25:0.0015043399920783647,50:0.0008847982331189538,100:0.0008152095613071585}
  position_error_per_horizon: {1:0.01955086241165797,5:0.022967873141169548,10:0.0382180983821551,25:0.0639285258948803,50:0.07468960185845692,100:0.08205308268467586}
  position_error_std_per_horizon: {1:0.0013257313597326477,5:0.011014936957508326,10:0.022055458277463913,25:0.03411273534099261,50:0.06966189791758855,100:0.048840622107187905}
  position_error_seed_std_per_horizon: {1:0.007146263215619875,5:0.0017270067825320892,10:0.0006078376884471017,25:0.002649069288998305,50:0.002443603326494411,100:0.005167675663825986}
  overall_l2_mean: 0.06522263834873836
  overall_l2_seed_std: 0.002244667083343404
Deep GRU:
  n_test: 400
  seeds: [42,101,2024]
  parameter_count: 338868
  per_seed:
    42:
      n_test: 400
      position_mse_per_horizon: {1:2.4542090613977052e-05,5:0.00021902367006987333,10:0.0019723328296095133,25:0.0013728151097893715,50:0.0019572121091187,100:0.004653798881918192}
      position_mse_std_per_horizon: {1:1.4353059668792412e-05,5:0.00042984579340554774,10:0.003479565493762493,25:0.0017829389544203877,50:0.006524883676320314,100:0.0041227745823562145}
      velocity_mse_per_horizon: {1:0.002094642724841833,5:0.021876106038689613,10:0.016457831487059593,25:0.01365212444216013,50:0.013402590528130531,100:0.09914136677980423}
      velocity_mse_std_per_horizon: {1:0.0016062709037214518,5:0.049819689244031906,10:0.01903422735631466,25:0.06862213462591171,50:0.030039796605706215,100:0.047812338918447495}
      position_error_per_horizon: {1:0.011710223741829395,5:0.02823401428759098,10:0.08657421171665192,25:0.08041425049304962,50:0.08125118911266327,100:0.15600261092185974}
      position_error_std_per_horizon: {1:0.003181696403771639,5:0.022737249732017517,10:0.06587035208940506,25:0.04207659140229225,50:0.07170437276363373,100:0.05988302081823349}
      overall_l2_mean: 0.08895710855722427
      parameter_count: 338868
    101:
      n_test: 400
      position_mse_per_horizon: {1:2.3439408323611133e-05,5:0.00017956715601030737,10:0.0012532277032732964,25:0.001081736758351326,50:0.0019159243674948812,100:0.00423949770629406}
      position_mse_std_per_horizon: {1:1.703918314888142e-05,5:0.0003713626938406378,10:0.0019962964579463005,25:0.0015464599709957838,50:0.006341207306832075,100:0.004080161452293396}
      velocity_mse_per_horizon: {1:0.0018174861324951053,5:0.02370626851916313,10:0.02111205644905567,25:0.014078030362725258,50:0.013050921261310577,100:0.0912385955452919}
      velocity_mse_std_per_horizon: {1:0.001223776489496231,5:0.045546598732471466,10:0.020694399252533913,25:0.06875663250684738,50:0.030163472518324852,100:0.052103668451309204}
      position_error_per_horizon: {1:0.01123877614736557,5:0.025826405733823776,10:0.07329756021499634,25:0.07052647322416306,50:0.08197269588708878,100:0.14699159562587738}
      position_error_std_per_horizon: {1:0.003785015782341361,5:0.020258326083421707,10:0.04633394628763199,25:0.03894146531820297,50:0.06910878419876099,100:0.06189066544175148}
      overall_l2_mean: 0.08914615958929062
      parameter_count: 338868
    2024:
      n_test: 400
      position_mse_per_horizon: {1:3.842426303890534e-05,5:0.00020339724142104387,10:0.001175960642285645,25:0.0010834869462996721,50:0.001962520182132721,100:0.0051902965642511845}
      position_mse_std_per_horizon: {1:3.0613755370723084e-05,5:0.00032832121360115707,10:0.0018107081996276975,25:0.001689327065832913,50:0.006606964394450188,100:0.004954804200679064}
      velocity_mse_per_horizon: {1:0.0021718856878578663,5:0.02230638451874256,10:0.01799813285470009,25:0.013865874148905277,50:0.013516302220523357,100:0.07110939174890518}
      velocity_mse_std_per_horizon: {1:0.0021509325597435236,5:0.04418591782450676,10:0.021508410573005676,25:0.06727899610996246,50:0.030661223456263542,100:0.037223707884550095}
      position_error_per_horizon: {1:0.013924850150942802,5:0.029514361172914505,10:0.0710960403084755,25:0.07031835615634918,50:0.08257610350847244,100:0.16136150062084198}
      position_error_std_per_horizon: {1:0.0060534393414855,5:0.018689194694161415,10:0.044733840972185135,25:0.03944934904575348,50:0.07040107250213623,100:0.07144398987293243}
      overall_l2_mean: 0.08897868543863297
      parameter_count: 338868
  position_mse_per_horizon: {1:2.8801920658831175e-05,5:0.00020066268916707486,10:0.0014671737250561516,25:0.0011793462714801233,50:0.0019452188862487674,100:0.004694531050821145}
  position_mse_std_per_horizon: {1:2.0668666062798973e-05,5:0.0003765099002824475,10:0.0024288567171121636,25:0.0016729086637496948,50:0.006491018459200859,100:0.004385913411776225}
  position_mse_seed_std_per_horizon: {1:8.35141195953715e-06,5:1.986988820943507e-05,10:0.0004391831512743664,25:0.00016755121407202987,50:2.550824438386319e-05,100:0.0004767063553811688}
  velocity_mse_per_horizon: {1:0.0020280048483982682,5:0.0226295863588651,10:0.01852267359693845,25:0.013865342984596888,50:0.013323271336654821,100:0.0871631180246671}
  velocity_mse_std_per_horizon: {1:0.0016603266509870689,5:0.046517401933670044,10:0.020412345727284748,25:0.06821925441424052,50:0.030288164193431538,100:0.045713238418102264}
  velocity_mse_seed_std_per_horizon: {1:0.00018636044683089688,5:0.0009569316842529526,10:0.0023710355842791204,25:0.00021295345710917497,50:0.00024261803292773183,100:0.014453547792811128}
  position_error_per_horizon: {1:0.01229128334671259,5:0.027858260398109753,10:0.07698927074670792,25:0.07375302662452062,50:0.0819333295027415,100:0.1547852357228597}
  position_error_std_per_horizon: {1:0.0043400505091995,5:0.02056159016986688,10:0.052312713116407394,25:0.0401558019220829,50:0.07040474315484364,100:0.0644058920443058}
  position_error_seed_std_per_horizon: {1:0.0014342144492695697,5:0.0018724708460413808,10:0.008373469563011809,25:0.005769727528096472,50:0.0006633338700971255,100:0.00726188984854717}
  overall_l2_mean: 0.08902731786171596
  overall_l2_seed_std: 0.0001034838519409168
Continuous ConvLSTM:
  n_test: 400
  position_mse_per_horizon: {1:2.1441708668135107e-05,5:7.792786345817149e-05,10:0.00011915400682482868,25:0.0005929369363002479,50:0.0014975055819377303,100:0.0070694806054234505}
  position_mse_std_per_horizon: {1:7.309350621653721e-06,5:6.898444553371519e-05,10:0.0001360190217383206,25:0.0013037155149504542,50:0.006751906592398882,100:0.004279767628759146}
  velocity_mse_per_horizon: {1:0.0014696833677589893,5:0.01790624111890793,10:0.005532163195312023,25:0.012077036313712597,50:0.010949527844786644,100:0.33696478605270386}
  velocity_mse_std_per_horizon: {1:0.00039774991455487907,5:0.03252099081873894,10:0.00845268089324236,25:0.06773145496845245,50:0.030475839972496033,100:0.2892436981201172}
  position_error_per_horizon: {1:0.011174989864230156,5:0.020498191937804222,10:0.024150032550096512,25:0.04663147032260895,50:0.06240079924464226,100:0.19661499559879303}
  position_error_std_per_horizon: {1:0.0019416138529777527,5:0.006884132046252489,10:0.011476059444248676,25:0.03719042241573334,50:0.07135245203971863,100:0.06131419911980629}
  overall_l2_mean: 0.06597094982862473
  parameter_count: 296892
```

### `results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json`
> Seed 42 C6b->F4b contact stabilization parity (max_phase0_weight_diff=0.0, ALIF firing rate, offline val metrics)

```yaml
seed: 42
output_dir: results/spwm_v0_12_4_train_m1
elapsed_sec: 475.92869125003926
c6b_best_epoch: 50
c6b_best_score: 4.308372224215418
f4b_best_epoch: 30
f4b_best_score: 4.387307022698224
parity: {max_phase0_weight_diff:0.0,mean_alif_firing_rate:0.1225762665271759,total_params:392141,trainable_params:224993,frozen_params:167148}
offline_val:
  t2_ol:
    max_h: 100
    cumulative:
      1: {pos_mse:0.00010622985428199172,vel_mse:0.0006466879276558757,ee_pos_cm:0.2076876014471054,rot_rad:0.012094147503376007}
      5: {pos_mse:0.00012087353388778865,vel_mse:0.0010753803653642535,ee_pos_cm:0.19305887818336487,rot_rad:0.009663300588726997}
      10: {pos_mse:0.00013442279305309057,vel_mse:0.002699121367186308,ee_pos_cm:0.21024909615516663,rot_rad:0.008868546225130558}
      20: {pos_mse:0.00020975466759409755,vel_mse:0.006439708638936281,ee_pos_cm:0.37151771783828735,rot_rad:0.012420045211911201}
      100: {pos_mse:0.0010137936333194375,vel_mse:0.007884452119469643,ee_pos_cm:1.086161732673645,rot_rad:0.04008994624018669}
    critic_mean: 0.0018133597914129496
    critic_std: 0.027466310188174248
  t2_ap:
    max_h: 100
    cumulative:
      1: {pos_mse:0.00010622985428199172,vel_mse:0.0006466879276558757,ee_pos_cm:0.2076876014471054,rot_rad:0.012094147503376007}
      5: {pos_mse:0.00012087353388778865,vel_mse:0.0010753803653642535,ee_pos_cm:0.19305887818336487,rot_rad:0.009663300588726997}
      10: {pos_mse:0.00013442279305309057,vel_mse:0.002699121367186308,ee_pos_cm:0.21024909615516663,rot_rad:0.008868546225130558}
      20: {pos_mse:0.00042488580220378935,vel_mse:0.008370082825422287,ee_pos_cm:0.47929584980010986,rot_rad:0.01617291383445263}
      100: {pos_mse:0.005598145071417093,vel_mse:0.06369907408952713,ee_pos_cm:3.3137459754943848,rot_rad:0.12277692556381226}
    critic_mean: 0.04725804924964905
    critic_std: 0.03800831362605095
  t15_ol:
    max_h: 20
    cumulative:
      1: {pos_mse:0.0007911468856036663,vel_mse:0.017936594784259796,ee_pos_cm:0.9327877163887024,rot_rad:0.025175409391522408}
      5: {pos_mse:0.000730610394384712,vel_mse:0.020772408694028854,ee_pos_cm:0.9008035063743591,rot_rad:0.02621457725763321}
      10: {pos_mse:0.0006738701486028731,vel_mse:0.015368854627013206,ee_pos_cm:0.9132382869720459,rot_rad:0.02626834064722061}
      20: {pos_mse:0.000796908454503864,vel_mse:0.012172401882708073,ee_pos_cm:1.0707091093063354,rot_rad:0.030223941430449486}
    critic_mean: 0.036142732948064804
    critic_std: 0.051931366324424744
  cw_ol:
    pos_mse: 0.0012468770146369934
    vel_mse: 0.02368149906396866
    ee_pos_cm: 1.5579618215560913
    rot_rad: 0.03964732959866524
    per_joint_vel_mse: [0.009306865744292736,0.007495354861021042,0.007047032006084919,0.1114255040884018,0.003331780666485429,0.0034824595786631107]
    q5_vel_mse: 0.0034824595786631107
    critic_mean: 0.10402046144008636
    critic_std: 0.035607729107141495
    critic_corr: 0.47980281710624695
  cw_ap:
    pos_mse: 0.0017393770394846797
    vel_mse: 0.02755128964781761
    ee_pos_cm: 1.9337834119796753
    rot_rad: 0.051067888736724854
    per_joint_vel_mse: [0.014115399681031704,0.011224615387618542,0.009470022283494473,0.11800256371498108,0.004998775664716959,0.007496355101466179]
    q5_vel_mse: 0.007496355101466179
    critic_mean: 0.12168224900960922
    critic_std: 0.020346909761428833
    critic_corr: 0.31226104497909546
  pred_norm: 8.542189997400452
  diss_b_mean: -0.20723380148410797
```

### `results/multiseed/seed_101_m1/contact_stabilization_metrics.json`
> Seed 101 C6b->F4b contact stabilization parity and offline validation metrics

```yaml
seed: 101
output_dir: results/multiseed/seed_101_m1
elapsed_sec: 462.9648241669638
c6b_best_epoch: 50
c6b_best_score: 4.385774241294712
f4b_best_epoch: 30
f4b_best_score: 4.451158560346812
parity: {max_phase0_weight_diff:0.0,mean_alif_firing_rate:0.12227771431207657,total_params:392141,trainable_params:224993,frozen_params:167148}
offline_val:
  t2_ol:
    max_h: 100
    cumulative:
      1: {pos_mse:0.00014861465024296194,vel_mse:0.0009341746335849166,ee_pos_cm:0.23207798600196838,rot_rad:0.01013695728033781}
      5: {pos_mse:0.00019193514890503138,vel_mse:0.0010715255048125982,ee_pos_cm:0.21433231234550476,rot_rad:0.00896437093615532}
      10: {pos_mse:0.00019538593187462538,vel_mse:0.0026012177113443613,ee_pos_cm:0.24864697456359863,rot_rad:0.009282379411160946}
      20: {pos_mse:0.0002480272960383445,vel_mse:0.006167306099087,ee_pos_cm:0.38275146484375,rot_rad:0.012726671993732452}
      100: {pos_mse:0.0010542867239564657,vel_mse:0.007842279970645905,ee_pos_cm:1.110174298286438,rot_rad:0.04037296026945114}
    critic_mean: 0.01024895440787077
    critic_std: 0.036184098571538925
  t2_ap:
    max_h: 100
    cumulative:
      1: {pos_mse:0.00014861465024296194,vel_mse:0.0009341746335849166,ee_pos_cm:0.23207798600196838,rot_rad:0.01013695728033781}
      5: {pos_mse:0.00019193514890503138,vel_mse:0.0010715255048125982,ee_pos_cm:0.21433231234550476,rot_rad:0.00896437093615532}
      10: {pos_mse:0.00019538593187462538,vel_mse:0.0026012177113443613,ee_pos_cm:0.24864697456359863,rot_rad:0.009282379411160946}
      20: {pos_mse:0.0004850753175560385,vel_mse:0.012743859551846981,ee_pos_cm:0.4921739399433136,rot_rad:0.01672249287366867}
      100: {pos_mse:0.006478570401668549,vel_mse:0.05162591114640236,ee_pos_cm:3.159346580505371,rot_rad:0.11431731283664703}
    critic_mean: 0.0344029925763607
    critic_std: 0.03730253130197525
  t15_ol:
    max_h: 20
    cumulative:
      1: {pos_mse:0.0008486511069349945,vel_mse:0.016331462189555168,ee_pos_cm:0.9735698103904724,rot_rad:0.026118863373994827}
      5: {pos_mse:0.0008139221463352442,vel_mse:0.02074180170893669,ee_pos_cm:0.9896056056022644,rot_rad:0.02740471437573433}
      10: {pos_mse:0.0007407141383737326,vel_mse:0.015599359758198261,ee_pos_cm:0.962914228439331,rot_rad:0.026485592126846313}
      20: {pos_mse:0.0008279326721094549,vel_mse:0.01240785513073206,ee_pos_cm:1.0118296146392822,rot_rad:0.030890967696905136}
    critic_mean: 0.03595145046710968
    critic_std: 0.04894445464015007
  cw_ol:
    pos_mse: 0.0013953458983451128
    vel_mse: 0.024058876559138298
    ee_pos_cm: 1.6297390460968018
    rot_rad: 0.039166662842035294
    per_joint_vel_mse: [0.00941431149840355,0.0073136137798428535,0.007202280685305595,0.1137947142124176,0.0029744459316134453,0.0036538976710289717]
    q5_vel_mse: 0.0036538976710289717
    critic_mean: 0.10600850731134415
    critic_std: 0.03336874023079872
    critic_corr: 0.49317580461502075
  cw_ap:
    pos_mse: 0.001810158253647387
    vel_mse: 0.02577666938304901
    ee_pos_cm: 1.8945844173431396
    rot_rad: 0.0471620038151741
    per_joint_vel_mse: [0.011627156287431717,0.009752587415277958,0.007582210004329681,0.11383825540542603,0.003285687882453203,0.00857411790639162]
    q5_vel_mse: 0.00857411790639162
    critic_mean: 0.10989199578762054
    critic_std: 0.026331333443522453
    critic_corr: 0.5142412185668945
  pred_norm: 15.789906240866381
  diss_b_mean: -0.8795812129974365
```

### `results/multiseed/seed_2024_m1/contact_stabilization_metrics.json`
> Seed 2024 C6b->F4b contact stabilization parity and offline validation metrics

```yaml
seed: 2024
output_dir: results/multiseed/seed_2024_m1
elapsed_sec: 463.5855619580252
c6b_best_epoch: 50
c6b_best_score: 4.333067568950355
f4b_best_epoch: 30
f4b_best_score: 4.3770332941785455
parity: {max_phase0_weight_diff:0.0,mean_alif_firing_rate:0.11908388882875443,total_params:392141,trainable_params:224993,frozen_params:167148}
offline_val:
  t2_ol:
    max_h: 100
    cumulative:
      1: {pos_mse:6.587112147826701e-05,vel_mse:0.0008095595985651016,ee_pos_cm:0.26643335819244385,rot_rad:0.010398915968835354}
      5: {pos_mse:4.867392635787837e-05,vel_mse:0.000890459050424397,ee_pos_cm:0.24666646122932434,rot_rad:0.007855027914047241}
      10: {pos_mse:7.606932922499254e-05,vel_mse:0.0024324713740497828,ee_pos_cm:0.2579182982444763,rot_rad:0.008797516115009785}
      20: {pos_mse:0.00015563763736281544,vel_mse:0.006405537948012352,ee_pos_cm:0.3755987882614136,rot_rad:0.012045000679790974}
      100: {pos_mse:0.0010188386077061296,vel_mse:0.007954019121825695,ee_pos_cm:1.0997931957244873,rot_rad:0.04009264335036278}
    critic_mean: -0.0136265242472291
    critic_std: 0.04602187126874924
  t2_ap:
    max_h: 100
    cumulative:
      1: {pos_mse:6.587112147826701e-05,vel_mse:0.0008095595985651016,ee_pos_cm:0.26643335819244385,rot_rad:0.010398915968835354}
      5: {pos_mse:4.867392635787837e-05,vel_mse:0.000890459050424397,ee_pos_cm:0.24666646122932434,rot_rad:0.007855027914047241}
      10: {pos_mse:7.606932922499254e-05,vel_mse:0.0024324713740497828,ee_pos_cm:0.2579182982444763,rot_rad:0.008797516115009785}
      20: {pos_mse:0.00039261532947421074,vel_mse:0.007808672729879618,ee_pos_cm:0.47294318675994873,rot_rad:0.015662867575883865}
      100: {pos_mse:0.0076297433115541935,vel_mse:0.054223764687776566,ee_pos_cm:3.196472644805908,rot_rad:0.12390333414077759}
    critic_mean: 0.014572851359844208
    critic_std: 0.04974546656012535
  t15_ol:
    max_h: 20
    cumulative:
      1: {pos_mse:0.0007915869355201721,vel_mse:0.015540472231805325,ee_pos_cm:1.0865387916564941,rot_rad:0.021617267280817032}
      5: {pos_mse:0.0007486523245461285,vel_mse:0.01960052363574505,ee_pos_cm:1.0459202527999878,rot_rad:0.023861443623900414}
      10: {pos_mse:0.0006866471958346665,vel_mse:0.014840311370790005,ee_pos_cm:1.0100725889205933,rot_rad:0.023933205753564835}
      20: {pos_mse:0.0007520377403125167,vel_mse:0.012393473647534847,ee_pos_cm:1.0360981225967407,rot_rad:0.027843961492180824}
    critic_mean: 0.036638468503952026
    critic_std: 0.04892650246620178
  cw_ol:
    pos_mse: 0.0012077427236363292
    vel_mse: 0.024091726168990135
    ee_pos_cm: 1.5604370832443237
    rot_rad: 0.03917911276221275
    per_joint_vel_mse: [0.008019802160561085,0.007796092890202999,0.007643098011612892,0.11473175883293152,0.0031298212707042694,0.0032297801226377487]
    q5_vel_mse: 0.0032297801226377487
    critic_mean: 0.09850262105464935
    critic_std: 0.03596954792737961
    critic_corr: 0.369123637676239
  cw_ap:
    pos_mse: 0.0019828779622912407
    vel_mse: 0.028844764456152916
    ee_pos_cm: 2.051968812942505
    rot_rad: 0.05039862170815468
    per_joint_vel_mse: [0.01708368770778179,0.010226530954241753,0.011348340660333633,0.11591378599405289,0.005817152094095945,0.012679089792072773]
    q5_vel_mse: 0.012679089792072773
    critic_mean: 0.12045377492904663
    critic_std: 0.01952473260462284
    critic_corr: 0.20120392739772797
  pred_norm: 16.295045824412792
  diss_b_mean: -0.899023711681366
```

### `results/ann_ablation/seed_42_m1/contact_stabilization_metrics.json`
> ANN-Rate Seed 42 C6b->F4b contact stabilization parity (max_phase0_weight_diff=0.0, mean rate, offline val metrics)

```yaml
model_type: ann_rate
seed: 42
output_dir: results/ann_ablation/seed_42_m1
elapsed_sec: 926.0344682920258
c6b_best_epoch: 50
c6b_best_score: 4.129209365230054
f4b_best_epoch: 30
f4b_best_score: 4.230116382241249
parity:
  max_phase0_weight_diff: 0.0
  mean_alif_firing_rate: 0.49450254440307617
  mean_memory_activation: 0.49450254440307617
  total_params: 392141
  active_params: 317900
  trainable_params: 224993
  frozen_params: 167148
offline_val:
  t2_ol:
    max_h: 100
    cumulative:
      1: {pos_mse:5.304621663526632e-05,vel_mse:0.0010143178515136242,ee_pos_cm:0.2211533784866333,rot_rad:0.009426704607903957}
      5: {pos_mse:4.961549711879343e-05,vel_mse:0.0014820859069004655,ee_pos_cm:0.16692477464675903,rot_rad:0.006975996773689985}
      10: {pos_mse:9.118680463870987e-05,vel_mse:0.003238734556362033,ee_pos_cm:0.22186386585235596,rot_rad:0.008332123048603535}
      20: {pos_mse:0.00020015359041281044,vel_mse:0.007298620883375406,ee_pos_cm:0.3743741810321808,rot_rad:0.01258897501975298}
      100: {pos_mse:0.0010392117546871305,vel_mse:0.008226416073739529,ee_pos_cm:1.1048954725265503,rot_rad:0.04061204195022583}
    critic_mean: 0.020661933347582817
    critic_std: 0.05729767307639122
  t2_ap:
    max_h: 100
    cumulative:
      1: {pos_mse:5.304621663526632e-05,vel_mse:0.0010143178515136242,ee_pos_cm:0.2211533784866333,rot_rad:0.009426704607903957}
      5: {pos_mse:4.961549711879343e-05,vel_mse:0.0014820859069004655,ee_pos_cm:0.16692477464675903,rot_rad:0.006975996773689985}
      10: {pos_mse:9.118680463870987e-05,vel_mse:0.003238734556362033,ee_pos_cm:0.22186386585235596,rot_rad:0.008332123048603535}
      20: {pos_mse:0.001419640495441854,vel_mse:0.026802266016602516,ee_pos_cm:0.5693596005439758,rot_rad:0.023722004145383835}
      100: {pos_mse:0.018689069896936417,vel_mse:0.08293437212705612,ee_pos_cm:4.763408660888672,rot_rad:0.179623082280159}
    critic_mean: 0.05136924609541893
    critic_std: 0.06841595470905304
  t15_ol:
    max_h: 20
    cumulative:
      1: {pos_mse:0.0013269466580823064,vel_mse:0.016512159258127213,ee_pos_cm:1.2097705602645874,rot_rad:0.027699196711182594}
      5: {pos_mse:0.0009767062729224563,vel_mse:0.01897994428873062,ee_pos_cm:1.0549111366271973,rot_rad:0.027106452733278275}
      10: {pos_mse:0.0008080303086899221,vel_mse:0.014507987536489964,ee_pos_cm:0.9948707222938538,rot_rad:0.02633044682443142}
      20: {pos_mse:0.0009086578502319753,vel_mse:0.016530634835362434,ee_pos_cm:1.1138405799865723,rot_rad:0.03373388946056366}
    critic_mean: 0.03018542379140854
    critic_std: 0.06838153302669525
  cw_ol:
    pos_mse: 0.001078335102647543
    vel_mse: 0.023779353126883507
    ee_pos_cm: 1.4580036401748657
    rot_rad: 0.03702790290117264
    per_joint_vel_mse: [0.007999429479241371,0.007319814525544643,0.007768880110234022,0.11416126042604446,0.002722957171499729,0.0027037793770432472]
    q5_vel_mse: 0.0027037793770432472
    critic_mean: 0.11662834137678146
    critic_std: 0.04990725219249725
    critic_corr: 0.5337570309638977
  cw_ap:
    pos_mse: 0.0019002207554876804
    vel_mse: 0.02880372665822506
    ee_pos_cm: 1.9498918056488037
    rot_rad: 0.05501459538936615
    per_joint_vel_mse: [0.013012834824621677,0.011101804673671722,0.010939774103462696,0.12353722751140594,0.007469638250768185,0.00676108431071043]
    q5_vel_mse: 0.00676108431071043
    critic_mean: 0.12152419984340668
    critic_std: 0.04864010214805603
    critic_corr: 0.3812880516052246
  pred_norm: 17.974491221249842
  diss_b_mean: -1.0260910987854004
```

### `results/ann_ablation/seed_101_m1/contact_stabilization_metrics.json`
> ANN-Rate Seed 101 C6b->F4b contact stabilization parity and offline validation metrics

```yaml
model_type: ann_rate
seed: 101
output_dir: results/ann_ablation/seed_101_m1
elapsed_sec: 920.2289579169592
c6b_best_epoch: 50
c6b_best_score: 4.259247655514628
f4b_best_epoch: 30
f4b_best_score: 4.407718196045607
parity:
  max_phase0_weight_diff: 0.0
  mean_alif_firing_rate: 0.4990466833114624
  mean_memory_activation: 0.4990466833114624
  total_params: 392141
  active_params: 317900
  trainable_params: 224993
  frozen_params: 167148
offline_val:
  t2_ol:
    max_h: 100
    cumulative:
      1: {pos_mse:0.0001413121062796563,vel_mse:0.0010454162256792188,ee_pos_cm:0.2581246793270111,rot_rad:0.009738502092659473}
      5: {pos_mse:0.00013640850374940783,vel_mse:0.0011691123945638537,ee_pos_cm:0.19905942678451538,rot_rad:0.007406872697174549}
      10: {pos_mse:0.0001794734998838976,vel_mse:0.002816452644765377,ee_pos_cm:0.2392958402633667,rot_rad:0.008624786511063576}
      20: {pos_mse:0.0002945257001556456,vel_mse:0.006795678287744522,ee_pos_cm:0.38763102889060974,rot_rad:0.01237766444683075}
      100: {pos_mse:0.0011184453032910824,vel_mse:0.008296769112348557,ee_pos_cm:1.1290490627288818,rot_rad:0.04074632376432419}
    critic_mean: -0.01712772808969021
    critic_std: 0.05104325711727142
  t2_ap:
    max_h: 100
    cumulative:
      1: {pos_mse:0.0001413121062796563,vel_mse:0.0010454162256792188,ee_pos_cm:0.2581246793270111,rot_rad:0.009738502092659473}
      5: {pos_mse:0.00013640850374940783,vel_mse:0.0011691123945638537,ee_pos_cm:0.19905942678451538,rot_rad:0.007406872697174549}
      10: {pos_mse:0.0001794734998838976,vel_mse:0.002816452644765377,ee_pos_cm:0.2392958402633667,rot_rad:0.008624786511063576}
      20: {pos_mse:0.00250299577601254,vel_mse:0.025068700313568115,ee_pos_cm:0.7137354612350464,rot_rad:0.02760918252170086}
      100: {pos_mse:0.026167960837483406,vel_mse:0.09845121949911118,ee_pos_cm:6.076768398284912,rot_rad:0.22275839745998383}
    critic_mean: 0.03516331687569618
    critic_std: 0.06836005300283432
  t15_ol:
    max_h: 20
    cumulative:
      1: {pos_mse:0.0014808755367994308,vel_mse:0.02032165229320526,ee_pos_cm:1.4051003456115723,rot_rad:0.02880445495247841}
      5: {pos_mse:0.0010074347956106067,vel_mse:0.02237088978290558,ee_pos_cm:1.121993899345398,rot_rad:0.025503063574433327}
      10: {pos_mse:0.0008348335395567119,vel_mse:0.01622716896235943,ee_pos_cm:1.0064878463745117,rot_rad:0.024981262162327766}
      20: {pos_mse:0.0009292185422964394,vel_mse:0.015616058371961117,ee_pos_cm:1.1266981363296509,rot_rad:0.03081905096769333}
    critic_mean: 0.04667830094695091
    critic_std: 0.06479150801897049
  cw_ol:
    pos_mse: 0.0012438202975317836
    vel_mse: 0.024225277826189995
    ee_pos_cm: 1.5130537748336792
    rot_rad: 0.037003129720687866
    per_joint_vel_mse: [0.010047643445432186,0.008588907308876514,0.007020232267677784,0.11379748582839966,0.0028576708864420652,0.0030397248920053244]
    q5_vel_mse: 0.0030397248920053244
    critic_mean: 0.1197904646396637
    critic_std: 0.04957309737801552
    critic_corr: 0.3593887388706207
  cw_ap:
    pos_mse: 0.0019266912713646889
    vel_mse: 0.03446624428033829
    ee_pos_cm: 1.7372280359268188
    rot_rad: 0.05008052662014961
    per_joint_vel_mse: [0.030479148030281067,0.01645410805940628,0.014312660321593285,0.1181834414601326,0.01208628062158823,0.015281826257705688]
    q5_vel_mse: 0.015281826257705688
    critic_mean: 0.13479509949684143
    critic_std: 0.03347470611333847
    critic_corr: 0.5039165019989014
  pred_norm: 18.196427305251028
  diss_b_mean: -1.0449696779251099
```

### `results/ann_ablation/seed_2024_m1/contact_stabilization_metrics.json`
> ANN-Rate Seed 2024 C6b->F4b contact stabilization parity and offline validation metrics

```yaml
model_type: ann_rate
seed: 2024
output_dir: results/ann_ablation/seed_2024_m1
elapsed_sec: 933.9894265829353
c6b_best_epoch: 50
c6b_best_score: 4.229774649720639
f4b_best_epoch: 30
f4b_best_score: 4.468256274238229
parity:
  max_phase0_weight_diff: 0.0
  mean_alif_firing_rate: 0.4949761629104614
  mean_memory_activation: 0.4949761629104614
  total_params: 392141
  active_params: 317900
  trainable_params: 224993
  frozen_params: 167148
offline_val:
  t2_ol:
    max_h: 100
    cumulative:
      1: {pos_mse:5.706939191441052e-05,vel_mse:0.0002968500484712422,ee_pos_cm:0.19115237891674042,rot_rad:0.009485050104558468}
      5: {pos_mse:4.194863140583038e-05,vel_mse:0.0008889295277185738,ee_pos_cm:0.15823994576931,rot_rad:0.007689695339649916}
      10: {pos_mse:0.00010747535998234525,vel_mse:0.0025951354764401913,ee_pos_cm:0.22718575596809387,rot_rad:0.00872622150927782}
      20: {pos_mse:0.00023335407604463398,vel_mse:0.006824619136750698,ee_pos_cm:0.3891236186027527,rot_rad:0.012727874331176281}
      100: {pos_mse:0.0010606461437419057,vel_mse:0.008293943479657173,ee_pos_cm:1.0945736169815063,rot_rad:0.040943074971437454}
    critic_mean: 0.010482725687325
    critic_std: 0.07000230997800827
  t2_ap:
    max_h: 100
    cumulative:
      1: {pos_mse:5.706939191441052e-05,vel_mse:0.0002968500484712422,ee_pos_cm:0.19115237891674042,rot_rad:0.009485050104558468}
      5: {pos_mse:4.194863140583038e-05,vel_mse:0.0008889295277185738,ee_pos_cm:0.15823994576931,rot_rad:0.007689695339649916}
      10: {pos_mse:0.00010747535998234525,vel_mse:0.0025951354764401913,ee_pos_cm:0.22718575596809387,rot_rad:0.00872622150927782}
      20: {pos_mse:0.001258639618754387,vel_mse:0.024389643222093582,ee_pos_cm:0.6783199906349182,rot_rad:0.02312484197318554}
      100: {pos_mse:0.14900192618370056,vel_mse:0.2376728653907776,ee_pos_cm:21.203657150268555,rot_rad:0.5115861296653748}
    critic_mean: 0.16281633079051971
    critic_std: 0.2667180597782135
  t15_ol:
    max_h: 20
    cumulative:
      1: {pos_mse:0.0013553069438785315,vel_mse:0.023753656074404716,ee_pos_cm:1.2630423307418823,rot_rad:0.025784816592931747}
      5: {pos_mse:0.0009502992616035044,vel_mse:0.021397680044174194,ee_pos_cm:1.0961183309555054,rot_rad:0.024315515533089638}
      10: {pos_mse:0.0007787407375872135,vel_mse:0.01569364033639431,ee_pos_cm:1.021040678024292,rot_rad:0.024262409657239914}
      20: {pos_mse:0.0009624605299904943,vel_mse:0.016703231260180473,ee_pos_cm:1.2385700941085815,rot_rad:0.03622157499194145}
    critic_mean: 0.02738250605762005
    critic_std: 0.0707043707370758
  cw_ol:
    pos_mse: 0.0011661254102364182
    vel_mse: 0.023902462795376778
    ee_pos_cm: 1.4955719709396362
    rot_rad: 0.03721633180975914
    per_joint_vel_mse: [0.008585765026509762,0.006216199602931738,0.0067724790424108505,0.11561296135187149,0.0030183333437889814,0.003209051676094532]
    q5_vel_mse: 0.003209051676094532
    critic_mean: 0.10475506633520126
    critic_std: 0.04714078828692436
    critic_corr: 0.4187265634536743
  cw_ap:
    pos_mse: 0.0019388896180316806
    vel_mse: 0.033066023141145706
    ee_pos_cm: 1.9380595684051514
    rot_rad: 0.06031987816095352
    per_joint_vel_mse: [0.01999763958156109,0.0149732306599617,0.007965882308781147,0.11638081073760986,0.006182707846164703,0.03289588540792465]
    q5_vel_mse: 0.03289588540792465
    critic_mean: 0.10382238775491714
    critic_std: 0.04313136264681816
    critic_corr: 0.5944076180458069
  pred_norm: 19.63509247277141
  diss_b_mean: -1.136671543121338
```

### `results/diagnostics/alif_vs_ann_mechanism.json`
> v0.14.0 Seed 42 ALIF (gamma=0.18) vs LIF (gamma=0.0) vs ANN-Rate offline noise masking & Unity PIL closed-loop ablation

```yaml
seed: 42
checkpoints: {spwm_alif:results/spwm_v0_12_4_train_m1/model.pt,ann_rate:results/ann_ablation/seed_42_m1/checkpoint_phase_4.pt}
representation_noise_and_momentum_analysis:
  spwm_alif_gamma_0.18:
    mean_fd_jacobian_dp_dE_fro: 0.006205730013827561
    median_fd_jacobian_dp_dE_fro: 0.0030105667722339973
    p95_fd_jacobian_dp_dE_fro: 0.016154549922185818
    mean_fd_memory_sensitivity_ds_dE: 0.056391560258873534
    memory_zero_delta_fraction_under_1pct_noise: 0.9983809523809524
    clean_momentum_norm_mean: 8.067405160177321
    clean_momentum_norm_var: 0.023304483064029158
    noisy_momentum_norm_mean: 8.061658738817487
    noisy_momentum_norm_var: 0.025276336401510717
    pre_attachment_z_dispersion_mean: 0.7005131473263378
    pre_attachment_z_dispersion_std: 0.3099509307386321
    post_attachment_z_dispersion_mean: 0.5865434382597018
    post_attachment_z_dispersion_std: 0.1455961358836835
    mean_memory_activation: 0.1225610119047619
  spwm_lif_gamma_0.00:
    mean_fd_jacobian_dp_dE_fro: 0.007584951538491928
    median_fd_jacobian_dp_dE_fro: 0.004365444444088835
    p95_fd_jacobian_dp_dE_fro: 0.018661576053520982
    mean_fd_memory_sensitivity_ds_dE: 0.06074982031094133
    memory_zero_delta_fraction_under_1pct_noise: 0.9982209821428571
    clean_momentum_norm_mean: 8.08966988554455
    clean_momentum_norm_var: 0.032445441993369996
    noisy_momentum_norm_mean: 8.082182155790782
    noisy_momentum_norm_var: 0.03440978521997076
    pre_attachment_z_dispersion_mean: 0.9212698461689416
    pre_attachment_z_dispersion_std: 0.42793891486235996
    post_attachment_z_dispersion_mean: 1.139327083370853
    post_attachment_z_dispersion_std: 0.2030664422782322
    mean_memory_activation: 0.21203125
  ann_rate_continuous:
    mean_fd_jacobian_dp_dE_fro: 0.0019764887059357155
    median_fd_jacobian_dp_dE_fro: 0.0016483336407042033
    p95_fd_jacobian_dp_dE_fro: 0.004600049527727196
    mean_fd_memory_sensitivity_ds_dE: 8.212462696706263e-05
    memory_zero_delta_fraction_under_1pct_noise: 0.016064732142857144
    clean_momentum_norm_mean: 6.484631170636131
    clean_momentum_norm_var: 0.006072364233252919
    noisy_momentum_norm_mean: 6.494531438645862
    noisy_momentum_norm_var: 0.00623462330937177
    pre_attachment_z_dispersion_mean: 0.281864971866153
    pre_attachment_z_dispersion_std: 0.1430513827801131
    post_attachment_z_dispersion_mean: 0.2893523183297223
    post_attachment_z_dispersion_std: 0.1546380478925852
    mean_memory_activation: 0.49445263210932416
unity_pil_closed_loop_ablation:
  spwm_alif_gamma_0.18:
    nominal:
      grasp_success_rate_pct: 50.0
      min_placement_error_mean_cm: 0.6349354799091816
      terminal_error_mean_cm: 1.5141623443365098
      mean_joint_accel_rad_s2: 0.008535653054714203
      pre_attachment_ee_dispersion_cm: 3.657466256008255
      post_attachment_ee_dispersion_cm: 1.69076870066779
    sensory_noise_1pct:
      grasp_success_rate_pct: 64.0
      min_placement_error_mean_cm: 0.621254431605339
      terminal_error_mean_cm: 1.448294507265091
      mean_joint_accel_rad_s2: 0.008149571157991886
      pre_attachment_ee_dispersion_cm: 4.401168018301869
      post_attachment_ee_dispersion_cm: 1.6489762335164204
    payload_4_80kg:
      grasp_success_rate_pct: 42.0
      min_placement_error_mean_cm: 0.738440859913826
      terminal_error_mean_cm: 1.4640369817614556
      mean_joint_accel_rad_s2: 0.008704751478508115
      pre_attachment_ee_dispersion_cm: 3.7729857403820715
      post_attachment_ee_dispersion_cm: 1.9510388606786728
  spwm_lif_gamma_0.00:
    nominal:
      grasp_success_rate_pct: 57.99999999999999
      min_placement_error_mean_cm: 0.6809484285116195
      terminal_error_mean_cm: 1.5595082640647888
      mean_joint_accel_rad_s2: 0.008672758489847183
      pre_attachment_ee_dispersion_cm: 4.030711856862679
      post_attachment_ee_dispersion_cm: 1.72481902718544
    sensory_noise_1pct:
      grasp_success_rate_pct: 57.99999999999999
      min_placement_error_mean_cm: 0.6495226736366749
      terminal_error_mean_cm: 1.597402508854866
      mean_joint_accel_rad_s2: 0.008559276573359966
      pre_attachment_ee_dispersion_cm: 4.773347606005898
      post_attachment_ee_dispersion_cm: 1.8157511234709196
    payload_4_80kg:
      grasp_success_rate_pct: 36.0
      min_placement_error_mean_cm: 0.6907323766499758
      terminal_error_mean_cm: 1.6813256865739823
      mean_joint_accel_rad_s2: 0.008831041669473051
      pre_attachment_ee_dispersion_cm: 4.05184507698605
      post_attachment_ee_dispersion_cm: 1.9492661280291423
  ann_rate_continuous:
    nominal:
      grasp_success_rate_pct: 28.000000000000004
      min_placement_error_mean_cm: 0.8300089377164841
      terminal_error_mean_cm: 1.8875557380914687
      mean_joint_accel_rad_s2: 0.007490870412439108
      pre_attachment_ee_dispersion_cm: 4.119246047872175
      post_attachment_ee_dispersion_cm: 1.8772519379854204
    sensory_noise_1pct:
      grasp_success_rate_pct: 20.0
      min_placement_error_mean_cm: 0.8767481517791748
      terminal_error_mean_cm: 2.251304017305374
      mean_joint_accel_rad_s2: 0.007494262200780213
      pre_attachment_ee_dispersion_cm: 4.020971619113256
      post_attachment_ee_dispersion_cm: 2.025436858832836
    payload_4_80kg:
      grasp_success_rate_pct: 12.0
      min_placement_error_mean_cm: 0.8255831384658814
      terminal_error_mean_cm: 1.8458338618278503
      mean_joint_accel_rad_s2: 0.007703711073845625
      pre_attachment_ee_dispersion_cm: 4.181033708974049
      post_attachment_ee_dispersion_cm: 1.8495880401560236
ann_rate_verbatim_equations:
  source_file: spwm/models/ann_ablation.py
  verified_equations_latex:
    memory_membrane: m_t^{(i)} = \tilde{\beta}_i \odot m_{t-1}^{(i)} + (1 - \tilde{\beta}_i) \odot (g_i \odot I_t^{(i)}), \quad \tilde{\beta}_i = \operatorname{clamp}(\beta_{\mathrm{mem}}^{(i)}, 0.01, 0.999)
    memory_rate: r_t^{(i)} = \sigma(m_t^{(i)})
    soma_current: I_t = W_{\mathrm{in}} \varepsilon_t + b_{\mathrm{in}} + W_{\mathrm{rec}} p_{t-1} + W_q q_{t-1} + W_u u_t
    momentum_update: p_t = \operatorname{LayerNorm}\!\left(W_{\mathrm{rate}} r_t + b_{\mathrm{rate}} + W_{\mathrm{mem}} \tanh(m_t)\right)
    stasis_velocity: v_t = \tanh\!\left(\frac{\max(\operatorname{act}_t, 0)}{\sigma_{\mathrm{stasis}}}\right) p_t[:q_{\mathrm{dim}}]
    coordinate_update: q_t = q_{t-1} + \Delta t \, v_t + k_{\mathrm{gate}}(\operatorname{act}_t) \odot \operatorname{bound}(k_{\mathrm{sens}, t} - q_{t-1})
```

### `results/ann_ablation/tuning_audit_seed42/audit_summary.json`
> Seed 42 3x3 ANN-Rate hyperparameter sensitivity audit vs canonical 160+240 schedule

```yaml
seed: 42
batch_size: 64
lr_grid: [5e-05,0.0001,0.0003]
wd_grid: [0.0001,0.0005,0.001]
stage1_results (9 rows):
  |lr|weight_decay|best_phase0_val_loss|best_phase1_val_loss_m1|best_phase1_val_pos_err|wall_clock_sec|
  |---|---|---|---|---|---|
  |5e-05|0.0001|50.60221154349191|22.79911994934082|1.2075390475136893|348.375210667029|
  |5e-05|0.0005|53.24876512799944|23.177118846348353|1.272728443145752|340.19550129096024|
  |5e-05|0.001|53.95753043038504|22.92529296875|1.2972495726176672|331.3245137090562|
  |0.0001|0.0001|41.821737561907085|11.832594462803431|0.9562967079026359|337.51047120802104|
  |0.0001|0.0005|41.211215427943635|12.295853751046318|1.043310182435172|338.18163850007113|
  |0.0001|0.001|41.012203216552734|12.453866686139788|1.0316783360072546|339.57299545791466|
  |0.0003|0.0001|29.387602397373744|6.806422301701137|0.7750531945909772|341.44380620797165|
  |0.0003|0.0005|30.942996433803014|6.791736534663609|0.8168277740478516|341.26554312498774|
  |0.0003|0.001|30.46768706185477|7.996709755488804|0.7925453611782619|335.5581532920478|
stage1_winner: {lr:0.0003,weight_decay:0.0005,best_phase1_val_loss_m1:6.791736534663609}
stage2_refined:
  lr: 0.0003
  weight_decay: 0.0005
  rep_epochs: 20
  m1_epochs: 30
  best_phase0_val_loss: 11.336411339896065
  best_phase1_val_loss_m1: 1.053870575768607
  best_phase1_val_pos_err: 0.29313462121146067
  wall_clock_sec: 1735.0555960830534
  checkpoint_path: results/ann_ablation/tuning_audit_seed42/stage2_best_lr3e-04_wd5e-04/best_model.pt
  unity_pil_test_metrics:
    grasp_success_rate_pct: 8.0
    terminal_placement_accuracy_cm: 2.938834373950958
    terminal_error_cm: 4.983968725204468
    mean_joint_accel_rad_s2: 0.00946917487308383
    handover_telemetry:
      episodes_evaluated: 50
      triggered_episodes: 0
      episodes_with_w_gt_0_pct: 0.0
      total_phi1_steps: 400
      triggered_phi1_steps: 0
      phi1_steps_with_w_gt_0_pct: 0.0
      mean_nonzero_w: 0.0
canonical_seed42_unity_pil_metrics:
  grasp_success_rate_pct: 40.0
  terminal_placement_accuracy_cm: 1.1757437619566917
  placement_accuracy_std_cm: 0.7655846114613369
  terminal_error_cm: 2.242263535261154
  terminal_error_std_cm: 0.9863949977693868
  mppi_inference_latency_ms: 22.337637658234954
  mean_joint_accel_rad_s2: 0.008070285320281983
  std_joint_accel_rad_s2: 0.0034160895045912227
  mean_joint_jerk_rad_s3: 0.007519851829856634
  std_joint_jerk_rad_s3: 0.0034187033578733394
  mean_direction_flips: 21.12
  std_direction_flips: 5.778027345037405
```

### `results/unity_pil/training_budget_parity.json`
> 3-seed training epochs, gradient steps, wall-clock hours, and parameter count parity across architectures

```yaml
steps_per_epoch: 100
batch_size: 32
sequence_length: 105
decoupled_curriculum_note: SPWM and ANN-Rate train Phase 0 (encoder + physical dynamics + decoder, 160 epochs, no M1 rollout) separately from Phase 1-4 (M1 latent predictor + AR(1)/DAgger, 240 epochs with Phase 0 frozen). End-to-end baselines (Deep GRU, Continuous RSSM) jointly backpropagate encoder + recurrent state + decoder over full sequences across 76-99 epochs. Per-epoch decoupled SPWM phases only update subsets of parameters.
models:
  spwm:
    42:
      phase0_epochs: 160
      phase1_to_4_epochs: 240
      total_epochs: 400
      phase0_grad_steps: 16000
      phase1_to_4_grad_steps: 24000
      total_grad_steps: 40000
      phase0_wall_clock_sec: 9295.69484424591
      phase1_to_4_wall_clock_sec: 28166.094787359238
      total_wall_clock_sec: 37461.78963160515
      total_wall_clock_hours: 10.406052675445874
      parameter_count: 392141
      estimated_train_update_tflops: 316.2225024
      phase0_final_val_loss: 1.301118566439702
      phase1_to_4_best_val_loss: 0.2481814714578482
      contact_stabilization_c6b_epochs: 50
      contact_stabilization_f4b_epochs: 30
      contact_stabilization_wall_clock_sec: 475.92869125003926
      contact_stabilization_c6b_best_score: 4.308372224215418
      contact_stabilization_f4b_best_score: 4.387307022698224
      contact_stabilization_max_phase0_diff: 0.0
    101:
      phase0_epochs: 160
      phase1_to_4_epochs: 240
      total_epochs: 400
      phase0_grad_steps: 16000
      phase1_to_4_grad_steps: 24000
      total_grad_steps: 40000
      phase0_wall_clock_sec: 6320.98784661293
      phase1_to_4_wall_clock_sec: 14775.293701410294
      total_wall_clock_sec: 21096.281548023224
      total_wall_clock_hours: 5.860078207784229
      parameter_count: 392141
      estimated_train_update_tflops: 316.2225024
      phase0_final_val_loss: 1.325118477527912
      phase1_to_4_best_val_loss: 0.31132733134123
      contact_stabilization_c6b_epochs: 50
      contact_stabilization_f4b_epochs: 30
      contact_stabilization_wall_clock_sec: 462.9648241669638
      contact_stabilization_c6b_best_score: 4.385774241294712
      contact_stabilization_f4b_best_score: 4.451158560346812
      contact_stabilization_max_phase0_diff: 0.0
    2024:
      phase0_epochs: 160
      phase1_to_4_epochs: 260
      total_epochs: 420
      phase0_grad_steps: 16000
      phase1_to_4_grad_steps: 26000
      total_grad_steps: 42000
      phase0_wall_clock_sec: 6322.780962467194
      phase1_to_4_wall_clock_sec: 16730.60398721695
      total_wall_clock_sec: 23053.384949684143
      total_wall_clock_hours: 6.403718041578928
      parameter_count: 392141
      estimated_train_update_tflops: 332.03362752
      phase0_final_val_loss: 1.4611695546370287
      phase1_to_4_best_val_loss: 0.2941682911836184
      contact_stabilization_c6b_epochs: 50
      contact_stabilization_f4b_epochs: 30
      contact_stabilization_wall_clock_sec: 463.5855619580252
      contact_stabilization_c6b_best_score: 4.333067568950355
      contact_stabilization_f4b_best_score: 4.3770332941785455
      contact_stabilization_max_phase0_diff: 0.0
  ann_rate:
    42:
      phase0_epochs: 160
      phase1_to_4_epochs: 240
      total_epochs: 400
      phase0_grad_steps: 16000
      phase1_to_4_grad_steps: 24000
      total_grad_steps: 40000
      phase0_wall_clock_sec: 5962.338248252869
      phase1_to_4_wall_clock_sec: 14466.030977010727
      total_wall_clock_sec: 20428.369225263596
      total_wall_clock_hours: 5.674547007017665
      parameter_count: 392141
      estimated_train_update_tflops: 316.2225024
      phase0_final_val_loss: 1.04238321689459
      phase1_to_4_best_val_loss: 0.2647626812641437
      contact_stabilization_c6b_epochs: 50
      contact_stabilization_f4b_epochs: 30
      contact_stabilization_wall_clock_sec: 926.0344682920258
      contact_stabilization_c6b_best_score: 4.129209365230054
      contact_stabilization_f4b_best_score: 4.230116382241249
      contact_stabilization_max_phase0_diff: 0.0
    101:
      phase0_epochs: 160
      phase1_to_4_epochs: 240
      total_epochs: 400
      phase0_grad_steps: 16000
      phase1_to_4_grad_steps: 24000
      total_grad_steps: 40000
      phase0_wall_clock_sec: 5977.796839475632
      phase1_to_4_wall_clock_sec: 14210.704789876938
      total_wall_clock_sec: 20188.50162935257
      total_wall_clock_hours: 5.607917119264602
      parameter_count: 392141
      estimated_train_update_tflops: 316.2225024
      phase0_final_val_loss: 1.1572550168404212
      phase1_to_4_best_val_loss: 0.29426419276457566
      contact_stabilization_c6b_epochs: 50
      contact_stabilization_f4b_epochs: 30
      contact_stabilization_wall_clock_sec: 920.2289579169592
      contact_stabilization_c6b_best_score: 4.259247655514628
      contact_stabilization_f4b_best_score: 4.407718196045607
      contact_stabilization_max_phase0_diff: 0.0
    2024:
      phase0_epochs: 160
      phase1_to_4_epochs: 240
      total_epochs: 400
      phase0_grad_steps: 16000
      phase1_to_4_grad_steps: 24000
      total_grad_steps: 40000
      phase0_wall_clock_sec: 5914.035931825638
      phase1_to_4_wall_clock_sec: 14767.207267045975
      total_wall_clock_sec: 20681.243198871613
      total_wall_clock_hours: 5.744789777464336
      parameter_count: 392141
      estimated_train_update_tflops: 316.2225024
      phase0_final_val_loss: 1.1462280612725477
      phase1_to_4_best_val_loss: 0.29090602008196026
      contact_stabilization_c6b_epochs: 50
      contact_stabilization_f4b_epochs: 30
      contact_stabilization_wall_clock_sec: 933.9894265829353
      contact_stabilization_c6b_best_score: 4.229774649720639
      contact_stabilization_f4b_best_score: 4.468256274238229
      contact_stabilization_max_phase0_diff: 0.0
  continuous_rssm:
    42:
      base_epochs: 60
      ar1_dagger_epochs: 16
      total_epochs: 76
      best_epoch: 61
      best_val_loss: 0.4348871593291943
      total_grad_steps: 7600
      base_wall_clock_sec: 2758.287449833355
      ar1_dagger_wall_clock_sec: 778.0765965420287
      total_wall_clock_sec: 3536.3640463753836
      total_wall_clock_hours: 0.9823233462153843
      parameter_count: 380460
      estimated_train_update_tflops: 58.29255936
      dagger_generations_collected: 3
      device: mps
    101:
      base_epochs: 60
      ar1_dagger_epochs: 16
      total_epochs: 76
      best_epoch: 61
      best_val_loss: 0.44028351398614735
      total_grad_steps: 7600
      base_wall_clock_sec: 2642.4438927922165
      ar1_dagger_wall_clock_sec: 775.8391683750087
      total_wall_clock_sec: 3418.2830611672252
      total_wall_clock_hours: 0.9495230725464514
      parameter_count: 380460
      estimated_train_update_tflops: 58.29255936
      dagger_generations_collected: 3
      device: mps
    2024:
      base_epochs: 60
      ar1_dagger_epochs: 17
      total_epochs: 77
      best_epoch: 62
      best_val_loss: 0.4504756721166464
      total_grad_steps: 7700
      base_wall_clock_sec: 2640.655221124296
      ar1_dagger_wall_clock_sec: 826.2417404999724
      total_wall_clock_sec: 3466.8969616242684
      total_wall_clock_hours: 0.963026933784519
      parameter_count: 380460
      estimated_train_update_tflops: 59.05956672
      dagger_generations_collected: 3
      device: mps
  deep_gru:
    42:
      base_epochs: 59
      ar1_dagger_epochs: 40
      total_epochs: 99
      best_epoch: 90
      best_val_loss: 0.5676361459952134
      total_grad_steps: 9900
      base_wall_clock_sec: 2750.0777355015744
      ar1_dagger_wall_clock_sec: 2026.1408703329507
      total_wall_clock_sec: 4776.218605834525
      total_wall_clock_hours: 1.3267273905095902
      parameter_count: 338868
      estimated_train_update_tflops: 67.632630912
      dagger_generations_collected: 8
      device: mps
    101:
      base_epochs: 0
      ar1_dagger_epochs: 80
      total_epochs: 80
      best_epoch: 68
      best_val_loss: 0.5387146770954132
      total_grad_steps: 8000
      base_wall_clock_sec: 0.0
      ar1_dagger_wall_clock_sec: 4026.366101166932
      total_wall_clock_sec: 4026.366101166932
      total_wall_clock_hours: 1.1184350281019255
      parameter_count: 338868
      estimated_train_update_tflops: 54.65263104
      dagger_generations_collected: 14
      device: mps
    2024:
      base_epochs: 0
      ar1_dagger_epochs: 80
      total_epochs: 80
      best_epoch: 80
      best_val_loss: 0.5893793037304511
      total_grad_steps: 8000
      base_wall_clock_sec: 0.0
      ar1_dagger_wall_clock_sec: 4009.184660000028
      total_wall_clock_sec: 4009.184660000028
      total_wall_clock_hours: 1.1136624055555633
      parameter_count: 338868
      estimated_train_update_tflops: 54.65263104
      dagger_generations_collected: 14
      device: mps
  continuous_convlstm:
    42:
      base_epochs: 54
      ar1_dagger_epochs: 0
      total_epochs: 54
      best_epoch: 54
      best_val_loss: 0.49989402294158936
      total_grad_steps: 5400
      base_wall_clock_sec: 0.0
      ar1_dagger_wall_clock_sec: 0.0
      total_wall_clock_sec: 4694.570951334084
      total_wall_clock_hours: 1.30404748648169
      parameter_count: 355420
      estimated_train_update_tflops: 38.69244288
      dagger_generations_collected: 0
      device: mps
```

### `results/ssot_eval_metrics.json`
> 3-seed ALIF standby core vs end-to-end closed-loop energy summary [unity_physx4_pil duplicates & curve arrays pruned]

```yaml
energy_summary:
  framing_note: SPWM's primary advantage over ANN-Rate is closed-loop dynamical stability (+23.4 pp PIL grasp success) and 1.0% sensory noise retention (+24.7 pp absolute, 2.0x better relative retention on N=25 val-selected checkpoints), not E2E energy savings (1.0979 mJ/step matches ANN-Rate; 48.14 nJ Loihi-2 core reduction is 0.004% of E2E power). The 4.94x Loihi-2 recurrent core reduction (12.22 +- 0.19 nJ/step, 0.244 mW @ 20 Hz, SOPs excluding passive leak) is an always-on standby state-estimation benefit when batched MPPI rollouts are dormant; the 1.93x E2E reduction vs. Continuous RSSM (2.1236 mJ/step) comes from M1's compact MLP rollout architecture.
  spwm_3seed:
    spike_rate_pct: [12.15101902683576,0.19292822552027353]
    sops_per_step: [8150.0,129.11622671066561]
    energy_neuro_nj: [12.224897222518921,0.19410122913143696]
    power_20hz_mw: [0.24449794445037845,0.0038820245826287356]
    speedup_vs_own_gpu: [4.938695124456028,0.07913639089753713]
    e2e_step_energy_mj: [1.0978792840972222,1.9410122912719746e-07]
    e2e_power_20hz_mw: [21.957585681944447,3.882024584381028e-06]
  baselines:
    ANN-Rate:
      paradigm: Continuous ANN
      memory_type: Continuous Leaky Rate
      params: 392141
      spike_rate: 0.0
      sops_per_step: 0
      recurrent_macs: 67072
      recurrent_flops: 134144
      energy_neuro_nj: null
      energy_gpu_nj: 60.364799999999995
      energy_ratio_vs_gpu: 1.0
      power_20hz_mw: 1.207296
      cumulative_energy_h100_uj: 6.036479999999999
      encoder_macs: 882688
      encoder_energy_nj: 794.4191999999999
      mppi_rollout_macs: 1218969600
      mppi_rollout_energy_nj: 1097072.64
      e2e_step_energy_nj: 1097927.4239999999
      e2e_step_energy_mj: 1.0979274239999999
      e2e_all_gpu_energy_mj: 1.0979274239999999
      e2e_power_20hz_mw: 21.958548479999997
    Deep GRU:
      paradigm: Continuous ANN
      memory_type: 2-Layer Deep GRU
      params: 338868
      spike_rate: 0.0
      sops_per_step: 0
      recurrent_macs: 299520
      recurrent_flops: 599040
      energy_neuro_nj: null
      energy_gpu_nj: 269.568
      energy_ratio_vs_gpu: 1.0
      power_20hz_mw: 5.39136
      cumulative_energy_h100_uj: 26.956799999999998
      encoder_macs: 882688
      encoder_energy_nj: 794.4191999999999
      mppi_rollout_macs: 1942179840
      mppi_rollout_energy_nj: 1747961.856
      e2e_step_energy_nj: 1749025.8432
      e2e_step_energy_mj: 1.7490258432
      e2e_all_gpu_energy_mj: 1.7490258432
      e2e_power_20hz_mw: 34.980516864
    Continuous RSSM:
      paradigm: Continuous ANN
      memory_type: GRU + Gaussian Latent
      params: 380460
      spike_rate: 0.0
      sops_per_step: 0
      recurrent_macs: 365056
      recurrent_flops: 730112
      energy_neuro_nj: null
      energy_gpu_nj: 328.55039999999997
      energy_ratio_vs_gpu: 1.0
      power_20hz_mw: 6.571008
      cumulative_energy_h100_uj: 32.855039999999995
      encoder_macs: 882688
      encoder_energy_nj: 794.4191999999999
      mppi_rollout_macs: 2358312960
      mppi_rollout_energy_nj: 2122481.664
      e2e_step_energy_nj: 2123604.6336
      e2e_step_energy_mj: 2.1236046336
      e2e_all_gpu_energy_mj: 2.1236046336
      e2e_power_20hz_mw: 42.472092671999995
    Continuous ConvLSTM:
      paradigm: Continuous ANN
      memory_type: Spatial ConvLSTM (2D)
      params: 296892
      spike_rate: 0.0
      sops_per_step: 0
      recurrent_macs: 2359296
      recurrent_flops: 4718592
      energy_neuro_nj: null
      energy_gpu_nj: 2123.3664
      energy_ratio_vs_gpu: 1.0
      power_20hz_mw: 42.467327999999995
      cumulative_energy_h100_uj: 212.33664
      encoder_macs: 882688
      encoder_energy_nj: 794.4191999999999
      mppi_rollout_macs: 111311585280
      mppi_rollout_energy_nj: 100180426.752
      e2e_step_energy_nj: 100183344.53760001
      e2e_step_energy_mj: 100.18334453760001
      e2e_all_gpu_energy_mj: 100.18334453760001
      e2e_power_20hz_mw: 2003.6668907520004
```

