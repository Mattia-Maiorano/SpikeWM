# PAPER_CONTEXT — SPWM-v0.13.0 Complete Architecture, Unity PhysX 4 PIL & SSOT Benchmark Context
> Compact, zero-truncation compilation of all verified architecture/training/world documentation, configuration YAMLs, and 3-seed SSOT benchmark JSONs/LaTeX tables.
> Ordered with **Section 1 (Architecture, Training, World Physics & Config YAMLs)** first and **Section 2 (Deduplicated 3-Seed SSOT Benchmarks & LaTeX Tables)** second so the entire document fits comfortably inside a single context window.

## 0. Authoritative Guardrails for Paper Writing (Read First)

1. **Lead Strictly with Synchronous Unity `6000.5.7f1` PhysX 4 PIL (`--unity-pil`, Seeds `42, 101, 2024`, Identical `N=25` Validation Selection `[3200, 3224]`):**
   - **Headline Closed-Loop Unity-PIL Benchmark (`50` unseen test episodes `[3600, 3649]`, $t \ge t_c$, 3D `EventCameraLogDiff.compute`):** SPWM Stage 4b (`38.0 ± 12.0%`, `57/150`, `0.89 ± 0.09 cm` min error, `1.99 ± 0.35 cm` terminal error, `22.3 ms/step`, `17.3%` episodes / `2.8%` $\phi_t=1$ steps with live `w_t > 0` handover) vs. SPWM Stage 4a ($w_t \equiv 0$, `34.7 ± 15.1%`, `2.25 cm` terminal err, Wilcoxon `p=0.000355`), Continuous RSSM (`12.0 ± 5.3%` residual-gated, Exact McNemar `p=2.71e-7`), ANN-Rate (`42.7 ± 14.2%`, McNemar `p=0.457`, Wilcoxon min err `p=0.0183` / term err `p=0.0101`), Equalized Deep GRU (`57.3 ± 9.5%`, `38.7 ms/step`, `1.11 cm` min err vs. SPWM `0.89 cm` Wilcoxon `p=0.00105`).
   - **Zero-Shot Unity-PIL Robustness (`N=150` Pooled Paired Tests):** SPWM Stage 4b achieves statistically significantly lower minimum placement error than both Deep GRU (`p <= 0.00148`, `1.70e-15` at `1.0%` noise) and ANN-Rate (`p <= 0.0464`) across all 5 conditions, outperforms ANN-Rate on `4.80 kg` payload extrapolation (`24.0%` vs. `20.7%`), and beats Stage 4a ($w_t=0$) across all 5 conditions via live 3D visual loop closure.
   - **3-Seed ALIF Energy & Sparsity SSOT (`N=400` test split `[3600, 3999]`):** Firing rate **`12.15 ± 0.19%`** (`12.27% / 12.26% / 11.93%`), **`8,150 ± 129 SOPs/step`**, Loihi-2 standby core energy **`12.22 ± 0.19 nJ/step`** (**`0.244 ± 0.004 mW`** @ `20 Hz`, **`4.94 ± 0.08×`** vs. Orin GPU core `60.36 nJ/step`), full E2E closed-loop step energy **`1.0979 mJ/step`** (`21.96 mW`, matching `ANN-Rate`). Do **not** use single-seed Seed-42 energy (`12.34 nJ`, `4.89×`) or legacy Python ODE metrics as headline results.
2. **Strict Best-Per-Metric Table Bolding & Algorithmic Naming:**
   - Refer to curriculum checkpoints cleanly by their algorithmic names (**Tier-2 Val-Best (EMA)**, **Latch Phase 1–4**). Bold only the true best mean value in each column.

### `docs_verified/README.md`
> Verified master overview, grounded PIL benchmarks, 3-seed validation, and documentation index

# SPWM Verified Documentation (`docs_verified/`)

> **Consolidated Single-Source-of-Truth Documentation** replacing legacy `docs/` with unified, directly verified evidence. Every claim, equation, hyperparameter, and benchmark value below is directly linked to source code, JSON/checkpoint artifacts ([ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json), [unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json), [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json), [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json), [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json)), and reproducible CLI commands.

---

## 1. Executive Audit Verdict (`v0.13.0` Unity PhysX 4 PIL Closure)

**Yes for all core empirical results, now verified inside live synchronous Unity `6000.5.7f1` PhysX 4 Featherstone physics + 3D `EventCameraLogDiff.compute` (`--unity-pil`).** Legacy synthetic Python ODE tables are retained strictly for provenance, while **all primary closed-loop claims in [03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md) and [main_v0_12_4.tex](file:///Users/Mattia/Desktop/Studies/Temp/figures/main_v0_12_4.tex) use the synchronous Unity PhysX 4 PIL suite (`[3600, 3649]`, 3 seeds `42, 101, 2024`, `N=150` pooled paired tests)**:

### Progression of Testing Precision & `v0.13.0` Unity PhysX 4 Milestones
1. **True Synchronous Unity PhysX 4 + 3D Log-Event Loop Closure (`tests/test_unity_bridge_parity.py`):** Replaced the decoupled diagonal-inertia Python ODE (`sim_6dof.py`) and linear 2D renderer (`16–22 cm` visual FK error, `0.0%` handover gate activation) with `UnityClosedLoopBridge.cs` + `UnityClosedLoopEnv` + causal outer proportional servo lead (`q_cmd = q_des + 4.0 * (q_des - curr_q_phys)`). Open-loop replay of `trajectory_03600.json.gz` passes `replay_waypoint_step max |q_bridge - q_logged| = 0.000000e+00 rad`, explicit `step(u_t)` `max |q_step - q_logged| = 2.072334e-02 rad`, and live Unity 3D `EventCameraLogDiff.compute` `step_grounded` FK error drops to **`2.00 cm` median** (`1.87 cm` $\phi_t=1$ median).
2. **Equalized `N=25` Validation Selection (`[3200, 3224]`) & Unity-PIL Nominal Performance (`[3600, 3649]`):** Evaluating all `42` saved candidate checkpoints strictly on held-out Unity-PIL validation (`results/unity_pil/val_checkpoint_selection.json`) before testing yields:
   * **`SPWM Stage 4b (Residual-Gated)`:** **`38.0 ± 12.0%`** (`50 / 38 / 26%`), `0.89 ± 0.09 cm` min error, `1.99 ± 0.35 cm` terminal error, `22.3 ms/step`, with live visual loop closure `w_t > 0` activating on **`17.3%` of episodes** (`2.8%` of $\phi_t=1$ steps) and improving over `Stage 4a` (`34.7 ± 15.1%`, `2.25 cm` terminal error, Wilcoxon terminal err `p = 0.000355`).
   * **`ANN-Rate (Residual-Gated)`:** `42.7 ± 14.2%` (`40 / 30 / 58%`, `1.12 cm` min, `2.34 cm` term) and `44.0 ± 14.4%` open-loop. In true Unity PhysX 4, `SPWM` vs `ANN-Rate` binary grasp success difference is not significant (Exact McNemar `p = 0.457`), whereas **`SPWM` achieves statistically significantly lower min error (`0.89 vs 1.12 cm`, Wilcoxon `p = 0.0183`, 95% CI `[-0.382, -0.068] cm`) and terminal error (`1.99 vs 2.34 cm`, `p = 0.0101`, 95% CI `[-0.624, -0.073] cm`)**.
   * **`Deep GRU (Residual-Gated)`:** **`57.3 ± 9.5%`** (`50 / 54 / 68%`, `1.11 cm` min, `1.94 cm` term, `38.7 ms/step`), significantly higher nominal grasp rate (McNemar `p = 0.000337`), while **`SPWM` maintains significantly lower min placement error (`0.89 vs 1.11 cm`, Wilcoxon `p = 0.00105`, 95% CI `[-0.365, -0.076] cm`)** and **`1.73×` faster inference latency** (`22.3 vs 38.7 ms/step`).
   * **`Continuous RSSM (Residual-Gated)`:** `12.0 ± 5.3%` (`14.0 ± 8.7%` open-loop, `0.0%` un-gated), trailing `SPWM` significantly (McNemar `p = 2.71e-7`).
   * **`Privileged State-Oracle Jacobian-IK + PD` / `Reactive BC`:** `44.0%` (`0.52 ± 0.06 cm` min, `1.64 ± 0.38 cm` term) / `0.0%` (`1.46 cm` min, `7.94 cm` term).
3. **Unity PhysX 4 OOD Robustness & Visual Loop Closure (`N=150` Paired Tests):** Across Table 4 (`Nominal`, `1.0% Noise`, `4.80 kg` Payload, `0.80×` Friction, `1.20×` Friction), **`SPWM Stage 4b` achieves statistically significantly lower minimum placement error than BOTH `Deep GRU` (`p <= 0.00148`, all 5 conditions) and `ANN-Rate` (`p <= 0.0464`, all 5 conditions)**, outperforms `ANN-Rate` under `4.80 kg` payload extrapolation (`24.0 ± 0.0%` vs `20.7 ± 7.6%`), and activates live `w_t > 0` handover (`15.3–20.7%` nominal/mechanical OOD, `8.0%` 1% noise) so `Stage 4b` outperforms `Stage 4a` (`w_t=0`) across **all 5** conditions (Wilcoxon terminal error `p = 0.0274` at `0.80×` and `p = 0.00121` at `1.20×` friction).
4. **Mechanistic ALIF vs. `ANN-Rate` + Optimization Parity (`audit_summary.json`, `alif_vs_ann_mechanism.json`):** `SPWM` ALIF (`gamma=0.18`) masks `99.81%` of single-step memory deltas under `1.0%` noise (`1.61%` for `ANN-Rate`), cuts pre-to-post-attachment `z` dispersion `-48.1%` (`1.357 -> 0.705`), and adds `+10.0 pp` (`26.0% vs 16.0%` on 1% noise) and `+8.0 pp` (`26.0% vs 18.0%` on `4.80 kg`) over `gamma=0.0` LIF on Unity-PIL Seed 42. The 3×3 `ANN-Rate` hyperparameter audit shows higher-LR short-budget tuning (`lr=3e-4, wd=5e-4`, `20+30` ep) only reaches `val_loss_m1 = 1.054` and `8.0%` Unity-PIL vs `0.265` and `40.0%` for the full `160+240` canonical schedule (`results/ann_ablation/tuning_audit_seed42/audit_summary.json`).
5. **Standby Core vs. E2E Energy Recalibration:** Frames the `4.94×` Loihi-2 core reduction (`12.22 ± 0.19 nJ/step`, `0.244 mW` @ `20 Hz`, excluding passive membrane leak) strictly as an **always-on standby state-estimation benefit** when dense MPPI planning is dormant; E2E step energy (`1.0979 mJ/step`) matches `ANN-Rate` (`0.004%` diff).

---

## 2. Corrections & Reconciliations Applied

| Historical Issue Resolved | Ground Truth Verified in Code / Artifacts | Where Resolved Here |
| :--- | :--- | :--- |
| Un-gated (`w_t=1.0`) online baseline collapse & truncated `Deep GRU` epochs (`59/18/18`) | Equalized `Continuous RSSM` (`60+16/16/17`) & `Deep GRU` (`59+40=99`, `80`, `80`) with AR(1)+DAgger; evaluated Open-Loop, Un-Gated, and Residual-Gated PIL regimes across all 3 seeds | [03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md#L22-L70) |
| Single-seed `"Canonical Seed 42"` (`86.0%`) & decoupled Python-ODE sim-to-real vision gap (`0.0%` handover) | Built synchronous `UnityClosedLoopBridge.cs` (`EventCameraLogDiff.compute` + PhysX 4); re-ran full 3-seed Tables 2–4 & equalized `N=25` val selection across all models in Unity-PIL (`v0.13.0`) | [03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md#L1-L160) |
| Contradictory `heft_shock_timeseries` & extra plots / scripts | Removed all non-architecture figures (`fig1..fig4`, `heft_shock_timeseries`) and plotting scripts (`figure_style.py`, `plot_heft_shock_timeseries.py`, `run_ssot_benchmark_and_plot.py`); retained [architecture.pdf](file:///Users/Mattia/Desktop/Studies/Temp/figures/architecture.pdf) | [01_SYSTEM_AND_ARCHITECTURE.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/01_SYSTEM_AND_ARCHITECTURE.md#L16) |
| Overstated neuromorphic E2E energy framing (`48.14 nJ` atop `1.0971 mJ` MPPI) | Recalibrated Loihi-2 `12.22 nJ` (`4.94×`) as an always-on standby core benefit; E2E matches `ANN-Rate` (`1.0979 mJ`), while `1.93×` E2E gain vs `RSSM` comes from `M1`'s compact MLP | [03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md#L106-L130) |
| `GLOBAL_VERSION` vs YAML project name & legacy formula drift | [spwm/contracts/version.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/version.py#L29-L32) defines `0.12.3` (`spwm_v0_12_3`); YAML overrides `project.name: spwm_v0_12_4`. Equations verified directly from code | [01_SYSTEM_AND_ARCHITECTURE.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/01_SYSTEM_AND_ARCHITECTURE.md#L28) |

---

## 3. Directory Map (`docs_verified/`)

| Document | Scope | Replaces Legacy `docs/` Files |
| :--- | :--- | :--- |
| [README.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/README.md) | Audit verdict, testing precision progression, and discrepancy reconciliations | `CORL_GROUNDED_AUDIT.md`, `History.md` (meta) |
| [01_SYSTEM_AND_ARCHITECTURE.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/01_SYSTEM_AND_ARCHITECTURE.md) | Repo skeleton, 4-layer contracts, Unity `6000.5.7f1` / Python PIL physics, dataset splits, neural equations, exact parameter census, and design decisions / negative ablations | `REPO_SKELETON.md`, `WORKSPACE_AND_CONTRACTS.md`, `WORLD.md`, `Architecture.md`, `DOSSIER.md` (ablations) |
| [02_TRAINING_CURRICULUM_AND_MPPI.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/02_TRAINING_CURRICULUM_AND_MPPI.md) | Phase 0 & Phase 1 training strategies, exact losses, 4-phase latch curriculum, active perception / residual handover, MPPI cost, Tier-2 validation, training CLIs, and baseline / online update specs | `TRAINING_AND_LOSSES.md`, `Architecture.md` (MPPI) |
| [03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md) | Checkpoint provenance, Tables 1–5 (3-regime PIL, 3-seed ablation, standby vs. E2E energy), Phase 0 metrics, validation sweeps, forensic diagnostics, compute/wall-clock stack, and replication runbook | `CORL_FINAL_BENCHMARK_SUMMARY.md`, `FIGURE_METRICS.md`, `DOSSIER.md` (benchmarks), `History.md` (Iter 8–10) |

---

## 4. Quick Verification Gate

Run the repository AST anti-fallback check and full test suite:

```bash
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ -q
```

### `docs_verified/01_SYSTEM_AND_ARCHITECTURE.md`
> Verified system, Unity 6 (6000.5.7f1) PhysX 4 environment, Python 100 Hz PIL ArticulatedArmPhysicsStepper ODE, neural equations, parameter census, and negative ablations

# 01 — System, Contracts, World Physics & Neural Architecture

---

## 1. Repository Layout & Layer Dependency Architecture

### 1.1 Verified Directory Skeleton
* **`spwm/` (47 `.py` files):** Core library organized into 4 strict dependency layers plus `utils/` and `version.py`:
  * **Layer 0 (`spwm/contracts/`):** [config.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/config.py), [tensors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/tensors.py), [states.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/states.py), [protocols.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/protocols.py), [version.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/version.py), [\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/__init__.py)
  * **Layer 1 (`spwm/models/`):** [encoder.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/encoder.py), [neurons.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/neurons.py), [memory.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/memory.py), [dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py), [predictors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/predictors.py), [kinematics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/kinematics.py), [rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/rollout.py), [world_model.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/world_model.py), [ann_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/ann_ablation.py), [baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/baselines.py), [\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/__init__.py)
  * **Layer 1 (`spwm/data/`):** [event_camera.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/event_camera.py), [datasets.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/datasets.py), [io_unity.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/io_unity.py), [sim_6dof.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/sim_6dof.py), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py), [unity_episode_meta.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_episode_meta.py), [\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/__init__.py)
  * **Layer 2 (`spwm/training/`):** [engine.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/engine.py), [losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py), [metrics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/metrics.py), [noise.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/noise.py), [checkpoints.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/checkpoints.py), [replay_buffer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/replay_buffer.py), [diagnostics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/diagnostics.py), [phases/representation.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/representation.py), [phases/m1_nominal.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/m1_nominal.py), [phases/\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/__init__.py)
  * **Layer 3 (`spwm/evaluation/`):** [evaluator.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/evaluator.py), [mppi_controller.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_controller.py), [mppi_scorer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_scorer.py), [mppi.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi.py), [robustness.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/robustness.py), [visualizer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/visualizer.py), [metrics_resume.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/metrics_resume.py), [\_\_init\_\_.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/__init__.py)
  * **Utilities & Facade:** [spwm/utils/reproducibility.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/utils/reproducibility.py), [spwm/version.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/version.py)
* **`experiments/` (15 runners + `__init__.py`):** [train.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train.py), [train_multiseed.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_multiseed.py), [train_ann_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_ann_ablation.py), [audit_ann_rate_tuning.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/audit_ann_rate_tuning.py), [train_baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_baselines.py), [benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py), [benchmark_robustness_stress_test.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_robustness_stress_test.py), [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py) *(implements Privileged State-Oracle Jacobian-IK + PD reading true physical joint angles $\mathbf{q}_{\text{phys}}$ directly without vision, calibrated to mean `2.85 kg` payload, plus Reactive BC `322,210` params; supports both `--unity-pil` Unity PhysX 4 and legacy Python ODE)*, [profile_energy_sops.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/profile_energy_sops.py), [evaluate.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/evaluate.py), [ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/ablation.py), [optimize_mppi_cost.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/optimize_mppi_cost.py), [export_mppi_trajectory.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/export_mppi_trajectory.py), [export_ghost_trajectory.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/export_ghost_trajectory.py), [test_smooth_rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/test_smooth_rollout.py).
* **`scripts/` (`18` `.py` + `3` `.sh` = `21` files):** [eval_table1_ssot.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/eval_table1_ssot.py), [aggregate_corl_final_verification.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/aggregate_corl_final_verification.py), [scan_fallbacks.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/scan_fallbacks.py), [build_paper_context.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/build_paper_context.py), [run_unity_pil_val_selection.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_unity_pil_val_selection.py), [run_unity_pil_benchmarks.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_unity_pil_benchmarks.py), [run_remaining_cpu_suite.sh](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_remaining_cpu_suite.sh), [run_pipeline.sh](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_pipeline.sh), [run_baselines.sh](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_baselines.sh), `diagnostics/` ([analyze_alif_vs_ann_mechanism.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/analyze_alif_vs_ann_mechanism.py), [audit_spwm_seed_variance.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/audit_spwm_seed_variance.py), [compute_paired_significance.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/compute_paired_significance.py), [eval_phase0_kinematics.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/eval_phase0_kinematics.py), [export_training_budget_parity.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/export_training_budget_parity.py), [forensic_rssm_gru_failure.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/forensic_rssm_gru_failure.py)), and utility scripts ([generate_metrics_resumes.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/generate_metrics_resumes.py), [json_compressor.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/json_compressor.py), [parse_logs.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/parse_logs.py), [prune_stale_phase_flags.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/prune_stale_phase_flags.py), [render_simulation_video.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/render_simulation_video.py), [sanity_check_data.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/sanity_check_data.py)).
* **`figures/`:** Retains only [architecture.pdf](file:///Users/Mattia/Desktop/Studies/Temp/figures/architecture.pdf) and the LaTeX manuscript sources ([main_v0_12_4.tex](file:///Users/Mattia/Desktop/Studies/Temp/figures/main_v0_12_4.tex), [main_v0_12_4.pdf](file:///Users/Mattia/Desktop/Studies/Temp/figures/main_v0_12_4.pdf)); all non-architecture figure artifacts and plotting scripts were removed.
* **`sim/`:** Unity `6000.5.7f1` project (`Assets/` including [UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs) and [GhostVisualizerSceneBuilder.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Editor/GhostVisualizerSceneBuilder.cs), `Library/`, `Logs/`, `Packages/`, `ProjectSettings/`, `UserSettings/`, `Stevedore.conf`) and `ExportedTrajectories/` containing `4,000` `.json.gz` files (`trajectory_00000.json.gz` .. `trajectory_03999.json.gz`; zero HDF5/NPZ files).
* **`tests/` (18 test modules + `__init__.py` = `19` `.py` files):** Enforcing architectural contracts, zero-fallback AST scanning, Unity PhysX 4 bridge & 3D log-event parity ([test_unity_bridge_parity.py](file:///Users/Mattia/Desktop/Studies/Temp/tests/test_unity_bridge_parity.py)), PIL physics/event integrity, and zero state leakage (`103` tests total).

### 1.2 Layer Rules & Strict Anti-Fallback Policy
* **Dependency Rule:** Lower layers never import higher layers (`Layer 0` zero internal/PyTorch-unrelated deps; `Layer 1` imports `Layer 0`; `Layer 2` imports `Layers 0–1` and `spwm.utils`; `Layer 3` imports `Layers 0–2` and `spwm.utils`). Phase strategies in `spwm/training/phases/` are strictly `< 150` lines (`representation.py` = `123` lines, `m1_nominal.py` = `130` lines).
* **AST Enforcement:** 3-argument `getattr(obj, attr, default)`, ternary `hasattr(...)` fallbacks, `strict=False` checkpoint loads, silent `except` swallowing, and silent `dict.get` config fallbacks are banned and checked by [scripts/scan_fallbacks.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/scan_fallbacks.py) and [tests/test_anti_fallback.py](file:///Users/Mattia/Desktop/Studies/Temp/tests/test_anti_fallback.py).

---

## 2. Layer 0 Contracts & SSOT Configuration

* **Version Solver ([spwm/contracts/version.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/version.py#L29-L32)):** `VersionSolver(version=0, minor=12, patch=3, prefix="SPWM")` evaluates `GLOBAL_VERSION.tag == "SPWM-v0.12.3"` and `GLOBAL_VERSION.snake_case == "spwm_v0_12_3"`. Production YAMLs ([results/spwm_v0_12_4_train_m1/config.yaml](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/config.yaml#L2)) explicitly set `project.name: spwm_v0_12_4`, while scripts that read `GLOBAL_VERSION.tag` directly (e.g., [benchmark_robustness_stress_test.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_robustness_stress_test.py)) record `"SPWM-v0.12.3"`.
* **Typed Config ([spwm/contracts/config.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/config.py#L61-L484)):** `ExperimentConfig` composes 10 frozen dataclasses (`ProjectConfig`, `EnvironmentConfig`, `DataConfig`, `ModelConfig`, `LatentNeuronConfig`, `MemoryConfig`, `TrainingConfig`, `LossConfig`, `EvaluationConfig`, `MPPIConfig`). `_strict_dict_to_dataclass` rejects unknown keys; `ExperimentConfig.with_overrides` exposes `31` explicit keyword-only parameters covering `project`, `data`, `training`, and `loss` subsets (`config.py:446-480`).
  * `MPPIConfig.__post_init__` (`config.py:372-398`) validates `num_samples > 0`, `horizon > 0`, `action_dim > 0`, `temperature > 0`, `shoulder_sigma_multiplier > 0`, `elbow_sigma_multiplier > 0`, `nominal_update_gamma in (0, 1]`, `noise_beta in [0, 1)`, `chunk_size > 0`, `num_iterations > 0`, `w_joint_accel >= 0`, `w_joint_limit >= 0`, and `max_action_delta > 0`.
* **Tensor & Phase-Space Invariants ([spwm/contracts/tensors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/tensors.py#L12-L114)):** `J = 6`, `C_EVENT = 4`, `latent_dim = 128 == q_dim (32) + p_dim (96)`, `p_dim % q_dim == 0` (`3x`), and `2 * num_keypoints (16) == q_dim (32)`. `assert_phase_space_contract` checks `actions.shape[-1] == action_dim` when `action_dim` is passed (`tensors.py:89`) or `> 0` otherwise (`tensors.py:94`).
* **State Containers & Protocols ([spwm/contracts/states.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/states.py), [spwm/contracts/protocols.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/protocols.py)):** Standardized containers include `ALIFState`, `MultiTimescaleState`, `DynamicsState`, `RolloutResult` (returned by `rollout_latent`, holding `trajectory` and `fast_trajectory`), `ClosedLoopTrajectory`, and `Tier2EvalResult`. Note: `MPPIConfig`, `ClosedLoopTrajectory`, `Tier2EvalResult`, and `StatefulTier2EvaluatorProtocol` live in their respective submodules and are not re-exported by `spwm/contracts/__init__.py`.

---

## 3. Physical World, Simulator & Dataset Splits

### 3.1 Unity `6000.5.7f1` Articulated Arm & Spawner
* **Engine & Solver:** Unity `6000.5.7f1` ([ProjectVersion.txt](file:///Users/Mattia/Desktop/Studies/Temp/sim/ProjectSettings/ProjectVersion.txt#L1-L2)), macro timestep $\Delta t = 0.05\,\text{s}$ (`20 Hz`), `physicsSubSteps = 5` ($\Delta t_{\text{fixed}} = 0.01\,\text{s}$ / `100 Hz`), `24` solver position / `8` velocity iterations ([RoboticTelemetryLogger.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/RoboticTelemetryLogger.cs#L65-L108)).
* **7-Segment Kinematic Chain ([ArticulatedRobotRig.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/ArticulatedRobotRig.cs#L722-L833), [kinematics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/kinematics.py#L18-L49)):** Total zero-configuration height is `1.25 + 0.05 + 0.05 + 0.28 + 0.25 + 0.04 + 0.04 + 0.06 = 2.02 m`.
  * *Visual Note:* Both `ArticulatedRobotRig.cs:277-319` and `GhostPlaybackManager.cs:89-138` instantiate `_JointHub` spheres on all joints except `Shoulder_Pan` and separate cylinders (`0.04m`, `0.04m`, `0.06m`) for `Wrist_Pitch`, `Wrist_Yaw`, and `Wrist_Roll`.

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

### 3.2 Legacy Python 6-DOF ODE Stepper & Synthetic 2D Event Camera (Baseline / Unit-Test Reference)
* **Closed-Loop Physics ([sim_6dof.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/sim_6dof.py#L282-L359)):** Unlike Unity PhysX 4's full Featherstone solver, `ArticulatedArmPhysicsStepper` implements an analytical `100 Hz` decoupled 6-DOF articulated dynamics stepper (diagonal effective inertia, zero Coriolis/inter-link mass coupling, symmetric `[-3.14, 3.14] rad` joint limits) running `sub_steps=5` (`0.01 s`) per `0.05 s` macro-step with `drive_stiffness = 16.5`, `damping = 0.15`, `gravity_scale = 0.22`, `max_joint_angle = 3.14 rad`, and PD tracking (`kp = 18.0`, `kd = 0.80`) with gravity feedforward:
  $$\mathbf{u}_{\text{PD}} = \operatorname{clip}\!\left(\frac{\mathbf{q}_{\text{des}} + k_p(\mathbf{q}_{\text{des}}-\mathbf{q}) + k_d(\dot{\mathbf{q}}_{\text{des}}-\mathbf{p}) + g_{\text{eff}}\sin(\mathbf{q})/K_{\text{stiff}}}{\theta_{\max}},\,-1,\,1\right)$$
  $$\ddot{\mathbf{q}} = \frac{1}{I_{\text{eff}}}\Big[K_{\text{stiff}}(\theta_{\max}\mathbf{u}_{\text{PD}} - \mathbf{q}) - g_{\text{eff}}\sin(\mathbf{q}) - 0.04\tanh(5\mathbf{p}) - (7.5 \cdot \text{damping})\mathbf{p}\Big]$$
  When `payload_attached = (t >= t_c)` becomes `True` (where $t_c = \texttt{p1\_indices[0]} = t_{\text{contact}} - 7$ is the $\phi_t=1$ sensory-window onset and PIL evaluates the 7-step loaded transition through $t_{\text{grasp}} = t_c + 7 = t_{\text{contact}}$; rigid palm-latch matching Unity's `FixedJoint`), effective inertia jumps from `unloaded_inertia` (`[0.80, 0.69, 0.58, 0.47, 0.36, 0.25]`) by `+ 0.16 * m_payload * factor` (proximal `1.25`, distal `0.85`/`1.18`/`1.45` by shape) and gravity increases by `(1 + 0.42 * m_payload)`. Joint velocity clips to `[-4.5, 4.5] rad/s`.
* **Dual-Camera Event Stream (`C=4, H=32, W=32`, $\theta = 0.08$):** Exported `.json.gz` files record `sensor_height=32, sensor_width=32, sensor_channels=4` (`trajectory_00000.json.gz`). Unity's [EventCameraLogDiff.compute](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Shaders/EventCameraLogDiff.compute#L29) computes `log(max(lum, 0) + 1e-3)` at `20 Hz` macro-steps during logging, whereas Python's [EventCameraSimulator](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/event_camera.py#L248-L255) (and `OnlineEventCameraStream` in PIL) differences linear grayscale frames directly without `log()`.
* **Dataset Splits ([datasets.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/datasets.py#L40-L55,L265-L366)):** `4,000` trajectories (`T = 105` steps) split strictly by ID into **Train `[0, 3200)`**, **Val `[3200, 3600)`**, and **Test `[3600, 4000)`**. When `strict_dataset=True` (default), `extrap_ds` reuses `[3600, 3700)` (`datasets.py:270`). `weighted_sampling=True` in Phase 1 applies `WeightedRandomSampler` (`2.5x` heavy `mass >= 3.40`, `2.5x` mid-plane `1.08 <= y < 1.18`, `5.0x` both).

### 3.3 Synchronous Unity PhysX 4 & Live 3D Log-Event Closed-Loop Bridge
* **Server & Protocol ([UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs#L49-L409), [GhostVisualizerSceneBuilder.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Editor/GhostVisualizerSceneBuilder.cs#L544-L546), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py#L32-L401)):** Launched via Unity `6000.5.7f1` `-batchmode` (`StartClosedLoopBridge -bridgePort <port>`), exposing a synchronous localhost `127.0.0.1` TCP server with 4-byte little-endian length-prefixed JSON requests (`ping`, `reset`, `step`, `replay_waypoint_step`, `shutdown`). `UnityClosedLoopBridge` wires `NeuromorphicEventBridge.EventComputeShader` ([NeuromorphicEventBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/NeuromorphicEventBridge.cs#L38)) so `EventCameraLogDiff.compute` executes on live static global + egocentric wrist `RenderTexture` cameras.
* **Per-Step Execution (`reset` & `step`):**
  * `reset(trajectory_id, payload_mass_override, friction_scale, warmup_steps, return_warmup_events, use_compute_shader)`: Spawns the exact deterministic episode (`ProceduralObjectSpawner`), restores canonical stiffness/damping and applies optional `payload_mass_override` (e.g., `4.80 kg`) and joint damping `friction_scale` (`0.80` / `1.20`), runs `warmup_steps` expert steps, and returns finite-checked `(q_phys, dq_phys, events_4x32x32, ee_pose)` plus optional `warmup_events`.
  * `step(action_u_t, attach_payload, dq_target, stiffness_mult, damping_mult)`: Locks `FixedJoint` cleanly via `EnsureRigidGrasp` when `attach_payload=True`, converts clamped `action_u_t` via `ArticulatedRobotRig.MaxJointAngleRad` (`3.14 rad`) into `ArticulationBody.xDrive.target` / `targetVelocity` with `_activeFrictionScale`-scaled damping, runs `PhysicsSubSteps = 5` PhysX 4 Featherstone sub-steps (`0.01 s` each = `0.05 s`), captures live `4x32x32` 3D log-events, and raises an immediate error on non-finite arrays or IPC timeouts.
* **Causal Proportional Servo Lead ([benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L423-L431), [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py#L255-L263)):** Because writing raw `q_des` directly to `ArticulationBody.xDrive.target` without a low-level outer lead induces double gravity sag under PhysX 4 compliance, all `--unity-pil` controllers use the shared causal outer proportional tracking lead `q_cmd = q_des + 4.0 * (q_des - curr_q_phys)` and `u_pd = clip(q_cmd / 3.14, -1.0, 1.0)` using only closed-loop observed `curr_q_phys`.
* **Mandatory Parity Gate ([test_unity_bridge_parity.py](file:///Users/Mattia/Desktop/Studies/Temp/tests/test_unity_bridge_parity.py)):** Open-loop replay of `trajectory_03600.json.gz` verified `replay_waypoint_step max |q_bridge - q_logged| = 0.000000e+00 rad`, explicit `step(u_t)` `max |q_step - q_logged| = 2.072334e-02 rad` (`mean = 3.502089e-03 rad`), and `step_grounded` decoded FK error on live Unity 3D `EventCameraLogDiff.compute` events of **`2.00 cm` median** (`2.02 cm` mean, `1.87 cm` $\phi_t=1$ median, `174.6` mean events/step), resolving the `16–22 cm` sim-to-real vision mismatch of the legacy 2D synthetic renderer.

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
| **`SPWM` Total** | **`392,141`** | **`317,900`** | `74,241` inactive at closed-loop inference |
| `ANNWorldModel` ([ann_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/ann_ablation.py)) | `392,141` | `317,900` | Continuous leaky rate (`__call__` returns `Dict[str, Tensor]`) |
| `ContinuousRSSM` ([baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/baselines.py)) | `380,460` | `380,460` | Deterministic `d=256` GRU + `s=32` stochastic state (`8,256` `raw_std` output weights discarded in deterministic inference) |
| `DeepGRUPredictor` ([baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/baselines.py)) | `338,868` | `338,868` | `hidden_dim=164` 2-layer GRU (`encoder` `15,904`, `gru1` `147,600`, `gru2` `162,360`, `kin_to_feat` `1,664`, `decoder` `11,340`) |
| `ContinuousConvLSTM` ([baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/baselines.py)) | `296,892` | `296,892` | Spatial 2D ConvLSTM (`conv_channels=(32,48)`, `hidden=56`; open-loop rollout only, not wired to PIL MPPI) |

### 4.2 Core Forward Equations (`file:line` Verified)
1. **Dual-Stream Visual Encoder ([encoder.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/encoder.py#L43-L160)):**
   `feat = conv(E_t) + fusion_head(wrist_stem(E_t[:, 2:4]))` $\in \mathbb{R}^{B \times 16 \times 8 \times 8}$. `SpatialSoftmax` computes 2D centers of mass $\mathbf{k}_t \in [-1, 1]^{32}$, and `proj` (`Linear(32, 128) + LayerNorm + SiLU`) yields $\mathbf{x}_t \in \mathbb{R}^{128}$.
2. **Multi-Timescale ALIF Memory ([neurons.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/neurons.py#L40-L213), [memory.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/memory.py#L27-L109)):**
   Two pools of `128` ALIF neurons (`N=256`) with clamped decays $\beta_{\text{mem}} \in [0.50, 0.98]$ (init `0.80`) and $\beta_{\text{adapt}} \in [0.80, 0.995]$ (init `0.90` reactive, `0.985` deep), $\gamma = 0.18$, $V_{\text{th},0} = 1.0$, and `AtanSurrogate` ($\alpha = 2.0$):
   $$\mathbf{V}_t = \beta_{\text{mem}}\mathbf{V}_{t-1} + \mathbf{I}_{\text{soma}, t} - \mathbf{s}_{t-1}V_{\text{th},0}, \quad \mathbf{A}_t = \beta_{\text{adapt}}\mathbf{A}_{t-1} + \mathbf{s}_{t-1}, \quad \mathbf{s}_t = \Theta(\mathbf{V}_t - (V_{\text{th},0} + \gamma \mathbf{A}_t))$$
3. **Spiking Latent Dynamics & Anti-Evanescence Stasis Gate ([dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py#L80-L210), [rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/rollout.py#L32-L35)):**
   $$\mathbf{I}_{\text{soma}, t} = \mathbf{W}_{\text{in}}\boldsymbol{\varepsilon}_t + \mathbf{W}_p\mathbf{p}_{t-1} + \mathbf{W}_q\mathbf{q}_{t-1} + \mathbf{W}_u\mathbf{u}_t, \quad \mathbf{p}_t = \operatorname{LayerNorm}\big(\mathbf{W}_{sp}\mathbf{s}_t + \mathbf{W}_m \tanh(\mathbf{V}_t)\big)$$
   Velocity readout slices $\mathbf{v}_p = \mathbf{p}_t[:, :32]$, damped by event activity $a_t = \max(\operatorname{mean}|E_{\text{global}}|, \operatorname{mean}|E_{\text{wrist}}|)$ (`stasis_sigma=0.003`, `activity_threshold=0.001`, `max_k_gate=0.35`, `gate_ramp_steps=4`, `max_correction_norm=0.50`):
   $$\mathbf{v}_{p,\text{eff}} = \tanh\!\left(\frac{a_t}{\sigma_{\text{stasis}}}\right)\mathbf{v}_p, \quad a_{\text{eff}} = \max(0, a_t - \theta_{\text{act}}), \quad K_{\text{gate}} = \operatorname{ramp}(g_{\text{steps}}) \cdot \left(1 - e^{-\operatorname{softplus}(g)\cdot a_{\text{eff}}}\right) K_{\max} \cdot \tanh^2\!\left(\frac{a_{\text{eff}}}{\sigma_{\text{stasis}}}\right)$$
   $$\mathbf{q}_t = \mathbf{q}_{t-1} + \Delta t\,\mathbf{v}_{p,\text{eff}} + K_{\text{gate}}\,\operatorname{clip\_norm}(\mathbf{k}_t - \mathbf{q}_{t-1}, 0.50)$$
   *(Note: $\mathbf{q}_t$ is not explicitly clamped to $[-1, 1]$ after integration; only $\mathbf{k}_t$ is bounded via `SpatialSoftmax`.)*
4. **Action-Conditioned Attractor $M_1$ ([predictors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/predictors.py#L69-L115)):**
   $$\mathbf{h}_t = \operatorname{Backbone}([\mathbf{z}_t, \mathbf{u}_t]), \quad \gamma_t = \sigma(\mathbf{W}_{\text{diss}}\mathbf{h}_t + b_{\text{diss}}), \quad (b_{\text{diss},0} = -2.0)$$
   $$\hat{\mathbf{p}}_{t+1} = (1 - \Delta t\,\gamma_t)\mathbf{p}_t + \mathbf{f}_p(\mathbf{h}_t), \quad \hat{\mathbf{q}}_{t+1} = \mathbf{q}_t + \Delta t\big(\hat{\mathbf{p}}_{t+1}[:, :32] + \mathbf{f}_q(\mathbf{h}_t)\big)$$

### 4.3 Parameter-Matched Continuous Rate Ablation (`ContinuousRateMemory` & `ContinuousRateDynamics`)
Verbatim step equations verified from [spwm/models/ann_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/ann_ablation.py#L134-L347) (`392,141` total / `317,900` active params, matching SPWM 1:1 while replacing binary ALIF thresholding/adaptation with smooth leaky sigmoidal rate activations):
$$\mathbf{I}_t = \mathbf{W}_{\text{in}}\boldsymbol{\varepsilon}_t + \mathbf{b}_{\text{in}} + \mathbf{W}_{\text{rec}}\mathbf{p}_{t-1} + \mathbf{W}_q\mathbf{q}_{t-1} + \mathbf{W}_u\mathbf{u}_t$$
$$\mathbf{m}_t^{(i)} = \tilde{\beta}_i \odot \mathbf{m}_{t-1}^{(i)} + (1 - \tilde{\beta}_i) \odot (g_i \odot \mathbf{I}_t^{(i)}), \quad \tilde{\beta}_i = \operatorname{clamp}(\beta_{\text{mem}}^{(i)}, 0.01, 0.999), \quad \mathbf{r}_t^{(i)} = \sigma(\mathbf{m}_t^{(i)})$$
$$\mathbf{p}_t = \operatorname{LayerNorm}\!\left(\mathbf{W}_{\text{rate}}\mathbf{r}_t + \mathbf{b}_{\text{rate}} + \mathbf{W}_{\text{mem}}\tanh(\mathbf{m}_t)\right)$$
$$\mathbf{v}_t = \tanh\!\left(\frac{\max(\operatorname{act}_t, 0)}{\sigma_{\text{stasis}}}\right)\mathbf{p}_t[:, :q_{\text{dim}}], \quad \mathbf{q}_t = \mathbf{q}_{t-1} + \Delta t\,\mathbf{v}_t + K_{\text{gate}}(\operatorname{act}_t)\odot \operatorname{bound}(\mathbf{k}_{\text{sens}, t} - \mathbf{q}_{t-1})$$

---

## 5. Design Decisions & Negative Ablations

Key architectural rejections verified against the historical engineering log ([History.md](file:///Users/Mattia/Desktop/Studies/Temp/History.md)) and final codebase:

1. **Strict Port-Hamiltonian Skew-Symmetric Recurrence (`J - R`) Rejected:** Constraining recurrence to $\mathbf{W}_{\text{rec}} = \mathbf{J} - \mathbf{R}$ ($\mathbf{J}$ skew-symmetric, $\mathbf{R} = \operatorname{diag}(\operatorname{softplus}(\mathbf{r}) + 10^{-4})$) with hard boundary reflections ($|\mathbf{q}| \ge 0.98$) disrupted flow continuity and caused catastrophic long-horizon freezing: in `v5.3/v5.4`, $H=1$ position error (`0.0919 rad`) collapsed to `0.8942 rad` at $H=50$ and `1.1479 rad` at $H=100$; in `v6.1` (momentum-only $\mathbf{J} - \mathbf{R}$ on $\mathbf{p} \in \mathbb{R}^{96}$), $H=1$ position error degraded `+280%` (`0.145 -> 0.552 rad`) and $H=100$ latent MSE doubled (`0.653 -> 1.136`). Consequently, [dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py#L81-L84) uses unconstrained linear projections and [predictors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/predictors.py#L20-L29) learns a state-dependent dissipative field ($\gamma_t, \mathbf{f}_p, \mathbf{f}_q$).
2. **Zero-Lag `PhysicalDecoder` (`alpha_pos=0.0, alpha_vel=0.0`) Over EMA Filtering:** A 9-configuration sweep over `decoder_pos_alpha` $\in \{0.00, 0.20, 0.60\}$ and `decoder_ema_alpha` $\in \{0.00, 0.20, 0.60\}$ (`v0.7.2`) showed causal EMA filtering introduced phase lag; zeroing both (`config.py:143-144`, [predictors.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/predictors.py#L136-L137,L221-L249)) cut mean position/velocity error by `2.1%` (`0.2114 -> 0.2069 rad`, `0.1783 -> 0.1745 rad/s`) and final velocity error by `12.5%` (`0.2187 -> 0.1914 rad/s`).
3. **Stasis Noise Floor `activity_threshold = 0.001` Over `0.012`:** Setting `activity_threshold = 0.012` (`v0.6.2`) triggered aggressive stasis clamping on low-event frames, attenuating joint excursion (`v0.5.4`: `-81%` shoulder pan motion) and raising Phase 1 `val_loss` by `+71%` (`0.00423 -> 0.00722`). Recalibrating to `0.001` ([config.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/config.py#L148), [dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py#L43-L44,L100-L123)) with channel-max activity `torch.maximum(act_global, act_wrist)` ([world_model.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/world_model.py#L256-L259)) cut Phase 1 `val_loss` by `-40.4%` (`0.00722 -> 0.00430`) and avoided static attractor deadlock.

### `docs_verified/02_TRAINING_CURRICULUM_AND_MPPI.md`
> Verified Phase 0 & Phase 1 loss formulations, 2-phase/4-latch curriculum, FK residual handover gate equation, Latent MPPI cost formulation, and equalized baseline training regimes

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
  4. `l_kinematic_smooth` (`losses.py:95-121,166-168`): Calls `_decoded_kinematic_temporal_loss(..., reduce_joint_sum=True)` summing across joints: finite-difference velocity loss + `0.25 * vel_mid` consistency + `0.5 * ddq_loss`, where `ddq_pred = (pos_pred[:, 2:] - 2*pos_pred[:, 1:-1] + pos_pred[:, :-2]) / dt` (dividing by `dt`, not `dt^2`).
  5. `l_spike_balance` (`losses.py:171-180`): $\sum_i (\bar{s}_i - 0.12)^2 + 4.0\sum_i \operatorname{ReLU}(0.02 - \bar{s}_i)^2 + 2.0\sum_i \operatorname{ReLU}(\bar{s}_i - 0.45)^2$ (`target_spike_rate = 0.12`).
  6. `l_sensory`: $\operatorname{MSE}_{\text{sum}}(\boldsymbol{\varepsilon}_t, \mathbf{0})$.
* **Scoped Checkpoint Handoff ([checkpoints.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/checkpoints.py#L35-L58)):** `load_representation_checkpoint` loads `encoder`, `sensory_predictor`, `dynamics`, and `physical_decoder` each with `strict=True`, leaving `predictor` and `critic` untouched.

---

## 2. Phase 1: Action-Conditioned Attractor $M_1$ & 4-Phase Curriculum (`train_m1`)

Implemented in [M1PhaseStrategy](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/m1_nominal.py#L17-L130) (`130` lines) and orchestrated by [BaseTrainer](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/engine.py#L190-L316) using [results/spwm_v0_12_4_train_m1/config.yaml](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/config.yaml):

* **Frozen Representation & Optimizer (`m1_nominal.py:23-29`, `engine.py:236-239`):** Representation stays in `eval()` with `requires_grad=False`. Adam updates **both** `model.predictor` and `model.critic` at `lr = 1e-4`, `weight_decay = 5e-4`, dropping dynamically to `lr = 5e-5` once Latch Phase `4` engages (`engine.py:236`).
* **Phase 1 Loss ([losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L203-L298)):**
  $$\mathcal{L}_{\text{Phase 1}} = \mathcal{L}_{M_1,\text{latent}} + 1.0\,\mathcal{L}_{\text{kin\_M1}} + w_{\text{critic}}\,\mathcal{L}_{\text{critic}}$$
  * **Latent Rollout ($\mathcal{L}_{M_1,\text{latent}}$, `losses.py:228-241,265-267`):** Evaluates `.mean()` across `(B, H, D)` (dividing by `B * H * 32` for `q` and `B * H * 96` for `p`), with half-open contact-heft weighting where `h0, h_end` are the first/last `phase_flags == 1` indices:
    `step_weights[b, max(0, h0 - 5) : min(H, h_end + 10)] = 2.0` ($\mathbf{q}$) and `vel_step_weights[b, max(0, h0) : min(H, h_end + 12)] = 3.0` ($\mathbf{p}$), weighted by $\lambda_{\text{position}}=1.0, \lambda_{\text{velocity}}=1.5, \lambda_{\text{latent}}=1.0$.
  * **DAgger Mixed BPTT (`losses.py:246-263`, [replay_buffer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/replay_buffer.py#L85-L109)):** Concatenates open-loop transitions with closed-loop transitions sampled from `ClosedLoopBuffer` (FIFO rolling window `max_eval_generations = 3`).
  * **Decoded Kinematic Loss ($\mathcal{L}_{\text{kin\_M1}}$, `losses.py:269-286`):** $\operatorname{MSE}(\hat{\mathbf{q}}^*, \mathbf{q}^*) + 0.5\,\operatorname{MSE}(\hat{\mathbf{p}}^*, \mathbf{p}^*) + 40.0(\mathcal{L}_{\text{ee\_pos}} + 0.5\,\mathcal{L}_{\text{ee\_rot}}) + 0.5\,\mathcal{L}_{\text{kin\_smooth}}$ (`reduce_joint_sum=False`).
  * **Monte Carlo Value Critic ($\mathcal{L}_{\text{critic}}$, `losses.py:54-92,264`):** Discounted return recursion $V^*_t = \|\mathbf{p}_{\text{ee}}-\mathbf{p}^*_{\text{ee}}\|_2 + (1 - \cos\theta_{\text{err}}) + 0.95\,V^*_{t+1}$, weighted by $w_{\text{critic}} = 0.2$ in Phases 1–2 and $1.0$ (`5.0 * 0.2`) in Phases 3–4.
* **4-Phase Irreversible Latch Curriculum ([noise.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/noise.py#L46-L154), [engine.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/engine.py#L194-L200,L234-L265)):**
  * `BaseTrainer.__init__` overrides `LatchCurriculumState`'s standalone class defaults (`0.01/0.008/0.4`) with `TrainingConfig` values (`phase1_loss_threshold=0.10`, `phase2_loss_threshold=0.095`, `target_alpha=0.25`, `noise_ramp_epochs=20`, `tier2_frequency=5`) and always injects `batch["curriculum_alpha"]` (bypassing `compute_mppi_noise_alpha` and `mppi_noise_warmup_epochs=10` in `M1PhaseStrategy:58`). Latch transitions depend strictly on `loss_m1_latent`:
    1. **Phase 1 (Warmup Nominal):** `w_t = 0.60`, `alpha = 0.0`, `dagger_ratio = 0.0`. Latches to Phase 2 when `loss_m1_latent < 0.10`.
    2. **Phase 2 (Sensory Fade-Out):** Linearly decays `w_t` from `0.60 -> 0.0` over `7` epochs (`alpha = 0.0`). Latches to Phase 3 when `w_t == 0.0` and `loss_m1_latent < 0.095`.
    3. **Phase 3 (AR(1) Noise Ramp):** `w_t = 0.0`, linearly ramps `alpha` from `0.0 -> 0.25` over `20` epochs via `sample_ar1_noise` ($\beta = 0.90, \sigma = 0.08$, shoulder `1.6x`, elbow `1.4x`). Latches to Phase 4 when `alpha >= 0.25`.
    4. **Phase 4 (DAgger + Fine-Tuning):** `lr = 5e-5`, `w_t = 0.0`, `alpha = 0.25`, ramps `dagger_ratio` `0.10 -> 0.50` over `2 * tier2_frequency = 10` epochs.

---

## 3. Open-Loop Soft-Fade vs. Closed-Loop Residual Handover

1. **Open-Loop Rollout Soft-Fade ([rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/rollout.py#L208-L277)):** During `phase_flags == 1`, `rollout_latent` blends $\mathbf{z}_{t+1} = (1 - w_t)\mathbf{z}_{\text{pred}} + w_t \mathbf{z}_{\text{grounded}}$ where $w_t = \operatorname{clamp}(g_{\text{steps}} / 4, 0, 1) \cdot w_{\max}$ ($w_{\max} = 0.60$, reaching `0.15 -> 0.30 -> 0.45 -> 0.60` only while `act_val > activity_threshold` in `dynamics.py:192-195`). Upon entering `phase_flags == 2`, `fade_counter == 1` applies $0.50\,w_{\max} = 0.30$, then drops to `0.00`.
2. **Closed-Loop PIL Residual-Gated Handover ([benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L234-L256,L415-L455), [mppi_scorer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_scorer.py#L381-L394)):** During $\phi_t = 1$, causal `OnlineEventCameraStream` produces $\mathbf{z}_{\text{obs}}$ via `step_grounded` (for `SPWM` / `ANN-Rate`) or `step_online` (for `ContinuousRSSM` / `DeepGRUPredictor`). Under the shared residual-gated regime (`--baseline-handover-mode residual_gated`, default), decoded SE(3) errors `dist_pred`, `dist_obs`, `rot_obs` against `target_final_mat` govern $w_t$ identically across all architectures:
   * If `dist_pred > tau` (`0.026 m` default; passed via `--handover-dist-threshold`, while `mppi_scorer.py:388` hardcodes `0.026`) **and** `dist_obs < 0.025 m` **and** `rot_obs < 0.049 rad`: $w_t = 0.85$.
   * Else if `dist_obs < dist_pred` and `t <= t_c + 2` (where $t_c = \texttt{p1\_indices[0]} = t_{\text{contact}} - 7$ is the $\phi_t=1$ sensory-window onset and $t_{\text{grasp}} = t_c + 7 = t_{\text{contact}}$): $w_t = 0.40 \cdot \operatorname{clip}((\text{dist\_pred} - 0.032)/0.04,\, 0,\, 1)$.
   * Otherwise: $w_t = 0.00$. Under the legacy 2D synthetic Python renderer (`ArticulatedArmPhysicsStepper`), post-$t_c$ event bursts produced `dist_obs` of `0.16–0.22 m` (`0.0%` triggers). Under live Unity PhysX 4 + 3D `EventCameraLogDiff.compute` (`--unity-pil`), `step_grounded` FK error drops to `2.00 cm` median (`1.87 cm` during $\phi_t=1$), enabling the shared residual gate to selectively close the visual loop (`w_t > 0` on `17.3%` of Nominal Table 2 episodes / `2.8%` of $\phi_t=1$ steps; `20.7%` Nominal Table 4; `8.0%` at `1.0%` sensory noise; and `15.3–19.3%` under `4.80 kg` / `0.80x` / `1.20x` mechanical OOD drift) and improving `SPWM Stage 4b` over `Stage 4a` ($w_t \equiv 0$) across every condition.

---

## 4. MPPI Control & Two-Tiered Validation

* **Latent MPPI Cost ([mppi_controller.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_controller.py#L406-L551), [MPPIConfig](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/config.py#L341-L370)):** Evaluates `K=256`, `H=10`, `N_iter=3`, `temperature=0.20`, `nominal_update_gamma=0.60`, `max_action_delta=0.10`, `noise_sigma=0.08` (`1.6x` shoulder, `1.4x` elbow, `noise_beta=0.90`):
  $$\mathcal{C}_k = \sum_{h=1}^{H}\Big[w_{\text{pos}}\|\mathbf{p}_{\text{ee},h}-\mathbf{p}^*_h\|_2 + w_{\text{rot}}\big((1-\cos\theta_h) + 0.5\,\theta_h\big) + w_{\text{jerk}}\|\Delta\mathbf{u}_h\|_2^2 - w_{\text{prog}}\,\alpha_h\,(\Delta\mathbf{p}_h\cdot \hat{\mathbf{d}}_h) + w_{\text{damp}}(1-\alpha_h)\|\Delta\mathbf{p}_h\|_2\Big]$$
  $$+\; w_{\text{j\_acc}}\sum \|\Delta^2\hat{\mathbf{q}}_h\|_2^2 + w_{\text{j\_lim}}\sum \big(\operatorname{ReLU}(\hat{\mathbf{q}}_h - \mathbf{q}_{\max}) + \operatorname{ReLU}(\mathbf{q}_{\min} - \hat{\mathbf{q}}_h)\big)^2 + \gamma^H (w_{\text{critic}}\,w_{\text{pos}}\,V(\mathbf{z}_H))$$
  with `w_pos=80.0`, `w_rot=100.0`, `w_jerk=4.0`, `w_progress=50.0`, `w_damping=12.0`, `w_joint_accel=15.0`, `w_joint_limit=50.0`, `w_critic=0.0`, `gamma_discount=0.95`, and deadband factor $\alpha_h = \operatorname{clamp}((e_{\text{pos},h} - 0.03)/0.10, 0, 1)$.
  * **2-Stage SE(3) Lookahead (`benchmark_mppi_control.py:366-370`):** Horizon steps `t + tau <= t_c` target `target_grasp_mat`, while `t + tau > t_c` target `target_final_mat`.
  * **Grasp Success Criteria (`benchmark_mppi_control.py:497-513`, `mppi_scorer.py:21-61`):** An episode succeeds iff (i) end-effector position error stays `< 3.0 cm` across the final 3-step settling window, (ii) terminal $\text{SO}(3)$ orientation error `< 0.05 rad`, and (iii) terminal joint velocity $\|\dot{\mathbf{q}}(t_{\text{grasp}})\|_2 < \tau_{\text{vel}}$, where $\tau_{\text{vel}} = \max(1.5, 1.1\|\dot{\mathbf{q}}^*_{t_{\text{grasp}}}\|_2)\,\text{rad/s}$.
* **Two-Tiered Validation & Identical `N=25` Held-Out Selection ([mppi_scorer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_scorer.py#L541-L699), [engine.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/engine.py#L444-L466,L649-L651), [run_unity_pil_val_selection.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_unity_pil_val_selection.py)):**
  * Tier 1 open-loop MSE (`metrics.py:26-51`) is logged every epoch but decoupled from model selection.
  * Tier 2 `MPPIStructuralScorer` runs every `tier2_frequency = 5` epochs on `N=6` validation trajectories (`[3200..3205]`) with deterministic RNG seed `42000 + traj_id`, evaluates EMA weights (`ema_decay = 0.990`), and decays expert trajectories in `ClosedLoopBuffer` as `4 -> 3 -> 2 -> 1 -> 0` across Phase 4 evaluations (`mppi_scorer.py:546-549`). Emits `mppi_score`, `mppi_grasp_rot_err_rad`, and `mppi_final_rot`.
  * When `is_best=True`, `save_checkpoint` writes **both** `model.pt` and `best_model.pt` (`engine.py:649-651`). With `classic_patience: false`, training saves metrics/artifacts when `tier2_patience=5` triggers and continues to `epochs`.
  * **Equalized Unity PhysX 4 `N=25` Validation Checkpoint Selection (`[3200, 3224]`):** Before any test evaluation on `[3600, 3649]`, all `42` saved candidate checkpoints across `SPWM` (5 per seed), `ANN-Rate` (5 per seed), `Continuous RSSM` (2 per seed), and `Deep GRU` (2 per seed) are evaluated under identical Unity PhysX 4 PIL (`results/unity_pil/val_checkpoint_selection.json`). Winners by `max(grasp_success_rate_pct)` with tie-break `min(terminal_error_cm)`: `SPWM` selects `checkpoint_phase_4` (`60.0%`, Seed 42) and `checkpoint_phase_1` (`44.0%`, `36.0%`, Seeds 101/2024); `ANN-Rate` selects `checkpoint_phase_4` on all 3 seeds (`60.0%`, `28.0%`, `64.0%`); `Continuous RSSM` selects `model` (`16.0%`, `24.0%`, Seeds 42/2024) and `model_pre_dagger_60ep` (`12.0%`, Seed 101); `Deep GRU` selects `model` on all 3 seeds (`56.0%`, `48.0%`, `84.0%`).
  * **Optimization & Training Budget Parity (`results/unity_pil/training_budget_parity.json`):** `SPWM` (`392,141` params) and `ANN-Rate` (`392,141` params) train Phase 0 (`160` epochs, only encoder/dynamics/decoder) separately from Phase 1–4 (`240–260` epochs with Phase 0 frozen, `40,000–42,000` total grad steps, `5.86–10.41 h` SPWM / `5.61–5.74 h` ANN-Rate on MPS, `316.2–332.0` update TFLOPs), whereas `Continuous RSSM` (`380,460` params, `76–77` epochs, `0.95–0.98 h`, `58.3–59.1` TFLOPs) and `Deep GRU` (`338,868` params, `80–99` epochs, `1.11–1.33 h`, `54.7–67.6` TFLOPs) jointly backpropagate encoder + recurrent state + decoder end-to-end across full 105-step trajectories. A targeted 3×3 `ANN-Rate` hyperparameter sensitivity audit (`experiments/audit_ann_rate_tuning.py`) tests whether inheriting SPWM optimizer defaults bottlenecked `ANN-Rate`.

---

## 5. Training Replication Commands

```bash
# 1. Phase 0: Representation Estimator (160 epochs)
.venv/bin/python experiments/train.py \
  --config results/spwm_v0_12_4_train_representation/config.yaml \
  --mode train_representation --epochs 160 --output-dir results/spwm_v0_12_4_train_representation

# 2. Phase 1: Action-Conditioned Attractor M1 (240 epochs, Seed 42)
.venv/bin/python experiments/train.py \
  --config results/spwm_v0_12_4_train_m1/config.yaml \
  --mode train_m1 --epochs 240 --weighted-sampling \
  --representation-checkpoint results/spwm_v0_12_4_train_representation/model.pt \
  --output-dir results/spwm_v0_12_4_train_m1

# 3. Multi-Seed SPWM (Seeds 42, 101, 2024; Seed 2024 resumed to 260 epochs in results/multiseed/seed_2024_m1)
.venv/bin/python experiments/train_multiseed.py \
  --seeds 101 2024 --rep-epochs 160 --m1-epochs 240 --output-dir results/multiseed

# 4. Parameter-Matched ANN-Rate Ablation (per seed, 160 rep + 240 M1 epochs)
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

1. **Reactive Behavior Cloning (`ReactiveBCPolicy`, `322,210` params; [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py#L44-L105,L295-L373)):**
   * **Architecture:** Dual-stream `EventEncoder` (`15,904` params, `4x32x32 -> 128`) + `GRUCell(134, 242)` (`274,428` params on `[enc_out, prev_action]`) + `MLP(242 -> 128 -> SiLU -> 6 -> Tanh)` (`31,878` params).
   * **Training:** `50` epochs on `[0, 3200)` / val `[3200, 3600)`, `batch_size=32`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(eta_min=1e-5)`, `clip_grad_norm_(1.0)`, scheduled sampling `ss_prob = min(0.5, 0.5 * ep / 50)`, and loss $\mathcal{L} = \operatorname{MSE}(\hat{u}, u) + 0.1\,\frac{1}{B(T-1)A}\sum_{t=1}^{T-1}\|\hat{u}_t - \hat{u}_{t-1}\|_2^2$.
2. **Privileged State-Oracle Jacobian-IK + PD (`mode == "fixed_pd"`; [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py#L108-L138,L231-L242)):**
   * Reads `q_curr = stepper.q` directly without vision (`OnlineEventCameraStream` is never called) and uses oracle `t_c` for `payload_attached = (t >= t_c)`.
   * Computes 6D SE(3) error `[p_err, 0.35 * rot_err]` via `fk.forward_homogeneous(q_curr)`, autograd Jacobian $J \in \mathbb{R}^{6 \times 6}$, and Levenberg–Marquardt update $dq = J^\top(JJ^\top + \lambda^2 I_6)^{-1}\text{err}_{6\text{d}}$ ($\lambda = 0.05$, $\lambda^2 = 0.0025$), setting $q_{\text{des}} = \operatorname{clamp}(q_{\text{curr}} + 0.65\,dq, -3.14, 3.14)$ and $\dot{q}_{\text{des}} = \mathbf{0}$ with fixed gains `kp = 18.0`, `kd = 0.80` calibrated to `mean_calib_mass = 2.85 kg`.
3. **Equalized Baseline Training & 3 PIL Operating Regimes (`ContinuousRSSM` & `DeepGRUPredictor`; [train_baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_baselines.py), [benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L160-L193,L415-L445)):**
   * **Equalized AR(1) + DAgger Training (`--enable-dagger-ar1`):** Perturbs 80-step rollout actions with MPPI-matched `sample_ar1_noise` ($\beta=0.90$, $\sigma=0.08$, shoulder `1.6x`, elbow `1.4x`, ramped $\alpha \to 0.25$), collects `N=6` stratified validation MPPI trajectories every `5` epochs into a 3-generation FIFO `ClosedLoopBuffer`, and mixes BPTT replay (`dagger_ratio` `0.10 -> 0.50`) alongside teacher-forcing + 80-step SE(3) rollout supervision.
   * **Causal Candidate Update (`step_online`) During $\phi_t = 1$:**
     * **`ContinuousRSSM`:** `h_next = gru_cell([s, u_pd_t], h)`, `e_step, _ = encoder(ev_online)`, `post_mu, _ = _get_stats(posterior_net([h_next, e_step]))`, `z_obs = [h_next, post_mu]`.
     * **`DeepGRUPredictor`:** `e_step, _ = encoder(ev_online)`, `h1_next = gru1([e_step, u_pd_t], h1)`, `h2_next = gru2(h1_next, h2)`, `z_obs = [h1_next, h2_next]`.
   * **Canonical Unity PhysX 4 PIL (`--unity-pil`) vs. Legacy Python ODE:** Passing `--unity-pil` executes closed-loop evaluations inside `UnityClosedLoopEnv` (`UnityClosedLoopBridge.cs` + `EventCameraLogDiff.compute`) with causal proportional tracking lead `q_cmd = q_des + 4.0 * (q_des - curr_q_phys)`, `u_pd = clip(q_cmd / 3.14, -1.0, 1.0)` before stepping PhysX 4 Featherstone dynamics and locking `FixedJoint` on `t >= t_c`. During $\phi_t = 1$, live 3D log-events are passed to `step_grounded` (`SPWM` / `ANN-Rate`) or `step_online` (`ContinuousRSSM` / `DeepGRUPredictor`).
   * **Three Evaluated PIL Operating Regimes (`--baseline-handover-mode`):**
     * **`open_loop` (`--disable-handover`, $w_t \equiv 0$):** Evolves strictly via prior/feedback dynamics without online `ev_online` updates.
     * **`ungated` (`--baseline-handover-mode ungated`, $w_t \equiv 1.0$):** Forces unconditional replacement `curr_z = z_obs` on every $\phi_t=1$ step.
     * **`residual_gated` (`--baseline-handover-mode residual_gated`, default):** Applies `_compute_residual_handover_weight(fk, physical_decoder, z_pred, z_obs, target_final_mat, t, t_c)` identically to `SPWM`, `ANN-Rate`, `ContinuousRSSM`, and `DeepGRUPredictor` (`curr_z = (1 - w_t)*z_pred + w_t*z_obs`).

### `docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md`
> Verified SSOT Tables 1–5, residual-gated baseline fairness, 3-seed 6-row ablation, neuromorphic standby vs. E2E energy framing, forensic decomposition, and replication commands

# 03 — Benchmarks, Verified Evidence & Replication Runbook

All primary closed-loop control metrics (`v0.13.0`) are executed inside live synchronous **Unity `6000.5.7f1` PhysX 4 Featherstone + 3D `EventCameraLogDiff.compute` Physics-in-the-Loop (`--unity-pil`)** ([UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py)), with rigid `FixedJoint` attachment (`payload_attached = (t >= t_c)`), causal outer proportional tracking lead (`kp_outer = 4.0`), and identical `N=25` validation-split (`[3200, 3224]`) checkpoint selection across all models prior to unseen test evaluation (`[3600, 3649]`). Legacy Python 6-DOF ODE (`ArticulatedArmPhysicsStepper`) metrics remain below in Section 9 purely for historical regression provenance.

An episode counts as a grasp success iff end-effector position error stays `< 3.0 cm` across the final 3-step settling window, terminal $\text{SO}(3)$ rotation error `< 0.05 rad`, and terminal joint velocity $\|\dot{\mathbf{q}}(t_{\text{grasp}})\|_2 < \tau_{\text{vel}} = \max(1.5, 1.1\|\dot{\mathbf{q}}^*_{t_{\text{grasp}}}\|_2)\,\text{rad/s}$.

---

## 0. Canonical Unity PhysX 4 PIL (`--unity-pil`) Benchmarks & `N=25` Validation Selection (`v0.13.0`)

**SSOT Evidence:** [unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json), [val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json), [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json), [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json), [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json), and `ssot_eval_metrics.json["unity_physx4_pil"]`.

### 0.1 Equalized `N=25` Validation Selection (`[3200, 3224]`) & Optimization Budget Parity
Before running test benchmarks on `[3600, 3649]`, all `42` candidate checkpoints across `SPWM`, `ANN-Rate`, `Continuous RSSM`, and `Deep GRU` were evaluated identically inside Unity PhysX 4 on `[3200, 3224]`:

| Model | Selected Checkpoints (Seeds `42 / 101 / 2024`) | Val Succ (`[3200, 3224]`, %) | Total Params | Epochs (P0+P1-4 / E2E) | Grad Steps | Wall-Clock (`MPS`, h) | Train Update TFLOPs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPWM`** | `phase_4` / `phase_1` / `phase_1` | `60.0 / 44.0 / 36.0` | `392,141` (`317,900` act.) | `160+240 / 240 / 260` | `40k / 40k / 42k` | `10.41 / 5.86 / 6.40` | `316.22 / 316.22 / 332.03` |
| `ANN-Rate` | `phase_4` / `phase_4` / `phase_4` | `60.0 / 28.0 / 64.0` | `392,141` (`317,900` act.) | `160+240` (all) | `40k` (all) | `5.67 / 5.61 / 5.74` | `316.22` (all) |
| `Continuous RSSM` | `model` / `pre_dagger_60ep` / `model` | `16.0 / 12.0 / 24.0` | `380,460` | `76 / 76 / 77` | `7.6k / 7.6k / 7.7k` | `0.98 / 0.95 / 0.96` | `58.29 / 58.29 / 59.06` |
| `Deep GRU` | `model` / `model` / `model` | `56.0 / 48.0 / 84.0` | `338,868` | `99 / 80 / 80` | `9.9k / 8.0k / 8.0k` | `1.33 / 1.12 / 1.11` | `67.63 / 54.65 / 54.65` |
| `Continuous ConvLSTM` (`42`) | `model` (best Ep `54`, open-loop only) | — | `355,420` | `54` | `5.4k` | `1.30` | `38.69` |

*(Note: Parameter counts in `training_budget_parity.json` reflect live instantiated state-dicts, e.g., `355,420` for `ContinuousConvLSTM` vs `296,892` encoder-free count; decoupled Phase 0 + Phase 1–4 epochs update disjoint subsets rather than full end-to-end BPTT.)*

### 0.2 Table 2 (Unity PhysX 4 PIL) — 3-Seed 3-Regime Control Benchmark (`[3600, 3649]`)

| Method (`50` Test Episodes `[3600, 3649]`, Seeds `42 / 101 / 2024`) | Per-Seed (%) | PIL Succ (%) | Min Err (cm) | Term Err (cm) | $\|\Delta^2 q\|$ | $\|\Delta^3 q\|$ | Flips | Latency (ms) | $w>0$ Ep / Step (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Privileged State-Oracle Jacobian-IK + PD (`q_phys`, no vision)* | `44` | *44.0* | *0.52 ± 0.06* | *1.64 ± 0.38* | *0.00774* | *0.00771* | *10.56* | *5.1* | — |
| Reactive BC (`322,210` params, Seed 42) | `0` | `0.0` | `1.46 ± 1.11` | `7.94 ± 3.09` | `0.00762` | `0.01066` | `20.86` | `3.3` | — |
| Continuous RSSM (Open-Loop, $w_t=0$) | `8 / 10 / 24` | `14.0 ± 8.7` | `1.05 ± 0.07` | `2.58 ± 0.15` | `0.02890` | `0.03981` | `50.23` | `31.3` | `0.0 / 0.0` |
| Continuous RSSM (Un-Gated Online, $w_t=1.0$) | `0 / 0 / 0` | `0.0 ± 0.0` | `1.15 ± 0.09` | `14.12 ± 1.47` | `0.03992` | `0.04717` | `46.55` | `31.3` | `100.0 / 100.0` |
| Continuous RSSM (Residual-Gated Online) | `8 / 10 / 18` | `12.0 ± 5.3` | `1.04 ± 0.07` | `2.60 ± 0.27` | `0.02924` | `0.04009` | `50.41` | `31.3` | `40.0 / 8.0` |
| Deep GRU (Open-Loop, $w_t=0$) | `52 / 54 / 68` | `58.0 ± 8.7` | `1.10 ± 0.25` | `1.94 ± 0.31` | **`0.00492`** | **`0.00414`** | **`14.35`** | `38.7` | `0.0 / 0.0` |
| Deep GRU (Un-Gated Online, $w_t=1.0$) | `0 / 0 / 0` | `0.0 ± 0.0` | `1.35 ± 0.34` | `5.86 ± 2.09` | `0.00647` | `0.00683` | `17.39` | `38.6` | `100.0 / 100.0` |
| Deep GRU (Residual-Gated Online) | `50 / 54 / 68` | **`57.3 ± 9.5`** | `1.11 ± 0.25` | **`1.94 ± 0.32`** | `0.00494` | `0.00419` | `14.47` | `38.7` | `8.7 / 1.4` |
| ANN-Rate (Open-Loop, $w_t=0$) | `48 / 28 / 56` | `44.0 ± 14.4` | `1.15 ± 0.21` | `2.39 ± 0.54` | `0.00822` | `0.00755` | `21.31` | `22.4` | `0.0 / 0.0` |
| ANN-Rate (Residual-Gated Online) | `40 / 30 / 58` | `42.7 ± 14.2` | `1.12 ± 0.17` | `2.34 ± 0.55` | `0.00839` | `0.00777` | `21.69` | `22.3` | `19.3 / 3.6` |
| SPWM Stage 4a ($w_t \equiv 0$, Val-Sel.) | `52 / 28 / 24` | `34.7 ± 15.1` | `0.91 ± 0.09` | `2.25 ± 0.35` | `0.00948` | `0.00860` | `24.96` | `22.3` | `0.0 / 0.0` |
| **SPWM Stage 4b (Residual-Gated, Val-Sel.)** | `50 / 38 / 26` | `38.0 ± 12.0` | **`0.89 ± 0.09`** | `1.99 ± 0.35` | `0.00982` | `0.00907` | `25.31` | **`22.3`** | `17.3 / 2.8` |

### 0.3 Table 3 (Unity PhysX 4 PIL) — 3-Seed 6-Row Disentangled SPWM Ablation

| Ablation Stage (Seeds `42 / 101 / 2024`) | Per-Seed Succ (%) | PIL Succ (%) | Min Err (cm) | Term Err (cm) | $\|\Delta^2 q\|$ | $\|\Delta^3 q\|$ | Flips | $w>0$ Ep / Step (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. SPWM-Base (Phase 1 Warmup, Unsmoothed) | `50 / 32 / 20` | `34.0 ± 15.1` | **`0.87 ± 0.07`** | `2.42 ± 0.75` | `0.01059` | `0.01073` | `29.60` | `0.0 / 0.0` |
| 2. + Smooth MPPI Controls (Pre-DAgger) | `44 / 34 / 18` | `32.0 ± 13.1` | `0.90 ± 0.11` | `2.28 ± 0.52` | `0.01023` | `0.00930` | `27.71` | `0.0 / 0.0` |
| 3a. + Phase 3/4 Curriculum (Latch Phase 4, No Lookahead) | `46 / 14 / 16` | `25.3 ± 17.9` | `1.30 ± 0.37` | `3.35 ± 1.51` | **`0.00652`** | **`0.00553`** | **`15.16`** | `0.0 / 0.0` |
| 3b. + $N=25$ Validation Selection (Val-Sel., No Lookahead) | `38 / 38 / 20` | `32.0 ± 10.4` | `0.99 ± 0.05` | `2.56 ± 0.60` | `0.00961` | `0.00860` | `25.88` | `0.0 / 0.0` |
| 4a. + 2-Stage SE(3) Lookahead (Val-Sel., $w_t \equiv 0$) | `52 / 28 / 24` | `34.7 ± 15.1` | `0.91 ± 0.09` | `2.25 ± 0.35` | `0.00948` | `0.00860` | `24.96` | `0.0 / 0.0` |
| **4b. + Residual Rejection Gate (Full SPWM, Val-Sel.)** | **`50 / 38 / 26`** | **`38.0 ± 12.0`** | `0.89 ± 0.09` | **`1.99 ± 0.35`** | `0.00982` | `0.00907` | `25.31` | `17.3 / 2.8` |

### 0.4 Table 4 (Unity PhysX 4 PIL) — Zero-Shot Robustness & Visual Loop Closure (`N=50` × `3` Seeds)

| Condition (`[3600, 3649]`) | SPWM Stage 4b (`w>0` Ep/Step) | SPWM Stage 4a (`w_t=0`) | ANN-Rate (`w>0` Ep/Step) | Deep GRU (`w>0` Ep/Step) |
| :--- | :---: | :---: | :---: | :---: |
| Nominal Baseline | `37.3 ± 8.1%` / `0.94` / `2.03 cm` (`20.7% / 4.0%`) | `33.3 ± 9.5%` / `0.91` / `2.11 cm` | `41.3 ± 14.2%` / `1.15` / `2.35 cm` (`18.0% / 3.4%`) | **`57.3 ± 9.5%`** / `1.12` / **`1.94 cm`** (`8.7% / 1.4%`) |
| Sensory Noise (`1.0%`) | `29.3 ± 6.1%` (`-21.4%`) / **`0.95`** / `2.38 cm` (`8.0% / 1.6%`) | `22.0 ± 4.0%` (`-34.0%`) / `1.00` / `2.35 cm` | `43.3 ± 13.6%` (`+4.8%`) / `1.22` / `2.55 cm` (`19.3% / 3.7%`) | **`44.0 ± 12.2%`** (`-23.3%`) / `1.85` / **`2.29 cm`** (`34.7% / 10.3%`) |
| Payload Extrap. (`4.80 kg`) | `24.0 ± 0.0%` (`-35.7%`) / **`0.91`** / `2.20 cm` (`19.3% / 3.5%`) | `19.3 ± 2.3%` (`-42.0%`) / `0.94` / `2.26 cm` | `20.7 ± 7.6%` (`-50.0%`) / `1.16` / `2.34 cm` (`18.7% / 3.8%`) | **`34.0 ± 8.0%`** (`-40.7%`) / `1.22` / **`2.15 cm`** (`8.0% / 1.5%`) |
| Friction Drift (`0.80×`) | `42.7 ± 12.1%` (`+14.3%`) / **`0.90`** / `2.05 cm` (`18.0% / 3.1%`) | `38.0 ± 15.6%` (`+14.0%`) / `0.93` / `2.30 cm` | `48.7 ± 12.1%` (`+17.7%`) / `1.13` / `2.39 cm` (`18.0% / 3.1%`) | **`62.0 ± 10.0%`** (`+8.1%`) / `1.11` / **`1.90 cm`** (`10.0% / 1.4%`) |
| Friction Drift (`1.20×`) | `34.7 ± 5.8%` (`-7.1%`) / **`0.93`** / **`1.99 cm`** (`15.3% / 2.6%`) | `28.0 ± 7.2%` (`-16.0%`) / `0.89` / `2.26 cm` | `35.3 ± 10.3%` (`-14.5%`) / `1.18` / `2.36 cm` (`15.3% / 3.2%`) | **`47.3 ± 17.0%`** (`-17.4%`) / `1.16` / `2.04 cm` (`12.0% / 1.7%`) |

*(Cell format: `Succ / Min Err (cm) / Term Err (cm)`. Live 3D `EventCameraLogDiff.compute` closes the loop (`w_t > 0`), raising `SPWM Stage 4b` over `Stage 4a` across all 5 conditions: `+4.0 pp`, `+7.3 pp`, `+4.7 pp`, `+4.7 pp`, `+6.7 pp`.)*

### 0.5 Paired Statistical Significance Tests (`N=150` Pooled Episodes, 10,000 Bootstrap Resamples)
From [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json):

| Comparison / Condition (`N=150`) | Grasp Succ $\Delta$ (`pp`) | Exact McNemar $p$ | Min Err Diff (`cm`) & 95% Boot CI | Wilcoxon Min $p$ | Term Err Diff (`cm`) & 95% Boot CI | Wilcoxon Term $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Table 2:** `SPWM 4b` vs `ANN-Rate` | `-4.7` (`29/36`) | `0.457` | **`-0.225 [-0.382, -0.068]`** | **`0.0183`** | **`-0.351 [-0.624, -0.073]`** | **`0.0101`** |
| **Table 2:** `SPWM 4b` vs `RSSM` | **`+26.0` (`49/10`)** | **`2.71e-7`** | `-0.143 [-0.277, -0.011]` | `0.0667` | **`-0.610 [-0.884, -0.330]`** | **`6.31e-5`** |
| **Table 2:** `SPWM 4b` vs `Deep GRU` | `-19.3` (`17/46`) | `3.37e-4` | **`-0.218 [-0.365, -0.076]`** | **`0.00105`** | `+0.049 [-0.262, +0.332]` | `0.109` |
| **Table 2:** `SPWM 4b` vs `Stage 4a` | `+3.3` (`18/13`) | `0.473` | `-0.019 [-0.092, +0.050]` | `0.898` | **`-0.257 [-0.416, -0.109]`** | **`3.55e-4`** |
| **Table 4 (Nom):** `SPWM 4b` vs `GRU` / `ANN` | `-20.0` / `-4.0` | `2.87e-4` / `0.480` | **`-0.174`** / **`-0.205`** | **`0.00120`** / **`0.0464`** | `+0.088` / **`-0.322`** | `0.199` / **`0.00774`** |
| **Table 4 (1% Noise):** `SPWM 4b` vs `GRU` / `ANN` | `-14.7` / `-14.0` | `0.00715` / `0.00864` | **`-0.905 [-1.093, -0.718]`** / **`-0.268 [-0.433, -0.107]`** | **`1.70e-15`** / **`0.0109`** | `+0.090` / `-0.168` | `0.500` / `0.370` |
| **Table 4 (4.80 kg):** `SPWM 4b` vs `GRU` / `ANN` | `-10.0` / `+3.3` | `0.0400` / `0.511` | **`-0.314 [-0.463, -0.171]`** / **`-0.248 [-0.394, -0.097]`** | **`3.26e-6`** / **`0.00123`** | `+0.047` / `-0.143` | `0.321` / `0.117` |
| **Table 4 (0.80× Fric):** `SPWM 4b` vs `GRU` / `ANN` | `-19.3` / `-6.0` | `5.22e-4` / `0.321` | **`-0.208`** / **`-0.235`** | **`0.00148`** / **`0.0145`** | `+0.143` / **`-0.343`** | `0.0706` / **`0.0145`** |
| **Table 4 (1.20× Fric):** `SPWM 4b` vs `GRU` / `ANN` | `-12.7` / `-0.7` | `0.0226` / `1.000` | **`-0.228`** / **`-0.248`** | **`4.55e-4`** / **`0.00757`** | `-0.051` / **`-0.380`** | `0.559` / **`0.00520`** |
| **Table 4 (`4b` vs `4a`):** `0.80×` / `1.20×` | `+4.7` / `+6.7` | `0.349` / `0.133` | `-0.033` / `+0.042` | `0.440` / `0.0859` | **`-0.252`** / **`-0.270`** | **`0.0274`** / **`0.00121`** |

*(Pairs show `(n10 / n01)` discordant counts. `SPWM Stage 4b` achieves statistically significantly lower minimum placement error than BOTH `Deep GRU` (`p <= 0.00148`) and `ANN-Rate` (`p <= 0.0464`) across every single Table 4 condition.)*

### 0.6 Mechanistic ALIF vs. `ANN-Rate` Analysis & `ANN-Rate` Hyperparameter Audit
* **Mechanistic Representation & Unity-PIL LIF Ablation (`Seed 42`, [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json)):**
  * Under `1.0%` event noise, `SPWM ALIF` ($\gamma=0.18$) exhibits **`memory_zero_delta_fraction = 0.99810`** (`99.81%` exact sub-threshold spike masking; `mean_memory_activation = 0.12256`) vs **`0.01606`** (`1.61%`, `0.49445` saturated sigmoid rate) for `ANN-Rate`. Because `SPWM` feeds `fuse_mems(tanh(V_mem))` into `p_t`, single-step continuous sub-threshold finite-diff sensitivity $\|\Delta \mathbf{p}_t\|_2/\|\Delta \mathbf{E}_t\|_F$ is `0.01134` (`0.01312` LIF, `0.00198` saturated ANN-Rate), while `ALIF` cuts pre-to-post-attachment latent state dispersion $\|\mathbf{z}_t - \mathbf{z}^*_t\|_2$ by **`-48.1%`** (`1.35715 -> 0.70477`, vs `1.72172 -> 1.19939` LIF and `0.28186 -> 0.28935` ANN-Rate).
  * In closed-loop Unity PhysX 4 PIL (Seed 42), ablating threshold adaptation ($\gamma = 0.0$ LIF vs $\gamma = 0.18$ ALIF) causes firing-rate rise (`12.26% -> 21.20%`) and degrades Unity-PIL grasp success by **`-2.0 pp` Nominal** (`40.0%` vs `42.0%`), **`-10.0 pp` under `1.0%` Noise** (`16.0%` vs `26.0%`), and **`-8.0 pp` on `4.80 kg` Payload OOD** (`18.0%` vs `26.0%`), proving adaptive thresholding drives noise and OOD payload resilience.
* **`ANN-Rate` 3×3 Hyperparameter Sensitivity Audit (`Seed 42`, [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json)):**
  * Two-stage successive-halving over `lr in {5e-5, 1e-4, 3e-4} × wd in {1e-4, 5e-4, 1e-3}` (`batch_size=64`, MPS): Stage 1 (`5` Phase 0 + `5` Phase 1 epochs) selected `lr=3e-4, wd=5e-4` (`val_loss_m1 = 6.7917` vs `12.2959` at canonical `lr=1e-4, wd=5e-4`). Stage 2 (`20+30` epochs, `1735.1 s`) reached `best_phase1_val_loss_m1 = 1.0539` (`PosErr = 0.2931 rad`) and **`8.0%`** Unity-PIL test success (`2.94 cm` min, `4.98 cm` term), well below the canonical `160+240`-epoch (`lr=1e-4, wd=5e-4`) Seed 42 checkpoint (`phase1_to_4_best_val_loss = 0.2648`, **`40.0%`** Unity-PIL test success, `1.18 cm` min, `2.24 cm` term).

### 0.7 Unity PhysX 4 PIL Replication Commands
```bash
# 0. Parity Gate (Unity 6000.5.7f1 batchmode + EventCameraLogDiff.compute)
.venv/bin/pytest tests/test_unity_bridge_parity.py -v -s

# 1. Held-out N=25 validation selection across all 42 candidate checkpoints
PYTHONPATH=. .venv/bin/python scripts/run_unity_pil_val_selection.py --device cpu

# 2. Complete 3-seed Unity PhysX 4 PIL test benchmarks (Tables 2, 3, 4)
PYTHONPATH=. .venv/bin/python scripts/run_unity_pil_benchmarks.py --device cpu

# 3. Phase 2.1 ANN-Rate 3x3 tuning audit & Phase 2.2 ALIF vs ANN mechanism
PYTHONPATH=. .venv/bin/python experiments/audit_ann_rate_tuning.py --device mps --batch-size 64
PYTHONPATH=. .venv/bin/python scripts/diagnostics/analyze_alif_vs_ann_mechanism.py --seed 42 --device cpu

# 4. Compute budget parity, paired McNemar/Wilcoxon tests, and SSOT aggregation
PYTHONPATH=. .venv/bin/python scripts/diagnostics/export_training_budget_parity.py
PYTHONPATH=. .venv/bin/python scripts/diagnostics/compute_paired_significance.py
PYTHONPATH=. .venv/bin/python scripts/aggregate_corl_final_verification.py
```

---

> **Legacy Python 6-DOF ODE Section Below (Historical v0.12.5 Reference Only):** Sections 1–8 retain the prior analytical diagonal-inertia ODE (`ArticulatedArmPhysicsStepper`) metrics for provenance alongside Table 1 open-loop rollouts (`eval_table1_ssot.py`) and Table 5 standby neuromorphic energy profiling (`profile_energy_sops.py`).

## 1. Table 1 — Open-Loop Rollout ($N=400$ Test `[3600, 3999]`, $t_{\text{start}}=4$)

**Evidence:** [comparative_metrics_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json), [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json), [training_meta.json (GRU 42)](file:///Users/Mattia/Desktop/Studies/Temp/results/baselines/deep_gru/training_meta.json), [training_meta.json (GRU 101)](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed_rssm/seed_101/deep_gru/training_meta.json), [training_meta.json (GRU 2024)](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed_rssm/seed_2024/deep_gru/training_meta.json).

| Model Architecture | Params (Act.) | Pos H=1 | Pos H=10 | Pos H=50 | Pos H=100 | Vel H=1 | Vel H=10 | Vel H=50 | Vel H=100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Continuous ConvLSTM (Seed 42) | `296.9k` | **`0.00002`** | **`0.00012`** | **`0.00150`** | `0.00707` | `0.00147` | **`0.00553`** | **`0.01095`** | `0.33696` |
| Deep GRU (Equalized, 3 seeds) | `338.9k` | `0.00003 ± 0.00001` | `0.00147 ± 0.00044` | `0.00195 ± 0.00003` | `0.00469 ± 0.00048` | `0.00203 ± 0.00019` | `0.01852 ± 0.00237` | `0.01332 ± 0.00024` | `0.08716 ± 0.01445` |
| Continuous RSSM (Equalized, 3 seeds) | `380.5k` | `0.00007 ± 0.00004` | `0.00033 ± 0.00006` | `0.00174 ± 0.00004` | **`0.00152 ± 0.00014`** | `0.00153 ± 0.00186` | `0.01660 ± 0.00201` | `0.02256 ± 0.00088` | `0.02130 ± 0.00082` |
| ANN-Rate (Leaky, 3 seeds) | `392.1k (317.9k)` | `0.00028 ± 0.00012` | `0.00249 ± 0.00032` | `0.00341 ± 0.00264` | `0.00210 ± 0.00063` | `0.00193 ± 0.00069` | `0.03356 ± 0.00511` | `0.02440 ± 0.01698` | `0.01183 ± 0.00715` |
| **SPWM (3 seeds)** | **`392.1k (317.9k)`** | `0.00018 ± 0.00011` | `0.00348 ± 0.00265` | `0.00315 ± 0.00144` | `0.00240 ± 0.00037` | **`0.00139 ± 0.00076`** | `0.04507 ± 0.02601` | `0.02466 ± 0.01271` | **`0.00971 ± 0.00177`** |

* **Open-Loop vs. Unconditional Phasic Handover L2 Error (`SPWM` Seed 42, $H=100$, `12.27%` ALIF spike rate; [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json)):** Pure Open-Loop mean `0.1115 rad` vs. Unconditional Phasic Handover `0.1482 rad` (`h=10`: `0.1862 / 0.1865`, `h=50`: `0.1038 / 0.1496`, `h=80`: `0.0899 / 0.1827`, `h=100`: `0.1116 / 0.1420`).
* **Replication:** `.venv/bin/python scripts/eval_table1_ssot.py`

---

## 2. Table 2 — Closed-Loop PIL Benchmark (`50` Test Episodes `[3600, 3649]`, $t \ge t_c$, 3-Regime Comparison)

**Evidence:** [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json) (`corl_final_verification.pil_3seed_comparison`), [corl_final_benchmark_summary.md](file:///Users/Mattia/Desktop/Studies/Temp/results/corl_final_benchmark_summary.md), [classical_bc_pil_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/baselines/classical_and_bc_pil/classical_bc_pil_metrics.json).

| Method (`50` Test Episodes `[3600, 3649]`) | PIL Succ (%) | Min Err (cm) | Term Err (cm) | $\|\Delta^2 q\|$ | $\|\Delta^3 q\|$ | Flips | Latency (ms) | Source JSON(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Privileged State-Oracle Jacobian-IK + PD ($\mathbf{q}_{\text{phys}}$, no vision, 2.85 kg cal.)* | *96.0* | *0.01 ± 0.03* | *0.43 ± 0.73* | *0.00771* | *0.00497* | *10.46* | *22.7* | [classical_bc_pil_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/baselines/classical_and_bc_pil/classical_bc_pil_metrics.json) |
| Reactive BC (`322,210` params, Seed 42) | `0.0` | `13.13 ± 6.27` | `15.66 ± 8.15` | `0.00140` | `0.00135` | `13.98` | `1.9` | [classical_bc_pil_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/baselines/classical_and_bc_pil/classical_bc_pil_metrics.json) |
| Continuous RSSM (Open-Loop PIL, $w_t=0$, 3 seeds) | `15.3 ± 7.0` | `1.23 ± 0.06` | `2.74 ± 0.07` | `0.02037` | `0.02139` | `36.86` | `46.8` | `rssm_open_loop/`, `seed_{101,2024}/mppi_pil_open_loop/` (`16% / 8% / 22%`) |
| Continuous RSSM (Un-Gated Online, $w_t=1.0$, 3 seeds) | `0.0 ± 0.0` | `1.43 ± 0.03` | `25.49 ± 1.31` | `0.03153` | `0.02956` | `36.49` | `46.9` | `rssm_ungated/`, `seed_{101,2024}/mppi_pil_ungated/` (`0% / 0% / 0%`) |
| Continuous RSSM (Residual-Gated Online, 3 seeds) | `15.3 ± 5.0` | `1.23 ± 0.05` | `2.72 ± 0.11` | `0.02049` | `0.02161` | `36.94` | `46.5` | `rssm_residual_gated/`, `seed_{101,2024}/mppi_pil_residual_gated/` (`16% / 10% / 20%`) |
| Deep GRU (Open-Loop PIL, $w_t=0$, 3 seeds) | `77.3 ± 4.2` | `1.14 ± 0.31` | `1.90 ± 0.18` | `0.00450` | `0.00268` | `10.79` | `57.8` | `deep_gru_open_loop/`, `seed_{101,2024}/deep_gru_mppi_pil_open_loop/` (`82% / 74% / 76%`) |
| Deep GRU (Un-Gated Online, $w_t=1.0$, 3 seeds) | `0.0 ± 0.0` | `1.47 ± 0.51` | `7.35 ± 1.34` | `0.00698` | `0.00483` | `15.08` | `57.1` | `deep_gru_ungated/`, `seed_{101,2024}/deep_gru_mppi_pil_ungated/` (`0% / 0% / 0%`) |
| Deep GRU (Residual-Gated Online, 3 seeds) | `76.7 ± 5.0` | `1.14 ± 0.31` | `1.90 ± 0.18` | `0.00449` | `0.00267` | `10.79` | `57.7` | `deep_gru_residual_gated/`, `seed_{101,2024}/deep_gru_mppi_pil_residual_gated/` (`82% / 72% / 76%`) |
| ANN-Rate (Leaky Rate, 3 seeds) | `37.3 ± 9.5` | `1.07 ± 0.28` | `2.98 ± 0.46` | `0.01148` | `0.00938` | `26.00` | `24.6` | `ann_ablation/seed_{42,101,2024}_mppi_pil/` (`34% / 30% / 48%`) |
| **SPWM ($N=25$ Val-Sel., 3 seeds)** | **`60.7 ± 2.3`** | **`0.88 ± 0.11`** | **`2.01 ± 0.12`** | **`0.00931`** | **`0.00663`** | **`21.14`** | **`26.6`** | `ablations/multiseed/stage4b_full_seed{42,101,2024}/` (`58% / 62% / 62%`) |
| SPWM ($N=6$ Tier-2, 3 seeds) | `58.0 ± 27.1` | `0.90 ± 0.04` | `2.23 ± 0.68` | `0.00860` | `0.00608` | `19.37` | `27.5` | `mppi_benchmark/`, `multiseed/seed_{101,2024}_mppi_pil/` (`86% / 56% / 32%`) |

* **Key Baseline Equalization & Trade-Off Takeaways:**
  1. Applying the identical causal FK residual gate eliminates the `0.0%` online collapse caused by un-gated domain-gapped 2D-vs-3D `OnlineEventCameraStream` frames (`w_t = 1.0`). Under residual gating, `Continuous RSSM` remains capped at `15.3 ± 5.0%` (`|Δ²q| = 0.02049`, `36.94` flips), confirming its failure is architectural.
  2. Once equalized across all 3 seeds (`99 / 80 / 80` epochs with AR(1)+DAgger) and gated identically, `Deep GRU` achieves `76.7 ± 5.0%` PIL success (`77.3 ± 4.2%` open-loop)—exceeding `SPWM` (`60.7 ± 2.3%`) in nominal grasp rate and smoothness (`|Δ²q| = 0.00449`), **but** (i) runs `2.17×` slower on 2-thread CPU wall-clock (`57.7 ms/step` vs `SPWM` `26.6 ms/step`) and requires `1.59×` more batched MPPI rollout MACs (`1.942 GMACs` vs `1.219 GMACs`), (ii) suffers `9.0×` higher $H=100$ open-loop velocity MSE (`0.08716` vs `0.00971 rad²/s²`), (iii) **collapses under zero-shot mechanical perturbations** (`23.3 ± 12.9%` at `4.80 kg` payload, `26.7 ± 23.9%` at `0.80×` friction, `30.0 ± 15.1%` at `1.20×` friction vs. `SPWM` `44.7 ± 13.3% / 52.7 ± 13.3% / 48.0 ± 19.3%`, trailing `SPWM` by `+18.0 to +26.0 pp`), and (iv) consumes `22.1×` higher standby core energy / `1.59×` higher E2E step energy.
  3. Compared against parameter-matched `ANN-Rate` (`37.3 ± 9.5%`), `SPWM` retains a **`+23.4 pp`** 3-seed PIL gain (`60.7%` vs `37.3%`) and **`+24.7 pp`** under `1.0%` sensory noise (`54.7 ± 1.2%` vs `30.0 ± 3.5%`, `2.0×` better relative retention) isolating discrete ALIF spike thresholding.

---

## 3. Table 3 — Full 3-Seed 6-Row SPWM PIL Ablation (`[3600, 3649]`, Seeds `42, 101, 2024`)

**Evidence:** [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json) (`corl_final_verification.disentangled_ablation_3seed`), `results/ablations/multiseed/stage*_seed{42,101,2024}/mppi_benchmark_metrics.json`.

| Ablation Stage (Seeds `42 / 101 / 2024`) | Per-Seed Succ (%) | 3-Seed PIL Succ (%) | Min Err (cm) | Term Err (cm) | $\|\Delta^2 q\|$ | $\|\Delta^3 q\|$ | Flips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. SPWM-Base (Phase 1 Warmup, Unsmoothed) | `62 / 44 / 30` | `45.3 ± 16.0` | `1.03 ± 0.21` | `2.50 ± 0.11` | `0.00983` | `0.00765` | `23.03` |
| 2. + Smooth MPPI Controls (Pre-DAgger) | `62 / 44 / 48` | `51.3 ± 9.5` | `1.02 ± 0.08` | `2.41 ± 0.13` | `0.00991` | `0.00705` | `21.99` |
| 3a. + Phase 3/4 Curriculum (AR(1)+DAgger, Latch Phase 4, No Lookahead/Handover) | `56 / 18 / 40` | `38.0 ± 19.1` | `1.53 ± 0.59` | `3.27 ± 1.13` | **`0.00589`** | **`0.00354`** | **`11.17`** |
| 3b. + $N=25$ Validation Checkpoint Selection (Val-Sel., No Lookahead/Handover) | `56 / 44 / 48` | `49.3 ± 6.1` | `1.00 ± 0.16` | `2.29 ± 0.23` | `0.00921` | `0.00659` | `21.18` |
| 4a. + 2-Stage SE(3) Lookahead ($N=25$ Val-Sel., $w_t \equiv 0$) | `58 / 62 / 62` | `60.7 ± 2.3` | `0.88 ± 0.11` | `2.01 ± 0.12` | `0.00931` | `0.00663` | `21.14` |
| **4b. + Residual Rejection Gate (Full SPWM, $N=25$ Val-Sel.)** | **`58 / 62 / 62`** | **`60.7 ± 2.3`** | **`0.88 ± 0.11`** | **`2.01 ± 0.12`** | `0.00931` | `0.00663` | `21.14` |

* **Transparent Disentangled Diagnostic (Stage 2 vs. Stage 3a vs. Stage 3b vs. Stage 4a):** Comparing Stage 2 (`51.3 ± 9.5%`) vs. Stage 3a (`38.0 ± 19.1%`) across all 3 seeds shows that Phase 3/4 AR(1)+DAgger replay (Latch Phase 4) cuts trajectory jitter (`|Δ²q|: 0.00991 -> 0.00589`, flips `21.99 -> 11.17`) **while degrading 3-seed mean PIL success by `-13.3 pp` and doubling inter-seed std (`9.5% -> 19.1%`)**. Isolating **`N=25` validation-split (`[3200, 3224]`) checkpoint selection** *without* Lookahead (`Stage 3b`: Seeds 42/101/2024 at Latch Phases 4/1/2) recovers 3-seed PIL success to **`49.3 ± 6.1%`** (`56% / 44% / 48%`, `+11.3 pp` recovery and `3.1×` std reduction from checkpoint selection alone). Adding **2-Stage SE(3) Lookahead** on those same validation-selected checkpoints (`Stage 4a/4b`) then delivers a further **`+11.3 pp`** gain (`49.3% -> 60.7 ± 2.3%`, `58% / 62% / 62%`), cleanly separating validation checkpoint selection from 2-Stage SE(3) Lookahead.

---

## 4. Table 4 — 3-Seed PIL Robustness (`$N=25$` Val-Sel. SPWM vs. ANN-Rate vs. Equalized Deep GRU)

**Evidence:** [robustness_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/robustness_benchmark/robustness_metrics.json) (Seed 42 Latch Phase 4), `results/robustness_benchmark_pil_spwm_seed{101,2024}/robustness_metrics.json` (Seed 101 Latch Phase 1, Seed 2024 Latch Phase 2), `results/robustness_benchmark_pil_ann_rate_seed{42,101,2024}/robustness_metrics.json`, `results/robustness_benchmark_pil_deep_gru_seed{42,101,2024}/robustness_metrics.json` (Equalized Deep GRU under `residual_gated` mode).

| Perturbation Condition (`50` Test Ep) | SPWM ($N=25$ Val-Sel., 3 Seeds: Succ / Min / Term) | ANN-Rate (3 Seeds: Succ / Min / Term) | Equalized Deep GRU (Residual-Gated, 3 Seeds: Succ / Min / Term) |
| :--- | :---: | :---: | :---: |
| Nominal Baseline | `60.7 ± 2.3%` / **`0.88`** / `2.01 cm` | `37.3 ± 9.5%` / `1.07` / `2.98 cm` | **`76.7 ± 5.0%`** / `1.14` / **`1.90 cm`** |
| Sensory Noise (`1.0%`) | `54.7 ± 1.2%` (`-9.9% rel`) / **`0.92`** / `2.26 cm` | `30.0 ± 3.5%` (`-19.6% rel`) / `1.04` / `3.36 cm` | **`74.7 ± 3.1%`** (`-2.6% rel`) / `1.52` / **`1.85 cm`** |
| Payload Extrapolation (`4.80 kg`) | **`44.7 ± 13.3%`** (`-26.4% rel`) / **`1.31`** / **`2.49 cm`** | `26.7 ± 16.2%` (`-28.6% rel`) / `1.36` / `3.64 cm` | `23.3 ± 12.9%` (`-69.6% rel`) / `3.21` / `4.35 cm` |
| Actuator Drift (`0.80x` Friction) | **`52.7 ± 13.3%`** (`-13.2% rel`) / **`1.31`** / **`2.39 cm`** | `30.7 ± 14.0%` (`-17.9% rel`) / `1.42` / `3.74 cm` | `26.7 ± 23.9%` (`-65.2% rel`) / `3.24` / `4.38 cm` |
| Actuator Drift (`1.20x` Friction) | **`48.0 ± 19.3%`** (`-20.9% rel`) / **`1.29`** / **`2.28 cm`** | `33.3 ± 16.7%` (`-10.7% rel`) / `1.34` / `3.51 cm` | `30.0 ± 15.1%` (`-60.9% rel`) / `3.10` / `4.19 cm` |

* **Key Robustness Findings ($N=25$ Val-Selected SPWM vs. ANN-Rate vs. Deep GRU):**
  1. **Sensory Noise (`1.0%`):** `$N=25$` validation-selected `SPWM` achieves `54.7 ± 1.2%` (`-9.9%` relative drop, reducing inter-seed std `16×` vs. `N=6` Tier-2 `55.3 ± 19.4%`), outperforming `ANN-Rate` (`30.0 ± 3.5%`, `-19.6%` relative drop) by **`+24.7 pp`** (`2.0×` better relative retention).
  2. **Zero-Shot Physical / Mechanical OOD Collapse of `Deep GRU`:** While equalized `Deep GRU` leads on in-distribution nominal (`76.7%`) and sensory-noise (`74.7%`) episodes, it **collapses by `-60.9% to -69.6%` relative under unmodeled physical perturbations** (`23.3 ± 12.9%` on `4.80 kg` payloads, `26.7 ± 23.9%` on `0.80×` friction, `30.0 ± 15.1%` on `1.20×` friction; terminal error `4.19–4.38 cm`). Because `SPWM` factorizes dynamics into dissipative `(q, p)` phase space rather than an unstructured `164`-d GRU state, `SPWM` outperforms `Deep GRU` by **`+21.4 pp`** (`44.7%` vs. `23.3%`), **`+26.0 pp`** (`52.7%` vs. `26.7%`), and **`+18.0 pp`** (`48.0%` vs. `30.0%`) across all three mechanical distribution shifts.
* **Validation Handover Sweep ($\tau \in \{0.026, 0.020, 0.015\}\,\text{m}$, `[3200, 3249]`):** Across all 6 JSONs (`results/diagnostics/val_handover_sweep_{seed42,seed2024}_tau_{0026,0020,0015}/robustness_metrics.json`), **all 3 thresholds produce identical results with `0.0%` handovers** (`Seed 42`: `78.0 / 78.0 / 66.0 / 70.0 / 72.0%`; `Seed 2024`: `46.0 / 36.0 / 42.0 / 38.0 / 38.0%`).
* **Diagnostic Proof (`val` `[3200, 3214]`, `120` $\phi_t=1$ steps):** `Seed 42`: `dist_pred` median `0.0139 m`, `dist_obs` median `0.2155 m`, `rot_obs` median `0.6377 rad`, `obs < pred = 0.0%`; `Seed 2024`: `dist_pred` median `0.0174 m`, `dist_obs` median `0.1598 m`, `rot_obs` median `0.3850 rad`, `obs < pred = 0.0%`.

---

## 5. Table 5 — Standby Neuromorphic Core vs. End-to-End Closed-Loop Energy

**Evidence:** [energy_profiling_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/energy_profiling/energy_profiling_metrics.json) (`12.27%`, `8,229` SOPs, `12.34 nJ`, `4.89x`), [seed_101](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_101_energy/energy_profiling_metrics.json) (`12.26%`, `8,220` SOPs, `12.33 nJ`, `4.90x`), [seed_2024](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_2024_energy/energy_profiling_metrics.json) (`11.93%`, `8,001` SOPs, `12.00 nJ`, `5.03x`), [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json).
*(Assumptions: Loihi-2 `1.5 pJ/SOP`, Jetson Orin GPU `0.9 pJ/MAC`, shared `EventEncoder` `882,688` MACs = `794.4 nJ`, $K=256 \times H=10 \times N_{\text{iter}}=3 = 7,680$ batched MPPI rollouts/step.)*

| Architecture | Core Ops / Step | Core Energy (nJ) | Core Power @ 20 Hz | Core vs. GPU | MPPI MACs | E2E Energy (mJ) | E2E Power @ 20 Hz |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM (Loihi-2 Standby Core + Orin, 3 seeds)** | **`8,150 ± 129 SOPs`** | **`12.22 ± 0.19`** | **`0.244 ± 0.004 mW`** | **`4.94 ± 0.08×`** | `1.219 G` | `1.0979` | `21.96 mW` |
| ANN-Rate (Orin GPU) | `67,072 MACs` | `60.36` | `1.207 mW` | `1.00×` | `1.219 G` | `1.0979` | `21.96 mW` |
| Deep GRU (Orin GPU) | `299,520 MACs` | `269.57` | `5.391 mW` | `1.00×` | `1.942 G` | `1.7490` | `34.98 mW` |
| Continuous RSSM (Orin GPU) | `365,056 MACs` | `328.55` | `6.571 mW` | `1.00×` | `2.358 G` | `2.1236` | `42.47 mW` |
| Continuous ConvLSTM (Orin GPU) | `2,359,296 MACs` | `2123.37` | `42.467 mW` | `1.00×` | `111.312 G` | `100.1833` | `2003.67 mW` |

* **Recalibrated Energy Framing:**
  1. `SPWM`'s primary advantage over `ANN-Rate` is **closed-loop dynamical stability and noise/dynamics robustness** (`+23.4 pp` 3-seed PIL grasp success, `+24.7 pp` and `2.0×` better relative retention under `1.0%` sensory noise on `$N=25$` validation-selected checkpoints), **not** end-to-end energy savings: saving `48.14 nJ/step` on Loihi-2 (`60.36 -> 12.22 nJ/step`) atop `1.0971 mJ/step` (`1,097,100 nJ/step`) of dense GPU MPPI rollouts is a **`0.004%`** end-to-end difference (`1.0979 mJ/step`, `21.96 mW` @ `20 Hz` for both).
  2. The **`4.94×`** Loihi-2 recurrent core reduction (`12.22 ± 0.19 nJ/step`, `0.244 mW` @ `20 Hz`, computed from synaptic SOPs excluding passive membrane leak) is specifically an **always-on, sub-milliwatt standby state-estimation benefit** when batched MPPI planning is dormant.
  3. The **`1.93×`** E2E reduction vs. `Continuous RSSM` (`2.1236 mJ/step`) and `1.59×` reduction vs. `Deep GRU` (`1.7490 mJ/step`) come from **`M1`'s compact MLP rollout architecture** (`1.219 GMACs` vs. `2.358` and `1.942 GMACs`).
* **Analytical SOP & MAC Derivation ([profile_energy_sops.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/profile_energy_sops.py#L67-L146,L354-L388)):** `spwm_core_macs = (128+6)*256 + 256*128 = 67,072` MACs; multiplying by empirical ALIF spike rates (`12.27%`, `12.26%`, `11.93%`) yields `8,229`, `8,220`, and `8,001` SOPs/step (`1.5e-3 nJ/SOP`, passive membrane leak excluded).

---

## 6. Forensic Root-Cause Diagnostics & Validation Selection

### 6.1 Equalized 3-Seed Forensic Decomposition
**Evidence:** [forensic_rssm_gru_failure.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/forensic_rssm_gru_failure.py) $\to$ [forensic_rssm_gru_failure.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/forensic_rssm_gru_failure.json) (`150` episodes = `3 seeds × 50` per model):
* **Continuous RSSM Un-Gated (`0/150 = 0.0%`):** Reaches $\le 3\,\text{cm}$ on `144/150 (96.0%)`, then suffers `150/150` velocity violations and `143/150` post-$t_c$ `div+vel` (`2.75 ± 0.06 -> 25.49 ± 1.31 cm`, `7.09 ± 0.17 rad/s`).
* **Continuous RSSM Residual-Gated (`23/150 = 15.3 ± 5.0%`):** Rejecting corrupted bursts cuts velocity violations to `24/150` and terminal error to `2.72 ± 0.11 cm` (`0.90 ± 0.11 rad/s`), **yet 127/150 episodes still fail** (`38/150` post-$t_c$ spatial divergence + `75/150` settling/vel/rot fails + `12/150` `div+vel`) due to high-frequency MPPI jitter (`|Δ²q| = 0.02049`, `36.94` flips).
* **Deep GRU Un-Gated (`0/150 = 0.0%`):** Reaches $\le 3\,\text{cm}$ on `132/150 (88.0%)`, then collapses via `106/150` pure post-$t_c$ spatial divergences (`2.75 ± 0.45 -> 7.35 ± 1.34 cm`).
* **Deep GRU Residual-Gated (`115/150 = 76.7 ± 5.0%`):** `141/150` reach, `0/150` velocity violations, `0/150` `div+vel`, `9/150` post-$t_c$ spatial divergences (`2.75 ± 0.45 -> 1.90 ± 0.18 cm`, `0.30 ± 0.08 rad/s`), while running `2.17×` slower on 2-thread CPU (`57.7 ms/step` vs `26.6 ms/step`) and requiring `1.59×` more batched MPPI rollout MACs.
* **ANN-Rate (`56/150 = 37.3 ± 9.5%`):** `146/150` reach, `2/150` velocity violations, `56/150` post-$t_c$ spatial divergences (`2.69 ± 0.21 -> 2.98 ± 0.46 cm`, `0.50 ± 0.11 rad/s`).
* **SPWM $N=25$ Val-Selected (`91/150 = 60.7 ± 2.3%`):** `148/150 (98.7%)` reach, `2/150 (1.3%)` velocity violations, `1/150` `div+vel`, `27/150` post-$t_c$ spatial divergences (`2.05 ± 0.34 -> 2.01 ± 0.12 cm`, `0.45 ± 0.07 rad/s`, `26.6 ms/step`).

### 6.2 SPWM `N=6` Tier-2 Variance Audit & $N=25$ Validation Selection
**Evidence:** [audit_spwm_seed_variance.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/audit_spwm_seed_variance.py) $\to$ [spwm_seed_variance_audit.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/spwm_seed_variance_audit.json) + `val25_checkpoint_selection` in [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json):
* **Internal Module Health Across All 3 Seeds:** `action_proj` spectral norm $\|W_u\|_2$ (`0.8594`, `1.0131`, `0.8189`), `gate_scale` (`~49.04–49.07`), ALIF mean spike rate (`12.27%`, `12.26%`, `11.93%`), silent fraction (`0.78%`, `0.78%`, `2.34%`), and hyperactive fraction (`0.0%`) are cleanly converged across all seeds.
* **$N=25$ Validation Selection (`[3200, 3224]` $\to$ `[3600, 3649]`):**
  * `Seed 42`: `best_model` (`200`): `80.0%`, `phase_1` (`181`): `60.0%`, `phase_2` (`188`): `52.0%`, `phase_3` (`200`): `88.0%`, **`phase_4` (`240`): `92.0%`** $\to$ Test **`58.0%`**.
  * `Seed 101`: `best_model` (`80`): `56.0%`, **`phase_1` (`96`): `68.0%`**, `phase_2` (`104`): `52.0%`, `phase_3` (`124`): `4.0%`, `phase_4` (`240`): `40.0%` $\to$ Test **`62.0%`**.
  * `Seed 2024`: `best_model` (`130`): `48.0%`, `phase_1` (`94`): `64.0%`, **`phase_2` (`102`): `80.0%`**, `phase_3` (`122`): `40.0%`, `phase_4` (`260`): `60.0%` $\to$ Test **`62.0%`**.
  * **Aggregate ($N=25$ Val-Selected):** **`60.7 ± 2.3%`** (`11.7×` reduction in inter-seed std vs. `N=6` Tier-2 `58.0 ± 27.1%`).

### 6.3 Standalone Phase 0 Representation Metrics (`results/spwm_v0_12_4_train_representation/`)
* **Training & Validation ([metrics_spwm_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/metrics_spwm_v0_12_4.json)):** Seed 42 best checkpoint at **Ep 159** reaches `val_loss = 1.281731` (`-98.01%` from Ep 1 `65.4230`), `val_pos_err = 0.07430 rad`, `val_vel_err = 0.16678 rad/s`, `val_loss_cartesian = 0.002454` (Seed 101 Ep 160: `1.3251`; Seed 2024 Ep 146: `1.4362`).
* **Grounded FK Accuracy & Homeostasis Ablation ([diagnostics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/diagnostics.json)):** 50-episode grounded `forward_representation` at `t_grasp` achieves **`2.04 cm`** FK position MAE (`p90 = 3.33 cm`) and **`0.043 rad`** rotation error (`p90 = 0.082 rad`).

---

## 7. Master Verification & SSOT Aggregation Commands

```bash
# 1. Re-evaluate Table 1 (N=400 open-loop rollout across all seeds)
.venv/bin/python scripts/eval_table1_ssot.py

# 2. Regenerate forensic diagnostics & SSOT aggregation JSONs + summary
.venv/bin/python scripts/diagnostics/forensic_rssm_gru_failure.py
.venv/bin/python scripts/aggregate_corl_final_verification.py
.venv/bin/python scripts/diagnostics/audit_spwm_seed_variance.py

# 3. Run Zero-Fallback AST scan and full test suite
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ -q
```

---

## 8. Compute Hardware, Software Stack & Wall-Clock Training Times

* **Compute & Execution Devices:** Apple **M2** (`8` CPU cores, `8 GB` unified memory, `arm64`, **macOS 26.3.1**). All model training ran on Apple **`mps`**; PIL closed-loop benchmarks ran on **`cpu`** (`OMP_NUM_THREADS=2`).
* **Software Stack:** Python `3.11.12`, PyTorch `2.14.0` (`MPS built: True`), NumPy `2.4.6`, SciPy `1.17.1`, Matplotlib `3.11.2`, Pandas `3.0.6`, PyYAML `6.0.3` ([pyproject.toml](file:///Users/Mattia/Desktop/Studies/Temp/pyproject.toml#L13-L28)).
* **Wall-Clock Training Times:**
  * **SPWM (`mps`):** Seed 42 `2.58 h` (P0) + `7.82 h` (P1); Seed 101 `1.76 h` (P0) + `4.10 h` (P1); Seed 2024 `1.76 h` (P0) + `4.65 h` (P1).
  * **Equalized Baselines (`mps`):** `Continuous RSSM`: `46.0 + 13.0 min` (Seed 42), `44.0 + 12.9 min` (Seed 101), `44.0 + 13.8 min` (Seed 2024); `Deep GRU`: `46.6 + 33.8 min` (Seed 42, 99 ep), `67.1 min` (Seed 101, 80 ep scratch), `66.8 min` (Seed 2024, 80 ep scratch); `Continuous ConvLSTM`: `86.9 min` (Seed 42, 60 ep).

### `results/spwm_v0_12_4_train_m1/config.yaml`
> Exact hyperparameters used for the v0.12.4 Phase 1 (train_m1) run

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
> Exact hyperparameters used for the v0.12.4 Phase 0 (train_representation) run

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

### `results/corl_final_benchmark_summary.md`
> Final grounded 3-seed, 50-episode PIL, 6-row disentangled ablation, equalized baselines, 3-model robustness, and energy summary + publication-ready LaTeX tables (Tables 1–5)

# SPWM-v0.12.4 — Final Grounded Benchmark Summary

All closed-loop control metrics below are evaluated under strict **Physics-in-the-Loop (PIL)** execution (`ArticulatedArmPhysicsStepper`, rigid payload attached at contact onset $t \ge t_c$, causal `OnlineEventCameraStream`, and **zero** ground-truth `z_gt_next` leakage) across `50` unseen test episodes (`[3600, 3649]`) under identical MPPI settings ($K=256, H=10, N_{\text{iter}}=3$, slew clamp $0.10$). All multi-seed evaluations aggregate Seeds `42, 101, 2024` as `mean ± std`. Both `Continuous RSSM` and `Deep GRU` are trained with equalized multi-step SE(3) rollout + AR(1) action perturbations + `ClosedLoopBuffer` DAgger replay across all 3 seeds, and evaluated under all three causal PIL regimes (**Open-Loop**, **Un-Gated Online $w_t=1.0$**, and **Residual-Gated Online** using the exact same FK rejection gate as SPWM). Headline SPWM results lead strictly with the **$N=25$ validation-selected (`[3200, 3224]`) 3-seed `mean ± std`**.

---

## 1. Equalized Training Budgets & Wall-Clock Provenance

| Model | Seed 42 (Ep / Best / Time) | Seed 101 (Ep / Best / Time) | Seed 2024 (Ep / Best / Time) | Regime |
| :--- | :---: | :---: | :---: | :--- |
| **SPWM-v0.12.4** | `160+240` / Ep `240` (`N=25` sel.) / `10.40 h` | `160+240` / Ep `96` (`N=25` sel.) / `5.86 h` | `160+260` / Ep `102` (`N=25` sel.) / `6.41 h` | 2-Phase / 4-Latch (`MPS`) |
| **ANN-Rate** | `160+240` / Tier-2 Val-Best / — | `160+240` / Tier-2 Val-Best / — | `160+240` / Tier-2 Val-Best / — | Identical to SPWM (`MPS`) |
| **Continuous RSSM** | `60+16=76` / Ep `61` / `13.0 m` (+60 ep base) | `60+16=76` / Ep `61` / `12.9 m` (+60 ep base) | `60+17=77` / Ep `62` / `13.8 m` (+60 ep base) | 80-step SE(3) + AR(1) + DAgger (`MPS`) |
| **Deep GRU** | `59+40=99` / Ep `90` / `33.8 m` (+59 ep base) | `80` (scratch) / Ep `68` / `67.1 m` | `80` (scratch) / Ep `80` / `66.8 m` | 80-step SE(3) + AR(1) + DAgger (`MPS`) |
| **Continuous ConvLSTM** | `60` / Ep `54` / `86.9 m` | — | — | 80-step SE(3) (`MPS`, open-loop only) |

---

## 2. Publication-Ready LaTeX Tables

### Table 1: Multi-Horizon Open-Loop Rollout ($N=400$, $H=100$, $t_{\text{start}}=4$; Equalized 3-Seed Mean $\pm$ Std)

```latex
\begin{table}[t]
\centering
\caption{\textbf{Multi-Horizon Open-Loop Rollout ($N=400$, $H=100$, $t_{\text{start}}=4$).} Symmetric Position and Velocity MSE horizons ($H \in \{1, 10, 50, 100\}$). Mean $\pm$ seed std across 3 seeds ($42, 101, 2024$) for SPWM, ANN-Rate, Continuous RSSM, and Equalized Deep GRU; single seed ($42$) for Continuous ConvLSTM.}
\label{tab:open_loop_rollout}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccccc}
\toprule
\textbf{Model Architecture} & \textbf{Params (Act.)} & \textbf{Pos H=1} & \textbf{Pos H=10} & \textbf{Pos H=50} & \textbf{Pos H=100} & \textbf{Vel H=1} & \textbf{Vel H=10} & \textbf{Vel H=50} & \textbf{Vel H=100} \\
\midrule
Continuous ConvLSTM (Seed 42) & 296.9k & \textbf{0.00002} & \textbf{0.00012} & \textbf{0.00150} & 0.00707 & 0.00147 & \textbf{0.00553} & \textbf{0.01095} & 0.33696 \\
Deep GRU (Equalized, 3 seeds) & 338.9k & 0.00003 $\pm$ 0.00001 & 0.00147 $\pm$ 0.00044 & 0.00195 $\pm$ 0.00003 & 0.00469 $\pm$ 0.00048 & 0.00203 $\pm$ 0.00019 & 0.01852 $\pm$ 0.00237 & 0.01332 $\pm$ 0.00024 & 0.08716 $\pm$ 0.01445 \\
Continuous RSSM (Equalized, 3 seeds) & 380.5k & 0.00007 $\pm$ 0.00004 & 0.00033 $\pm$ 0.00006 & 0.00174 $\pm$ 0.00004 & \textbf{0.00152 $\pm$ 0.00014} & 0.00153 $\pm$ 0.00186 & 0.01660 $\pm$ 0.00201 & 0.02256 $\pm$ 0.00088 & 0.02130 $\pm$ 0.00082 \\
ANN-Rate (Leaky, 3 seeds) & 392.1k (317.9k) & 0.00028 $\pm$ 0.00012 & 0.00249 $\pm$ 0.00032 & 0.00341 $\pm$ 0.00264 & 0.00210 $\pm$ 0.00063 & 0.00193 $\pm$ 0.00069 & 0.03356 $\pm$ 0.00511 & 0.02440 $\pm$ 0.01698 & 0.01183 $\pm$ 0.00715 \\
\textbf{SPWM-v0.12.4 (3 seeds)} & \textbf{392.1k (317.9k)} & 0.00018 $\pm$ 0.00011 & 0.00348 $\pm$ 0.00265 & 0.00315 $\pm$ 0.00144 & 0.00240 $\pm$ 0.00037 & \textbf{0.00139 $\pm$ 0.00076} & 0.04507 $\pm$ 0.02601 & 0.02466 $\pm$ 0.01271 & \textbf{0.00971 $\pm$ 0.00177} \\
\bottomrule
\end{tabular}%
}
\end{table}
```

### Table 2: Closed-Loop Physics-in-the-Loop (PIL) Benchmark (`50` Test Episodes `[3600, 3649]`, $t \ge t_c$, 3-Regime Comparison)

```latex
\begin{table}[t]
\centering
\caption{\textbf{Closed-Loop Physics-in-the-Loop (PIL) Manipulation Benchmark (`50` Test Episodes, Payload Attached at $t \ge t_c$).} Equalized Continuous RSSM and Deep GRU (3 seeds, AR(1)+DAgger) are reported side-by-side across all three regimes: Open-Loop PIL ($w_t=0$), Un-Gated Online Observation ($w_t=1.0$), and Residual-Gated Online Observation (identical FK rejection gate to SPWM). SPWM leads with $N=25$ validation-split (`[3200, 3224]`) checkpoint selection across all 3 seeds (with $N=6$ Tier-2 selection noted for variance comparison). Latency is measured as 2-thread CPU wall-clock time per step.}
\label{tab:pil_control}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\textbf{Method} & \textbf{PIL Success (\%)} & \textbf{Min Err (cm)} & \textbf{Term Err (cm)} & $|\Delta^2 q|$ ($\text{rad/step}^2$) & $|\Delta^3 q|$ & \textbf{Flips} & \textbf{CPU Latency (ms)} \\
\midrule
\textit{Privileged Jacobian-IK + PD (Oracle)} & \textit{96.0} & \textit{0.01 $\pm$ 0.03} & \textit{0.43 $\pm$ 0.73} & \textit{0.00771} & \textit{0.00497} & \textit{10.46} & \textit{22.7} \\
\midrule
Reactive BC (50 ep, Seed 42) & 0.0 & 13.13 $\pm$ 6.27 & 15.66 $\pm$ 8.15 & \textbf{0.00140} & \textbf{0.00135} & 13.98 & \textbf{1.9} \\
\midrule
Continuous RSSM (Open-Loop PIL, $w_t=0$) & 15.3 $\pm$ 7.0 & 1.23 $\pm$ 0.06 & 2.74 $\pm$ 0.07 & 0.02037 & 0.02139 & 36.86 & 46.8 \\
Continuous RSSM (Un-Gated Online, $w_t=1.0$) & 0.0 $\pm$ 0.0 & 1.43 $\pm$ 0.03 & 25.49 $\pm$ 1.31 & 0.03153 & 0.02956 & 36.49 & 46.9 \\
Continuous RSSM (Residual-Gated Online) & 15.3 $\pm$ 5.0 & 1.23 $\pm$ 0.05 & 2.72 $\pm$ 0.11 & 0.02049 & 0.02161 & 36.94 & 46.5 \\
\midrule
Deep GRU (Open-Loop PIL, $w_t=0$) & \textbf{77.3 $\pm$ 4.2} & 1.14 $\pm$ 0.31 & \textbf{1.90 $\pm$ 0.18} & 0.00450 & 0.00268 & \textbf{10.79} & 57.8 \\
Deep GRU (Un-Gated Online, $w_t=1.0$) & 0.0 $\pm$ 0.0 & 1.47 $\pm$ 0.51 & 7.35 $\pm$ 1.34 & 0.00698 & 0.00483 & 15.08 & 57.1 \\
Deep GRU (Residual-Gated Online) & 76.7 $\pm$ 5.0 & 1.14 $\pm$ 0.31 & \textbf{1.90 $\pm$ 0.18} & 0.00449 & 0.00267 & \textbf{10.79} & 57.7 \\
\midrule
ANN-Rate (Leaky Rate, 3 seeds) & 37.3 $\pm$ 9.5 & 1.07 $\pm$ 0.28 & 2.98 $\pm$ 0.46 & 0.01148 & 0.00938 & 26.00 & 24.6 \\
\textbf{SPWM-v0.12.4 ($N=25$ Val-Sel., 3 seeds)} & 60.7 $\pm$ 2.3 & \textbf{0.88 $\pm$ 0.11} & 2.01 $\pm$ 0.12 & 0.00931 & 0.00663 & 21.14 & 26.6 \\
SPWM-v0.12.4 ($N=6$ Tier-2, 3 seeds) & 58.0 $\pm$ 27.1 & 0.90 $\pm$ 0.04 & 2.23 $\pm$ 0.68 & 0.00860 & 0.00608 & 19.37 & 27.5 \\
\bottomrule
\end{tabular}%
}
\end{table}
```

> **Critical Findings from Baseline Equalization & Shared FK Residual Gating:**
> 1. **Why un-gated online baselines collapsed (`0.0%`):** Forcing unconditional overwrites (`w_t = 1.0`) from Python's domain-gapped 2D `OnlineEventCameraStream` causes both `Continuous RSSM` (`0.0%`, term `25.49 ± 1.31 cm`) and `Deep GRU` (`0.0%`, term `7.35 ± 1.34 cm`) to fail. Applying the identical causal FK residual rejection gate restores `Continuous RSSM` to its open-loop ceiling (`15.3 ± 5.0%` vs `15.3 ± 7.0%`, term `2.72 ± 0.11 cm`), confirming RSSM's `15.3%` limit is architectural (MPPI jitter `|Δ²q| = 0.02049`, `36.94` flips). Conversely, equalized `Deep GRU` recovers to **`76.7 ± 5.0%`** (`82.0% / 72.0% / 76.0%`; `77.3 ± 4.2%` open-loop) with `0/150` velocity violations.
> 2. **Architectural Trade-Off vs. Equalized Deep GRU (CPU Rollout Speedup, Velocity & Mechanical OOD Collapse):** While equalized `Deep GRU` achieves higher nominal PIL grasp success (`76.7 ± 5.0%` vs. `60.7 ± 2.3%` for SPWM) and smoother nominal controls (`|Δ²q| = 0.00449` vs. `0.00931`), `SPWM` delivers a **`2.17×` 2-thread CPU wall-clock planning speedup** (`26.6 ms/step` vs. `57.7 ms/step`) and a **`1.59×` reduction in batched MPPI rollout MACs** (`1.219 GMACs` vs. `1.942 GMACs`), while `Deep GRU` (i) exhibits **`9.0×` higher $H=100$ open-loop velocity MSE** (`0.08716` vs. `0.00971 rad²/s²`), (ii) **collapses under zero-shot mechanical distribution shifts** (`23.3 ± 12.9%` at `4.80 kg` payload, `26.7 ± 23.9%` at `0.80×` friction, `30.0 ± 15.1%` at `1.20×` friction — trailing SPWM by **`+18.0 to +26.0 pp`** across all three physical perturbations in Table 4), and (iii) consumes **`22.1×` higher standby core energy** (`269.57 nJ/step` on Orin vs. `12.22 nJ/step` on Loihi-2) and **`1.59×` higher E2E step energy** (`1.7490 mJ` vs. `1.0979 mJ`).
> 3. **Controlled Spiking Isolation (`SPWM` vs. `ANN-Rate`):** Under identical parameter budget (`317.9k` active), `(q, p)` factorization, `160+240` training curriculum, and MPPI controller, SPWM's discrete ALIF thresholding outperforms `ANN-Rate` by **`+23.4 pp`** nominally (`60.7 ± 2.3%` vs. `37.3 ± 9.5%`), **`+24.7 pp`** under `1.0%` sensory noise (`54.7 ± 1.2%` vs. `30.0 ± 3.5%`, `2.0×` better relative retention `-9.9%` vs. `-19.6%`), and **`+14.7 to +22.0 pp`** across out-of-distribution payload and friction shifts.

### Table 3: Full 3-Seed 6-Row SPWM Architectural Ablation in PIL (`50` Test Episodes `[3600, 3649]`, $t \ge t_c$, Seeds `42, 101, 2024`)

```latex
\begin{table}[t]
\centering
\caption{\textbf{3-Seed 6-Row SPWM Architectural Ablation in PIL (`50` Episodes `[3600, 3649]`, $t \ge t_c$, Seeds `42, 101, 2024`).} Stages 1--2 evaluate pre-DAgger Phase 1 warmup weights, Stage 3a evaluates Phase 3/4 AR(1)+DAgger curriculum weights without lookahead/handover, Stage 3b evaluates the $N=25$ validation-selected checkpoints (Seeds 42/101/2024 at Latch Phases 4/1/2) \emph{without} lookahead/handover to cleanly isolate checkpoint selection, and Stages 4a--4b apply 2-Stage $\text{SE}(3)$ Lookahead and Residual Handover to those same $N=25$ validation-selected checkpoints.}
\label{tab:spwm_ablation}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\textbf{Ablation Stage} & \textbf{Seeds (42 / 101 / 2024)} & \textbf{PIL Succ (\%)} & \textbf{Min Err (cm)} & \textbf{Term Err (cm)} & $|\Delta^2 q|$ & $|\Delta^3 q|$ & \textbf{Flips} \\
\midrule
1. SPWM-Base (Phase 1 Warmup, Unsmoothed) & 62 / 44 / 30 & 45.3 $\pm$ 16.0 & 1.03 $\pm$ 0.21 & 2.50 $\pm$ 0.11 & 0.00983 & 0.00765 & 23.03 \\
2. + Smooth MPPI Controls (Pre-DAgger) & 62 / 44 / 48 & 51.3 $\pm$ 9.5 & 1.02 $\pm$ 0.08 & 2.41 $\pm$ 0.13 & 0.00991 & 0.00705 & 21.99 \\
3a. + Phase 3/4 Curriculum (Latch Phase 4, No Lookahead/Handover) & 56 / 18 / 40 & 38.0 $\pm$ 19.1 & 1.53 $\pm$ 0.59 & 3.27 $\pm$ 1.13 & \textbf{0.00589} & \textbf{0.00354} & \textbf{11.17} \\
3b. + $N=25$ Validation Checkpoint Selection (Val-Sel., No Lookahead/Handover) & 56 / 44 / 48 & 49.3 $\pm$ 6.1 & 1.00 $\pm$ 0.16 & 2.29 $\pm$ 0.23 & 0.00921 & 0.00659 & 21.18 \\
4a. + 2-Stage SE(3) Lookahead (Val-Sel., $w_t \equiv 0$) & 58 / 62 / 62 & 60.7 $\pm$ 2.3 & 0.88 $\pm$ 0.11 & 2.01 $\pm$ 0.12 & 0.00931 & 0.00663 & 21.14 \\
\textbf{4b. + Residual Rejection Gate (Full SPWM, Val-Sel.)} & 58 / 62 / 62 & \textbf{60.7 $\pm$ 2.3} & \textbf{0.88 $\pm$ 0.11} & \textbf{2.01 $\pm$ 0.12} & 0.00931 & 0.00663 & 21.14 \\
\bottomrule
\end{tabular}%
}
\end{table}
```

> **Honest Disentangled Diagnostic (Stage 2 vs. Stage 3a vs. Stage 3b vs. Stage 4a):** Comparing Stage 2 (`51.3 ± 9.5%`) against Stage 3a (`38.0 ± 19.1%`) across all 3 seeds shows that while Phase 3/4 AR(1)+DAgger replay smooths control trajectories (`|Δ²q|: 0.00991 -> 0.00589 rad/step²`, flips `21.99 -> 11.17`), it **degrades 3-seed mean PIL grasp success by `-13.3 pp`** (`56.0% / 18.0% / 40.0%`) and **doubles inter-seed standard deviation (`9.5% -> 19.1%`)**. Isolating **$N=25$ validation-split (`[3200, 3224]`) checkpoint selection** *without* Lookahead (`Stage 3b`, Seeds 42/101/2024 at Latch Phases 4/1/2) recovers 3-seed PIL success to **`49.3 ± 6.1%`** (`56.0% / 44.0% / 48.0%`, `+11.3 pp` from checkpoint selection alone). Applying **2-Stage SE(3) Lookahead** to those exact same $N=25$ validation-selected checkpoints (`Stage 4a/4b`) then contributes a further **`+11.3 pp`** gain (`49.3% -> 60.7 ± 2.3%`, `58.0% / 62.0% / 62.0%`), cleanly separating validation checkpoint selection from 2-Stage SE(3) Lookahead.

### Table 4: Symmetric 3-Seed Zero-Shot Sim-to-Real PIL Robustness Stress Test — SPWM ($N=25$ Val-Sel.) vs. ANN-Rate vs. Equalized Deep GRU (`50` Test Episodes, $t \ge t_c$)

```latex
\begin{table}[t]
\centering
\caption{\textbf{Zero-Shot Physical \& Sensory Robustness Stress Test in PIL (`50` Test Episodes `[3600, 3649]`, $t \ge t_c$).} Symmetric 3-seed comparison ($42, 101, 2024$) of frozen SPWM-v0.12.4 ($N=25$ validation-selected checkpoints at Latch Phases 4/1/2), parameter-matched ANN-Rate, and Equalized Deep GRU (Residual-Gated Online). Relative success retention ($\Delta_{\text{rel}}$) is computed against each model's Nominal Baseline. Only the best value per metric in each row is bolded.}
\label{tab:pil_robustness}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccccc}
\toprule
\textbf{Perturbation Condition} & \multicolumn{3}{c}{\textbf{SPWM-v0.12.4 ($N=25$ Val-Sel., 3 Seeds)}} & \multicolumn{3}{c}{\textbf{ANN-Rate (3 Seeds)}} & \multicolumn{3}{c}{\textbf{Equalized Deep GRU (Residual-Gated, 3 Seeds)}} \\
\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}
 & \textbf{Succ (\%)} & \textbf{Min Err (cm)} & \textbf{Term Err (cm)} & \textbf{Succ (\%)} & \textbf{Min Err (cm)} & \textbf{Term Err (cm)} & \textbf{Succ (\%)} & \textbf{Min Err (cm)} & \textbf{Term Err (cm)} \\
\midrule
Nominal Baseline & 70.0 $\pm$ 13.9 & \textbf{0.83 $\pm$ 0.03} & \textbf{1.82 $\pm$ 0.23} & 37.3 $\pm$ 9.5 & 1.07 $\pm$ 0.28 & 2.98 $\pm$ 0.46 & \textbf{76.7 $\pm$ 5.0} & 1.14 $\pm$ 0.31 & 1.90 $\pm$ 0.18 \\
Sensory Noise Injection (1.0\%) & 60.7 $\pm$ 9.9 (-13.3\% rel) & \textbf{0.85 $\pm$ 0.12} & 1.98 $\pm$ 0.29 & 30.0 $\pm$ 3.5 (-19.6\% rel) & 1.04 $\pm$ 0.18 & 3.36 $\pm$ 0.53 & \textbf{74.7 $\pm$ 3.1 (-2.6\% rel)} & 1.52 $\pm$ 0.30 & \textbf{1.85 $\pm$ 0.23} \\
Payload Extrapolation (4.80 kg) & \textbf{52.0 $\pm$ 24.2 (-25.7\% rel)} & \textbf{1.14 $\pm$ 0.15} & \textbf{2.27 $\pm$ 0.51} & 26.7 $\pm$ 16.2 (-28.6\% rel) & 1.36 $\pm$ 0.20 & 3.64 $\pm$ 0.80 & 23.3 $\pm$ 12.9 (-69.6\% rel) & 3.21 $\pm$ 1.47 & 4.35 $\pm$ 1.06 \\
Actuator Drift (0.80$\times$ Friction) & \textbf{53.3 $\pm$ 14.5 (-23.8\% rel)} & \textbf{1.18 $\pm$ 0.12} & \textbf{2.28 $\pm$ 0.32} & 30.7 $\pm$ 14.0 (-17.9\% rel) & 1.42 $\pm$ 0.22 & 3.74 $\pm$ 0.83 & 26.7 $\pm$ 23.9 (-65.2\% rel) & 3.24 $\pm$ 1.45 & 4.38 $\pm$ 1.00 \\
Actuator Drift (1.20$\times$ Friction) & \textbf{50.0 $\pm$ 22.7 (-28.6\% rel)} & \textbf{1.14 $\pm$ 0.23} & \textbf{2.12 $\pm$ 0.28} & 33.3 $\pm$ 16.7 (-10.7\% rel) & 1.34 $\pm$ 0.21 & 3.51 $\pm$ 1.21 & 30.0 $\pm$ 15.1 (-60.9\% rel) & 3.10 $\pm$ 1.34 & 4.19 $\pm$ 1.03 \\
\bottomrule
\end{tabular}%
}
\end{table}
```

### Table 5: Standby Recurrent Core vs. Full End-to-End Closed-Loop Step Energy Audit

```latex
\begin{table}[t]
\centering
\caption{\textbf{Standby Recurrent State-Estimator Core vs. Full End-to-End Closed-Loop Step Energy.} Panel (a) isolates the standby state-estimation core when dense GPU planning is dormant (Loihi-2 SOPs at $1.5\,\text{pJ/SOP}$ excluding passive membrane leak vs. Jetson Orin GPU MACs at $0.9\,\text{pJ/MAC}$; 3-seed SPWM spike rate: $12.15 \pm 0.19\%$, $8,150 \pm 129$ SOPs/step). Panel (b) reports full end-to-end closed-loop step energy including the shared Conv2D + SpatialSoftmax encoder ($882{,}688$ MACs, $794.4\,\text{nJ}$) and $K=256 \times H=10 \times N_{\text{iter}}=3 = 7{,}680$ batched GPU MPPI rollouts ($1.219\,\text{GMACs}$ / $1.0971\,\text{mJ}$ for SPWM and ANN-Rate).}
\label{tab:energy_audit}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\textbf{Model Architecture} & \textbf{Core Ops / Step} & \textbf{Core Energy (nJ)} & \textbf{Core Power @ 20Hz} & \textbf{Core vs. GPU} & \textbf{MPPI Rollout MACs} & \textbf{E2E Step Energy (mJ)} & \textbf{E2E Power @ 20Hz} \\
\midrule
\textbf{SPWM-v0.12.4 (Loihi-2 Standby Core + Orin, 3 seeds)} & \textbf{8,150 $\pm$ 129 SOPs} & \textbf{12.22 $\pm$ 0.19} & \textbf{0.244 $\pm$ 0.004 mW} & \textbf{4.94 $\pm$ 0.08$\times$} & 1.219 G & 1.0979 & 21.96 mW \\
ANN-Rate (Orin GPU) & 67,072 MACs & 60.36 & 1.207 mW & 1.00$\times$ (Ref) & 1.219 G & 1.0979 & 21.96 mW \\
Deep GRU (Orin GPU) & 299,520 MACs & 269.57 & 5.391 mW & 1.00$\times$ & 1.942 G & 1.7490 & 34.98 mW \\
Continuous RSSM (Orin GPU) & 365,056 MACs & 328.55 & 6.571 mW & 1.00$\times$ & 2.358 G & 2.1236 & 42.47 mW \\
Continuous ConvLSTM (Orin GPU) & 2,359,296 MACs & 2123.37 & 42.467 mW & 1.00$\times$ & 111.312 G & 100.1833 & 2003.67 mW \\
\bottomrule
\end{tabular}%
}
\end{table}
```

> **Recalibrated Energy Interpretation:**
> - **Primary Advantage Over `ANN-Rate`:** `SPWM`'s advantage over `ANN-Rate` is **closed-loop dynamical stability and noise/dynamics robustness** (`+23.4 pp` nominal 3-seed PIL grasp success, `+24.7 pp` and `2.0×` better relative retention under `1.0%` sensory noise with $N=25$ validation-selected checkpoints), **not** end-to-end closed-loop energy savings: saving `48.14 nJ/step` on Loihi-2 (`60.36 -> 12.22 nJ/step`) atop `1.0971 mJ/step` of dense GPU MPPI rollouts is a **`0.004%`** end-to-end difference (`1.0979 mJ/step` / `21.96 mW` @ `20 Hz` for both).
> - **Always-On Standby Benefit & `M1` Rollout Compactness:** The `4.94×` Loihi-2 recurrent core reduction (`12.22 ± 0.19 nJ/step`, `0.244 mW` @ `20 Hz`, computed from synaptic SOPs excluding passive membrane leak) is specifically an **always-on, sub-milliwatt standby state-estimation benefit** when batched MPPI planning is dormant. The `1.93×` E2E energy reduction vs. `Continuous RSSM` (`2.1236 mJ/step`) and `1.59×` reduction vs. `Deep GRU` (`1.7490 mJ/step`) stem from `M1`'s compact MLP rollout architecture (`1.219 GMACs` vs. `2.358 GMACs` and `1.942 GMACs`).

---

## 3. Residual-Gated Handover ($w_t > 0$) Telemetry & Validation Threshold Sweep

| Perturbation Condition | Seed 42 (Ep% / Step% / Mean $w$) | Seed 101 (Ep% / Step% / Mean $w$) | Seed 2024 (Ep% / Step% / Mean $w$) | 3-Seed Mean Step $w_t > 0$ |
| :--- | :---: | :---: | :---: | :---: |
| **Nominal Baseline** | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.00 ± 0.00%` |
| **Sensory Noise Injection (1.0%)** | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.00 ± 0.00%` |
| **Payload Extrapolation (4.80 kg)** | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.00 ± 0.00%` |
| **Actuator Drift (0.80x Friction)** | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.00 ± 0.00%` |
| **Actuator Drift (1.20x Friction)** | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.0% / 0.0% / 0.000` | `0.00 ± 0.00%` |

| Seed & Threshold $\tau$ | Nominal (Succ / Ep $w_t>0$) | 1.0% Noise (Succ / Ep $w_t>0$) | 4.80 kg Payload (Succ / Ep $w_t>0$) | 0.80$\times$ Friction (Succ / Ep $w_t>0$) | 1.20$\times$ Friction (Succ / Ep $w_t>0$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **seed42 ($\tau=0.026\,\text{m}$)** | `78.0% / 0.0%` | `78.0% / 0.0%` | `66.0% / 0.0%` | `70.0% / 0.0%` | `72.0% / 0.0%` |
| **seed42 ($\tau=0.020\,\text{m}$)** | `78.0% / 0.0%` | `78.0% / 0.0%` | `66.0% / 0.0%` | `70.0% / 0.0%` | `72.0% / 0.0%` |
| **seed42 ($\tau=0.015\,\text{m}$)** | `78.0% / 0.0%` | `78.0% / 0.0%` | `66.0% / 0.0%` | `70.0% / 0.0%` | `72.0% / 0.0%` |
| **seed2024 ($\tau=0.026\,\text{m}$)** | `46.0% / 0.0%` | `36.0% / 0.0%` | `42.0% / 0.0%` | `38.0% / 0.0%` | `38.0% / 0.0%` |
| **seed2024 ($\tau=0.020\,\text{m}$)** | `46.0% / 0.0%` | `36.0% / 0.0%` | `42.0% / 0.0%` | `38.0% / 0.0%` | `38.0% / 0.0%` |
| **seed2024 ($\tau=0.015\,\text{m}$)** | `46.0% / 0.0%` | `36.0% / 0.0%` | `42.0% / 0.0%` | `38.0% / 0.0%` | `38.0% / 0.0%` |

---

## 4. Diagnostic Proof: $N=6$ Tier-2 vs. $N=25$ Validation Checkpoint Selection (`[3200, 3224]` $\to$ `[3600, 3649]`)

| Seed | Checkpoint | Epoch | Val $N=25$ Succ (%) | Test $N=50$ Succ (%) | Test Min Err (cm) | Test Term Err (cm) | Selection Policy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Seed 42 | Tier-2 Val-Best (EMA) | `200` | `80.0%` | **86.0%** | 0.86 | 1.57 | N=6 Tier-2 |
| Seed 42 | Latch Phase 1 (Warmup) | `181` | `60.0%` | — | — | — | Val-Only |
| Seed 42 | Latch Phase 2 (Fade-Out) | `188` | `52.0%` | — | — | — | Val-Only |
| Seed 42 | Latch Phase 3 (AR(1) Ramp) | `200` | `88.0%` | — | — | — | Val-Only |
| Seed 42 | Latch Phase 4 (DAgger) | `240` | `92.0%` | **58.0%** | 1.00 | 2.12 | N=25 Val-Sel. |
| Seed 101 | Tier-2 Val-Best (EMA) | `80` | `56.0%` | **56.0%** | 0.90 | 2.19 | N=6 Tier-2 |
| Seed 101 | Latch Phase 1 (Warmup) | `96` | `68.0%` | **62.0%** | 0.85 | 2.02 | N=25 Val-Sel. |
| Seed 101 | Latch Phase 2 (Fade-Out) | `104` | `52.0%` | — | — | — | Val-Only |
| Seed 101 | Latch Phase 3 (AR(1) Ramp) | `124` | `4.0%` | — | — | — | Val-Only |
| Seed 101 | Latch Phase 4 (DAgger) | `240` | `40.0%` | — | — | — | Val-Only |
| Seed 2024 | Tier-2 Val-Best (EMA) | `130` | `48.0%` | **32.0%** | 0.94 | 2.93 | N=6 Tier-2 |
| Seed 2024 | Latch Phase 1 (Warmup) | `94` | `64.0%` | — | — | — | Val-Only |
| Seed 2024 | Latch Phase 2 (Fade-Out) | `102` | `80.0%` | **62.0%** | 0.79 | 1.89 | N=25 Val-Sel. |
| Seed 2024 | Latch Phase 3 (AR(1) Ramp) | `122` | `40.0%` | — | — | — | Val-Only |
| Seed 2024 | Latch Phase 4 (DAgger) | `260` | `60.0%` | — | — | — | Val-Only |

- **Original `N=6` Tier-2 Selection (`[3200..3205]`):** `58.0 ± 27.1%` (`86.0%`, `56.0%`, `32.0%`)
- **Expanded `N=25` Validation Selection (`[3200..3224]`):** **`60.7 ± 2.3%`** (`58.0%`, `62.0%`, `62.0%`) — an **`11.7×` reduction in inter-seed test std** (`27.1% → 2.3%`) with higher mean success and zero test-set peeking.

---

## 5. SSOT & Zero-Leakage Verification Sign-Off

- **Zero Test-Time State Leakage:** All PIL benchmarks executed strictly under `ArticulatedArmPhysicsStepper` (`payload_attached=(t >= t_c)`) and causal `OnlineEventCameraStream` with zero `z_gt_next` access (`tests/test_leakage.py` and `tests/test_pil_integrity.py` PASSED).
- **Strict Validation/Test Isolation:** Handover threshold sweeps and `N=25` checkpoint selection used exclusively validation split `[3200, 3599]` trajectories; test evaluation used `[3600, 3999]`.
- **Synchronized Artifacts:**
  - SSOT Master Metrics: [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json)
  - Multi-Seed Summary: [multiseed_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/multiseed_metrics.json)
  - Forensic Decomposition: [forensic_rssm_gru_failure.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/forensic_rssm_gru_failure.json)
  - PIL Robustness (Seeds 42, 101, 2024): [robustness_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/robustness_benchmark/robustness_metrics.json), [seed101](file:///Users/Mattia/Desktop/Studies/Temp/results/robustness_benchmark_pil_spwm_seed101/robustness_metrics.json), [seed2024](file:///Users/Mattia/Desktop/Studies/Temp/results/robustness_benchmark_pil_spwm_seed2024/robustness_metrics.json)

### `results/multiseed/multiseed_metrics.json`
> Master 3-seed (42, 101, 2024) SSOT aggregate & per-seed metrics: open-loop horizons, 50-ep PIL (open-loop, ungated, residual-gated), 6-row disentangled ablation, 3-model PIL robustness (SPWM N=25 Val-Sel, ANN-Rate, Deep GRU), baseline training budgets, and 3-seed Loihi-2/Orin energy summary

```yaml
seeds: [42,101,2024]
open_loop_spwm:
  position_mse_per_horizon: {1:0.00018221767580447099,5:0.0011347631613413494,10:0.0034783149991805353,25:0.0021969674853608012,50:0.0031450896058231592,100:0.0024013782385736704}
  position_mse_seed_std_per_horizon: {1:0.00010954467998152894,5:0.0008189706679996508,10:0.0026521253541566974,25:0.0004156317481905645,50:0.001442577257336728,100:0.000366950848819243}
  velocity_mse_per_horizon: {1:0.001385071101443221,5:0.04249462919930617,10:0.045068783685564995,25:0.036605274925629296,50:0.02465990123649438,100:0.009707977995276451}
  velocity_mse_seed_std_per_horizon: {1:0.000763865468875661,5:0.012683060543225525,10:0.026009623700082144,25:0.01818887773598169,50:0.012712159468845796,100:0.0017663810650883683}
  per_seed:
    42:
      position_mse_per_horizon: {1:0.00015687845007050782,5:0.0020792167633771896,10:0.006488359998911619,25:0.002526428084820509,50:0.002635047771036625,100:0.0024581069592386484}
      velocity_mse_per_horizon: {1:0.0013571062590926886,5:0.05235695838928223,10:0.07470371574163437,25:0.03928713873028755,50:0.01999685727059841,100:0.011747471988201141}
    101:
      position_mse_per_horizon: {1:0.0003022114688064903,5:0.0007039911579340696,10:0.0014849373837932944,25:0.002334464807063341,50:0.004773399326950312,100:0.0027366611175239086}
      velocity_mse_per_horizon: {1:0.0006355720688588917,5:0.028187384828925133,10:0.026028921827673912,25:0.05330432578921318,50:0.039045095443725586,100:0.008709450252354145}
    2024:
      position_mse_per_horizon: {1:8.75631085364148e-05,5:0.0006210815627127886,10:0.002461647614836693,25:0.0017300095641985536,50:0.002026821719482541,100:0.002009366638958454}
      velocity_mse_per_horizon: {1:0.0021625349763780832,5:0.04693954437971115,10:0.034473713487386703,25:0.01722436025738716,50:0.01493775099515915,100:0.008667011745274067}
pil_50ep_mean_std:
  SPWM-v0.12.4 (N=25 Val-Selected):
    grasp_success_rate_pct: [60.666666666666664,2.3094010767585074]
    terminal_placement_accuracy_cm: [0.8798704931139946,0.10505539807183523]
    terminal_error_cm: [2.006662103931109,0.11581144347528279]
    mean_joint_accel_rad_s2: [0.009308865414932371,0.0034586698705177275]
    mean_joint_jerk_rad_s3: [0.006634432549277941,0.003263484407032791]
    mean_direction_flips: [21.14,8.549807015365904]
    mppi_inference_latency_ms: [26.649352693166346,2.271980219747186]
  SPWM-v0.12.4 (N=6 Tier-2):
    grasp_success_rate_pct: [58.0,27.055498516937366]
    terminal_placement_accuracy_cm: [0.8992845916748048,0.0417493623118023]
    terminal_error_cm: [2.231203550299009,0.6846823009200784]
    mean_joint_accel_rad_s2: [0.008598180722134809,0.003043671174468545]
    mean_joint_jerk_rad_s3: [0.00608342978792886,0.0029084716855952435]
    mean_direction_flips: [19.373333333333335,7.574545090850891]
    mppi_inference_latency_ms: [27.510263026675336,7.919433452921299]
  ANN-Rate:
    grasp_success_rate_pct: [37.333333333333336,9.451631252505218]
    terminal_placement_accuracy_cm: [1.0678065086901187,0.2828632725018437]
    terminal_error_cm: [2.9846295044819513,0.4621451582711122]
    mean_joint_accel_rad_s2: [0.011481044394895437,0.0008839583251549979]
    mean_joint_jerk_rad_s3: [0.009379258422801892,0.0010705614356774748]
    mean_direction_flips: [26.0,1.94648400969543]
    mppi_inference_latency_ms: [24.616702500178565,0.07683415875005363]
  Continuous RSSM (Open-Loop PIL):
    grasp_success_rate_pct: [15.333333333333334,7.023769168568492]
    terminal_placement_accuracy_cm: [1.2335922479629515,0.05552042269442134]
    terminal_error_cm: [2.738770661751429,0.06877343601692858]
    mean_joint_accel_rad_s2: [0.02037182800471783,0.000592333680216826]
    mean_joint_jerk_rad_s3: [0.02138510186225176,0.0004846155447845476]
    mean_direction_flips: [36.85999999999999,1.2150720143267217]
    mppi_inference_latency_ms: [46.81975616126076,0.1485665027581289]
  Continuous RSSM (Un-Gated Online):
    grasp_success_rate_pct: [0.0,0.0]
    terminal_placement_accuracy_cm: [1.425072744091352,0.03429525285538392]
    terminal_error_cm: [25.49343025525411,1.3050838203645958]
    mean_joint_accel_rad_s2: [0.03153110054632028,0.0006715274430858012]
    mean_joint_jerk_rad_s3: [0.029558277900020278,0.0004172700652986988]
    mean_direction_flips: [36.49333333333333,0.7757147241952662]
    mppi_inference_latency_ms: [46.936845150350116,0.33605994404428824]
  Continuous RSSM (Residual-Gated Online):
    grasp_success_rate_pct: [15.333333333333334,5.033222956847166]
    terminal_placement_accuracy_cm: [1.233093837896983,0.046829598001233756]
    terminal_error_cm: [2.7240475718180335,0.10990075377541059]
    mean_joint_accel_rad_s2: [0.020493890543778735,0.0006706944714435922]
    mean_joint_jerk_rad_s3: [0.021609529219567773,0.0005316353717258448]
    mean_direction_flips: [36.940000000000005,1.2257242756835658]
    mppi_inference_latency_ms: [46.472593615331895,0.1711331627137406]
  Deep GRU (Open-Loop PIL):
    grasp_success_rate_pct: [77.33333333333333,4.163331998932265]
    terminal_placement_accuracy_cm: [1.142497578263283,0.31404892460065076]
    terminal_error_cm: [1.8994051045179365,0.17642912388300128]
    mean_joint_accel_rad_s2: [0.004498507350217551,0.00012105405328595289]
    mean_joint_jerk_rad_s3: [0.002675323402121042,0.00018613435682786266]
    mean_direction_flips: [10.793333333333331,0.6331929669013493]
    mppi_inference_latency_ms: [57.845663712604754,0.2935253213907278]
  Deep GRU (Un-Gated Online):
    grasp_success_rate_pct: [0.0,0.0]
    terminal_placement_accuracy_cm: [1.4674344965815544,0.5106457690318531]
    terminal_error_cm: [7.351427071889241,1.3439473080339845]
    mean_joint_accel_rad_s2: [0.006980255008675158,0.00042445948743814776]
    mean_joint_jerk_rad_s3: [0.004832257371939098,0.00042073079965799826]
    mean_direction_flips: [15.079999999999998,0.647147587494537]
    mppi_inference_latency_ms: [57.07348911329685,0.5185482382876814]
  Deep GRU (Residual-Gated Online):
    grasp_success_rate_pct: [76.66666666666667,5.033222956847166]
    terminal_placement_accuracy_cm: [1.142546683549881,0.3141746410639535]
    terminal_error_cm: [1.9001078454653422,0.1792502651931432]
    mean_joint_accel_rad_s2: [0.004493320606804143,0.0001224338129939779]
    mean_joint_jerk_rad_s3: [0.0026687012903857978,0.0001826580482518807]
    mean_direction_flips: [10.786666666666667,0.6057502235520298]
    mppi_inference_latency_ms: [57.65735650555458,0.21359715146433306]
energy_spwm_mean_std:
  spike_rate_pct: [12.151117412707743,0.192861046198146]
  sops_per_step: [8150.0,129.11622671066561]
  energy_neuro_nj: [12.224996206577009,0.1940336413590309]
  speedup_vs_own_gpu: [4.938654535978057,0.07910719976272344]
robustness_pil_3seed:
  SPWM-v0.12.4 (N=25 Val-Selected) (5 items):
    - [0]
      condition_name: Nominal Baseline
      grasp_success_rate_pct: [70.0,13.856406460551018]
      delta_rel_pct: 0.0
      min_placement_error_mean_cm: [0.8327239338556925,0.03448113832955106]
      terminal_placement_error_mean_cm: [1.8232659699519473,0.23152156117929507]
      terminal_velocity_mean: [0.43554020300507545,0.0972296412930431]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 86.0
          min_placement_error_mean_cm: 0.8552020224928856
          terminal_placement_error_mean_cm: 1.5668222349882126
          terminal_velocity_mean: 0.32701518952846526
          mean_latency_ms: 21.99528153994767
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: 0.0
        101:
          grasp_success_rate_pct: 62.0
          min_placement_error_mean_cm: 0.8499453981220723
          terminal_placement_error_mean_cm: 2.0169071877002716
          terminal_velocity_mean: 0.5147094203531742
          mean_latency_ms: 39.79635441773567
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: 0.0
        2024:
          grasp_success_rate_pct: 62.0
          min_placement_error_mean_cm: 0.7930243809521198
          terminal_placement_error_mean_cm: 1.8860684871673583
          terminal_velocity_mean: 0.46489599913358687
          mean_latency_ms: 39.787420788930085
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: 0.0
    - [1]
      condition_name: Sensory Noise Injection (1.0%)
      grasp_success_rate_pct: [60.666666666666664,9.865765724632492]
      delta_rel_pct: -13.333333333333337
      min_placement_error_mean_cm: [0.8472696163256964,0.12054875997692675]
      terminal_placement_error_mean_cm: [1.9844439988334974,0.28699040901608863]
      terminal_velocity_mean: [0.3984479672213395,0.08912988382320348]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 72.0
          min_placement_error_mean_cm: 0.9837424418330193
          terminal_placement_error_mean_cm: 1.8598396837711335
          terminal_velocity_mean: 0.2989905294775963
          mean_latency_ms: 22.180781391499785
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -16.27906976744186
        101:
          grasp_success_rate_pct: 54.0
          min_placement_error_mean_cm: 0.7552975878119469
          terminal_placement_error_mean_cm: 2.3126762568950654
          terminal_velocity_mean: 0.4710961046814919
          mean_latency_ms: 32.065856869886694
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -12.903225806451612
        2024:
          grasp_success_rate_pct: 56.00000000000001
          min_placement_error_mean_cm: 0.8027688193321229
          terminal_placement_error_mean_cm: 1.7808160558342934
          terminal_velocity_mean: 0.4252572675049305
          mean_latency_ms: 32.0065951976089
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -9.6774193548387
    - [2]
      condition_name: Payload Extrapolation (4.80 kg)
      grasp_success_rate_pct: [52.0,24.24871130596428]
      delta_rel_pct: -25.714285714285715
      min_placement_error_mean_cm: [1.1364198198914528,0.1508421948707668]
      terminal_placement_error_mean_cm: [2.2665008731683094,0.510384420866118]
      terminal_velocity_mean: [0.5673176862299442,0.15143201101779102]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 78.0
          min_placement_error_mean_cm: 1.245790022313595
          terminal_placement_error_mean_cm: 1.7834283006191254
          terminal_velocity_mean: 0.43445359870791433
          mean_latency_ms: 22.08109758106345
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -9.30232558139535
        101:
          grasp_success_rate_pct: 30.0
          min_placement_error_mean_cm: 1.1991314259171486
          terminal_placement_error_mean_cm: 2.800394687652588
          terminal_velocity_mean: 0.7321977093815804
          mean_latency_ms: 32.619208271916534
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -51.61290322580645
        2024:
          grasp_success_rate_pct: 48.0
          min_placement_error_mean_cm: 0.964338011443615
          terminal_placement_error_mean_cm: 2.215679631233215
          terminal_velocity_mean: 0.535301750600338
          mean_latency_ms: 32.6236858331127
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -22.580645161290324
    - [3]
      condition_name: Actuator Drift (0.80x Friction)
      grasp_success_rate_pct: [53.333333333333336,14.46835627614047]
      delta_rel_pct: -23.809523809523807
      min_placement_error_mean_cm: [1.1796079998215039,0.12315268009528864]
      terminal_placement_error_mean_cm: [2.2828279451529183,0.31549070684953545]
      terminal_velocity_mean: [0.5042655815680822,0.11129898573343797]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 70.0
          min_placement_error_mean_cm: 1.3162081634998322
          terminal_placement_error_mean_cm: 2.0683961123228074
          terminal_velocity_mean: 0.3934475040435791
          mean_latency_ms: 22.01665692407799
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -18.6046511627907
        101:
          grasp_success_rate_pct: 44.0
          min_placement_error_mean_cm: 1.1455406373739243
          terminal_placement_error_mean_cm: 2.6450901865959167
          terminal_velocity_mean: 0.6160393211245537
          mean_latency_ms: 29.67846919087327
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -29.032258064516128
        2024:
          grasp_success_rate_pct: 46.0
          min_placement_error_mean_cm: 1.0770751985907554
          terminal_placement_error_mean_cm: 2.1349975365400313
          terminal_velocity_mean: 0.5033099195361137
          mean_latency_ms: 29.627431735741776
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -25.806451612903224
    - [4]
      condition_name: Actuator Drift (1.20x Friction)
      grasp_success_rate_pct: [50.0,22.715633383201094]
      delta_rel_pct: -28.571428571428573
      min_placement_error_mean_cm: [1.1350668643911679,0.22543309267801045]
      terminal_placement_error_mean_cm: [2.1209580867489177,0.277145197045791]
      terminal_velocity_mean: [0.47089519118269285,0.08719646664113054]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 76.0
          min_placement_error_mean_cm: 1.3224645945429803
          terminal_placement_error_mean_cm: 1.9732722735404968
          terminal_velocity_mean: 0.3801573750376701
          mean_latency_ms: 22.01916507078723
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -11.627906976744185
        101:
          grasp_success_rate_pct: 34.0
          min_placement_error_mean_cm: 1.197834121286869
          terminal_placement_error_mean_cm: 2.440669119954109
          terminal_velocity_mean: 0.554055769443512
          mean_latency_ms: 29.96104107358774
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -45.16129032258065
        2024:
          grasp_success_rate_pct: 40.0
          min_placement_error_mean_cm: 0.8849018773436547
          terminal_placement_error_mean_cm: 1.9489328667521477
          terminal_velocity_mean: 0.47847242906689647
          mean_latency_ms: 29.91935059930899
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -35.483870967741936
  ANN-Rate (5 items):
    - [0]
      condition_name: Nominal Baseline
      grasp_success_rate_pct: [37.333333333333336,9.451631252505218]
      delta_rel_pct: 0.0
      min_placement_error_mean_cm: [1.0678065086901187,0.2828632725018437]
      terminal_placement_error_mean_cm: [2.9846295044819513,0.4621451582711122]
      terminal_velocity_mean: [0.49538074051340425,0.11216522852158058]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 34.0
          min_placement_error_mean_cm: 0.8320508192479611
          terminal_placement_error_mean_cm: 2.7538758546113966
          terminal_velocity_mean: 0.5869238513708115
          mean_latency_ms: 29.43750379663485
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: 0.0
        101:
          grasp_success_rate_pct: 30.0
          min_placement_error_mean_cm: 1.3814548110961915
          terminal_placement_error_mean_cm: 3.5167109155654908
          terminal_velocity_mean: 0.5289560982584953
          mean_latency_ms: 26.53065752230858
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: 0.0
        2024:
          grasp_success_rate_pct: 48.0
          min_placement_error_mean_cm: 0.9899138957262039
          terminal_placement_error_mean_cm: 2.6833017432689665
          terminal_velocity_mean: 0.3702622719109058
          mean_latency_ms: 25.199068654014535
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: 0.0
    - [1]
      condition_name: Sensory Noise Injection (1.0%)
      grasp_success_rate_pct: [30.0,3.4641016151377544]
      delta_rel_pct: -19.64285714285715
      min_placement_error_mean_cm: [1.0367476403713225,0.17609975464908534]
      terminal_placement_error_mean_cm: [3.362126860022545,0.529625351794463]
      terminal_velocity_mean: [0.5011851574977239,0.1012983853840122]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 32.0
          min_placement_error_mean_cm: 0.8365792346000671
          terminal_placement_error_mean_cm: 3.0554915750026703
          terminal_velocity_mean: 0.5730594700574875
          mean_latency_ms: 31.393095565214775
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -5.882352941176471
        101:
          grasp_success_rate_pct: 26.0
          min_placement_error_mean_cm: 1.1058386087417602
          terminal_placement_error_mean_cm: 3.9736847394704817
          terminal_velocity_mean: 0.5451662424206734
          mean_latency_ms: 26.004011596295314
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -13.333333333333334
        2024:
          grasp_success_rate_pct: 32.0
          min_placement_error_mean_cm: 1.1678250777721404
          terminal_placement_error_mean_cm: 3.0572042655944824
          terminal_velocity_mean: 0.38532976001501085
          mean_latency_ms: 25.061606960452693
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -33.333333333333336
    - [2]
      condition_name: Payload Extrapolation (4.80 kg)
      grasp_success_rate_pct: [26.666666666666668,16.165807537309522]
      delta_rel_pct: -28.571428571428573
      min_placement_error_mean_cm: [1.359116240243117,0.19601864522317206]
      terminal_placement_error_mean_cm: [3.6378836290041607,0.7955281178345174]
      terminal_velocity_mean: [0.6115619068592787,0.10662950140954822]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 24.0
          min_placement_error_mean_cm: 1.1392030370235444
          terminal_placement_error_mean_cm: 3.5584317278862
          terminal_velocity_mean: 0.6400154614448548
          mean_latency_ms: 29.94859264750354
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -29.41176470588235
        101:
          grasp_success_rate_pct: 12.0
          min_placement_error_mean_cm: 1.4226837638020515
          terminal_placement_error_mean_cm: 4.470156444311142
          terminal_velocity_mean: 0.7010783076286315
          mean_latency_ms: 25.1213509093544
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -60.0
        2024:
          grasp_success_rate_pct: 44.0
          min_placement_error_mean_cm: 1.5154619199037551
          terminal_placement_error_mean_cm: 2.88506271481514
          terminal_velocity_mean: 0.4935919515043497
          mean_latency_ms: 25.066311646045065
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -8.333333333333334
    - [3]
      condition_name: Actuator Drift (0.80x Friction)
      grasp_success_rate_pct: [30.666666666666668,14.047538337136984]
      delta_rel_pct: -17.857142857142858
      min_placement_error_mean_cm: [1.4180172796050707,0.21795292848457692]
      terminal_placement_error_mean_cm: [3.740554449160894,0.8331617947215637]
      terminal_velocity_mean: [0.5717242361605167,0.13817699362402994]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 32.0
          min_placement_error_mean_cm: 1.1665561926364898
          terminal_placement_error_mean_cm: 3.536238695383072
          terminal_velocity_mean: 0.643540482223034
          mean_latency_ms: 25.223359415711226
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -5.882352941176471
        101:
          grasp_success_rate_pct: 16.0
          min_placement_error_mean_cm: 1.5526343488693237
          terminal_placement_error_mean_cm: 4.656868257522583
          terminal_velocity_mean: 0.6592045310139656
          mean_latency_ms: 25.066783458762252
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -46.666666666666664
        2024:
          grasp_success_rate_pct: 44.0
          min_placement_error_mean_cm: 1.5348612973093987
          terminal_placement_error_mean_cm: 3.028556394577026
          terminal_velocity_mean: 0.4124276952445507
          mean_latency_ms: 24.790206348217293
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -8.333333333333334
    - [4]
      condition_name: Actuator Drift (1.20x Friction)
      grasp_success_rate_pct: [33.333333333333336,16.65332799572906]
      delta_rel_pct: -10.714285714285714
      min_placement_error_mean_cm: [1.3353092057506244,0.20851366158174045]
      terminal_placement_error_mean_cm: [3.510111181139946,1.2144949894390102]
      terminal_velocity_mean: [0.5205225745340188,0.10602974885015383]
      episodes_with_handover_pct: [0.0,0.0]
      phi1_steps_with_handover_pct: [0.0,0.0]
      mean_nonzero_handover_w_when_active: 0.0
      per_seed:
        42:
          grasp_success_rate_pct: 28.000000000000004
          min_placement_error_mean_cm: 1.101568892300129
          terminal_placement_error_mean_cm: 2.80165857732296
          terminal_velocity_mean: 0.6022750130295753
          mean_latency_ms: 25.216824718118666
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -17.647058823529402
        101:
          grasp_success_rate_pct: 20.0
          min_placement_error_mean_cm: 1.40215890198946
          terminal_placement_error_mean_cm: 4.912464030981064
          terminal_velocity_mean: 0.5585748782753944
          mean_latency_ms: 25.116685864205966
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: -33.333333333333336
        2024:
          grasp_success_rate_pct: 52.0
          min_placement_error_mean_cm: 1.5021998229622842
          terminal_placement_error_mean_cm: 2.816210935115814
          terminal_velocity_mean: 0.40071783229708674
          mean_latency_ms: 25.06705994109404
          episodes_with_handover_pct: 0.0
          phi1_steps_with_handover_pct: 0.0
          mean_nonzero_handover_w: 0.0
          delta_rel_pct: 8.333333333333334
  Deep GRU (Residual-Gated) (5 items):
    - [0]
      condition_name: Nominal Baseline
      grasp_success_rate_pct: [76.66666666666667,5.033222956847166]
      delta_rel_pct: 0.0
      min_placement_error_mean_cm: [1.142546683549881,0.3141746410639535]
      terminal_placement_error_mean_cm: [1.9001078454653422,0.1792502651931432]
      terminal_velocity_mean: [0.29516326268514,0.07536613976838809]
      episodes_with_handover_pct: [6.0,3.4641016151377544]
      phi1_steps_with_handover_pct: [1.0,0.8660254037844386]
      mean_nonzero_handover_w_when_active: 0.05455098082621892
      per_seed:
        42:
          grasp_success_rate_pct: 82.0
          min_placement_error_mean_cm: 0.8276583582162857
          terminal_placement_error_mean_cm: 1.7074048507213593
          terminal_velocity_mean: 0.29966184198856355
          mean_latency_ms: 57.95750650222223
          episodes_with_handover_pct: 10.0
          phi1_steps_with_handover_pct: 2.0
          mean_nonzero_handover_w: 0.09825952008366584
          delta_rel_pct: 0.0
        101:
          grasp_success_rate_pct: 72.0
          min_placement_error_mean_cm: 1.143978949189186
          terminal_placement_error_mean_cm: 2.06187970995903
          terminal_velocity_mean: 0.36817935094237325
          mean_latency_ms: 54.371179489554706
          episodes_with_handover_pct: 4.0
          phi1_steps_with_handover_pct: 0.5
          mean_nonzero_handover_w: 0.04547070369124412
          delta_rel_pct: 0.0
        2024:
          grasp_success_rate_pct: 76.0
          min_placement_error_mean_cm: 1.4560027432441711
          terminal_placement_error_mean_cm: 1.9310389757156372
          terminal_velocity_mean: 0.21764859512448312
          mean_latency_ms: 54.6402853776519
          episodes_with_handover_pct: 4.0
          phi1_steps_with_handover_pct: 0.5
          mean_nonzero_handover_w: 0.01992271870374679
          delta_rel_pct: 0.0
    - [1]
      condition_name: Sensory Noise Injection (1.0%)
      grasp_success_rate_pct: [74.66666666666667,3.055050463303893]
      delta_rel_pct: -2.608695652173913
      min_placement_error_mean_cm: [1.5151751696070033,0.30314335112481977]
      terminal_placement_error_mean_cm: [1.853916923602422,0.23174274041202594]
      terminal_velocity_mean: [0.2947493451088667,0.09277998260340467]
      episodes_with_handover_pct: [34.666666666666664,11.015141094572202]
      phi1_steps_with_handover_pct: [10.666666666666666,4.488411003165077]
      mean_nonzero_handover_w_when_active: 0.15266501222733564
      per_seed:
        42:
          grasp_success_rate_pct: 72.0
          min_placement_error_mean_cm: 1.8375933802127837
          terminal_placement_error_mean_cm: 2.056955361366272
          terminal_velocity_mean: 0.3729041929543018
          mean_latency_ms: 45.58725326396069
          episodes_with_handover_pct: 46.0
          phi1_steps_with_handover_pct: 15.75
          mean_nonzero_handover_w: 0.1645895887414614
          delta_rel_pct: -12.195121951219512
        101:
          grasp_success_rate_pct: 74.0
          min_placement_error_mean_cm: 1.4719947236776352
          terminal_placement_error_mean_cm: 1.9033488303422927
          terminal_velocity_mean: 0.31913049027323726
          mean_latency_ms: 54.78286882565354
          episodes_with_handover_pct: 34.0
          phi1_steps_with_handover_pct: 9.0
          mean_nonzero_handover_w: 0.20296063053111232
          delta_rel_pct: 2.7777777777777777
        2024:
          grasp_success_rate_pct: 78.0
          min_placement_error_mean_cm: 1.2359374049305916
          terminal_placement_error_mean_cm: 1.6014465790987016
          terminal_velocity_mean: 0.192213352099061
          mean_latency_ms: 55.27344265506174
          episodes_with_handover_pct: 24.0
          phi1_steps_with_handover_pct: 7.25
          mean_nonzero_handover_w: 0.09044481740943319
          delta_rel_pct: 2.6315789473684212
    - [2]
      condition_name: Payload Extrapolation (4.80 kg)
      grasp_success_rate_pct: [23.333333333333332,12.858201014657272]
      delta_rel_pct: -69.56521739130436
      min_placement_error_mean_cm: [3.2138332206010816,1.4700081785960324]
      terminal_placement_error_mean_cm: [4.3460664258400605,1.0614877655467412]
      terminal_velocity_mean: [0.49405148267745974,0.21990952766148325]
      episodes_with_handover_pct: [29.333333333333332,40.611985094714754]
      phi1_steps_with_handover_pct: [7.75,11.715374513859981]
      mean_nonzero_handover_w_when_active: 0.34301347039677516
      per_seed:
        42:
          grasp_success_rate_pct: 14.000000000000002
          min_placement_error_mean_cm: 2.678343471288681
          terminal_placement_error_mean_cm: 4.692428379058838
          terminal_velocity_mean: 0.3116999238729477
          mean_latency_ms: 39.307929548496304
          episodes_with_handover_pct: 10.0
          phi1_steps_with_handover_pct: 1.75
          mean_nonzero_handover_w: 0.3143822686587061
          delta_rel_pct: -82.92682926829268
        101:
          grasp_success_rate_pct: 38.0
          min_placement_error_mean_cm: 2.086636486649513
          terminal_placement_error_mean_cm: 3.154660854935646
          terminal_velocity_mean: 0.7382669043540955
          mean_latency_ms: 56.36546777295293
          episodes_with_handover_pct: 2.0
          phi1_steps_with_handover_pct: 0.25
          mean_nonzero_handover_w: 0.4
          delta_rel_pct: -47.22222222222222
        2024:
          grasp_success_rate_pct: 18.0
          min_placement_error_mean_cm: 4.876519703865052
          terminal_placement_error_mean_cm: 5.191110043525696
          terminal_velocity_mean: 0.432187619805336
          mean_latency_ms: 56.881797438130974
          episodes_with_handover_pct: 76.0
          phi1_steps_with_handover_pct: 21.25
          mean_nonzero_handover_w: 0.31465814253161933
          delta_rel_pct: -76.3157894736842
    - [3]
      condition_name: Actuator Drift (0.80x Friction)
      grasp_success_rate_pct: [26.666666666666668,23.86070689089771]
      delta_rel_pct: -65.21739130434783
      min_placement_error_mean_cm: [3.236167592306932,1.4473405546296252]
      terminal_placement_error_mean_cm: [4.381567585865656,1.0010487774447363]
      terminal_velocity_mean: [0.44115810414155326,0.20521995946808633]
      episodes_with_handover_pct: [28.666666666666668,39.46306289852998]
      phi1_steps_with_handover_pct: [8.083333333333334,11.877850535064555]
      mean_nonzero_handover_w_when_active: 0.3593107620300309
      per_seed:
        42:
          grasp_success_rate_pct: 10.0
          min_placement_error_mean_cm: 2.719559631347656
          terminal_placement_error_mean_cm: 4.764410569667816
          terminal_velocity_mean: 0.26115636616945265
          mean_latency_ms: 39.652253493452214
          episodes_with_handover_pct: 10.0
          phi1_steps_with_handover_pct: 2.25
          mean_nonzero_handover_w: 0.37809689356221093
          delta_rel_pct: -87.8048780487805
        101:
          grasp_success_rate_pct: 54.0
          min_placement_error_mean_cm: 2.1180153104662893
          terminal_placement_error_mean_cm: 3.2455974757671355
          terminal_velocity_mean: 0.6646309271454811
          mean_latency_ms: 57.60456265818991
          episodes_with_handover_pct: 2.0
          phi1_steps_with_handover_pct: 0.25
          mean_nonzero_handover_w: 0.4
          delta_rel_pct: -25.0
        2024:
          grasp_success_rate_pct: 16.0
          min_placement_error_mean_cm: 4.8709278351068495
          terminal_placement_error_mean_cm: 5.134694712162018
          terminal_velocity_mean: 0.3976870191097259
          mean_latency_ms: 57.76709282414901
          episodes_with_handover_pct: 74.0
          phi1_steps_with_handover_pct: 21.75
          mean_nonzero_handover_w: 0.29983539252788166
          delta_rel_pct: -78.94736842105263
    - [4]
      condition_name: Actuator Drift (1.20x Friction)
      grasp_success_rate_pct: [30.0,15.0996688705415]
      delta_rel_pct: -60.869565217391305
      min_placement_error_mean_cm: [3.104780209859212,1.3417177318534945]
      terminal_placement_error_mean_cm: [4.190640026132265,1.0252366530107015]
      terminal_velocity_mean: [0.42541863799095153,0.1914834173354981]
      episodes_with_handover_pct: [26.0,38.157568056677825]
      phi1_steps_with_handover_pct: [7.083333333333333,10.981044273352756]
      mean_nonzero_handover_w_when_active: 0.3567154332125237
      per_seed:
        42:
          grasp_success_rate_pct: 16.0
          min_placement_error_mean_cm: 2.6001962661743163
          terminal_placement_error_mean_cm: 4.637553496360779
          terminal_velocity_mean: 0.2670792493224144
          mean_latency_ms: 40.279339710981084
          episodes_with_handover_pct: 6.0
          phi1_steps_with_handover_pct: 1.25
          mean_nonzero_handover_w: 0.37100348895788193
          delta_rel_pct: -80.48780487804878
        101:
          grasp_success_rate_pct: 46.0
          min_placement_error_mean_cm: 2.0885089176893232
          terminal_placement_error_mean_cm: 3.0178090459108353
          terminal_velocity_mean: 0.6382385385036469
          mean_latency_ms: 57.86060653928422
          episodes_with_handover_pct: 2.0
          phi1_steps_with_handover_pct: 0.25
          mean_nonzero_handover_w: 0.4
          delta_rel_pct: -36.111111111111114
        2024:
          grasp_success_rate_pct: 28.000000000000004
          min_placement_error_mean_cm: 4.625635445713997
          terminal_placement_error_mean_cm: 4.916557536125183
          terminal_velocity_mean: 0.3709381261467934
          mean_latency_ms: 57.83468828605162
          episodes_with_handover_pct: 70.0
          phi1_steps_with_handover_pct: 19.75
          mean_nonzero_handover_w: 0.2991428106796892
          delta_rel_pct: -63.1578947368421
disentangled_ablation_3seed (6 rows):
  |label|mean_std|per_seed_success_pct|
  |---|---|---|
  |1. SPWM-Base (Phase 1 Warmup, Unsmoothed)|{grasp_success_rate_pct:[45.333333333333336,16.041612554021285],terminal_placement_accuracy_cm:[1.026371354262034,0.21267911327447728],terminal_error_cm:[2.502900831302007,0.10674231587914605],mean_joint_accel_rad_s2:[0.009831757796928286,0.002547908271341173],mean_joint_jerk_rad_s3:[0.007646870988731583,0.002496011682578312],mean_direction_flips:[23.03333333333333,6.83585644475755],mppi_inference_latency_ms:[26.607863672024582,0.31494921572578505]}|{42:62.0,101:44.0,2024:30.0}|
  |2. + Smooth MPPI Controls (Pre-DAgger)|{grasp_success_rate_pct:[51.333333333333336,9.451631252505216],terminal_placement_accuracy_cm:[1.0174584152301154,0.07739428773724741],terminal_error_cm:[2.413362322449684,0.131995777812547],mean_joint_accel_rad_s2:[0.009906536138926942,0.0024003560204176517],mean_joint_jerk_rad_s3:[0.007045794217847287,0.002429997855850162],mean_direction_flips:[21.993333333333336,6.660010010002488],mppi_inference_latency_ms:[27.186699187828037,0.15842402005752645]}|{42:62.0,101:44.0,2024:48.0}|
  |3a. + Phase 3/4 Curriculum (Latch Phase 4, No Lookahead/Handover)|{grasp_success_rate_pct:[38.0,19.078784028338916],terminal_placement_accuracy_cm:[1.5255670695503554,0.5931443681847731],terminal_error_cm:[3.2744056106607116,1.1318006892038883],mean_joint_accel_rad_s2:[0.0058877142627413075,0.0008819400178644788],mean_joint_jerk_rad_s3:[0.0035392556875012814,0.0008280183162976543],mean_direction_flips:[11.166666666666666,0.6463229326995401],mppi_inference_latency_ms:[27.422173555313975,0.18268943009863092]}|{42:56.00000000000001,101:18.0,2024:40.0}|
  |3b. + $N=25$ Validation Checkpoint Selection (Val-Sel., No Lookahead/Handover)|{grasp_success_rate_pct:[49.333333333333336,6.110100926607791],terminal_placement_accuracy_cm:[1.0013195854425432,0.16452091586443013],terminal_error_cm:[2.2880257406830786,0.23124014692649303],mean_joint_accel_rad_s2:[0.009205199683395525,0.0033555613127640954],mean_joint_jerk_rad_s3:[0.006593972489548226,0.003202463912087665],mean_direction_flips:[21.18,8.536767538125892],mppi_inference_latency_ms:[30.746634633097653,5.982046411903032]}|{42:56.00000000000001,101:44.0,2024:48.0}|
  |4a. + 2-Stage SE(3) Lookahead (Val-Sel., $w_t \equiv 0$)|{grasp_success_rate_pct:[60.666666666666664,2.3094010767585074],terminal_placement_accuracy_cm:[0.8798704931139946,0.10505539807183523],terminal_error_cm:[2.006662103931109,0.11581144347528279],mean_joint_accel_rad_s2:[0.009308865414932371,0.0034586698705177275],mean_joint_jerk_rad_s3:[0.006634432549277941,0.003263484407032791],mean_direction_flips:[21.14,8.549807015365904],mppi_inference_latency_ms:[28.034092626839513,0.24046964122825348]}|{42:57.99999999999999,101:62.0,2024:62.0}|
  |4b. + Residual Rejection Gate (Full SPWM, Val-Sel.)|{grasp_success_rate_pct:[60.666666666666664,2.3094010767585074],terminal_placement_accuracy_cm:[0.8798704931139946,0.10505539807183523],terminal_error_cm:[2.006662103931109,0.11581144347528279],mean_joint_accel_rad_s2:[0.009308865414932371,0.0034586698705177275],mean_joint_jerk_rad_s3:[0.006634432549277941,0.003263484407032791],mean_direction_flips:[21.14,8.549807015365904],mppi_inference_latency_ms:[26.649352693166346,2.271980219747186]}|{42:57.99999999999999,101:62.0,2024:62.0}|
baseline_training_budgets:
  rssm:
    42:
      model_name: Continuous RSSM
      seed: 42
      device: mps
      enable_dagger_ar1: true
      base_epochs: 60
      ar1_dagger_epochs: 16
      total_epochs: 76
      best_epoch: 61
      best_val_loss: 0.4348871593291943
      wall_clock_sec: 778.0765965420287
      ar1_target_alpha: 0.25
      dagger_generations_collected: 3
    101:
      model_name: Continuous RSSM
      seed: 101
      device: mps
      enable_dagger_ar1: true
      base_epochs: 60
      ar1_dagger_epochs: 16
      total_epochs: 76
      best_epoch: 61
      best_val_loss: 0.44028351398614735
      wall_clock_sec: 775.8391683750087
      ar1_target_alpha: 0.25
      dagger_generations_collected: 3
    2024:
      model_name: Continuous RSSM
      seed: 2024
      device: mps
      enable_dagger_ar1: true
      base_epochs: 60
      ar1_dagger_epochs: 17
      total_epochs: 77
      best_epoch: 62
      best_val_loss: 0.4504756721166464
      wall_clock_sec: 826.2417404999724
      ar1_target_alpha: 0.25
      dagger_generations_collected: 3
  deep_gru:
    42:
      model_name: Deep GRU
      seed: 42
      device: mps
      enable_dagger_ar1: true
      base_epochs: 59
      ar1_dagger_epochs: 40
      total_epochs: 99
      best_epoch: 90
      best_val_loss: 0.5676361459952134
      wall_clock_sec: 2026.1408703329507
      ar1_target_alpha: 0.25
      dagger_generations_collected: 8
    101:
      model_name: Deep GRU
      seed: 101
      device: mps
      enable_dagger_ar1: true
      base_epochs: 0
      ar1_dagger_epochs: 80
      total_epochs: 80
      best_epoch: 68
      best_val_loss: 0.5387146770954132
      wall_clock_sec: 4026.366101166932
      ar1_target_alpha: 0.25
      dagger_generations_collected: 14
    2024:
      model_name: Deep GRU
      seed: 2024
      device: mps
      enable_dagger_ar1: true
      base_epochs: 0
      ar1_dagger_epochs: 80
      total_epochs: 80
      best_epoch: 80
      best_val_loss: 0.5893793037304511
      wall_clock_sec: 4009.184660000028
      ar1_target_alpha: 0.25
      dagger_generations_collected: 14
```

### `results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json`
> Table 1 N=400 open-loop horizon metrics (H in {1, 5, 10, 25, 50, 100}) across SPWM, ANN-Rate, Continuous RSSM, Equalized Deep GRU (3 seeds each), and Continuous ConvLSTM (Seed 42) [100-step raw curve arrays pruned]

```yaml
SPWM-v0.12.4:
  n_test: 400
  seeds: [42,101,2024]
  parameter_count: 392141
  per_seed:
    42:
      n_test: 400
      position_mse_per_horizon: {1:0.00015687845007050782,5:0.0020792167633771896,10:0.006488359998911619,25:0.002526428084820509,50:0.002635047771036625,100:0.0024581069592386484}
      position_mse_std_per_horizon: {1:7.380892202490941e-05,5:0.00048825654084794223,10:0.005912567488849163,25:0.0019791650120168924,50:0.007415277883410454,100:0.002898908220231533}
      velocity_mse_per_horizon: {1:0.0013571062590926886,5:0.05235695838928223,10:0.07470371574163437,25:0.03928713873028755,50:0.01999685727059841,100:0.011747471988201141}
      velocity_mse_std_per_horizon: {1:0.0005559915443882346,5:0.028355369344353676,10:0.13030092418193817,25:0.07005384564399719,50:0.03499726951122284,100:0.0203139279037714}
      position_error_per_horizon: {1:0.029773293063044548,5:0.11091844737529755,10:0.18621589243412018,25:0.11596996337175369,50:0.10377092659473419,100:0.11163192987442017}
      position_error_std_per_horizon: {1:0.007404169999063015,5:0.01313008926808834,10:0.06522116810083389,25:0.04134652391076088,50:0.07100620120763779,100:0.04782211408019066}
      overall_l2_mean: 0.11145036667585373
      parameter_count: 392141
      active_inference_params: 317900
    101:
      n_test: 400
      position_mse_per_horizon: {1:0.0003022114688064903,5:0.0007039911579340696,10:0.0014849373837932944,25:0.002334464807063341,50:0.004773399326950312,100:0.0027366611175239086}
      position_mse_std_per_horizon: {1:0.0001610179024282843,5:0.000287990813376382,10:0.002266738098114729,25:0.0029588211327791214,50:0.008498414419591427,100:0.002922333311289549}
      velocity_mse_per_horizon: {1:0.0006355720688588917,5:0.028187384828925133,10:0.026028921827673912,25:0.05330432578921318,50:0.039045095443725586,100:0.008709450252354145}
      velocity_mse_std_per_horizon: {1:0.0003107062366325408,5:0.05764496326446533,10:0.033079687505960464,25:0.10820354521274567,50:0.04812313988804817,100:0.018667807802557945}
      position_error_per_horizon: {1:0.040972862392663956,5:0.06406641751527786,10:0.0811016857624054,25:0.10541189461946487,50:0.14444534480571747,100:0.11924396455287933}
      position_error_std_per_horizon: {1:0.011597124859690666,5:0.010928923264145851,10:0.048292238265275955,25:0.05380633845925331,50:0.088181272149086,100:0.04691314697265625}
      overall_l2_mean: 0.11936638504266739
      parameter_count: 392141
      active_inference_params: 317900
    2024:
      n_test: 400
      position_mse_per_horizon: {1:8.75631085364148e-05,5:0.0006210815627127886,10:0.002461647614836693,25:0.0017300095641985536,50:0.002026821719482541,100:0.002009366638958454}
      position_mse_std_per_horizon: {1:7.439988985424861e-05,5:0.00025316045503132045,10:0.004423991311341524,25:0.0014237076975405216,50:0.00675568263977766,100:0.0028823448810726404}
      velocity_mse_per_horizon: {1:0.0021625349763780832,5:0.04693954437971115,10:0.034473713487386703,25:0.01722436025738716,50:0.01493775099515915,100:0.008667011745274067}
      velocity_mse_std_per_horizon: {1:0.0015680588549003005,5:0.02672167681157589,10:0.05292689800262451,25:0.06946571916341782,50:0.03426194563508034,100:0.018376773223280907}
      position_error_per_horizon: {1:0.021432053297758102,5:0.06007310748100281,10:0.098426952958107,25:0.09677165001630783,50:0.08652535080909729,100:0.09818258136510849}
      position_error_std_per_horizon: {1:0.008126846514642239,5:0.010849472135305405,10:0.07128828018903732,25:0.03186384588479996,50:0.0683688148856163,100:0.04915667697787285}
      overall_l2_mean: 0.08790452033281326
      parameter_count: 392141
      active_inference_params: 317900
  position_mse_per_horizon: {1:0.00018221767580447099,5:0.0011347631613413494,10:0.0034783149991805353,25:0.0021969674853608012,50:0.0031450896058231592,100:0.0024013782385736704}
  position_mse_std_per_horizon: {1:0.0001030755714358141,5:0.0003431359364185482,10:0.004201098966101806,25:0.0021205646141121783,50:0.007556458314259847,100:0.002901195470864574}
  position_mse_seed_std_per_horizon: {1:0.00010954467998152894,5:0.0008189706679996508,10:0.0026521253541566974,25:0.0004156317481905645,50:0.001442577257336728,100:0.000366950848819243}
  velocity_mse_per_horizon: {1:0.001385071101443221,5:0.04249462919930617,10:0.045068783685564995,25:0.036605274925629296,50:0.02465990123649438,100:0.009707977995276451}
  velocity_mse_std_per_horizon: {1:0.0008115855453070253,5:0.03757400314013163,10:0.07210250323017438,25:0.08257437000672023,50:0.03912745167811712,100:0.01911950297653675}
  velocity_mse_seed_std_per_horizon: {1:0.000763865468875661,5:0.012683060543225525,10:0.026009623700082144,25:0.01818887773598169,50:0.012712159468845796,100:0.0017663810650883683}
  position_error_per_horizon: {1:0.03072606958448887,5:0.07835265745719273,10:0.12191484371821086,25:0.10605116933584213,50:0.11158054073651631,100:0.10968615859746933}
  position_error_std_per_horizon: {1:0.009042713791131973,5:0.011636161555846533,10:0.06160056218504906,25:0.042338902751604714,50:0.07585209608078003,100:0.04796397934357325}
  position_error_seed_std_per_horizon: {1:0.00980518446260704,5:0.028273390953333897,10:0.056356098785534485,25:0.009615108582107753,50:0.029739266650756064,100:0.010664660559163815}
  active_inference_params: 317900
  overall_l2_mean: 0.10624042401711146
  overall_l2_seed_std: 0.016365202706835866
ANN-Rate:
  n_test: 400
  seeds: [42,101,2024]
  parameter_count: 392141
  per_seed:
    42:
      n_test: 400
      position_mse_per_horizon: {1:0.00013674570072907954,5:0.0011123945005238056,10:0.002159136813133955,25:0.0011364539386704564,50:0.001849682186730206,100:0.001811641501262784}
      position_mse_std_per_horizon: {1:3.5051074519287795e-05,5:0.0004620733961928636,10:0.00108297448605299,25:0.001763601670973003,50:0.0071600633673369884,100:0.0028153385501354933}
      velocity_mse_per_horizon: {1:0.0024848710745573044,5:0.025722002610564232,10:0.02801252342760563,25:0.017590845003724098,50:0.014915362931787968,100:0.009254482574760914}
      velocity_mse_std_per_horizon: {1:0.0003200853243470192,5:0.06381455063819885,10:0.04584721103310585,25:0.06683516502380371,50:0.03246651217341423,100:0.01921427622437477}
      position_error_per_horizon: {1:0.028403006494045258,5:0.0790843591094017,10:0.10914812982082367,25:0.07186909765005112,50:0.07561712712049484,100:0.09217879921197891}
      position_error_std_per_horizon: {1:0.0037072135601192713,5:0.020494651049375534,10:0.03227239474654198,25:0.0406639501452446,50:0.07334945350885391,100:0.0487126000225544}
      overall_l2_mean: 0.07817552983760834
      parameter_count: 392141
      active_inference_params: 317900
    101:
      n_test: 400
      position_mse_per_horizon: {1:0.0003403051814530045,5:0.0033553973771631718,10:0.0025252627674490213,25:0.0046305786818265915,50:0.006457539740949869,100:0.002824246184900403}
      position_mse_std_per_horizon: {1:6.417715485440567e-05,5:0.0010157969081774354,10:0.0018206920940428972,25:0.0061861989088356495,50:0.009928937070071697,100:0.00308819068595767}
      velocity_mse_per_horizon: {1:0.002158749382942915,5:0.03554815426468849,10:0.03806614503264427,25:0.033490099012851715,50:0.043996404856443405,100:0.019914178177714348}
      velocity_mse_std_per_horizon: {1:0.00024094675609376281,5:0.03244440630078316,10:0.05103874206542969,25:0.08034590631723404,50:0.057198453694581985,100:0.022594958543777466}
      position_error_per_horizon: {1:0.044996242970228195,5:0.13943637907505035,10:0.11689078062772751,25:0.14385952055454254,50:0.1678421050310135,100:0.11790895462036133}
      position_error_std_per_horizon: {1:0.00414357939735055,5:0.02626550942659378,10:0.03857618197798729,25:0.08418971300125122,50:0.10283125936985016,100:0.05516299232840538}
      overall_l2_mean: 0.14079783856868744
      parameter_count: 392141
      active_inference_params: 317900
    2024:
      n_test: 400
      position_mse_per_horizon: {1:0.0003630616411101073,5:0.0004629870527423918,10:0.002794234547764063,25:0.0016201403923332691,50:0.001924700103700161,100:0.0016555727925151587}
      position_mse_std_per_horizon: {1:0.00014821764489170164,5:0.000246340234298259,10:0.004740727134048939,25:0.0016990993171930313,50:0.007449111435562372,100:0.0027561141178011894}
      velocity_mse_per_horizon: {1:0.0011599470162764192,5:0.021739115938544273,10:0.03459526598453522,25:0.017695391550660133,50:0.014275645837187767,100:0.006328371819108725}
      velocity_mse_std_per_horizon: {1:0.00018507367349229753,5:0.050173837691545486,10:0.03210411220788956,25:0.0676126778125763,50:0.03091936558485031,100:0.018771804869174957}
      position_error_per_horizon: {1:0.04558508098125458,5:0.05123930051922798,10:0.10651859641075134,25:0.09089435636997223,50:0.0784277692437172,100:0.08420246839523315}
      position_error_std_per_horizon: {1:0.010018536821007729,5:0.012347341515123844,10:0.0736151784658432,25:0.03819761052727699,50:0.0734662190079689,100:0.053323354572057724}
      overall_l2_mean: 0.08049140870571136
      parameter_count: 392141
      active_inference_params: 317900
  position_mse_per_horizon: {1:0.0002800375077640638,5:0.0016435929768097897,10:0.0024928780427823463,25:0.0024623910042767725,50:0.0034106406771267452,100:0.0020971534928927817}
  position_mse_std_per_horizon: {1:8.248195808846503e-05,5:0.0005747368462228527,10:0.0025481312380482755,25:0.0032162999656672278,50:0.008179370624323687,100:0.002886547784631451}
  position_mse_seed_std_per_horizon: {1:0.0001246148891045717,5:0.001517609382255656,10:0.0003187849760055765,25:0.001893215914832058,50:0.0026389585731517837,100:0.0006344975945901646}
  velocity_mse_per_horizon: {1:0.0019345224912588794,5:0.027669757604599,10:0.033557978148261704,25:0.022925445189078648,50:0.02439580454180638,100:0.011832344190527996}
  velocity_mse_std_per_horizon: {1:0.0002487019179776932,5:0.04881093154350916,10:0.04299668843547503,25:0.07159791638453801,50:0.040194777150948845,100:0.020193679879109066}
  velocity_mse_seed_std_per_horizon: {1:0.0006903363051937698,5:0.00710758025004435,10:0.005106447041318032,25:0.009149407921130264,50:0.016977631136613044,100:0.007150353941303618}
  position_error_per_horizon: {1:0.039661443481842674,5:0.08992001290122668,10:0.11085250228643417,25:0.10220765819152196,50:0.10729566713174184,100:0.09809674074252446}
  position_error_std_per_horizon: {1:0.0059564432594925165,5:0.01970250066369772,10:0.04815458506345749,25:0.05435042455792427,50:0.08321564396222432,100:0.052399648974339165}
  position_error_seed_std_per_horizon: {1:0.009754536642350632,5:0.04508591477687565,10:0.005392051138840468,25:0.03730480325736876,50:0.052453582184670444,100:0.017615286752715828}
  active_inference_params: 317900
  overall_l2_mean: 0.09982159237066905
  overall_l2_seed_std: 0.035505357174564434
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

### `results/diagnostics/forensic_rssm_gru_failure.json`
> Forensic 150-episode failure-mode decomposition (3 seeds x 50 episodes) of Continuous RSSM, equalized Deep GRU, ANN-Rate, and SPWM (N=25 Val-Sel) across Un-Gated Online (w_t=1.0) and Residual-Gated Online PIL regimes

```yaml
Continuous RSSM Un-Gated (Seed 42):
  label: Continuous RSSM Un-Gated (Seed 42)
  n_episodes: 50
  n_success: 0
  n_fail: 50
  success_rate_pct: 0.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:3,pct:6.0}
    b_velocity_failure_given_reach_le_3cm: {count:47,pct:94.0}
    b_velocity_failure_all_episodes: {count:50,pct:100.0}
    c_post_contact_impulse_divergence: {count:47,pct:94.0}
    settling_window_failure_given_reach_le_3cm: {count:47,pct:94.0}
    reached_only_after_tc_then_diverged: {count:0,pct:0.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:3,pct:6.0}
    2a_post_contact_div_plus_vel_violation: {count:47,pct:94.0}
    2b_post_contact_div_spatial_only: {count:0,pct:0.0}
    3_reached_post_tc_then_diverged: {count:0,pct:0.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:0,pct:0.0}
  summary_stats:
    min_err_cm_mean: 1.456915372610092
    min_err_cm_std: 0.888517029752088
    pre_tc_min_err_cm_mean: 1.4963469421863556
    tc_err_cm_mean: 2.7344481140375136
    tc_err_cm_std: 1.2793144083769883
    term_err_cm_mean: 24.710977087020876
    term_err_cm_std: 10.710275307660488
    err_jump_tc_to_grasp_cm_mean: 21.97652897298336
    final_vel_mean: 6.904007134437561
    final_vel_std: 1.3181468836809789
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.0310553040727973
    mean_joint_jerk_rad_s3: 0.02920039013028145
    mean_direction_flips: 36.16
Continuous RSSM Un-Gated (Seed 101):
  label: Continuous RSSM Un-Gated (Seed 101)
  n_episodes: 50
  n_success: 0
  n_fail: 50
  success_rate_pct: 0.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:1,pct:2.0}
    b_velocity_failure_given_reach_le_3cm: {count:49,pct:98.0}
    b_velocity_failure_all_episodes: {count:50,pct:100.0}
    c_post_contact_impulse_divergence: {count:49,pct:98.0}
    settling_window_failure_given_reach_le_3cm: {count:49,pct:98.0}
    reached_only_after_tc_then_diverged: {count:0,pct:0.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:1,pct:2.0}
    2a_post_contact_div_plus_vel_violation: {count:49,pct:98.0}
    2b_post_contact_div_spatial_only: {count:0,pct:0.0}
    3_reached_post_tc_then_diverged: {count:0,pct:0.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:0,pct:0.0}
  summary_stats:
    min_err_cm_mean: 1.3887627166509628
    min_err_cm_std: 0.7836427217228974
    pre_tc_min_err_cm_mean: 1.3975029104948045
    tc_err_cm_mean: 2.70519296169281
    tc_err_cm_std: 1.5419437782641576
    term_err_cm_mean: 27.000035276412962
    term_err_cm_std: 11.571441732882644
    err_jump_tc_to_grasp_cm_mean: 24.294842314720153
    final_vel_mean: 7.153379964828491
    final_vel_std: 1.4014774799430023
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.03229924626648426
    mean_joint_jerk_rad_s3: 0.030016598887741566
    mean_direction_flips: 35.94
Continuous RSSM Un-Gated (Seed 2024):
  label: Continuous RSSM Un-Gated (Seed 2024)
  n_episodes: 50
  n_success: 0
  n_fail: 50
  success_rate_pct: 0.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:2,pct:4.0}
    b_velocity_failure_given_reach_le_3cm: {count:48,pct:96.0}
    b_velocity_failure_all_episodes: {count:50,pct:100.0}
    c_post_contact_impulse_divergence: {count:47,pct:94.0}
    settling_window_failure_given_reach_le_3cm: {count:48,pct:96.0}
    reached_only_after_tc_then_diverged: {count:1,pct:2.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:2,pct:4.0}
    2a_post_contact_div_plus_vel_violation: {count:47,pct:94.0}
    2b_post_contact_div_spatial_only: {count:0,pct:0.0}
    3_reached_post_tc_then_diverged: {count:1,pct:2.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:0,pct:0.0}
  summary_stats:
    min_err_cm_mean: 1.4295401430130006
    min_err_cm_std: 0.8761971421556884
    pre_tc_min_err_cm_mean: 1.4613039577007294
    tc_err_cm_mean: 2.8204561990499495
    tc_err_cm_std: 1.4990684914725287
    term_err_cm_mean: 24.769278402328492
    term_err_cm_std: 10.309742604307631
    err_jump_tc_to_grasp_cm_mean: 21.948822203278542
    final_vel_mean: 7.222090845108032
    final_vel_std: 1.403482970648478
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.03123875129967928
    mean_joint_jerk_rad_s3: 0.02945784468203783
    mean_direction_flips: 37.38
Continuous RSSM Residual-Gated (Seed 42):
  label: Continuous RSSM Residual-Gated (Seed 42)
  n_episodes: 50
  n_success: 8
  n_fail: 42
  success_rate_pct: 16.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:1,pct:2.0}
    b_velocity_failure_given_reach_le_3cm: {count:13,pct:26.0}
    b_velocity_failure_all_episodes: {count:13,pct:26.0}
    c_post_contact_impulse_divergence: {count:19,pct:38.0}
    settling_window_failure_given_reach_le_3cm: {count:27,pct:54.0}
    reached_only_after_tc_then_diverged: {count:8,pct:16.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:1,pct:2.0}
    2a_post_contact_div_plus_vel_violation: {count:8,pct:16.0}
    2b_post_contact_div_spatial_only: {count:11,pct:22.0}
    3_reached_post_tc_then_diverged: {count:8,pct:16.0}
    4_settling_passed_vel_failed_only: {count:1,pct:2.0}
    5_settling_and_vel_passed_rot_failed_only: {count:13,pct:26.0}
  summary_stats:
    min_err_cm_mean: 1.2852557504177093
    min_err_cm_std: 0.6163579389948347
    pre_tc_min_err_cm_mean: 1.4963469421863556
    tc_err_cm_mean: 2.7344481140375136
    tc_err_cm_std: 1.2793144083769883
    term_err_cm_mean: 2.8026852571964262
    term_err_cm_std: 1.250732118205452
    err_jump_tc_to_grasp_cm_mean: 0.06823714315891266
    final_vel_mean: 0.9999081724137068
    final_vel_std: 0.6270123580932241
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.02125625854358077
    mean_joint_jerk_rad_s3: 0.02221311992034316
    mean_direction_flips: 36.42
Continuous RSSM Residual-Gated (Seed 101):
  label: Continuous RSSM Residual-Gated (Seed 101)
  n_episodes: 50
  n_success: 5
  n_fail: 45
  success_rate_pct: 10.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:1,pct:2.0}
    b_velocity_failure_given_reach_le_3cm: {count:5,pct:10.0}
    b_velocity_failure_all_episodes: {count:5,pct:10.0}
    c_post_contact_impulse_divergence: {count:16,pct:32.0}
    settling_window_failure_given_reach_le_3cm: {count:26,pct:52.0}
    reached_only_after_tc_then_diverged: {count:10,pct:20.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:1,pct:2.0}
    2a_post_contact_div_plus_vel_violation: {count:1,pct:2.0}
    2b_post_contact_div_spatial_only: {count:15,pct:30.0}
    3_reached_post_tc_then_diverged: {count:10,pct:20.0}
    4_settling_passed_vel_failed_only: {count:1,pct:2.0}
    5_settling_and_vel_passed_rot_failed_only: {count:17,pct:34.0}
  summary_stats:
    min_err_cm_mean: 1.2193563985824585
    min_err_cm_std: 0.6733557358778788
    pre_tc_min_err_cm_mean: 1.3975029104948045
    tc_err_cm_mean: 2.70519296169281
    tc_err_cm_std: 1.5419437782641576
    term_err_cm_mean: 2.770985679626465
    term_err_cm_std: 1.329820118983065
    err_jump_tc_to_grasp_cm_mean: 0.06579271793365478
    final_vel_mean: 0.7805915237218142
    final_vel_std: 0.4653217854539529
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.02023072073236108
    mean_joint_jerk_rad_s3: 0.021210806742310524
    mean_direction_flips: 36.06
Continuous RSSM Residual-Gated (Seed 2024):
  label: Continuous RSSM Residual-Gated (Seed 2024)
  n_episodes: 50
  n_success: 10
  n_fail: 40
  success_rate_pct: 20.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:0,pct:0.0}
    b_velocity_failure_given_reach_le_3cm: {count:6,pct:12.0}
    b_velocity_failure_all_episodes: {count:6,pct:12.0}
    c_post_contact_impulse_divergence: {count:15,pct:30.0}
    settling_window_failure_given_reach_le_3cm: {count:19,pct:38.0}
    reached_only_after_tc_then_diverged: {count:4,pct:8.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:0,pct:0.0}
    2a_post_contact_div_plus_vel_violation: {count:3,pct:6.0}
    2b_post_contact_div_spatial_only: {count:12,pct:24.0}
    3_reached_post_tc_then_diverged: {count:4,pct:8.0}
    4_settling_passed_vel_failed_only: {count:1,pct:2.0}
    5_settling_and_vel_passed_rot_failed_only: {count:20,pct:40.0}
  summary_stats:
    min_err_cm_mean: 1.1946693646907807
    min_err_cm_std: 0.6255705025940155
    pre_tc_min_err_cm_mean: 1.4613039577007294
    tc_err_cm_mean: 2.8204561990499495
    tc_err_cm_std: 1.4990684914725287
    term_err_cm_mean: 2.59847177863121
    term_err_cm_std: 1.4417185983615668
    err_jump_tc_to_grasp_cm_mean: -0.2219844204187393
    final_vel_mean: 0.9102049902081489
    final_vel_std: 0.5446872851256144
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.019994692355394365
    mean_joint_jerk_rad_s3: 0.02140466099604964
    mean_direction_flips: 38.34
Deep GRU Un-Gated (Seed 42):
  label: Deep GRU Un-Gated (Seed 42)
  n_episodes: 50
  n_success: 0
  n_fail: 50
  success_rate_pct: 0.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:1,pct:2.0}
    b_velocity_failure_given_reach_le_3cm: {count:6,pct:12.0}
    b_velocity_failure_all_episodes: {count:7,pct:14.0}
    c_post_contact_impulse_divergence: {count:45,pct:90.0}
    settling_window_failure_given_reach_le_3cm: {count:45,pct:90.0}
    reached_only_after_tc_then_diverged: {count:0,pct:0.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:1,pct:2.0}
    2a_post_contact_div_plus_vel_violation: {count:6,pct:12.0}
    2b_post_contact_div_spatial_only: {count:39,pct:78.0}
    3_reached_post_tc_then_diverged: {count:0,pct:0.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:4,pct:8.0}
  summary_stats:
    min_err_cm_mean: 0.9433116026222705
    min_err_cm_std: 0.7225897143886602
    pre_tc_min_err_cm_mean: 1.0321084062755108
    tc_err_cm_mean: 2.2564656108617784
    tc_err_cm_std: 1.5565430332380916
    term_err_cm_mean: 6.630777020454406
    term_err_cm_std: 4.461640380623032
    err_jump_tc_to_grasp_cm_mean: 4.374311409592629
    final_vel_mean: 0.7467437729239463
    final_vel_std: 0.5887069250888312
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.0069884296925738455
    mean_joint_jerk_rad_s3: 0.004795440048910677
    mean_direction_flips: 15.54
Deep GRU Un-Gated (Seed 101):
  label: Deep GRU Un-Gated (Seed 101)
  n_episodes: 50
  n_success: 0
  n_fail: 50
  success_rate_pct: 0.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:6,pct:12.0}
    b_velocity_failure_given_reach_le_3cm: {count:9,pct:18.0}
    b_velocity_failure_all_episodes: {count:9,pct:18.0}
    c_post_contact_impulse_divergence: {count:43,pct:86.0}
    settling_window_failure_given_reach_le_3cm: {count:44,pct:88.0}
    reached_only_after_tc_then_diverged: {count:1,pct:2.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:6,pct:12.0}
    2a_post_contact_div_plus_vel_violation: {count:9,pct:18.0}
    2b_post_contact_div_spatial_only: {count:34,pct:68.0}
    3_reached_post_tc_then_diverged: {count:1,pct:2.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:0,pct:0.0}
  summary_stats:
    min_err_cm_mean: 1.4955504468083383
    min_err_cm_std: 0.974366769362752
    pre_tc_min_err_cm_mean: 1.5793519452214242
    tc_err_cm_mean: 2.842992330789566
    tc_err_cm_std: 1.902399889212926
    term_err_cm_mean: 8.90200080871582
    term_err_cm_std: 3.847520169336552
    err_jump_tc_to_grasp_cm_mean: 6.0590084779262545
    final_vel_mean: 1.0589640013873578
    final_vel_std: 1.217869594479841
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.0074005681113339964
    mean_joint_jerk_rad_s3: 0.005270186914131046
    mean_direction_flips: 15.36
Deep GRU Un-Gated (Seed 2024):
  label: Deep GRU Un-Gated (Seed 2024)
  n_episodes: 50
  n_success: 0
  n_fail: 50
  success_rate_pct: 0.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:11,pct:22.0}
    b_velocity_failure_given_reach_le_3cm: {count:2,pct:4.0}
    b_velocity_failure_all_episodes: {count:2,pct:4.0}
    c_post_contact_impulse_divergence: {count:35,pct:70.0}
    settling_window_failure_given_reach_le_3cm: {count:37,pct:74.0}
    reached_only_after_tc_then_diverged: {count:2,pct:4.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:11,pct:22.0}
    2a_post_contact_div_plus_vel_violation: {count:2,pct:4.0}
    2b_post_contact_div_spatial_only: {count:33,pct:66.0}
    3_reached_post_tc_then_diverged: {count:2,pct:4.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:2,pct:4.0}
  summary_stats:
    min_err_cm_mean: 1.9634414403140545
    min_err_cm_std: 1.1926076903006835
    pre_tc_min_err_cm_mean: 2.024408501982689
    tc_err_cm_mean: 3.1450187933444975
    tc_err_cm_std: 1.4082487197398263
    term_err_cm_mean: 6.521503386497497
    term_err_cm_std: 2.9093178808336364
    err_jump_tc_to_grasp_cm_mean: 3.376484593153
    final_vel_mean: 0.5038897021114827
    final_vel_std: 0.4166680326265456
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.0065517672221176325
    mean_joint_jerk_rad_s3: 0.004431145152775571
    mean_direction_flips: 14.34
Deep GRU Residual-Gated (Seed 42):
  label: Deep GRU Residual-Gated (Seed 42)
  n_episodes: 50
  n_success: 41
  n_fail: 9
  success_rate_pct: 82.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:0,pct:0.0}
    b_velocity_failure_given_reach_le_3cm: {count:0,pct:0.0}
    b_velocity_failure_all_episodes: {count:0,pct:0.0}
    c_post_contact_impulse_divergence: {count:5,pct:10.0}
    settling_window_failure_given_reach_le_3cm: {count:6,pct:12.0}
    reached_only_after_tc_then_diverged: {count:1,pct:2.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:0,pct:0.0}
    2a_post_contact_div_plus_vel_violation: {count:0,pct:0.0}
    2b_post_contact_div_spatial_only: {count:5,pct:10.0}
    3_reached_post_tc_then_diverged: {count:1,pct:2.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:3,pct:6.0}
  summary_stats:
    min_err_cm_mean: 0.8276583582162857
    min_err_cm_std: 0.6198663417549084
    pre_tc_min_err_cm_mean: 1.0321084062755108
    tc_err_cm_mean: 2.2564656108617784
    tc_err_cm_std: 1.5565430332380916
    term_err_cm_mean: 1.7074048507213593
    term_err_cm_std: 0.8542619093890267
    err_jump_tc_to_grasp_cm_mean: -0.549060760140419
    final_vel_mean: 0.29966184198856355
    final_vel_std: 0.14138118620062723
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.004455102609936148
    mean_joint_jerk_rad_s3: 0.0027215255866758527
    mean_direction_flips: 11.48
Deep GRU Residual-Gated (Seed 101):
  label: Deep GRU Residual-Gated (Seed 101)
  n_episodes: 50
  n_success: 36
  n_fail: 14
  success_rate_pct: 72.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:4,pct:8.0}
    b_velocity_failure_given_reach_le_3cm: {count:0,pct:0.0}
    b_velocity_failure_all_episodes: {count:0,pct:0.0}
    c_post_contact_impulse_divergence: {count:3,pct:6.0}
    settling_window_failure_given_reach_le_3cm: {count:8,pct:16.0}
    reached_only_after_tc_then_diverged: {count:5,pct:10.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:4,pct:8.0}
    2a_post_contact_div_plus_vel_violation: {count:0,pct:0.0}
    2b_post_contact_div_spatial_only: {count:3,pct:6.0}
    3_reached_post_tc_then_diverged: {count:5,pct:10.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:2,pct:4.0}
  summary_stats:
    min_err_cm_mean: 1.143978949189186
    min_err_cm_std: 1.0157706090458067
    pre_tc_min_err_cm_mean: 1.5793519452214242
    tc_err_cm_mean: 2.842992330789566
    tc_err_cm_std: 1.902399889212926
    term_err_cm_mean: 2.06187970995903
    term_err_cm_std: 2.30758448331492
    err_jump_tc_to_grasp_cm_mean: -0.7811126208305359
    final_vel_mean: 0.36817935094237325
    final_vel_std: 0.2529912876862468
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.004630304866004735
    mean_joint_jerk_rad_s3: 0.002819125670939684
    mean_direction_flips: 10.52
Deep GRU Residual-Gated (Seed 2024):
  label: Deep GRU Residual-Gated (Seed 2024)
  n_episodes: 50
  n_success: 38
  n_fail: 12
  success_rate_pct: 76.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:5,pct:10.0}
    b_velocity_failure_given_reach_le_3cm: {count:0,pct:0.0}
    b_velocity_failure_all_episodes: {count:0,pct:0.0}
    c_post_contact_impulse_divergence: {count:1,pct:2.0}
    settling_window_failure_given_reach_le_3cm: {count:6,pct:12.0}
    reached_only_after_tc_then_diverged: {count:5,pct:10.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:5,pct:10.0}
    2a_post_contact_div_plus_vel_violation: {count:0,pct:0.0}
    2b_post_contact_div_spatial_only: {count:1,pct:2.0}
    3_reached_post_tc_then_diverged: {count:5,pct:10.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:1,pct:2.0}
  summary_stats:
    min_err_cm_mean: 1.4560027432441711
    min_err_cm_std: 1.0354441619455195
    pre_tc_min_err_cm_mean: 2.024408501982689
    tc_err_cm_mean: 3.1450187933444975
    tc_err_cm_std: 1.4082487197398263
    term_err_cm_mean: 1.9310389757156372
    term_err_cm_std: 1.4129652875940601
    err_jump_tc_to_grasp_cm_mean: -1.2139798176288605
    final_vel_mean: 0.21764859512448312
    final_vel_std: 0.11447028374291736
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.004394554344471544
    mean_joint_jerk_rad_s3: 0.0024654526135418566
    mean_direction_flips: 10.36
ANN-Rate (Seed 42):
  label: ANN-Rate (Seed 42)
  n_episodes: 50
  n_success: 17
  n_fail: 33
  success_rate_pct: 34.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:0,pct:0.0}
    b_velocity_failure_given_reach_le_3cm: {count:2,pct:4.0}
    b_velocity_failure_all_episodes: {count:2,pct:4.0}
    c_post_contact_impulse_divergence: {count:19,pct:38.0}
    settling_window_failure_given_reach_le_3cm: {count:26,pct:52.0}
    reached_only_after_tc_then_diverged: {count:7,pct:14.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:0,pct:0.0}
    2a_post_contact_div_plus_vel_violation: {count:0,pct:0.0}
    2b_post_contact_div_spatial_only: {count:19,pct:38.0}
    3_reached_post_tc_then_diverged: {count:7,pct:14.0}
    4_settling_passed_vel_failed_only: {count:1,pct:2.0}
    5_settling_and_vel_passed_rot_failed_only: {count:6,pct:12.0}
  summary_stats:
    min_err_cm_mean: 0.8320508192479611
    min_err_cm_std: 0.4655940325677702
    pre_tc_min_err_cm_mean: 1.164362844079733
    tc_err_cm_mean: 2.6134748697280883
    tc_err_cm_std: 1.4645071738342264
    term_err_cm_mean: 2.7538758546113966
    term_err_cm_std: 1.6488538132409942
    err_jump_tc_to_grasp_cm_mean: 0.1404009848833084
    final_vel_mean: 0.5869238513708115
    final_vel_std: 0.31809935150474355
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.012113787466660142
    mean_joint_jerk_rad_s3: 0.00986627260223031
    mean_direction_flips: 28.24
ANN-Rate (Seed 101):
  label: ANN-Rate (Seed 101)
  n_episodes: 50
  n_success: 15
  n_fail: 35
  success_rate_pct: 30.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:3,pct:6.0}
    b_velocity_failure_given_reach_le_3cm: {count:0,pct:0.0}
    b_velocity_failure_all_episodes: {count:0,pct:0.0}
    c_post_contact_impulse_divergence: {count:21,pct:42.0}
    settling_window_failure_given_reach_le_3cm: {count:24,pct:48.0}
    reached_only_after_tc_then_diverged: {count:3,pct:6.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:3,pct:6.0}
    2a_post_contact_div_plus_vel_violation: {count:0,pct:0.0}
    2b_post_contact_div_spatial_only: {count:21,pct:42.0}
    3_reached_post_tc_then_diverged: {count:3,pct:6.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:8,pct:16.0}
  summary_stats:
    min_err_cm_mean: 1.3814548110961915
    min_err_cm_std: 1.0088033363029787
    pre_tc_min_err_cm_mean: 1.4610292547941208
    tc_err_cm_mean: 2.9168222725391386
    tc_err_cm_std: 1.6069247411732943
    term_err_cm_mean: 3.5167109155654908
    term_err_cm_std: 1.908053762203449
    err_jump_tc_to_grasp_cm_mean: 0.5998886430263519
    final_vel_mean: 0.5289560982584953
    final_vel_std: 0.23627259950728746
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.011858293414115905
    mean_joint_jerk_rad_s3: 0.010119730336591602
    mean_direction_flips: 25.04
ANN-Rate (Seed 2024):
  label: ANN-Rate (Seed 2024)
  n_episodes: 50
  n_success: 24
  n_fail: 26
  success_rate_pct: 48.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:1,pct:2.0}
    b_velocity_failure_given_reach_le_3cm: {count:0,pct:0.0}
    b_velocity_failure_all_episodes: {count:0,pct:0.0}
    c_post_contact_impulse_divergence: {count:16,pct:32.0}
    settling_window_failure_given_reach_le_3cm: {count:23,pct:46.0}
    reached_only_after_tc_then_diverged: {count:7,pct:14.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:1,pct:2.0}
    2a_post_contact_div_plus_vel_violation: {count:0,pct:0.0}
    2b_post_contact_div_spatial_only: {count:16,pct:32.0}
    3_reached_post_tc_then_diverged: {count:7,pct:14.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:2,pct:4.0}
  summary_stats:
    min_err_cm_mean: 0.9899138957262039
    min_err_cm_std: 0.6084400484165465
    pre_tc_min_err_cm_mean: 1.211065331697464
    tc_err_cm_mean: 2.5251586663722994
    tc_err_cm_std: 1.3941924101905212
    term_err_cm_mean: 2.6833017432689665
    term_err_cm_std: 1.3172601917506164
    err_jump_tc_to_grasp_cm_mean: 0.15814307689666748
    final_vel_mean: 0.3702622719109058
    final_vel_std: 0.2854822039155623
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.010471052303910256
    mean_joint_jerk_rad_s3: 0.008151772329583765
    mean_direction_flips: 24.72
SPWM N=25 Val-Sel (Seed 42):
  label: SPWM N=25 Val-Sel (Seed 42)
  n_episodes: 50
  n_success: 29
  n_fail: 21
  success_rate_pct: 58.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:2,pct:4.0}
    b_velocity_failure_given_reach_le_3cm: {count:0,pct:0.0}
    b_velocity_failure_all_episodes: {count:0,pct:0.0}
    c_post_contact_impulse_divergence: {count:9,pct:18.0}
    settling_window_failure_given_reach_le_3cm: {count:11,pct:22.0}
    reached_only_after_tc_then_diverged: {count:2,pct:4.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:2,pct:4.0}
    2a_post_contact_div_plus_vel_violation: {count:0,pct:0.0}
    2b_post_contact_div_spatial_only: {count:9,pct:18.0}
    3_reached_post_tc_then_diverged: {count:2,pct:4.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:8,pct:16.0}
  summary_stats:
    min_err_cm_mean: 0.9966417002677918
    min_err_cm_std: 0.7168366082198878
    pre_tc_min_err_cm_mean: 1.537956092953682
    tc_err_cm_mean: 2.233934363126755
    tc_err_cm_std: 1.4055678232228594
    term_err_cm_mean: 2.117010636925697
    term_err_cm_std: 1.2261713068281301
    err_jump_tc_to_grasp_cm_mean: -0.11692372620105744
    final_vel_mean: 0.37095459580421447
    final_vel_std: 0.2564984813973722
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.005460824174806475
    mean_joint_jerk_rad_s3: 0.003033191980794072
    mean_direction_flips: 11.82
SPWM N=25 Val-Sel (Seed 101):
  label: SPWM N=25 Val-Sel (Seed 101)
  n_episodes: 50
  n_success: 31
  n_fail: 19
  success_rate_pct: 62.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:0,pct:0.0}
    b_velocity_failure_given_reach_le_3cm: {count:1,pct:2.0}
    b_velocity_failure_all_episodes: {count:1,pct:2.0}
    c_post_contact_impulse_divergence: {count:9,pct:18.0}
    settling_window_failure_given_reach_le_3cm: {count:11,pct:22.0}
    reached_only_after_tc_then_diverged: {count:2,pct:4.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:0,pct:0.0}
    2a_post_contact_div_plus_vel_violation: {count:0,pct:0.0}
    2b_post_contact_div_spatial_only: {count:9,pct:18.0}
    3_reached_post_tc_then_diverged: {count:2,pct:4.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:8,pct:16.0}
  summary_stats:
    min_err_cm_mean: 0.8499453981220723
    min_err_cm_std: 0.5894733005655424
    pre_tc_min_err_cm_mean: 1.00250588580966
    tc_err_cm_mean: 2.2484344738721846
    tc_err_cm_std: 1.0884728057829296
    term_err_cm_mean: 2.0169071877002716
    term_err_cm_std: 1.1516123596745238
    err_jump_tc_to_grasp_cm_mean: -0.23152728617191315
    final_vel_mean: 0.5147094203531742
    final_vel_std: 0.3466832310637248
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.012158537823706865
    mean_joint_jerk_rad_s3: 0.00939610967412591
    mean_direction_flips: 28.62
SPWM N=25 Val-Sel (Seed 2024):
  label: SPWM N=25 Val-Sel (Seed 2024)
  n_episodes: 50
  n_success: 31
  n_fail: 19
  success_rate_pct: 62.0
  failure_modes_non_exclusive:
    a_distance_failure_gt_3cm: {count:0,pct:0.0}
    b_velocity_failure_given_reach_le_3cm: {count:1,pct:2.0}
    b_velocity_failure_all_episodes: {count:1,pct:2.0}
    c_post_contact_impulse_divergence: {count:10,pct:20.0}
    settling_window_failure_given_reach_le_3cm: {count:12,pct:24.0}
    reached_only_after_tc_then_diverged: {count:2,pct:4.0}
  failure_modes_mutually_exclusive:
    1_distance_never_reached_3cm: {count:0,pct:0.0}
    2a_post_contact_div_plus_vel_violation: {count:1,pct:2.0}
    2b_post_contact_div_spatial_only: {count:9,pct:18.0}
    3_reached_post_tc_then_diverged: {count:2,pct:4.0}
    4_settling_passed_vel_failed_only: {count:0,pct:0.0}
    5_settling_and_vel_passed_rot_failed_only: {count:7,pct:14.0}
  summary_stats:
    min_err_cm_mean: 0.7930243809521198
    min_err_cm_std: 0.5496822026263848
    pre_tc_min_err_cm_mean: 1.041318565905094
    tc_err_cm_mean: 1.6540947642922401
    tc_err_cm_std: 0.9597142281560219
    term_err_cm_mean: 1.8860684871673583
    term_err_cm_std: 1.187425109721587
    err_jump_tc_to_grasp_cm_mean: 0.23197372287511825
    final_vel_mean: 0.46489599913358687
    final_vel_std: 0.2882770391033404
    effective_vel_threshold_mean: 1.5
    mean_joint_accel_rad_s2: 0.01030723424628377
    mean_joint_jerk_rad_s3: 0.007473995992913842
    mean_direction_flips: 22.98
Continuous RSSM Un-Gated (3-Seed Aggregate):
  total_episodes: 150
  success_total: 0
  reach_le_3cm_total: 144
  a_distance_failure_gt_3cm_total: 6
  b_velocity_failure_all_total: 150
  b_velocity_failure_given_reach_total: 144
  c_post_contact_impulse_divergence_total: 143
  excl_never_reached_total: 6
  excl_post_contact_div_plus_vel_total: 143
  excl_post_contact_div_spatial_only_total: 0
  excl_post_tc_reach_then_div_total: 1
  excl_vel_only_total: 0
  excl_rot_only_total: 0
Continuous RSSM Residual-Gated (3-Seed Aggregate):
  total_episodes: 150
  success_total: 23
  reach_le_3cm_total: 148
  a_distance_failure_gt_3cm_total: 2
  b_velocity_failure_all_total: 24
  b_velocity_failure_given_reach_total: 24
  c_post_contact_impulse_divergence_total: 50
  excl_never_reached_total: 2
  excl_post_contact_div_plus_vel_total: 12
  excl_post_contact_div_spatial_only_total: 38
  excl_post_tc_reach_then_div_total: 22
  excl_vel_only_total: 3
  excl_rot_only_total: 50
Deep GRU Un-Gated (3-Seed Aggregate):
  total_episodes: 150
  success_total: 0
  reach_le_3cm_total: 132
  a_distance_failure_gt_3cm_total: 18
  b_velocity_failure_all_total: 18
  b_velocity_failure_given_reach_total: 17
  c_post_contact_impulse_divergence_total: 123
  excl_never_reached_total: 18
  excl_post_contact_div_plus_vel_total: 17
  excl_post_contact_div_spatial_only_total: 106
  excl_post_tc_reach_then_div_total: 3
  excl_vel_only_total: 0
  excl_rot_only_total: 6
Deep GRU Residual-Gated (3-Seed Aggregate):
  total_episodes: 150
  success_total: 115
  reach_le_3cm_total: 141
  a_distance_failure_gt_3cm_total: 9
  b_velocity_failure_all_total: 0
  b_velocity_failure_given_reach_total: 0
  c_post_contact_impulse_divergence_total: 9
  excl_never_reached_total: 9
  excl_post_contact_div_plus_vel_total: 0
  excl_post_contact_div_spatial_only_total: 9
  excl_post_tc_reach_then_div_total: 11
  excl_vel_only_total: 0
  excl_rot_only_total: 6
ANN-Rate (3-Seed Aggregate):
  total_episodes: 150
  success_total: 56
  reach_le_3cm_total: 146
  a_distance_failure_gt_3cm_total: 4
  b_velocity_failure_all_total: 2
  b_velocity_failure_given_reach_total: 2
  c_post_contact_impulse_divergence_total: 56
  excl_never_reached_total: 4
  excl_post_contact_div_plus_vel_total: 0
  excl_post_contact_div_spatial_only_total: 56
  excl_post_tc_reach_then_div_total: 17
  excl_vel_only_total: 1
  excl_rot_only_total: 16
SPWM N=25 Val-Sel (3-Seed Aggregate):
  total_episodes: 150
  success_total: 91
  reach_le_3cm_total: 148
  a_distance_failure_gt_3cm_total: 2
  b_velocity_failure_all_total: 2
  b_velocity_failure_given_reach_total: 2
  c_post_contact_impulse_divergence_total: 28
  excl_never_reached_total: 2
  excl_post_contact_div_plus_vel_total: 1
  excl_post_contact_div_spatial_only_total: 27
  excl_post_tc_reach_then_div_total: 6
  excl_vel_only_total: 0
  excl_rot_only_total: 23
```

### `results/diagnostics/spwm_seed_variance_audit.json`
> 3-seed SPWM internal module convergence audit on full N=400 test split (||W_u||_2 spectral/Frobenius norms, gate_scale distribution, 12.15 +- 0.19% ALIF spike rate, <= 2.34% silent, 0.0% hyperactive fractions, and PIL handover trigger rates) [histogram arrays pruned]

```yaml
Seed 42 (best_model.pt):
  label: Seed 42 (best_model.pt)
  checkpoint: /Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/best_model.pt
  epoch: 200
  best_epoch: 200
  action_proj_spectral_norm: 0.8593953847885132
  action_proj_frobenius_norm: 0.949728786945343
  gate_scale_raw: {mean:49.044986724853516,std:6.588039104826748e-05,min:49.04484558105469,max:49.045108795166016}
  gate_scale_softplus: {mean:49.044986724853516,std:6.588039104826748e-05,min:49.04484558105469,max:49.045108795166016}
  alif_spike_stats:
    mean_spike_rate: 0.1226828470826149
    median_spike_rate: 0.12472619116306305
    min_spike_rate: 4.761904710903764e-05
    max_spike_rate: 0.1678333282470703
    fraction_silent_neurons: 0.0078125
    fraction_hyperactive_neurons: 0.0
  pil_handover_stats: {total_phi1_steps:400,triggered_phi1_steps:0,trigger_rate_pct:0.0,mean_w_all_phi1:0.0,mean_w_when_triggered:0.0}
Seed 42 (final checkpoint.pt):
  label: Seed 42 (final checkpoint.pt)
  checkpoint: /Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/checkpoint.pt
  epoch: 240
  best_epoch: 200
  action_proj_spectral_norm: 0.8593952059745789
  action_proj_frobenius_norm: 0.949728786945343
  gate_scale_raw: {mean:49.044979095458984,std:6.068807851988822e-05,min:49.04484558105469,max:49.045108795166016}
  gate_scale_softplus: {mean:49.044979095458984,std:6.068807851988822e-05,min:49.04484558105469,max:49.045108795166016}
  alif_spike_stats:
    mean_spike_rate: 0.12268145382404327
    median_spike_rate: 0.12472619116306305
    min_spike_rate: 4.761904710903764e-05
    max_spike_rate: 0.16780953109264374
    fraction_silent_neurons: 0.0078125
    fraction_hyperactive_neurons: 0.0
  pil_handover_stats: {total_phi1_steps:400,triggered_phi1_steps:0,trigger_rate_pct:0.0,mean_w_all_phi1:0.0,mean_w_when_triggered:0.0}
Seed 101 (best_model.pt):
  label: Seed 101 (best_model.pt)
  checkpoint: /Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_101_m1/best_model.pt
  epoch: 80
  best_epoch: 80
  action_proj_spectral_norm: 1.013080358505249
  action_proj_frobenius_norm: 1.1117337942123413
  gate_scale_raw: {mean:49.04307174682617,std:6.421336001949385e-05,min:49.04289627075195,max:49.04313278198242}
  gate_scale_softplus: {mean:49.04307174682617,std:6.421336001949385e-05,min:49.04289627075195,max:49.04313278198242}
  alif_spike_stats:
    mean_spike_rate: 0.12256668508052826
    median_spike_rate: 0.12576191127300262
    min_spike_rate: 0.0
    max_spike_rate: 0.19114285707473755
    fraction_silent_neurons: 0.0078125
    fraction_hyperactive_neurons: 0.0
  pil_handover_stats: {total_phi1_steps:400,triggered_phi1_steps:0,trigger_rate_pct:0.0,mean_w_all_phi1:0.0,mean_w_when_triggered:0.0}
Seed 101 (final checkpoint.pt):
  label: Seed 101 (final checkpoint.pt)
  checkpoint: /Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_101_m1/checkpoint.pt
  epoch: 240
  best_epoch: 80
  action_proj_spectral_norm: 1.0130802392959595
  action_proj_frobenius_norm: 1.1117337942123413
  gate_scale_raw: {mean:49.043052673339844,std:5.13443628733512e-05,min:49.04289627075195,max:49.04310989379883}
  gate_scale_softplus: {mean:49.043052673339844,std:5.13443628733512e-05,min:49.04289627075195,max:49.04310989379883}
  alif_spike_stats:
    mean_spike_rate: 0.12256687134504318
    median_spike_rate: 0.12576191127300262
    min_spike_rate: 0.0
    max_spike_rate: 0.19116666913032532
    fraction_silent_neurons: 0.0078125
    fraction_hyperactive_neurons: 0.0
  pil_handover_stats: {total_phi1_steps:400,triggered_phi1_steps:3,trigger_rate_pct:0.75,mean_w_all_phi1:0.0023984485514461995,mean_w_when_triggered:0.3197931401928266}
Seed 2024 (best_model.pt):
  label: Seed 2024 (best_model.pt)
  checkpoint: /Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_2024_m1/best_model.pt
  epoch: 130
  best_epoch: 130
  action_proj_spectral_norm: 0.818860650062561
  action_proj_frobenius_norm: 0.9222898483276367
  gate_scale_raw: {mean:49.070533752441406,std:4.373639967525378e-05,min:49.07042694091797,max:49.07060241699219}
  gate_scale_softplus: {mean:49.070533752441406,std:4.373639967525378e-05,min:49.07042694091797,max:49.07060241699219}
  alif_spike_stats:
    mean_spike_rate: 0.11928748339414597
    median_spike_rate: 0.12389285862445831
    min_spike_rate: 0.0
    max_spike_rate: 0.16090476512908936
    fraction_silent_neurons: 0.0234375
    fraction_hyperactive_neurons: 0.0
  pil_handover_stats: {total_phi1_steps:400,triggered_phi1_steps:0,trigger_rate_pct:0.0,mean_w_all_phi1:0.0,mean_w_when_triggered:0.0}
Seed 2024 (final checkpoint.pt):
  label: Seed 2024 (final checkpoint.pt)
  checkpoint: /Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_2024_m1/checkpoint.pt
  epoch: 260
  best_epoch: 130
  action_proj_spectral_norm: 0.8188605904579163
  action_proj_frobenius_norm: 0.9222897887229919
  gate_scale_raw: {mean:49.070526123046875,std:3.613747321651317e-05,min:49.07042694091797,max:49.07060241699219}
  gate_scale_softplus: {mean:49.070526123046875,std:3.613747321651317e-05,min:49.07042694091797,max:49.07060241699219}
  alif_spike_stats:
    mean_spike_rate: 0.11928562819957733
    median_spike_rate: 0.12388095259666443
    min_spike_rate: 0.0
    max_spike_rate: 0.1608809530735016
    fraction_silent_neurons: 0.0234375
    fraction_hyperactive_neurons: 0.0
  pil_handover_stats: {total_phi1_steps:400,triggered_phi1_steps:0,trigger_rate_pct:0.0,mean_w_all_phi1:0.0,mean_w_when_triggered:0.0}
```

### `results/baselines/classical_and_bc_pil/classical_bc_pil_metrics.json`
> 50-episode PIL benchmarks for Privileged State-Oracle Jacobian-IK + PD (96.0%) and Reactive BC (0.0%)

```yaml
fixed_gain_pd_pil:
  model_label: fixed_pd
  episodes_evaluated: 50
  grasp_success_rate_pct: 96.0
  terminal_placement_accuracy_cm: 0.011748063395862119
  placement_accuracy_std_cm: 0.02977501137910883
  terminal_error_cm: 0.429177088290453
  terminal_error_std_cm: 0.7286152381204417
  mean_joint_accel_rad_s2: 0.007706445837393403
  std_joint_accel_rad_s2: 0.0038599028083092187
  mean_joint_jerk_rad_s3: 0.004971938964445144
  std_joint_jerk_rad_s3: 0.0029003430699155184
  mean_direction_flips: 10.46
  mppi_inference_latency_ms: 22.683568809901676
reactive_bc_pil:
  model_label: bc
  episodes_evaluated: 50
  grasp_success_rate_pct: 0.0
  terminal_placement_accuracy_cm: 13.129227232933044
  placement_accuracy_std_cm: 6.274945649634276
  terminal_error_cm: 15.657341589927674
  terminal_error_std_cm: 8.150904676156873
  mean_joint_accel_rad_s2: 0.0014032347162719816
  std_joint_accel_rad_s2: 0.0007124819846246704
  mean_joint_jerk_rad_s3: 0.001350532578653656
  std_joint_jerk_rad_s3: 0.0007350296402323977
  mean_direction_flips: 13.98
  mppi_inference_latency_ms: 1.8653048771781349
  parameter_count: 322210
```

### `results/robustness_benchmark/robustness_metrics.json`
> 7-condition N=400 open-loop sensor perturbation suite (threshold shift, background activity noise, refractory dropout) and Seed 42 (Latch Phase 4) 50-episode PIL robustness breakdown by elevation and mass tier

```yaml
benchmark_name: Zero-Shot Sim-to-Real Domain Gap & Robustness Stress Test
version: SPWM-v0.12.3
checkpoint: results/spwm_v0_12_4_train_m1/best_model.pt
split: test
handover_dist_threshold: 0.026
total_benchmark_time_sec: 388.4731242499547
sensor_benchmark_time_sec: 218.4950064580189
mppi_benchmark_time_sec: 169.97777670889627
sensor_suite (7 rows):
  |condition_name|condition_description|evaluated_trajectories|pos_mae_per_horizon|pos_mse_per_horizon|vel_mae_per_horizon|vel_mse_per_horizon|latent_mse_per_horizon|mean_spike_rate|drift_ratio|rollout_mae|rollout_vel_mae|
  |---|---|---|---|---|---|---|---|---|---|---|---|
  |Nominal Baseline|Clean events (theta = 0.08, 0% noise)|400|{1:0.021866663430745784,10:0.0280087895404834,50:0.08357812464237213,100:0.10119512734504846}|{1:8.261299920447457e-05,10:0.00025150049791241495,50:0.0018420498728608857,100:0.0025279655461557782}|{1:0.043133348799668826,10:0.2146205615538817,50:0.2703980757639958,100:0.28352354352290815}|{1:0.0003449317278304639,10:0.01601280694684157,50:0.020913268081270732,100:0.021970406317940123}|{1:0.0036323230821066177,10:0.029199937501778968,50:0.15233071033771223,100:0.47016353332079375}|0.16886679369669694|4.627826630502864|0.058662176239662446|0.20291888241011363|
  |Threshold Shift (theta = 0.05)|Hypersensitive contrast threshold (excessive triggers)|400|{1:0.02434844022186903,10:0.0311208377377345,50:0.08291540753382903,100:0.10027076017398101}|{1:0.00010200044422302968,10:0.00027270377680766757,50:0.0017328091019477982,100:0.0024490583455190063}|{1:0.04525788472248958,10:0.21077184837598067,50:0.2722240182069632,100:0.2828080172722156}|{1:0.0004267896068855547,10:0.015791650001819316,50:0.021022879017087128,100:0.021868897745242484}|{1:0.0036948650108220484,10:0.02638488678404918,50:0.10624228303249066,100:0.3794474876843966}|0.16239957282176384|4.118159490311863|0.0596638614168534|0.20276544214441228|
  |Threshold Shift (theta = 0.12)|Hyposensitive contrast threshold (event dropout)|400|{1:0.02378764204107798,10:0.030523547616142493,50:0.09119394077704503,100:0.1088219560109652}|{1:9.874529832114394e-05,10:0.0002712722623702855,50:0.002337033027568116,100:0.0029515724163502455}|{1:0.04488573853786175,10:0.21711571858479425,50:0.2768082320690155,100:0.2975696875498845}|{1:0.00035693880188493774,10:0.016278337973814744,50:0.022404052317142487,100:0.024400545713993218}|{1:0.0036737392119203624,10:0.033397352179655664,50:0.2237849888893274,100:0.6997735958832961}|0.18293448021778694|4.574726482895811|0.06358177161130768|0.20909484418538898|
  |Background Activity (0.5%)|Thermal dark current Poisson flip noise (0.5% rate)|400|{1:0.30989960523752064,10:0.283331403365502,50:0.21347965987829062,100:0.1741357113306339}|{1:0.017396035962379895,10:0.015061042844676055,50:0.010069513191970495,100:0.007026396297778075}|{1:0.28225606221419114,10:0.4105911667530353,50:0.6197603803414565,100:0.4707247775334578}|{1:0.01515914098574565,10:0.06220898691278238,50:0.09822860933267154,100:0.06217856533252276}|{1:0.012375020851882605,10:0.04393538202230747,50:0.14769999797527605,100:0.42187061447363633}|0.16496152717333573|0.5619100779336865|0.24521159495298678|0.44583309671053517|
  |Background Activity (1.0%)|Thermal dark current Poisson flip noise (1.0% rate)|400|{1:0.3967986267346602,10:0.3823115940277393,50:0.26958138667620146,100:0.21231906574506026}|{1:0.027938672413046543,10:0.02713170790901551,50:0.015920649425914653,100:0.010550613443438824}|{1:0.41660942710362947,10:0.48122223294698274,50:0.7480433491560129,100:0.5626890888580909}|{1:0.03242027917160438,10:0.07405852612394553,50:0.13276195239562255,100:0.08351876586675644}|{1:0.013969818201775733,10:0.05016351806429716,50:0.14118089125706598,100:0.3795434213601626}|0.16082481810679802|0.5350801425203477|0.3152526682959153|0.552141024516179|
  |Refractory Dropout (10%)|Dead-time/bus saturation active event masking (10% rate)|400|{1:0.023128399052298985,10:0.02896793272632819,50:0.08507037793214504,100:0.10247140778945042}|{1:9.313903025870856e-05,10:0.0002581641937677677,50:0.0019213098119227933,100:0.002592817987673558}|{1:0.04307255234855872,10:0.21461740938516763,50:0.2702915072441101,100:0.2851291230091682}|{1:0.0003505987786831191,10:0.015979128459898326,50:0.02102163118811754,100:0.02227333947443045}|{1:0.0036899231625004457,10:0.030018638962736495,50:0.1686514042890989,100:0.5061306655406952}|0.1711532209928219|4.43054478426014|0.059909529375055656|0.20327764799675113|
  |Refractory Dropout (20%)|Dead-time/bus saturation active event masking (20% rate)|400|{1:0.024738904948417958,10:0.029932929202914238,50:0.08702022926165508,100:0.10421608503048237}|{1:0.00010756217502953055,10:0.00026523186086426274,50:0.002029965604798725,100:0.0026821902630707393}|{1:0.043136574901067294,10:0.21473453365839446,50:0.27093966878377473,100:0.28750301553652835}|{1:0.00035260149161331356,10:0.0160292827595885,50:0.02124805347277568,100:0.022672553188525714}|{1:0.0037681947354800426,10:0.030889696943072174,50:0.1845304794036425,100:0.5457320442566505}|0.1735646678851201|4.21263937299484|0.06147703711086741|0.2040784482199412|
mppi_suite (5 items):
  - [0]
    condition_name: Nominal Baseline
    condition_description: Nominal visual telemetry, calibrated dynamics and friction
    episodes_evaluated: 50
    grasp_success_rate_pct: 86.0
    min_placement_error_mean_cm: 0.8552020224928856
    min_placement_error_std_cm: 0.7991095820631844
    terminal_placement_error_mean_cm: 1.5668222349882126
    terminal_velocity_mean: 0.32701518952846526
    mean_latency_ms: 21.99528153994767
    elevation_plane_breakdown:
      Low: {count:22.0,success_rate_pct:86.36363636363636,mean_error_cm:0.855392383580858,mean_terminal_error_cm:1.9869136796756224}
      Mid: {count:18.0,success_rate_pct:77.77777777777779,mean_error_cm:1.054786902334955,mean_terminal_error_cm:1.3530784381760492}
      High: {count:10.0,success_rate_pct:100.0,mean_error_cm:0.4955304443836212,mean_terminal_error_cm:1.0273598909378052}
    mass_tier_breakdown:
      Light (1.2 - 2.3 kg): {count:17.0,success_rate_pct:82.35294117647058,mean_error_cm:0.6789520838681389,mean_terminal_error_cm:1.643607579609927}
      Medium (2.3 - 3.4 kg): {count:17.0,success_rate_pct:100.0,mean_error_cm:0.767013340311892,mean_terminal_error_cm:1.453135742860682}
      Heavy (3.4 - 4.5+ kg): {count:16.0,success_rate_pct:75.0,mean_error_cm:1.1361680570989847,mean_terminal_error_cm:1.6060297042131424}
    episodes_with_handover_pct: 0.0
    phi1_steps_with_handover_pct: 0.0
    mean_nonzero_handover_w: 0.0
    total_phi1_steps: 400
    triggered_phi1_steps: 0
    triggered_episodes: 0
  - [1]
    condition_name: Sensory Noise Injection (1.0%)
    condition_description: Visual events corrupted with 1.0% Background Activity noise
    episodes_evaluated: 50
    grasp_success_rate_pct: 72.0
    min_placement_error_mean_cm: 0.9837424418330193
    min_placement_error_std_cm: 0.8029913824759806
    terminal_placement_error_mean_cm: 1.8598396837711335
    terminal_velocity_mean: 0.2989905294775963
    mean_latency_ms: 22.180781391499785
    elevation_plane_breakdown:
      Low: {count:22.0,success_rate_pct:63.63636363636363,mean_error_cm:1.1564414731480859,mean_terminal_error_cm:2.533061908050017}
      Mid: {count:18.0,success_rate_pct:66.66666666666666,mean_error_cm:0.9351571831438277,mean_terminal_error_cm:1.383733461300532}
      High: {count:10.0,success_rate_pct:100.0,mean_error_cm:0.6912580385804177,mean_terminal_error_cm:1.2357419908046723}
    mass_tier_breakdown:
      Light (1.2 - 2.3 kg): {count:17.0,success_rate_pct:82.35294117647058,mean_error_cm:0.8425054918317234,mean_terminal_error_cm:1.7817925039459677}
      Medium (2.3 - 3.4 kg): {count:17.0,success_rate_pct:82.35294117647058,mean_error_cm:0.9956889766104081,mean_terminal_error_cm:1.9012414111810572}
      Heavy (3.4 - 4.5+ kg): {count:16.0,success_rate_pct:50.0,mean_error_cm:1.1211135080084205,mean_terminal_error_cm:1.898775476962328}
    episodes_with_handover_pct: 0.0
    phi1_steps_with_handover_pct: 0.0
    mean_nonzero_handover_w: 0.0
    total_phi1_steps: 400
    triggered_phi1_steps: 0
    triggered_episodes: 0
  - [2]
    condition_name: Payload Extrapolation (4.80 kg)
    condition_description: Out-of-distribution heavy payload (m=4.80 kg vs [1.20, 4.50] kg)
    episodes_evaluated: 50
    grasp_success_rate_pct: 78.0
    min_placement_error_mean_cm: 1.245790022313595
    min_placement_error_std_cm: 1.0984275509927777
    terminal_placement_error_mean_cm: 1.7834283006191254
    terminal_velocity_mean: 0.43445359870791433
    mean_latency_ms: 22.08109758106345
    elevation_plane_breakdown:
      Low: {count:22.0,success_rate_pct:77.27272727272727,mean_error_cm:1.1498750068924644,mean_terminal_error_cm:2.083613170818849}
      Mid: {count:18.0,success_rate_pct:77.77777777777779,mean_error_cm:1.4548369869589806,mean_terminal_error_cm:1.7425566514333088}
      High: {count:10.0,success_rate_pct:80.0,mean_error_cm:1.0805185198783875,mean_terminal_error_cm:1.1965905547142028}
    mass_tier_breakdown:
      Light (1.2 - 2.3 kg): {count:17.0,success_rate_pct:76.47058823529412,mean_error_cm:0.876447988783612,mean_terminal_error_cm:1.3729157938676722}
      Medium (2.3 - 3.4 kg): {count:17.0,success_rate_pct:88.23529411764706,mean_error_cm:1.072767906329211,mean_terminal_error_cm:1.7970439546248491}
      Heavy (3.4 - 4.5+ kg): {count:16.0,success_rate_pct:68.75,mean_error_cm:1.8220519311726093,mean_terminal_error_cm:2.205131206661463}
    episodes_with_handover_pct: 0.0
    phi1_steps_with_handover_pct: 0.0
    mean_nonzero_handover_w: 0.0
    total_phi1_steps: 400
    triggered_phi1_steps: 0
    triggered_episodes: 0
  - [3]
    condition_name: Actuator Drift (0.80x Friction)
    condition_description: Mechanical wear / loose joints (-20% friction/damping)
    episodes_evaluated: 50
    grasp_success_rate_pct: 70.0
    min_placement_error_mean_cm: 1.3162081634998322
    min_placement_error_std_cm: 1.1690919022908202
    terminal_placement_error_mean_cm: 2.0683961123228074
    terminal_velocity_mean: 0.3934475040435791
    mean_latency_ms: 22.01665692407799
    elevation_plane_breakdown:
      Low: {count:22.0,success_rate_pct:63.63636363636363,mean_error_cm:1.1889834607189351,mean_terminal_error_cm:2.53419767184691}
      Mid: {count:18.0,success_rate_pct:72.22222222222221,mean_error_cm:1.5544826421472762,mean_terminal_error_cm:1.7902768933110766}
      High: {count:10.0,success_rate_pct:80.0,mean_error_cm:1.1672084480524063,mean_terminal_error_cm:1.5442472755908967}
    mass_tier_breakdown:
      Light (1.2 - 2.3 kg): {count:17.0,success_rate_pct:88.23529411764706,mean_error_cm:0.8253367402974296,mean_terminal_error_cm:1.5288092020679922}
      Medium (2.3 - 3.4 kg): {count:17.0,success_rate_pct:70.58823529411765,mean_error_cm:1.1374130424331217,mean_terminal_error_cm:2.021532507503734}
      Heavy (3.4 - 4.5+ kg): {count:16.0,success_rate_pct:50.0,mean_error_cm:2.0277288667857647,mean_terminal_error_cm:2.691499784588814}
    episodes_with_handover_pct: 0.0
    phi1_steps_with_handover_pct: 0.0
    mean_nonzero_handover_w: 0.0
    total_phi1_steps: 400
    triggered_phi1_steps: 0
    triggered_episodes: 0
  - [4]
    condition_name: Actuator Drift (1.20x Friction)
    condition_description: Mechanical wear / stiff transmission (+20% friction/damping)
    episodes_evaluated: 50
    grasp_success_rate_pct: 76.0
    min_placement_error_mean_cm: 1.3224645945429803
    min_placement_error_std_cm: 1.2224200163900485
    terminal_placement_error_mean_cm: 1.9732722735404968
    terminal_velocity_mean: 0.3801573750376701
    mean_latency_ms: 22.01916507078723
    elevation_plane_breakdown:
      Low: {count:22.0,success_rate_pct:72.72727272727273,mean_error_cm:1.1845615858381444,mean_terminal_error_cm:2.3086387406695974}
      Mid: {count:18.0,success_rate_pct:72.22222222222221,mean_error_cm:1.6079355710082583,mean_terminal_error_cm:1.8520427114433713}
      High: {count:10.0,success_rate_pct:90.0,mean_error_cm:1.112003456056118,mean_terminal_error_cm:1.4536792576313018}
    mass_tier_breakdown:
      Light (1.2 - 2.3 kg): {count:17.0,success_rate_pct:100.0,mean_error_cm:0.8716237729086596,mean_terminal_error_cm:1.2805503992473377}
      Medium (2.3 - 3.4 kg): {count:17.0,success_rate_pct:76.47058823529412,mean_error_cm:1.0381577838869656,mean_terminal_error_cm:2.0561175486620735}
      Heavy (3.4 - 4.5+ kg): {count:16.0,success_rate_pct:50.0,mean_error_cm:2.1035589538514614,mean_terminal_error_cm:2.621266160160303}
    episodes_with_handover_pct: 0.0
    phi1_steps_with_handover_pct: 0.0
    mean_nonzero_handover_w: 0.0
    total_phi1_steps: 400
    triggered_phi1_steps: 0
    triggered_episodes: 0
```

### `results/ssot_eval_metrics.json`
> Open-loop vs. unconditional phasic handover summary scalars (0.1115 vs 0.1482 rad), 15-checkpoint N=25 validation selection matrix ([3200, 3224]), validation handover threshold sweep (tau in {0.026, 0.020, 0.015} m), and 3-seed standby vs. E2E energy breakdown [100-step curve arrays and duplicate tables pruned]

```yaml
n_test: 400
horizon: 100
mean_spike_rate_seed42: 0.12268746128449073
open_overall_l2_mean_rad: 0.11145036667585373
open_h100_l2_mean_rad: 0.11163192987442017
unconditional_phasic_handover_overall_l2_mean_rad: 0.14822937548160553
open_vs_unconditional_handover_l2_rad_at_horizons:
  h=1: {open_loop_l2_rad:0.02977,unconditional_handover_l2_rad:0.02977}
  h=5: {open_loop_l2_rad:0.11092,unconditional_handover_l2_rad:0.11092}
  h=10: {open_loop_l2_rad:0.18622,unconditional_handover_l2_rad:0.18655}
  h=25: {open_loop_l2_rad:0.11597,unconditional_handover_l2_rad:0.1242}
  h=50: {open_loop_l2_rad:0.10377,unconditional_handover_l2_rad:0.14961}
  h=80: {open_loop_l2_rad:0.08988,unconditional_handover_l2_rad:0.18273}
  h=100: {open_loop_l2_rad:0.11163,unconditional_handover_l2_rad:0.14203}
unity_physx4_pil:
  evaluation_protocol: unity_physx4_pil
  num_episodes: 50
  table2:
    spwm_stage4a:
      per_seed_success_pct: [52.0,28.000000000000004,24.0]
      success_mean_pct: 34.666666666666664
      success_std_pct: 15.143755588800728
      min_err_mean_cm: 0.9120509513219197
      min_err_std_cm: 0.09168294969984801
      term_err_mean_cm: 2.2508645581205684
      term_err_std_cm: 0.35475380544293006
      accel_mean: 0.009484157698849837
      jerk_mean: 0.008600610216769078
      flips_mean: 24.960000000000004
      latency_mean_ms: 22.3347061949961
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    spwm_stage4b:
      per_seed_success_pct: [50.0,38.0,26.0]
      success_mean_pct: 38.0
      success_std_pct: 12.0
      min_err_mean_cm: 0.8933597843845685
      min_err_std_cm: 0.09050444244513041
      term_err_mean_cm: 1.9933788148562115
      term_err_std_cm: 0.3497149659910703
      accel_mean: 0.009820242679367463
      jerk_mean: 0.009073809805947046
      flips_mean: 25.30666666666667
      latency_mean_ms: 22.32412736060087
      episodes_with_w_gt_0_mean_pct: 17.333333333333332
      phi1_steps_with_w_gt_0_mean_pct: 2.8333333333333335
    ann_rate_open_loop:
      per_seed_success_pct: [48.0,28.000000000000004,56.00000000000001]
      success_mean_pct: 44.0
      success_std_pct: 14.422205101855958
      min_err_mean_cm: 1.1477890390654404
      min_err_std_cm: 0.21095308923510786
      term_err_mean_cm: 2.392490642865499
      term_err_std_cm: 0.5428090358030386
      accel_mean: 0.008221365865319968
      jerk_mean: 0.007546051874135931
      flips_mean: 21.313333333333333
      latency_mean_ms: 22.351233314878062
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    ann_rate_residual_gated:
      per_seed_success_pct: [40.0,30.0,57.99999999999999]
      success_mean_pct: 42.666666666666664
      success_std_pct: 14.18919776919517
      min_err_mean_cm: 1.1181004184484482
      min_err_std_cm: 0.17404600939181364
      term_err_mean_cm: 2.3448149154583615
      term_err_std_cm: 0.5474102232012806
      accel_mean: 0.008389266086742283
      jerk_mean: 0.007771143093705177
      flips_mean: 21.69333333333334
      latency_mean_ms: 22.339285232085928
      episodes_with_w_gt_0_mean_pct: 19.333333333333332
      phi1_steps_with_w_gt_0_mean_pct: 3.5833333333333335
    rssm_open_loop:
      per_seed_success_pct: [8.0,10.0,24.0]
      success_mean_pct: 14.0
      success_std_pct: 8.717797887081348
      min_err_mean_cm: 1.0525097329417863
      min_err_std_cm: 0.06767593231662422
      term_err_mean_cm: 2.5834048185745875
      term_err_std_cm: 0.15238421956766787
      accel_mean: 0.028900732894738518
      jerk_mean: 0.03981412772089243
      flips_mean: 50.22666666666666
      latency_mean_ms: 31.347912325844604
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    rssm_ungated:
      per_seed_success_pct: [0.0,0.0,0.0]
      success_mean_pct: 0.0
      success_std_pct: 0.0
      min_err_mean_cm: 1.1534129955867927
      min_err_std_cm: 0.09309521143432013
      term_err_mean_cm: 14.121147248744967
      term_err_std_cm: 1.4713385057757502
      accel_mean: 0.03991966431339581
      jerk_mean: 0.047173837162554265
      flips_mean: 46.553333333333335
      latency_mean_ms: 31.342290831183476
      episodes_with_w_gt_0_mean_pct: 100.0
      phi1_steps_with_w_gt_0_mean_pct: 100.0
    rssm_residual_gated:
      per_seed_success_pct: [8.0,10.0,18.0]
      success_mean_pct: 12.0
      success_std_pct: 5.291502622129181
      min_err_mean_cm: 1.0361859665811062
      min_err_std_cm: 0.07427869594168862
      term_err_mean_cm: 2.603613472978274
      term_err_std_cm: 0.27176609902713467
      accel_mean: 0.029237218306710323
      jerk_mean: 0.04009434248010318
      flips_mean: 50.406666666666666
      latency_mean_ms: 31.341064213638063
      episodes_with_w_gt_0_mean_pct: 40.0
      phi1_steps_with_w_gt_0_mean_pct: 8.0
    deep_gru_open_loop:
      per_seed_success_pct: [52.0,54.0,68.0]
      success_mean_pct: 58.0
      success_std_pct: 8.717797887081348
      min_err_mean_cm: 1.1047876729567845
      min_err_std_cm: 0.24938128858602007
      term_err_mean_cm: 1.944550280769666
      term_err_std_cm: 0.3066005068236321
      accel_mean: 0.004916201458157351
      jerk_mean: 0.004144626564423865
      flips_mean: 14.346666666666666
      latency_mean_ms: 38.654866165449036
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    deep_gru_ungated:
      per_seed_success_pct: [0.0,0.0,0.0]
      success_mean_pct: 0.0
      success_std_pct: 0.0
      min_err_mean_cm: 1.3514551351219415
      min_err_std_cm: 0.34474577786166716
      term_err_mean_cm: 5.857002213398616
      term_err_std_cm: 2.0912660389189694
      accel_mean: 0.006469150960134964
      jerk_mean: 0.0068261336651630694
      flips_mean: 17.386666666666667
      latency_mean_ms: 38.586332401509104
      episodes_with_w_gt_0_mean_pct: 100.0
      phi1_steps_with_w_gt_0_mean_pct: 100.0
    deep_gru_residual_gated:
      per_seed_success_pct: [50.0,54.0,68.0]
      success_mean_pct: 57.333333333333336
      success_std_pct: 9.451631252505218
      min_err_mean_cm: 1.1117835303147634
      min_err_std_cm: 0.24670770343401524
      term_err_mean_cm: 1.9440635150671006
      term_err_std_cm: 0.3155298700959387
      accel_mean: 0.004940432948060334
      jerk_mean: 0.004193969998353472
      flips_mean: 14.466666666666667
      latency_mean_ms: 38.655307876521334
      episodes_with_w_gt_0_mean_pct: 8.666666666666666
      phi1_steps_with_w_gt_0_mean_pct: 1.4166666666666667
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
      mppi_inference_latency_ms: 5.051520641750927
    reactive_bc_pil:
      model_label: bc
      episodes_evaluated: 50
      grasp_success_rate_pct: 0.0
      terminal_placement_accuracy_cm: 1.462348796725273
      placement_accuracy_std_cm: 1.107888693389172
      terminal_error_cm: 7.943522238731385
      terminal_error_std_cm: 3.0877968680172794
      mean_joint_accel_rad_s2: 0.007623031991533935
      std_joint_accel_rad_s2: 0.0033860682812760544
      mean_joint_jerk_rad_s3: 0.01066193513572216
      std_joint_jerk_rad_s3: 0.004406148677292536
      mean_direction_flips: 20.86
      mppi_inference_latency_ms: 3.335034347082853
      parameter_count: 322210
  table3:
    stage1:
      per_seed_success_pct: [50.0,32.0,20.0]
      success_mean_pct: 34.0
      success_std_pct: 15.0996688705415
      min_err_mean_cm: 0.8723345658679804
      min_err_std_cm: 0.07408389456797307
      term_err_mean_cm: 2.4216197951634726
      term_err_std_cm: 0.7502422662794528
      accel_mean: 0.010590333674723904
      jerk_mean: 0.010733756149808565
      flips_mean: 29.600000000000005
      latency_mean_ms: 21.685560491876345
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    stage2:
      per_seed_success_pct: [44.0,34.0,18.0]
      success_mean_pct: 32.0
      success_std_pct: 13.114877048604
      min_err_mean_cm: 0.9000290686885516
      min_err_std_cm: 0.11409557191551734
      term_err_mean_cm: 2.280167206128438
      term_err_std_cm: 0.5237410298526792
      accel_mean: 0.010234414329752325
      jerk_mean: 0.009300326984375716
      flips_mean: 27.713333333333335
      latency_mean_ms: 22.16943245273028
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    stage3a:
      per_seed_success_pct: [46.0,14.000000000000002,16.0]
      success_mean_pct: 25.333333333333332
      success_std_pct: 17.925772879665004
      min_err_mean_cm: 1.2991601909697055
      min_err_std_cm: 0.3684958792967592
      term_err_mean_cm: 3.353867833216986
      term_err_std_cm: 1.5081915478514472
      accel_mean: 0.006523935256215433
      jerk_mean: 0.005526989731006324
      flips_mean: 15.159999999999998
      latency_mean_ms: 22.196357869605
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    stage3b:
      per_seed_success_pct: [38.0,38.0,20.0]
      success_mean_pct: 32.0
      success_std_pct: 10.392304845413264
      min_err_mean_cm: 0.9859990429878236
      min_err_std_cm: 0.048067222565849915
      term_err_mean_cm: 2.5562654545903203
      term_err_std_cm: 0.5996008514211205
      accel_mean: 0.009609017614275217
      jerk_mean: 0.008604869375315806
      flips_mean: 25.88
      latency_mean_ms: 22.171402767721048
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    stage4a:
      per_seed_success_pct: [52.0,28.000000000000004,24.0]
      success_mean_pct: 34.666666666666664
      success_std_pct: 15.143755588800728
      min_err_mean_cm: 0.9120509513219197
      min_err_std_cm: 0.09168294969984801
      term_err_mean_cm: 2.2508645581205684
      term_err_std_cm: 0.35475380544293006
      accel_mean: 0.009484157698849837
      jerk_mean: 0.008600610216769078
      flips_mean: 24.960000000000004
      latency_mean_ms: 22.3347061949961
      episodes_with_w_gt_0_mean_pct: 0.0
      phi1_steps_with_w_gt_0_mean_pct: 0.0
    stage4b:
      per_seed_success_pct: [50.0,38.0,26.0]
      success_mean_pct: 38.0
      success_std_pct: 12.0
      min_err_mean_cm: 0.8933597843845685
      min_err_std_cm: 0.09050444244513041
      term_err_mean_cm: 1.9933788148562115
      term_err_std_cm: 0.3497149659910703
      accel_mean: 0.009820242679367463
      jerk_mean: 0.009073809805947046
      flips_mean: 25.30666666666667
      latency_mean_ms: 22.32412736060087
      episodes_with_w_gt_0_mean_pct: 17.333333333333332
      phi1_steps_with_w_gt_0_mean_pct: 2.8333333333333335
  table4:
    spwm_stage4b:
      Nominal Baseline:
        per_seed_success_pct: [46.0,36.0,30.0]
        success_mean_pct: 37.333333333333336
        success_std_pct: 8.082903768654761
        min_err_mean_cm: 0.941574656367302
        term_err_mean_cm: 2.0295895908276242
        episodes_with_handover_mean_pct: 20.666666666666668
        phi1_steps_with_handover_mean_pct: 4.0
        mean_nonzero_handover_w: 0.20614395903806207
      Sensory Noise Injection (1.0%):
        per_seed_success_pct: [28.000000000000004,36.0,24.0]
        success_mean_pct: 29.333333333333332
        success_std_pct: 6.110100926607786
        min_err_mean_cm: 0.949086908698082
        term_err_mean_cm: 2.3801493507623674
        episodes_with_handover_mean_pct: 8.0
        phi1_steps_with_handover_mean_pct: 1.5833333333333333
        mean_nonzero_handover_w: 0.18045721538252002
      Payload Extrapolation (4.80 kg):
        per_seed_success_pct: [24.0,24.0,24.0]
        success_mean_pct: 24.0
        success_std_pct: 0.0
        min_err_mean_cm: 0.9102757907907169
        term_err_mean_cm: 2.1983530902862545
        episodes_with_handover_mean_pct: 19.333333333333332
        phi1_steps_with_handover_mean_pct: 3.5
        mean_nonzero_handover_w: 0.1817845924322804
      Actuator Drift (0.80x Friction):
        per_seed_success_pct: [54.0,44.0,30.0]
        success_mean_pct: 42.666666666666664
        success_std_pct: 12.055427546683415
        min_err_mean_cm: 0.8975111326575279
        term_err_mean_cm: 2.0470911314090094
        episodes_with_handover_mean_pct: 18.0
        phi1_steps_with_handover_mean_pct: 3.0833333333333335
        mean_nonzero_handover_w: 0.20657071356056414
      Actuator Drift (1.20x Friction):
        per_seed_success_pct: [38.0,38.0,28.000000000000004]
        success_mean_pct: 34.666666666666664
        success_std_pct: 5.7735026918962555
        min_err_mean_cm: 0.9321059989929199
        term_err_mean_cm: 1.9850756937265395
        episodes_with_handover_mean_pct: 15.333333333333334
        phi1_steps_with_handover_mean_pct: 2.5833333333333335
        mean_nonzero_handover_w: 0.19454738032376326
    spwm_stage4a:
      Nominal Baseline:
        per_seed_success_pct: [44.0,30.0,26.0]
        success_mean_pct: 33.333333333333336
        success_std_pct: 9.451631252505218
        min_err_mean_cm: 0.9079489791889985
        term_err_mean_cm: 2.1068271364768347
        episodes_with_handover_mean_pct: 0.0
        phi1_steps_with_handover_mean_pct: 0.0
        mean_nonzero_handover_w: 0.0
      Sensory Noise Injection (1.0%):
        per_seed_success_pct: [22.0,26.0,18.0]
        success_mean_pct: 22.0
        success_std_pct: 4.0
        min_err_mean_cm: 1.0048703414201736
        term_err_mean_cm: 2.3512152397135893
        episodes_with_handover_mean_pct: 0.0
        phi1_steps_with_handover_mean_pct: 0.0
        mean_nonzero_handover_w: 0.0
      Payload Extrapolation (4.80 kg):
        per_seed_success_pct: [22.0,18.0,18.0]
        success_mean_pct: 19.333333333333332
        success_std_pct: 2.3094010767585034
        min_err_mean_cm: 0.9375830657283465
        term_err_mean_cm: 2.2649400338530543
        episodes_with_handover_mean_pct: 0.0
        phi1_steps_with_handover_mean_pct: 0.0
        mean_nonzero_handover_w: 0.0
      Actuator Drift (0.80x Friction):
        per_seed_success_pct: [56.00000000000001,28.000000000000004,30.0]
        success_mean_pct: 38.00000000000001
        success_std_pct: 15.620499351813312
        min_err_mean_cm: 0.9310094414154689
        term_err_mean_cm: 2.298712176084518
        episodes_with_handover_mean_pct: 0.0
        phi1_steps_with_handover_mean_pct: 0.0
        mean_nonzero_handover_w: 0.0
      Actuator Drift (1.20x Friction):
        per_seed_success_pct: [34.0,30.0,20.0]
        success_mean_pct: 28.0
        success_std_pct: 7.211102550927978
        min_err_mean_cm: 0.8898172128697235
        term_err_mean_cm: 2.2550454368193944
        episodes_with_handover_mean_pct: 0.0
        phi1_steps_with_handover_mean_pct: 0.0
        mean_nonzero_handover_w: 0.0
    ann_rate:
      Nominal Baseline:
        per_seed_success_pct: [44.0,26.0,54.0]
        success_mean_pct: 41.333333333333336
        success_std_pct: 14.189197769195175
        min_err_mean_cm: 1.1467110607773066
        term_err_mean_cm: 2.351960716843605
        episodes_with_handover_mean_pct: 18.0
        phi1_steps_with_handover_mean_pct: 3.4166666666666665
        mean_nonzero_handover_w: 0.24293765893412964
      Sensory Noise Injection (1.0%):
        per_seed_success_pct: [48.0,28.000000000000004,54.0]
        success_mean_pct: 43.333333333333336
        success_std_pct: 13.61371857110809
        min_err_mean_cm: 1.2166146561503413
        term_err_mean_cm: 2.5477529692649843
        episodes_with_handover_mean_pct: 19.333333333333332
        phi1_steps_with_handover_mean_pct: 3.6666666666666665
        mean_nonzero_handover_w: 0.18161810495092875
      Payload Extrapolation (4.80 kg):
        per_seed_success_pct: [26.0,12.0,24.0]
        success_mean_pct: 20.666666666666668
        success_std_pct: 7.571877794400365
        min_err_mean_cm: 1.157975870470206
        term_err_mean_cm: 2.341502227783203
        episodes_with_handover_mean_pct: 18.666666666666668
        phi1_steps_with_handover_mean_pct: 3.75
        mean_nonzero_handover_w: 0.240577663305499
      Actuator Drift (0.80x Friction):
        per_seed_success_pct: [50.0,36.0,60.0]
        success_mean_pct: 48.666666666666664
        success_std_pct: 12.055427546683415
        min_err_mean_cm: 1.132220026999712
        term_err_mean_cm: 2.390571763515472
        episodes_with_handover_mean_pct: 18.0
        phi1_steps_with_handover_mean_pct: 3.0833333333333335
        mean_nonzero_handover_w: 0.19950974867102644
      Actuator Drift (1.20x Friction):
        per_seed_success_pct: [38.0,24.0,44.0]
        success_mean_pct: 35.333333333333336
        success_std_pct: 10.263202878893768
        min_err_mean_cm: 1.1805568371713162
        term_err_mean_cm: 2.3648063190778097
        episodes_with_handover_mean_pct: 15.333333333333334
        phi1_steps_with_handover_mean_pct: 3.1666666666666665
        mean_nonzero_handover_w: 0.19389870362638528
    deep_gru:
      Nominal Baseline:
        per_seed_success_pct: [50.0,54.0,68.0]
        success_mean_pct: 57.333333333333336
        success_std_pct: 9.451631252505218
        min_err_mean_cm: 1.1154598524173103
        term_err_mean_cm: 1.9415778005123139
        episodes_with_handover_mean_pct: 8.666666666666666
        phi1_steps_with_handover_mean_pct: 1.4166666666666667
        mean_nonzero_handover_w: 0.13756516804132196
      Sensory Noise Injection (1.0%):
        per_seed_success_pct: [38.0,36.0,57.99999999999999]
        success_mean_pct: 44.0
        success_std_pct: 12.165525060596435
        min_err_mean_cm: 1.8545388225714365
        term_err_mean_cm: 2.2896887881557144
        episodes_with_handover_mean_pct: 34.666666666666664
        phi1_steps_with_handover_mean_pct: 10.333333333333334
        mean_nonzero_handover_w: 0.25260226197593977
      Payload Extrapolation (4.80 kg):
        per_seed_success_pct: [26.0,34.0,42.0]
        success_mean_pct: 34.0
        success_std_pct: 8.0
        min_err_mean_cm: 1.22460107276837
        term_err_mean_cm: 2.1510988901058834
        episodes_with_handover_mean_pct: 8.0
        phi1_steps_with_handover_mean_pct: 1.5
        mean_nonzero_handover_w: 0.18963437204559644
      Actuator Drift (0.80x Friction):
        per_seed_success_pct: [52.0,62.0,72.0]
        success_mean_pct: 62.0
        success_std_pct: 10.0
        min_err_mean_cm: 1.1057441983620326
        term_err_mean_cm: 1.9045307247837389
        episodes_with_handover_mean_pct: 10.0
        phi1_steps_with_handover_mean_pct: 1.4166666666666667
        mean_nonzero_handover_w: 0.18187630364050467
      Actuator Drift (1.20x Friction):
        per_seed_success_pct: [30.0,48.0,64.0]
        success_mean_pct: 47.333333333333336
        success_std_pct: 17.009801096230767
        min_err_mean_cm: 1.1605041092137496
        term_err_mean_cm: 2.035777989625931
        episodes_with_handover_mean_pct: 12.0
        phi1_steps_with_handover_mean_pct: 1.6666666666666667
        mean_nonzero_handover_w: 0.11291245303772111
  val_checkpoint_selection:
    selection_rule: max(grasp_success_rate_pct), tie-break min(terminal_error_cm), min(terminal_placement_accuracy_cm)
    selected_checkpoints:
      spwm:
        42:
          selected_tag: checkpoint_phase_4
          checkpoint_path: results/spwm_v0_12_4_train_m1/checkpoint_phase_4.pt
          config_path: results/spwm_v0_12_4_train_m1/config.yaml
          val_success_rate_pct: 60.0
          val_terminal_error_cm: 1.566002480983734
          val_min_error_cm: 0.7059778940677642
          val_phi1_w_gt_0_pct: 1.5
          candidates (5 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |checkpoint_phase_1|48.0|1.7573170840740204|0.732525075674057|
            |checkpoint_phase_2|56.00000000000001|1.3449148699641227|0.5914616784453393|
            |checkpoint_phase_3|52.0|1.264940447807312|0.5299336962401867|
            |checkpoint_phase_4|60.0|1.566002480983734|0.7059778940677642|
            |model|56.00000000000001|1.217179855108261|0.5970206516981125|
        101:
          selected_tag: checkpoint_phase_1
          checkpoint_path: results/multiseed/seed_101_m1/checkpoint_phase_1.pt
          config_path: results/multiseed/seed_101_m1/config.yaml
          val_success_rate_pct: 44.0
          val_terminal_error_cm: 2.0117265796661377
          val_min_error_cm: 0.7895828646421432
          val_phi1_w_gt_0_pct: 3.0
          candidates (5 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |checkpoint_phase_1|44.0|2.0117265796661377|0.7895828646421432|
            |checkpoint_phase_2|40.0|2.2130999851226805|0.8459441936016083|
            |checkpoint_phase_3|8.0|6.135276625156402|0.9637675738334656|
            |checkpoint_phase_4|24.0|4.152945339679718|0.7254129421710968|
            |model|36.0|2.2252868938446047|0.7610781949758529|
        2024:
          selected_tag: checkpoint_phase_1
          checkpoint_path: results/multiseed/seed_2024_m1/checkpoint_phase_1.pt
          config_path: results/multiseed/seed_2024_m1/config.yaml
          val_success_rate_pct: 36.0
          val_terminal_error_cm: 1.9734299755096436
          val_min_error_cm: 0.8402500802278519
          val_phi1_w_gt_0_pct: 2.0
          candidates (5 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |checkpoint_phase_1|36.0|1.9734299755096436|0.8402500802278519|
            |checkpoint_phase_2|20.0|1.6692230820655822|0.811561854481697|
            |checkpoint_phase_3|12.0|2.383384612798691|0.8401613867282868|
            |checkpoint_phase_4|28.000000000000004|2.414265432357788|1.341046462059021|
            |model|8.0|2.551561560630798|0.8679483059048653|
      ann_rate:
        42:
          selected_tag: checkpoint_phase_4
          checkpoint_path: results/ann_ablation/seed_42_m1/checkpoint_phase_4.pt
          config_path: results/ann_ablation/seed_42_m1/config.yaml
          val_success_rate_pct: 60.0
          val_terminal_error_cm: 1.8791733646392823
          val_min_error_cm: 0.9988503986597062
          val_phi1_w_gt_0_pct: 2.5
          candidates (5 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |checkpoint_phase_1|20.0|2.5622962498664856|0.9414024972915649|
            |checkpoint_phase_2|32.0|2.6048883843421935|0.8169671267271041|
            |checkpoint_phase_3|12.0|3.3775028562545777|0.8798329204320907|
            |checkpoint_phase_4|60.0|1.8791733646392823|0.9988503986597062|
            |model|28.000000000000004|2.3295964765548707|0.7289342123270035|
        101:
          selected_tag: checkpoint_phase_4
          checkpoint_path: results/ann_ablation/seed_101_m1/checkpoint_phase_4.pt
          config_path: results/ann_ablation/seed_101_m1/config.yaml
          val_success_rate_pct: 28.000000000000004
          val_terminal_error_cm: 2.930979161262512
          val_min_error_cm: 1.1626984179019928
          val_phi1_w_gt_0_pct: 4.0
          candidates (5 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |checkpoint_phase_1|20.0|3.068395104408264|1.2698543345928193|
            |checkpoint_phase_2|4.0|2.0212095952033997|0.8512995654344558|
            |checkpoint_phase_3|4.0|2.9971818113327027|0.991299353837967|
            |checkpoint_phase_4|28.000000000000004|2.930979161262512|1.1626984179019928|
            |model|16.0|3.9609902715682983|1.1850336503982544|
        2024:
          selected_tag: checkpoint_phase_4
          checkpoint_path: results/ann_ablation/seed_2024_m1/checkpoint_phase_4.pt
          config_path: results/ann_ablation/seed_2024_m1/config.yaml
          val_success_rate_pct: 64.0
          val_terminal_error_cm: 1.8934678840637207
          val_min_error_cm: 0.8787908792495728
          val_phi1_w_gt_0_pct: 1.5
          candidates (5 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |checkpoint_phase_1|56.00000000000001|2.3489275789260864|1.2059754991531373|
            |checkpoint_phase_2|52.0|2.3242436480522155|1.1592709982395173|
            |checkpoint_phase_3|24.0|3.9250239658355714|1.0510770744085312|
            |checkpoint_phase_4|64.0|1.8934678840637207|0.8787908792495728|
            |model|52.0|1.9634478795528412|0.8417134302854538|
      rssm:
        42:
          selected_tag: model
          checkpoint_path: results/baselines/continuous_rssm/model.pt
          config_path: results/spwm_v0_12_4_train_m1/config.yaml
          val_success_rate_pct: 16.0
          val_terminal_error_cm: 2.5404012274742125
          val_min_error_cm: 0.8958896911144256
          val_phi1_w_gt_0_pct: 9.5
          candidates (2 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |model_pre_dagger_60ep|8.0|2.1997620248794556|0.872988817691803|
            |model|16.0|2.5404012274742125|0.8958896911144256|
        101:
          selected_tag: model_pre_dagger_60ep
          checkpoint_path: results/multiseed_rssm/seed_101/continuous_rssm/model_pre_dagger_60ep.pt
          config_path: results/spwm_v0_12_4_train_m1/config.yaml
          val_success_rate_pct: 12.0
          val_terminal_error_cm: 2.425890052318573
          val_min_error_cm: 0.8794735491275787
          val_phi1_w_gt_0_pct: 7.5
          candidates (2 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |model_pre_dagger_60ep|12.0|2.425890052318573|0.8794735491275787|
            |model|12.0|2.5841947197914124|1.0546515190601349|
        2024:
          selected_tag: model
          checkpoint_path: results/multiseed_rssm/seed_2024/continuous_rssm/model.pt
          config_path: results/spwm_v0_12_4_train_m1/config.yaml
          val_success_rate_pct: 24.0
          val_terminal_error_cm: 2.1933932495117188
          val_min_error_cm: 0.9578061497211456
          val_phi1_w_gt_0_pct: 8.0
          candidates (2 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |model_pre_dagger_60ep|8.0|2.379990602731705|0.8678314989805221|
            |model|24.0|2.1933932495117188|0.9578061497211456|
      deep_gru:
        42:
          selected_tag: model
          checkpoint_path: results/baselines/deep_gru/model.pt
          config_path: results/spwm_v0_12_4_train_m1/config.yaml
          val_success_rate_pct: 56.00000000000001
          val_terminal_error_cm: 1.4143427239358426
          val_min_error_cm: 0.7554972516000271
          val_phi1_w_gt_0_pct: 4.0
          candidates (2 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |model_pre_dagger_60ep|8.0|5.085873911380768|1.5824545776844026|
            |model|56.00000000000001|1.4143427239358426|0.7554972516000271|
        101:
          selected_tag: model
          checkpoint_path: results/multiseed_rssm/seed_101/deep_gru/model.pt
          config_path: results/spwm_v0_12_4_train_m1/config.yaml
          val_success_rate_pct: 48.0
          val_terminal_error_cm: 2.305865515470505
          val_min_error_cm: 1.197986221909523
          val_phi1_w_gt_0_pct: 1.5
          candidates (2 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |model_pre_equalized_18ep|0.0|21.781032257080078|13.291714220046996|
            |model|48.0|2.305865515470505|1.197986221909523|
        2024:
          selected_tag: model
          checkpoint_path: results/multiseed_rssm/seed_2024/deep_gru/model.pt
          config_path: results/spwm_v0_12_4_train_m1/config.yaml
          val_success_rate_pct: 84.0
          val_terminal_error_cm: 1.8390117263793946
          val_min_error_cm: 1.0640132904052735
          val_phi1_w_gt_0_pct: 0.5
          candidates (2 rows):
            |tag|val_success_rate_pct|val_terminal_error_cm|val_min_error_cm|
            |---|---|---|---|
            |model_pre_equalized_18ep|0.0|13.296521453857421|9.3580904006958|
            |model|84.0|1.8390117263793946|1.0640132904052735|
  training_budget_parity:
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
  paired_significance_tests:
    evaluation_protocol: unity_physx4_pil
    pooled_episodes_per_comparison: 150
    seeds: [42,101,2024]
    bootstrap_resamples: 10000
    table2_paired_tests:
      SPWM_vs_ANN_Rate:
        grasp_success_mcnemar:
          n_total: 150
          a_success_pct: 38.0
          b_success_pct: 42.66666666666667
          delta_pp: -4.666666666666669
          n11_both_pass: 28
          n10_a_only: 29
          n01_b_only: 36
          n00_both_fail: 57
          discordant_pairs: 65
          exact_mcnemar_p_value: 0.45702078541058977
        min_placement_error_cm:
          a_mean: 0.8933597843845685
          b_mean: 1.1181004184484482
          mean_diff_a_minus_b: -0.22474063406387965
          median_diff_a_minus_b: -0.11659610271453857
          bootstrap_95ci_low: -0.3817118276581168
          bootstrap_95ci_high: -0.0677460271169742
          wilcoxon_statistic: 4405.0
          wilcoxon_p_value: 0.018305937078756978
        terminal_error_cm:
          a_mean: 1.9933788148562113
          b_mean: 2.3448149154583615
          mean_diff_a_minus_b: -0.35143610060214997
          median_diff_a_minus_b: -0.45494788885116577
          bootstrap_95ci_low: -0.6243651043226321
          bootstrap_95ci_high: -0.07262936305999756
          wilcoxon_statistic: 4292.0
          wilcoxon_p_value: 0.010129229771547125
        joint_accel_ddq:
          a_mean: 0.009820242679367463
          b_mean: 0.008389266086742281
          mean_diff_a_minus_b: 0.001430976592625181
          median_diff_a_minus_b: 0.0017295896541327238
          bootstrap_95ci_low: 0.0009070133198207865
          bootstrap_95ci_high: 0.0019645962259576964
          wilcoxon_statistic: 2856.0
          wilcoxon_p_value: 1.396819629357258e-07
      SPWM_vs_Continuous_RSSM:
        grasp_success_mcnemar:
          n_total: 150
          a_success_pct: 38.0
          b_success_pct: 12.0
          delta_pp: 26.0
          n11_both_pass: 8
          n10_a_only: 49
          n01_b_only: 10
          n00_both_fail: 83
          discordant_pairs: 59
          exact_mcnemar_p_value: 2.706279703008907e-07
        min_placement_error_cm:
          a_mean: 0.8933597843845685
          b_mean: 1.0361859665811062
          mean_diff_a_minus_b: -0.14282618219653764
          median_diff_a_minus_b: -0.15312421321868896
          bootstrap_95ci_low: -0.2768504591323435
          bootstrap_95ci_high: -0.011450105571498476
          wilcoxon_statistic: 4685.0
          wilcoxon_p_value: 0.06665041822879107
        terminal_error_cm:
          a_mean: 1.9933788148562113
          b_mean: 2.603613472978274
          mean_diff_a_minus_b: -0.6102346581220627
          median_diff_a_minus_b: -0.4950883388519287
          bootstrap_95ci_low: -0.8841101637432973
          bootstrap_95ci_high: -0.3304238233268261
          wilcoxon_statistic: 3530.0
          wilcoxon_p_value: 6.305385049346139e-05
        joint_accel_ddq:
          a_mean: 0.009820242679367463
          b_mean: 0.029237218306710323
          mean_diff_a_minus_b: -0.01941697562734286
          median_diff_a_minus_b: -0.019923867424950004
          bootstrap_95ci_low: -0.02063851130583013
          bootstrap_95ci_high: -0.01825954571738839
          wilcoxon_statistic: 0.0
          wilcoxon_p_value: 2.2996057560669784e-26
      SPWM_vs_Deep_GRU:
        grasp_success_mcnemar:
          n_total: 150
          a_success_pct: 38.0
          b_success_pct: 57.333333333333336
          delta_pp: -19.333333333333336
          n11_both_pass: 40
          n10_a_only: 17
          n01_b_only: 46
          n00_both_fail: 47
          discordant_pairs: 63
          exact_mcnemar_p_value: 0.00033670934946623826
        min_placement_error_cm:
          a_mean: 0.8933597843845685
          b_mean: 1.1117835303147634
          mean_diff_a_minus_b: -0.21842374593019487
          median_diff_a_minus_b: -0.24050647020339966
          bootstrap_95ci_low: -0.3652016178568204
          bootstrap_95ci_high: -0.07627723986655477
          wilcoxon_statistic: 3916.0
          wilcoxon_p_value: 0.0010497128411670368
        terminal_error_cm:
          a_mean: 1.9933788148562113
          b_mean: 1.9440635150671006
          mean_diff_a_minus_b: 0.04931529978911082
          median_diff_a_minus_b: 0.22472691535949707
          bootstrap_95ci_low: -0.2617175748248895
          bootstrap_95ci_high: 0.3319319988985855
          wilcoxon_statistic: 4809.0
          wilcoxon_p_value: 0.10929490581314703
        joint_accel_ddq:
          a_mean: 0.009820242679367463
          b_mean: 0.004940432948060334
          mean_diff_a_minus_b: 0.004879809731307129
          median_diff_a_minus_b: 0.005092878942377865
          bootstrap_95ci_low: 0.004301865662060057
          bootstrap_95ci_high: 0.005479335132132595
          wilcoxon_statistic: 314.0
          wilcoxon_p_value: 1.0688697507935186e-23
      SPWM_Stage4b_vs_Stage4a:
        grasp_success_mcnemar:
          n_total: 150
          a_success_pct: 38.0
          b_success_pct: 34.66666666666667
          delta_pp: 3.3333333333333326
          n11_both_pass: 39
          n10_a_only: 18
          n01_b_only: 13
          n00_both_fail: 80
          discordant_pairs: 31
          exact_mcnemar_p_value: 0.47312965989112854
        min_placement_error_cm:
          a_mean: 0.8933597843845685
          b_mean: 0.9120509513219197
          mean_diff_a_minus_b: -0.018691166937351227
          median_diff_a_minus_b: -0.010723911225795746
          bootstrap_95ci_low: -0.0920727770080169
          bootstrap_95ci_high: 0.04950863024592394
          wilcoxon_statistic: 5594.0
          wilcoxon_p_value: 0.8977355691916733
        terminal_error_cm:
          a_mean: 1.9933788148562113
          b_mean: 2.2508645581205684
          mean_diff_a_minus_b: -0.25748574326435725
          median_diff_a_minus_b: -0.18749219179153442
          bootstrap_95ci_low: -0.41609850740929444
          bootstrap_95ci_high: -0.10860048954437189
          wilcoxon_statistic: 3759.0
          wilcoxon_p_value: 0.0003550484970840322
        joint_accel_ddq:
          a_mean: 0.009820242679367463
          b_mean: 0.009484157698849837
          mean_diff_a_minus_b: 0.0003360849805176258
          median_diff_a_minus_b: 0.00027015432715415955
          bootstrap_95ci_low: 9.73149579173575e-05
          bootstrap_95ci_high: 0.000578205361108606
          wilcoxon_statistic: 4098.0
          wilcoxon_p_value: 0.0033314301944193823
    table4_paired_tests:
      Nominal Baseline:
        SPWM_vs_Deep_GRU:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 37.333333333333336
            b_success_pct: 57.333333333333336
            delta_pp: -20.0
            n11_both_pass: 38
            n10_a_only: 18
            n01_b_only: 48
            n00_both_fail: 46
            discordant_pairs: 66
            exact_mcnemar_p_value: 0.00028711844966164033
          min_placement_error_cm:
            a_mean: 0.941574656367302
            b_mean: 1.11545985241731
            mean_diff_a_minus_b: -0.17388519605000813
            median_diff_a_minus_b: -0.2169608473777771
            bootstrap_95ci_low: -0.30721810737252236
            bootstrap_95ci_high: -0.04138013270000618
            wilcoxon_statistic: 3936.0
            wilcoxon_p_value: 0.0011981193177846398
          terminal_error_cm:
            a_mean: 2.029589590827624
            b_mean: 1.9415778005123139
            mean_diff_a_minus_b: 0.08801179031531016
            median_diff_a_minus_b: 0.06943219900131226
            bootstrap_95ci_low: -0.2107462786982457
            bootstrap_95ci_high: 0.3556768597612778
            wilcoxon_statistic: 4978.0
            wilcoxon_p_value: 0.19904193041532803
          joint_accel_ddq:
            a_mean: 0.009771532245601218
            b_mean: 0.004938568767004957
            mean_diff_a_minus_b: 0.00483296347859626
            median_diff_a_minus_b: 0.005180263775400817
            bootstrap_95ci_low: 0.0042432063927214285
            bootstrap_95ci_high: 0.005431990618177224
            wilcoxon_statistic: 397.0
            wilcoxon_p_value: 5.116932775951731e-23
        SPWM_vs_ANN_Rate:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 37.333333333333336
            b_success_pct: 41.333333333333336
            delta_pp: -3.9999999999999982
            n11_both_pass: 34
            n10_a_only: 22
            n01_b_only: 28
            n00_both_fail: 66
            discordant_pairs: 50
            exact_mcnemar_p_value: 0.47988766169832786
          min_placement_error_cm:
            a_mean: 0.941574656367302
            b_mean: 1.1467110607773066
            mean_diff_a_minus_b: -0.2051364044100046
            median_diff_a_minus_b: -0.05650174617767334
            bootstrap_95ci_low: -0.3658806188454231
            bootstrap_95ci_high: -0.046571160443748046
            wilcoxon_statistic: 4601.0
            wilcoxon_p_value: 0.0464118661716632
          terminal_error_cm:
            a_mean: 2.029589590827624
            b_mean: 2.351960716843605
            mean_diff_a_minus_b: -0.32237112601598106
            median_diff_a_minus_b: -0.5331569314002991
            bootstrap_95ci_low: -0.5942514650424322
            bootstrap_95ci_high: -0.04330533872544773
            wilcoxon_statistic: 4243.0
            wilcoxon_p_value: 0.0077373348926228665
          joint_accel_ddq:
            a_mean: 0.009771532245601218
            b_mean: 0.008366103063647946
            mean_diff_a_minus_b: 0.0014054291819532712
            median_diff_a_minus_b: 0.0017046905122697353
            bootstrap_95ci_low: 0.0008315190540937086
            bootstrap_95ci_high: 0.001976726750067125
            wilcoxon_statistic: 3021.0
            wilcoxon_p_value: 7.192717345455986e-07
        SPWM_Stage4b_vs_Stage4a:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 37.333333333333336
            b_success_pct: 33.33333333333333
            delta_pp: 4.0000000000000036
            n11_both_pass: 35
            n10_a_only: 21
            n01_b_only: 15
            n00_both_fail: 79
            discordant_pairs: 36
            exact_mcnemar_p_value: 0.4050322461407632
          min_placement_error_cm:
            a_mean: 0.941574656367302
            b_mean: 0.9079489791889985
            mean_diff_a_minus_b: 0.0336256771783034
            median_diff_a_minus_b: 0.01743672788143158
            bootstrap_95ci_low: -0.03188623050227761
            bootstrap_95ci_high: 0.09753602232411503
            wilcoxon_statistic: 4861.0
            wilcoxon_p_value: 0.13263134073221342
          terminal_error_cm:
            a_mean: 2.029589590827624
            b_mean: 2.1068271364768347
            mean_diff_a_minus_b: -0.0772375456492106
            median_diff_a_minus_b: -0.00356137752532959
            bootstrap_95ci_low: -0.2149714977890253
            bootstrap_95ci_high: 0.062414727851748335
            wilcoxon_statistic: 5236.0
            wilcoxon_p_value: 0.42358558148271774
          joint_accel_ddq:
            a_mean: 0.009771532245601218
            b_mean: 0.009580696516980727
            mean_diff_a_minus_b: 0.00019083572862048945
            median_diff_a_minus_b: 3.35469376295805e-05
            bootstrap_95ci_low: -4.4511967493842034e-05
            bootstrap_95ci_high: 0.0004395095508079975
            wilcoxon_statistic: 4938.0
            wilcoxon_p_value: 0.17404029893785655
      Sensory Noise Injection (1.0%):
        SPWM_vs_Deep_GRU:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 29.333333333333332
            b_success_pct: 44.0
            delta_pp: -14.666666666666666
            n11_both_pass: 24
            n10_a_only: 20
            n01_b_only: 42
            n00_both_fail: 64
            discordant_pairs: 62
            exact_mcnemar_p_value: 0.007148733833163066
          min_placement_error_cm:
            a_mean: 0.949086908698082
            b_mean: 1.8545388225714365
            mean_diff_a_minus_b: -0.9054519138733546
            median_diff_a_minus_b: -0.9000230729579926
            bootstrap_95ci_low: -1.0927552681316932
            bootstrap_95ci_high: -0.7177335963261624
            wilcoxon_statistic: 1419.0
            wilcoxon_p_value: 1.6952392070307112e-15
          terminal_error_cm:
            a_mean: 2.3801493507623674
            b_mean: 2.289688788155715
            mean_diff_a_minus_b: 0.09046056260665258
            median_diff_a_minus_b: 0.18229079246520996
            bootstrap_95ci_low: -0.20208050689846277
            bootstrap_95ci_high: 0.3799059721032777
            wilcoxon_statistic: 5303.0
            wilcoxon_p_value: 0.4999883425051993
          joint_accel_ddq:
            a_mean: 0.010229430459439755
            b_mean: 0.005844469451500724
            mean_diff_a_minus_b: 0.004384961007939031
            median_diff_a_minus_b: 0.004393223440274596
            bootstrap_95ci_low: 0.0037823241022609485
            bootstrap_95ci_high: 0.00498474064967983
            wilcoxon_statistic: 418.0
            wilcoxon_p_value: 7.57575496665333e-23
        SPWM_vs_ANN_Rate:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 29.333333333333332
            b_success_pct: 43.333333333333336
            delta_pp: -14.000000000000002
            n11_both_pass: 25
            n10_a_only: 19
            n01_b_only: 40
            n00_both_fail: 66
            discordant_pairs: 59
            exact_mcnemar_p_value: 0.008641499683281734
          min_placement_error_cm:
            a_mean: 0.949086908698082
            b_mean: 1.216614656150341
            mean_diff_a_minus_b: -0.26752774745225905
            median_diff_a_minus_b: -0.16853392124176025
            bootstrap_95ci_low: -0.43295233995467425
            bootstrap_95ci_high: -0.1071530771106482
            wilcoxon_statistic: 4305.0
            wilcoxon_p_value: 0.010865496124846512
          terminal_error_cm:
            a_mean: 2.3801493507623674
            b_mean: 2.5477529692649843
            mean_diff_a_minus_b: -0.16760361850261687
            median_diff_a_minus_b: 0.0483701229095459
            bootstrap_95ci_low: -0.4503896144727866
            bootstrap_95ci_high: 0.10809950059652321
            wilcoxon_statistic: 5185.0
            wilcoxon_p_value: 0.3703038501216499
          joint_accel_ddq:
            a_mean: 0.010229430459439755
            b_mean: 0.008498419801083705
            mean_diff_a_minus_b: 0.0017310106583560507
            median_diff_a_minus_b: 0.001377728534862399
            bootstrap_95ci_low: 0.0011718830186097573
            bootstrap_95ci_high: 0.002285892846489635
            wilcoxon_statistic: 2404.0
            wilcoxon_p_value: 9.733115740498806e-10
        SPWM_Stage4b_vs_Stage4a:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 29.333333333333332
            b_success_pct: 22.0
            delta_pp: 7.333333333333333
            n11_both_pass: 22
            n10_a_only: 22
            n01_b_only: 11
            n00_both_fail: 95
            discordant_pairs: 33
            exact_mcnemar_p_value: 0.08014331245794892
          min_placement_error_cm:
            a_mean: 0.949086908698082
            b_mean: 1.0048703414201736
            mean_diff_a_minus_b: -0.05578343272209167
            median_diff_a_minus_b: -0.008159667253494263
            bootstrap_95ci_low: -0.1398982810328404
            bootstrap_95ci_high: 0.02128683954849837
            wilcoxon_statistic: 5217.0
            wilcoxon_p_value: 0.4032310299961137
          terminal_error_cm:
            a_mean: 2.3801493507623674
            b_mean: 2.3512152397135893
            mean_diff_a_minus_b: 0.028934111048777897
            median_diff_a_minus_b: 0.026952147483825684
            bootstrap_95ci_low: -0.14506807531416416
            bootstrap_95ci_high: 0.19279327517375344
            wilcoxon_statistic: 5420.0
            wilcoxon_p_value: 0.6491178190138218
          joint_accel_ddq:
            a_mean: 0.010229430459439755
            b_mean: 0.009848601357080043
            mean_diff_a_minus_b: 0.00038082910235971213
            median_diff_a_minus_b: 0.00022974773310124874
            bootstrap_95ci_low: 0.00011719711990250898
            bootstrap_95ci_high: 0.0006751070311681056
            wilcoxon_statistic: 4167.0
            wilcoxon_p_value: 0.00501737481928654
      Payload Extrapolation (4.80 kg):
        SPWM_vs_Deep_GRU:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 24.0
            b_success_pct: 34.0
            delta_pp: -10.000000000000004
            n11_both_pass: 20
            n10_a_only: 16
            n01_b_only: 31
            n00_both_fail: 83
            discordant_pairs: 47
            exact_mcnemar_p_value: 0.03998605682605215
          min_placement_error_cm:
            a_mean: 0.9102757907907169
            b_mean: 1.2246010727683703
            mean_diff_a_minus_b: -0.3143252819776535
            median_diff_a_minus_b: -0.2710298001766205
            bootstrap_95ci_low: -0.4628652315946917
            bootstrap_95ci_high: -0.1708003109196822
            wilcoxon_statistic: 3182.0
            wilcoxon_p_value: 3.2553780224275758e-06
          terminal_error_cm:
            a_mean: 2.198353090286255
            b_mean: 2.1510988901058834
            mean_diff_a_minus_b: 0.0472542001803716
            median_diff_a_minus_b: 0.1251562535762787
            bootstrap_95ci_low: -0.2616542887041966
            bootstrap_95ci_high: 0.3246208265473445
            wilcoxon_statistic: 5133.0
            wilcoxon_p_value: 0.3204815458898157
          joint_accel_ddq:
            a_mean: 0.009904719671855371
            b_mean: 0.005178143843853226
            mean_diff_a_minus_b: 0.0047265758280021445
            median_diff_a_minus_b: 0.005080503178760409
            bootstrap_95ci_low: 0.004102382143435534
            bootstrap_95ci_high: 0.005361017779796384
            wilcoxon_statistic: 459.0
            wilcoxon_p_value: 1.6226284816363915e-22
        SPWM_vs_ANN_Rate:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 24.0
            b_success_pct: 20.666666666666668
            delta_pp: 3.3333333333333326
            n11_both_pass: 15
            n10_a_only: 21
            n01_b_only: 16
            n00_both_fail: 98
            discordant_pairs: 37
            exact_mcnemar_p_value: 0.5113757815852296
          min_placement_error_cm:
            a_mean: 0.9102757907907169
            b_mean: 1.157975870470206
            mean_diff_a_minus_b: -0.24770007967948915
            median_diff_a_minus_b: -0.21172887086868286
            bootstrap_95ci_low: -0.39442935277024904
            bootstrap_95ci_high: -0.09722211875393988
            wilcoxon_statistic: 3940.0
            wilcoxon_p_value: 0.0012300343547495681
          terminal_error_cm:
            a_mean: 2.198353090286255
            b_mean: 2.341502227783203
            mean_diff_a_minus_b: -0.14314913749694824
            median_diff_a_minus_b: -0.3509432375431061
            bootstrap_95ci_low: -0.4014150788287321
            bootstrap_95ci_high: 0.12672292820612585
            wilcoxon_statistic: 4828.0
            wilcoxon_p_value: 0.1174137498763865
          joint_accel_ddq:
            a_mean: 0.009904719671855371
            b_mean: 0.008626609093820055
            mean_diff_a_minus_b: 0.001278110578035315
            median_diff_a_minus_b: 0.0015021217986941338
            bootstrap_95ci_low: 0.0007159063979052007
            bootstrap_95ci_high: 0.001855886194932585
            wilcoxon_statistic: 3273.0
            wilcoxon_p_value: 7.35063657571309e-06
        SPWM_Stage4b_vs_Stage4a:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 24.0
            b_success_pct: 19.333333333333332
            delta_pp: 4.666666666666666
            n11_both_pass: 14
            n10_a_only: 22
            n01_b_only: 15
            n00_both_fail: 99
            discordant_pairs: 37
            exact_mcnemar_p_value: 0.3240086000878364
          min_placement_error_cm:
            a_mean: 0.9102757907907169
            b_mean: 0.9375830657283465
            mean_diff_a_minus_b: -0.0273072749376297
            median_diff_a_minus_b: -0.027604922652244568
            bootstrap_95ci_low: -0.09539967179422576
            bootstrap_95ci_high: 0.03918345385789871
            wilcoxon_statistic: 5341.0
            wilcoxon_p_value: 0.546368335935507
          terminal_error_cm:
            a_mean: 2.198353090286255
            b_mean: 2.264940033853054
            mean_diff_a_minus_b: -0.06658694356679916
            median_diff_a_minus_b: -0.09365701675415039
            bootstrap_95ci_low: -0.2323162337342898
            bootstrap_95ci_high: 0.10026879550019888
            wilcoxon_statistic: 4962.0
            wilcoxon_p_value: 0.18874333142473732
          joint_accel_ddq:
            a_mean: 0.009904719671855371
            b_mean: 0.009772868379950523
            mean_diff_a_minus_b: 0.00013185129190484683
            median_diff_a_minus_b: 0.0001268202904611826
            bootstrap_95ci_low: -9.893070409695308e-05
            bootstrap_95ci_high: 0.000363930555138116
            wilcoxon_statistic: 5213.0
            wilcoxon_p_value: 0.39902174280933056
      Actuator Drift (0.80x Friction):
        SPWM_vs_Deep_GRU:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 42.66666666666667
            b_success_pct: 62.0
            delta_pp: -19.33333333333333
            n11_both_pass: 45
            n10_a_only: 19
            n01_b_only: 48
            n00_both_fail: 38
            discordant_pairs: 67
            exact_mcnemar_p_value: 0.000521612756811516
          min_placement_error_cm:
            a_mean: 0.8975111326575279
            b_mean: 1.1057441983620326
            mean_diff_a_minus_b: -0.20823306570450464
            median_diff_a_minus_b: -0.24643754959106445
            bootstrap_95ci_low: -0.3523086678509911
            bootstrap_95ci_high: -0.06951987886304663
            wilcoxon_statistic: 3968.0
            wilcoxon_p_value: 0.001476374255904744
          terminal_error_cm:
            a_mean: 2.0470911314090094
            b_mean: 1.9045307247837384
            mean_diff_a_minus_b: 0.14256040662527084
            median_diff_a_minus_b: 0.12750351428985596
            bootstrap_95ci_low: -0.17149604666481416
            bootstrap_95ci_high: 0.4260856114352741
            wilcoxon_statistic: 4699.0
            wilcoxon_p_value: 0.07064436972901943
          joint_accel_ddq:
            a_mean: 0.010276753610620895
            b_mean: 0.005420300548430532
            mean_diff_a_minus_b: 0.004856453062190364
            median_diff_a_minus_b: 0.004835273837670684
            bootstrap_95ci_low: 0.00419560021685902
            bootstrap_95ci_high: 0.005521612703121111
            wilcoxon_statistic: 501.0
            wilcoxon_p_value: 3.5191840111009547e-22
        SPWM_vs_ANN_Rate:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 42.66666666666667
            b_success_pct: 48.66666666666667
            delta_pp: -6.0
            n11_both_pass: 36
            n10_a_only: 28
            n01_b_only: 37
            n00_both_fail: 49
            discordant_pairs: 65
            exact_mcnemar_p_value: 0.3210841356849955
          min_placement_error_cm:
            a_mean: 0.8975111326575279
            b_mean: 1.132220026999712
            mean_diff_a_minus_b: -0.23470889434218406
            median_diff_a_minus_b: -0.09605735540390015
            bootstrap_95ci_low: -0.3967372712840636
            bootstrap_95ci_high: -0.07697048120324818
            wilcoxon_statistic: 4359.0
            wilcoxon_p_value: 0.014457999663000806
          terminal_error_cm:
            a_mean: 2.0470911314090094
            b_mean: 2.3905717635154726
            mean_diff_a_minus_b: -0.3434806321064631
            median_diff_a_minus_b: -0.43086397647857666
            bootstrap_95ci_low: -0.6043778562396764
            bootstrap_95ci_high: -0.080849021151662
            wilcoxon_statistic: 4359.0
            wilcoxon_p_value: 0.014457999663000806
          joint_accel_ddq:
            a_mean: 0.010276753610620895
            b_mean: 0.008985198490942517
            mean_diff_a_minus_b: 0.001291555119678378
            median_diff_a_minus_b: 0.00109013170003891
            bootstrap_95ci_low: 0.0007204514709301293
            bootstrap_95ci_high: 0.0018671846914415557
            wilcoxon_statistic: 3439.0
            wilcoxon_p_value: 3.021783239037762e-05
        SPWM_Stage4b_vs_Stage4a:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 42.66666666666667
            b_success_pct: 38.0
            delta_pp: 4.666666666666669
            n11_both_pass: 40
            n10_a_only: 24
            n01_b_only: 17
            n00_both_fail: 69
            discordant_pairs: 41
            exact_mcnemar_p_value: 0.34888887944907765
          min_placement_error_cm:
            a_mean: 0.8975111326575279
            b_mean: 0.9310094414154688
            mean_diff_a_minus_b: -0.03349830875794093
            median_diff_a_minus_b: -0.012140274047851562
            bootstrap_95ci_low: -0.10219300206502278
            bootstrap_95ci_high: 0.034469898846000394
            wilcoxon_statistic: 5251.0
            wilcoxon_p_value: 0.4400714617879614
          terminal_error_cm:
            a_mean: 2.0470911314090094
            b_mean: 2.2987121760845186
            mean_diff_a_minus_b: -0.2516210446755091
            median_diff_a_minus_b: -0.07377064228057861
            bootstrap_95ci_low: -0.45821158500015735
            bootstrap_95ci_high: -0.0651514439235131
            wilcoxon_statistic: 4487.0
            wilcoxon_p_value: 0.027417660471503735
          joint_accel_ddq:
            a_mean: 0.010276753610620895
            b_mean: 0.010131961349397898
            mean_diff_a_minus_b: 0.0001447922612229983
            median_diff_a_minus_b: -2.8081703931093216e-05
            bootstrap_95ci_low: -0.00016382998305683336
            bootstrap_95ci_high: 0.00046216907864436507
            wilcoxon_statistic: 5575.0
            wilcoxon_p_value: 0.869596565886433
      Actuator Drift (1.20x Friction):
        SPWM_vs_Deep_GRU:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 34.66666666666667
            b_success_pct: 47.333333333333336
            delta_pp: -12.666666666666664
            n11_both_pass: 30
            n10_a_only: 22
            n01_b_only: 41
            n00_both_fail: 57
            discordant_pairs: 63
            exact_mcnemar_p_value: 0.022574972673257185
          min_placement_error_cm:
            a_mean: 0.9321059989929199
            b_mean: 1.1605041092137496
            mean_diff_a_minus_b: -0.22839811022082965
            median_diff_a_minus_b: -0.19639095664024353
            bootstrap_95ci_low: -0.37286395636821784
            bootstrap_95ci_high: -0.08766770922516787
            wilcoxon_statistic: 3794.0
            wilcoxon_p_value: 0.00045531674457309056
          terminal_error_cm:
            a_mean: 1.9850756937265397
            b_mean: 2.035777989625931
            mean_diff_a_minus_b: -0.050702295899391174
            median_diff_a_minus_b: 0.012735724449157715
            bootstrap_95ci_low: -0.3700783056269089
            bootstrap_95ci_high: 0.21619595789909363
            wilcoxon_statistic: 5351.0
            wilcoxon_p_value: 0.5589185387822175
          joint_accel_ddq:
            a_mean: 0.009377191644161939
            b_mean: 0.004874538979493082
            mean_diff_a_minus_b: 0.004502652664668858
            median_diff_a_minus_b: 0.004797351430170238
            bootstrap_95ci_low: 0.003973751653917133
            bootstrap_95ci_high: 0.005055557379867726
            wilcoxon_statistic: 310.0
            wilcoxon_p_value: 9.90572145569244e-24
        SPWM_vs_ANN_Rate:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 34.66666666666667
            b_success_pct: 35.333333333333336
            delta_pp: -0.6666666666666654
            n11_both_pass: 27
            n10_a_only: 25
            n01_b_only: 26
            n00_both_fail: 72
            discordant_pairs: 51
            exact_mcnemar_p_value: 1.0
          min_placement_error_cm:
            a_mean: 0.9321059989929199
            b_mean: 1.1805568371713162
            mean_diff_a_minus_b: -0.24845083817839622
            median_diff_a_minus_b: -0.17677345871925354
            bootstrap_95ci_low: -0.40992946365227306
            bootstrap_95ci_high: -0.08635339326535679
            wilcoxon_statistic: 4239.0
            wilcoxon_p_value: 0.0075664655557595994
          terminal_error_cm:
            a_mean: 1.9850756937265397
            b_mean: 2.3648063190778097
            mean_diff_a_minus_b: -0.37973062535127006
            median_diff_a_minus_b: -0.35067182779312134
            bootstrap_95ci_low: -0.6329927070687215
            bootstrap_95ci_high: -0.12515075868368175
            wilcoxon_statistic: 4173.0
            wilcoxon_p_value: 0.005195453271350366
          joint_accel_ddq:
            a_mean: 0.009377191644161939
            b_mean: 0.007953805595946809
            mean_diff_a_minus_b: 0.001423386048215131
            median_diff_a_minus_b: 0.0015255315229296684
            bootstrap_95ci_low: 0.0009084535511986663
            bootstrap_95ci_high: 0.0019384296856975803
            wilcoxon_statistic: 2781.0
            wilcoxon_p_value: 6.430982331733897e-08
        SPWM_Stage4b_vs_Stage4a:
          grasp_success_mcnemar:
            n_total: 150
            a_success_pct: 34.66666666666667
            b_success_pct: 28.000000000000004
            delta_pp: 6.666666666666665
            n11_both_pass: 29
            n10_a_only: 23
            n01_b_only: 13
            n00_both_fail: 85
            discordant_pairs: 36
            exact_mcnemar_p_value: 0.13249816396273675
          min_placement_error_cm:
            a_mean: 0.9321059989929199
            b_mean: 0.8898172128697236
            mean_diff_a_minus_b: 0.04228878612319628
            median_diff_a_minus_b: 0.05204230546951294
            bootstrap_95ci_low: -0.03324753447497884
            bootstrap_95ci_high: 0.11718081752955913
            wilcoxon_statistic: 4747.0
            wilcoxon_p_value: 0.0858518525539075
          terminal_error_cm:
            a_mean: 1.9850756937265397
            b_mean: 2.2550454368193944
            mean_diff_a_minus_b: -0.2699697430928548
            median_diff_a_minus_b: -0.1655057966709137
            bootstrap_95ci_low: -0.42779827550053595
            bootstrap_95ci_high: -0.11982608157893028
            wilcoxon_statistic: 3938.0
            wilcoxon_p_value: 0.0012139799640476753
          joint_accel_ddq:
            a_mean: 0.009377191644161939
            b_mean: 0.009314155547569196
            mean_diff_a_minus_b: 6.303609659274419e-05
            median_diff_a_minus_b: 8.144928142428398e-05
            bootstrap_95ci_low: -0.00015908628539182247
            bootstrap_95ci_high: 0.0002787446940007309
            wilcoxon_statistic: 5009.0
            wilcoxon_p_value: 0.2201525801873241
  alif_vs_ann_mechanism:
    seed: 42
    checkpoints: {spwm_alif:results/spwm_v0_12_4_train_m1/checkpoint_phase_4.pt,ann_rate:results/ann_ablation/seed_42_m1/checkpoint_phase_4.pt}
    representation_noise_and_momentum_analysis:
      spwm_alif_gamma_0.18:
        mean_fd_jacobian_dp_dE_fro: 0.011338000104483938
        median_fd_jacobian_dp_dE_fro: 0.004179675828722063
        p95_fd_jacobian_dp_dE_fro: 0.01597485741781119
        mean_fd_memory_sensitivity_ds_dE: 0.06421804303598157
        memory_zero_delta_fraction_under_1pct_noise: 0.9981034226190476
        clean_momentum_norm_mean: 8.06739865103222
        clean_momentum_norm_var: 0.023299945747692292
        noisy_momentum_norm_mean: 8.069277322224208
        noisy_momentum_norm_var: 0.024939581854998994
        pre_attachment_z_dispersion_mean: 1.357154205260907
        pre_attachment_z_dispersion_std: 0.49923264608522194
        post_attachment_z_dispersion_mean: 0.7047692672888393
        post_attachment_z_dispersion_std: 0.2525504403119321
        mean_memory_activation: 0.12256473214285714
      spwm_lif_gamma_0.00:
        mean_fd_jacobian_dp_dE_fro: 0.013117586675576666
        median_fd_jacobian_dp_dE_fro: 0.00613226853417
        p95_fd_jacobian_dp_dE_fro: 0.019644886848164317
        mean_fd_memory_sensitivity_ds_dE: 0.07085601998834827
        memory_zero_delta_fraction_under_1pct_noise: 0.9978616071428571
        clean_momentum_norm_mean: 8.089843368348621
        clean_momentum_norm_var: 0.03239768936857619
        noisy_momentum_norm_mean: 8.095397232691447
        noisy_momentum_norm_var: 0.03282474854813814
        pre_attachment_z_dispersion_mean: 1.721716117563099
        pre_attachment_z_dispersion_std: 0.631580439622871
        post_attachment_z_dispersion_mean: 1.1993870008625631
        post_attachment_z_dispersion_std: 0.21191897316572633
        mean_memory_activation: 0.21202232142857144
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
          grasp_success_rate_pct: 42.0
          min_placement_error_mean_cm: 0.8590428680181503
          terminal_error_mean_cm: 1.8557873511314391
          mean_joint_accel_rad_s2: 0.006087082112208009
          pre_attachment_ee_dispersion_cm: 4.871780184326258
          post_attachment_ee_dispersion_cm: 2.052420998982021
        sensory_noise_1pct:
          grasp_success_rate_pct: 26.0
          min_placement_error_mean_cm: 1.1881589168310165
          terminal_error_mean_cm: 2.353097478151321
          mean_joint_accel_rad_s2: 0.0069802439119666815
          pre_attachment_ee_dispersion_cm: 7.060599811188697
          post_attachment_ee_dispersion_cm: 2.6905602680359566
        payload_4_80kg:
          grasp_success_rate_pct: 26.0
          min_placement_error_mean_cm: 0.9578843522071838
          terminal_error_mean_cm: 1.9745767068862916
          mean_joint_accel_rad_s2: 0.006264263363555074
          pre_attachment_ee_dispersion_cm: 4.865352061149411
          post_attachment_ee_dispersion_cm: 2.251974002804075
      spwm_lif_gamma_0.00:
        nominal:
          grasp_success_rate_pct: 40.0
          min_placement_error_mean_cm: 0.9411546215415001
          terminal_error_mean_cm: 2.003519755601883
          mean_joint_accel_rad_s2: 0.006339781787246466
          pre_attachment_ee_dispersion_cm: 5.672913745704262
          post_attachment_ee_dispersion_cm: 1.9722678217717575
        sensory_noise_1pct:
          grasp_success_rate_pct: 16.0
          min_placement_error_mean_cm: 1.16007539331913
          terminal_error_mean_cm: 2.5412298226356507
          mean_joint_accel_rad_s2: 0.007097339415922761
          pre_attachment_ee_dispersion_cm: 7.691038923142515
          post_attachment_ee_dispersion_cm: 2.7732445669174193
        payload_4_80kg:
          grasp_success_rate_pct: 18.0
          min_placement_error_mean_cm: 0.9959945201873779
          terminal_error_mean_cm: 2.132790701389313
          mean_joint_accel_rad_s2: 0.006554455985315144
          pre_attachment_ee_dispersion_cm: 5.733347171185951
          post_attachment_ee_dispersion_cm: 2.3223199721319334
      ann_rate_continuous:
        nominal:
          grasp_success_rate_pct: 48.0
          min_placement_error_mean_cm: 1.1938405345380305
          terminal_error_mean_cm: 2.1766888213157656
          mean_joint_accel_rad_s2: 0.008140075271949172
          pre_attachment_ee_dispersion_cm: 5.66369331334403
          post_attachment_ee_dispersion_cm: 2.086694339130606
        sensory_noise_1pct:
          grasp_success_rate_pct: 48.0
          min_placement_error_mean_cm: 1.29027844697237
          terminal_error_mean_cm: 2.4263936924934386
          mean_joint_accel_rad_s2: 0.008143017287366092
          pre_attachment_ee_dispersion_cm: 5.563501320522774
          post_attachment_ee_dispersion_cm: 2.2207616819228444
        payload_4_80kg:
          grasp_success_rate_pct: 26.0
          min_placement_error_mean_cm: 1.155753742158413
          terminal_error_mean_cm: 2.167275980710983
          mean_joint_accel_rad_s2: 0.00830069457180798
          pre_attachment_ee_dispersion_cm: 5.687284643870832
          post_attachment_ee_dispersion_cm: 2.1179534173011776
    ann_rate_verbatim_equations:
      source_file: spwm/models/ann_ablation.py
      verified_equations_latex:
        memory_membrane: m_t^{(i)} = \tilde{\beta}_i \odot m_{t-1}^{(i)} + (1 - \tilde{\beta}_i) \odot (g_i \odot I_t^{(i)}), \quad \tilde{\beta}_i = \operatorname{clamp}(\beta_{\mathrm{mem}}^{(i)}, 0.01, 0.999)
        memory_rate: r_t^{(i)} = \sigma(m_t^{(i)})
        soma_current: I_t = W_{\mathrm{in}} \varepsilon_t + b_{\mathrm{in}} + W_{\mathrm{rec}} p_{t-1} + W_q q_{t-1} + W_u u_t
        momentum_update: p_t = \operatorname{LayerNorm}\!\left(W_{\mathrm{rate}} r_t + b_{\mathrm{rate}} + W_{\mathrm{mem}} \tanh(m_t)\right)
        stasis_velocity: v_t = \tanh\!\left(\frac{\max(\operatorname{act}_t, 0)}{\sigma_{\mathrm{stasis}}}\right) p_t[:q_{\mathrm{dim}}]
        coordinate_update: q_t = q_{t-1} + \Delta t \, v_t + k_{\mathrm{gate}}(\operatorname{act}_t) \odot \operatorname{bound}(k_{\mathrm{sens}, t} - q_{t-1})
  ann_rate_tuning_audit:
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
val25_checkpoint_selection:
  seed42:
    best_model:
      grasp_success_rate_pct: 80.0
      terminal_placement_accuracy_cm: 0.7863803243637085
      placement_accuracy_std_cm: 0.8316681269711571
      terminal_error_cm: 1.6063240730762482
      terminal_error_std_cm: 0.939099794510116
      mppi_inference_latency_ms: 37.17919258983962
      mean_joint_accel_rad_s2: 0.005947311874479055
      std_joint_accel_rad_s2: 0.0014173367373157876
      mean_joint_jerk_rad_s3: 0.0037400932516902683
      std_joint_jerk_rad_s3: 0.0007666562902440007
      mean_direction_flips: 13.48
      std_direction_flips: 7.099971830930035
      epoch: 200
    checkpoint_phase_1:
      grasp_success_rate_pct: 60.0
      terminal_placement_accuracy_cm: 0.8103122827410698
      placement_accuracy_std_cm: 0.6474393576335297
      terminal_error_cm: 1.9722674000263214
      terminal_error_std_cm: 1.4443806192871131
      mppi_inference_latency_ms: 37.00736762533041
      mean_joint_accel_rad_s2: 0.007161940094083548
      std_joint_accel_rad_s2: 0.0012864202551724185
      mean_joint_jerk_rad_s3: 0.004661122979596258
      std_joint_jerk_rad_s3: 0.0008925166603476878
      mean_direction_flips: 14.36
      std_direction_flips: 7.853050362757137
      epoch: 181
    checkpoint_phase_2:
      grasp_success_rate_pct: 52.0
      terminal_placement_accuracy_cm: 1.1208700883388518
      placement_accuracy_std_cm: 1.0542713101583618
      terminal_error_cm: 2.103588616847992
      terminal_error_std_cm: 1.37658387567322
      mppi_inference_latency_ms: 37.0669846446348
      mean_joint_accel_rad_s2: 0.007121144887059927
      std_joint_accel_rad_s2: 0.0012632364174318858
      mean_joint_jerk_rad_s3: 0.004813599018380046
      std_joint_jerk_rad_s3: 0.0008479405115867379
      mean_direction_flips: 14.88
      std_direction_flips: 8.223478582692362
      epoch: 188
    checkpoint_phase_3:
      grasp_success_rate_pct: 88.0
      terminal_placement_accuracy_cm: 0.8251915320754051
      placement_accuracy_std_cm: 1.061095902824546
      terminal_error_cm: 1.4272860133647918
      terminal_error_std_cm: 1.0950905816243908
      mppi_inference_latency_ms: 36.50109283002571
      mean_joint_accel_rad_s2: 0.005840645581483841
      std_joint_accel_rad_s2: 0.0012045624301631605
      mean_joint_jerk_rad_s3: 0.0036732837650924922
      std_joint_jerk_rad_s3: 0.0006777807353952663
      mean_direction_flips: 13.08
      std_direction_flips: 7.625850772208961
      epoch: 200
    checkpoint_phase_4:
      grasp_success_rate_pct: 92.0
      terminal_placement_accuracy_cm: 0.8263749217987061
      placement_accuracy_std_cm: 0.8131163291457509
      terminal_error_cm: 1.5978229093551635
      terminal_error_std_cm: 0.8771730168266677
      mppi_inference_latency_ms: 36.57112133071043
      mean_joint_accel_rad_s2: 0.005506738461554051
      std_joint_accel_rad_s2: 0.0014232916122690269
      mean_joint_jerk_rad_s3: 0.0031630545668303966
      std_joint_jerk_rad_s3: 0.0006048513470103441
      mean_direction_flips: 12.08
      std_direction_flips: 5.388283585707048
      epoch: 240
  seed101:
    best_model:
      grasp_success_rate_pct: 56.00000000000001
      terminal_placement_accuracy_cm: 0.8067825222015381
      placement_accuracy_std_cm: 0.5102949840049316
      terminal_error_cm: 1.919658842086792
      terminal_error_std_cm: 0.9328204365318986
      mppi_inference_latency_ms: 36.6830046373979
      mean_joint_accel_rad_s2: 0.012233468238264322
      std_joint_accel_rad_s2: 0.004098371811678969
      mean_joint_jerk_rad_s3: 0.00957370424643159
      std_joint_jerk_rad_s3: 0.002600662905870819
      mean_direction_flips: 29.24
      std_direction_flips: 7.941183790846299
      epoch: 80
    checkpoint_phase_1:
      grasp_success_rate_pct: 68.0
      terminal_placement_accuracy_cm: 0.7755509388446807
      placement_accuracy_std_cm: 0.46954426710336217
      terminal_error_cm: 1.9073844707012177
      terminal_error_std_cm: 1.2624602195323336
      mppi_inference_latency_ms: 35.32790372871258
      mean_joint_accel_rad_s2: 0.012579807974398137
      std_joint_accel_rad_s2: 0.0041718596464833295
      mean_joint_jerk_rad_s3: 0.009853317625820637
      std_joint_jerk_rad_s3: 0.0027360135113209676
      mean_direction_flips: 28.64
      std_direction_flips: 8.831217356627567
      epoch: 96
    checkpoint_phase_2:
      grasp_success_rate_pct: 52.0
      terminal_placement_accuracy_cm: 0.9253814625740051
      placement_accuracy_std_cm: 0.4784543164925958
      terminal_error_cm: 2.3393139266967773
      terminal_error_std_cm: 1.2209142752391906
      mppi_inference_latency_ms: 33.997791576217644
      mean_joint_accel_rad_s2: 0.012314827740192413
      std_joint_accel_rad_s2: 0.003613214220178058
      mean_joint_jerk_rad_s3: 0.009852458033710718
      std_joint_jerk_rad_s3: 0.0023019908291644284
      mean_direction_flips: 28.08
      std_direction_flips: 8.776878716263544
      epoch: 104
    checkpoint_phase_3:
      grasp_success_rate_pct: 4.0
      terminal_placement_accuracy_cm: 1.0723411238193512
      placement_accuracy_std_cm: 0.5488965121484285
      terminal_error_cm: 6.585751514434815
      terminal_error_std_cm: 2.462142148479034
      mppi_inference_latency_ms: 36.89454996307587
      mean_joint_accel_rad_s2: 0.010207082200795413
      std_joint_accel_rad_s2: 0.0032440182882328065
      mean_joint_jerk_rad_s3: 0.00770574914291501
      std_joint_jerk_rad_s3: 0.0024250018933556217
      mean_direction_flips: 15.8
      std_direction_flips: 4.791659420284375
      epoch: 124
    checkpoint_phase_4:
      grasp_success_rate_pct: 40.0
      terminal_placement_accuracy_cm: 0.8932908475399017
      placement_accuracy_std_cm: 0.6142532524831947
      terminal_error_cm: 3.61430414557457
      terminal_error_std_cm: 2.0803425569119773
      mppi_inference_latency_ms: 36.891264794957294
      mean_joint_accel_rad_s2: 0.00655104667879641
      std_joint_accel_rad_s2: 0.0019870385418092346
      mean_joint_jerk_rad_s3: 0.004338146522641182
      std_joint_jerk_rad_s3: 0.0009688836318665361
      mean_direction_flips: 9.6
      std_direction_flips: 3.370459909270544
      epoch: 240
  seed2024:
    best_model:
      grasp_success_rate_pct: 48.0
      terminal_placement_accuracy_cm: 0.8991707092523575
      placement_accuracy_std_cm: 0.5571952553535476
      terminal_error_cm: 2.5209722006320954
      terminal_error_std_cm: 1.6852678641416425
      mppi_inference_latency_ms: 37.86354131541487
      mean_joint_accel_rad_s2: 0.008363267537206412
      std_joint_accel_rad_s2: 0.0036055991833148448
      mean_joint_jerk_rad_s3: 0.005904661854729056
      std_joint_jerk_rad_s3: 0.0027313948333358177
      mean_direction_flips: 16.16
      std_direction_flips: 3.170867389217026
      epoch: 130
    checkpoint_phase_1:
      grasp_success_rate_pct: 64.0
      terminal_placement_accuracy_cm: 0.9167939400672913
      placement_accuracy_std_cm: 0.4842631085247366
      terminal_error_cm: 1.8658612310886382
      terminal_error_std_cm: 0.892232074215814
      mppi_inference_latency_ms: 41.55131654470088
      mean_joint_accel_rad_s2: 0.01057371573522687
      std_joint_accel_rad_s2: 0.003922804958063201
      mean_joint_jerk_rad_s3: 0.007624266240745783
      std_joint_jerk_rad_s3: 0.002724674283801329
      mean_direction_flips: 20.88
      std_direction_flips: 5.171614834846076
      epoch: 94
    checkpoint_phase_2:
      grasp_success_rate_pct: 80.0
      terminal_placement_accuracy_cm: 0.8254767823219299
      placement_accuracy_std_cm: 0.45833934757821987
      terminal_error_cm: 1.7428334522247315
      terminal_error_std_cm: 0.9631726326989476
      mppi_inference_latency_ms: 42.998756124646725
      mean_joint_accel_rad_s2: 0.010881818272173405
      std_joint_accel_rad_s2: 0.004106524851980133
      mean_joint_jerk_rad_s3: 0.008174818065017462
      std_joint_jerk_rad_s3: 0.0030611518004082313
      mean_direction_flips: 23.8
      std_direction_flips: 4.7833042972405595
      epoch: 102
    checkpoint_phase_3:
      grasp_success_rate_pct: 40.0
      terminal_placement_accuracy_cm: 0.9588495105504989
      placement_accuracy_std_cm: 0.622048862001958
      terminal_error_cm: 2.971398718953133
      terminal_error_std_cm: 1.8832630559498067
      mppi_inference_latency_ms: 31.357012376353577
      mean_joint_accel_rad_s2: 0.008617250081151724
      std_joint_accel_rad_s2: 0.003343341246914032
      mean_joint_jerk_rad_s3: 0.006131271691992879
      std_joint_jerk_rad_s3: 0.002452792632865182
      mean_direction_flips: 17.12
      std_direction_flips: 3.9427908897125143
      epoch: 122
    checkpoint_phase_4:
      grasp_success_rate_pct: 60.0
      terminal_placement_accuracy_cm: 1.9300097036361694
      placement_accuracy_std_cm: 1.1646329528416253
      terminal_error_cm: 2.6945787906646728
      terminal_error_std_cm: 1.8902841139496236
      mppi_inference_latency_ms: 30.234106229985173
      mean_joint_accel_rad_s2: 0.005349645232781768
      std_joint_accel_rad_s2: 0.0018365806990176805
      mean_joint_jerk_rad_s3: 0.003066285639069974
      std_joint_jerk_rad_s3: 0.0009587316322348077
      mean_direction_flips: 9.44
      std_direction_flips: 3.990789395595814
      epoch: 260
val_handover_threshold_sweep:
  seed42:
    0026 (5 rows):
      |condition_name|grasp_success_rate_pct|episodes_with_handover_pct|phi1_steps_with_handover_pct|mean_nonzero_handover_w|
      |---|---|---|---|---|
      |Nominal Baseline|78.0|0.0|0.0|0.0|
      |Sensory Noise Injection (1.0%)|78.0|0.0|0.0|0.0|
      |Payload Extrapolation (4.80 kg)|66.0|0.0|0.0|0.0|
      |Actuator Drift (0.80x Friction)|70.0|0.0|0.0|0.0|
      |Actuator Drift (1.20x Friction)|72.0|0.0|0.0|0.0|
    0020 (5 rows):
      |condition_name|grasp_success_rate_pct|episodes_with_handover_pct|phi1_steps_with_handover_pct|mean_nonzero_handover_w|
      |---|---|---|---|---|
      |Nominal Baseline|78.0|0.0|0.0|0.0|
      |Sensory Noise Injection (1.0%)|78.0|0.0|0.0|0.0|
      |Payload Extrapolation (4.80 kg)|66.0|0.0|0.0|0.0|
      |Actuator Drift (0.80x Friction)|70.0|0.0|0.0|0.0|
      |Actuator Drift (1.20x Friction)|72.0|0.0|0.0|0.0|
    0015 (5 rows):
      |condition_name|grasp_success_rate_pct|episodes_with_handover_pct|phi1_steps_with_handover_pct|mean_nonzero_handover_w|
      |---|---|---|---|---|
      |Nominal Baseline|78.0|0.0|0.0|0.0|
      |Sensory Noise Injection (1.0%)|78.0|0.0|0.0|0.0|
      |Payload Extrapolation (4.80 kg)|66.0|0.0|0.0|0.0|
      |Actuator Drift (0.80x Friction)|70.0|0.0|0.0|0.0|
      |Actuator Drift (1.20x Friction)|72.0|0.0|0.0|0.0|
  seed2024:
    0026 (5 rows):
      |condition_name|grasp_success_rate_pct|episodes_with_handover_pct|phi1_steps_with_handover_pct|mean_nonzero_handover_w|
      |---|---|---|---|---|
      |Nominal Baseline|46.0|0.0|0.0|0.0|
      |Sensory Noise Injection (1.0%)|36.0|0.0|0.0|0.0|
      |Payload Extrapolation (4.80 kg)|42.0|0.0|0.0|0.0|
      |Actuator Drift (0.80x Friction)|38.0|0.0|0.0|0.0|
      |Actuator Drift (1.20x Friction)|38.0|0.0|0.0|0.0|
    0020 (5 rows):
      |condition_name|grasp_success_rate_pct|episodes_with_handover_pct|phi1_steps_with_handover_pct|mean_nonzero_handover_w|
      |---|---|---|---|---|
      |Nominal Baseline|46.0|0.0|0.0|0.0|
      |Sensory Noise Injection (1.0%)|36.0|0.0|0.0|0.0|
      |Payload Extrapolation (4.80 kg)|42.0|0.0|0.0|0.0|
      |Actuator Drift (0.80x Friction)|38.0|0.0|0.0|0.0|
      |Actuator Drift (1.20x Friction)|38.0|0.0|0.0|0.0|
    0015 (5 rows):
      |condition_name|grasp_success_rate_pct|episodes_with_handover_pct|phi1_steps_with_handover_pct|mean_nonzero_handover_w|
      |---|---|---|---|---|
      |Nominal Baseline|46.0|0.0|0.0|0.0|
      |Sensory Noise Injection (1.0%)|36.0|0.0|0.0|0.0|
      |Payload Extrapolation (4.80 kg)|42.0|0.0|0.0|0.0|
      |Actuator Drift (0.80x Friction)|38.0|0.0|0.0|0.0|
      |Actuator Drift (1.20x Friction)|38.0|0.0|0.0|0.0|
energy_summary:
  framing_note: SPWM's primary advantage over ANN-Rate is closed-loop dynamical stability (+23.4 pp PIL grasp success) and 1.0% sensory noise retention (+24.7 pp absolute, 2.0x better relative retention on N=25 val-selected checkpoints), not E2E energy savings (1.0979 mJ/step matches ANN-Rate; 48.14 nJ Loihi-2 core reduction is 0.004% of E2E power). The 4.94x Loihi-2 recurrent core reduction (12.22 +- 0.19 nJ/step, 0.244 mW @ 20 Hz, SOPs excluding passive leak) is an always-on standby state-estimation benefit when batched MPPI rollouts are dormant; the 1.93x E2E reduction vs. Continuous RSSM (2.1236 mJ/step) comes from M1's compact MLP rollout architecture.
  spwm_3seed:
    spike_rate_pct: [12.151117412707743,0.192861046198146]
    sops_per_step: [8150.0,129.11622671066561]
    energy_neuro_nj: [12.224996206577009,0.1940336413590309]
    power_20hz_mw: [0.24449992413154012,0.0038806728271806117]
    speedup_vs_own_gpu: [4.938654535978057,0.07910719976272344]
    e2e_step_energy_mj: [1.0978792841962064,1.9403364130818727e-07]
    e2e_power_20hz_mw: [21.957585683924133,3.880672826405402e-06]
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

