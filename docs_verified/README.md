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
