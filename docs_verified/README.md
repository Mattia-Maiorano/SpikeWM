# SPWM Verified Documentation (`docs_verified/`)

> **Consolidated Single-Source-of-Truth Documentation (`v0.14.0`)** replacing legacy `docs/` with unified, directly verified evidence. Every claim, equation, hyperparameter, and benchmark value below is directly linked to source code, JSON/checkpoint artifacts ([unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json), [val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json), [comparative_metrics_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json), [contact_stabilization_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json), [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json), [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json), [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json)), and reproducible CLI commands.

---

## 1. Executive Audit Verdict (`v0.14.0` Unity PhysX 4 PIL & Two-Stage `C6b -> F4b` Closure)

**Yes for all core empirical results, verified inside synchronous Unity `6000.5.7f1` PhysX 4 Featherstone physics + 3D `EventCameraLogDiff.compute` (`--unity-pil`) across 3 seeds (`42, 101, 2024`, `N=150` per condition / `N=750` pooled Table 4):**

### Key `v0.14.0` Code, Stabilization & Benchmark Milestones
1. **Two-Stage `C6b -> F4b` Contact Stabilization & OOD Symplectic Alignment ([contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py), [train_m1_contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_m1_contact_stabilization.py)):** Starting from each seed's untouched Phase 1 warmup checkpoint (`checkpoint_phase_1.pt`) with Phase 0 strictly frozen (`167,148` frozen / `224,993` trainable, `max_phase0_weight_diff = 0.0` via zero-drift `EMATracker`), `C6b` (`50` ep: Stream A full sweep + Stream B `H=12` contact-window Geodesic $\text{SO}(3)$ + FK EE L2 + wrist-weighted velocity + action-Jacobian hinge) followed by `F4b` (`30` ep: Jacobian symplectic cosine/norm alignment + OOD AR(1) symplectic rollout + `compute_drifted_vmatch_loss`) plus `wd = 0.0` alive `LatentCritic` (`critic_corr = 0.369–0.493`) eliminates the `t_c+1` post-attachment recoil (`2.58 -> 1.88 -> 1.80 cm` at `t_c+7`) and cures open-loop `H=10` velocity error (`0.00616`, `3.0×` lower than `Deep GRU`) and `H=100` velocity error (`0.00523`, `16.7×` lower than `Deep GRU`), achieving **`0.06038 ± 0.00301`** overall L2 on `[3600, 3999]` (`Table 1`).
2. **Equalized `N=25` Validation Selection (`[3200, 3224]`) & Unity-PIL Nominal Control (`[3600, 3649]`):** Evaluating all `42` candidate checkpoints cleanly on held-out validation yields **`77.3 ± 2.3%`** for `SPWM` (`76.0%` `model` / `80.0%` `checkpoint_phase_4` / `76.0%` `model`, vs `ANN-Rate 52.0%`, `Deep GRU 45.3%`, `Continuous RSSM 20.0%`). On unseen test episodes `[3600, 3649]` (`Table 2`):
   * **`SPWM Stage 4b (HO2 Residual-Gated)`:** **`57.3 ± 6.1%`** (`56 / 52 / 64%`), **`0.64 ± 0.07 cm`** min error, **`1.80 ± 0.45 cm`** terminal error, **`23.5 ms/step`**, with live synchronized visual loop closure `w_t > 0` activating on **`83.3%` of episodes / `40.0%` of $\phi_t=1$ steps** and outperforming **`Stage 4a` ($w_t \equiv 0$)** (`51.3 ± 7.0%`, `0.69 cm` min `Wilcoxon p = 0.0277`, `2.03 cm` term `p = 2.53e-04`).
   * **`SPWM 4b` vs. `Deep GRU` (Parity Candor Across Regimes):** Under the identical shared `HO2` residual gate, `SPWM Stage 4b` (`57.3%`) significantly outperforms **`Deep GRU (Residual-Gated)`** (`44.0 ± 8.7%`, `+13.3 pp`, Exact McNemar `p = 0.0105`, Min `p = 1.08e-14`, Term `p = 0.0144`, `40.6 ms/step`). Against **`Deep GRU (Open-Loop, w_t = 0)`** (`56.7 ± 10.3%`, `40.6 ms/step`), `SPWM Stage 4b` matches/edges nominal grasp rate (`+0.7 pp`, `p = 1.0`) while achieving **nearly half the min placement error (`0.64 vs 1.10 cm`, `Wilcoxon p = 7.93e-12`)**, comparable terminal error (`1.80 vs 1.94 cm`, `p = 0.7662`), `1.73×` faster CPU MPPI planning (`23.5 vs 40.6 ms/step`), and `16.7×` lower `H=100` velocity MSE.
   * **`SPWM 4b` vs. `ANN-Rate` & `RSSM`:** Outperforms **`ANN-Rate (Res.-Gated)`** (`42.0 ± 10.4%`, `+15.3 pp`, McNemar `p = 0.00515`, Min `p = 5.05e-08`, Term `p = 9.39e-06`), **`Continuous RSSM (Res.-Gated)`** (`9.3 ± 9.2%`, `+48.0 pp`, `p = 2.76e-18`), Privileged Oracle (`44.0%`), and Reactive BC (`0.0%`).
3. **Zero-Shot Unity PhysX 4 OOD Robustness & Visual Loop Closure (`N=750` Pooled `Table 4`):** Across `Nominal`, `1.0% Noise`, `4.80 kg` Payload, `0.80×` Friction, and `1.20×` Friction (`N=750` pooled episodes per model), **`SPWM Stage 4b` reaches `52.40%` overall success** vs **`Deep GRU` `36.13%` (`+16.27 pp`, McNemar `p = 8.34e-14`, Min `p = 3.59e-68`, Term `p = 4.99e-13`)**, **`ANN-Rate` `37.73%` (`+14.67 pp`, `p = 1.70e-10`)**, and **`Stage 4a` `47.20%` (`+5.20 pp`, `p = 0.00557`)**. Density-gated spatial coincidence filtering (`_suppress_sparse_speckle`, `p_g > 0.005`, strictly gated on `SpikingLatentDynamics`) preserves `0.0%` false triggers on clean frames and lifts `1.0%` noise PIL accuracy to **`59.3 ± 8.1%`** (`+9.9%` rel vs `Deep GRU` `35.3%` `p=1.01e-05` & `ANN-Rate` `38.0%` `p=2.08e-04`).
4. **Mechanistic `ALIF` Isolation & Energy Envelope (`alif_vs_ann_mechanism.json`, `energy_profiling_metrics.json`):** `ALIF` (`gamma=0.18`) preserves **`99.84%`** single-step memory delta masking (`1.61%` for `ANN-Rate`) and beats `gamma=0.0` `LIF` by `+6.0 pp` on both `1.0%` noise (`64.0% vs 58.0%`) and `4.80 kg` OOD (`42.0% vs 36.0%`). Three-seed ALIF firing rate **`12.15 ± 0.19%`** yields **`8,150 ± 129 SOPs/step`**, Loihi-2 standby core energy **`12.22 ± 0.19 nJ/step`** (**`0.244 ± 0.004 mW`** @ `20 Hz`, **`4.94 ± 0.08×`** vs Orin GPU core `60.36 nJ`), `1.219 GMACs` MPPI rollouts, and `1.0979 mJ/step` E2E energy within the unchanged `392,141` (`317,900` active) parameter envelope.

---

## 2. Corrections & Reconciliations Applied

| Historical Issue Resolved | Ground Truth Verified in Code / Artifacts (`v0.14.0`) | Where Documented |
| :--- | :--- | :--- |
| `v0.13.0` Phase 2–4 curriculum collapse (`Seeds 101/2024`), `t_c+1` recoil, `H=10` velocity transient & `1%` noise sensitivity | Replaced Phase 2–4 with frozen-Phase-0 two-stage `C6b -> F4b` (`contact_stabilization.py`), zero-drift `EMATracker`, alive `wd=0.0` critic, `_suppress_sparse_speckle` (`rollout.py`), synchronized `step_grounded` + `HO2` gate (`benchmark_mppi_control.py`) | [01_SYSTEM_AND_ARCHITECTURE.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/01_SYSTEM_AND_ARCHITECTURE.md), [02_TRAINING_CURRICULUM_AND_MPPI.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/02_TRAINING_CURRICULUM_AND_MPPI.md) |
| Low `phi_t=1` handover utilization (`2.8% -> 40.0%` steps) & transparent `Deep GRU` parity reporting | Documented `HO2` SE(3)/sag calibration + both `Deep GRU (Residual-Gated)` (`44.0%`) and `Deep GRU (Open-Loop)` (`56.7%`) in Tables 2 & 4 (`N=750` pooled McNemar & Wilcoxon) | [03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md#L48-L96) |
| Overstated neuromorphic E2E energy framing & legacy Python ODE trap results | Framed Loihi-2 `12.22 nJ` (`4.94×`) as standby core energy; deprecated pre-Unity Python ODE tables to provenance links only | [03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md#L118-L150) |

---

## 3. Directory Map (`docs_verified/`)

| Document | Scope |
| :--- | :--- |
| [README.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/README.md) | Audit verdict (`v0.14.0`), reconciled Unity PhysX 4 milestones, and quick verification gate |
| [01_SYSTEM_AND_ARCHITECTURE.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/01_SYSTEM_AND_ARCHITECTURE.md) | Repo skeleton (`48` `spwm/` `.py`, `104` tests), 4-layer zero-fallback contracts, Unity `6000.5.7f1` physics, neural + `_suppress_sparse_speckle` equations, exact `392,141 / 317,900` parameter census, and negative ablations |
| [02_TRAINING_CURRICULUM_AND_MPPI.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/02_TRAINING_CURRICULUM_AND_MPPI.md) | Phase 0 & `C6b -> F4b` two-stage M1 stabilization curriculum, exact Geodesic $\text{SO}(3)$ / Jacobian / symplectic / drifted-`vmatch` losses, synchronized `step_grounded` & `HO2` gate, MPPI cost, `N=25` val selection (`77.3 ± 2.3%`), and CLIs |
| [03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md](file:///Users/Mattia/Desktop/Studies/Temp/docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md) | `C6b->F4b` parity, `N=25` val selection, Tables 1–5 (SSOT Open-Loop, Unity PhysX 4 PIL, 6-row ablation, `N=750` OOD & paired statistics, standby vs. E2E energy), ALIF mechanism, post-hoc Stage 4 forensics, compute stack, and runbook |

---

## 4. Quick Verification Gate

Run the repository AST anti-fallback check and test suite (`103` offline tests passing; `test_unity_bridge_parity.py` requires Unity `6000.5.7f1` live bridge):

```bash
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q
.venv/bin/pytest tests/test_unity_bridge_parity.py -v -s
```
