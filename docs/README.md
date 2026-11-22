# SPWM Verified Documentation (`docs/`)

> **Consolidated Single-Source-of-Truth Documentation (`v0.14.2`)** with unified, directly verified evidence. Every claim, equation, hyperparameter, and benchmark value below is directly linked to source code, JSON/checkpoint artifacts ([unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json), [val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json), [training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json), [coincidence_filter_ablation_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/coincidence_filter_ablation/coincidence_filter_ablation_summary.json), [comparative_metrics_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json), [contact_stabilization_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json), [contact_stabilization_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/contact_stabilization_summary.json), [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json), [energy_profiling_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/energy_profiling/energy_profiling_metrics.json), [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json), [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json)), and reproducible CLI commands.

---

## 1. Executive Audit Verdict (`v0.14.2` Unity PhysX 4 PIL & Two-Stage `C6b -> F4b` Closure)

**Yes for all core empirical results, verified inside synchronous Unity `6000.5.7f1` PhysX 4 Featherstone physics + 3D `EventCameraLogDiff.compute` (`--unity-pil`) across 3 seeds (`42, 101, 2024`, `N=150` per condition / `N=750` pooled Table 4):**

1. **Two-Stage `C6b -> F4b` Contact Stabilization ([contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py)):** Applied identically from untouched `checkpoint_phase_1.pt` with Phase 0 strictly frozen (`0.00e+00` weight drift via `EMATracker`) to both `SPWM` and `ANN-Rate`. Eliminates post-attachment recoil and cures open-loop velocity drift (`0.06038` overall L2 on `[3600, 3999]`, `16.7×` lower `H=100` velocity MSE than `Deep GRU`; see [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) Sections 1–2).
2. **Nominal Unity-PIL Control (`[3600, 3649]`, `Table 2`):** Using `N=25` validation-selected checkpoints (`77.3 ± 2.3%` val for `SPWM`), **`SPWM Stage 4b (HO2 Residual-Gated)`** achieves **`57.3 ± 6.1%`** grasp success, **`0.64 ± 0.07 cm`** min error, **`1.80 ± 0.45 cm`** terminal error, and **`23.5 ms/step`** (`1.73×` faster than `Deep GRU`), significantly outperforming `Deep GRU (Res.-Gated)` (`44.0%`), `ANN-Rate (C6b->F4b, Res.-Gated)` (`24.7%`), `Continuous RSSM (Res.-Gated)` (`9.3%`), `SPWM Stage 4a` (`51.3%`), Privileged Oracle (`44.0%`), and Reactive BC (`0.0%`), while matching `Deep GRU (Open-Loop, w_t=0)` (`56.7%`) with nearly half the min placement error (`0.64 vs 1.10 cm`).
3. **Zero-Shot OOD Robustness & Coincidence-Filter Parity (`N=750` Pooled `Table 4` + Section 4.3):** Across 5 physical/sensory conditions, **`SPWM Stage 4b` reaches `52.40%`** pooled success vs `Deep GRU (Open-Loop)` (`48.80%`), `Deep GRU (Res.-Gated)` (`36.13%`), `ANN-Rate (C6b->F4b)` (`27.07%`), and `SPWM Stage 4a` (`47.20%`). Under `1.0%` uniform background noise, `SPWM Stage 4b` achieves **`59.3 ± 8.1%`**; even when `_suppress_sparse_speckle` is enabled on all baselines ([benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) Section 4.3), `SPWM` retains a statistically significant advantage over `ANN-Rate (Stab./Pre-Stab.) + Filter` (`32.7%` / `46.7%`) and `Deep GRU (Res.-Gated) + Filter` (`40.0%`), and `>2×` lower min error than `Deep GRU (Open-Loop) + Filter` (`0.65 vs 1.41 cm`).
4. **Mechanistic `ALIF` Isolation & Energy Envelope:** `ALIF` (`gamma=0.18`) preserves `99.84%` single-step memory delta masking (`1.61%` for `ANN-Rate`) and beats `gamma=0.0` `LIF` by `+6.0 pp` on both `1.0%` noise and `4.80 kg` OOD. A `12.15 ± 0.19%` firing rate yields `8,150 ± 129 SOPs/step` and **`12.22 ± 0.19 nJ/step`** Loihi-2 standby core energy (**`4.94 ± 0.08×`** vs Orin GPU `60.36 nJ`; `1.0979 mJ/step` E2E) within `392,141` (`317,900` active) parameters. See [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) for all per-seed splits, exact McNemar/Wilcoxon $p$-values, and forensic tables.

---

## 2. Corrections & Reconciliations Applied

| Historical Issue Resolved | Ground Truth Verified in Code / Artifacts (`v0.14.2`) | Where Documented |
| :--- | :--- | :--- |
| `v0.13.0` Phase 2–4 curriculum collapse (`Seeds 101/2024`), `t_c+1` recoil, `H=10` velocity transient & `1%` noise sensitivity | Replaced Phase 2–4 with frozen-Phase-0 two-stage `C6b -> F4b` (`contact_stabilization.py`), zero-drift `EMATracker`, alive `wd=0.0` critic, `_suppress_sparse_speckle` (`rollout.py`), synchronized `step_grounded` + `HO2` gate (`benchmark_mppi_control.py`) | [system_and_architecture.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/system_and_architecture.md), [training_curriculum_and_mppi.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/training_curriculum_and_mppi.md) |
| Low `phi_t=1` handover utilization (`2.8% -> 40.0%` steps), `ANN-Rate` `C6b->F4b` parity, `Deep GRU` parity & coincidence-filter parity | Documented `HO2` SE(3)/sag calibration + `Deep GRU` (`Res.-Gated` & `Open-Loop`) + `ANN-Rate (C6b->F4b)` in Tables 1, 2 & 4 (`N=750` pooled McNemar & Wilcoxon) + Section 4.3 coincidence-filter parity ablation | [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) |
| Overstated neuromorphic E2E energy framing & legacy Python ODE trap results | Framed Loihi-2 `12.22 nJ` (`4.94×`) as standby core energy; deprecated pre-Unity Python ODE tables to provenance links only | [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) |

---

## 3. Directory Map (`docs/`)

| Document | Scope |
| :--- | :--- |
| [README.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/README.md) | Audit verdict (`v0.14.2`), reconciled Unity PhysX 4 milestones, and quick verification gate |
| [system_and_architecture.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/system_and_architecture.md) | Repo skeleton (`48` `spwm/` `.py`, `105` tests), 4-layer zero-fallback contracts, Unity `6000.5.7f1` physics, neural + `_suppress_sparse_speckle` equations, exact `392,141 / 317,900` parameter census, and negative ablations |
| [training_curriculum_and_mppi.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/training_curriculum_and_mppi.md) | Phase 0 & `C6b -> F4b` two-stage M1 stabilization curriculum, exact Geodesic $\text{SO}(3)$ / Jacobian / symplectic / drifted-`vmatch` losses, synchronized `step_grounded` & `HO2` gate, MPPI cost, `N=25` val selection protocol, and training CLIs |
| [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) | Sole home for numeric results: `C6b->F4b` parity, `N=25` val selection, Tables 1–5, Section 4.3 coincidence-filter parity ablation, ALIF mechanism, post-hoc Stage 4 forensics, compute stack, and evaluation CLIs |

---

## 4. Quick Verification Gate

Run the repository AST anti-fallback check and test suite (`104` offline tests passing; `test_unity_bridge_parity.py` requires Unity `6000.5.7f1` live bridge):

```bash
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q
.venv/bin/pytest tests/test_unity_bridge_parity.py -v -s
```
