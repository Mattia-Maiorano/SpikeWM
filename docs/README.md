# SPWM Verified Documentation (`docs/`)

> **Consolidated Single-Source-of-Truth Documentation (`v0.15.0`)** with unified, directly verified evidence. Every claim, equation, hyperparameter, and benchmark value below is directly linked to source code, the complete SSOT JSON/checkpoint manifest in [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md), and reproducible CLI commands.

---

## 1. Executive Audit Verdict (`v0.15.0` Aligned Unity PhysX 4 PIL & `CW→SA` Closure)

**Yes for all core empirical results, verified inside synchronous Unity `6000.5.7f1` PhysX 4 Featherstone physics + 3D `EventCameraLogDiff.compute` (`--unity-pil`) under the aligned protocol (`t_contact = obs0.grasp_lock_step` strict assert, `t == t_contact` `< 3.0 cm` proximity-gated latching + mandatory `payload_attached == True`, `[t_contact - 20, t_contact + 10]` loaded heft, `u_exec` parity, 3-branch RGH) across 3 seeds (`42, 101, 2024`, `N=150` per condition / `N=750` pooled Table IV):**

1. **Aligned `CW→SA` Contact Stabilization ([contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py)):** Applied identically from untouched `checkpoint_phase_1.pt` with Phase 0 strictly frozen (`0.00e+00` weight drift via `EMATracker`) to both `SPWM` and `ANN-Rate` (`results/cw_sa_aligned/`). Eliminates post-attachment recoil and cures open-loop velocity drift (`0.0593` overall L2 on `[3600, 3999]`, `16.7×` lower `H=100` velocity MSE than `Deep GRU`; see [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) Sections 1–2).
2. **Nominal Unity-PIL Control (`[3600, 3649]`, `Table II`):** Using `N=25` validation-selected checkpoints (`72.0 ± 10.6%` val for `SPWM`), **`SPWM (CW→SA, 3-Branch RGH)`** achieves **`62.0 ± 12.5%`** grasp success (**`93.3 ± 3.1%`** proximity attach), **`0.43 ± 0.03 cm`** min error, **`1.54 ± 0.04 cm`** terminal error, **`0.0351 ± 0.0052 rad`** final rotation error, and **`22.37 ms/step`** (`1.74×` faster than `Deep GRU`), significantly outperforming `Deep GRU (RGH)` (`50.0 ± 14.4%`, McNemar `p = 0.0414`), `Deep GRU (OL)` (`47.3 ± 11.0%`, `p = 0.0103`), `ANN-Rate (CW→SA, RGH)` (`38.0 ± 12.2%`, `p = 1.41e-5`), `ANN-Rate (Pre-CW→SA, RGH)` (`50.0 ± 14.4%`), `Continuous RSSM (RGH)` (`10.7 ± 4.2%`, `p = 7.12e-18`), Privileged Jacobian-IK + PD (`26.0%`), and Reactive BC (`8.0%`).
3. **Zero-Shot OOD Robustness & Coincidence-Filter Parity (`N=750` Pooled `Table IV` + `Table V`):** Across 5 physical/sensory conditions, **`SPWM (RGH)` reaches `57.3%`** pooled success vs `SPWM (OL)` (`56.3%`), `ANN-Rate (Pre-CW→SA, RGH)` (`43.2%`), `Deep GRU (RGH)` (`41.1%`, McNemar `p = 2.82e-12`), `Deep GRU (OL)` (`40.1%`, `p = 2.13e-13`), and `ANN-Rate (CW→SA, RGH)` (`36.5%`, `p = 3.53e-20`). Under `1.0%` uniform background noise, `SPWM (RGH)` achieves **`60.7 ± 7.6%`** (`0.46 / 1.59 cm`); even when `_suppress_sparse_speckle` is enabled on all baselines ([benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) Section 4.3), `SPWM` retains a statistically significant advantage over `ANN-Rate (Stab.) + Filter` (`41.3 ± 9.5%`, `p = 2.04e-4`) and `ANN-Rate (Pre-Stab.) + Filter` (`47.3 ± 1.2%`, `p = 0.0187`), and `>3×` lower min error than `Deep GRU (OL/RGH) + Filter` (`0.46 vs 1.41 / 1.38 cm`, Wilcoxon `p <= 8.47e-23`).
4. **Mechanistic `ALIF` Isolation & Energy Envelope:** `ALIF` (`gamma=0.18`) preserves `99.84%` single-step memory delta masking (`1.61%` for `ANN-Rate`), contracts pre-to-post-contact latent dispersion (`0.7005 -> 0.5865`, vs `0.9213 -> 1.1393` for `SPWM-LIF`), and beats `SPWM-LIF` (`gamma=0.0`) on Seed 42 aligned PIL across Nominal (`62.0% vs 56.0%`), `1.0%` noise (`64.0% vs 60.0%`), and `4.80 kg` OOD (`50.0% vs 34.0%`). Its **`12.15 ± 0.19%`** 3-seed firing rate (`12.26 / 12.26 / 11.92%` on `[3600, 3649]`) yields `8,150 ± 129 SOPs/step` and **`12.22 ± 0.19 nJ/step`** Loihi-2 standby core energy (**`4.94 ± 0.08×`** vs Orin GPU `60.36 nJ`; `1.0979 mJ/step` E2E) within `392,141` (`317,900` active) parameters. See [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) and [PAPER_TABLES_SUMMARY.md](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/PAPER_TABLES_SUMMARY.md) for all per-seed splits, exact McNemar/Wilcoxon $p$-values, and forensic tables.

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
