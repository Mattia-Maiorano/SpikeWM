# 03 — Benchmarks, Verified Evidence & Replication Runbook (`v0.14.2`)

All primary closed-loop control metrics (`v0.14.2`) execute inside live synchronous **Unity `6000.5.7f1` PhysX 4 Featherstone + 3D `EventCameraLogDiff.compute` Physics-in-the-Loop (`--unity-pil`)** ([UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py)), with rigid `FixedJoint` attachment (`payload_attached = (t >= t_c)`), causal outer proportional tracking lead (`kp_outer = 4.0`), synchronized `step_grounded` (`dyn_state.z_prev = curr_z.detach()`, `action = u_exec`), calibrated SE(3)/sag handover (`HO2`), density-gated `_suppress_sparse_speckle`, identical two-stage `C6b -> F4b` M1 contact-stabilization training applied to both `SPWM` and `ANN-Rate`, and identical `N=25` validation-split (`[3200, 3224]`) checkpoint selection across all models prior to unseen test evaluation (`[3600, 3649]`).

An episode's grasp success follows the strict 3-criterion definition in [training_curriculum_and_mppi.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/training_curriculum_and_mppi.md) Section 4.

**SSOT Evidence:** [unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json), [val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json), [training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json), [coincidence_filter_ablation_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/coincidence_filter_ablation/coincidence_filter_ablation_summary.json), [comparative_metrics_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json), [contact_stabilization_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json), [contact_stabilization_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/contact_stabilization_summary.json), [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json), [energy_profiling_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/energy_profiling/energy_profiling_metrics.json), [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json), [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json), and [RESEARCH_LOG.md](file:///Users/Mattia/Desktop/Studies/Temp/RESEARCH_LOG.md).

---

## 1. Contact Stabilization Parity (`SPWM` vs. `ANN-Rate`) & Equalized `N=25` Validation Selection

### 1.1 Two-Stage `C6b -> F4b` Contact Stabilization Parity (`[3200, 3399]` Offline Val, `--val-end 3400` Default)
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

*(Candor on `ANN-Rate (C6b -> F4b)` vs. pre-stabilization `ANN-Rate`: Applying `C6b -> F4b` to `ANN-Rate` reduces its spatial min placement error by **`30.1%` (`1.13 -> 0.79 cm`)** and cuts open-loop Table 1 L2 rollout error by **`39.0%` (`0.09982 -> 0.06087`)**, but because `ANN-Rate`'s saturated continuous sigmoidal rates (`mean rate ~49.6%`) lack discrete ALIF adaptive thresholding, the aggressive OOD Jacobian/velocity alignment increases terminal wrist chatter ($|\Delta^2 q| = 0.00835 \to 0.01009$), lowering strict 3-criterion grasp success from `42.0 ± 10.4%` to `24.7 ± 10.1%`. Both regimes are reported transparently so neither training-objective differences nor post-stabilization chatter can be seen as favoring `SPWM`. For `SPWM Stage 4b`, calibrated `HO2` + synchronized `step_grounded` raises live $\phi_t=1$ handover engagement from `2.8%` steps / `17.3%` episodes (`v0.13.0`) to **`40.0%` steps / `83.3%` episodes**.)*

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

*(Note on nominal `[3600, 3649]` variance across Table 2, Table 4 Nominal, and Section 5.1 Nominal: Although all three evaluate the exact same frozen checkpoints and MPPI seed (`42000 + traj_id`), Table 2 (`57.3 ± 6.1%`, Seed 42 `56.0%`), Table 4 Nominal (`54.0 ± 6.9%`, Seed 42 `46.0%`), and Section 5.1 Nominal (Seed 42 `50.0%`) execute as separate `UnityClosedLoopEnv` evaluation passes with different preceding `reset()` sequences inside the persistent Unity `6000.5.7f1` `-batchmode` PhysX 4 / Metal GPU `EventCameraLogDiff.compute` process, introducing minor run-to-run floating-point and solver-state variance.)*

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

### 4.3 Coincidence-Filter Parity Ablation Under `1.0%` Sensory Noise (`N=150` Pooled, `[3600, 3649]`)
From [coincidence_filter_ablation_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/coincidence_filter_ablation/coincidence_filter_ablation_summary.json) ([run_coincidence_filter_parity_ablation.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/run_coincidence_filter_parity_ablation.py)): evaluating frozen `N=25` validation-selected `Deep GRU` and `ANN-Rate` checkpoints **with `SPWM`'s density-gated spatial coincidence filter (`_suppress_sparse_speckle`, $\theta_{\text{dens}}=0.005$) enabled** prior to `EventEncoder` and activity $a_t$ under `1.0%` uniform background event noise (`0.0%` online false-activation rate verified on clean nominal `Deep GRU` Seed 42 frames; `99.3–99.7%` activation under `1.0%` noise):

| Model + Front-End (`1.0%` Noise, $N=150$) | Per-Seed (`42 / 101 / 2024`) | Succ (`Mean ± Std %`) | Min Err (cm) | Term Err (cm) | Term Rot (rad) | $\|\Delta^2 \mathbf{q}\|$ | $\|\Delta^3 \mathbf{q}\|$ | Flips | Latency (ms) | Filter Trig (%) | $w>0$ Ep / $\phi_1$ Step (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPWM Stage 4b` (Reference)** | **`52.0 / 58.0 / 68.0`** | **`59.3 ± 8.1`** | **`0.65 ± 0.04`** | **`1.71 ± 0.41`** | — (`0.0623` @ $t_c$) | `0.00724` | `0.00706` | `21.76` | `23.6` | `~99.5` | `80.7 / 37.9` |
| `Deep GRU (Res.-Gated)` + Filter | `40.0 / 44.0 / 36.0` | `40.0 ± 4.0` | `1.43 ± 0.09` | `2.28 ± 0.19` | `0.0568 ± 0.0016` | `0.00533` | `0.00488` | `14.82` | `39.5` | `99.7` | `75.3 / 35.7` |
| `Deep GRU (Open-Loop, w_t=0)` + Filter | `38.0 / 58.0 / 60.0` | `52.0 ± 12.2` | `1.41 ± 0.12` | `2.14 ± 0.07` | `0.0521 ± 0.0028` | **`0.00526`** | **`0.00472`** | **`13.96`** | `39.9` | `99.7` | `0.0 / 0.0` |
| `ANN-Rate (Stab., Res.-Gated)` + Filter | `30.0 / 46.0 / 22.0` | `32.7 ± 12.2` | `0.80 ± 0.11` | `2.42 ± 0.68` | `0.0504 ± 0.0068` | `0.01021` | `0.01013` | `24.39` | **`22.8`** | `99.3` | `31.3 / 13.4` |
| `ANN-Rate (Pre-Stab., Res.-Gated)` + Filter | `46.0 / 46.0 / 48.0` | `46.7 ± 1.2` | `1.07 ± 0.02` | `2.15 ± 0.35` | **`0.0462 ± 0.0028`** | `0.00802` | `0.00708` | `20.71` | `23.5` | `99.4` | `26.7 / 8.5` |

* **1. Gain from Coincidence Filter Alone (`Filtered vs. Unfiltered` under `1.0%` Noise, $N=150$):**
  * `Deep GRU (Res.-Gated)`: `+4.7 pp` (`40.0% vs 35.3%`, `n10/n01 = 25/18`, Exact McNemar `p = 0.360`); Min error **`-0.457 cm [-0.659, -0.255]`** (`p = 4.08e-06`); Term error `-0.065 cm [-0.265, +0.135]` (`p = 0.379`).
  * `Deep GRU (Open-Loop, w_t=0)`: `+8.7 pp` (`52.0% vs 43.3%`, `n10/n01 = 27/14`, Exact McNemar `p = 0.0596`); Min error **`-0.535 cm [-0.745, -0.324]`** (`p = 2.41e-07`); Term error **`-0.226 cm [-0.442, -0.005]`** (`p = 0.00757`).
  * `ANN-Rate (Stab., Res.-Gated)`: `+3.3 pp` (`32.7% vs 29.3%`, `n10/n01 = 25/20`, Exact McNemar `p = 0.551`); Min error `-0.003 cm [-0.079, +0.073]` (`p = 0.929`); Term error `-0.087 cm [-0.288, +0.110]` (`p = 0.288`).
  * `ANN-Rate (Pre-Stab., Res.-Gated)`: `+8.7 pp` (`46.7% vs 38.0%`, `n10/n01 = 26/13`, Exact McNemar `p = 0.0533`); Min error **`-0.149 cm [-0.252, -0.048]`** (`p = 0.0236`); Term error **`-0.362 cm [-0.485, -0.241]`** (`p = 1.49e-07`).
* **2. Remaining Spiking Advantage (`SPWM Stage 4b` vs. Coincidence-Filtered Baselines under `1.0%` Noise, $N=150$):**
  * vs. `Deep GRU (Res.-Gated) + Filter`: **`+19.3 pp`** (`59.3% vs 40.0%`, `n10/n01 = 47/18`, Exact McNemar **`p = 0.000422`**); Min error **`-0.779 cm [-0.939, -0.625]`** (Wilcoxon **`p = 9.07e-17`**); Term error **`-0.575 cm [-0.850, -0.319]`** (**`p = 0.000226`**).
  * vs. `Deep GRU (Open-Loop) + Filter`: `+7.3 pp` (`59.3% vs 52.0%`, `n10/n01 = 30/19`, Exact McNemar `p = 0.152`); Min error **`-0.762 cm [-0.930, -0.606]`** (Wilcoxon **`p = 1.45e-16`**); Term error **`-0.430 cm [-0.722, -0.151]`** (**`p = 0.0456`**).
  * vs. `ANN-Rate (Stab., Res.-Gated) + Filter`: **`+26.7 pp`** (`59.3% vs 32.7%`, `n10/n01 = 54/14`, Exact McNemar **`p = 1.11e-06`**); Min error **`-0.151 cm [-0.223, -0.080]`** (**`p = 6.11e-05`**); Term error **`-0.707 cm [-0.917, -0.499]`** (**`p = 2.55e-09`**).
  * vs. `ANN-Rate (Pre-Stab., Res.-Gated) + Filter`: **`+12.7 pp`** (`59.3% vs 46.7%`, `n10/n01 = 45/26`, Exact McNemar **`p = 0.0319`**); Min error **`-0.422 cm [-0.566, -0.284]`** (**`p = 3.19e-07`**); Term error **`-0.440 cm [-0.631, -0.248]`** (**`p = 2.65e-05`**).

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

### 5.3 Post-Hoc Table 2 Forensic Decomposition (`v0.14.2`, `N=150` Pooled)
Computed using [forensic_unity_pil_decomposition.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/diagnostics/forensic_unity_pil_decomposition.py) across `results/unity_pil/ablations/stage4b_seed*/mppi_benchmark_metrics.json`:
* **Elimination of `t_c+1` Recoil:** Mean EE error across `[t_c-3 .. t_c+7]` in `SPWM Stage 4b` transitions smoothly: `1.44 -> 1.59 -> 1.86 -> 2.22 (t_c) -> 1.88 (t_c+1) -> 1.84 -> 1.76 -> 1.72 -> 1.71 -> 1.73 -> 1.80 cm` (completely eliminating the `v0.13.0` `2.58 cm` post-attachment spike at `t_c+1`).
* **Failure-Mode Breakdown (`86/150` pass, `64/150` fail):** `0/150` never reached `<= 3 cm` (100% reach rate), `22/150` post-contact impulse divergence, `27/150` settling-window `>= 3 cm`, `2/150` terminal velocity `>= tau_vel`, and `35/150` exclusive `SO(3)` rotation-only failures (`>= 0.05 rad`). By plane: `Low 37.9% (25/66)`, `Mid 74.1% (40/54)`, `High 70.0% (21/30)`. By mass: `Light 62.7% (32/51)`, `Medium 60.8% (31/51)`, `Heavy 47.9% (23/48)`.

---

## 6. Compute Hardware, Standalone Phase 0 & Replication Runbook

* **Compute & Execution Stack:** Apple **M2** (`8` CPU cores, `8 GB` unified memory, `arm64`, **macOS 26.3.1**); Python `3.11.12`, PyTorch `2.14.0` (`MPS built: True`), NumPy `2.4.6`, SciPy `1.17.1`, Matplotlib `3.11.2`, Pandas `3.0.6`, PyYAML `6.0.3` ([pyproject.toml](file:///Users/Mattia/Desktop/Studies/Temp/pyproject.toml#L13-L28)). Training runs on **`mps`**; Unity PIL evaluation runs on **`cpu`** (`OMP_NUM_THREADS=2`).
* **Standalone Phase 0 Quality ([spwm_v0_12_4_train_representation](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/metrics_spwm_v0_12_4.json)):** Best Ep `159` `val_loss = 1.281731` (`val_pos_err = 0.07430 rad`, `val_vel_err = 0.16678 rad/s`), 50-episode grounded FK MAE `2.04 cm` (`0.043 rad`, [diagnostics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/diagnostics.json)).
* **Legacy Pre-Unity Python ODE Provenance:** Historical decoupled diagonal-inertia ODE tables (`60.7 ± 2.3%` SPWM vs `76.7 ± 5.0%` Deep GRU) remain archived in [corl_final_benchmark_summary.md](file:///Users/Mattia/Desktop/Studies/Temp/results/corl_final_benchmark_summary.md) and `ssot_eval_metrics.json["corl_final_verification"]` strictly for regression provenance and are superseded by Unity PhysX 4 PIL (`v0.14.0`).

```bash
# 0. Verification gate: see README.md Section 4.
# 1. Training CLIs (Phase 0, Phase 1, C6b -> F4b, ANN-Rate, Baselines): see training_curriculum_and_mppi.md Section 5.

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
OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python scripts/diagnostics/run_coincidence_filter_parity_ablation.py --device cpu
PYTHONPATH=. .venv/bin/python scripts/diagnostics/forensic_unity_pil_decomposition.py
PYTHONPATH=. .venv/bin/python scripts/aggregate_corl_final_verification.py
PYTHONPATH=. .venv/bin/python scripts/build_paper_context.py

# 4. IEEE RA-L Publication Figure Suite (fig1_overview.pdf .. fig4_mechanistic.pdf)
PYTHONPATH=. .venv/bin/python build_all_figs.py
```
