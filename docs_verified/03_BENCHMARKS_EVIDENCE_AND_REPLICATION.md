# 03 — Benchmarks, Verified Evidence & Replication Runbook (`v0.14.0`)

All primary closed-loop control metrics (`v0.14.0`) execute inside live synchronous **Unity `6000.5.7f1` PhysX 4 Featherstone + 3D `EventCameraLogDiff.compute` Physics-in-the-Loop (`--unity-pil`)** ([UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py)), with rigid `FixedJoint` attachment (`payload_attached = (t >= t_c)`), causal outer proportional tracking lead (`kp_outer = 4.0`), synchronized `step_grounded` (`dyn_state.z_prev = curr_z.detach()`, `action = u_exec`), calibrated SE(3)/sag handover (`HO2`), density-gated `_suppress_sparse_speckle`, and identical `N=25` validation-split (`[3200, 3224]`) checkpoint selection across all models prior to unseen test evaluation (`[3600, 3649]`).

An episode counts as a grasp success iff (i) end-effector position error stays `< 3.0 cm` across the final 3-step settling window, (ii) terminal $\text{SO}(3)$ orientation error `< 0.05 rad`, and (iii) terminal joint velocity $\|\dot{\mathbf{q}}(t_{\text{grasp}})\|_2 < \tau_{\text{vel}} = \max(1.5, 1.1\|\dot{\mathbf{q}}^*_{t_{\text{grasp}}}\|_2)\,\text{rad/s}$.

**SSOT Evidence:** [unity_pil_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/unity_pil_summary.json), [val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json), [training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json), [comparative_metrics_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json), [contact_stabilization_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json), [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json), [energy_profiling_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/energy_profiling/energy_profiling_metrics.json), [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json), [ssot_eval_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ssot_eval_metrics.json), and [RESEARCH_LOG.md](file:///Users/Mattia/Desktop/Studies/Temp/RESEARCH_LOG.md).

---

## 1. Contact Stabilization Parity & Equalized `N=25` Validation Selection

### 1.1 Two-Stage `C6b -> F4b` Contact Stabilization Parity (`[3200, 3599]` Offline Val)
From `contact_stabilization_metrics.json` across Seeds `42` ([s42](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json)), `101` ([s101](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_101_m1/contact_stabilization_metrics.json)), and `2024` ([s2024](file:///Users/Mattia/Desktop/Studies/Temp/results/multiseed/seed_2024_m1/contact_stabilization_metrics.json)) (`392,141` total params: `224,993` trainable `predictor + critic`, `167,148` frozen Phase 0):

| Seed | Phase 0 Max Diff | ALIF Rate | `C6b` Best Ep / Score | `F4b` Best Ep / Score | `t2 H=100` EE / Vel | `t15 H=1` Vel MSE | `cw_ol` EE / Vel / `q5` Vel | Critic Std (`Corr`) | Wall-Clock (`MPS`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | **`0.00e+00`** | `12.26%` | `50` / `4.308` | `30` / `4.387` | `1.09 cm` / `0.00788` | `0.01794` | `1.56 cm` / `0.02368` / `0.00348` | `0.0356` (`0.480`) | `475.9 s` |
| `101` | **`0.00e+00`** | `12.23%` | `50` / `4.386` | `30` / `4.451` | `1.11 cm` / `0.00784` | `0.01633` | `1.63 cm` / `0.02406` / `0.00365` | `0.0334` (`0.493`) | `463.0 s` |
| `2024` | **`0.00e+00`** | `11.91%` | `50` / `4.333` | `30` / `4.377` | `1.10 cm` / `0.00795` | `0.01554` | `1.56 cm` / `0.02409` / `0.00323` | `0.0360` (`0.369`) | `463.6 s` |

*(Additional scalars: `t2 H=100` rotation errors `0.0401 / 0.0404 / 0.0401 rad`, `cw_ol` rotation errors `0.0396 / 0.0392 / 0.0392 rad`, `pred_norm = 8.54 / 15.79 / 16.30`, `diss_b_mean = -0.207 / -0.880 / -0.899`.)*

### 1.2 Equalized Unity PhysX 4 `N=25` Validation Selection (`[3200, 3224]`) & Compute Parity
Before any test evaluation on `[3600, 3649]`, all `42` saved candidate checkpoints were evaluated identically inside synchronous Unity PhysX 4 on `[3200, 3224]` ([val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json)):

| Model | Selected Checkpoints (`42 / 101 / 2024`) | Val `Succ%` (`[3200, 3224]`) | Val Mean ± Std (`%`) | Val `Min / Term` (`cm`) | Val $\phi_1$ $w>0$ (`%`) | All Candidate Val `Succ%` (`p1 / p2 / p3 / p4 / model` or `pre / model`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`SPWM`** | `model` / `phase_4` / `model` | `76.0 / 80.0 / 76.0` | **`77.3 ± 2.3`** | `0.61/1.37`, `0.64/1.97`, `0.59/1.63` | `44.0 / 27.5 / 38.5` | `s42: 36/48/44/60/76`; `s101: 40/68/68/80/64`; `s2024: 36/28/24/68/76` |
| `ANN-Rate` | `phase_4` / `phase_4` / `phase_4` | `56.0 / 32.0 / 68.0` | `52.0 ± 18.3` | `1.01/1.67`, `1.14/2.82`, `0.83/1.80` | `8.5 / 5.5 / 11.0` | `s42: 20/28/8/56/28`; `s101: 8/12/4/32/24`; `s2024: 36/32/20/68/64` |
| `Deep GRU` | `model` / `model` / `model` | `56.0 / 44.0 / 36.0` | `45.3 ± 10.1` | `0.80/1.48`, `1.38/2.71`, `1.11/2.18` | `23.0 / 37.5 / 48.5` | `s42: 0.0 / 56.0`; `s101: 0.0 / 44.0`; `s2024: 0.0 / 36.0` |
| `Continuous RSSM` | `model` / `pre_dagger_60ep` / `model` | `16.0 / 24.0 / 20.0` | `20.0 ± 4.0` | `0.85/2.50`, `0.90/2.46`, `0.97/2.56` | `17.0 / 18.0 / 22.0` | `s42: 0.0 / 16.0`; `s101: 24.0 / 8.0`; `s2024: 12.0 / 20.0` |

*(Note: On `seed_101_m1`, `checkpoint_phase_4.pt` and `model.pt` have `0.0` parameter difference; selection picks the first highest-scoring tag per canonical order. Disjoint training wall-clock: `SPWM` Phase 0 `160` ep [`2.58 / 1.76 / 1.76 h`] + Phase 1 warmup [`240/240/260` ep] + `C6b->F4b` `50+30` ep [`7.9 / 7.7 / 7.7 min`]; `ANN-Rate` `160+240` ep [`5.67 / 5.61 / 5.74 h`]; `Continuous RSSM` `76/76/77` E2E ep [`0.98 / 0.95 / 0.96 h`]; `Deep GRU` `99/80/80` E2E ep [`1.33 / 1.12 / 1.11 h`]; `Continuous ConvLSTM` Seed 42 `54` ep [`1.30 h`].)*

---

## 2. Table 1 — Open-Loop SSOT Rollout ($N=400$ Test `[3600, 3999]`, $t_{\text{start}}=4$)

From [comparative_metrics_v0_12_4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json):

| Model Architecture | Params (Active) | Seeds | Pos $H=1$ | Pos $H=10$ | Pos $H=50$ | Pos $H=100$ | Vel $H=1$ | Vel $H=10$ | Vel $H=50$ | Vel $H=100$ | Overall L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Continuous ConvLSTM | `296,892` | `42` | **`0.00002`** | **`0.00012`** | **`0.00150`** | `0.00707` | **`0.00147`** | **`0.00553`** | **`0.01095`** | `0.33696` | `0.06597` |
| Deep GRU | `338,868` | `3` | `0.00003 ± 0.00001` | `0.00147 ± 0.00044` | `0.00195 ± 0.00003` | `0.00469 ± 0.00048` | `0.00203 ± 0.00019` | `0.01852 ± 0.00237` | `0.01332 ± 0.00024` | `0.08716 ± 0.01445` | `0.08903 ± 0.00010` |
| Continuous RSSM | `380,460` | `3` | `0.00007 ± 0.00004` | `0.00033 ± 0.00006` | `0.00174 ± 0.00004` | `0.00152 ± 0.00014` | `0.00153 ± 0.00186` | `0.01660 ± 0.00201` | `0.02256 ± 0.00088` | `0.02130 ± 0.00082` | `0.06522 ± 0.00224` |
| ANN-Rate | `392,141 (317,900)` | `3` | `0.00028 ± 0.00012` | `0.00249 ± 0.00032` | `0.00341 ± 0.00264` | `0.00210 ± 0.00063` | `0.00193 ± 0.00069` | `0.03356 ± 0.00511` | `0.02440 ± 0.01698` | `0.01183 ± 0.00715` | `0.09982 ± 0.03551` |
| **SPWM** | `392,141 (317,900)` | `3` | `0.00010 ± 0.00001` | `0.00035 ± 0.00003` | `0.00158 ± 0.00009` | **`0.00106 ± 0.00006`** | `0.00239 ± 0.00169` | `0.00616 ± 0.00048` | `0.01101 ± 0.00060` | **`0.00523 ± 0.00029`** | **`0.06038 ± 0.00301`** |

*(Additional SPWM 3-seed horizons: `H=5` Pos `0.00081 ± 0.00047` / Vel `0.01498 ± 0.00238`; `H=25` Pos `0.00065 ± 0.00009` / Vel `0.01308 ± 0.00118`. `SPWM` achieves **`3.0×` lower `H=10` velocity MSE** (`0.00616` vs `0.01852`), **`16.7×` lower `H=100` velocity MSE** (`0.00523` vs `0.08716`), and the lowest overall L2 error across all architectures.)*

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
| ANN-Rate (Open-Loop, $w_t=0$) | `46.0 / 22.0 / 50.0` | `39.3 ± 15.1` | `1.14 ± 0.19` | `2.41 ± 0.54` | `0.00828` | `0.00760` | `22.03` | **`23.5`** | `0.0 / 0.0` |
| ANN-Rate (Residual-Gated Online) | `48.0 / 30.0 / 48.0` | `42.0 ± 10.4` | `1.13 ± 0.20` | `2.34 ± 0.54` | `0.00835` | `0.00772` | `22.55` | **`23.5`** | `19.3 / 7.3` |
| SPWM Stage 4a (Open-Loop, $w_t \equiv 0$, Val-Sel.) | `44.0 / 52.0 / 58.0` | `51.3 ± 7.0` | `0.69 ± 0.05` | `2.03 ± 0.32` | `0.00710` | `0.00683` | `21.71` | **`23.5`** | `0.0 / 0.0` |
| **SPWM Stage 4b (Residual-Gated, Val-Sel.)** | **`56.0 / 52.0 / 64.0`** | **`57.3 ± 6.1`** | **`0.64 ± 0.07`** | **`1.80 ± 0.45`** | `0.00727` | `0.00722` | `22.85` | **`23.5`** | `83.3 / 40.0` |

*(Latency bolded for the world-model MPPI baselines at `23.5 ms/step`, `1.73×` faster than `Deep GRU` at `40.6 ms/step` and `1.46×` faster than `Continuous RSSM` at `34.3 ms/step`; Reactive BC does not run MPPI rollouts. Deep GRU Residual-Gated step handover mean `37.25%` rounded to `37.3%`.)*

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

| Condition | SPWM Stage 4b (`HO2` Res.-Gated) | SPWM Stage 4a ($w_t \equiv 0$) | ANN-Rate (Res.-Gated) | Deep GRU (Res.-Gated) |
| :--- | :---: | :---: | :---: | :---: |
| **Nominal Baseline** | `46/58/58` \| **`54.0 ± 6.9%`** (`0.0%`) / **`0.67`** / **`1.82`** (`84.7/41.1%`, `0.232`) | `50/46/50` \| `48.7 ± 2.3%` / **`0.67`** / `1.98` | `42/30/56` \| `42.7 ± 13.0%` / `1.12` / `2.36` (`21.3/7.3%`, `0.261`) | `40/52/44` \| `45.3 ± 6.1%` / `1.17` / `2.16` (`74.7/35.7%`, `0.241`) |
| **Sensory Noise (`1.0%`)** | `52/58/68` \| **`59.3 ± 8.1%`** (**`+9.9%`**) / **`0.65`** / **`1.71`** (`80.7/37.9%`, `0.232`) | `50/58/52` \| `53.3 ± 4.2%` (`+9.6%`) / `0.68` / `1.92` | `46/22/46` \| `38.0 ± 13.9%` (`-10.9%`) / `1.22` / `2.51` (`18.0/7.3%`, `0.239`) | `36/38/32` \| `35.3 ± 3.1%` (`-22.1%`) / `1.88` / `2.35` (`84.7/36.1%`, `0.227`) |
| **Payload Extrap. (`4.80 kg`)** | `36/34/42` \| **`37.3 ± 4.2%`** (**`-30.9%`**) / **`0.69`** / **`1.88`** (`78.7/36.3%`, `0.226`) | `26/38/24` \| `29.3 ± 7.6%` (`-39.7%`) / `0.75` / `2.17` | `22/18/30` \| `23.3 ± 6.1%` (`-45.3%`) / `1.13` / `2.31` (`20.7/6.7%`, `0.195`) | `22/12/10` \| `14.7 ± 6.4%` (`-67.6%`) / `1.25` / `2.39` (`74.0/34.3%`, `0.246`) |
| **Actuator Drift (`0.80× Fric`)** | `58/56/64` \| **`59.3 ± 4.2%`** (`+9.9%`) / `0.66` / **`1.80`** (`81.3/37.8%`, `0.228`) | `60/50/66` \| `58.7 ± 8.1%` (`+20.5%`) / **`0.65`** / `1.90` | `48/40/62` \| `50.0 ± 11.1%` (`+17.2%`) / `1.11` / `2.38` (`26.7/9.1%`, `0.199`) | `52/50/42` \| `48.0 ± 5.3%` (`+5.9%`) / `1.17` / `2.14` (`73.3/35.8%`, `0.241`) |
| **Actuator Drift (`1.20× Fric`)** | `44/58/54` \| **`52.0 ± 7.2%`** (**`-3.7%`**) / **`0.68`** / **`1.74`** (`83.3/37.8%`, `0.230`) | `48/44/46` \| `46.0 ± 2.0%` (`-5.5%`) / `0.71` / `1.93` | `38/24/42` \| `34.7 ± 9.5%` (`-18.8%`) / `1.18` / `2.41` (`21.3/6.8%`, `0.195`) | `34/38/40` \| `37.3 ± 3.1%` (`-17.6%`) / `1.21` / `2.22` (`72.0/34.8%`, `0.241`) |

* **Pooled Multi-Condition Summary (`N=750` episodes per model across all 5 conditions):**
  * **`SPWM Stage 4b` = `52.40%` (`393/750`)** vs. **`Deep GRU` = `36.13%` (`271/750`, `+16.27 pp`, `197/75`, Exact McNemar `p = 8.34e-14`)**, **`ANN-Rate` = `37.73%` (`283/750`, `+14.67 pp`, `204/94`, `p = 1.70e-10`)**, and **`SPWM Stage 4a` = `47.20%` (`354/750`, `+5.20 pp`, `114/75`, `p = 0.00557`)**.

### 4.2 Exact McNemar & 10,000-Bootstrap Wilcoxon Paired Significance Tests
From [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json) (plus direct `Deep GRU Open-Loop` parity check):

| Scope (`N`) | Comparison (`A vs. B`) | `A vs. B Succ%` ($\Delta$ pp, `n10/n01`) | Exact McNemar $p$ | Min Err Diff `A - B` (`95% Boot CI`, cm) | Wilcoxon Min $p$ | Term Err Diff `A - B` (`95% Boot CI`, cm) | Wilcoxon Term $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Table 2 (`150`)** | `SPWM 4b` vs `Deep GRU (Res.-Gated)` | `57.3 vs 44.0` (**`+13.3`**, `38/18`) | **`0.0105`** | **`-0.547 [-0.679, -0.422]`** | **`1.08e-14`** | **`-0.364 [-0.641, -0.106]`** | **`0.0144`** |
| **Table 2 (`150`)** | `SPWM 4b` vs `Deep GRU (Open-Loop)` | `57.3 vs 56.7` (`+0.7`, `27/26`) | `1.0` | **`-0.469`** | **`7.93e-12`** | `-0.142` | `0.7662` |
| **Table 2 (`150`)** | `SPWM 4b` vs `ANN-Rate (Res.-Gated)` | `57.3 vs 42.0` (**`+15.3`**, `43/20`) | **`0.00515`** | **`-0.496 [-0.655, -0.340]`** | **`5.05e-08`** | **`-0.535 [-0.751, -0.315]`** | **`9.39e-06`** |
| **Table 2 (`150`)** | `SPWM 4b` vs `Continuous RSSM` | `57.3 vs 9.3` (**`+48.0`**, `76/4`) | **`2.76e-18`** | **`-0.409 [-0.519, -0.301]`** | **`3.28e-11`** | **`-0.695 [-0.940, -0.457]`** | **`2.32e-07`** |
| **Table 2 (`150`)** | `SPWM 4b` vs `SPWM 4a` | `57.3 vs 51.3` (`+6.0`, `22/13`) | `0.175` | **`-0.054 [-0.099, -0.012]`** | **`0.0277`** | **`-0.232 [-0.356, -0.109]`** | **`2.53e-04`** |
| **T4 Nom (`150`)** | `SPWM 4b` vs `GRU` / `ANN` | `+8.7` (`32/19`) / **`+11.3`** (`40/23`) | `0.0919` / **`0.0430`** | **`-0.505`** / **`-0.453`** | **`1.99e-12`** / **`7.92e-07`** | **`-0.340`** / **`-0.533`** | **`0.0263`** / **`2.76e-06`** |
| **T4 `1%` (`150`)** | `SPWM 4b` vs `GRU` / `ANN` | **`+24.0`** (`51/15`) / **`+21.3`** (`52/20`) | **`1.01e-05`** / **`2.08e-04`** | **`-1.236 [-1.423, -1.051]`** / **`-0.571`** | **`4.69e-21`** / **`8.00e-09`** | **`-0.640`** / **`-0.801`** | **`2.04e-06`** / **`1.03e-09`** |
| **T4 `4.80kg` (`150`)** | `SPWM 4b` vs `GRU` / `ANN` | **`+22.7`** (`39/5`) / **`+14.0`** (`29/8`) | **`1.41e-07`** / **`7.53e-04`** | **`-0.570 [-0.703, -0.447]`** / **`-0.448`** | **`1.33e-15`** / **`3.48e-08`** | **`-0.508`** / **`-0.434`** | **`1.87e-04`** / **`3.59e-05`** |
| **T4 `0.80×` (`150`)** | `SPWM 4b` vs `GRU` / `ANN` | **`+11.3`** (`38/21`) / `+9.3` (`38/24`) | **`0.0363`** / `0.0980` | **`-0.509`** / **`-0.448`** | **`3.41e-13`** / **`5.79e-08`** | **`-0.344`** / **`-0.587`** | **`0.0409`** / **`9.15e-07`** |
| **T4 `1.20×` (`150`)** | `SPWM 4b` vs `GRU` / `ANN` | **`+14.7`** (`37/15`) / **`+17.3`** (`45/19`) | **`0.00319`** / **`0.00156`** | **`-0.524`** / **`-0.498`** | **`1.40e-12`** / **`2.05e-07`** | **`-0.479`** / **`-0.669`** | **`0.00131`** / **`3.45e-08`** |
| **T4 `4b vs 4a`** | `Nom` / `1%` / `4.80kg` / `0.80×` / `1.20×` | `+5.3 / +6.0 / +8.0 / +0.7 / +6.0` | `0.268 / 0.163 / 0.0884 / 1.0 / 0.200` | `-0.002 / -0.035 / -0.067 / +0.011 / -0.026` | `0.974 / 0.0391 / 0.0158 / 0.599 / 0.467` | **`-0.155 / -0.207 / -0.288`** / `-0.107` / **`-0.189`** | **`0.0154 / 0.00235 / 4.71e-06`** / `0.107` / **`0.00696`** |
| **T4 Pooled (`750`)** | `SPWM 4b` vs `GRU` / `ANN` / `4a` | **`+16.27 / +14.67 / +5.20`** | **`8.34e-14 / 1.70e-10 / 0.00557`** | **`-0.669 / -0.484 / -0.024`** | **`3.59e-68 / 4.31e-33 / 0.0387`** | **`-0.462 / -0.605 / -0.189`** | **`4.99e-13 / 5.07e-30 / 7.41e-11`** |

* **Transparent Parity Candor (`Deep GRU Open-Loop` vs `Residual-Gated`):** Under the identical shared `HO2` handover rule, `Deep GRU (Residual-Gated)` triggers visual handover on `74.0%` of episodes / `37.25%` of $\phi_t=1$ steps without `SPWM`'s `K_gate` / stasis / coincidence protection, regressing `-12.7 pp` relative to `Deep GRU (Open-Loop)` (`56.7% -> 44.0%`). Even against **`Deep GRU (Open-Loop, 56.7%)`**, `SPWM Stage 4b` (`57.3%`) delivers equal/higher nominal grasp rate (`+0.67 pp`, `27/26`, McNemar `p = 1.0`), **more than `1.7×` lower min placement error (`0.64 vs 1.10 cm`, Wilcoxon `p = 7.93e-12`)**, `1.73×` faster CPU MPPI latency (`23.5 vs 40.6 ms/step`), and `16.7×` lower `H=100` velocity MSE (`0.00523 vs 0.08716`). Conversely, `SPWM Stage 4b` actively **benefits** `+6.0 pp` in Table 2 and `+5.20 pp` (`p = 0.00557`) across pooled `N=750` Table 4 from live 3D visual loop closure (`83.3% / 40.0%`).

---

## 5. Mechanistic ALIF vs. `ANN-Rate`, Forensic Resolution, Energy (`Table 5`) & Audits

### 5.1 Mechanistic ALIF vs. `LIF` vs. `ANN-Rate` (`Seed 42`, `[3600, 3649]`)
From [alif_vs_ann_mechanism.json](file:///Users/Mattia/Desktop/Studies/Temp/results/diagnostics/alif_vs_ann_mechanism.json):

| Variant | $\|\partial p / \partial E\|_F$ (`Mean / Med / P95`) | $\|\partial s / \partial E\|$ | Zero-Delta Frac (`1%` Noise) | $\|p_t\|_2$ (`Clean / 1%`) | $z$ Disp (`Pre -> Post`) | Mean Act | Unity PIL `Succ%` (`Nom / 1% / 4.80kg`) | Unity PIL `Min / Term` (`Nom`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM (`ALIF`, $\gamma=0.18$)** | `0.00621 / 0.00301 / 0.01615` | `0.05639` | **`99.84%`** (`0.99838`) | `8.067 / 8.062` | `0.701 -> 0.587` | **`0.1226`** | `50.0 / 64.0 / 42.0%` | **`0.63 / 1.51 cm`** |
| SPWM-LIF ($\gamma=0.00$) | `0.00758 / 0.00437 / 0.01866` | `0.06075` | `99.82%` (`0.99822`) | `8.090 / 8.082` | `0.921 -> 1.139` | `0.2120` | **`58.0`** / `58.0 / 36.0%` | `0.68 / 1.56 cm` |
| ANN-Rate (Continuous) | **`0.00198 / 0.00165 / 0.00460`** | `0.00008` | `1.61%` (`0.01606`) | `6.485 / 6.495` | `0.282 -> 0.289` | `0.4945` | `46.0 / 44.0 / 20.0%` | `1.16 / 2.18 cm` |

* **`ALIF` Isolates Noise & Heavy Payload:** `ALIF` (`gamma=0.18`) preserves **`99.84%`** single-step spike-memory masking under `1.0%` noise (`1.61%` for saturated `0.4945`-rate `ANN-Rate`), contracts pre-to-post-attachment latent dispersion (`0.701 -> 0.587`, whereas unadapted `LIF` expands `0.921 -> 1.139` with `0.2120` firing rate), and outperforms `LIF` by **`+6.0 pp`** under `1.0%` noise (`64.0% vs 58.0%`) and **`+6.0 pp`** under `4.80 kg` payload extrapolation (`42.0% vs 36.0%`) on Seed 42 Unity PIL.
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
# 0. AST anti-fallback check + offline test suite (103 unit + 1 live Unity parity test = 104 total)
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q
.venv/bin/pytest tests/test_unity_bridge_parity.py -v -s   # requires Unity 6000.5.7f1

# 1. C6b -> F4b Contact Stabilization (3 seeds from checkpoint_phase_1.pt)
PYTHONPATH=. .venv/bin/python experiments/train_m1_contact_stabilization.py --seeds 42 101 2024 --device mps

# 2. Open-loop SSOT (Table 1) & 3-seed Energy / ALIF vs ANN mechanism
PYTHONPATH=. .venv/bin/python scripts/eval_table1_ssot.py
PYTHONPATH=. .venv/bin/python experiments/profile_energy_sops.py
PYTHONPATH=. .venv/bin/python scripts/diagnostics/analyze_alif_vs_ann_mechanism.py --seed 42 --device cpu
PYTHONPATH=. .venv/bin/python experiments/audit_ann_rate_tuning.py --device mps --batch-size 64

# 3. Unity PhysX 4 PIL N=25 validation selection, Tables 2-4, paired tests, forensics & PAPER_CONTEXT
PYTHONPATH=. .venv/bin/python scripts/run_unity_pil_val_selection.py --device cpu
PYTHONPATH=. .venv/bin/python scripts/run_unity_pil_benchmarks.py --device cpu
PYTHONPATH=. .venv/bin/python scripts/diagnostics/export_training_budget_parity.py
PYTHONPATH=. .venv/bin/python scripts/diagnostics/compute_paired_significance.py
PYTHONPATH=. .venv/bin/python scripts/diagnostics/forensic_unity_pil_decomposition.py
PYTHONPATH=. .venv/bin/python scripts/aggregate_corl_final_verification.py
PYTHONPATH=. .venv/bin/python scripts/build_paper_context.py
```
