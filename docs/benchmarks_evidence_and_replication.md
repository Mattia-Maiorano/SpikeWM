# 03 — Benchmarks, Verified Evidence & Replication Runbook (`v0.15.0`)

All primary closed-loop control metrics (`v0.15.0`) execute inside live synchronous **Unity `6000.5.7f1` PhysX 4 Featherstone + 3D `EventCameraLogDiff.compute` Physics-in-the-Loop (`--unity-pil`)** ([UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs), [unity_env.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/data/unity_env.py)), under the aligned protocol: `t_contact = obs0.grasp_lock_step` (strict assert `== p1[0] + 7`), `t == t_contact` `< 3.0 cm` proximity-gated latching + mandatory `payload_attached == True`, `[t_contact - 20, t_contact + 10]` loaded heft, `u_exec` parity, synchronized `step_grounded` (`dyn_state.z_prev = curr_z.detach()`), 3-branch residual-gated handover (`HO2` RGH), density-gated `_suppress_sparse_speckle`, identical `CW→SA` M1 contact-stabilization training applied to both `SPWM` and `ANN-Rate` (`results/cw_sa_aligned/`), and identical `N=25` validation-split (`[3200, 3224]`) checkpoint selection across all models prior to unseen test evaluation (`[3600, 3649]`).

An episode's grasp success follows the strict 4-criterion definition in [training_curriculum_and_mppi.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/training_curriculum_and_mppi.md) Section 4.

**SSOT Evidence:** [PAPER_TABLES_SUMMARY.md](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/PAPER_TABLES_SUMMARY.md), [table1_open_loop_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/table1_open_loop_metrics.json), [table2_table3_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/table2_table3_summary.json), [table4_robustness_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/table4_robustness_summary.json), [val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json), [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json), [coincidence_filter_ablation_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/coincidence_filter_ablation/coincidence_filter_ablation_summary.json), [forensics_and_fig2_fig4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/forensics_and_fig2_fig4.json), [energy_profiling_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/energy_profiling/energy_profiling_metrics.json), [audit_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/ann_ablation/tuning_audit_seed42/audit_summary.json), and [RESEARCH_LOG.md](file:///Users/Mattia/Desktop/Studies/Temp/RESEARCH_LOG.md).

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

### 1.2 Equalized Unity PhysX 4 `N=25` Validation Selection (`[3200, 3224]`)
Before any test evaluation on `[3600, 3649]`, all candidate checkpoints were evaluated identically inside synchronous Unity PhysX 4 on `[3200, 3224]` ([val_checkpoint_selection.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/val_checkpoint_selection.json)):

| Model | Selected Checkpoints (`42 / 101 / 2024`) | Val `Succ%` (`[3200, 3224]`) | Val Mean ± Std (`%`) |
| :--- | :--- | :---: | :---: |
| **`SPWM (CW→SA)`** | `best_model` / `checkpoint_phase_4` / `checkpoint_phase_4` | `68.0 / 84.0 / 64.0` | **`72.0 ± 10.6`** |
| `ANN-Rate (Pre-CW→SA)` | `checkpoint_phase_4` / `checkpoint_phase_4` / `best_model` | `68.0 / 48.0 / 76.0` | `64.0 ± 14.4` |
| `ANN-Rate (CW→SA)` | `model` / `checkpoint_phase_3` / `checkpoint_phase_3` | `72.0 / 56.0 / 44.0` | `57.3 ± 14.0` |
| `Deep GRU` | `model` / `model` / `model` | `72.0 / 36.0 / 56.0` | `54.7 ± 18.0` |
| `Continuous RSSM` | `model` / `model_pre_dagger_60ep` / `model_pre_dagger_60ep` | `8.0 / 16.0 / 20.0` | `14.7 ± 6.1` |

---

## 2. Table 1 — Open-Loop SSOT Rollout ($N=400$ Test `[3600, 3999]`, $t_{\text{start}}=4$)

From [table1_open_loop_metrics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/table1_open_loop_metrics.json):

| Model Architecture | Params (Active) | Seeds | Pos $H=1$ | Pos $H=10$ | Pos $H=50$ | Pos $H=100$ | Vel $H=1$ | Vel $H=10$ | Vel $H=100$ | Overall L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Continuous ConvLSTM | `296,892` | `42` | `0.00002 ± 0.00001` | **`0.00012 ± 0.00014`** | **`0.00150 ± 0.00675`** | `0.00707 ± 0.00428` | `0.00147 ± 0.00040` | **`0.00553 ± 0.00845`** | `0.33696 ± 0.28924` | `0.0660` |
| Deep GRU | `338,868` | `3` | `0.00003 ± 0.00002` | `0.00147 ± 0.00243` | `0.00195 ± 0.00649` | `0.00469 ± 0.00439` | `0.00203 ± 0.00166` | `0.01852 ± 0.02041` | `0.08716 ± 0.04571` | `0.0890` |
| Continuous RSSM | `380,460` | `3` | **`0.00001 ± 0.00000`** | `0.00029 ± 0.00046` | `0.00168 ± 0.00685` | `0.00145 ± 0.00283` | **`0.00037 ± 0.00015`** | `0.01699 ± 0.03169` | `0.02103 ± 0.02476` | `0.0621` |
| ANN-Rate (`CW→SA`) | `392,141 (317,900)` | `3` | `0.00015 ± 0.00007` | `0.00034 ± 0.00054` | `0.00166 ± 0.00713` | `0.00124 ± 0.00264` | `0.00105 ± 0.00010` | `0.01187 ± 0.02360` | `0.00552 ± 0.01820` | `0.0622` |
| **SPWM (`CW→SA`)** | `392,141 (317,900)` | `3` | `0.00009 ± 0.00008` | `0.00045 ± 0.00082` | `0.00154 ± 0.00700` | **`0.00106 ± 0.00261`** | `0.00175 ± 0.00061` | `0.00794 ± 0.01602` | **`0.00522 ± 0.01765`** | **`0.0593`** |

---

## 3. Table 2 & Table 3 — Unity PhysX 4 Closed-Loop PIL Nominal Control & Ablations (`[3600, 3649]`)

### 3.1 Table 2 — 3-Seed Closed-Loop PIL Across Models & Operating Regimes (`N=50` × `3` Seeds)
From [table2_table3_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/table2_table3_summary.json):

| Method (`50` Test Episodes `[3600, 3649]`) | Regime | Prox. Attach (%) | PIL Succ (%) | Min Err (cm) | Term Err (cm) | Final Rot (rad) | $\|\Delta^2 q\|$ | Flips | Latency (ms) | $w>0$ Ep / Step (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Privileged Jacobian-IK + PD (Oracle)* | *Classical* | *`100.0`* | *`26.0`* | *`0.56`* | *`2.49`* | *—* | *`0.00479`* | *`13.0`* | *`5.15`* | *—* |
| Reactive BC (`322,210` params, Seed 42) | `1-seed` | `60.0` | `8.0` | `1.38` | `4.71` | — | `0.00634` | `28.9` | `3.23` | — |
| Continuous RSSM | OL | `74.7 ± 4.6` | `9.3 ± 1.2` | `0.87 ± 0.01` | `3.56 ± 0.15` | `0.0685 ± 0.0002` | `0.02920` | `64.8` | `31.48` | `0.0 / 0.0` |
| Continuous RSSM | Un-gated | `79.3 ± 3.1` | `10.0 ± 4.0` | `0.84 ± 0.01` | `3.52 ± 0.44` | `0.0652 ± 0.0013` | `0.02914` | `64.3` | `31.58` | `100.0 / 100.0` |
| Continuous RSSM | RGH | `76.0 ± 3.5` | `10.7 ± 4.2` | `0.86 ± 0.03` | `3.49 ± 0.23` | `0.0652 ± 0.0034` | `0.02910` | `64.9` | `31.50` | `95.3 / 34.1` |
| Deep GRU | OL | `83.3 ± 14.0` | `47.3 ± 11.0` | `0.92 ± 0.30` | `2.57 ± 0.26` | `0.0494 ± 0.0081` | **`0.00445`** | **`15.7`** | `38.82` | `0.0 / 0.0` |
| Deep GRU | Un-gated | `72.0 ± 18.3` | `24.7 ± 16.0` | `1.03 ± 0.21` | `3.36 ± 0.39` | `0.0693 ± 0.0170` | `0.00657` | `24.8` | `38.88` | `100.0 / 100.0` |
| Deep GRU | RGH | `83.3 ± 15.0` | `50.0 ± 14.4` | `0.92 ± 0.30` | `2.51 ± 0.31` | `0.0495 ± 0.0087` | `0.00453` | **`15.7`** | `38.90` | `38.0 / 8.4` |
| ANN-Rate (`CW→SA`) | OL | **`93.3 ± 3.1`** | `40.7 ± 12.9` | `0.59 ± 0.11` | `2.41 ± 0.48` | `0.0435 ± 0.0081` | `0.00886` | `30.2` | **`22.37`** | `0.0 / 0.0` |
| ANN-Rate (`CW→SA`) | RGH | `91.3 ± 4.6` | `38.0 ± 12.2` | `0.63 ± 0.10` | `2.60 ± 0.57` | `0.0423 ± 0.0082` | `0.00903` | `31.0` | **`22.36`** | `6.0 / 1.2` |
| *ANN-Rate (Pre-`CW→SA`)* | *RGH* | *`80.7 ± 6.4`* | *`50.0 ± 14.4`* | *`0.91 ± 0.25`* | *`2.57 ± 0.70`* | *`0.0598 ± 0.0137`* | *`0.00764`* | *`27.6`* | *`22.41`* | *`8.0 / 1.3`* |
| SPWM (`CW→SA`) | OL | `90.7 ± 1.2` | **`62.0 ± 7.2`** | `0.44 ± 0.09` | **`1.53 ± 0.08`** | **`0.0351 ± 0.0055`** | `0.00704` | `29.2` | **`22.37`** | `0.0 / 0.0` |
| **SPWM (`CW→SA`)** | **RGH** | **`93.3 ± 3.1`** | **`62.0 ± 12.5`** | **`0.43 ± 0.03`** | `1.54 ± 0.04` | **`0.0351 ± 0.0052`** | `0.00705` | `29.1` | **`22.37`** | `26.0 / 6.2` |

### 3.2 Table 3 — 3-Seed 6-Stage Disentangled SPWM Ablation Progression (`[3600, 3649]`)
From [table2_table3_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/table2_table3_summary.json):

| Ablation Stage (Seeds `42 / 101 / 2024`) | Prox. Attach (%) | PIL Succ (%) | Min Err (cm) | Term Err (cm) | Final Rot (rad) | $\|\Delta^2 q\|$ | Flips | $w>0$ Ep / Step (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Phase 1 Base (Unsmoothed) | `74.0 ± 7.2` | `0.7 ± 1.2` | `0.91 ± 0.09` | `5.52 ± 0.64` | `0.0516` | `0.00898` | `33.6` | `0.0 / 0.0` |
| 2. + Smooth MPPI Controls | `76.0 ± 9.2` | `2.0 ± 2.0` | `1.03 ± 0.07` | `5.86 ± 0.55` | `0.0488` | `0.00852` | `30.5` | `0.0 / 0.0` |
| 3. + Aligned `CW→SA` Stabilization | `90.7 ± 1.2` | `5.3 ± 1.2` | `0.63 ± 0.06` | `4.09 ± 0.60` | `0.0283` | **`0.00682`** | `31.8` | `0.0 / 0.0` |
| 4. + $N=25$ Val Selection | `92.7 ± 3.1` | `6.7 ± 4.2` | `0.61 ± 0.00` | `4.17 ± 0.69` | **`0.0268`** | `0.00685` | `31.2` | `0.0 / 0.0` |
| 5. + 2-Stage SE(3) Lookahead (OL) | `90.7 ± 1.2` | **`62.0 ± 7.2`** | `0.44 ± 0.09` | **`1.53 ± 0.08`** | `0.0351` | `0.00704` | `29.2` | `0.0 / 0.0` |
| **6. + 3-Branch RGH (Full SPWM)** | **`93.3 ± 3.1`** | **`62.0 ± 12.5`** | **`0.43 ± 0.03`** | `1.54 ± 0.04` | `0.0351` | `0.00705` | **`29.1`** | `26.0 / 6.2` |

---

## 4. Table 4 — Zero-Shot OOD Robustness (`5` Conditions × `N=150`, Pooled `N=750`) & Statistical Significance

### 4.1 Table 4 — 5-Condition Unity PhysX 4 OOD Robustness Suite (`[3600, 3649]`)
From [table4_robustness_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/table4_robustness_summary.json) (cell format: `Succ ± Std (%)` / `Min cm` / `Term cm`):

| Condition | SPWM (RGH) | SPWM (OL) | ANN-Rate (`CW→SA`, RGH) | ANN-Rate (`Pre-CW→SA`, RGH) | Deep GRU (RGH) | Deep GRU (OL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal Baseline** | `59.3 ± 6.4%` / **`0.45 / 1.51`** | **`60.7 ± 6.4%`** / `0.45 / 1.58` | `36.0 ± 8.7%` / `0.62 / 2.41` | `52.7 ± 15.5%` / `0.92 / 2.41` | `49.3 ± 13.3%` / `0.91 / 2.56` | `46.0 ± 10.4%` / `0.92 / 2.58` |
| **Sensory Noise (`1.0%`)** | **`60.7 ± 7.6%`** / **`0.46 / 1.59`** | **`60.7 ± 6.1%`** / `0.47 / 1.68` | `37.3 ± 8.1%` / `0.62 / 2.49` | `47.3 ± 17.2%` / `0.92 / 2.45` | `28.0 ± 14.0%` / `1.40 / 3.51` | `26.7 ± 20.2%` / `1.47 / 3.54` |
| **Payload Extrap. (`4.80 kg`)** | **`46.7 ± 16.8%`** / `0.52 / 1.71` | `45.3 ± 6.1%` / **`0.51 / 1.67`** | `26.0 ± 11.1%` / `0.63 / 2.51` | `24.7 ± 12.9%` / `1.02 / 2.96` | `34.0 ± 5.3%` / `1.04 / 2.94` | `34.0 ± 15.9%` / `1.04 / 2.97` |
| **Actuator Drift (`0.80× Fric`)** | **`70.0 ± 6.0%`** / **`0.42 / 1.43`** | `62.7 ± 4.6%` / `0.46 / 1.52` | `44.0 ± 12.2%` / `0.64 / 2.45` | `52.0 ± 14.4%` / `0.89 / 2.42` | `50.7 ± 11.0%` / `0.86 / 2.50` | `50.0 ± 12.0%` / `0.85 / 2.49` |
| **Actuator Drift (`1.20× Fric`)** | `50.0 ± 4.0%` / **`0.47`** / `1.59` | **`52.0 ± 5.3%`** / `0.48` / **`1.57`** | `39.3 ± 2.3%` / `0.62 / 2.45` | `39.3 ± 14.0%` / `0.96 / 2.59` | `43.3 ± 14.0%` / `0.91 / 2.57` | `44.0 ± 15.1%` / `0.90 / 2.59` |
| **Pooled (`N=750`)** | **`57.3%`** / **`0.47 / 1.56`** | `56.3%` / `0.47 / 1.60` | `36.5%` / `0.63 / 2.46` | `43.2%` / `0.94 / 2.57` | `41.1%` / `1.03 / 2.82` | `40.1%` / `1.04 / 2.83` |

### 4.2 Exact McNemar & 10,000-Bootstrap Wilcoxon Paired Significance Tests
From [paired_significance_tests.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/paired_significance_tests.json):

| Scope (`N`) | Comparison (`A vs. B`) | `A vs. B Succ%` ($\Delta$ pp) | Exact McNemar $p$ | Min Err Diff `A - B` (`95% Boot CI`, cm) | Wilcoxon Min $p$ | Term Err Diff `A - B` (`95% Boot CI`, cm) | Wilcoxon Term $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Table 2 (`150`)** | `SPWM (RGH)` vs `SPWM (OL)` | `62.0 vs 62.0` (`+0.0`) | `1.0` | `-0.013 [-0.048, +0.023]` | `0.6818` | `+0.011 [-0.134, +0.149]` | `0.6777` |
| **Table 2 (`150`)** | `SPWM (RGH)` vs `Deep GRU (RGH)` | `62.0 vs 50.0` (**`+12.0`**) | **`0.04139`** | **`-0.494 [-0.642, -0.362]`** | **`1.43e-13`** | **`-0.968 [-1.303, -0.650]`** | **`6.71e-08`** |
| **Table 2 (`150`)** | `SPWM (RGH)` vs `Deep GRU (OL)` | `62.0 vs 47.3` (**`+14.7`**) | **`0.01034`** | **`-0.498 [-0.641, -0.366]`** | **`2.64e-14`** | **`-1.028 [-1.362, -0.697]`** | **`3.03e-08`** |
| **Table 2 (`150`)** | `SPWM (RGH)` vs `ANN-Rate (CW→SA, RGH)` | `62.0 vs 38.0` (**`+24.0`**) | **`1.41e-05`** | **`-0.207 [-0.277, -0.142]`** | **`7.82e-09`** | **`-1.054 [-1.313, -0.797]`** | **`3.85e-14`** |
| **Table 2 (`150`)** | `SPWM (RGH)` vs `ANN-Rate (CW→SA, OL)` | `62.0 vs 40.7` (**`+21.3`**) | **`5.78e-05`** | **`-0.161 [-0.224, -0.100]`** | **`1.01e-06`** | **`-0.872 [-1.117, -0.617]`** | **`4.98e-11`** |
| **Table 2 (`150`)** | `SPWM (RGH)` vs `Continuous RSSM (RGH)` | `62.0 vs 10.7` (**`+51.3`**) | **`7.12e-18`** | **`-0.430 [-0.512, -0.347]`** | **`5.28e-17`** | **`-1.945 [-2.252, -1.629]`** | **`2.19e-20`** |
| **T4 Pooled (`750`)** | `SPWM (RGH)` vs `SPWM (OL)` | `57.3 vs 56.3` (`+1.1`) | `0.5999` | `-0.008 [-0.028, +0.013]` | `0.5457` | `-0.039 [-0.107, +0.030]` | `0.2443` |
| **T4 Pooled (`750`)** | `SPWM (RGH)` vs `Deep GRU (RGH)` | `57.3 vs 41.1` (**`+16.3`**) | **`2.82e-12`** | **`-0.559 [-0.624, -0.500]`** | **`2.03e-68`** | **`-1.253 [-1.413, -1.096]`** | **`1.04e-50`** |
| **T4 Pooled (`750`)** | `SPWM (RGH)` vs `Deep GRU (OL)` | `57.3 vs 40.1` (**`+17.2`**) | **`2.13e-13`** | **`-0.571 [-0.635, -0.508]`** | **`5.83e-67`** | **`-1.269 [-1.430, -1.112]`** | **`2.15e-50`** |
| **T4 Pooled (`750`)** | `SPWM (RGH)` vs `ANN-Rate (CW→SA, RGH)` | `57.3 vs 36.5` (**`+20.8`**) | **`3.53e-20`** | **`-0.159 [-0.191, -0.127]`** | **`1.21e-24`** | **`-0.900 [-1.008, -0.788]`** | **`1.41e-57`** |

### 4.3 Table 5 — Coincidence-Filter Parity Ablation Under `1.0%` Sensory Noise (`N=150` Pooled, `[3600, 3649]`)
From [coincidence_filter_ablation_summary.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/coincidence_filter_ablation/coincidence_filter_ablation_summary.json) evaluating frozen `N=25` validation-selected `Deep GRU` and `ANN-Rate` checkpoints **with `SPWM`'s density-gated spatial coincidence filter (`_suppress_sparse_speckle`, $\theta_{\text{dens}}=0.005$) enabled** prior to `EventEncoder` (`1.0%` noise filter trigger rate: `99.30–99.71%` across models — `Deep GRU OL = 99.69%`, `Deep GRU RGH = 99.71%`, `ANN-Rate Stab = 99.31%`, `ANN-Rate Pre-Stab = 99.30%`):

| Model + Front-End (`1.0%` Noise, $N=150$) | Unfilt Succ (%) | Filt Succ (%) | Gain (pp) | Unfilt `Min/Term` (cm) | Filt `Min/Term` (cm) | McNemar $p$ (Gain) | McNemar $p$ (vs SPWM) | Wilcoxon $p$ (vs SPWM Min / Term) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SPWM (RGH, Native ALIF)`** | **`60.7 ± 7.6`** | — | — | **`0.46 / 1.59`** | — | — | — | — |
| `Deep GRU (OL)` + Filter | `26.7 ± 20.2` | `51.3 ± 13.3` | `+24.7` | `1.47 / 3.54` | `1.41 / 2.13` | **`6.46e-06`** | `0.0759` | **`5.02e-23`** / **`5.25e-05`** |
| `Deep GRU (RGH)` + Filter | `28.0 ± 14.0` | `50.7 ± 14.5` | `+22.7` | `1.40 / 3.51` | `1.38 / 2.10` | **`3.39e-06`** | `0.0534` | **`8.47e-23`** / **`8.37e-05`** |
| `ANN-Rate (Stab, RGH)` + Filter | `37.3 ± 8.1` | `41.3 ± 9.5` | `+4.0` | `0.62 / 2.49` | `0.84 / 2.00` | `0.5044` | **`2.04e-04`** | **`4.86e-11`** / **`2.16e-04`** |
| `ANN-Rate (Pre-Stab, RGH)` + Filter | `47.3 ± 17.2` | `47.3 ± 1.2` | `+0.0` | `0.92 / 2.45` | `1.02 / 2.21` | `1.0` | **`0.0187`** | **`7.48e-15`** / **`3.94e-09`** |

---

## 5. Mechanistic ALIF vs. `ANN-Rate`, Forensic Resolution, Energy (`Table 5`) & Audits

### 5.1 Mechanistic ALIF vs. `LIF` vs. `ANN-Rate (CW→SA)` (`Seed 42`, `[3600, 3649]`)
From [forensics_and_fig2_fig4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/forensics_and_fig2_fig4.json):

| Variant | $\|\partial p / \partial E\|_F$ (`Mean / Med / P95`) | $\|\partial s / \partial E\|$ | Zero-Delta Frac (`1%` Noise) | $\|p_t\|_2$ (`Clean / 1%`) | $z$ Disp (`Pre -> Post`) | Mean Act | Unity PIL `Succ%` (`Nom / 1% / 4.80kg`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM (`ALIF`, $\gamma=0.18$)** | `0.0062 / 0.0030 / 0.0162` | `0.0564` | **`99.84%`** (`0.9984`) | `8.067 / 8.062` | `0.7005 -> 0.5865` | **`0.1226`** | **`62.0 / 64.0 / 50.0%`** |
| SPWM-LIF ($\gamma=0.00$) | `0.0076 / — / —` | — | `99.82%` (`0.9982`) | — | `0.9213 -> 1.1393` | `0.2120` | `56.0 / 60.0 / 34.0%` |
| ANN-Rate (`CW→SA`, Continuous) | **`0.0020 / — / —`** | — | `1.61%` (`0.0161`) | — | `0.2819 -> 0.2894` | `0.4945` | `50.0 / 50.0 / 34.0%` |

* **`ALIF` Isolates Noise & Heavy Payload:** `ALIF` (`gamma=0.18`) preserves **`99.84%`** single-step spike-memory masking under `1.0%` noise (`1.61%` for saturated `ANN-Rate`), contracts pre-to-post-contact latent dispersion (`0.7005 -> 0.5865`, whereas unadapted `LIF` expands `0.9213 -> 1.1393`), and outperforms `LIF` (`results/cw_sa_aligned/spwm_lif_seed42/model.pt`) across Nominal (`62.0% vs 56.0%`), `1.0%` noise (`64.0% vs 60.0%`), and `4.80 kg` payload extrapolation (`50.0% vs 34.0%`) on Seed 42 aligned Unity PIL.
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

*(Per-seed SPWM values: Seed 42 `12.27%` / `8,229 SOPs` / `12.34 nJ` / `4.89×`; Seed 101 `12.26%` / `8,220 SOPs` / `12.33 nJ` / `4.90×`; Seed 2024 `11.93%` / `8,001 SOPs` / `12.00 nJ` / `5.03×`. Re-verified unchanged on the `v0.15.0` `CW→SA` selected checkpoints across both `[3600, 3649]` [`12.26 / 12.26 / 11.92%`, mean `12.15 ± 0.19%`] and `[3600, 3999]` [`12.27 / 12.26 / 11.93%`, mean `12.15 ± 0.19%`]. Standby `4.94×` saving applies specifically during always-on sensory monitoring when MPPI rollouts are dormant; E2E step energy `1.0979 mJ` matches `ANN-Rate` while delivering `1.59×` and `1.93×` E2E reductions vs `Deep GRU` and `RSSM` from `M1`'s compact MLP.)*

### 5.3 Post-Hoc Table 2 Forensic Decomposition (`v0.15.0`, `N=150` Pooled)
Computed across `results/unity_pil/ablations/stage4b_seed*/mppi_benchmark_metrics.json` (`SPWM (RGH)`) and `results/unity_pil/baselines/ann_rate_pre_residual_gated_seed*/mppi_benchmark_metrics.json` (`ANN-Rate (Pre-CW→SA, RGH)`, evaluated under the same 2-Stage $\mathrm{SE}(3)$ Lookahead + `[t_contact - 20, t_contact + 10]` loaded-heft protocol) in [forensics_and_fig2_fig4.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/forensics_and_fig2_fig4.json):
* **Post-Contact & Loaded-Heft Trajectory (`[t_contact - 3 .. t_contact + 10]`, `N=150` at every offset, zero `NaN`s):** Mean EE error for `SPWM (RGH)` transitions `1.31 -> 1.38 -> 1.46 -> 1.68 (t_contact) -> 1.93 (t_contact+1) -> 1.92 -> 1.77 -> 1.62 -> 1.54 -> 1.51 -> 1.54 -> 1.57 -> 1.55 -> 1.54 cm` (`t_end`), vs. `ANN-Rate (Pre-CW→SA, RGH)` `2.01 -> 2.01 -> 2.00 -> 2.06 (t_contact) -> 2.09 (t_contact+1) -> 2.15 -> 2.16 -> 2.11 -> 2.08 -> 2.12 -> 2.25 -> 2.40 -> 2.51 -> 2.57 cm` (`-0.16 cm` at `t_contact+1`, `-1.03 cm` terminal reduction at `t_contact+10`).
* **Failure-Mode Breakdown (`93/150` pass, `57/150` fail):** `10/150` missed latch (`payload_attached == False`), `12/150` terminal `pos >= 3 cm`, `10/150` `rot >= 0.05 rad` (`8/150` exclusive `SO(3)`-only), and `29/150` terminal velocity `>= tau_vel`. By plane: `Low 50.0%`, `Mid 72.2%`, `High 73.8%`. By mass: `Light 77.8%`, `Med 61.4%`, `Heavy 47.9%`.

---

## 6. Compute Hardware, Standalone Phase 0 & Replication Runbook

* **Compute & Execution Stack:** Apple **M2** (`8` CPU cores, `8 GB` unified memory, `arm64`, **macOS 26.3.1**); Python `3.11.12`, PyTorch `2.14.0` (`MPS built: True`), NumPy `2.4.6`, SciPy `1.17.1`, Matplotlib `3.11.2`, Pandas `3.0.6`, PyYAML `6.0.3` ([pyproject.toml](file:///Users/Mattia/Desktop/Studies/Temp/pyproject.toml#L13-L28)). Training runs on **`mps`**; Unity PIL evaluation runs on **`cpu`** (`OMP_NUM_THREADS=2`).
* **Standalone Phase 0 Quality ([spwm_v0_12_4_train_representation](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/metrics_spwm_v0_12_4.json)):** Best Ep `159` `val_loss = 1.281731` (`val_pos_err = 0.07430 rad`, `val_vel_err = 0.16678 rad/s`), 50-episode grounded FK MAE `2.04 cm` (`0.043 rad`, [diagnostics.json](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/diagnostics.json)).
* **Legacy Pre-Unity Python ODE Provenance:** Historical decoupled diagonal-inertia ODE tables (`60.7 ± 2.3%` SPWM vs `76.7 ± 5.0%` Deep GRU) remain archived in [corl_final_benchmark_summary.md](file:///Users/Mattia/Desktop/Studies/Temp/results/corl_final_benchmark_summary.md) and `ssot_eval_metrics.json["corl_final_verification"]` strictly for regression provenance and are superseded by Unity PhysX 4 PIL (`v0.14.0`).

```bash
# 0. Verification gate: see README.md Section 4.
# 1. Training CLIs (Phase 0, Phase 1, C6b -> F4b, ANN-Rate, Baselines): see training_curriculum_and_mppi.md Section 5.

# 2. Complete Aligned Evaluation Suite (Val, Tables 1-5, Forensics & Summary)
OMP_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python scripts/run_aligned_eval_suite.py --stage all --device cpu
PYTHONPATH=. .venv/bin/python scripts/generate_paper_tables_summary.py

# 4. IEEE RA-L Publication Figure Suite (fig1_overview.pdf .. fig4_mechanistic.pdf)
PYTHONPATH=. .venv/bin/python build_all_figs.py
```
