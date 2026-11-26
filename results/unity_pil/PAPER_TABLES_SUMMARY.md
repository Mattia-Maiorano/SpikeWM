# Aligned Production Evaluation Suite — Paper Tables & Forensics Summary

Protocol: `t_contact = obs0.grasp_lock_step` (strict assert), `t == t_contact` `< 3.0 cm` proximity-gated latching + mandatory `payload_attached == True`, `[t_contact - 20, t_contact + 10]` loaded heft, `u_exec` parity, 3-branch RGH. All raw JSONs in `results/unity_pil_aligned/`.

## Validation Selection (`[3200, 3224]`, N=25 per seed)

| Architecture | Seed 42 | Seed 101 | Seed 2024 | Val Success (mean ± std) |
| :--- | :--- | :--- | :--- | :--- |
| SPWM (CW→SA) | best_model (68.0%) | checkpoint_phase_4 (84.0%) | checkpoint_phase_4 (64.0%) | 72.0 ± 10.6% |
| ANN-Rate (CW→SA) | model (72.0%) | checkpoint_phase_3 (56.0%) | checkpoint_phase_3 (44.0%) | 57.3 ± 14.0% |
| ANN-Rate (Pre-CW→SA) | checkpoint_phase_4 (68.0%) | checkpoint_phase_4 (48.0%) | best_model (76.0%) | 64.0 ± 14.4% |
| Deep GRU | model (72.0%) | model (36.0%) | model (56.0%) | 54.7 ± 18.0% |
| Continuous RSSM | model (8.0%) | model_pre_dagger_60ep (16.0%) | model_pre_dagger_60ep (20.0%) | 14.7 ± 6.1% |

## Table I — Open-Loop Rollout MSE (`[3600, 4000)`, N=400, t_start=4)

| Model | Params (Active) | H=1 Pos MSE | H=10 Pos MSE | H=50 Pos MSE | H=100 Pos MSE | H=100 Vel MSE | Overall L2 (rad) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SPWM | 392,141 (317,900) | 0.00009 ± 0.00008 | 0.00045 ± 0.00082 | 0.00154 ± 0.00700 | 0.00106 ± 0.00261 | 0.00522 ± 0.01765 | 0.0593 |
| ANN-Rate | 392,141 (317,900) | 0.00015 ± 0.00007 | 0.00034 ± 0.00054 | 0.00166 ± 0.00713 | 0.00124 ± 0.00264 | 0.00552 ± 0.01820 | 0.0622 |
| Continuous RSSM | 380,460 (380,460) | 0.00001 ± 0.00000 | 0.00029 ± 0.00046 | 0.00168 ± 0.00685 | 0.00145 ± 0.00283 | 0.02103 ± 0.02476 | 0.0621 |
| Deep GRU | 338,868 (338,868) | 0.00003 ± 0.00002 | 0.00147 ± 0.00243 | 0.00195 ± 0.00649 | 0.00469 ± 0.00439 | 0.08716 ± 0.04571 | 0.0890 |
| Continuous ConvLSTM | 296,892 (296,892) | 0.00002 ± 0.00001 | 0.00012 ± 0.00014 | 0.00150 ± 0.00675 | 0.00707 ± 0.00428 | 0.33696 ± 0.28924 | 0.0660 |

## Table II — 3-Seed Nominal Unity PIL (`[3600, 3649]`, N=150; 1-seed for PD & BC)

| Method | Regime | Prox. Attach (%) | Success (%) | Min Err (cm) | Term Err (cm) | Final Rot (rad) | ||Δ²q|| | Flips | Latency (ms) | w>0 (ep% / step%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Privileged Jacobian-IK + PD | Classical | 100.0 | 26.0 | 0.56 | 2.49 | — | 0.00479 | 13.0 | 5.15 | — |
| Reactive BC | 1-seed | 60.0 | 8.0 | 1.38 | 4.71 | — | 0.00634 | 28.9 | 3.23 | — |
| Continuous RSSM | OL | 74.7 ± 4.6 | 9.3 ± 1.2 | 0.87 ± 0.01 | 3.56 ± 0.15 | 0.0685 ± 0.0002 | 0.02920 | 64.8 | 31.48 | 0.0 / 0.0 |
| Continuous RSSM | Un-gated | 79.3 ± 3.1 | 10.0 ± 4.0 | 0.84 ± 0.01 | 3.52 ± 0.44 | 0.0652 ± 0.0013 | 0.02914 | 64.3 | 31.58 | 100.0 / 100.0 |
| Continuous RSSM | RGH | 76.0 ± 3.5 | 10.7 ± 4.2 | 0.86 ± 0.03 | 3.49 ± 0.23 | 0.0652 ± 0.0034 | 0.02910 | 64.9 | 31.50 | 95.3 / 34.1 |
| Deep GRU | OL | 83.3 ± 14.0 | 47.3 ± 11.0 | 0.92 ± 0.30 | 2.57 ± 0.26 | 0.0494 ± 0.0081 | 0.00445 | 15.7 | 38.82 | 0.0 / 0.0 |
| Deep GRU | Un-gated | 72.0 ± 18.3 | 24.7 ± 16.0 | 1.03 ± 0.21 | 3.36 ± 0.39 | 0.0693 ± 0.0170 | 0.00657 | 24.8 | 38.88 | 100.0 / 100.0 |
| Deep GRU | RGH | 83.3 ± 15.0 | 50.0 ± 14.4 | 0.92 ± 0.30 | 2.51 ± 0.31 | 0.0495 ± 0.0087 | 0.00453 | 15.7 | 38.90 | 38.0 / 8.4 |
| ANN-Rate (CW→SA) | OL | 93.3 ± 3.1 | 40.7 ± 12.9 | 0.59 ± 0.11 | 2.41 ± 0.48 | 0.0435 ± 0.0081 | 0.00886 | 30.2 | 22.37 | 0.0 / 0.0 |
| ANN-Rate (CW→SA) | RGH | 91.3 ± 4.6 | 38.0 ± 12.2 | 0.63 ± 0.10 | 2.60 ± 0.57 | 0.0423 ± 0.0082 | 0.00903 | 31.0 | 22.36 | 6.0 / 1.2 |
| ANN-Rate (Pre-CW→SA) | RGH | 80.7 ± 6.4 | 50.0 ± 14.4 | 0.91 ± 0.25 | 2.57 ± 0.70 | 0.0598 ± 0.0137 | 0.00764 | 27.6 | 22.41 | 8.0 / 1.3 |
| SPWM (CW→SA) | OL | 90.7 ± 1.2 | 62.0 ± 7.2 | 0.44 ± 0.09 | 1.53 ± 0.08 | 0.0351 ± 0.0055 | 0.00704 | 29.2 | 22.37 | 0.0 / 0.0 |
| SPWM (CW→SA) | RGH | 93.3 ± 3.1 | 62.0 ± 12.5 | 0.43 ± 0.03 | 1.54 ± 0.04 | 0.0351 ± 0.0052 | 0.00705 | 29.1 | 22.37 | 26.0 / 6.2 |

## Table III — 3-Seed SPWM Ablation (N=150)

| Stage | Prox. Attach (%) | Success (%) | Min Err (cm) | Term Err (cm) | Final Rot (rad) | ||Δ²q|| | Flips | w>0 (ep% / step%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Phase 1 Base (Unsmoothed) | 74.0 ± 7.2 | 0.7 ± 1.2 | 0.91 ± 0.09 | 5.52 ± 0.64 | 0.0516 | 0.00898 | 33.6 | 0.0 / 0.0 |
| 2. + Smooth MPPI Controls | 76.0 ± 9.2 | 2.0 ± 2.0 | 1.03 ± 0.07 | 5.86 ± 0.55 | 0.0488 | 0.00852 | 30.5 | 0.0 / 0.0 |
| 3. + Aligned CW→SA Stabilization | 90.7 ± 1.2 | 5.3 ± 1.2 | 0.63 ± 0.06 | 4.09 ± 0.60 | 0.0283 | 0.00682 | 31.8 | 0.0 / 0.0 |
| 4. + N=25 Val Selection | 92.7 ± 3.1 | 6.7 ± 4.2 | 0.61 ± 0.00 | 4.17 ± 0.69 | 0.0268 | 0.00685 | 31.2 | 0.0 / 0.0 |
| 5. + 2-Stage SE(3) Lookahead (OL) | 90.7 ± 1.2 | 62.0 ± 7.2 | 0.44 ± 0.09 | 1.53 ± 0.08 | 0.0351 | 0.00704 | 29.2 | 0.0 / 0.0 |
| 6. + 3-Branch RGH (Full SPWM) | 93.3 ± 3.1 | 62.0 ± 12.5 | 0.43 ± 0.03 | 1.54 ± 0.04 | 0.0351 | 0.00705 | 29.1 | 26.0 / 6.2 |

## Table IV — 5-Condition Zero-Shot OOD (N=150/cond, N=750 pooled)

| Model | Nominal Baseline | Sensory Noise Injection (1.0%) | Payload Extrapolation (4.80 kg) | Actuator Drift (0.80x Friction) | Actuator Drift (1.20x Friction) | Pooled (N=750) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SPWM (RGH) | 59.3 ± 6.4% | 60.7 ± 7.6% | 46.7 ± 16.8% | 70.0 ± 6.0% | 50.0 ± 4.0% | 57.3% |
| SPWM (OL) | 60.7 ± 6.4% | 60.7 ± 6.1% | 45.3 ± 6.1% | 62.7 ± 4.6% | 52.0 ± 5.3% | 56.3% |
| ANN-Rate (CW→SA, RGH) | 36.0 ± 8.7% | 37.3 ± 8.1% | 26.0 ± 11.1% | 44.0 ± 12.2% | 39.3 ± 2.3% | 36.5% |
| ANN-Rate (Pre-CW→SA, RGH) | 52.7 ± 15.5% | 47.3 ± 17.2% | 24.7 ± 12.9% | 52.0 ± 14.4% | 39.3 ± 14.0% | 43.2% |
| Deep GRU (RGH) | 49.3 ± 13.3% | 28.0 ± 14.0% | 34.0 ± 5.3% | 50.7 ± 11.0% | 43.3 ± 14.0% | 41.1% |
| Deep GRU (OL) | 46.0 ± 10.4% | 26.7 ± 20.2% | 34.0 ± 15.9% | 50.0 ± 12.0% | 44.0 ± 15.1% | 40.1% |

## Table V — Coincidence-Filter Parity under 1.0% Sensory Noise (N=150)

| Model | Unfiltered Succ (%) | Filtered Succ (%) | Filter Gain (pp) | McNemar p (Filt vs Unfilt) | McNemar p (vs SPWM RGH) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SPWM (RGH, Native ALIF) | 60.7 ± 7.6 | — | — | — | — |
| Deep GRU (OL) | 26.7 ± 20.2 | 51.3 ± 13.3 | +24.7 | 6.459e-06 | 0.0759 |
| Deep GRU (RGH) | 28.0 ± 14.0 | 50.7 ± 14.5 | +22.7 | 3.386e-06 | 0.05344 |
| ANN-Rate (Stab, RGH) | 37.3 ± 8.1 | 41.3 ± 9.5 | +4.0 | 0.5044 | 0.0002037 |
| ANN-Rate (Pre-Stab, RGH) | 47.3 ± 17.2 | 47.3 ± 1.2 | +0.0 | 1 | 0.01866 |

## Paired Statistical Significance Tests (McNemar & Wilcoxon + 10k Bootstrap 95% CI)

### Table II Nominal (N=150)
| Comparison | ΔSucc (pp) | McNemar p | ΔMinErr (cm) [95% CI] | Wilcoxon p (Min) | ΔTermErr (cm) [95% CI] | Wilcoxon p (Term) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SPWM_vs_SPWM_OL | +0.0 (62.0 vs 62.0) | 1 | -0.013 [-0.048, +0.023] | 0.6818 | +0.011 [-0.134, +0.149] | 0.6777 |
| SPWM_vs_Deep_GRU_RGH | +12.0 (62.0 vs 50.0) | 0.04139 | -0.494 [-0.642, -0.362] | 1.432e-13 | -0.968 [-1.303, -0.650] | 6.706e-08 |
| SPWM_vs_Deep_GRU_OL | +14.7 (62.0 vs 47.3) | 0.01034 | -0.498 [-0.641, -0.366] | 2.643e-14 | -1.028 [-1.362, -0.697] | 3.032e-08 |
| SPWM_vs_ANN_Rate_RGH | +24.0 (62.0 vs 38.0) | 1.407e-05 | -0.207 [-0.277, -0.142] | 7.822e-09 | -1.054 [-1.313, -0.797] | 3.851e-14 |
| SPWM_vs_ANN_Rate_OL | +21.3 (62.0 vs 40.7) | 5.778e-05 | -0.161 [-0.224, -0.100] | 1.006e-06 | -0.872 [-1.117, -0.617] | 4.98e-11 |
| SPWM_vs_Continuous_RSSM_RGH | +51.3 (62.0 vs 10.7) | 7.117e-18 | -0.430 [-0.512, -0.347] | 5.283e-17 | -1.945 [-2.252, -1.629] | 2.189e-20 |

### Table IV Pooled OOD (N=750)
| Comparison | ΔSucc (pp) | McNemar p | ΔMinErr (cm) [95% CI] | Wilcoxon p (Min) | ΔTermErr (cm) [95% CI] | Wilcoxon p (Term) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SPWM_vs_SPWM_OL | +1.1 (57.3 vs 56.3) | 0.5999 | -0.008 [-0.028, +0.013] | 0.5457 | -0.039 [-0.107, +0.030] | 0.2443 |
| SPWM_vs_Deep_GRU_RGH | +16.3 (57.3 vs 41.1) | 2.815e-12 | -0.559 [-0.624, -0.500] | 2.028e-68 | -1.253 [-1.413, -1.096] | 1.038e-50 |
| SPWM_vs_Deep_GRU_OL | +17.2 (57.3 vs 40.1) | 2.129e-13 | -0.571 [-0.635, -0.508] | 5.831e-67 | -1.269 [-1.430, -1.112] | 2.151e-50 |
| SPWM_vs_ANN_Rate_RGH | +20.8 (57.3 vs 36.5) | 3.529e-20 | -0.159 [-0.191, -0.127] | 1.209e-24 | -0.900 [-1.008, -0.788] | 1.407e-57 |

## Fig. 2 Forensics (`SPWM RGH` Nominal, N=150)

- **Failure-mode counts**: {"total": 150, "passed": 93, "failed": 57, "missed_latch": 10, "pos_ge_3cm": 12, "rot_ge_005rad": 10, "so3_only": 8, "vel_fail": 29}
- **Plane stratification (%)**: {"Low": 50.0, "Mid": 72.22222222222221, "High": 73.80952380952381}
- **Mass stratification (%)**: {"Light": 77.77777777777779, "Med": 61.40350877192983, "Heavy": 47.91666666666667}
- **Mean EE error `[t_contact - 3, t_contact + 7]` (Aligned CW→SA vs Pre-CW→SA)**:
| Offset | -3 | -2 | -1 | +0 | +1 | +2 | +3 | +4 | +5 | +6 | +7 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Aligned CW→SA (cm) | 1.30 | 1.39 | 1.58 | 1.63 | 1.69 | 1.71 | 1.80 | 1.83 | 2.01 | 2.17 | 2.21 |
| Pre-CW→SA Ref (cm) | 1.90 | 1.75 | 1.66 | nan | nan | nan | nan | nan | nan | nan | nan |

## Fig. 4 Mechanistic Probe (Seed 42: ALIF vs LIF vs ANN-Rate)

| Model | Zero-Delta Masking (%) | FD Noise Sens ||Δp||/||ΔE|| | Pre Dispersion ||z-z*|| | Post Dispersion ||z-z*|| | PIL Nominal (%) | PIL 1.0% Noise (%) | PIL 4.80 kg (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SPWM (ALIF γ=0.18) | 99.84 | 0.0062 | 0.7005 | 0.5865 | 62.0 | 64.0 | 50.0 |
| SPWM-LIF (γ=0.0) | 99.82 | 0.0076 | 0.9213 | 1.1393 | 56.0 | 60.0 | 34.0 |
| ANN-Rate | 1.61 | 0.0020 | 0.2819 | 0.2894 | 50.0 | 50.0 | 34.0 |

## Supplementary Table: Open-Loop Rollout 3-Seed Standard Deviations

From `table1_open_loop_metrics.json` (`seeds = [42, 101, 2024]`, `N=400`; `Continuous ConvLSTM` is 1-seed deterministic):

| Model | Pos H=1 Std | Pos H=10 Std | Pos H=50 Std | Pos H=100 Std | Vel H=1 Std | Vel H=10 Std | Vel H=100 Std | Overall L2 Std (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SPWM | 0.00002 | 0.00003 | 0.00008 | 0.00008 | 0.00132 | 0.00165 | 0.00019 | 0.0014 |
| ANN-Rate | 0.00007 | 0.00002 | 0.00005 | 0.00021 | 0.00106 | 0.00332 | 0.00017 | 0.0014 |
| Continuous RSSM | 0.00001 | 0.00007 | 0.00002 | 0.00009 | 0.00021 | 0.00175 | 0.00046 | 0.0013 |
| Deep GRU | 0.00001 | 0.00044 | 0.00003 | 0.00048 | 0.00019 | 0.00237 | 0.01445 | 0.0001 |
