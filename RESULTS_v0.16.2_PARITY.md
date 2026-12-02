# SPWM-v0.16.2 Parity Evaluation Report (`Test [3600, 3699]`, 3 Seeds × 4 Architectures)

**Recipe (`ContactStabilizationConfig.v0_16_2`):**
- Self-referenced pre-F4b Jacobian anchor at `t_c + 6` (`f4b_gain_anchor_ratio = 0.95`, `f4b_w_gain_floor = 8.0`, `stream_a_w_floor = 0.40`, `f4b_stream_a_w_start = 0.40`).
- $\text{Null}(D_q)$ gauge-invariance regularizer $\mathcal{L}_{\text{null}}$ (`w_null = 2.0`, `eps ~ Uniform(1.5, 2.5)`, `null_samples = 32`) applied across `C6b -> F4b`.
- **Split & Wrapper Hygiene:** `ClosedLoopBuffer` in `experiments/training/train.py` and `experiments/training/train_baselines.py` samples strictly from `Train [0, 3199]` (runtime leakage guard `max(trajectory_ids) < 3200`); `assert actions is not None` burn-in conditioning enforced across all evaluations; validation selection strictly on `Val [3200, 3599]`; held-out `Test [3600, 3699]` evaluated once in Stage 4.
- **Baseline Parity Verification:** `ContinuousRSSM` (`pre_dagger_60ep` and `50ep Eq. S`), `Priv. Jac-IK + PD`, `Reactive BC`, and `ContinuousConvLSTM` never used `ClosedLoopBuffer` (`enable_dagger_ar1 = False`) and were evaluated with `actions=...` passed into `run_episode(...)`; their held-out Test results are 100% parity-clean and retained without redundant re-evaluation. `DeepGRU (eq_s)` was re-trained with Train-only `ClosedLoopBuffer` and re-evaluated across all 5 suites.

## 1. Appendix Ablation Progression on `Val [3200, 3249]` (`N = 50`, Seed 42)

Causal progression from `SPWM-v0.16.0` (`uniform_v1`) → `F4b ep5` → `Exp 1` (Gain Preservation only) → `Exp 3` (`w_null` sweep `0.50 / 0.75 / 1.00 / 2.00`) → `Canonical E2E v0.16.2` (`50 ep C6b -> 30 ep F4b` from untouched Phase 1):

| Variant (`Val [3200, 3249]`, `N=50`) | `31_nom` Succ (`Latch`, `Min`, `Term`, `Rot`, `Flips`) | `1.0% Noise FOFF` Succ (`Latch`, `Term`, `Rot`) | `4.80 kg OOD` Succ (`Min`, `Term`, `Flips`) | `100_all` `EE@104` (`Latch`, `Rot`, `Flips`) | `100_window` `EE@104` (`Succ`, `Latch`, `Rot`, `Flips`) |
|---|---|---|---|---|---|
| SPWM-v0.16.0 (uniform_v1 baseline) | 68.0% (98%, 0.45, 1.53 cm, 0.0412, 30.5) | 68.0% (98%, 1.91 cm, 0.0452) | — | 6.91 cm (100%, 0.1914, 72.0) | 6.50 cm (0.0%, 96%, 0.3069, 67.5) |
| F4b ep5 (Early-stop baseline) | 70.0% (94%, 0.42, 1.49 cm, 0.0386, 39.0) | 62.0% (98%, 1.78 cm, 0.0486) | 52.0% (0.49, 1.52 cm, 37.8) | 4.29 cm (98%, 0.1570, 88.0) | 4.37 cm (10.0%, 94%, 0.2133, 94.1) |
| Exp 1: Gain Preservation only (w_null=0.00) | 70.0% (96%, 0.41, 1.49 cm, 0.0420, 39.3) | 68.0% (98%, 1.88 cm, 0.0496) | 60.0% (0.47, 1.66 cm, 38.6) | 3.83 cm (96%, 0.1516, 89.8) | 4.56 cm (10.0%, 90%, 0.2354, 91.9) |
| Exp 3: Gain + Null Reg (w_null=0.50) | 78.0% (94%, 0.43, 1.23 cm, 0.0391, 32.3) | 84.0% (98%, 1.44 cm, 0.0438) | 70.0% (0.47, 1.36 cm, 33.6) | 5.98 cm (98%, 0.1482, 87.8) | 6.43 cm (4.0%, 92%, 0.2181, 75.3) |
| Exp 3: Gain + Null Reg (w_null=0.75) | 82.0% (92%, 0.49, 1.25 cm, 0.0367, 33.4) | 82.0% (96%, 1.43 cm, 0.0458) | 66.0% (0.44, 1.37 cm, 33.8) | 5.52 cm (100%, 0.1416, 88.5) | 5.48 cm (8.0%, 94%, 0.2041, 79.7) |
| Exp 3: Gain + Null Reg (w_null=1.00) | 84.0% (96%, 0.48, 1.18 cm, 0.0389, 32.7) | 88.0% (98%, 1.43 cm, 0.0391) | 72.0% (0.53, 1.31 cm, 32.8) | 5.46 cm (98%, 0.1367, 91.4) | 5.44 cm (8.0%, 90%, 0.2101, 78.1) |
| **Exp 3: Gain + Null Reg (w_null=2.00, Winner)** | 86.0% (98%, 0.47, 1.15 cm, 0.0381, 33.5) | 84.0% (96%, 1.45 cm, 0.0407) | 74.0% (0.44, 1.32 cm, 34.7) | 4.89 cm (98%, 0.1270, 90.1) | 4.45 cm (8.0%, 92%, 0.1979, 81.8) |
| **Canonical E2E v0.16.2 (50ep C6b -> 30ep F4b)** | 84.0% (96%, 0.43, 1.27 cm, 0.0335, 33.8) | 80.0% (98%, 1.59 cm, 0.0401) | 66.0% (0.55, 1.65 cm, 33.2) | 4.64 cm (100%, 0.1228, 89.2) | 4.09 cm (6.0%, 96%, 0.1906, 82.8) |

## 2. Stage 2 — End-to-End `SPWM` Seed 42 (`50 ep C6b -> 30 ep F4b`) `Val [3200, 3249]` Verification

| Suite (`Val [3200, 3249]`, `N=50`) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `31_nominal` | 84.0% | 96.0% | 0.43 | 1.27 | 0.0335 | 33.8 | 22.5 |
| `noise1pct_foff` | 80.0% | 98.0% | 0.53 | 1.59 | 0.0401 | 32.5 | 22.5 |
| `ood_480kg` | 66.0% | —* | 0.55 | 1.65 | 0.0438 | 33.2 | 22.5 |
| `100_all` | 0.0% | 100.0% | 0.40 | 4.64 | 0.1228 | 89.2 | 22.5 |
| `100_window` | 6.0% | 96.0% | 0.43 | 4.09 | 0.1906 | 82.8 | 22.5 |

*Note (`ood_480kg` Latch): `scripts/eval/eval_ood_480kg_parity.py` originally summarized `prox_attach_rate_pct` using `min_placement_error_cm < 5.0` rather than `r.payload_attached` (now fixed in `eval_ood_480kg_parity.py`); `grasp_success` inside `run_episode` always enforced exact Unity `payload_attached`, so `Succ`, `MinErr`, `TermErr`, `Rot`, `Flips`, and `Latency` are exact.*

## 3. Held-Out `Test [3600, 3699]` Summary (`N = 300` Pooled, Mean ± Std across Seeds `42, 101, 2024`)

### 31-step Nominal

| Architecture (3 seeds) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) | 74.0 ± 13.4 | 94.3 ± 2.4 | 0.53 ± 0.06 | 1.38 ± 0.24 | 0.0379 ± 0.0075 | 32.4 ± 2.4 | 23.0 ± 0.2 |
| SPWM-LIF (`v0.16.2`) | 60.0 ± 13.6 | 89.3 ± 8.2 | 0.68 ± 0.12 | 1.98 ± 0.40 | 0.0485 ± 0.0099 | 30.9 ± 0.4 | 23.1 ± 0.2 |
| ANN-Rate (`v0.16.2`) | 48.3 ± 20.9 | 89.3 ± 1.9 | 0.63 ± 0.10 | 2.57 ± 0.62 | 0.0483 ± 0.0116 | 27.9 ± 3.4 | 23.0 ± 0.2 |
| DeepGRU (`eq_s`, Train-only buffer) | 72.0 ± 9.9 | 92.7 ± 3.7 | 0.61 ± 0.13 | 1.69 ± 0.38 | 0.0505 ± 0.0081 | 18.3 ± 0.3 | 40.0 ± 0.4 |

### 1.0% Noise (Filter OFF)

| Architecture (3 seeds) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) | 70.7 ± 18.2 | 91.0 ± 7.1 | 0.64 ± 0.10 | 1.62 ± 0.25 | 0.0425 ± 0.0099 | 32.8 ± 1.8 | 23.1 ± 0.0 |
| SPWM-LIF (`v0.16.2`) | 56.3 ± 13.9 | 89.0 ± 7.1 | 0.69 ± 0.11 | 2.14 ± 0.37 | 0.0510 ± 0.0111 | 31.3 ± 1.8 | 23.0 ± 0.2 |
| ANN-Rate (`v0.16.2`) | 46.3 ± 22.9 | 88.3 ± 4.8 | 0.60 ± 0.09 | 2.69 ± 0.73 | 0.0473 ± 0.0122 | 28.5 ± 3.6 | 23.3 ± 0.6 |
| DeepGRU (`eq_s`, Train-only buffer) | 26.7 ± 9.5 | 58.0 ± 12.8 | 1.95 ± 0.19 | 3.58 ± 0.33 | 0.0939 ± 0.0270 | 18.1 ± 0.3 | 40.0 ± 0.5 |

### 31-step 4.80 kg OOD

| Architecture (3 seeds) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) | 64.0 ± 16.3 | —* | 0.51 ± 0.05 | 1.49 ± 0.21 | 0.0466 ± 0.0070 | 32.5 ± 2.2 | 22.6 ± 0.0 |
| SPWM-LIF (`v0.16.2`) | 44.3 ± 11.7 | —* | 0.76 ± 0.11 | 2.32 ± 0.40 | 0.0638 ± 0.0140 | 31.0 ± 0.3 | 22.5 ± 0.1 |
| ANN-Rate (`v0.16.2`) | 34.3 ± 20.8 | —* | 0.65 ± 0.09 | 2.81 ± 0.74 | 0.0593 ± 0.0130 | 27.9 ± 3.3 | 22.6 ± 0.1 |
| DeepGRU (`eq_s`, Train-only buffer) | 50.7 ± 7.6 | —* | 0.73 ± 0.14 | 1.93 ± 0.35 | 0.0630 ± 0.0075 | 18.7 ± 0.4 | 39.2 ± 0.1 |

### 100-step (`100_all`)

| Architecture (3 seeds) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) | 8.3 ± 4.1 | 78.7 ± 12.1 | 0.47 ± 0.09 | 3.73 ± 1.18 | 0.1406 ± 0.0145 | 86.0 ± 1.0 | 22.8 ± 0.1 |
| SPWM-LIF (`v0.16.2`) | 10.7 ± 1.2 | 68.3 ± 18.2 | 0.65 ± 0.08 | 4.43 ± 2.01 | 0.1601 ± 0.0590 | 69.3 ± 5.0 | 22.8 ± 0.2 |
| ANN-Rate (`v0.16.2`) | 1.0 ± 0.8 | 45.7 ± 12.3 | 0.68 ± 0.04 | 11.84 ± 5.05 | 0.3954 ± 0.1871 | 71.7 ± 15.8 | 22.8 ± 0.1 |
| DeepGRU (`eq_s`, Train-only buffer) | 20.0 ± 11.8 | 83.7 ± 2.1 | 0.50 ± 0.04 | 2.34 ± 0.29 | 0.0596 ± 0.0075 | 97.6 ± 6.9 | 39.7 ± 0.1 |

### 100-step (`100_window`)

| Architecture (3 seeds) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) | 6.0 ± 6.5 | 82.3 ± 8.7 | 0.48 ± 0.09 | 5.91 ± 2.32 | 0.2615 ± 0.0515 | 79.9 ± 1.9 | 22.9 ± 0.2 |
| SPWM-LIF (`v0.16.2`) | 2.7 ± 2.5 | 64.0 ± 19.3 | 0.79 ± 0.24 | 10.23 ± 0.82 | 0.3856 ± 0.0493 | 58.6 ± 9.7 | 22.8 ± 0.2 |
| ANN-Rate (`v0.16.2`) | 1.0 ± 0.8 | 46.0 ± 15.9 | 0.69 ± 0.05 | 12.03 ± 5.13 | 0.3999 ± 0.1892 | 71.3 ± 14.9 | 23.0 ± 0.1 |
| DeepGRU (`eq_s`, Train-only buffer) | 22.3 ± 7.8 | 81.0 ± 2.2 | 0.52 ± 0.06 | 2.49 ± 0.23 | 0.0584 ± 0.0070 | 97.2 ± 7.4 | 39.7 ± 0.1 |

## 4. Paired Statistical Significance on Held-Out `Test [3600, 3699]` (`N = 300` Pooled)

Exact two-sided McNemar test on binary `Succ` and `Latch`; two-sided paired Wilcoxon signed-rank test with `10,000`-resample `95%` bootstrap CIs on `MinErr`, `TermErr / EE@104`, and `Rot` (negative error deltas favor `SPWM (v0.16.2)`):

### 31-step Nominal (`N = 300` Paired)

| Comparison | `Δ Succ` (`p_McN`) | `Δ Latch` (`p_McN`) | `Δ MinErr` (cm) `[95% CI]` (`p_W`) | `Δ TermErr / EE@104` (cm) `[95% CI]` (`p_W`) | `Δ Rot` (rad) `[95% CI]` (`p_W`) |
|---|---:|---:|---:|---:|---:|
| SPWM vs. DeepGRU (`eq_s`, Train-only) | +2.0 pp (`0.6101`) | +1.7 pp (`0.5114`) | -0.08 `[-0.15, -0.02]` (`0.0165`) | -0.31 `[-0.52, -0.11]` (`0.3543`) | -0.0126 `[-0.0199, -0.0064]` (`0.0217`) |
| SPWM vs. SPWM-LIF (`v0.16.2`) | +14.0 pp (`3.89e-05`) | +5.0 pp (`0.0237`) | -0.14 `[-0.21, -0.08]` (`6.59e-05`) | -0.60 `[-0.77, -0.43]` (`1.90e-12`) | -0.0105 `[-0.0155, -0.0058]` (`0.0022`) |
| SPWM vs. ANN-Rate (`v0.16.2`) | +25.7 pp (`4.86e-12`) | +5.0 pp (`0.0201`) | -0.10 `[-0.15, -0.04]` (`0.0004`) | -1.18 `[-1.40, -0.98]` (`1.35e-23`) | -0.0104 `[-0.0154, -0.0058]` (`0.0006`) |
| SPWM vs. Cont. RSSM (`pre_dagger_60ep`, TR) | +63.7 pp (`1.27e-46`) | +13.0 pp (`3.75e-06`) | -0.26 `[-0.33, -0.19]` (`1.18e-15`) | -1.93 `[-2.16, -1.71]` (`7.83e-39`) | -0.0368 `[-0.0446, -0.0301]` (`8.84e-31`) |
| SPWM vs. Cont. RSSM (`50ep Eq. S`, TR) | +67.7 pp (`4.97e-56`) | +15.0 pp (`3.74e-08`) | -0.29 `[-0.35, -0.22]` (`1.05e-17`) | -1.88 `[-2.11, -1.66]` (`1.96e-39`) | -0.0362 `[-0.0419, -0.0309]` (`8.11e-33`) |

### 1.0% Noise (Filter OFF) (`N = 300` Paired)

| Comparison | `Δ Succ` (`p_McN`) | `Δ Latch` (`p_McN`) | `Δ MinErr` (cm) `[95% CI]` (`p_W`) | `Δ TermErr / EE@104` (cm) `[95% CI]` (`p_W`) | `Δ Rot` (rad) `[95% CI]` (`p_W`) |
|---|---:|---:|---:|---:|---:|
| SPWM vs. DeepGRU (`eq_s`, Train-only) | +44.0 pp (`2.90e-24`) | +33.0 pp (`5.05e-20`) | -1.31 `[-1.46, -1.16]` (`4.06e-44`) | -1.97 `[-2.23, -1.70]` (`1.31e-34`) | -0.0514 `[-0.0645, -0.0397]` (`1.81e-20`) |
| SPWM vs. SPWM-LIF (`v0.16.2`) | +14.3 pp (`6.45e-05`) | +2.0 pp (`0.4885`) | -0.05 `[-0.14, +0.04]` (`0.0567`) | -0.52 `[-0.72, -0.33]` (`1.64e-07`) | -0.0085 `[-0.0141, -0.0029]` (`0.0001`) |
| SPWM vs. ANN-Rate (`v0.16.2`) | +24.3 pp (`3.98e-10`) | +2.7 pp (`0.3123`) | +0.03 `[-0.04, +0.11]` (`0.5539`) | -1.07 `[-1.34, -0.81]` (`3.65e-14`) | -0.0048 `[-0.0099, +0.0003]` (`0.0252`) |

### 31-step 4.80 kg OOD (`N = 300` Paired)

| Comparison | `Δ Succ` (`p_McN`) | `Δ Latch` (`p_McN`) | `Δ MinErr` (cm) `[95% CI]` (`p_W`) | `Δ TermErr / EE@104` (cm) `[95% CI]` (`p_W`) | `Δ Rot` (rad) `[95% CI]` (`p_W`) |
|---|---:|---:|---:|---:|---:|
| SPWM vs. DeepGRU (`eq_s`, Train-only) | +13.3 pp (`0.0007`) | —* | -0.22 `[-0.28, -0.15]` (`3.49e-12`) | -0.45 `[-0.66, -0.23]` (`0.0008`) | -0.0164 `[-0.0231, -0.0101]` (`3.13e-07`) |
| SPWM vs. SPWM-LIF (`v0.16.2`) | +19.7 pp (`9.74e-08`) | —* | -0.25 `[-0.33, -0.19]` (`1.35e-12`) | -0.84 `[-1.03, -0.65]` (`1.05e-21`) | -0.0172 `[-0.0236, -0.0112]` (`2.13e-07`) |
| SPWM vs. ANN-Rate (`v0.16.2`) | +29.7 pp (`8.91e-15`) | —* | -0.14 `[-0.20, -0.07]` (`3.18e-06`) | -1.32 `[-1.58, -1.07]` (`1.60e-25`) | -0.0126 `[-0.0182, -0.0071]` (`3.25e-07`) |

### 100-step (`100_all`) (`N = 300` Paired)

| Comparison | `Δ Succ` (`p_McN`) | `Δ Latch` (`p_McN`) | `Δ MinErr` (cm) `[95% CI]` (`p_W`) | `Δ TermErr / EE@104` (cm) `[95% CI]` (`p_W`) | `Δ Rot` (rad) `[95% CI]` (`p_W`) |
|---|---:|---:|---:|---:|---:|
| SPWM vs. DeepGRU (`eq_s`, Train-only) | -11.7 pp (`5.13e-06`) | -5.0 pp (`0.1505`) | -0.03 `[-0.08, +0.02]` (`0.3457`) | +1.39 `[+1.13, +1.66]` (`8.44e-21`) | +0.0810 `[+0.0712, +0.0912]` (`1.73e-38`) |
| SPWM vs. SPWM-LIF (`v0.16.2`) | -2.3 pp (`0.3489`) | +10.3 pp (`0.0042`) | -0.19 `[-0.25, -0.13]` (`3.61e-08`) | -0.69 `[-1.18, -0.21]` (`0.1197`) | -0.0195 `[-0.0357, -0.0044]` (`0.6997`) |
| SPWM vs. ANN-Rate (`v0.16.2`) | +7.3 pp (`4.77e-07`) | +33.0 pp (`5.72e-19`) | -0.21 `[-0.27, -0.15]` (`2.07e-09`) | -8.11 `[-8.91, -7.32]` (`5.10e-49`) | -0.2548 `[-0.2822, -0.2279]` (`7.26e-43`) |

### 100-step (`100_window`) (`N = 300` Paired)

| Comparison | `Δ Succ` (`p_McN`) | `Δ Latch` (`p_McN`) | `Δ MinErr` (cm) `[95% CI]` (`p_W`) | `Δ TermErr / EE@104` (cm) `[95% CI]` (`p_W`) | `Δ Rot` (rad) `[95% CI]` (`p_W`) |
|---|---:|---:|---:|---:|---:|
| SPWM vs. DeepGRU (`eq_s`, Train-only) | -16.3 pp (`2.63e-09`) | +1.3 pp (`0.7493`) | -0.03 `[-0.09, +0.02]` (`0.5297`) | +3.42 `[+2.81, +4.07]` (`5.96e-31`) | +0.2031 `[+0.1832, +0.2237]` (`1.87e-46`) |
| SPWM vs. SPWM-LIF (`v0.16.2`) | +3.3 pp (`0.0755`) | +18.3 pp (`1.72e-08`) | -0.31 `[-0.38, -0.24]` (`2.49e-18`) | -4.32 `[-5.26, -3.35]` (`1.20e-21`) | -0.1241 `[-0.1509, -0.0980]` (`9.14e-16`) |
| SPWM vs. ANN-Rate (`v0.16.2`) | +5.0 pp (`0.0007`) | +36.3 pp (`2.56e-24`) | -0.21 `[-0.27, -0.15]` (`4.85e-10`) | -6.12 `[-7.06, -5.18]` (`2.28e-30`) | -0.1384 `[-0.1701, -0.1073]` (`4.40e-15`) |

## 5. Complete Per-Seed Held-Out `Test [3600, 3699]` Breakdown (`N = 100` per Seed, All 5 Suites)

### Per-Seed: 31-step Nominal

| Architecture / Seed | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) — Seed `42` | 84.0% | 96.0% | 0.50 | 1.14 | 0.0335 | 31.8 | 22.9 |
| SPWM (`v0.16.2`) — Seed `101` | 83.0% | 96.0% | 0.49 | 1.30 | 0.0317 | 35.5 | 23.2 |
| SPWM (`v0.16.2`) — Seed `2024` | 55.0% | 91.0% | 0.61 | 1.70 | 0.0485 | 29.8 | 23.0 |
| SPWM-LIF (`v0.16.2`) — Seed `42` | 72.0% | 90.0% | 0.61 | 1.64 | 0.0458 | 31.3 | 23.1 |
| SPWM-LIF (`v0.16.2`) — Seed `101` | 67.0% | 99.0% | 0.57 | 1.76 | 0.0378 | 30.9 | 22.9 |
| SPWM-LIF (`v0.16.2`) — Seed `2024` | 41.0% | 79.0% | 0.84 | 2.54 | 0.0617 | 30.5 | 23.3 |
| ANN-Rate (`v0.16.2`) — Seed `42` | 73.0% | 92.0% | 0.51 | 1.73 | 0.0380 | 24.4 | 22.8 |
| ANN-Rate (`v0.16.2`) — Seed `101` | 22.0% | 88.0% | 0.76 | 3.21 | 0.0645 | 32.5 | 23.0 |
| ANN-Rate (`v0.16.2`) — Seed `2024` | 50.0% | 88.0% | 0.61 | 2.76 | 0.0425 | 26.6 | 23.4 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `42` | 83.0% | 97.0% | 0.50 | 1.19 | 0.0393 | 18.5 | 39.8 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `101` | 59.0% | 93.0% | 0.54 | 1.78 | 0.0543 | 18.6 | 39.6 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `2024` | 74.0% | 88.0% | 0.80 | 2.10 | 0.0581 | 17.9 | 40.5 |

### Per-Seed: 1.0% Noise (Filter OFF)

| Architecture / Seed | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) — Seed `42` | 85.0% | 95.0% | 0.57 | 1.41 | 0.0381 | 31.5 | 23.1 |
| SPWM (`v0.16.2`) — Seed `101` | 82.0% | 97.0% | 0.57 | 1.46 | 0.0332 | 35.4 | 23.0 |
| SPWM (`v0.16.2`) — Seed `2024` | 45.0% | 81.0% | 0.78 | 1.97 | 0.0561 | 31.6 | 23.1 |
| SPWM-LIF (`v0.16.2`) — Seed `42` | 69.0% | 85.0% | 0.79 | 1.85 | 0.0475 | 31.8 | 22.8 |
| SPWM-LIF (`v0.16.2`) — Seed `101` | 63.0% | 99.0% | 0.53 | 1.91 | 0.0394 | 33.3 | 22.9 |
| SPWM-LIF (`v0.16.2`) — Seed `2024` | 37.0% | 83.0% | 0.74 | 2.65 | 0.0660 | 29.0 | 23.2 |
| ANN-Rate (`v0.16.2`) — Seed `42` | 75.0% | 95.0% | 0.53 | 1.76 | 0.0342 | 24.6 | 22.8 |
| ANN-Rate (`v0.16.2`) — Seed `101` | 19.0% | 86.0% | 0.74 | 3.54 | 0.0637 | 33.3 | 23.0 |
| ANN-Rate (`v0.16.2`) — Seed `2024` | 45.0% | 84.0% | 0.55 | 2.76 | 0.0440 | 27.8 | 24.1 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `42` | 29.0% | 40.0% | 2.21 | 4.04 | 0.1290 | 18.1 | 39.7 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `101` | 14.0% | 66.0% | 1.76 | 3.25 | 0.0893 | 18.4 | 39.6 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `2024` | 37.0% | 68.0% | 1.87 | 3.46 | 0.0634 | 17.6 | 40.7 |

### Per-Seed: 31-step 4.80 kg OOD

| Architecture / Seed | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) — Seed `42` | 76.0% | —* | 0.45 | 1.24 | 0.0407 | 32.5 | 22.6 |
| SPWM (`v0.16.2`) — Seed `101` | 75.0% | —* | 0.51 | 1.48 | 0.0428 | 35.2 | 22.5 |
| SPWM (`v0.16.2`) — Seed `2024` | 41.0% | —* | 0.57 | 1.74 | 0.0565 | 29.8 | 22.6 |
| SPWM-LIF (`v0.16.2`) — Seed `42` | 55.0% | —* | 0.69 | 1.94 | 0.0548 | 31.2 | 22.3 |
| SPWM-LIF (`v0.16.2`) — Seed `101` | 50.0% | —* | 0.68 | 2.15 | 0.0530 | 31.1 | 22.5 |
| SPWM-LIF (`v0.16.2`) — Seed `2024` | 28.0% | —* | 0.93 | 2.88 | 0.0836 | 30.5 | 22.6 |
| ANN-Rate (`v0.16.2`) — Seed `42` | 60.0% | —* | 0.52 | 1.78 | 0.0441 | 24.4 | 22.4 |
| ANN-Rate (`v0.16.2`) — Seed `101` | 9.0% | —* | 0.74 | 3.51 | 0.0759 | 32.4 | 22.6 |
| ANN-Rate (`v0.16.2`) — Seed `2024` | 34.0% | —* | 0.69 | 3.14 | 0.0577 | 27.0 | 22.7 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `42` | 57.0% | —* | 0.63 | 1.48 | 0.0525 | 19.1 | 39.2 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `101` | 40.0% | —* | 0.63 | 1.99 | 0.0669 | 18.7 | 39.1 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `2024` | 55.0% | —* | 0.92 | 2.33 | 0.0697 | 18.2 | 39.2 |

### Per-Seed: 100-step (`100_all`)

| Architecture / Seed | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) — Seed `42` | 3.0% | 95.0% | 0.40 | 4.35 | 0.1206 | 85.5 | 23.0 |
| SPWM (`v0.16.2`) — Seed `101` | 9.0% | 75.0% | 0.42 | 2.09 | 0.1467 | 87.4 | 22.7 |
| SPWM (`v0.16.2`) — Seed `2024` | 13.0% | 66.0% | 0.59 | 4.76 | 0.1545 | 85.0 | 22.9 |
| SPWM-LIF (`v0.16.2`) — Seed `42` | 9.0% | 57.0% | 0.69 | 7.25 | 0.2404 | 75.3 | 22.5 |
| SPWM-LIF (`v0.16.2`) — Seed `101` | 12.0% | 94.0% | 0.54 | 3.37 | 0.1397 | 69.6 | 22.8 |
| SPWM-LIF (`v0.16.2`) — Seed `2024` | 11.0% | 54.0% | 0.73 | 2.67 | 0.1003 | 63.1 | 23.0 |
| ANN-Rate (`v0.16.2`) — Seed `42` | 0.0% | 45.0% | 0.65 | 18.99 | 0.6583 | 51.1 | 22.7 |
| ANN-Rate (`v0.16.2`) — Seed `101` | 1.0% | 31.0% | 0.73 | 8.38 | 0.2898 | 89.5 | 22.8 |
| ANN-Rate (`v0.16.2`) — Seed `2024` | 2.0% | 61.0% | 0.65 | 8.16 | 0.2382 | 74.6 | 22.9 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `42` | 4.0% | 81.0% | 0.44 | 1.94 | 0.0675 | 106.3 | 39.7 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `101` | 24.0% | 84.0% | 0.51 | 2.56 | 0.0619 | 97.1 | 39.5 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `2024` | 32.0% | 86.0% | 0.53 | 2.54 | 0.0494 | 89.4 | 39.8 |

### Per-Seed: 100-step (`100_window`)

| Architecture / Seed | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPWM (`v0.16.2`) — Seed `42` | 3.0% | 92.0% | 0.42 | 4.13 | 0.1983 | 79.6 | 23.1 |
| SPWM (`v0.16.2`) — Seed `101` | 0.0% | 84.0% | 0.43 | 4.41 | 0.2619 | 82.5 | 22.7 |
| SPWM (`v0.16.2`) — Seed `2024` | 15.0% | 71.0% | 0.61 | 9.18 | 0.3244 | 77.8 | 23.0 |
| SPWM-LIF (`v0.16.2`) — Seed `42` | 6.0% | 54.0% | 0.70 | 11.27 | 0.3753 | 70.9 | 22.6 |
| SPWM-LIF (`v0.16.2`) — Seed `101` | 2.0% | 91.0% | 0.56 | 9.27 | 0.3310 | 57.5 | 23.0 |
| SPWM-LIF (`v0.16.2`) — Seed `2024` | 0.0% | 47.0% | 1.12 | 10.14 | 0.4504 | 47.2 | 23.0 |
| ANN-Rate (`v0.16.2`) — Seed `42` | 0.0% | 47.0% | 0.66 | 19.28 | 0.6648 | 51.3 | 23.0 |
| ANN-Rate (`v0.16.2`) — Seed `101` | 1.0% | 26.0% | 0.77 | 8.63 | 0.3001 | 87.2 | 22.9 |
| ANN-Rate (`v0.16.2`) — Seed `2024` | 2.0% | 65.0% | 0.66 | 8.17 | 0.2349 | 75.5 | 23.2 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `42` | 12.0% | 83.0% | 0.45 | 2.18 | 0.0635 | 105.3 | 39.8 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `101` | 24.0% | 78.0% | 0.50 | 2.56 | 0.0632 | 99.0 | 39.6 |
| DeepGRU (`eq_s`, Train-only buffer) — Seed `2024` | 31.0% | 82.0% | 0.59 | 2.72 | 0.0485 | 87.3 | 39.7 |

## 6. `F4b` Validation `S` Curves (`ep 1, 5, 10, 15, 20, 25, 30`)

| Model / Seed | `C6b` / `F4b` Best Ep | `F4b` `S` Curve (`ep1 → 5 → 10 → 15 → 20 → 25 → 30`) | `cw` (`ep1 → ep15`) | `t2_H100` (`ep1 → ep15 → ep30`) | Status |
|---|---:|---|---:|---:|---|
| `SPWM` s42 | `20` / `20` | `0.103 → 0.106 → 0.105 → 0.103 → 0.102* → 0.105 → 0.108` | `1.80 → 1.75 cm` | `2.20 → 2.35 → 2.86 cm` | Converged (`ep20`) |
| `SPWM` s101 | `30` / `15` | `0.105 → 0.104 → 0.102 → 0.101* → 0.101 → 0.103 → 0.105` | `1.84 → 1.83 cm` | `2.48 → 2.16 → 2.66 cm` | Converged (`ep15`) |
| `SPWM` s2024 | `15` / `1` | `0.104* → 0.106 → 0.106 → 0.106 → 0.107 → 0.108 → 0.110` | `1.84 → 1.82 cm` | `2.37 → 2.68 → 3.17 cm` | Benign `0.002` EMA `ep1` tie-break |
| `SPWM-LIF` s42 | `25` / `1` | `0.102* → 0.102 → 0.104 → 0.104 → 0.105 → 0.110 → 0.113` | `1.83 → 1.80 cm` | `2.12 → 2.45 → 3.32 cm` | Benign `0.002` EMA `ep1` tie-break |
| `SPWM-LIF` s101 | `20` / `20` | `0.104 → 0.106 → 0.104 → 0.102 → 0.101* → 0.102 → 0.105` | `1.83 → 1.84 cm` | `2.38 → 2.20 → 2.53 cm` | Converged (`ep20`) |
| `SPWM-LIF` s2024 | `20` / `15` | `0.109 → 0.111 → 0.109 → 0.107* → 0.108 → 0.111 → 0.118` | `1.88 → 1.85 cm` | `2.80 → 2.65 → 3.77 cm` | Converged (`ep15`) |
| `ANN-Rate` s42 | `20` / `15` | `0.114 → 0.113 → 0.110 → 0.106* → 0.106 → 0.107 → 0.108` | `1.74 → 1.74 cm` | `3.53 → 2.76 → 3.05 cm` | Converged (`ep15`) |
| `ANN-Rate` s101 | `15` / `1` | `0.106* → 0.109 → 0.115 → 0.123 → 0.119 → 0.117 → 0.118` | `1.74 → 1.70 cm` | `2.70 → 4.58 → 4.14 cm` | Real `t2_H100` drift |
| `ANN-Rate` s2024 | `15` / `1` | `0.113* → 0.114 → 0.119 → 0.124 → 0.136 → 0.142 → 0.146` | `1.68 → 1.68 cm` | `3.48 → 4.66 → 7.05 cm` | Real `t2_H100` drift |

## 7. Multi-Horizon Open-Loop Rollout Fidelity (`Test [3600, 4000)`, `N = 400`, 3-Seed Mean ± Std)

| Architecture (Seeds) | `H = 1` Pos MSE | `H = 10` Pos MSE | `H = 50` Pos MSE | `H = 100` Pos MSE | `H = 1` Vel MSE | `H = 10` Vel MSE | `H = 100` Vel MSE | Overall L2 (rad) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SPWM (v0.16.2) (`3`) | `0.00014 ± 0.00010` | `0.00092 ± 0.00003` | `0.00306 ± 0.00050` | `0.00246 ± 0.00030` | `0.00087 ± 0.00091` | `0.01304 ± 0.00636` | `0.00767 ± 0.00111` | `0.10096 ± 0.00687` |
| SPWM-LIF (v0.16.2) (`3`) | `0.00010 ± 0.00001` | `0.00110 ± 0.00022` | `0.00300 ± 0.00068` | `0.00218 ± 0.00065` | `0.00108 ± 0.00025` | `0.01093 ± 0.00165` | `0.00859 ± 0.00133` | `0.09940 ± 0.01000` |
| ANN-Rate (v0.16.2) (`3`) | `0.00017 ± 0.00013` | `0.00096 ± 0.00020` | `0.00395 ± 0.00089` | `0.00310 ± 0.00077` | `0.00133 ± 0.00046` | `0.01203 ± 0.00221` | `0.01030 ± 0.00064` | `0.11445 ± 0.00467` |
| Deep GRU (eq_s, Train-only buffer) (`3`) | `0.00003 ± 0.00001` | `0.00082 ± 0.00021` | `0.00167 ± 0.00006` | `0.00538 ± 0.00054` | `0.00210 ± 0.00024` | `0.01470 ± 0.00262` | `0.09867 ± 0.01047` | `0.07768 ± 0.00100` |
| Continuous RSSM (`3`) | `0.00001 ± 0.00001` | `0.00029 ± 0.00006` | `0.00166 ± 0.00002` | `0.00145 ± 0.00009` | `0.00033 ± 0.00017` | `0.01659 ± 0.00244` | `0.02101 ± 0.00044` | `0.06072 ± 0.00136` |
| Continuous RSSM (eq_s) (`3`) | `0.00001 ± 0.00000` | `0.00016 ± 0.00004` | `0.00158 ± 0.00003` | `0.00153 ± 0.00018` | `0.00035 ± 0.00018` | `0.01659 ± 0.00392` | `0.02585 ± 0.00083` | `0.05597 ± 0.00061` |
| Continuous ConvLSTM (`1`) | `0.00002` | `0.00012` | `0.00150` | `0.00707` | `0.00147` | `0.00553` | `0.33696` | `0.06597` |

## 8. `N = 300` Failure-Mode Forensics (`SPWM v0.16.2`, `31_nominal`)

Across all `300` held-out Nominal episodes (`222 / 300 = 74.0%` passed, `78` failed; overlap permitted):
- **Final $\mathrm{SO}(3) \ge 0.05\text{ rad}$:** **`61 / 78`** (**`46 = 59.0%`** fail $\mathrm{SO}(3)$ *only*, passing position, latch, and velocity).
- **Settling Position $\ge 3.0\text{ cm}$:** `20 / 78`
- **No Latch @ $t_c$:** `17 / 78`
- **Terminal Velocity $\ge \tau_{\text{vel}}$:** `9 / 78`

## 9. Methods & Appendix — Post-F4b Mechanistic Diagnostics & Exact `v0.16.2` Hyperparameters

Evaluated offline on `train_pil_buffer_latched_n128.pt` at `t_c + 6` (`N = 16`, serialized to `results/v0.16.2_parity/spwm_v0162_post_f4b_diagnostics.json`):

### Post-F4b Control Gain & Null-Space Force Distortion (`SPWM v0.16.2`, 3 Seeds)

| Metric (`t_c + 6`, `N = 16`) | Seed 42 | Seed 101 | Seed 2024 | **3-Seed Mean ± Std** |
|---|---:|---:|---:|---:|
| `‖∂q_pred(t+1)/∂u_t‖_F` (`on_manifold`, `z_gt`) | `0.0876` | `0.0950` | `0.0790` | **`0.0872 ± 0.0065`** |
| `‖∂q_pred(t+1)/∂u_t‖_F` (`pure_null`) | `0.1339` | `0.1283` | `0.0717` | **`0.1113 ± 0.0281`** |
| `‖∂q_pred(t+1)/∂u_t‖_F` (`off_manifold`, `z_live`) | `0.2592` | `0.3601` | `0.2747` | **`0.2980 ± 0.0444`** |
| `pure_null` Gain Drop vs. `on_manifold` (%) | `-52.9%` | `-35.0%` | `+9.3%` | **`-26.2 ± 26.2%`** |
| `‖J_fp · Δz_q^null‖` (Null-Space Force Distortion) | `0.1880` | `0.1805` | `0.1554` | **`0.1746 ± 0.0139`** |
| `‖J_fp · Δz_q^vis‖` (Decoder-Visible Force Norm) | `0.1138` | `0.0816` | `0.1071` | **`0.1008 ± 0.0139`** |
| `Null / Vis` Force Ratio | `1.65×` | `2.21×` | `1.45×` | **`1.77 ± 0.32×`** |

### Exact `ContactStabilizationConfig.v0_16_2()` Hyperparameters (`spwm/training/contact_stabilization.py`)

| Field | Exact Value | Role |
|---|---:|---|
| `stream_a_w_floor` | `0.4` | Non-zero Stream A active-perception floor across all C6b/F4b epochs |
| `f4b_stream_a_w_start` | `0.4` | Stream A active-perception weight at F4b start |
| `f4b_gain_anchor_ratio` (`anchor_ratio`) | `0.95` | Self-referenced pre-F4b Jacobian floor ratio (`0.95 × ref_jq_fro` at `t_c + 6`) |
| `f4b_w_gain_floor` | `8.0` | Weight on lower-bound hinge `ReLU(target_jq_fro - ‖J_q‖_F)^2` |
| `w_null` | `2.0` | Weight on $\mathcal{L}_{\text{null}} = \|f_p(z_q + \epsilon P_{\text{null}}\eta, z_p, u) - f_p(z_q, z_p, u)\|_2^2$ |
| `null_eps_min` / `null_eps_max` | `1.5` / `2.5` | Uniform null-space perturbation radius matching real `z_q` drift scale |
| `null_samples` | `32` | Per-step batch slice for $\mathcal{L}_{\text{null}}$ |
| `stream_a_weight` / `stream_b_weight` | `1.0` / `0.5` | Dual-stream loss weights |
| `stream_a_ar1_alpha` | `0.25` | AR(1) MPPI-matched action noise scale |
| `c6b_epochs` / `f4b_epochs` | `50` / `30` | Stage 1 (CW) and Stage 2 (SA) epoch counts |

## 10. Checkpoint & Raw Artifact Index

- **SPWM (`v0.16.2`) Seed 42:** `results/v0.16.2_parity/spwm_seed42/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/spwm_seed42/`
- **SPWM (`v0.16.2`) Seed 101:** `results/v0.16.2_parity/spwm_seed101/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/spwm_seed101/`
- **SPWM (`v0.16.2`) Seed 2024:** `results/v0.16.2_parity/spwm_seed2024/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/spwm_seed2024/`
- **SPWM-LIF (`v0.16.2`) Seed 42:** `results/v0.16.2_parity/spwm_lif_seed42/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/spwm_lif_seed42/`
- **SPWM-LIF (`v0.16.2`) Seed 101:** `results/v0.16.2_parity/spwm_lif_seed101/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/spwm_lif_seed101/`
- **SPWM-LIF (`v0.16.2`) Seed 2024:** `results/v0.16.2_parity/spwm_lif_seed2024/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/spwm_lif_seed2024/`
- **ANN-Rate (`v0.16.2`) Seed 42:** `results/v0.16.2_parity/ann_rate_seed42/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/ann_rate_seed42/`
- **ANN-Rate (`v0.16.2`) Seed 101:** `results/v0.16.2_parity/ann_rate_seed101/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/ann_rate_seed101/`
- **ANN-Rate (`v0.16.2`) Seed 2024:** `results/v0.16.2_parity/ann_rate_seed2024/checkpoint_phase_4.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/ann_rate_seed2024/`
- **DeepGRU (`eq_s`, Train-only buffer) Seed 42:** `results/v0.16.2_parity/deep_gru_seed42/deep_gru/model_best_s.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/deep_gru_seed42/`
- **DeepGRU (`eq_s`, Train-only buffer) Seed 101:** `results/v0.16.2_parity/deep_gru_seed101/deep_gru/model_best_s.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/deep_gru_seed101/`
- **DeepGRU (`eq_s`, Train-only buffer) Seed 2024:** `results/v0.16.2_parity/deep_gru_seed2024/deep_gru/model_best_s.pt` | Test JSONs: `results/v0.16.2_parity/test_n100/deep_gru_seed2024/`
- **Paired Significance & Forensics JSON:** `results/v0.16.2_parity/v0162_paired_stats_and_forensics.json`
- **Table II Open-Loop Rollout Fidelity JSON:** `results/v0.16.2_parity/table2_open_loop_n400_v0162.json`
- **Post-F4b Mechanistic Diagnostics JSON:** `results/v0.16.2_parity/spwm_v0162_post_f4b_diagnostics.json`
