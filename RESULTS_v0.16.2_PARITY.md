# SPWM-v0.16.2 Parity Evaluation Report (`Test [3600, 3699]`, 3 Seeds × 4 Architectures)

**Recipe (`ContactStabilizationConfig.v0_16_2`):**
- Self-referenced pre-F4b Jacobian anchor at `t_c + 6` (`anchor_ratio = 0.95`, `f4b_w_gain_floor = 8.0`, `stream_a_w_floor = 0.40`, `f4b_stream_a_w_start = 0.40`).
- $\text{Null}(D_q)$ gauge-invariance regularizer $\mathcal{L}_{\text{null}}$ (`w_null = 2.0`, `eps ~ Uniform(1.5, 2.5)`, `n_samples = 32`) applied across `C6b -> F4b`.
- Split hygiene: `ClosedLoopBuffer` in `train.py` and `train_baselines.py` samples strictly from `Train [0, 3199]`; validation selection strictly on `Val [3200, 3599]`; held-out `Test [3600, 3699]` evaluated once in Stage 4.

## Stage 1 — `w_null` Sweep on `Val [3200, 3249]` (`N=50`, Seed 42)

| Variant | `31_nom` Succ (`Term`, `Flips`) | `1.0% Noise FOFF` Succ (`Term`) | `4.80 kg OOD` Succ (`Term`) | `100_all` `EE@104` (`Rot`, `Flips`) | `100_window` `EE@104` (`Succ`, `Flips`) |
|---|---:|---:|---:|---:|---:|
| `w_null = 0.50` | 78.0% (1.23 cm, 32.3) | 84.0% (1.44 cm) | 70.0% (1.36 cm) | 5.98 cm (0.1482, 87.8) | 6.43 cm (4.0%, 75.3) |
| `w_null = 0.75` | 82.0% (1.25 cm, 33.4) | 82.0% (1.43 cm) | 66.0% (1.37 cm) | 5.52 cm (0.1416, 88.5) | 5.48 cm (8.0%, 79.7) |
| `w_null = 1.00` | 84.0% (1.18 cm, 32.7) | 88.0% (1.43 cm) | 72.0% (1.31 cm) | 5.46 cm (0.1367, 91.4) | 5.44 cm (8.0%, 78.1) |
| **`w_null = 2.00` (Winner)** | 86.0% (1.15 cm, 33.5) | 84.0% (1.45 cm) | 74.0% (1.32 cm) | 4.89 cm (0.1270, 90.1) | 4.45 cm (8.0%, 81.8) |

## Stage 2 — End-to-End `SPWM` Seed 42 (`50 ep C6b -> 30 ep F4b`) Val `[3200, 3249]` Verification

| Suite (`Val [3200, 3249]`, `N=50`) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `31_nominal` | 84.0% | 96.0% | 0.43 | 1.27 | 0.0335 | 33.8 | 22.5 |
| `noise1pct_foff` | 80.0% | 98.0% | 0.53 | 1.59 | 0.0401 | 32.5 | 22.5 |
| `ood_480kg` | 66.0% | 100.0% | 0.55 | 1.65 | 0.0438 | 33.2 | 22.5 |
| `100_all` | 0.0% | 100.0% | 0.40 | 4.64 | 0.1228 | 89.2 | 22.5 |
| `100_window` | 6.0% | 96.0% | 0.43 | 4.09 | 0.1906 | 82.8 | 22.5 |

## Stage 4 — Held-Out `Test [3600, 3699]` (`N=100`, Mean ± Std across Seeds `42, 101, 2024`)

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
| SPWM (`v0.16.2`) | 64.0 ± 16.3 | 100.0 ± 0.0 | 0.51 ± 0.05 | 1.49 ± 0.21 | 0.0466 ± 0.0070 | 32.5 ± 2.2 | 22.6 ± 0.0 |
| SPWM-LIF (`v0.16.2`) | 44.3 ± 11.7 | 99.7 ± 0.5 | 0.76 ± 0.11 | 2.32 ± 0.40 | 0.0638 ± 0.0140 | 31.0 ± 0.3 | 22.5 ± 0.1 |
| ANN-Rate (`v0.16.2`) | 34.3 ± 20.8 | 100.0 ± 0.0 | 0.65 ± 0.09 | 2.81 ± 0.74 | 0.0593 ± 0.0130 | 27.9 ± 3.3 | 22.6 ± 0.1 |
| DeepGRU (`eq_s`, Train-only buffer) | 50.7 ± 7.6 | 99.7 ± 0.5 | 0.73 ± 0.14 | 1.93 ± 0.35 | 0.0630 ± 0.0075 | 18.7 ± 0.4 | 39.2 ± 0.1 |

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

## Checkpoint & Raw Artifact Index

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
