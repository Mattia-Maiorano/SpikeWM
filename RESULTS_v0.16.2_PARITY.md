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

---

## Per-Seed Held-Out `Test [3600, 3699]` Breakdown (`N=100` per Seed)

| Model / Seed | `C6b` / `F4b` Best Ep | `31_nominal` | `1.0% Noise FOFF` | `4.80 kg OOD` | `100_all` (`EE@104`, `Succ`) | `100_window` (`EE@104`, `Succ`) |
|---|---:|---:|---:|---:|---:|---:|
| **`SPWM` Seed 42** | `20` / `20` | `84%` (`1.14 cm`) | `85%` (`1.41 cm`) | `76%` (`1.24 cm`) | `4.35 cm` (`3%`) | `4.13 cm` (`3%`) |
| **`SPWM` Seed 101** | `30` / `15` | `83%` (`1.30 cm`) | `82%` (`1.46 cm`) | `75%` (`1.48 cm`) | `2.09 cm` (`9%`) | `4.41 cm` (`0%`) |
| **`SPWM` Seed 2024** *(ep1 tie-break)* | `15` / `1` | `55%` (`1.70 cm`) | `45%` (`1.97 cm`) | `41%` (`1.74 cm`) | `4.76 cm` (`13%`) | `9.18 cm` (`15%`) |
| `SPWM-LIF` Seed 42 *(ep1 tie-break)* | `25` / `1` | `72%` (`1.64 cm`) | `69%` (`1.85 cm`) | `55%` (`1.94 cm`) | `7.25 cm` (`9%`) | `11.27 cm` (`6%`) |
| `SPWM-LIF` Seed 101 | `20` / `20` | `67%` (`1.76 cm`) | `63%` (`1.91 cm`) | `50%` (`2.15 cm`) | `3.37 cm` (`12%`) | `9.27 cm` (`2%`) |
| `SPWM-LIF` Seed 2024 | `20` / `15` | `41%` (`2.54 cm`) | `37%` (`2.65 cm`) | `28%` (`2.88 cm`) | `2.67 cm` (`11%`) | `10.14 cm` (`0%`) |
| `ANN-Rate` Seed 42 | `20` / `15` | `73%` (`1.73 cm`) | `75%` (`1.76 cm`) | `60%` (`1.78 cm`) | `18.99 cm` (`0%`) | `19.28 cm` (`0%`) |
| `ANN-Rate` Seed 101 *(F4b drift)* | `15` / `1` | `22%` (`3.21 cm`) | `19%` (`3.54 cm`) | `9%` (`3.51 cm`) | `8.38 cm` (`1%`) | `8.63 cm` (`1%`) |
| `ANN-Rate` Seed 2024 *(F4b drift)* | `15` / `1` | `50%` (`2.76 cm`) | `45%` (`2.76 cm`) | `34%` (`3.14 cm`) | `8.16 cm` (`2%`) | `8.17 cm` (`2%`) |
| `DeepGRU` Seed 42 | `eq_s` | `83%` (`1.19 cm`) | `29%` (`4.04 cm`) | `57%` (`1.48 cm`) | `1.94 cm` (`4%`) | `2.18 cm` (`12%`) |
| `DeepGRU` Seed 101 | `eq_s` | `59%` (`1.78 cm`) | `14%` (`3.25 cm`) | `40%` (`1.99 cm`) | `2.56 cm` (`24%`) | `2.56 cm` (`24%`) |
| `DeepGRU` Seed 2024 | `eq_s` | `74%` (`2.10 cm`) | `37%` (`3.46 cm`) | `55%` (`2.33 cm`) | `2.54 cm` (`32%`) | `2.72 cm` (`31%`) |

### `F4b` Validation `S` Curves (`ep 1, 5, 10, 15, 20, 25, 30`)

| Model / Seed | `F4b` `S` Curve (`ep1 → 5 → 10 → 15 → 20 → 25 → 30`) | `cw` (`ep1 → ep15`) | `t2_H100` (`ep1 → ep15 → ep30`) | Status |
|---|---|---:|---:|---|
| `SPWM` s42 | `0.103 → 0.106 → 0.105 → 0.103 → 0.102* → 0.105 → 0.108` | `1.80 → 1.75 cm` | `2.20 → 2.35 → 2.86 cm` | Converged (`ep20`) |
| `SPWM` s101 | `0.105 → 0.104 → 0.102 → 0.101* → 0.101 → 0.103 → 0.105` | `1.84 → 1.83 cm` | `2.48 → 2.16 → 2.66 cm` | Converged (`ep15`) |
| `SPWM` s2024 | `0.104* → 0.106 → 0.106 → 0.106 → 0.107 → 0.108 → 0.110` | `1.84 → 1.82 cm` | `2.37 → 2.68 → 3.17 cm` | Benign `0.002` EMA `ep1` tie-break |
| `SPWM-LIF` s42 | `0.102* → 0.102 → 0.104 → 0.104 → 0.105 → 0.110 → 0.113` | `1.83 → 1.80 cm` | `2.12 → 2.45 → 3.32 cm` | Benign `0.002` EMA `ep1` tie-break |
| `SPWM-LIF` s101 | `0.104 → 0.106 → 0.104 → 0.102 → 0.101* → 0.102 → 0.105` | `1.83 → 1.84 cm` | `2.38 → 2.20 → 2.53 cm` | Converged (`ep20`) |
| `SPWM-LIF` s2024 | `0.109 → 0.111 → 0.109 → 0.107* → 0.108 → 0.111 → 0.118` | `1.88 → 1.85 cm` | `2.80 → 2.65 → 3.77 cm` | Converged (`ep15`) |
| `ANN-Rate` s42 | `0.114 → 0.113 → 0.110 → 0.106* → 0.106 → 0.107 → 0.108` | `1.74 → 1.74 cm` | `3.53 → 2.76 → 3.05 cm` | Converged (`ep15`) |
| `ANN-Rate` s101 | `0.106* → 0.109 → 0.115 → 0.123 → 0.119 → 0.117 → 0.118` | `1.74 → 1.70 cm` | `2.70 → 4.58 → 4.14 cm` | Real `t2_H100` drift |
| `ANN-Rate` s2024 | `0.113* → 0.114 → 0.119 → 0.124 → 0.136 → 0.142 → 0.146` | `1.68 → 1.68 cm` | `3.48 → 4.66 → 7.05 cm` | Real `t2_H100` drift |

---

## Methods & Appendix — Post-F4b Mechanistic Diagnostics & Exact `v0.16.2` Hyperparameters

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
