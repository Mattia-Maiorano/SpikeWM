# `v0.16.2` Pre-Development Inspection & Quarantine Workspace

> **STATUS:** COMPLETE (Quarantine — ready to inform `v0.16.2` design before touching canonical `spwm/` or `experiments/`)
> **Baseline:** `uniform_v1` (`SPWM-v0.16.0`, `results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt`)
> **Comparison Models:** `pil_dagger_v1`, `pil_dagger_v3` (`results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/`), `deep_gru_eq_s` (`results/baselines_equalized/seed_42/deep_gru/model_best_s.pt`)
> **Isolation Rules:** All evaluations and probes ran strictly on **`Val [3200, 3249]`** (seed `42`) or `Train [0, 3199]` buffers (`train_pil_buffer_latched_n128.pt`). `Test [3600, 3699]` remains untouched.

## Scripts & Raw Logs in This Quarantine Folder
- `sec4_stratify_val50.py` → `sec4_stratify_val50.json`
- `sec2_plant_gain_and_action_audit.py` → `sec2_plant_gain_and_action_audit.json`
- `sec3_offline_svd_and_zp.py` → `sec3_and_sec1_offline_audit.json`
- `sec3_and_sec1_mppi_probe.py` (Unity-PIL live probe script; blocked in sandbox by Unity bridge exit code 2, replaced by 100% offline audit on real latched Unity PIL rollouts in `sec3_offline_svd_and_zp.py`)

---

## Executive Summary of Findings

1. **Not gravity sag, not a tail, not post-contact linear drift:** `uniform_v1` has a **uniform ~6.8 cm steady-state bias** (`6.91 ± 2.53 cm`, med `6.76 cm`, `[3.19, 13.31] cm`), uncorrelated with payload mass (`r = +0.072, p = 0.621`), and **positively** correlated with pre-contact approach duration `t_c` (`r = +0.311, p = 0.028`; `v1 - gru`: `r = +0.381, p = 0.0063`). Error is dominated by **`+Z` (+4.60 cm)** and **consistent-sign J3 (+0.222 rad) & J6 (+0.316 rad)** offsets.
2. **Damping/accel/jerk do NOT outvote `w_pos`:** At `t = 85..100`, `damping` (`+1.06`), `joint_accel` (`+1.74`), `jerk` (`+0.83`), and `joint_limit` (`0.00`) are negligible (`< 2%` of total cost). Instead, **`rot` cost (`+115.05`) is 4.2× larger than `pos` cost (`+27.15`)**, and an oracle push toward `EE_target(104)` actually lowers total predicted cost by `-15.30` (`130.40` vs `145.70`).
3. **Plant-gain hypothesis REVERSED:** `pil_dagger_v1` has **4.22× HIGHER** 1-step control gain (`||∂q_pred(t+1)/∂u_t||_F = 1.0945`) than `uniform_v1` (`0.2592`), with `pil_dagger_v3` in between (`0.4745`, `1.83×`). `uniform_v1` is sluggish/under-responsive to `u_t`, whereas `pil_dagger_v1` punches through the offset at the cost of chatter (`136.9` flips). The `4.0×` PD boost **never saturates** (`0.00%` on `[t_c+6, 104]`).
4. **99.6% of `Δz_q` is in `Null(D_q)` and drives 4.91× more force distortion than visible `Δz_q`:** At `t_c+6`, `null_frac = 0.996`, `||J_fp · Δz_q^null|| = 1.304` vs `||J_fp · Δz_q^vis|| = 0.266` (**4.91×**), and the top-5 / top-10 singular directions of `J_fp @ P_null` concentrate **58.0% / 78.3%** of the null-space force-network energy. Meanwhile `z_p_live` is well-aligned with `z_p_gt` (`cos_sim = 0.939`).

---

## Detailed Results Log

### Section 1: Verify What's Failing
- **1.1 Spatial & Joint Error Decomposition (Real Latched Unity PIL, `N=16`):**
  - `Mean EE@104 = 5.68 cm` | `Early detour max ||q_phys - q_gt||_[5..15] = 1.179 rad`
  - `dXYZ@104 mean (cm): (+1.13, +1.57, +4.60)` | `|dXYZ|@104 mean (cm): (1.35, 2.45, 4.60)`
  - `|dq|@104 per joint (rad): [0.0992, 0.1373, 0.2218, 0.0279, 0.0574, 0.3164]`
  - `dq@104 signed mean (rad): [-0.0922, -0.1373, +0.2218, +0.0025, -0.0574, +0.3164]`
- **1.2 Winning vs. Oracle-Push MPPI Cost Breakdown (`t = 85..100`, `N=24` states):**
  | Term | Winning `U_win` | Oracle Push `U_ora` | `Δ (ora - win)` |
  | :--- | ---: | ---: | ---: |
  | `pos` | `+27.147` | `+25.243` | `-1.904` |
  | `rot` | `+115.048` | `+101.987` | `-13.061` |
  | `progress` | `-0.125` | `-0.154` | `-0.029` |
  | `damping` | `+1.056` | `+0.993` | `-0.063` |
  | `joint_accel` | `+1.742` | `+1.742` | `0.000` |
  | `jerk` | `+0.827` | `+0.586` | `-0.241` |
  | `joint_limit` | `0.000` | `0.000` | `0.000` |
  | **Total** | **`+145.695`** | **`+130.398`** | **`-15.297`** |
  | `pred_ee_err_end_cm` | `4.612 cm` | `4.027 cm` | `-0.586 cm` |

### Section 2: Plant-Gain Hypothesis & Open-Loop `u_exec` vs `u_applied` Audit
- **4.0× PD Boost Saturation (`[t_c+6, 104]` on `train_pil_buffer_latched_n128.pt`):**
  - Element-wise (`|u_applied| >= 0.999`): **`0.00%`** | Step-wise: **`0.00%`**
- **Step-Wise Plant-Gain Sensitivity (`t = t_c + 6`, `N=24` latched episodes):**
  | Model | `||∂q_pred(t+1)/∂u_t||_F` | 10-step `dQ/du` | 10-step EE Err (`u_applied`) | 10-step EE Err (`u_unboosted`) |
  | :--- | ---: | ---: | ---: | ---: |
  | `uniform_v1` | `0.2592 ± 0.0842` | `1.7521` | `2.83 cm` | `3.57 cm` |
  | `pil_dagger_v3` | `0.4745 ± 0.0518` | `2.3113` | `1.37 cm` | `2.07 cm` |
  | `pil_dagger_v1` | `1.0945 ± 0.1411` | `2.8432` | `2.98 cm` | `5.76 cm` |
  | Real Unity (empirical) | `1-step ||dq||/||u|| = 0.0714` | `10-step ||dq_10||/mean(||u||) = 0.2983` | — | — |
  - `uniform_v1` on `direct_u_exec` buffer (`train_pil_buffer_n128.pt`, 10-step): `q = 1.7052 rad`, `EE = 30.60 cm`.

### Section 3: Latent `z_q` Manifold, SVD Null-Space & `z_p` at `t_c+6`
- **3.1 `z_q_live` vs `z_q_obs` (`t = 5..15` from `t5_15_decomposition.json`):** `z_q_obs` tracks the live physical arm (`0.487` at `t=6` → `3.154` at `t=15`), while intrinsic open-loop `m1` drift under `u_gt` accounts for `~1.9–2.0` of the gap.
- **3.2 SVD Null-Space vs. Force-Network Sensitivity (`t = t_c + 6`, `N=16`):**
  - `null_frac = 0.996` (99.6% of `Δz_q` is invisible to `D_q`)
  - `||J_fp · Δz_q^null|| = 1.304` vs `||J_fp · Δz_q^vis|| = 0.266` (**4.91× ratio**)
  - `J_fp @ P_null` spectral energy concentration: **top-5 = 58.0%**, **top-10 = 78.3%** (low-rank!).
- **3.3 `z_p` at `t_c+6` (`N=16`):**
  - `||z_p_live|| = 6.214`, `||z_p_gt|| = 6.635`, `||diff|| = 2.321`, **`cos_sim = 0.939`**.

### Section 4: Stratification of `Val [3200, 3249]` (`N=50`)
- **Distribution:** `uniform_v1` = `6.91 ± 2.53 cm` (med `6.76`, `[3.19, 13.31]`) vs `deep_gru_eq_s` = `2.42 ± 1.08 cm` (med `2.20`, `[0.55, 5.72]`) vs `pil_dagger_v1` = `2.25 ± 0.86 cm` (med `2.15`, `[0.75, 4.94]`).
- **By Elevation Plane (`uniform_v1`):** `Low (n=16): 5.35 ± 2.00 cm` | `Mid (n=13): 6.72 ± 2.17 cm` | `High (n=21): 8.22 ± 2.39 cm`.
- **By Shape (`uniform_v1`):** `Sphere (n=17): 5.73 ± 1.62 cm` | `ElongatedCylinder (n=17): 7.25 ± 2.47 cm` | `Box (n=16): 7.81 ± 2.89 cm`.
- **Correlations (`N=50`):**
  - `t_c` (pre-contact approach duration): `v1`: `r = +0.311 (p = 0.028)`, `ρ = +0.339 (p = 0.016)` | `v1 - gru`: `r = +0.381 (p = 0.0063)`, `ρ = +0.393 (p = 0.0048)`.
  - `104 - t_c` (post-contact transport duration): `v1`: `r = -0.311 (p = 0.028)` | `v1 - gru`: `r = -0.381 (p = 0.0063)`.
  - `payload_mass`: `v1`: `r = +0.072 (p = 0.621)` | `v1 - gru`: `r = -0.006 (p = 0.968)`.

---

### Follow-Up Check: On-Manifold vs. Off-Manifold Control Gain (`t_c + 6`, `N=16`)
- **Script:** `check_on_vs_off_manifold_gain.py` → `check_on_vs_off_manifold_gain.json`
- **Results:**
  | Model / State | `||∂q_pred(t+1)/∂u_t||_F` | 10-step `dQ/du` |
  | :--- | ---: | ---: |
  | `uniform_v1` on-manifold (`z_gt`) | `0.1300 ± 0.0240` | `1.5732 ± 0.1071` |
  | `uniform_v1` pure `Null(D_q)` shift | `0.0989 ± 0.0201` | `1.5184 ± 0.1280` |
  | `uniform_v1` off-manifold (`z_live`) | `0.2637 ± 0.0895` | `1.7175 ± 0.1626` |
  | `spwm_p1` (Stage 1) on-manifold (`z_gt`) | `0.2905 ± 0.0153` | `1.6272 ± 0.1204` |
  | `spwm_p1` (Stage 1) off-manifold (`z_live`) | `0.1799 ± 0.0233` | `2.0233 ± 0.2093` |
  | `deep_gru_eq_s` on-manifold (`z_gt`) | `0.2547 ± 0.0254` | `0.6024 ± 0.0703` |
  | `deep_gru_eq_s` off-manifold (`z_live`) | `0.4690 ± 0.0615` | `0.8537 ± 0.2135` |
- **Verdict:** **Both effects are real and independent.**
  1. **C6b/F4b over-damps `m1` on-manifold:** `uniform_v1` on-manifold `||∂q/∂u||_F = 0.1300` is **2.23× lower** than Stage-1 `spwm_p1` (`0.2905`) and **1.96× lower** than `deep_gru_eq_s` (`0.2547`).
  2. **Pure `Null(D_q)` drift further suppresses gain by -24%** (`0.1300 → 0.0989`) on top of driving the 4.91× `f_p` distortion.
  3. **Sweet spot confirmed:** `deep_gru_eq_s` sits at `0.255` on-manifold / `0.469` off-manifold (right in the `~0.45–0.65` live sweet spot, between `uniform_v1`'s `0.264` and `pil_dagger_v1`'s `1.095`).

---

### Follow-Up Check 2: Pre-F4b C6b Checkpoints (`t_c + 6`, `N=16`) — Smoking Gun!
- **Script:** `check_c6b_pref4b_gain.py` → `check_c6b_pref4b_gain.json`
- **Results (`||∂q_pred(t+1)/∂u_t||_F`):**
  | Checkpoint | Stage | On-manifold (`z_gt`) | Pure `Null(D_q)` shift | Off-manifold (`z_live`) |
  | :--- | :--- | ---: | ---: | ---: |
  | `v0.16.0_phase2_c6b` | Phase 2 (C6b) | `0.2903 ± 0.0447` | `0.2041 ± 0.0176` | `0.5334 ± 0.0579` |
  | `v0.16.0_phase3` | Phase 3 (pre-F4b) | `0.2777 ± 0.0418` | `0.1991 ± 0.0168` | `0.5576 ± 0.0793` |
  | `c6b_anchor_best` | C6b anchor | `0.4091 ± 0.0750` | `0.2313 ± 0.0189` | `0.5090 ± 0.0523` |
  | `c6b_parity_best` | C6b parity | `0.2434 ± 0.0315` | `0.1521 ± 0.0104` | `0.5765 ± 0.0749` |
  | **`uniform_v1` (`phase_4`)** | **Phase 4 (F4b)** | **`0.1300 ± 0.0240`** | **`0.0989 ± 0.0201`** | **`0.2637 ± 0.0895`** |
- **Verdict:** **Phase 4 (`F4b`) is what cut `||∂q_pred(t+1)/∂u_t||_F` in half (`-53%`)!** Both `v0.16.0_phase2_c6b` and `v0.16.0_phase3` sit right in the `deep_gru_eq_s` sweet spot (`0.28–0.29` on-manifold, `0.53–0.56` off-manifold).

---

### Follow-Up Check 3: F4b Epoch-by-Epoch Control Gain Curve (`v0.16.0_phase3` → Ep 30)
- **Script:** `log_f4b_gain_curve.py` → `f4b_gain_curve.json`
- **Results (`||∂q_pred(t+1)/∂u_t||_F` at `t_c + 6`, `N=16`):**
  | F4b Epoch | On-manifold (`z_gt`) | Pure `Null(D_q)` shift | Off-manifold (`z_live`) |
  | :---: | ---: | ---: | ---: |
  | **0** | `0.2777` | `0.1991` | `0.5576` |
  | **5** | `0.2549` | `0.1970` | `0.5830` |
  | **10** | `0.1628` | `0.1470` | `0.4108` |
  | **20** | `0.1300` | `0.0989` | `0.2637` |
  | **30** | `0.1255` | `0.1052` | `0.2501` |
- **Verdict:** **Gradual collapse between epochs 5 and 20** (not an immediate epoch-1 shock). Gain stays completely healthy through epoch 5 (`on = 0.2549`, `off = 0.5830`), then drops sharply as Stream A fades out and short-horizon (`K = 6..16`) contact-only updates dominate (epochs 5 → 20), hitting the exact `v0.16.0` `checkpoint_phase_4.pt` values (`0.1300 / 0.2637`) at epoch 20 and plateauing by epoch 30.


---

## 6. `v0.16.2` Quarantine Experiments & Live Unity `Val [3200, 3249]` Verification

### Unity Bridge Exit-Code-2 Fix
- **Root cause:** Cold-starting Unity batchmode via `subprocess.Popen(..., stdout=DEVNULL, stderr=DEVNULL)` inside `UnityClosedLoopEnv` hit a licensing-client / lockfile cold-start race (`exit code 2` before log creation).
- **Fix:** Launch a single persistent Unity batchmode bridge server (`-executeMethod SPWM.Editor.GhostVisualizerSceneBuilder.StartClosedLoopBridge -bridgePort 55556`) and pass `--unity-port 55556` to `benchmark_mppi_control.py` / `eval_ood_480kg.py`. Because `UnityClosedLoopBridge.RunServer` loops over sequential client connections, all 5 evaluations reuse one Unity process cleanly with zero cold-start failures.

### Offline Step 3 Verification Gates (`train_pil_buffer_latched_n128.pt`, `t_c + 6`, `N=16`)
Script: `train_v0162_ablations.py` + `verify_step3_gates.py` → `v0162_step3_gates.json`.
All 3 ablations started from `v0.16.0_phase3` (`seed=42`, Phase 0 100% frozen):
1. `exp1_gain_preserve`: F4b 30 ep with `stream_a_w_floor = 0.40` + `jq` lower-bound hinge (`>= 0.265`, `w = 8.0`).
2. `exp2_null_reg`: 10 ep C6b + 30 ep F4b with $\mathcal{L}_{\text{null}}$ (`w_null = 2.0`, `eps ~ U(1.5, 2.5)`).
3. `exp3_combined`: 10 ep C6b + 30 ep F4b combining (1) and (2) (best EMA at ep 20, `score = 0.100`).

| Model | `on_manifold` `‖∂q/∂u‖_F` | `pure_null` (`drop`) | `off_manifold` | `‖J_fp·Δz_q^null‖` (`vis`) |
|---|---:|---:|---:|---:|
| `uniform_v1` (`v0.16.0` ref) | `0.1300` | `0.0989` (`+23.9%`) | `0.2637` | `0.524` (`0.255`) |
| `exp1_gain_preserve` | `0.2601` | `0.1998` (`+23.2%`) | `0.5791` | `0.480` (`0.277`) |
| `exp2_null_reg` | `0.0747` | `0.1064` (`-42.5%`) | `0.2956` | `0.186` (`0.112`) |
| **`exp3_combined`** | **`0.2505`** | **`0.2433` (`+2.9%`)** | **`0.4187`** | **`0.257` (`0.173`)** |

- **Key synergy:** `exp1` alone restores gain (`0.2601`) but retains the `+23.2%` null-space drop; `exp2` alone crushes the null-space leak (`0.186`) but collapses `on_manifold` gain to `0.0747`. **`exp3_combined`** achieves both simultaneously: `on = 0.2505`, `null_drop = +2.9%` (`< 10%`), and `-51%` lower `‖J_fp·Δz_q^null‖` (`0.257` vs `0.524`).

### Live Unity PhysX 4 PIL Results on `Val [3200, 3249]` (`N=50`, Seed 42)
Evaluated `checkpoint_f4b_ep5.pt` (restoring `‖∂q/∂u‖_F = 0.255` via early stop) and `exp3_combined/checkpoint_phase_4.pt`:

| Benchmark (`Val [3200, 3249]`) | `uniform_v1` (`v0.16.0`) | `deep_gru_eq_s` | `f4b_ep5` | **`exp3_combined` (`v0.16.2` cand.)** |
|---|---:|---:|---:|---:|
| **31-step nominal** | `68.0%` (`1.53 cm`, `30.5` flips) | `80.0%` (`1.73 cm`, `19.5` flips) | `70.0%` (`1.49 cm`, `39.0` flips) | **`86.0%`** (`1.15 ± 1.05 cm`, `33.5` flips) |
| **1.0% noise Filter OFF** | `68.0%` (`1.91 cm`, `29.7` flips) | `44.0%` (`3.26 cm`, `16.9` flips) | `62.0%` (`1.78 cm`, `38.3` flips) | **`84.0%`** (`1.45 ± 1.32 cm`, `33.5` flips) |
| **31-step 4.80 kg OOD** | — | — | `52.0%` (`1.52 cm`, `37.8` flips) | **`74.0%`** (`1.32 ± 1.10 cm`, `34.7` flips) |
| **100-step (`100_all`)** | `0.0%` (`6.91 cm`, `72.0` flips) | `4.0%` (`2.42 cm`, `95.0` flips) | `0.0%` (`4.29 cm`, `88.0` flips) | **`0.0%`** (`4.89 ± 1.61 cm`, `90.1` flips) |
| **100-step (`100_window`)** | `0.0%` (`6.50 cm`, `67.5` flips) | `4.0%` (`2.80 cm`, `96.5` flips) | `10.0%` (`4.37 cm`, `94.1` flips) | **`8.0%`** (`4.45 ± 2.29 cm`, `81.8` flips) |

- **Verdict:**
  1. `f4b_ep5` confirms that simply restoring `‖∂q/∂u‖_F` (`0.130 → 0.255`) eliminates **2.62 cm** of the `100_all` error (`6.91 → 4.29 cm`) and lifts `100_window` `Succ@104` from `0.0% → 10.0%`, at the cost of incomplete F4b convergence on 1.0% noise (`62.0%`) and 4.80 kg OOD (`52.0%`).
  2. **`exp3_combined`** breaks every 31-step ceiling (`86.0%` nominal, `84.0%` 1.0% Filter-OFF noise — beating `v0.16.0` by `+18 / +16 pp` and `deep_gru_eq_s` by `+6 / +40 pp` — and `74.0%` on 4.80 kg OOD) while cutting 100-step error by **`> 2.0 cm`** (`6.91 → 4.89 cm` `100_all`, `6.50 → 4.45 cm` `100_window`) and doubling `deep_gru_eq_s`'s `100_window` `Succ@104` (`8.0%` vs `4.0%`) with fewer flips (`81.8` vs `96.5`).


### Causal Decomposition: `uniform_v1 → exp1_gain_preserve → exp3_combined` (`Val [3200, 3249]`, `N=50`)

| Benchmark (`Val [3200, 3249]`) | `uniform_v1` (`v0.16.0`) | `exp1_gain_preserve` | `exp3_combined` (`w_null=2.0`) |
|---|---:|---:|---:|
| **31-step nominal** | `68.0%` (`1.53 cm`, `30.5` fl) | `70.0%` (`1.49 cm`, `39.3` fl) | **`86.0%`** (`1.15 cm`, `33.5` fl) |
| **1.0% noise Filter OFF** | `68.0%` (`1.91 cm`, `29.7` fl) | `68.0%` (`1.88 cm`, `39.2` fl) | **`84.0%`** (`1.45 cm`, `33.5` fl) |
| **31-step 4.80 kg OOD** | — | `60.0%` (`1.66 cm`, `38.6` fl) | **`74.0%`** (`1.32 cm`, `34.7` fl) |
| **`100_all` (`EE@104`, `Succ`)** | `6.91 cm` (`0.0%`, `72.0` fl) | **`3.83 cm` (`2.0%`, `89.8` fl)** | `4.89 cm` (`0.0%`, `90.1` fl) |
| **`100_all` (`Latch`, `Rot@104`)** | `100.0%`, `0.1914 rad` | `96.0%`, `0.1516 rad` | **`98.0%`, `0.1270 rad`** |
| **`100_window` (`EE@104`, `Succ`)** | `6.50 cm` (`0.0%`, `67.5` fl) | `4.56 cm` (**`10.0%`**, `91.9` fl) | **`4.45 cm`** (`8.0%`, **`81.8` fl**) |

- **Causal isolation:**
  1. **Gain preservation (`exp1`)** drives the entire 100-step transport recovery (`6.91 → 3.83 cm` on `100_all`, `10.0%` `Succ@104` on `100_window`), while leaving 31-step flat (`70% / 68% / 60%`).
  2. **$\mathcal{L}_{\text{null}}$ (`exp1 → exp3`)** drives the massive 31-step + OOD + orientation jump (`+16 pp` nominal, `+16 pp` 1.0% noise, `+14 pp` 4.80 kg OOD, `-16%` `Rot@104`, `-10` flips on `100_window`), while `w_null = 2.0` slightly over-damps `off_manifold` gain (`0.579 → 0.419`), costing `+1.06 cm` on `100_all`.
  3. **Self-referenced anchor:** Replaced hardcoded `target_jq_fro = 0.265` in `train_v0162_ablations.py` with `measure_phase3_jq_anchor(...)` (`0.95 * ref_jq_fro`). Next candidate: lighten `w_null` (`2.0 → 0.5–1.0`) with the self-referenced `phase_3` anchor.
