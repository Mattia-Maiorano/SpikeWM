# 03 — Verified Benchmarks, Evidence & Replication (SSOT Mirror)

Every numerical value in this document mirrors [`results/final_paper_ssot_n300.json`](../results/final_paper_ssot_n300.json) 1-to-1. All closed-loop benchmarks run in synchronous **Unity `6000.5.7f1` PhysX 4** with Guardrail 2 deterministic seeding (`model_seed * 100000 + traj_id`), `assert actions is not None` burn-in conditioning enforced, universal coincidence filtering ON (unless explicitly ablated), `final_rot_error_rad`, and zero Unity PIL checkpoint screening.

> [!NOTE]
> **SSOT Status (`cw_sa_status = ACTIVE_V0_16_2_3SEED_PARITY_COMPLETE`):**
> Full 3-seed (`42, 101, 2024`) parity training and held-out **`Test [3600, 3699]` (`N = 100`/seed, `N = 300` pooled)** evaluation for **`SPWM-v0.16.2`** (`SPWM`, `SPWM-LIF`, `ANN-Rate`, and Train-only-buffer `DeepGRU eq_s`) is **complete** and synced to `results/final_paper_ssot_n300.json` (`v0_16_2_parity_test_n300`) and [`RESULTS_v0.16.2_PARITY.md`](../RESULTS_v0.16.2_PARITY.md).
> - **Section 0.1 (below)** is the **active `v0.16.2` 3-seed held-out `Test [3600, 3699]` parity SSOT**.
> - **Section 0** retains the `v0.16.0` `Val [3200, 3249]` reference baseline; **Sections 1–5 & 7–10** retain the historical `v0.15.3` tables for archival provenance.
> - **Table VI** (layer MAC/SOP energy accounting) is unaffected.

---

## 0.1 Active `SPWM-v0.16.2` 3-Seed Held-Out Parity SSOT (`Test [3600, 3699]`, `N = 300` Pooled)

Executed via [`experiments/eval/benchmark_mppi_control.py`](../experiments/eval/benchmark_mppi_control.py) and [`scripts/eval/eval_ood_480kg_parity.py`](../scripts/eval/eval_ood_480kg_parity.py) across seeds `42, 101, 2024` (`N = 100`/seed, `trust_region` visual gating, Train-only `ClosedLoopBuffer` hygiene). Full per-seed breakdown, `F4b` `S` curves, and post-F4b mechanistic diagnostics are in [`RESULTS_v0.16.2_PARITY.md`](../RESULTS_v0.16.2_PARITY.md).

| Suite (`Test [3600, 3699]`, `N=300`) | **SPWM (`v0.16.2`)** | SPWM-LIF (`v0.16.2`) | ANN-Rate (`v0.16.2`) | DeepGRU (`eq_s`, Train-only buffer) |
| :--- | :---: | :---: | :---: | :---: |
| **31-step Nominal** (`Succ`, `Term`, `Rot`) | **`74.0 ± 13.4%`** (`1.38 cm`, `0.0379`) | `60.0 ± 13.6%` (`1.98 cm`, `0.0485`) | `48.3 ± 20.9%` (`2.57 cm`, `0.0483`) | `72.0 ± 9.9%` (`1.69 cm`, `0.0505`) |
| **1.0% Noise FOFF** (`Succ`, `Term`, `Rot`) | **`70.7 ± 18.2%`** (`1.62 cm`, `0.0425`) | `56.3 ± 13.9%` (`2.14 cm`, `0.0510`) | `46.3 ± 22.9%` (`2.69 cm`, `0.0473`) | `26.7 ± 9.5%` (`3.58 cm`, `0.0939`) |
| **31-step 4.80 kg OOD** (`Succ`, `Term`, `Latch`) | **`64.0 ± 16.3%`** (`1.49 cm`, `100.0%`) | `44.3 ± 11.7%` (`2.32 cm`, `99.7%`) | `34.3 ± 20.8%` (`2.81 cm`, `100.0%`) | `50.7 ± 7.6%` (`1.93 cm`, `99.7%`) |
| **100-step `100_all`** (`EE@104`, `Succ`, `Flips`) | `3.73 ± 1.18 cm` (`8.3%`, `86.0`) | `4.43 ± 2.01 cm` (`10.7%`, `69.3`) | `11.84 ± 5.05 cm` (`1.0%`, `71.7`) | **`2.34 ± 0.29 cm`** (`20.0%`, `97.6`) |
| **100-step `100_window`** (`EE@104`, `Succ`, `Flips`) | `5.91 ± 2.32 cm` (`6.0%`, `79.9`) | `10.23 ± 0.82 cm` (`2.7%`, `58.6`) | `12.03 ± 5.13 cm` (`1.0%`, `71.3`) | **`2.49 ± 0.23 cm`** (`22.3%`, `97.2`) |
| **MPPI Latency (ms/step)** | **`22.6–23.1 ms`** | `22.5–23.1 ms` | `22.6–23.3 ms` | `39.2–40.0 ms` |

* **Post-F4b Mechanistic Verification (`SPWM v0.16.2`, `t_c + 6`, `N = 16`, 3-seed mean ± std):**
  `‖∂q/∂u‖_F`: `on_manifold = 0.0872 ± 0.0065`, `pure_null = 0.1113 ± 0.0281`, `off_manifold = 0.2980 ± 0.0444`; Null-space force distortion `‖J_fp · Δz_q^null‖ = 0.1746 ± 0.0139` (`-66.7%` vs. `v0.16.0` `0.524`), `‖J_fp · Δz_q^vis‖ = 0.1008 ± 0.0139` (`1.77 ± 0.32×` ratio).
* **Per-Seed Variance Note:** `SPWM` Seeds `42` and `101` converged at `F4b ep 20 / 15` (`84%/83%` nominal, `85%/82%` 1.0% noise, `76%/75%` 4.80 kg OOD, `4.35/2.09 cm` `100_all`, `4.13/4.41 cm` `100_window`); Seed `2024` hit a benign `0.002` EMA `ep=1` tie-break (`0.104` vs `0.106` at `ep 15`).

---

## 0. Active Canonical `CW → SA` Official Validation SSOT (`Val [3200, 3249]`, `N = 50`, Seed 42)

Executed strictly via [`experiments/eval/benchmark_mppi_control.py`](../experiments/eval/benchmark_mppi_control.py) (`--split val --num-episodes 50 --unity-pil --baseline-handover-mode trust_region`). Promoted `v0.16.0` checkpoint: `results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt`; archived diagnostics index: [`results/archive/suite5_diagnostics/README.md`](../results/archive/suite5_diagnostics/README.md).

| Suite (`Val [3200, 3249]`, `N=50`, Seed 42) | Prior `CW → SA` `SPWM` *(STALE)* | **Canonical `SPWM` (`v1_spwm_sa`)** | `Deep GRU` (`50ep Eq. S`) |
| :--- | :---: | :---: | :---: |
| **31-step Nominal (`TR`)** | `56.0%` (`1.59 cm`, `0.0471 rad`, `98%` latch) | **`68.0%`** (`1.53 cm`, `0.0412 rad`, `98%` latch) | `80.0%` (`1.73 cm`, `0.0433 rad`, `98%` latch) |
| **31-step `1.0%` Noise (Filter OFF, `TR`)** | `54.0%` (`2.01 cm`, `0.0539 rad`, `96%` latch) | **`68.0%`** (`1.91 cm`, `0.0452 rad`, `98%` latch) | `44.0%` (`3.26 cm`, `0.0857 rad`, `72%` latch) |
| **100-step Windowed `TR` (`[5, 104]`)** | `21.47 cm` (`0.7280 rad`, `96%` latch) | **`6.50 cm`** (`0.3069 rad`, `96%` latch) | `2.80 cm` (`0.0651 rad`, `80%` latch) |
| **100-step Continuous `TR` (`--force-phi-all-steps`)** | `9.94 cm` (`0.4273 rad`, `96%` latch) | **`6.91 cm`** (`0.1914 rad`, `100%` latch) | `2.42 cm` (`0.0686 rad`, `86%` latch) |

### 5-Trajectory Phantom-Momentum Physics Probe (`Val [3200..3204]`, `100-step --force-phi-all-steps`)

| Model | Checkpoint | `||z_q - z_q_gt||_2` | `||z_p - z_p_gt||_2` | `||v_pred - v_phys||_2` | `||v_obs - v_phys||_2` | `t_c+12` Counterfactual (`J_dir` \| `J_model` \| `J_rout`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prior `SPWM` *(STALE)* | `t_c+6 / t_c+12 / t_c+25` | `3.189 / 3.064 / 3.223` | `2.390 / 2.329 / 2.386` | `0.305 / 0.562 / 0.471` | `0.665 / 1.506 / 0.995` | `21.16` \| `111.83` \| `123.31` |
| **Canonical `SPWM` (`v1`)** | `t_c+6 / t_c+12 / t_c+25` | **`2.643 / 2.645 / 2.622`** | **`1.748 / 1.592 / 1.636`** | `0.301 / 0.571 / 0.368` | **`0.542 / 1.043 / 0.556`** | `23.05` \| `101.56` \| `120.28` |

---

## 1. Table I — Nominal Closed-Loop Reaching, Latching & Lifting (`Test [3600, 3699]`, `N = 300` Pooled) — `[STALE for CW → SA Models]`

Universal coincidence filter clean-frame false-activation rate across all `159,476` Nominal frames: **`0.097%`** (`154 / 159,476`).

| Model (Mode) | Task Success (%) `[42/101/2024]` | Latch (%) | Min EE (cm) | Term EE (cm) | Final Rot (rad) | Mean $|\ddot{q}|$ | Dir. Flips | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Priv. Jac-IK + PD (Oracle, 3.0×/1.0× native drives, `N = 100`)* | *99.0* | *100.0* | *0.12* | *0.20* | *0.0144* | *0.0256* | *57.1* | *5.59* |
| Reactive BC (`N = 100`) | `8.0` | `50.0` | `1.48` | `4.99` | `0.1499` | `0.0063` | `29.1` | `3.58` |
| Cont. RSSM (`pre_dagger_60ep`, `TR`) | `10.3 ± 2.1` `[12/8/11]` | `81.3` | `0.80` | `3.31` | `0.0747` | `0.0285` | `63.9` | `31.72` |
| Cont. RSSM (`pre_dagger_60ep`, `OL`) | `11.3 ± 3.2` `[10/9/15]` | `79.3` | `0.82` | `3.36` | `0.0746` | `0.0286` | `63.8` | `31.81` |
| Cont. RSSM (`pre_dagger_60ep`, `Un-Gated`) | `8.7 ± 2.5` `[9/6/11]` | `85.3` | `0.77` | `3.53` | `0.0773` | `0.0285` | `63.1` | `31.73` |
| Deep GRU (`TR`) | `53.0 ± 8.5` `[61/44/54]` | `84.0` | `0.92` | `2.51` | `0.0574` | `0.0044` | `16.8` | `39.20` |
| Deep GRU (`OL`) | `48.0 ± 8.9` `[58/41/45]` | `84.7` | `0.88` | `2.46` | `0.0585` | `0.0045` | `16.6` | `39.17` |
| Deep GRU (`Un-Gated`) | `25.3 ± 17.2` `[45/13/18]` | `74.7` | `1.01` | `3.21` | `0.0751` | `0.0066` | `25.4` | `39.13` |
| Cont. RSSM (`50ep Eq. S`, `TR`) | `6.3 ± 3.5` `[6/3/10]` | `79.3` | `0.82` | `3.27` | `0.0741` | `0.0316` | `64.4` | `31.72` |
| Cont. RSSM (`50ep Eq. S`, `OL`) | `8.7 ± 4.9` `[11/3/12]` | `78.0` | `0.84` | `3.27` | `0.0779` | `0.0315` | `64.4` | `31.68` |
| Cont. RSSM (`50ep Eq. S`, `Un-Gated`) | `5.3 ± 2.1` `[7/3/6]` | `81.3` | `0.86` | `3.44` | `0.0861` | `0.0317` | `63.5` | `31.71` |
| Deep GRU (`50ep Eq. val_loss`, `TR`) | `66.3 ± 9.9` `[73/55/71]` | `95.3` | `0.63` | `1.89` | `0.0452` | `0.0045` | `17.4` | `39.13` |
| Deep GRU (`50ep Eq. val_loss`, `OL`) | `61.7 ± 17.0` `[72/42/71]` | `95.3` | `0.64` | `1.93` | `0.0484` | `0.0046` | `16.9` | `39.22` |
| Deep GRU (`50ep Eq. val_loss`, `Un-Gated`) | `47.7 ± 19.7` `[70/40/33]` | `82.3` | `0.77` | `2.32` | `0.0655` | `0.0059` | `24.3` | `39.22` |
| Deep GRU (`50ep Eq. S`, `TR`) | **`68.3 ± 12.7`** `[78/54/73]` | `94.0` | `0.65` | `1.89` | `0.0461` | `0.0045` | `17.5` | `39.16` |
| Deep GRU (`50ep Eq. S`, `OL`) | `64.7 ± 17.9` `[76/44/74]` | `95.0` | `0.63` | `1.88` | `0.0475` | `0.0046` | `17.0` | `39.03` |
| Deep GRU (`50ep Eq. S`, `Un-Gated`) | `43.0 ± 17.3` `[63/34/32]` | `81.7` | `0.79` | `2.45` | `0.0647` | `0.0060` | `24.7` | `39.04` |
| ANN-Rate (`Pre-CW`, `TR`) | `20.7 ± 14.5` `[30/4/28]` | `71.7` | `1.06` | `4.57` | `0.0548` | `0.0107` | `35.1` | `22.65` |
| ANN-Rate (`Pre-CW`, `OL`) | `19.7 ± 12.7` `[27/5/27]` | `72.3` | `1.04` | `4.70` | `0.0570` | `0.0106` | `34.4` | `22.67` |
| ANN-Rate (`Uniform SA`, `TR`) | `46.3 ± 23.1` `[68/49/22]` | `97.3` | `0.54` | `2.50` | `0.0506` | `0.0062` | `23.4` | `22.65` |
| ANN-Rate (`Uniform SA`, `OL`) | `47.3 ± 19.5` `[67/47/28]` | `94.7` | `0.55` | `2.56` | `0.0511` | `0.0062` | `23.0` | `22.47` |
| ANN-Rate (`Uniform SA`, `Un-Gated`) | `0.7 ± 0.6` `[1/1/0]` | `28.3` | `0.79` | `5.79` | `0.1136` | `0.0119` | `29.1` | `22.28` |
| **SPWM (`Uniform SA`, `OL`)** | `58.7 ± 7.1` `[65/60/51]` | `92.7` | **`0.45`** | **`1.45`** | `0.0470` | `0.0071` | `29.6` | `22.47` |
| SPWM (`Uniform SA`, `Un-Gated`) | `7.3 ± 6.1` `[2/14/6]` | `57.3` | `0.72` | `5.17` | `0.1590` | `0.0075` | `31.3` | `22.48` |
| **SPWM (`Uniform SA`, `TR` — Primary)** | **`63.0 ± 15.6`** `[72/72/45]` | `93.3` | **`0.45`** | `1.56` | **`0.0456`** | `0.0070` | `30.1` | `22.43` |

*Note on ANN-Rate recovery:* Uniform `CW → SA` lifts `ANN-Rate (TR)` by **`+25.6 pp`** (`20.7% → 46.3%`). However, under active perception (`t2_ap_100`), `ANN-Rate` drifts to `4.28 / 5.73 / 16.44 cm` across seeds `42 / 101 / 2024` vs. SPWM's `3.83 / 2.89 / 2.53 cm`, despite `ANN-Rate` achieving slightly lower offline open-loop `cw_ol` (`1.37–1.45 cm`).

### Paired Significance Tests vs. `SPWM (Uniform SA, TR)` (`N = 300`)

| Comparison | `Δ Success` (`p_McN`) | `Δ Min EE` (cm) `[95% CI]` (`p_W`) | `Δ Term EE` (cm) `[95% CI]` (`p_W`) |
| :--- | :---: | :---: | :---: |
| vs. `Deep GRU (TR)` | **`+10.0 pp`** (`0.0120`) | **`−0.47`** `[-0.56, -0.38]` (`1.36e-25`) | **`−0.95`** `[-1.19, -0.72]` (`3.25e-15`) |
| vs. `Deep GRU (50ep Eq. S, TR)` | `−5.3 pp` (`0.171`, NS) | **`−0.20`** `[-0.27, -0.13]` (`3.33e-09`) | `−0.33` `[-0.54, -0.13]` (`0.143`) |
| vs. `Deep GRU (50ep Eq. val_loss, TR)` | `−3.3 pp` (`0.403`, NS) | **`−0.18`** `[-0.25, -0.12]` (`2.85e-08`) | `−0.33` `[-0.54, -0.14]` (`0.128`) |
| vs. `ANN-Rate (Uniform SA, TR)` | **`+16.7 pp`** (`2.02e-06`) | **`−0.09`** `[-0.13, -0.05]` (`4.19e-06`) | **`−0.94`** `[-1.15, -0.73]` (`2.59e-19`) |
| vs. `Cont. RSSM (TR)` | **`+52.7 pp`** (`9.14e-36`) | **`−0.34`** `[-0.40, -0.28]` (`1.26e-24`) | **`−1.75`** `[-1.99, -1.54]` (`2.48e-35`) |
| vs. `Cont. RSSM (50ep Eq. S, TR)` | **`+56.7 pp`** (`6.51e-43`) | **`−0.36`** `[-0.42, -0.31]` (`6.11e-30`) | **`−1.71`** `[-1.93, -1.49]` (`5.17e-35`) |
| vs. `SPWM (Un-Gated)` | **`+55.7 pp`** (`2.47e-41`) | **`−0.27`** `[-0.32, -0.22]` (`1.69e-25`) | **`−3.62`** `[-3.94, -3.29]` (`1.02e-46`) |
| vs. `SPWM (OL)` | `+4.3 pp` (`0.177`) | `+0.003` `[-0.02, +0.03]` (`0.809`) | `+0.11` `[-0.02, +0.23]` (`7.15e-03`) |

---

## 2. Table II — Multi-Horizon Open-Loop Rollout Fidelity (`Test [3600, 4000)`, `N = 400`, 3-Seed Mean ± Std) — `[STALE for CW → SA Models]`

| Architecture (Seeds) | `H = 1` Pos MSE | `H = 10` Pos MSE | `H = 50` Pos MSE | `H = 100` Pos MSE | `H = 1` Vel MSE | `H = 10` Vel MSE | `H = 100` Vel MSE | Overall L2 (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM** (`3`) | `0.00009 ± 0.00001` | `0.00048 ± 0.00002` | `0.00154 ± 0.00010` | **`0.00106 ± 0.00006`** | `0.00220 ± 0.00182` | `0.00792 ± 0.00215` | **`0.00558 ± 0.00022`** | **`0.05987 ± 0.00258`** |
| ANN-Rate (`3`) | `0.00016 ± 0.00007` | `0.00041 ± 0.00004` | `0.00169 ± 0.00009` | `0.00118 ± 0.00016` | `0.00094 ± 0.00095` | `0.01288 ± 0.00237` | `0.00621 ± 0.00066` | `0.06312 ± 0.00128` |
| Cont. RSSM (`3`) | `0.00001 ± 0.00001` | `0.00029 ± 0.00006` | `0.00166 ± 0.00002` | `0.00145 ± 0.00009` | `0.00033 ± 0.00017` | `0.01659 ± 0.00244` | `0.02101 ± 0.00044` | `0.06072 ± 0.00136` |
| Deep GRU (`3`) | `0.00003 ± 0.00001` | `0.00147 ± 0.00044` | `0.00195 ± 0.00003` | `0.00469 ± 0.00048` | `0.00203 ± 0.00019` | `0.01852 ± 0.00237` | `0.08716 ± 0.01445` | `0.08903 ± 0.00010` |
| Cont. RSSM (`50ep Eq. S`, `3`) | `0.00001 ± 0.00000` | `0.00016 ± 0.00004` | `0.00158 ± 0.00003` | `0.00153 ± 0.00018` | `0.00035 ± 0.00018` | `0.01659 ± 0.00392` | `0.02585 ± 0.00083` | `0.05597 ± 0.00061` |
| Deep GRU (`50ep Eq. S`, `3`) | `0.00003 ± 0.00001` | `0.00114 ± 0.00024` | `0.00179 ± 0.00004` | `0.00499 ± 0.00028` | `0.00279 ± 0.00035` | `0.01921 ± 0.00233` | `0.09814 ± 0.01176` | `0.08036 ± 0.00061` |
| ConvLSTM (`1`) | `0.00002` | `0.00012` | `0.00150` | `0.00707` | `0.00147` | `0.00553` | `0.33696` | `0.06597` |

---

## 3. Table III — Six-Stage SPWM Component Ablation (`Test [3600, 3699]`, `N = 300`) — `[STALE — Prior CW → SA Config]`

| Stage | Configuration | Task Success (%) | Latch (%) | Min EE (cm) | Term EE (cm) | Final Rot (rad) | Mean $|\ddot{q}|$ | Dir. Flips |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Phase 1 (`M1`, unsmooth MPPI, no lookahead, `OL`) | `1.3 ± 1.5` | `76.3` | `0.89` | `5.65` | `0.0752` | `0.0090` | `34.3` |
| 2 | `+` Smooth MPPI (`max_action_delta=0.10`, accel/jerk/limit) | `0.0 ± 0.0` | `79.0` | `0.89` | `5.94` | `0.0814` | `0.0086` | `31.5` |
| 3 | `+` Uniform `CW` (`checkpoint_phase_3.pt`) | `9.7 ± 5.9` | `92.3` | `0.61` | `3.88` | `0.0656` | `0.0103` | `42.3` |
| 4 | `+` Uniform `SA` (`checkpoint_phase_4.pt`) | `4.3 ± 2.3` | `94.0` | `0.57` | `4.22` | `0.0772` | `0.0069` | `32.0` |
| 5 | `+` 2-Stage SE(3) Lookahead (`OL`) | `58.7 ± 7.1` | `92.7` | `0.45` | **`1.45`** | `0.0470` | `0.0071` | `29.6` |
| 6 | **`+` Target-Agnostic Trust-Region Gate (`TR`, Primary)** | **`63.0 ± 15.6`** | `93.3` | **`0.45`** | `1.56` | **`0.0456`** | `0.0070` | `30.1` |

---

## 4. Table IV — 5-Regime Zero-Shot OOD Stress Suite (`N = 300`/Regime, `N = 1,500` Pooled, Universal Filter ON) — `[STALE for CW → SA Models]`

Universal coincidence filter trigger rates per regime: `Nominal = 0.097%` (`154 / 159,476`), `1.0% Noise = 99.343%` (`82,661 / 83,208`), `4.80 kg = 0.082%` (`68 / 83,208`), `0.80× Drift = 0.060%` (`50 / 83,208`), `1.20× Drift = 0.041%` (`34 / 83,208`).

| Model (Mode) | Nominal (%) | 1.0% Noise (%) | 4.80 kg Payload (%) | 0.80× Drift (%) | 1.20× Drift (%) | **Pooled `N=1,500` (%)** | Pooled Term EE (cm) | Paired vs. SPWM `TR` (`p_McN` / `Δ Term EE [95% CI]`, `p_W`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM (`TR`)** | **`63.0 ± 15.6`** | `64.3 ± 17.2` | `46.3 ± 12.7` | **`70.0 ± 5.6`** | `49.7 ± 13.8` | **`58.7`** | `1.55` | — |
| **SPWM (`OL`)** | `58.7 ± 7.1` | **`65.3 ± 5.1`** | **`47.0 ± 7.9`** | `69.0 ± 6.0` | **`53.3 ± 6.4`** | **`58.7`** | **`1.44`** | `+0.0 pp` (`1.00`) / `+0.11 [+0.07, +0.16] cm` (`2.05e-10`) |
| Deep GRU (`TR`) | `53.0 ± 8.5` | `44.3 ± 6.4` | `36.7 ± 10.0` | `55.0 ± 6.1` | `46.7 ± 11.5` | `47.1` | `2.64` | **`+11.5 pp`** (`1.11e-11`) / **`−1.09 [-1.19, -0.98] cm`** (`1.44e-85`) |
| Deep GRU (`OL`) | `48.0 ± 8.9` | `39.0 ± 11.5` | `37.7 ± 11.6` | `50.7 ± 6.5` | `40.0 ± 10.8` | `43.1` | `2.57` | **`+15.6 pp`** (`4.80e-19`) / **`−1.02 [-1.12, -0.91] cm`** (`7.49e-74`) |
| Deep GRU (`50ep Eq. S`, `TR`) | **`68.3 ± 12.7`** | `53.3 ± 10.2` | `45.0 ± 14.2` | **`72.7 ± 10.2`** | **`59.7 ± 16.3`** | **`59.8`** | `2.05` | vs. `SPWM TR`: `Noise +11.0 pp (4.65e-3)`, `Drift1.2 −10.0 pp (7.85e-3)`; `MinErr p≤3.08e-8` all 5 |
| Deep GRU (`50ep Eq. S`, `OL`) | `64.7` | `48.3` | `44.3` | `72.3` | `56.7` | `57.3` | `2.08` | `+14.2 pp` over `Deep GRU (OL)` |
| ANN-Rate (`TR`) | `46.3 ± 23.1` | `48.7 ± 17.0` | `30.7 ± 20.6` | `51.7 ± 17.6` | `42.3 ± 23.0` | `43.9` | `2.48` | **`+14.7 pp`** (`9.99e-22`) / **`−0.93 [-1.02, -0.84] cm`** (`5.83e-81`) |
| ANN-Rate (`OL`) | `47.3 ± 19.5` | `48.7 ± 17.2` | `25.3 ± 16.2` | `49.0 ± 17.5` | `41.7 ± 20.5` | `42.4` | `2.54` | **`+16.3 pp`** (`1.32e-25`) / **`−0.99 [-1.08, -0.89] cm`** (`4.82e-90`) |

---

## 5. Table V — Universal Coincidence-Filter Ablation (`1.0%` Noise, `N = 300`, `TR` Mode) — `[STALE for CW → SA Models]`

| Architecture (`TR`) | Filter OFF (%) | Filter ON (%) | `Δ` ON vs. OFF (`p_McN`) | Filter OFF: SPWM Lead (`p_McN` / `Δ Term EE`, `p_W`) | Filter ON: SPWM Lead (`p_McN` / `Δ Term EE`, `p_W`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SPWM (`Uniform SA`)** | **`64.0 ± 18.2`** (`1.62 cm`) | **`64.3 ± 17.2`** (`1.47 cm`) | `+0.3 pp` (`1.000`) | — | — |
| ANN-Rate (`Uniform SA`) | `43.0 ± 20.7` (`2.56 cm`) | `48.7 ± 17.0` (`2.49 cm`) | `+5.7 pp` (`0.0893`) | **`+21.0 pp`** (`4.16e-10`) / **`−0.95 cm`** (`2.26e-16`) | **`+15.7 pp`** (`9.45e-06`) / **`−1.02 cm`** (`1.67e-19`) |
| Deep GRU | `33.0 ± 14.9` (`3.37 cm`) | `44.3 ± 6.4` (`2.75 cm`) | **`+11.3 pp`** (`9.87e-04`) | **`+31.0 pp`** (`2.24e-14`) / **`−1.75 cm`** (`3.15e-33`) | **`+20.0 pp`** (`3.37e-07`) / **`−1.28 cm`** (`1.66e-22`) |
| Deep GRU (`50ep Eq. S`) | `29.0 ± 14.5` (`3.42 cm`) | `53.3 ± 10.2` (`2.34 cm`) | **`+24.3 pp`** | **`+35.0 pp`** / **`−1.80 cm`** | **`+11.0 pp`** (`4.65e-03`) / **`−0.87 cm`** (`2.38e-10`) |

---

## 6. Table VI — Strict Per-Layer Three-Regime 20 Hz Energy Accounting (Corrected `μW` Standby vs. `mW` Active)

Profiled on locked 3-seed `SPWM Uniform SA` (`12.15 ± 0.19%` firing rate; Loihi-2 `1.5 pJ/SOP` applied **exclusively** to binary presynaptic spike projection `fuse_spikes(s_t)` = `24,576 × r_spk` → **`2,986.2 ± 47.4` SOPs/step** = `4.48 nJ/step`; Orin GPU `0.9 pJ/MAC` applied to all continuous dense projections: `input_proj` `32,768` + `recurrent_proj` `24,576` + `q_proj` `8,192` + `action_proj` `1,536` + `fuse_mems(tanh(V_t))` `24,576` = **`91,648` MACs/step** = `82.48 nJ/step`). Shared `EventEncoder` CNN = `882,688` MACs (`794.42 nJ/step` = **`15.89 μW`** at 20 Hz); because `98.88%` of active-episode steps exceed `activity_threshold = 0.001`, active-episode CNN power-gating is **not** claimed.

| Architecture | Params | Core Ops (`MACs` \| `SOPs`) | **1. Core-Only Idle Standby** (`nJ/step` \| `μW` @ 20 Hz \| Rel.) | **2. Full Un-Gated Standby** (`nJ/step` \| `μW` @ 20 Hz \| Rel.) | **3. Active 20 Hz MPPI E2E** (`mJ/step` \| `mW` @ 20 Hz \| Rel.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SPWM (Hybrid Core)** | `326,092` | `91,648` \| `2,986.2` | `86.96` \| `1.739 μW` \| **`1.00×`** | `881.38` \| `17.63 μW` \| **`1.00×`** | `1.098` \| `21.96 mW` \| **`1.00×`** |
| ANN-Rate | `326,092` | `116,224` \| `0` | `104.60` \| `2.092 μW` \| `1.20×` | `899.02` \| `17.98 μW` \| `1.02×` | `1.098` \| `21.96 mW` \| `1.00×` |
| Deep GRU | `338,868` | `319,256` \| `0` | `287.33` \| `5.747 μW` \| `3.30×` | `1081.75` \| `21.63 μW` \| `1.23×` | `2.218` \| `44.37 mW` \| `2.02×` |
| Cont. RSSM | `380,460` | `321,536` \| `0` | `289.38` \| `5.788 μW` \| `3.33×` | `1083.80` \| `21.68 μW` \| `1.23×` | `2.110` \| `42.21 mW` \| `1.92×` |
| ConvLSTM | `296,892` | `15,498,080` \| `0` | `13948.27` \| `278.965 μW` \| `160.39×` | `14742.69` \| `294.85 μW` \| `16.73×` | `117.839` \| `2356.78 mW` \| `107.33×` |

*(Regime 1 applies strictly to inter-episode static idle when the dense CNN is bypassed; Regime 3 includes `7,680` MPPI rollout steps/cycle + full pipeline.)*

---

## 7. True `N = 300` Failure-Mode Forensics (Figure 2, `SPWM SA TR`) — `[STALE — Prior CW → SA Config]`

Evaluated strictly with `final_rot_error_rad` across the `111 / 300` failed Nominal episodes (overlap permitted):
* **Final $\mathrm{SO}(3) \ge 0.05\text{ rad}$:** **`91 / 111`** (**`73 = 65.8%`** fail $\mathrm{SO}(3)$ *only*, passing position, latch, and velocity).
* **Settling Position $\ge 3.0\text{ cm}$:** `21 / 111`
* **No Latch @ $t_c$:** `20 / 111`
* **Terminal Velocity $\ge \tau_{\text{vel}}$:** `5 / 111`

---

## 8. Genuine Trained-From-Scratch `SPWM-LIF` ($\gamma = 0.0$) Mechanistic & Multi-Step 1% Noise-Propagation Probe (Figure 3, `N = 300`) — `[STALE — Prior CW → SA Config]`

Evaluated across all 3 locked seeds (`42, 101, 2024`, `Test [3600, 3699]`, `N = 300` paired rollouts) under `1.0%` background-activity sensory noise with both universal coincidence filter **OFF** and **ON**, replacing the single-step exact-equality spike mask metric with apples-to-apples decoded joint-angle drift $\|\hat{\mathbf{q}}_{\text{noisy}}(t) - \hat{\mathbf{q}}_{\text{clean}}(t)\|_2$ (rad) and Cartesian end-effector drift $\|\mathrm{FK}(\hat{\mathbf{q}}_{\text{noisy}}(t)) - \mathrm{FK}(\hat{\mathbf{q}}_{\text{clean}}(t))\|_2$ (cm).

| Model (`Uniform SA, TR`) | 1% Joint / EE Drift, Filter OFF (`rad` \| `cm`) | 1% Joint / EE Drift, Filter ON (`rad` \| `cm`) | Firing / Act. Rate | Pre→Post-$t_c$ Latent Disp. (`Δ%`) | Nominal (`N=300`) `[42/101/2024]` | 1.0% Noise (`N=300`) `[42/101/2024]` | 4.80 kg OOD (`N=300`) `[42/101/2024]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM-ALIF ($\gamma=0.18$)** | `0.1213 ± 0.0258` \| `2.28 ± 0.53` | `0.0606 ± 0.0136` \| `1.23 ± 0.29` | `0.121 ± 0.002` | `0.58 → 0.56` (**`−3.4%`**) | **`63.0 ± 15.6%`** `[72/72/45]` | **`64.3 ± 17.2%`** `[70/78/45]` | **`46.3 ± 12.7%`** `[56/51/32]` |
| **SPWM-LIF Trained ($\gamma=0.00$)** | `0.1331 ± 0.0286` \| `2.44 ± 0.81` | `0.0675 ± 0.0181` \| `1.42 ± 0.50` | `0.125 ± 0.001` | `0.64 → 0.80` (`+25.8%`) | `58.0 ± 24.5%` `[82/59/33]` | `55.3 ± 23.5%` `[74/63/29]` | `41.7 ± 18.1%` `[55/49/21]` |
| **ANN-Rate** | `0.0684 ± 0.0034` \| `1.42 ± 0.20` | `0.0481 ± 0.0037` \| `0.88 ± 0.08` | `0.496 ± 0.003` | `0.24 → 0.20` (`−16.1%`) | `46.3 ± 23.1%` `[68/49/22]` | `48.7 ± 17.0%` `[66/48/32]` | `30.7 ± 20.6%` `[50/33/9]` |

* **Paired Multi-Step 1% Noise Drift (`N = 300`, two-sided Wilcoxon `p_W`):**
  * **ALIF vs. Trained LIF (Filter OFF):** Joint drift **`−0.0119 rad`** `[-0.0152, -0.0087]` (`p_W = 2.68e-13`), EE drift **`−0.161 cm`** `[-0.246, -0.076]` (`p_W = 2.65e-04`).
  * **ALIF vs. Trained LIF (Filter ON):** Joint drift **`−0.0069 rad`** `[-0.0102, -0.0038]` (`p_W = 1.44e-04`), EE drift **`−0.187 cm`** `[-0.283, -0.100]` (`p_W = 1.42e-02`).
  * **ALIF vs. ANN-Rate:** Filter OFF `+0.0528 rad` (`p_W = 3.64e-50`) / `+0.856 cm` (`p_W = 1.03e-46`); Filter ON `+0.0125 rad` (`p_W = 4.24e-20`) / `+0.346 cm` (`p_W = 4.60e-29`). `ANN-Rate`'s leaky integrator (`(1 - β) g I_t`) yields lower open-loop sensory-filter noise gain than both spiking cores, yet `SPWM-ALIF` achieves higher closed-loop PIL success across all three regimes (below) due to superior active-perception and phase-space rollout stability.
* **Paired Closed-Loop PIL — ALIF vs. Trained LIF (`N = 300`):** Nominal `+5.0 pp` (`p_McN = 0.167`), **1.0% Noise `+9.0 pp` (`p_McN = 0.00796`, Min EE `−0.076 cm`, `p_W = 0.00745`, Final Rot `−0.0058 rad`, `p_W = 0.0185`)**, 4.80 kg OOD `+4.7 pp` (`p_McN = 0.141`, **Min EE `−0.061 cm`, `p_W = 0.00600`**).
* **Paired Closed-Loop PIL — ALIF vs. ANN-Rate (`N = 300`):** Nominal **`+16.7 pp`** (`p_McN = 2.02e-06`, Term EE `−0.936 cm`, `p_W = 2.59e-19`), 1.0% Noise **`+15.7 pp`** (`p_McN = 9.45e-06`, Term EE `−1.021 cm`, `p_W = 1.67e-19`), 4.80 kg OOD **`+15.7 pp`** (`p_McN = 1.15e-05`, Term EE `−0.828 cm`, `p_W = 1.96e-13`).

---

## 9. Full-Horizon 100-Step (`[5, 104]`, `5.0 s`) Articulated Visual-Gating Diagnostic (`N = 300`, Live Unity PIL) — `[STALE for CW → SA Models]`

Ground-truth post-contact motion on `Test [3600, 3699]`: median `t_c = 42` (`[20, 64]`), post-contact span `62` steps (`[40, 84]`), EE path `25.31 cm` (`16.41 cm` after `t_c + 10`), cumulative $\mathrm{SO}(3)$ excursion `2.64 rad` (`2.31 rad ≈ 132°` after `t_c + 10`).

| Regime & Mode (`[5, 104]`, `N=300`) | Succ @ `104` (%) | Latch @ `t_c` (%) | EE @ `t_c+10` (cm) | EE @ `104` (cm) | Mean Post EE (cm) | Final Rot @ `104` (rad) | Mean Post Rot (rad) | $\phi_1$ Triggered | Mean $w_t$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** — `open_loop` ($w_t = 0$) | `0.7 ± 0.6` | `78.7` | `2.51` | `22.50` | `8.12` | `0.8165` | `0.2296` | `0.0%` | `0.000` |
| **Nominal** — `TR 14-step` (`[t_c-7, t_c+6]`) | `0.0 ± 0.0` | `79.3` | `2.63` | `20.39` | `7.08` | `0.7533` | `0.1991` | `99.95%` | `0.0689` |
| **Nominal — `TR all-100-step` ($\phi_t \equiv 1$)** | `0.0 ± 0.0` | **`87.0`** | **`2.47`** | **`7.69`** | **`3.70`** | **`0.4308`** | **`0.1109`** | `99.26%` | `0.0709` |
| **4.80 kg OOD** — `open_loop` ($w_t = 0$) | `0.3 ± 0.6` | `80.0` | `2.58` | `22.52` | `8.28` | `0.8160` | `0.2343` | `0.0%` | `0.000` |
| **4.80 kg OOD** — `TR 14-step` (`[t_c-7, t_c+6]`) | `0.3 ± 0.6` | `78.3` | `2.84` | `20.10` | `7.18` | `0.7492` | `0.2060` | `99.95%` | `0.0690` |
| **4.80 kg OOD — `TR all-100-step` ($\phi_t \equiv 1$)** | `0.0 ± 0.0` | **`86.0`** | **`2.61`** | **`7.56`** | **`3.88`** | **`0.4233`** | **`0.1174`** | `99.25%` | `0.0710` |

* **Nominal Paired `TR all-100-step`:** vs. `open_loop`: `Δ EE@104 = −14.80 cm` (`[-16.05, -13.53]`, `p_W = 1.18e-49`), `Δ Mean Post EE = −4.42 cm` (`p_W = 3.37e-49`), `Δ Final Rot = −0.386 rad` (`p_W = 2.37e-48`); vs. `TR 14-step`: `Δ EE@104 = −12.69 cm` (`[-13.92, -11.51]`, `p_W = 3.41e-49`), `Δ Mean Post EE = −3.38 cm` (`p_W = 8.25e-49`), `Δ Final Rot = −0.323 rad` (`p_W = 6.84e-46`).
* **4.80 kg OOD Paired `TR all-100-step`:** vs. `open_loop`: `Δ EE@104 = −14.96 cm` (`[-16.19, -13.74]`, `p_W = 1.22e-49`), `Δ Mean Post EE = −4.41 cm` (`p_W = 1.36e-49`), `Δ Final Rot = −0.393 rad` (`p_W = 2.19e-48`); vs. `TR 14-step`: `Δ EE@104 = −12.54 cm` (`[-13.80, -11.36]`, `p_W = 3.27e-49`), `Δ Mean Post EE = −3.30 cm` (`p_W = 8.17e-49`), `Δ Final Rot = −0.326 rad` (`p_W = 3.98e-45`).

### Suite 5 (`[5, 104]`, `N = 300`): `Deep GRU (50ep Eq. S)` vs. `SPWM (Uniform SA)`

| Regime & Mode (`[5, 104]`, `N=300`) | `SPWM` Succ@104 (%) | `Deep GRU (Eq. S)` Succ@104 (%) `[42/101/2024]` | `Deep GRU` Latch (`%`) | `SPWM` vs `GRU` `EE@104` (cm) | `SPWM` vs `GRU` `PostEE` (cm) | `SPWM` vs `GRU` `Rot@104` (rad) | Paired McNemar (`SPWM − GRU`, `p_McN`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** — `open_loop` | `0.7 ± 0.6` | **`30.0 ± 20.0`** `[10/30/50]` | `86.7` | `22.50` vs. **`2.30`** | `8.12` vs. **`2.03`** | `0.8165` vs. **`0.0560`** | **`−29.3 pp`** (`1.47e-25`) |
| **Nominal** — `trust_region` | `0.0 ± 0.0` | **`27.3 ± 23.2`** `[6/24/52]` | `84.7` | `20.39` vs. **`2.30`** | `7.08` vs. **`2.06`** | `0.7533` vs. **`0.0559`** | **`−27.3 pp`** (`4.14e-25`) |
| **Nominal** — `ungated` | `0.0 ± 0.0` | **`13.0 ± 13.7`** `[10/1/28]` | `36.0` | `17.36` vs. **`3.52`** | `8.24` vs. **`3.52`** | `0.7095` vs. **`0.0952`** | **`−13.0 pp`** (`3.64e-12`) |
| **4.80 kg** — `open_loop` | `0.3 ± 0.6` | **`12.0 ± 10.5`** `[1/13/22]` | `83.3` | `22.52` vs. **`2.60`** | `8.28` vs. **`2.41`** | `0.8160` vs. **`0.0715`** | **`−11.7 pp`** (`5.82e-11`) |
| **4.80 kg** — `trust_region` | `0.3 ± 0.6` | **`10.3 ± 10.0`** `[0/11/20]` | `82.7` | `20.10` vs. **`2.51`** | `7.18` vs. **`2.39`** | `0.7492` vs. **`0.0682`** | **`−10.0 pp`** (`1.86e-09`) |
| **4.80 kg** — `ungated` | `0.0 ± 0.0` | **`4.7 ± 5.5`** `[2/1/11]` | `32.3` | `17.43` vs. **`3.60`** | `8.45` vs. **`3.90`** | `0.7113` vs. **`0.0993`** | **`−4.7 pp`** (`1.22e-04`) |

### `t = 104` Error Distribution & Relaxed-Threshold Breakdown (`N = 300`, Nominal & `4.80 kg`)

| Regime & Mode (`[5, 104]`, `N=300`) | EE @ `104` `p25 / p50 / p75` (cm) | Rot @ `104` `p25 / p50 / p75` (rad) | EE `< 3 / < 5 / < 10 cm` (%) | Rot `< 0.05 / < 0.15 / < 0.30 rad` (%) | Joint (`EE<5 & Rot<0.15` \| `EE<10 & Rot<0.30`) (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nominal** — `open_loop` ($w_t = 0$) | `12.06 / 19.38 / 32.45` | `0.5408 / 0.7611 / 0.9503` | `6.7 / 9.3 / 19.3` | `0.7 / 3.7 / 10.0` | `3.7` \| `10.0` |
| **Nominal** — `TR 14-step` | `9.12 / 17.18 / 31.35` | `0.4147 / 0.7127 / 0.9151` | `6.3 / 11.7 / 27.0` | `0.0 / 4.7 / 14.7` | `4.7` \| `14.3` |
| **Nominal — `TR all-100-step` ($\phi_t \equiv 1$)** | **`3.55 / 5.37 / 9.11`** | **`0.2767 / 0.3832 / 0.5182`** | **`16.7 / 45.0 / 77.3`** | `0.0 / 0.3 / 28.3` | `0.3` \| **`28.3`** |
| **4.80 kg** — `open_loop` ($w_t = 0$) | `12.04 / 19.70 / 33.30` | `0.5488 / 0.7808 / 0.9425` | `6.7 / 10.3 / 18.0` | `0.3 / 4.3 / 11.0` | `4.3` \| `10.3` |
| **4.80 kg** — `TR 14-step` | `9.39 / 16.24 / 31.12` | `0.4299 / 0.7020 / 0.9543` | `7.0 / 13.7 / 27.3` | `0.3 / 5.7 / 15.3` | `5.7` \| `15.0` |
| **4.80 kg — `TR all-100-step` ($\phi_t \equiv 1$)** | **`3.42 / 5.38 / 9.01`** | **`0.2808 / 0.3798 / 0.4988`** | **`18.7 / 45.3 / 77.3`** | `0.0 / 1.0 / 29.0` | `1.0` \| **`29.0`** |

### Representative Nominal Episode Checkpoints (Seed `42`)

| `traj_id` (`t_c`) | Mode | `@ t_c` (cm) | `@ t_c+10` (cm \| rad) | `@ t_c+25` (cm) | `@ t_c+40` (cm) | `@ 104` (cm \| rad) | Latch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `3600` (`55`) | `open_loop` | `1.42` | `2.80` \| `0.0482` | `4.51` | `19.17` | `18.61` \| `0.8046` | `True` |
| `3600` (`55`) | `tr_all100` | `0.65` | `3.23` \| `0.0462` | `2.26` | `6.12` | `4.97` \| `0.4127` | `True` |
| `3608` (`39`) | `open_loop` | `1.76` | `0.91` \| `0.0385` | `3.01` | `5.40` | `37.97` \| `0.8693` | `True` |
| `3608` (`39`) | `tr_all100` | `0.69` | `1.69` \| `0.0571` | `2.54` | `5.34` | `15.15` \| `0.4418` | `True` |
| `3610` (`46`) | `open_loop` | `0.81` | `2.08` \| `0.0530` | `3.26` | `13.40` | `19.31` \| `0.8662` | `True` |
| `3610` (`46`) | `tr_all100` | `0.53` | `2.74` \| `0.0453` | `4.26` | `4.62` | `6.83` \| `0.4186` | `True` |

---

## 10. Supplementary Video Provenance (`results/videos/spwm_ral_supplementary.mp4`) — `[STALE for CW → SA Segments]`

Rendered in live synchronous **Unity `6000.5.7f1` PhysX 4** by [scripts/video/compose_ral_video.py](../scripts/video/compose_ral_video.py) (`2026-11-28T16:22:23Z`, `3.79 MB`, QA contact sheet [qa_contact_sheet.png](../results/videos/qa_contact_sheet.png), full manifest [video_provenance.json](../results/videos/video_provenance.json), mirrored in `final_paper_ssot_n300.json["supplementary_video_provenance"]`) with universal coincidence filtering ON, Guardrail 2 deterministic seeding (`model_seed * 100000 + traj_id`), and `trust_region (w_max=0.10, τ=0.15 rad)`:

| Segment | Test Episode | Models & Seeds | Mode / `force_phi_all_steps` | Verified Live Unity PIL Outcome |
| :---: | :---: | :--- | :---: | :--- |
| **1** | `3607` (`3.34 kg` Sphere) | `SPWM`, `Deep GRU`, `ANN-Rate` (Seed `101`) | `TR` / `False` | `SPWM PASS (1.13 cm, 0.039 rad)` vs. `GRU FAIL (3.11 cm, 0.075 rad)` vs. `ANN FAIL (9.24 cm, 0.146 rad)` |
| **2** | `3652` (`3.97 kg` Sphere) | `SPWM` (Seed `42`) | `Un-Gated` vs. `TR` / `False` | `Un-Gated COLLAPSE (14.50 cm, 0.564 rad, no latch)` vs. `TR PASS (2.03 cm, 0.038 rad)` |
| **3A** | `3626` (`4.80 kg` override) | `SPWM`, `Deep GRU` (Seed `42`) | `TR` / `False` | `SPWM PASS (1.48 cm, 0.036 rad)` vs. `GRU FAIL (4.08 cm, 0.054 rad)` |
| **3B** | `3637` (`1.0%` Noise) | `SPWM` (Seed `42`) | `TR` / `False` | `SPWM PASS (0.82 cm, 0.036 rad)` (universal coincidence filter ON) |
| **4** | `3628` (`4.07 kg` Sphere) | `SPWM` (Seed `42`) | `TR` / `False` | `FAIL (2.37 cm, 0.077 rad)` — latched position OK, signature `SO(3)-only` failure |
| **5** | `3602` (`[5, 104]`, `5.0 s`) | `SPWM` (`s101`), `Deep GRU` (`s42`), `ANN-Rate` (`s42`) | `TR (φ_t=1)` / **`True`** | `SPWM 8.65 cm (0.51 rad)` \| `GRU 5.60 cm (0.10 rad)` \| `ANN 17.01 cm (0.37 rad)` |
