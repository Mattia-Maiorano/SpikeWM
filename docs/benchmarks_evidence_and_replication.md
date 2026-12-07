# 03 — Verified Benchmarks, Evidence & Replication (`SpikeWM v1.0.0` / `v0.16.2` Parity SSOT Mirror)

Every numerical value in this document mirrors [`results/final_paper_ssot_n300.json`](../results/final_paper_ssot_n300.json) and the published paper (all 3-seed standard deviations use sample std `ddof = 1`). All closed-loop benchmarks run in synchronous **Unity `6000.5.7f1` PhysX 4** with Guardrail 2 deterministic seeding (`model_seed * 100000 + traj_id`), `assert actions is not None` burn-in conditioning enforced, universal coincidence filtering ON (unless explicitly ablated), `final_rot_error_rad`, Train-only `ClosedLoopBuffer` split hygiene (`Train [0, 3199]`), and zero Unity PIL checkpoint screening.

> [!NOTE]
> **SSOT Status (`cw_sa_status = ACTIVE_V0_16_2_3SEED_PARITY_COMPLETE`):**
> All 3-seed (`42, 101, 2024`) held-out **`Test [3600, 3699]` (`N = 100`/seed, `N = 300` pooled)** benchmarks for **`SpikeWM-v0.16.2`** (`SpikeWM`, `SpikeWM-LIF`, `SpikeWM-Rate`/`ANN-Rate`, and Train-only-buffer `DeepGRU eq_s`) plus parity-clean non-`ClosedLoopBuffer` baselines (`ContinuousRSSM`, `Priv. Jac-IK + PD`, `Reactive BC`, `ContinuousConvLSTM`) are complete and active. Full per-seed metrics (all 7 metrics across all 5 suites), paired significance tests, and post-F4b diagnostics are serialized in [`results/final_paper_ssot_n300.json`](../results/final_paper_ssot_n300.json).

---

## 1. Table I — Nominal Closed-Loop Reaching, Latching & Lifting (`Test [3600, 3699]`, `N = 300` Pooled)

Executed via [`experiments/eval/benchmark_mppi_control.py`](../experiments/eval/benchmark_mppi_control.py) (`trust_region` visual gating `w_max = 0.10, τ = 0.15 rad`). Universal coincidence filter clean-frame false-activation rate across all `159,476` Nominal frames: **`0.097%`** (`154 / 159,476`).

| Model (Mode) | Task Success (%) `[42/101/2024]` | Latch (%) | Min EE (cm) | Term EE (cm) | Final Rot (rad) | Dir. Flips | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Priv. Jac-IK + PD (Oracle, 3.0×/1.0× native drives, `N = 100`)* | *99.0* | *100.0* | *0.12* | *0.20* | *0.0144* | *57.1* | *5.59* |
| Reactive BC (`N = 100`) | `8.0` | `50.0` | `1.48` | `4.99` | `0.1499` | `29.1` | `3.58` |
| Cont. RSSM (`pre_dagger_60ep`, `TR`) | `10.3 ± 2.1` `[12/8/11]` | `81.3` | `0.80` | `3.31` | `0.0747` | `63.9` | `31.72` |
| Cont. RSSM (`50ep Eq. S`, `TR`) | `6.3 ± 3.5` `[6/3/10]` | `79.3` | `0.82` | `3.27` | `0.0741` | `64.4` | `31.72` |
| ANN-Rate (`v0.16.2`, `TR`) | `59.3 ± 23.5` `[82/35/61]` | `92.0` | `0.62` | `2.02` | `0.0435` | `28.1` | `22.4` |
| SpikeWM-LIF (`v0.16.2`, $\gamma = 0.0$, `TR`) | `60.0 ± 16.6` `[72/67/41]` | `89.3` | `0.68` | `1.98` | `0.0485` | `30.9` | `23.1` |
| Deep GRU (`eq_s`, Train-only buffer, `TR`) | `72.0 ± 12.1` `[83/59/74]` | `92.7` | `0.61` | `1.69` | `0.0505` | `18.3` | `40.0` |
| **SpikeWM (`v0.16.2`, `TR` — Primary)** | **`74.0 ± 16.5`** `[84/83/55]` | **`94.3`** | **`0.53`** | **`1.38`** | **`0.0379`** | `32.4` | **`23.0`** |

*Per-seed variance note:* `SpikeWM` Seeds `42` and `101` converged cleanly at `F4b ep 20 / 15` (`84% / 83%` nominal, `85% / 82%` 1.0% noise, `76% / 75%` 4.80 kg OOD, `4.35 / 2.09 cm` `100_all`, `4.13 / 4.41 cm` `100_window`); Seed `2024` (`55%`) hit a benign `0.002` EMA `ep = 1` tie-break (`0.104` vs. `0.106` at `ep 15`).

### Paired Significance Tests vs. `SpikeWM (v0.16.2, TR)` on Nominal (`N = 300` Pooled)

Exact two-sided McNemar test on binary `Succ` / `Latch`; two-sided paired Wilcoxon signed-rank test + `10,000`-resample `95%` bootstrap CIs on `Min EE`, `Term EE`, and `Final Rot`:

| Comparison (`31_nominal`, `N = 300`) | `Δ Succ` (`p_McN`) | `Δ Latch` (`p_McN`) | `Δ Min EE` (cm) `[95% CI]` (`p_W`) | `Δ Term EE` (cm) `[95% CI]` (`p_W`) | `Δ Rot` (rad) `[95% CI]` (`p_W`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| vs. `Deep GRU (eq_s, Train-only)` | `+2.0 pp` (`0.6101`) | `+1.7 pp` (`0.5114`) | `-0.08 [-0.15, -0.02]` (`0.0165`) | `-0.31 [-0.52, -0.11]` (`0.3543`) | **`-0.0126 [-0.0199, -0.0064]` (`0.0217`)** |
| vs. `SpikeWM-LIF (v0.16.2)` | **`+14.0 pp` (`3.89e-05`)** | **`+5.0 pp` (`0.0237`)** | **`-0.14 [-0.21, -0.08]` (`6.59e-05`)** | **`-0.60 [-0.77, -0.43]` (`1.90e-12`)** | **`-0.0105 [-0.0155, -0.0058]` (`0.0022`)** |
| vs. `ANN-Rate (v0.16.2)` | **`+14.7 pp` (`6.29e-05`)** | `+2.3 pp` (`0.2962`) | **`-0.09 [-0.14, -0.04]` (`3.95e-05`)** | **`-0.64 [-0.81, -0.48]` (`6.35e-14`)** | `-0.0056 [-0.0099, -0.0015]` (`0.2262`) |
| vs. `Cont. RSSM (pre_dagger_60ep)` | **`+63.7 pp` (`1.27e-46`)** | **`+13.0 pp` (`3.75e-06`)** | **`-0.26 [-0.33, -0.19]` (`1.18e-15`)** | **`-1.93 [-2.16, -1.71]` (`7.83e-39`)** | **`-0.0368 [-0.0446, -0.0301]` (`8.84e-31`)** |
| vs. `Cont. RSSM (50ep Eq. S)` | **`+67.7 pp` (`4.97e-56`)** | **`+15.0 pp` (`3.74e-08`)** | **`-0.29 [-0.35, -0.22]` (`1.05e-17`)** | **`-1.88 [-2.11, -1.66]` (`1.96e-39`)** | **`-0.0362 [-0.0419, -0.0309]` (`8.11e-33`)** |

---

## 2. Table II — Multi-Horizon Open-Loop Rollout Fidelity (`Test [3600, 4000)`, `N = 400`, 3-Seed Mean ± Std)

Computed offline via [`scripts/eval/compute_v0162_table2_open_loop.py`](../scripts/eval/compute_v0162_table2_open_loop.py) (`t_start = 4`, universal coincidence filter ON). `SpikeWM (v0.16.2)` achieves the lowest `H = 100` velocity MSE (`0.00767`, `12.9×` lower than `Deep GRU`).

| Architecture (Seeds) | `H = 1` Pos MSE | `H = 10` Pos MSE | `H = 50` Pos MSE | `H = 100` Pos MSE | `H = 1` Vel MSE | `H = 10` Vel MSE | `H = 100` Vel MSE | Overall L2 (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SpikeWM (`v0.16.2`, `3`)** | `0.00014 ± 0.00010` | `0.00092 ± 0.00003` | `0.00306 ± 0.00050` | `0.00246 ± 0.00030` | `0.00087 ± 0.00091` | `0.01304 ± 0.00636` | **`0.00767 ± 0.00111`** | `0.10096 ± 0.00687` |
| SpikeWM-LIF (`v0.16.2`, `3`) | `0.00010 ± 0.00001` | `0.00110 ± 0.00022` | `0.00300 ± 0.00068` | `0.00218 ± 0.00065` | `0.00108 ± 0.00025` | `0.01093 ± 0.00165` | `0.00859 ± 0.00133` | `0.09940 ± 0.01000` |
| ANN-Rate (`v0.16.2`, `3`) | `0.00008 ± 0.00006` | `0.00086 ± 0.00020` | `0.00406 ± 0.00097` | `0.00319 ± 0.00070` | `0.00137 ± 0.00044` | `0.01179 ± 0.00266` | `0.01006 ± 0.00079` | `0.11700 ± 0.00566` |
| Deep GRU (`eq_s`, Train-only, `3`) | `0.00003 ± 0.00001` | `0.00082 ± 0.00021` | `0.00167 ± 0.00006` | `0.00538 ± 0.00054` | `0.00210 ± 0.00024` | `0.01470 ± 0.00262` | `0.09867 ± 0.01047` | `0.07768 ± 0.00100` |
| Cont. RSSM (`pre_dagger_60ep`, `3`) | `0.00001 ± 0.00001` | `0.00029 ± 0.00006` | `0.00166 ± 0.00002` | `0.00145 ± 0.00009` | `0.00033 ± 0.00017` | `0.01659 ± 0.00244` | `0.02101 ± 0.00044` | `0.06072 ± 0.00136` |
| Cont. RSSM (`50ep Eq. S`, `3`) | `0.00001 ± 0.00000` | `0.00016 ± 0.00004` | `0.00158 ± 0.00003` | `0.00153 ± 0.00018` | `0.00035 ± 0.00018` | `0.01659 ± 0.00392` | `0.02585 ± 0.00083` | **`0.05597 ± 0.00061`** |
| ConvLSTM (`1`) | `0.00002` | `0.00012` | `0.00150` | `0.00707` | `0.00147` | `0.00553` | `0.33696` | `0.06597` |

---

## 3. Table III — `v0.16.0 → v0.16.2` Component Ablation & `w_null` Sweep (`Val [3200, 3249]`, `N = 50`, Seed 42)

Isolates the causal contribution of self-referenced pre-F4b control-gain preservation (`Exp 1`) and $\text{Null}(D_q)$ gauge-invariance regularization $\mathcal{L}_{\text{null}}$ (`Exp 3`, `w_null ∈ {0.50, 0.75, 1.00, 2.00}`), plus full end-to-end verification (`50 ep C6b → 30 ep F4b` from untouched Phase 1):

| Variant (`Val [3200, 3249]`, `N = 50`) | `31_nom` Succ (`Term`, `Rot`, `Flips`) | `1.0% Noise FOFF` Succ (`Term`) | `4.80 kg OOD` Succ (`Term`) | `100_all` `EE@104` (`Rot`, `Flips`) | `100_window` `EE@104` (`Succ`, `Flips`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SpikeWM-v0.16.0` (`No Gain/Null` baseline) | `68.0%` (`1.53 cm`, `0.0412`, `30.5`) | `68.0%` (`1.91 cm`) | `60.0%` (`1.73 cm`) | `6.91 cm` (`0.1914`, `72.0`) | `6.50 cm` (`0.0%`, `67.5`) |
| `F4b ep5` (Early-stop baseline) | `70.0%` (`1.49 cm`, `0.0386`, `39.0`) | `62.0%` (`1.78 cm`) | `52.0%` (`1.52 cm`) | `4.29 cm` (`0.1570`, `88.0`) | `4.37 cm` (`10.0%`, `94.1`) |
| `Exp 1`: Gain Preservation only (`w_null = 0.00`) | `70.0%` (`1.49 cm`, `0.0420`, `39.3`) | `68.0%` (`1.88 cm`) | `60.0%` (`1.66 cm`) | `3.83 cm` (`0.1516`, `89.8`) | `4.56 cm` (`10.0%`, `91.9`) |
| `Exp 3`: Gain + $\mathcal{L}_{\text{null}}$ (`w_null = 0.50`) | `78.0%` (`1.23 cm`, `0.0391`, `32.3`) | `84.0%` (`1.44 cm`) | `70.0%` (`1.36 cm`) | `5.98 cm` (`0.1482`, `87.8`) | `6.43 cm` (`4.0%`, `75.3`) |
| `Exp 3`: Gain + $\mathcal{L}_{\text{null}}$ (`w_null = 0.75`) | `82.0%` (`1.25 cm`, `0.0367`, `33.4`) | `82.0%` (`1.43 cm`) | `66.0%` (`1.37 cm`) | `5.52 cm` (`0.1416`, `88.5`) | `5.48 cm` (`8.0%`, `79.7`) |
| `Exp 3`: Gain + $\mathcal{L}_{\text{null}}$ (`w_null = 1.00`) | `84.0%` (`1.18 cm`, `0.0389`, `32.7`) | `88.0%` (`1.43 cm`) | `72.0%` (`1.31 cm`) | `5.46 cm` (`0.1367`, `91.4`) | `5.44 cm` (`8.0%`, `78.1`) |
| **`Exp 3`: Gain + $\mathcal{L}_{\text{null}}$ (`w_null = 2.00`, Winner)** | **`86.0%`** (`1.15 cm`, `0.0381`, `33.5`) | `84.0%` (`1.45 cm`) | **`74.0%`** (`1.32 cm`) | **`4.89 cm`** (`0.1270`, `90.1`) | `4.45 cm` (`8.0%`, `81.8`) |
| **Canonical E2E `v0.16.2` (`50ep C6b → 30ep F4b`)** | **`84.0%`** (`1.27 cm`, `0.0335`, `33.8`) | `80.0%` (`1.59 cm`) | `66.0%` (`1.65 cm`) | **`4.64 cm`** (`0.1228`, `89.2`) | **`4.09 cm`** (`6.0%`, `82.8`) |

---

## 4. Table IV — Robustness & Zero-Shot OOD Stress Benchmarks (`Test [3600, 3699]`, `N = 300` Pooled)

Evaluated via [`experiments/eval/benchmark_mppi_control.py`](../experiments/eval/benchmark_mppi_control.py) and [`scripts/eval/eval_ood_480kg_parity.py`](../scripts/eval/eval_ood_480kg_parity.py) across seeds `42, 101, 2024` (`TR` visual gating). Under raw `1.0%` background event noise (coincidence filter OFF), `SpikeWM (v0.16.2)` leads `Deep GRU` by **`+44.0 pp`** (`p_McN = 2.90e-24`); under `4.80 kg` OOD payload mass, `SpikeWM (v0.16.2)` leads `Deep GRU` by **`+13.3 pp`** (`p_McN = 6.95e-04`).

| Architecture (`TR`, 3 Seeds) | `31_nominal` Succ (`Term`, `Rot`) | `1.0% Noise FOFF` Succ (`Latch`, `Term`, `Rot`) | `4.80 kg OOD` Succ (`Min`, `Term`, `Rot`) | Paired vs. `SpikeWM (v0.16.2)` (`Noise` \| `4.80 kg OOD`) |
| :--- | :---: | :---: | :---: | :---: |
| **SpikeWM (`v0.16.2`)** | **`74.0 ± 16.5%`** (`1.38 cm`, `0.0379`) | **`70.7 ± 22.3%`** (`91.0%`, `1.62 cm`, `0.0425`) | **`64.0 ± 19.9%`** (`0.51 cm`, `1.49 cm`, `0.0466`) | — |
| SpikeWM-LIF (`v0.16.2`) | `60.0 ± 16.6%` (`1.98 cm`, `0.0485`) | `56.3 ± 17.0%` (`89.0%`, `2.14 cm`, `0.0510`) | `44.3 ± 14.4%` (`0.76 cm`, `2.32 cm`, `0.0638`) | **`+14.3 pp` (`6.45e-05`)** \| **`+19.7 pp` (`9.74e-08`)** |
| ANN-Rate (`v0.16.2`) | `59.3 ± 23.5%` (`2.02 cm`, `0.0435`) | `53.3 ± 29.0%` (`87.0%`, `2.16 cm`, `0.0481`) | `44.3 ± 26.5%` (`0.62 cm`, `2.18 cm`, `0.0552`) | **`+17.3 pp` (`3.39e-06`)** \| **`+19.7 pp` (`3.96e-07`)** |
| Deep GRU (`eq_s`, Train-only) | `72.0 ± 12.1%` (`1.69 cm`, `0.0505`) | `26.7 ± 11.7%` (`58.0%`, `3.58 cm`, `0.0939`) | `50.7 ± 9.3%` (`0.73 cm`, `1.93 cm`, `0.0630`) | **`+44.0 pp` (`2.90e-24`)** \| **`+13.3 pp` (`6.95e-04`)** |

---

## 5. Table V — Full-Horizon 100-Step Articulated Transport (`[5, 104]`, `5.0 s`, `Test [3600, 3699]`, `N = 300` Pooled)

Ground-truth post-contact motion on `Test [3600, 3699]`: median `t_c = 42` (`[20, 64]`), post-contact span `62` steps (`[40, 84]`), EE path `25.31 cm` (`16.41 cm` after `t_c + 10`), cumulative $\mathrm{SO}(3)$ excursion `2.64 rad` (`2.31 rad ≈ 132°` after `t_c + 10`).

| Architecture (`TR`, 3 Seeds) | `100_all` `EE@104` (cm) | `100_all` `Succ` / `Latch` (%) | `100_all` `Rot` / `Flips` | `100_window` `EE@104` (cm) | `100_window` `Succ` / `Latch` (%) | `100_window` `Rot` / `Flips` | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SpikeWM (`v0.16.2`)** | `3.73 ± 1.44` | `8.3` / `78.7` | `0.1406` / `86.0` | `5.91 ± 2.84` | `6.0` / **`82.3`** | `0.2615` / `79.9` | **`22.8–22.9`** |
| SpikeWM-LIF (`v0.16.2`) | `4.43 ± 2.47` | `10.7` / `68.3` | `0.1601` / `69.3` | `10.23 ± 1.00` | `2.7` / `64.0` | `0.3856` / `58.6` | `22.8` |
| ANN-Rate (`v0.16.2`) | `8.51 ± 3.58` | `2.7` / `56.0` | `0.3147` / `91.7` | `10.85 ± 5.31` | `3.7` / `45.7` | `0.3658` / `76.1` | `22.4–23.1` |
| Deep GRU (`eq_s`, Train-only) | **`2.34 ± 0.35`** | **`20.0`** / **`83.7`** | **`0.0596`** / `97.6` | **`2.49 ± 0.28`** | **`22.3`** / `81.0` | **`0.0584`** / `97.2` | `39.7` |

*Paired 100-step significance (`N = 300`):* `SpikeWM (v0.16.2)` reduces `EE@104` by **`-4.78 cm`** vs. `ANN-Rate` on `100_all` (`p_W = 4.75e-44`) and **`-4.95 cm`** on `100_window` (`p_W = 6.84e-25`), and by **`-4.32 cm`** vs. `SpikeWM-LIF` on `100_window` (`p_W = 1.20e-21`, `Δ Latch = +18.3 pp`, `p_McN = 1.72e-08`). `Deep GRU` achieves lower `EE@104` (`-1.39 cm` `100_all`, `p_W = 8.44e-21`; `-3.42 cm` `100_window`, `p_W = 5.96e-31`) at `1.74×` latency (`39.7` vs. `22.9 ms`) and `+11.6–17.3` more direction flips.

---

## 6. Table VI — Strict Per-Layer Three-Regime 20 Hz Energy Accounting (Corrected `μW` Standby vs. `mW` Active)

Because Phase 0 (`encoder`, `dynamics`, `sensory_predictor`, `physical_decoder`) is 100% frozen (`max_phase0_diff == 0.0` across all `v0.16.2` seeds), `ALIF` firing rate (`12.15 ± 0.19%`) and all MAC/SOP counts are invariant. Loihi-2 `1.5 pJ/SOP` applies **exclusively** to binary presynaptic spike projection `fuse_spikes(s_t)` (`24,576 × r_spk` → **`2,986.2 ± 47.4` SOPs/step** = `4.48 nJ/step`); Orin GPU `0.9 pJ/MAC` applies to all continuous dense projections (`108,032` MACs/step = `97.23 nJ/step`, including `sensory_predictor`). Shared `EventEncoder` CNN = `882,688` MACs (`794.42 nJ/step` = **`15.89 μW`** at 20 Hz); because `98.88%` of active-episode steps exceed `activity_threshold = 0.001`, active-episode CNN power-gating is **not** claimed.

| Architecture | Params | Core Ops (`MACs` \| `SOPs`) | **1. Core-Only Idle Standby** (`nJ/step` \| `μW` @ 20 Hz \| Rel.) | **2. Full Un-Gated Standby** (`nJ/step` \| `μW` @ 20 Hz \| Rel.) | **3. Active 20 Hz MPPI E2E** (`mJ/step` \| `mW` @ 20 Hz \| Rel.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SpikeWM (Hybrid Core)** | `326,092` | `108,032` \| `2,986.2` | `101.71` \| `2.034 μW` \| **`1.00×`** | `896.13` \| `17.92 μW` \| **`1.00×`** | `1.149` \| `22.99 mW` \| **`1.00×`** |
| ANN-Rate | `326,092` | `132,608` \| `0` | `119.35` \| `2.387 μW` \| `1.17×` | `913.77` \| `18.28 μW` \| `1.02×` | `1.149` \| `22.99 mW` \| `1.00×` |
| Deep GRU | `338,868` | `319,256` \| `0` | `287.33` \| `5.747 μW` \| `2.83×` | `1081.75` \| `21.63 μW` \| `1.21×` | `2.218` \| `44.37 mW` \| `1.93×` |
| Cont. RSSM | `380,460` | `321,536` \| `0` | `289.38` \| `5.788 μW` \| `2.85×` | `1083.80` \| `21.68 μW` \| `1.21×` | `2.110` \| `42.21 mW` \| `1.84×` |
| ConvLSTM | `296,892` | `15,498,080` \| `0` | `13948.27` \| `278.965 μW` \| `137.14×` | `15009.96` \| `300.20 μW` \| `16.75×` | `117.840` \| `2356.79 mW` \| `102.53×` |

*(Regime 1 applies strictly to inter-episode static idle when the dense CNN is bypassed; Regime 3 includes `7,680` MPPI rollout steps/cycle + full pipeline.)*

---

## 7. True `N = 300` Failure-Mode Forensics (`SpikeWM v0.16.2`, `31_nominal`)

Evaluated strictly with `final_rot_error_rad` across the `78 / 300` failed Nominal episodes (`222 / 300 = 74.0%` passed; overlap permitted):
* **Final $\mathrm{SO}(3) \ge 0.05\text{ rad}$:** **`61 / 78`** (**`46 = 59.0%`** fail $\mathrm{SO}(3)$ *only*, passing position, latch, and velocity).
* **Settling Position $\ge 3.0\text{ cm}$:** `20 / 78`
* **No Latch @ $t_c$:** `17 / 78`
* **Terminal Velocity $\ge \tau_{\text{vel}}$:** `9 / 78`

---

## 8. Post-F4b Mechanistic Verification (`SpikeWM v0.16.2`, `t_c + 6`, `N = 16`, 3 Seeds)

Evaluated offline on `train_pil_buffer_latched_n128.pt` at `t_c + 6` (`N = 16`, serialized in [`results/final_paper_ssot_n300.json`](../results/final_paper_ssot_n300.json) `v0_16_2_parity_test_n300.spwm_post_f4b_diagnostics`):

| Metric (`t_c + 6`, `N = 16`) | Seed 42 | Seed 101 | Seed 2024 | **3-Seed Mean ± Std** |
| :--- | :---: | :---: | :---: | :---: |
| `‖∂q_pred(t+1)/∂u_t‖_F` (`on_manifold`, `z_gt`) | `0.0876` | `0.0950` | `0.0790` | **`0.0872 ± 0.0080`** |
| `‖∂q_pred(t+1)/∂u_t‖_F` (`pure_null`) | `0.1339` | `0.1283` | `0.0717` | **`0.1113 ± 0.0344`** |
| `‖∂q_pred(t+1)/∂u_t‖_F` (`off_manifold`, `z_live`) | `0.2592` | `0.3601` | `0.2747` | **`0.2980 ± 0.0544`** |
| `‖J_fp · Δz_q^null‖` (Null-Space Force Distortion) | `0.1880` | `0.1805` | `0.1554` | **`0.1746 ± 0.0170`** (`-66.7%` vs. `v0.16.0` `0.5241`) |
| `‖J_fp · Δz_q^vis‖` (Decoder-Visible Force Norm) | `0.1138` | `0.0816` | `0.1071` | **`0.1008 ± 0.0170`** |
| `Null / Vis` Force Ratio | `1.65×` | `2.21×` | `1.45×` | **`1.77 ± 0.39×`** |

---

## 9. Baseline Parity Audit & Split Hygiene Verification

- **Burn-In Action Conditioning (`assert actions is not None`):** Verified across every canonical evaluation runner (`benchmark_mppi_control.py`, `eval_ood_480kg_parity.py`, `run_phase3a_nominal_n300.py`, `run_equalized_baselines_pil.py`).
- **Train-Only `ClosedLoopBuffer` Split Hygiene:**
  - `SpikeWM`, `SpikeWM-LIF`, `ANN-Rate` (`v0.16.2`): Trained with `ContactStabilizationConfig.v0_16_2()` (`enable_dagger_cl = False`) and strict `Train [0, 3199]` buffer guard.
  - `Deep GRU (eq_s)`: Re-trained and re-evaluated in `v0.16.2` with `ClosedLoopBuffer` restricted to `Train [0, 3199]` (`max(trajectory_ids) < 3200`).
  - `ContinuousRSSM (pre_dagger_60ep & 50ep Eq. S)`: Verified `enable_dagger_ar1 = False` (zero `ClosedLoopBuffer` usage) and `actions` passed in evaluation — 100% parity-clean, retained without redundant re-evaluation.
  - `Priv. Jac-IK + PD`, `Reactive BC`, `ContinuousConvLSTM`: Zero `ClosedLoopBuffer` usage — 100% parity-clean.
