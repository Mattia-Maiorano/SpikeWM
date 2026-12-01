# `cw_sa_uniform_v0.16.1` — Standalone Analysis & Resolution Workspace

> **STATUS: REFUSED**
>
> The `v0.16.1` Unity-PIL batch-DAgger branch (`pil_dagger_v1`, `pil_dagger_v2`, `pil_dagger_v3`, and `deep_gru_eq_s_pil`) is **refused** and archived here (`results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/`).
>
> **Rationale:**
> - `pil_dagger_v3` (`w_pil = 0.40`, latched `u_applied`) did **not** solve 100-step `Succ@104` (`0.0%`, `EE@104 = 6.50 cm` vs. `6.91 cm` for `v0.16.0`).
> - Control chatter (`direction_flips`) increased across all suites (`86.4` vs. `72.0` on `100_all`, `33.3` vs. `30.5` on `31_nominal`).
> - Phantom velocity (`max |v_pred|/|v_phys| = 4.66×` vs. `3.86×`) and counterfactual cost inflation (`J_model / J_phys_direct = 4.59×` vs. `4.41×`) at `t_c + 12` were not reduced.
> - On-policy PIL-DAgger introduced prohibitive parity overhead across baselines (`deep_gru_eq_s_pil` gained `+12 pp` on 31-step nominal to `92.0%` while degrading `100_all` `EE@104` from `2.42 cm` to `4.10 cm` and `31-step 1.0% Noise` from `44.0%` to `40.0%`).
>
> **Active Working Baseline:** `uniform_v1` (`SPWM-v0.16.0`, `results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt`) is restored as the active working candidate (open for further investigation; `Test [3600, 3699]` remains untouched).

This directory is the **standalone `v0.16.1` development workspace** branched off the canonical `v0.16.0` baseline (`SPWM-v0.16.0`, `results/cw_sa_uniform_v0.16.0/`).

- **Purpose:** Diagnose and resolve the post-contact 100-step (`[5, 104]`) transport drift of `v1_spwm_sa` under continuous visual grounding (`force_phi_all_steps=True`, `w_max=0.10`, `r_trust=0.15`) before blending any validated improvement back into the canonical `spwm/` / `experiments/` codebase and docs.
- **Isolation rules:**
  - All evaluations and probes run strictly on **`Val [3200, 3249]`** (seed `42`); `Test [3600, 3699]` remains untouched.
  - Canonical `results/cw_sa_uniform_v0.16.0/` checkpoints, `spwm/`, and `docs/` stay clean until a `v0.16.1` resolution is validated.

---

## Baseline Reference (`v0.16.0`, `Val [3200, 3249]`, `N=50`, Seed `42`)

- **31-step nominal (`trust_region`):** `68.0%` (`EE = 1.53 cm`, `Rot = 0.0412 rad`)
- **31-step `1.0%` noise (Filter OFF, `trust_region`):** `68.0%` (`+24 pp` over `deep_gru_eq_s`)
- **100-step `100_all` (`force_phi_all_steps=True`):** `100%` latch, `EE@104 = 6.91 cm`, `Rot@104 = 0.1914 rad` (vs. `deep_gru_eq_s` `2.42 cm`, `0.0686 rad`)

---

## Diagnostic Findings So Far (`Val [3200..3204]`, `N=5`)

### 1. Full-Episode Latent Time-Trace (`t = 5..104`) & `t_c + 6` Oracle Reset
- **Script:** [probe_latent_trace_and_oracle_reset.py](probe_latent_trace_and_oracle_reset.py)
- **Data:** [latent_trace_and_oracle_reset.json](latent_trace_and_oracle_reset.json)
- **Findings:**
  1. **Where `2.64` is born:** `||z_q(t) - z_q_gt(t)||_2` starts at `0.23–0.24` (`t=5`) and ramps linearly during the **first 8 rollout steps (`t = 5..13`)** to `3.43–3.51` across all three modes (`open_loop`, `100_window`, `100_all`) — well before contact (`t_c = 22..55`) or `100_window` TR activation (`t_c - 7`).
  2. **Oracle Latent Reset at `t = t_c + 6` (blind `open_loop` from `t_c + 6` to `104`):**
     - `no_reset` (blind after `t_c+6`): `0%` (`0/5`), `EE@104 = 5.14 cm`, `Rot@104 = 0.2910 rad`
     - **`reset_zq_only`:** **`100%` (`5/5`), `EE@104 = 2.76 cm`, `Rot@104 = 0.0894 rad`, `MeanPost = 1.79 cm`**
     - `reset_zp_only`: `0%` (`0/5`), `EE@104 = 3.83 cm`, `Rot@104 = 0.2406 rad`
     - `reset_both`: `60%` (`3/5`), `EE@104 = 3.10 cm`, `Rot@104 = 0.0799 rad`
     - **Conclusion:** `z_q` manifold drift (not `z_p` alone) is the primary driver of post-contact transport failure.

### 2. Early-Rollout Decomposition (`t = 5..15`)
- **Script:** [probe_t5_15_decomposition.py](probe_t5_15_decomposition.py)
- **Data:** [t5_15_decomposition.json](t5_15_decomposition.json)
- **Findings:**
  1. **Intrinsic `m1` drift under clean `u_gt` (`zq_err_offline`):** ramps `0.366` (`t=5`) -> `1.623` (`t=8`) -> `1.94–2.08` (`t=11..15`), while `q_err_offline` stays `0.06–0.15 rad`.
  2. **MPPI trajectory divergence:** `||u_mppi - u_gt||_2` (`0.186` -> `0.528` at `t=10`) drives `||q_phys - q_gt||_2` from `0.000` (`t=5`) to `1.03 rad` (`t=14–15`), adding the remaining `~1.3–1.5` to `zq_err_live` (`3.529` at `t=13`).
  3. **Visual observer (`z_q_obs`):** tracks the live physical arm (`0.487` at `t=6` -> `3.154` at `t=15`), staying close to `zq_err_live`.

---

### 3. Burn-in vs. `m1` Initialization (`A/B/C`) & `deep_gru_eq_s` Early Swerve (`t = 5..15`)
- **Script:** [probe_burnin_and_deepgru_t5_15.py](probe_burnin_and_deepgru_t5_15.py)
- **Data:** [burnin_and_deepgru_t5_15.json](burnin_and_deepgru_t5_15.json)
- **Findings:**
  1. **Check 1 (`v0.16.0` offline `u_gt` rollouts `A` vs `B` vs `C`, `t = 5..15`):**
     - **(A) from `run_episode`'s `z_5`:** `zq_err` ramps `0.251 -> 1.544 (t=8) -> 2.034 (t=13) -> 1.900 (t=15)`, `q_err = 0.0259 -> 0.1015 rad`.
     - **(B) from exact `z_gt(5)`:** `zq_err` STILL ramps `0.000 -> 0.653 (t=6) -> 1.125 (t=7) -> 1.519 (t=8) -> 2.067 (t=13) -> 1.963 (t=15)`, `q_err = 0.0189 -> 0.0956 rad`. Rules out a burn-in bug in `ground_initial_state`.
     - **(C) from `t_start = 2`:** `zq_err` is already `1.369` at `t=5` (`1.602..1.908` at `t=6..15`), though `q_err` is lower (`0.0233 -> 0.0650 rad`). Rules out a `t_start = 5` initialization mismatch.
     - **Conclusion:** Grounded `z_gt_seq` (stepped with `step_grounded` at every step) sits on a `~1.8–2.0` shifted `z_q` manifold relative to open-loop `m1`.
  2. **Check 2 (`deep_gru_eq_s` live `100_all` MPPI, `t = 5..15`):**
     - `||q_phys - q_gt||_2` ramps `0.0000 (t=5) -> 0.2449 (t=8) -> 0.4992 (t=10) -> 0.8974 (t=13) -> 1.0111 rad (t=15)` (`ee_err = 16.51 cm`, `u_diff = 0.1848 -> 0.8736`).
     - `deep_gru_eq_s` exhibits the **exact same `~1.01 rad` early swerve** away from `q_gt` because MPPI optimizes `target_grasp_mat` directly rather than following `u_gt`.

---

### 4. `ClosedLoopBuffer` DAgger Audit (Stop-Gate Triggered)
- **Files audited:** `spwm/training/contact_stabilization.py`, `experiments/training/train_baselines.py`, `spwm/evaluation/mppi_scorer.py`, `experiments/training/train.py`, `spwm/training/replay_buffer.py`.
- **Findings (training halted per Step 1 stop-gate):**
  1. **No Unity PhysX & invalid off-trajectory targets (`z_gt_next`):** Both `collect_baseline_dagger_trajectories` (`experiments/training/train_baselines.py:362–448`, line `435`) and `MPPIStructuralScorer.evaluate_trajectory` default path (`spwm/evaluation/mppi_scorer.py:228, 411–427`, line `420`) execute **purely in-model** (no Unity PhysX) and record `z_gt_next` (dataset ground truth) as `targets` / `z_dagger_target`. During a `~1.0 rad` MPPI detour in `t = 5..15`, this supervises the predictor toward the wrong state (`z_gt` / `q_gt` instead of the actual physical state reached by `u_exec`).
  2. **Unused config fields in `contact_stabilization.py`:** `enable_dagger_cl`, `dagger_start_epoch`, `dagger_frequency`, and `dagger_horizon` are defined on `ContactStabilizationConfig` (`spwm/training/contact_stabilization.py:71–74`), but are not read or wired anywhere in `C6b` (zero `ClosedLoopBuffer` usage).
  3. **Val-split leakage in existing DAgger collection:** Both `experiments/training/train_baselines.py:516` (`build_stratified_val_batches(val_loader.dataset, ...)`) and `experiments/training/train.py:460–461` (`MPPIStructuralScorer.from_dataset(val_dataset=dataloaders["val"].dataset, ...)`) collect DAgger rollouts from `Val` rather than `Train [0, 3199]`.
  4. **Alternative non-Unity `physics_in_loop` path in `mppi_scorer.py`:** `evaluate_trajectory(..., physics_in_loop=True)` (`spwm/evaluation/mppi_scorer.py:280–298, 371–410`) uses a simplified Python `ArticulatedArmPhysicsStepper` + `EventCameraSimulator` (`OnlineEventCameraStream`) and records `z_dagger_target = z_obs` (line `408`), but is `False` by default and never enabled in `score()` (`line 579`).

---

### 5. 1-Round Batch Unity-PIL DAgger Pilot (`uniform_v1_pil_dagger`, Seed 42, `Train [0, 3199]` Only)
- **Scripts & Artifacts:**
  - Collector: [collect_train_pil_buffer.py](collect_train_pil_buffer.py) -> `train_pil_buffer_n128.pt` (`128/128` valid stratified `Train [0, 3199]` rollouts, direct `u_exec` actuation bypassing `4.0× m1+PD`, `q5_err = 0.000000 rad`, `t5_15_q_diff_mean = 0.646 rad`, `max = 2.185 rad`, `latch_rate = 0.0%`).
  - Trainer: [train_spwm_pil_dagger.py](train_spwm_pil_dagger.py) -> `uniform_v1_pil_dagger_seed42/checkpoint_phase_4.pt` (`C6b` 50 ep + `F4b` 30 ep, `Phase 0` frozen, `w_pil = 0.25` kinematic-only `L_ck`).
  - Official `Val [3200, 3249]` (`N=50`) suites: `eval_spwm_pil_dagger/{100_all,100_window,31_nominal,31_noise1pct_filter_off}/mppi_benchmark_metrics.json`.
  - 5-trajectory physics probe: [probe_pil_dagger_results.json](probe_pil_dagger_results.json).
- **Key Findings (`Val [3200, 3249]`, `N=50`, Seed 42):**
  - **100-step `100_all` (`force_phi_all_steps=True`):** `EE@104` dropped from **`6.91 cm` -> `2.25 cm`** (med `2.15 cm`; latched `2.37 cm`), `Rot@104` dropped **`0.1914` -> `0.0632 rad`**, `Succ@104` jumped **`0.0%` -> `28.0%`**, `Latch = 90.0%` — **beating `deep_gru_eq_s` (`2.42 cm`, `0.0686 rad`, `4.0%`, `86.0%` latch)** on every accuracy metric!
  - **5-traj probe (`Val [3200..3204]`):** `mean_ee_104` dropped `5.67 -> 1.91 cm`, `||z_q - z_q_gt||_2` dropped (`2.645 -> 1.973` at `t_c+12`), and counterfactual ratio `J_model / J_phys_direct` improved (`4.41× -> 3.85×`).
  - **31-step regression (GO gate FAILED):** `31_nominal` dropped **`68.0%` -> `44.0%`** (gate `>= 66.0%`), `31_noise1pct_filter_off` dropped **`68.0%` -> `54.0%`** (gate `>= 64.0%`), and `100_window` latch dropped `96.0% -> 56.0%`. Cause: `w_pil * loss_pil` (`0.25 × 14.38 = 3.60`) dominated Stream A + B (`1.86`) by ~2:1 while the direct-`u_exec` buffer had `0.0%` latched payloads.
  - **Verdict:** **NO-GO** for scaling `w_pil = 0.25` to 3 seeds; stopped before retraining `DeepGRU`. Recommend retaining `uniform_v1` (`v0.16.0`) as the frozen 3-seed recipe (or testing a much smaller `w_pil` / latched PIL buffer in a future `v0.16.1` iteration).

---

### 6. Latched `u_applied` Unity-PIL DAgger v2 (`uniform_v1_pil_dagger_v2`, `w_pil = 0.04`, Seed 42)
- **Artifacts:**
  - Buffer: `train_pil_buffer_latched_n128.pt` (`128/128` valid stratified `Train [0, 3199]` rollouts using the real `4.0×` PD loop, storing executed `u_applied = clip(q_cmd / 3.14, -1, 1)`, **`latch_rate = 96.09%`**, `q5_err = 0.000000`, `t5_15_q_diff_mean = 0.549 rad`, `max = 1.400 rad`).
  - Checkpoint: `uniform_v1_pil_dagger_v2_seed42/checkpoint_phase_4.pt` (`C6b` best `0.09031` @ ep 20, `F4b` best `0.08974` @ ep 15).
  - Official `Val [3200, 3249]` (`N=50`) suites: `eval_spwm_pil_dagger_v2/{100_all,100_window,31_nominal,31_noise1pct_filter_off}/mppi_benchmark_metrics.json`.
  - 5-trajectory probe: [probe_pil_dagger_v2_results.json](probe_pil_dagger_v2_results.json).
- **Results (`Val [3200, 3249]`, `N=50`, Seed 42):**
  - **`31_nominal`:** **`82.0%`** (+14.0 pp over `v0.16.0`'s `68.0%`, beating `deep_gru_eq_s`'s `80.0%`; `TermErr = 1.39 cm`, `Rot = 0.0373 rad`) — **PASS (`>= 68%`)**.
  - **`31_noise1pct_filter_off`:** **`76.0%`** (+8.0 pp over `v0.16.0`'s `68.0%`, +32.0 pp over `deep_gru_eq_s`'s `44.0%`; `TermErr = 1.74 cm`, `Rot = 0.0429 rad`) — **PASS (`>= 66%`)**.
  - **`100_all`:** `Latch = 98.0%`, `Succ@104 = 0.0%`, `EE@104 = 6.76 cm` (med `6.59 cm`), `Rot@104 = 0.2348 rad` — **FAIL (`<= 3.0 cm`)**.
  - **5-traj probe:** `mean_ee_104 = 5.47 cm`, `zq_err@t_c+12 = 2.433`, `J_model / J_phys_direct = 111.5 / 19.9 = 5.60×`.
- **Root cause of why `100_all` barely moved:** Because `train_pil_buffer_latched_n128.pt` uses physically consistent `u_applied` + latched trajectories, raw `loss_pil` dropped `10×` from `14.38` down to `1.27`. Thus `w_pil = 0.04` contributed only **`0.04 × 1.27 = 0.051`** (`~2.7%` of Stream A + B, instead of the intended `20–30%` = `0.4–0.6`). To hit the true `20–30%` regularizer band on the latched buffer, `w_pil ≈ 0.35–0.45` is needed.
- **Verdict:** Stopped before `DeepGRU` parity because `100_all` (`6.76 cm`) did not pass `<= 3.0 cm`.

---

### 7. Latched `u_applied` Unity-PIL DAgger v3 (`uniform_v1_pil_dagger_v3`, `w_pil = 0.40`, Seed 42)
- **Artifacts:**
  - Checkpoint: `uniform_v1_pil_dagger_v3_seed42/checkpoint_phase_4.pt` (`C6b` best `0.09150` @ ep 50, `F4b` best `0.08864` @ ep 15, `PIL` loss `1.31 -> 0.73`, effective `w_pil × PIL ≈ 0.34`, ~24% of Stream A + B).
  - Official `Val [3200, 3249]` (`N=50`) suites: `eval_spwm_pil_dagger_v3/{100_all,100_window,31_nominal,31_noise1pct_filter_off}/mppi_benchmark_metrics.json`.
  - 5-trajectory probe: [probe_pil_dagger_v3_results.json](probe_pil_dagger_v3_results.json).
- **Results (`Val [3200, 3249]`, `N=50`, Seed 42):**
  - **`31_nominal`:** **`78.0%`** (`Latch = 100.0%`, `TermErr = 1.24 cm`, `Rot = 0.0342 rad`) — **PASS (`>= 68%`)**.
  - **`31_noise1pct_filter_off`:** **`80.0%`** (`Latch = 98.0%`, `TermErr = 1.55 cm`, `Rot = 0.0399 rad`, **`+36.0 pp` over `deep_gru_eq_s`**) — **PASS (`>= 66%`)**.
  - **`100_all`:** `Latch = 100.0%`, `Succ@104 = 0.0%`, `EE@104 = 6.50 cm` (med `6.02 cm`), `Rot@104 = 0.1422 rad` — **FAIL (`<= 3.0 cm`)**.
  - **5-traj probe:** `mean_ee_104 = 5.95 cm`, `zq_err@t_c+12 = 2.400`, `J_model / J_phys_direct = 93.0 / 20.2 = 4.59×`.
- **Key diagnostic takeaway across `v1`/`v2`/`v3`:**
  - Supervising `(z_t, u_applied = u_pd) -> (q_phys, v_phys)` keeps `u_pd` on the exact `ActionConditionedController.cs` motor-target manifold, dramatically boosting 31-step nominal (`68% -> 78–82%`) and 31-step `1.0%` Filter-OFF noise (`68% -> 76–80%`), but does **not** fix `100_all` (`6.50–6.76 cm`).
  - Only `pil_dagger_v1` (supervising `(z_t, u_exec) -> (q_phys_direct, v_phys_direct)` without the `4.0×` PD distortion in the action target) eliminated `100_all` drift (`6.91 -> 2.25 cm`, `Succ@104 = 28.0%`), at the cost of 31-step regression because `w_pil = 0.25` was 200% of Stream A + B and trajectories were unlatched.
  - Stopped before `DeepGRU` parity because `100_all` did not pass `<= 3.0 cm`.

---

### 8. `DeepGRU` Parity Check on `train_pil_buffer_latched_n128.pt` (`deep_gru_eq_s_pil_dagger`, `w_pil = 0.40`, Seed 42)
- **Artifacts:**
  - Trainer: [train_deepgru_pil_dagger.py](train_deepgru_pil_dagger.py) -> `deep_gru_eq_s_pil_dagger_seed42/model_best_s.pt` (`25` epochs, `w_pil = 0.40`, `best_s_score = 0.08873` @ ep 25, zero `Val` DAgger leakage).
  - Official `Val [3200, 3249]` (`N=50`) suites: `eval_deepgru_pil_dagger_v3/{100_all,100_window,31_nominal,31_noise1pct_filter_off}/mppi_benchmark_metrics.json`.
- **Results (`Val [3200, 3249]`, `N=50`, Seed 42):**
  - `31_nominal`: **`92.0%`** (`+12.0 pp` over `deep_gru_eq_s` `80.0%`; `Latch = 100.0%`, `TermErr = 1.65 cm`, `Rot = 0.0343 rad`).
  - `31_noise1pct_filter_off`: **`40.0%`** (`-4.0 pp` vs. `44.0%`; `Latch = 52.0%`, `TermErr = 3.98 cm`, `Rot = 0.1189 rad` — **`-40.0 pp` behind `SPWM pil_dagger_v3`'s `80.0%`**).
  - `100_all`: `Latch = 96.0%`, `Succ@104 = 12.0%`, `EE@104 = 4.10 cm` (med `3.87 cm`, vs. `2.42 cm` baseline), `Rot@104 = 0.0528 rad`, `Flips = 119.3`.
  - `100_window`: `Latch = 100.0%`, `Succ@104 = 6.0%`, `EE@104 = 4.56 cm` (med `4.26 cm`), `Rot@104 = 0.0473 rad`, `Flips = 120.4`.

---

## Directory Contents
- `README.md` — This living log of the `v0.16.1` investigation and candidate resolutions.
- `probe_latent_trace_and_oracle_reset.py` / `latent_trace_and_oracle_reset.json`
- `probe_t5_15_decomposition.py` / `t5_15_decomposition.json`
- `probe_burnin_and_deepgru_t5_15.py` / `burnin_and_deepgru_t5_15.json`
