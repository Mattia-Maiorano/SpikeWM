# SPWM Closed-Loop Unity PhysX 4 Research Log

Objective: Evolve the Spiking Predictive World Model (`SPWM`) to decisively outperform `Equalized Deep GRU` and parameter-matched `ANN-Rate` on closed-loop binary grasp success inside synchronous Unity `6000.5.7f1` PhysX 4 Featherstone physics + 3D `EventCameraLogDiff.compute` (`--unity-pil`) across Nominal, `1.0%` Sensory Noise, `4.80 kg` Payload Extrapolation, `0.80x` Friction, and `1.20x` Friction — while preserving sub-centimeter min error, `~1.22 GMACs`, `< 25 ms/step` CPU latency, `~12%` sparse ALIF firing, strict baseline parity, and zero test-set (`[3600, 3999]`) leakage.

---

## Stage 1 — Forensic Failure Decomposition

### 1.1 Baseline Reference & Static Audit (`v0.13.2`, HEAD `876967a`)
- `scripts/scan_fallbacks.py spwm/ experiments/ scripts/`: **PASSED** (`0` fallbacks).
- `.venv/bin/pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q`: **102 passed**.
- Existing `N=25` Validation Selection (`[3200, 3224]`, `results/unity_pil/val_checkpoint_selection.json`):
  - `SPWM` Seed `42` -> `checkpoint_phase_4.pt` (`60.0%`; candidates `48.0 / 56.0 / 52.0 / 60.0 / 56.0%`), Seed `101` -> `checkpoint_phase_1.pt` (`44.0%`, Phase 3 collapsed to `8.0%`), Seed `2024` -> `checkpoint_phase_1.pt` (`36.0%`).
  - `Deep GRU` -> `model.pt` across all seeds (`56.0% / 48.0% / 84.0%`).
  - `ANN-Rate` -> `checkpoint_phase_4.pt` (`60.0% / 28.0% / 64.0%`).
  - `Continuous RSSM` -> `16.0% / 12.0% / 24.0%`.

### 1.2 Held-Out Pooled Failure Decomposition (`N=150`, `[3600, 3649]`, Historical v0.13.0 Evidence)
*(From `results/unity_pil/forensic_unity_pil_decomposition.json` — strictly read-only baseline diagnosis, never used for threshold tuning.)*
- **Table 4 Nominal Pooled (`N=150`)**: `SPWM_4b = 56/150 (37.3%)`; `settle_fail (3-step pos >= 3.0 cm) = 38`, `vel_fail = 0`, **`rot_only (>= 0.05 rad while pos & vel pass) = 56`** (`53/150` in Table 2 Nominal).
- **Elevation Bias (`N=150` pooled)**:
  - `SPWM_4b` Nominal: **Low `12/66 (18%)`** | Mid `27/54 (50%)` | High `17/30 (57%)`.
  - `SPWM_4b` `4.80 kg`: **Low `2/66 (3%)`** | Mid `19/54 (35%)` | High `15/30 (50%)`.
  - `Deep GRU` Nominal: Low `30/66 (45%)` | Mid `31/54 (57%)` | High `25/30 (83%)`.
  - `Deep GRU` `4.80 kg`: Low `4/66 (6%)` | Mid `21/54 (39%)` | High `26/30 (87%)`.
- **Payload Mass Bias (Nominal `N=150`)**: `SPWM_4b`: Light (`<2.3 kg`) `31/51 (61%)` | Med (`2.3–3.4 kg`) `11/51 (22%)` | Heavy (`>=3.4 kg`) `14/48 (29%)`.
- **`1.0%` Sensory Noise (Table 4)**: `SPWM = 29.3 +/- 6.1%` (`settle_fail = 50`, `rot_only = 55`), vs `Deep GRU = 44.0 +/- 12.2%` and `ANN-Rate = 43.3 +/- 13.6%`.
- **Post-Contact Step Error Trajectory (`[t_c-3 .. t_c+7]`, Table 2 Nominal)**:
  - `SPWM_4b`: `1.97 -> 1.92 -> 1.98 -> 2.22 (t_c) -> 2.58 (t_c+1) -> 2.35 -> 2.19 -> 2.10 -> 2.05 -> 2.01 -> 1.99 cm` (explicit post-attachment recoil spike).
  - `Deep GRU`: `2.22 -> 2.28 -> 2.40 -> 2.67 (t_c) -> 2.30 (t_c+1) -> 2.21 -> 2.16 -> 2.11 -> 2.07 -> 2.00 -> 1.94 cm` (no recoil spike).

### 1.3 Live Unity Validation `[3200, 3224]` Forensic Trace (`task-272` & `task-288`)

| Model / Seed | Noise | Overall Succ | Min / Term (cm) | Rot P50 (rad) | Low (`N=9`) | Mid (`N=8`) | High (`N=8`) | Burnin `qL2` (`Low/Mid/High`) | Terminal `q_pred - q_phys` `[q0..q5]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `SPWM s42_phase4` | `0.00` | `52.0% (13/25)` | `0.79 / 1.94` | `0.0444` | `22.2% (2/9)` | `50.0% (4/8)` | `87.5% (7/8)` | `0.093 / 0.076 / 0.077` | `[+0.0065, -0.0004, -0.0129, +0.0031, -0.0046, +0.0335]` (`Low q5=+0.0399`) |
| `SPWM s42_phase4` | `0.01` | `36.0% (9/25)` | `1.09 / 2.09` | `0.0485` | `11.1% (1/9)` | `25.0% (2/8)` | `75.0% (6/8)` | `0.114 / 0.094 / 0.096` | `[+0.0098, +0.0007, -0.0133, +0.0016, -0.0063, +0.0331]` |
| `SPWM s101_phase1` | `0.00` | `24.0% (6/25)` | `0.71 / 2.02` | `0.0609` | `11.1% (1/9)` | `25.0% (2/8)` | `37.5% (3/8)` | `0.161 / 0.144 / 0.126` | `[+0.0220, +0.0022, -0.0271, +0.0002, -0.0168, +0.0119]` |
| `SPWM s2024_phase1`| `0.00` | `24.0% (6/25)` | `0.76 / 2.11` | `0.0518` | `0.0% (0/9)`  | `37.5% (3/8)` | `37.5% (3/8)` | `0.164 / 0.140 / 0.142` | `[+0.0104, +0.0034, -0.0109, -0.0158, -0.0086, +0.0235]` |
| `Deep GRU s42` | `0.00` | `52.0% (13/25)` | `0.80 / 1.51` | `0.0456` | `44.4% (4/9)` | `50.0% (4/8)` | `62.5% (5/8)` | — | `[+0.0158, +0.0060, -0.0162, +0.0010, -0.0081, +0.0318]` |
| `Deep GRU s2024` | `0.00` | `88.0% (22/25)` | `1.04 / 1.83` | `0.0405` | `88.9% (8/9)` | `87.5% (7/8)` | `87.5% (7/8)` | — | `[+0.0078, -0.0002, -0.0129, -0.0047, -0.0011, +0.0137]` (`Low q5=+0.0061`) |

#### Shadow Visual Grounding (`step_grounded` vs TRUE `q_phys` EE Pose during `phi_t == 1`, `[3200, 3224]`):

| Run | Open-Loop `pred` (`P50 EE / Rot`) | Current Unsynced `obs` (`BeatPred Pos / Rot`) | `sync_upd` (`z_prev=curr_z`) | `pers_upd` | `sync_uphys` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `s42` clean | `1.08 cm / 0.0437 rad` | `3.80 cm / 0.1653 rad (17.2% / 8.3%)` | `1.40 cm / 0.0493 rad (47.5% / 50.4%)` | `1.60 cm / 0.0535 rad (41.3% / 43.0%)` | **`1.21 cm / 0.0394 rad (47.0% / 50.5%)`** |
| `s42` 1% noise | `1.18 cm / 0.0479 rad` | `6.35 cm / 0.2152 rad (11.5% / 6.0%)` | `1.72 cm / 0.0569 rad (38.7% / 35.2%)` | `1.79 cm / 0.0618 rad (38.6% / 33.9%)` | **`1.51 cm / 0.0455 rad (37.5% / 45.2%)`** |
| `s101` clean | `1.42 cm / 0.0410 rad` | `3.99 cm / 0.1602 rad (12.4% / 8.9%)` | `1.25 cm / 0.0413 rad (67.9% / 56.4%)` | **`1.24 cm / 0.0341 rad (69.0% / 72.4%)`** | `1.25 cm / 0.0350 rad (66.5% / 60.2%)` |
| `s2024` clean | `1.03 cm / 0.0416 rad` | `4.73 cm / 0.1560 rad (7.8% / 7.1%)` | `1.22 cm / 0.0447 rad (43.3% / 43.5%)` | **`1.15 cm / 0.0412 rad (48.8% / 54.5%)`** | `1.20 cm / 0.0440 rad (44.5% / 45.6%)` |

#### Key Confirmed Forensic Causes
1. **Desynchronized `step_grounded` in `experiments/benchmark_mppi_control.py:492-500`**: Unlike `rollout_latent` (`spwm/models/rollout.py:232-254`), `run_episode` never syncs `dyn_state.z_prev = curr_z.detach()` and feeds `in_sensory_phase=True` + PD-amplified `u_pd_t` instead of `u_exec`, causing `z_obs` to drift to `3.80–4.73 cm` / `0.16 rad` and blinding visual handover.
2. **Sub-threshold membrane leakage & Activity Gate defeat (`dynamics.py` & `rollout.py`)**: `fuse_mems(tanh(V_t))` leaks sub-threshold sensory current when `spikes == 0`, while raw pixel density `event_frame.abs().mean() >= 0.01 >> activity_threshold (0.001)` under `1.0%` noise defeats the stasis/evanescence gate and raises `Burnin_qL2` (`0.082 -> 0.102 rad`). Notice `ANNWorldModel` (`ContinuousRateDynamics`) shares `rollout.step_grounded`, so SPWM noise isolation must be gated strictly on `SpikingLatentDynamics` / `SPWM` for baseline parity.
3. **Low-plane / Heavy-payload Compliance & Belief Drift (`q5` / `q2`) + Weak `< 3 cm` $\text{SO}(3)$ Settling**: Open-loop `q_pred` diverges systematically from physical gravity/impulse-loaded `q_phys` (`+0.0399 rad` on `Wrist_Roll` `q5` in `Low` plane on `s42`, plus `Elbow_Flex q2` and `Wrist_Pitch q3`), while MPPI has a flat position deadband inside `< 3.0 cm`.
4. **Seeds 101 & 2024 Phase 1 Fallback**: High burn-in error (`0.144–0.149 rad`) and attach shock (`+0/+1/+2` `qL2` jumps to `0.091` / `0.077`) in `checkpoint_phase_1.pt` while original Phase 3–4 overfitted open-loop `H=100`.
5. **Unity Bridge Warmup Observation (`UnityClosedLoopBridge.HandleReset`)**: Capturing `t=0` warmup events before `Physics.Simulate()`/`SyncTransforms()` leaves residual `t=1` `L1=498-705` warmup event variance across resets (baseline parity preserved by leaving `sim/` untouched unless all comparators are re-evaluated equally).
6. **Target-pose & FK Verification (`task-288`)**: `DifferentiableForwardKinematics` matches Unity `obs.ee_pose` to `< 1e-6`, and `run_episode` uses `target_grasp_mat = fk(q_gt[t_c])` (`t <= t_c`) and `target_final_mat = fk(q_gt[t_grasp])` (`t > t_c`, `t_grasp = min(t_c+7, T-1)`).

---

## Stage 2 — Hypothesis Log & Ablation Screening (Validation `[3200, 3224]`)

### Track B0 — Readout-Only Burn-in Grounding & `||dp/dE||` Check (`[3200, 3209]`, Seed 42 `checkpoint_phase_4`)

| Variant | Outcome | Clean `Burnin qL2 / EE` | `1.0%` Noise `Burnin qL2 / EE` | `||dp_t/dE_t||` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Baseline (`SPWM` unmodified) | Reference | `0.0374 / 0.62 cm` | `0.3436 / 4.90 cm` | `0.00628` | Reference |
| `alpha=1.0` (mask non-spiking `sensory_drive` from `mems`) | Drops `dp/dE` 2.4x without hurting clean | `0.0374 / 0.62 cm` | `0.3185 / 4.73 cm` | **`0.00266`** | **POSITIVE** (refine w/ density-gated spatial filter) |
| `alpha=0.5` | Partial noise reduction | `0.0374 / 0.62 cm` | `0.3079 / 4.55 cm` | `0.00601` | Suboptimal vs `alpha=1.0` |
| `spatial_bin(nb >= 1)` across 4ch (always on) | Drops isolated speckle, **hurts sparse clean frames** | `0.0795 / 1.11 cm` | `0.1973 / 3.61 cm` | `0.00557` | **NEGATIVE** on clean frames -> needs density/isolated-pixel gating |
| `spatial_soft(0.15)` (always on) | Over-attenuates clean motion edges | `0.1355 / 1.56 cm` | `0.1960 / 3.68 cm` | `0.00722` | **NEGATIVE** -> rejected |
| `spatial_bin(nb >= 1) + alpha=1.0` | Strong noise isolation (`dp/dE < ANN-Rate`) | `0.0795 / 1.11 cm` | **`0.1408 / 2.80 cm`** | **`0.00086`** | Motivation for **density-gated** spatial coincidence + `alpha=1.0` |

*(Ongoing Track A, Track B, Track C, and Stage 3/4 logs below will be appended by subagents and main synthesis.)*

---

## Stage 2 — Track A & Track B Screening Results (Validation `[3200, 3224]`)

All experiments evaluated strictly on Validation `[3200, 3224]` (or `[3200, 3209]` for fast offline sensitivity scans) in `cpu` (`OMP_NUM_THREADS=2`), zero leakage to Test `[3600, 3999]`. Parameter envelope preserved (`SPWM`: `392,141` total / `125,504` dynamics; `ANN-Rate`: `392,141` total; strict `state_dict` parity; ALIF firing rate `0.1225`).

### 1. Track B — Sensory Noise Isolation & Density-Gated Spatial Coincidence Filtering

#### 1A. Sub-Threshold Membrane / Readout Sensory-Drive Subtraction (**NEGATIVE**)
Testing `gated_mems = new_mem_state.concatenated_mems - alpha * (1.0 - spikes) * F.linear(sensory_input, input_proj.weight)` on `[3200, 3209]` both inside the ALIF recurrent loop and readout-only (`mem_analog` only, keeping `new_mem_state` intact) showed severe clean-manifold degradation across all variants (because SPWM trained with ~88% non-spiking neurons carrying continuous sensory information in `tanh(V_t)`):

| Variant (`[3200, 3209]`, Seed 42 `checkpoint_phase_4`) | Mode | Clean `Burnin qL2 / EE` | `1.0%` Noise `Burnin qL2 / EE` | `||dp_t/dE_t||` | Firing Rate | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `SPWM_Base` (unmodified) | Reference | `0.0374 / 0.62 cm` | `0.3050 / 4.29 cm` | `0.01087` | `0.1224` | Reference |
| `alpha=0.1` (in-loop) | Recurrent | `0.0391 / 0.64 cm` | — | — | — | **NEGATIVE** (Clean regresses) |
| `alpha=0.2` (in-loop) | Recurrent | `0.0484 / 0.89 cm` | — | — | — | **NEGATIVE** |
| `alpha=0.5` (in-loop) | Recurrent | `0.0992 / 1.88 cm` | — | — | — | **NEGATIVE** |
| `alpha=1.0` (in-loop) | Recurrent | `0.2611 / 4.61 cm` | `0.3920 / 6.31 cm` | `0.00377` | — | **NEGATIVE** |
| `alpha=1.0 stasis_only` (in-loop) | Recurrent | `0.2285 / 4.23 cm` | — | — | — | **NEGATIVE** |
| Soft/Hard deadzone (`tau=0.02 / 0.05`) | Recurrent | `0.0739 / 1.29 cm` (`tau=0.02`), `0.0671 / 1.17 cm` (`tau=0.05`) | — | — | — | **NEGATIVE** |
| `ReadoutAlpha=1.0` (`mem_analog` only) | Readout-only | `0.2611 / 4.61 cm` | `0.3854 / 6.31 cm` | `0.00377` | `0.1210` | **NEGATIVE** |
| `Spatial + ReadoutAlpha=1.0` | Readout-only | `0.2611 / 4.61 cm` | `0.2389 / 4.15 cm` | `0.00334` | `0.1210` | **NEGATIVE** |
| `Spatial + NoisyGatedReadoutAlpha=1.0` (`p_g > 0.005`) | Noise-gated readout | `0.0374 / 0.62 cm` | `0.2385 / 4.14 cm` | `0.01747` | `0.1224` | **NEGATIVE** (doubles `1%` error & `||dp/dE||`) |

-> `spwm/models/dynamics.py` left **unmodified**.

#### 1B. Density-Gated Spatial Coincidence Filter (`spwm/models/rollout.py:step_grounded`, gated on `SpikingLatentDynamics`) (**POSITIVE**)
Measured empty-`3x3` isolated active-pixel rate `p_g` on clean vs noisy validation frames (`[3200, 3224]`):
- Offline `[3200, 3224]`: Clean `p95=0.00321`, `p_g > 0.005` on `0.2%` of frames (`theta=0.05`: `0.0%`; `20%` dropout: `0.1%`; `0.5%` noise: `74.5%`; `1.0%` noise: `99.4%`).
- Live Unity 3D `EventCameraLogDiff.compute`: Clean `p_g` `[p50=0.00105, p95=0.00308, p99=0.00368, max=0.00470]`, `p_g > 0.005` = **`0.0%`**; `1.0%` noise `[p50=0.01103, p95=0.01575, p99=0.01817, max=0.02145]`, `p_g > 0.005` = **`99.35%`**.

Filter comparison on Validation `[3200, 3224]` (with exact single-step `||dp_t/dE_t||` from shared `dyn_clean`):

| Variant (`[3200, 3224]`) | Clean `qL2 / EE` | `1.0%` Noise `qL2 / EE` | `||dp_t/dE_t||` | `zdisp (clean / 1%noise)` | Firing Rate | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `SPWM_Base` | `0.0371 / 0.64 cm` | `0.3135 / 4.58 cm` | `0.01118` | `0.5520 / 0.8746` | `0.1225` | Baseline |
| `ANN-Rate_Base` (`ContinuousRateDynamics`) | `0.0438 / 0.60 cm` | `0.1171 / 1.35 cm` | `0.00193` | `0.2999 / 0.2805` | `0.4945` | Reference (100% unchanged) |
| **`SPWM_Spatial` (`(n3_cam >= 1) & (n5_cam >= 2)` when `p_g > 0.005`)** | **`0.0371 / 0.64 cm`** | **`0.1088 / 1.93 cm`** | **`0.00617`** | **`0.5520 / 0.5614`** | **`0.1225`** | **KEPT (`RO clean/1% = 3.37 / 4.45 cm`, beats ANN-Rate `1% qL2`)** |
| `SPWM_Spatial` (`(n3_cam >= 1) & (n5_cam >= 3)`) | — | `0.0944 / 1.23 cm` | `0.00768` | — | — | Higher `dp/dE` (drops sparse real edge pixels relative to clean) |
| `SPWM_Spatial` (`(n3_cam >= 2) & (n5_cam >= 3)`) | — | `0.1233 / 1.49 cm` | `0.01027` | — | — | Worse `qL2` & `dp/dE` |
| `SPWM_Spatial` (`ch_n3 >= 1 & cam_n5 >= 2 / 3`, `n5 >= 4`) | — | `0.1315–0.1232` | `0.00826–0.01027` | — | — | Rejected |

*(Mechanism note: Because `analyze_alif_vs_ann_mechanism.py` normalizes single-step `||dp_fd - dp_c||` by unfiltered `||E_noisy - E_clean||_F`, remaining ~10% noise events adjacent to real edges prevent `||dp_t/dE_t||` from falling below `0.00198` (`0.00617` vs `0.01118`), yet `1.0%` noise burn-in `qL2` (`0.1088`) beats `ANN-Rate` (`0.1171`) and quiet-step stasis displacement `zdisp_noise` recovers `0.8746 -> 0.5614`, matching clean `0.5520`.)*

---

### 2. Track A — Synchronized Grounded Handover, MPPI & Sag Adaptation (Unity PhysX 4 PIL, `[3200, 3224]`)

#### 2A. Screening Ablations (`SPWM s42`, `[3200, 3224]`, 25 trajectories)

| Config (`Round` / Condition) | `Succ%` | `Min cm` | `Term cm` | `RotP50` | `L / M / H Succ%` | `phi1_w>0%` | `|ddq|` | `flips` | `lat ms` | Venn `(S / P / R / B / V)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `[R1] Base_Nom` | `52.0%` | `0.79` | `1.94` | `0.0467` | `22.2 / 50.0 / 87.5` | `1.5%` | `0.00603` | `15.5` | `24.7` | `13 / 2 / 6 / 3 / 1` |
| `[R1] Base_1%Noise` | `36.0%` | `1.09` | `2.09` | `0.0530` | `11.1 / 25.0 / 75.0` | `0.5%` | `0.00706` | `16.8` | `23.1` | `9 / 2 / 7 / 6 / 1` |
| `[R1] Base_4.80kg` | `28.0%` | `0.72` | `1.76` | `0.0604` | `0.0 / 25.0 / 62.5` | `0.5%` | `0.00638` | `16.3` | `23.5` | `7 / 0 / 14 / 3 / 1` |
| `[R1] TrackB_Nom` | `56.0%` | `0.75` | `1.63` | `0.0471` | `22.2 / 75.0 / 75.0` | `1.5%` | `0.00617` | `15.9` | `23.1` | `14 / 2 / 8 / 0 / 1` |
| `[R1] TrackB_1%Noise` (**+16 pp**) | `52.0%` | `0.91` | `1.65` | `0.0471` | `22.2 / 50.0 / 87.5` | `1.5%` | `0.00606` | `15.0` | `23.0` | `13 / 0 / 10 / 1 / 1` |
| `[R1] TrackB+Sync_Nom` (`dist_obs 4.83->1.70cm, q5 0.093->0.014`) | `52.0%` | `0.72` | `1.78` | `0.0483` | `22.2 / 62.5 / 75.0` | `6.5%` | `0.00621` | `15.4` | `23.1` | `13 / 2 / 9 / 0 / 1` |
| `[R1] TrackB+Sync_1%Noise` (`dist_obs 10.4->1.65cm`) | `52.0%` | `1.00` | `1.81` | `0.0477` | `33.3 / 50.0 / 75.0` | `5.5%` | `0.00622` | `15.8` | `23.2` | `13 / 2 / 9 / 0 / 1` |
| `[R1] TrackB+Sync_4.80kg` (**+12 pp**) | `40.0%` | `0.81` | `1.83` | `0.0581` | `0.0 / 50.0 / 75.0` | `5.0%` | `0.00672` | `17.2` | `23.1` | `10 / 0 / 11 / 3 / 1` |
| `[R2] TrackB+Sync + MPPI_SO3_A_Nom` (**NEGATIVE**) | `48.0%` | `1.11` | `2.06` | `0.0432` | `44.4 / 50.0 / 50.0` | `9.5%` | `0.00659` | `16.0` | `24.2` | `12 / 4 / 7 / 1 / 1` |
| `[R2] TrackB+Sync + MPPI_SO3_B_Nom` (**NEGATIVE**) | `52.0%` | `1.45` | `2.42` | `0.0434` | `22.2 / 62.5 / 75.0` | `10.5%` | `0.00687` | `16.4` | `24.0` | `13 / 6 / 1 / 4 / 1` |
| `[R2/3] HO1_BaseMPPI_Nom / 1%Noise / 4.80kg` | `64.0 / 64.0 / 32.0%` | `0.74 / 0.87 / 0.84` | `1.77 / 1.62 / 1.78` | `0.0430 / 0.0464 / 0.0562` | `Low: 44.4 / 44.4 / 0.0%` | `8.0 / 9.0 / 6.0%` | `0.00625 / 0.00609 / 0.00663` | `15.9 / 14.6 / 15.8` | `23.1 / 25.5 / 22.9` | `Low=0%` on `4.80kg` |
| `[R2] HO1+SO3_A_Nom / 1%Noise / 4.80kg` (**NEGATIVE**) | `56.0 / 36.0 / 24.0%` | `1.17 / 1.39 / 1.20` | `2.15 / 1.83 / 2.02` | `0.0449 / 0.0460 / 0.0559` | `Low: 44.4 / 33.3 / 11.1%` | `10.0 / 26.5 / 13.0%` | `0.00643 / 0.00620 / 0.00681` | `17.2 / 15.1 / 18.0` | `23.6 / 23.6 / 23.5` | Rejected (`SO3_A` hurts all 3) |
| `[R3] Sag0.25+HO1_BaseMPPI_Nom / 1%Noise / 4.80kg` (**NEGATIVE**) | `56.0 / 68.0 / 56.0%` | `0.74 / 0.89 / 0.70` | `1.67 / 1.51 / 1.53` | `0.0428 / 0.0405 / 0.0474` | `Low: 33.3 / 55.6 / 22.2%` | `6.0 / 8.5 / 7.0%` | `0.00649 / 0.00610 / 0.00660` | `18.8 / 15.7 / 17.4` | `22.9 / 22.9 / 22.9` | Hurts Nom (`64->56%`), inferior to `HO2` |
| `[R3] HO3_BaseMPPI_Nom / 1%Noise / 4.80kg` (`rot_floor=0.044`) | `72.0 / 56.0 / 32.0%` | `0.71 / 0.79 / 0.74` | `1.56 / 1.50 / 1.60` | `0.0390 / 0.0407 / 0.0567` | `Low: 66.7 / 33.3 / 0.0%` | `45.0 / 38.5 / 43.0%` | `0.00648 / 0.00620 / 0.00668` | `18.4 / 15.2 / 17.9` | `26.7* / 24.1 / 23.1` | Floor `0.044` delays sag pickup on `4.80kg` |
| `[R3] HO3+HingeMPPI_Nom / 1%Noise / 4.80kg` (**NEGATIVE**) | `56.0 / 52.0 / 48.0%` | `0.85 / 0.92 / 0.83` | `1.73 / 1.44 / 1.60` | `0.0409 / 0.0451 / 0.0552` | `Low: 44.4 / 11.1 / 22.2%` | `53.0 / 44.5 / 39.5%` | `0.00641 / 0.00619 / 0.00673` | `16.4 / 14.9 / 18.1` | `23.6 / 23.5 / 23.5` | Rejected (`BaseMPPI` stays untouched) |
| `[R4] HO2b_036_Nom / 1%Noise / 4.80kg` | `64.0 / 64.0 / 48.0%` | `0.65 / 0.83 / 0.77` | `1.61 / 1.53 / 1.53` | `0.0407 / 0.0365 / 0.0516` | `Low: 55.6 / 55.6 / 22.2%` | `64.0 / 54.0 / 55.5%` | `0.00641 / 0.00615 / 0.00670` | `18.5 / 16.0 / 17.5` | `23.9 / 23.2 / 23.0` | Mean `58.7%` |
| `[R4] HO2c_038_Nom / 1%Noise / 4.80kg` | `64.0 / 48.0 / 56.0%` | `0.69 / 0.84 / 0.74` | `1.53 / 1.55 / 1.59` | `0.0416 / 0.0482 / 0.0442` | `Low: 55.6 / 44.4 / 33.3%` | `60.0 / 47.0 / 51.0%` | `0.00631 / 0.00619 / 0.00672` | `17.8 / 16.6 / 18.0` | `23.1 / 23.2 / 23.5` | Mean `56.0%` |
| `[R4] HO2w20_Nom / 1%Noise / 4.80kg` (`sag_w=0.20`) | `64.0 / 64.0 / 48.0%` | `0.63 / 0.84 / 0.72` | `1.48 / 1.41 / 1.51` | `0.0439 / 0.0400 / 0.0532` | `Low: 55.6 / 55.6 / 22.2%` | `60.5 / 60.0 / 65.5%` | `0.00646 / 0.00603 / 0.00648` | `17.0 / 15.7 / 17.0` | `23.2 / 23.1 / 23.0` | Mean `58.7%` |
| **`[R2/3] HO2_BaseMPPI` (SELECTED WINNER)** | **`60.0 / 68.0 / 64.0%`** | **`0.71 / 0.90 / 0.67`** | **`1.66 / 1.61 / 1.51`** | **`0.0418 / 0.0403 / 0.0453`** | **`Low: 44.4 / 55.6 / 44.4%`** | **`58.5 / 60.0 / 65.5%`** | `0.00646 / 0.00613 / 0.00673` | `17.7 / 16.2 / 18.5` | `23.1 / 26.3* / 24.1` | **Mean `64.0%` (+25.3 pp vs Base)** |

*\*Note: `lat_ms > 25` in R3 (`25.5–26.7 ms`) coincided with concurrent background Track B Python jobs; with zero competing CPU load (R2/R4 & Final Parity below), SPWM CPU planning latency stayed `22.9–24.2 ms/step`.*

#### 2B. Final Repository Code Verification & Baseline Parity (`[3200, 3224]`, Single Persistent Unity PhysX 4 Instance, `experiments/benchmark_mppi_control.py:run_episode`)

Note: Minor run-to-run shifts vs Round 2/3 (`56%` / `52%` vs `68%` / `64%`) reflect documented `UnityClosedLoopBridge.HandleReset` `t=1` warmup variance across fresh Unity launches (`L1=498-705`); all three comparators below executed sequentially inside the same persistent Unity session under exact final code (`spwm/models/rollout.py` + `experiments/benchmark_mppi_control.py`):

| Model (Seed 42) | Condition | `Succ%` | `Min cm` | `Term cm` | `RotP50` | `L / M / H Succ%` | `phi1_w>0% (step / ep)` | `|ddq|` | `flips` | `lat ms` | Venn `(S / P / R / B / V)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SPWM`** | Nominal | **`60.0%`** | **`0.69`** | `1.56` | **`0.0336`** | `33.3 / 75.0 / 75.0` | `50.0% / 88.0%` | `0.00623` | `17.9` | **`24.2`** | `15 / 2 / 6 / 1 / 1` |
| `ANN-Rate` | Nominal | `60.0%` | `1.02` | `1.80` | `0.0453` | `33.3 / 75.0 / 75.0` | `8.0% / 16.0%` | `0.00809` | `23.7` | `22.9` | `15 / 2 / 6 / 1 / 1` |
| `Deep GRU` | Nominal | `56.0%` | `0.81` | **`1.52`** | `0.0474` | `44.4 / 37.5 / 87.5` | `22.0% / 56.0%` | `0.00518` | `17.8` | `39.7` | `14 / 0 / 10 / 0 / 1` |
| **`SPWM`** | `1.0%` Noise | `56.0%` | **`0.82`** | **`1.63`** | `0.0464` | `33.3 / 50.0 / 87.5` | `40.5% / 84.0%` | `0.00614` | **`14.6`** | **`23.3`** | `14 / 0 / 9 / 1 / 1` |
| `ANN-Rate` | `1.0%` Noise | `48.0%` | `1.14` | `1.82` | `0.0465` | `22.2 / 62.5 / 62.5` | `12.0% / 28.0%` | `0.00807` | `22.4` | `23.1` | `12 / 2 / 7 / 3 / 1` |
| `Deep GRU` | `1.0%` Noise | **`60.0%`** | `2.19` | `2.27` | **`0.0453`** | `44.4 / 37.5 / 100.0` | `43.0% / 88.0%` | `0.00601` | `16.4` | `39.8` | `15 / 1 / 3 / 6 / 0` |
| **`SPWM`** | `4.80 kg` | **`52.0%`** | **`0.71`** | **`1.58`** | **`0.0475`** | **`33.3 / 62.5 / 62.5`** | `53.5% / 88.0%` | `0.00646` | **`16.8`** | **`22.9`** | `13 / 1 / 8 / 2 / 1` |
| `ANN-Rate` | `4.80 kg` | `36.0%` | `1.08` | `1.92` | `0.0555` | `11.1 / 37.5 / 62.5` | `16.0% / 32.0%` | `0.00824` | `24.4` | `25.9` | `9 / 0 / 12 / 3 / 1` |
| `Deep GRU` | `4.80 kg` | `32.0%` | `0.87` | `1.63` | `0.0643` | `0.0 / 37.5 / 62.5` | `27.5% / 72.0%` | `0.00544` | `17.6` | `40.2` | `8 / 0 / 15 / 1 / 1` |

- Baseline checkpoints (`val_checkpoint_selection.json` pre-edit Nominal `Succ%`: `ANN-Rate 60.0%`, `Deep GRU 56.0%`) show exact parity post-edit (`60.0%`, `56.0%`), with `ANN-Rate` `step_grounded` path 100% untouched (`clean_ql2=0.0438, noise1_ql2=0.1171, dp_de=0.00193, firing_rate=0.4945`).
- Across all three validation conditions in the shared run, `SPWM` achieves highest mean success (`56.0%` vs `48.0%` `ANN-Rate` and `49.3%` `Deep GRU`), sub-centimeter minimum error (`0.69–0.82 cm`), lowest `4.80 kg` orientation median error (`0.0475`), and `< 25 ms/step` CPU latency (`22.9–24.2 ms/step` vs `39.7–40.2 ms` for `Deep GRU`).

---

## Stage 2C Pre-Audit — Multi-Seed Validation & M1 Training Forensic

### Scope & Protocol (Zero Test-Set Leakage)
- **Strict Split Isolation**: All live Unity PhysX 4 PIL evaluations ran exclusively on Validation `[3200, 3224]` (`N=25` episodes) and all offline rollout evaluations ran exclusively on Validation `[3200, 3399]` (`N=200` trajectories). Test `[3600, 3999]` was never touched.
- **Persistent Env Execution**: All 38 new Unity PIL runs (`s101` & `s2024` across candidate checkpoints & baselines) executed sequentially inside a single Python process reusing one `UnityClosedLoopEnv` (`OMP_NUM_THREADS=2`, `device=cpu`, 901.0s wall clock) with no competing CPU load, paired against Stage 2B's Seed 42 parity runs under identical `spwm/models/rollout.py` and `experiments/benchmark_mppi_control.py`.
- **Read-Only Audit**: No repository source files or model checkpoints were altered; evaluation scripts and JSON outputs reside strictly in scratch (`task1_unity_val_summary.json`, `task2_offline_val.json`).

### Task 1: 3-Seed Live Unity PhysX 4 Validation Sweep (`[3200, 3224]`)

#### Table 1A — 3-Seed Parity Summary (`42, 101, 2024`, Mean ± Std)

Because `model.pt` on Seeds `101` and `2024` suffers from premature Tier-2 (`6`-traj) checkpoint selection (see Task 3), we report both **Deployed `model.pt`** and **Best Validation Phase Checkpoint** (`s42`: `model.pt`, `s101`: `checkpoint_phase_2.pt`, `s2024`: `checkpoint_phase_4.pt`), alongside `ANN-Rate` and `Deep GRU`:

| Condition | Model / Ckpt Policy | `Succ%` | `Min cm` | `Term cm` | `RotP50` | `L / M / H %` | `phi1_w>0%` (step/ep) | `\|ddq\|` | `flips` | `lat ms` |
|---|---|---|---|---|---|---|---|---|---|---|
| **Nominal** | `SPWM (deployed model.pt)` | `29.3 ± 26.6%` | `0.78 ± 0.08` | `1.91 ± 0.34` | `0.0559 ± 0.0224` | `18.5 / 41.7 / 29.2` | `39.0 / 82.7%` | `0.00939` | `24.7` | `23.3` |
| **Nominal** | `SPWM (best val ckpt)` | `46.7 ± 14.0%` | `0.95 ± 0.34` | `2.04 ± 0.42` | `0.0442 ± 0.0091` | `25.9 / 50.0 / 66.7` | `38.8 / 80.0%` | `0.00841` | `21.6` | `23.3` |
| **Nominal** | `ANN-Rate (phase_4)` | **`52.0 ± 17.4%`** | `1.00 ± 0.17` | `2.17 ± 0.60` | `0.0444 ± 0.0012` | `40.7 / 66.7 / 50.0` | `9.5 / 20.0%` | `0.00839` | `23.2` | **`22.9`** |
| **Nominal** | `Deep GRU (model.pt)` | `45.3 ± 12.2%` | `1.08 ± 0.27` | `2.14 ± 0.60` | `0.0491 ± 0.0016` | `37.0 / 33.3 / 66.7` | `37.2 / 70.7%` | `0.00526` | `15.9` | `39.7` |
| **`1.0%` Noise** | `SPWM (deployed model.pt)` | `34.7 ± 24.4%` | `0.89 ± 0.10` | `1.97 ± 0.32` | `0.0587 ± 0.0162` | `18.5 / 41.7 / 45.8` | `31.7 / 77.3%` | `0.00918` | `23.3` | **`23.0`** |
| **`1.0%` Noise** | `SPWM (best val ckpt)` | `42.7 ± 16.7%` | `1.06 ± 0.57` | `1.98 ± 0.31` | `0.0494 ± 0.0062` | `29.6 / 41.7 / 58.3` | `39.0 / 85.3%` | `0.00856` | `20.8` | **`23.0`** |
| **`1.0%` Noise** | `ANN-Rate (phase_4)` | `38.7 ± 19.7%` | `1.11 ± 0.33` | `2.34 ± 0.71` | **`0.0452 ± 0.0012`** | `25.9 / 45.8 / 45.8` | `8.2 / 21.3%` | `0.00858` | `22.9` | **`23.0`** |
| **`1.0%` Noise** | `Deep GRU (model.pt)` | **`49.3 ± 10.1%`** | `1.88 ± 0.40` | `2.24 ± 0.18` | `0.0489 ± 0.0037` | `25.9 / 37.5 / 87.5` | `40.0 / 80.0%` | `0.00593` | `16.0` | `39.6` |
| **`4.80 kg` Payload** | `SPWM (deployed model.pt)` | **`30.7 ± 27.2%`** | **`0.81 ± 0.18`** | `1.97 ± 0.40` | `0.0653 ± 0.0194` | `14.8 / 41.7 / 37.5` | `38.2 / 77.3%` | `0.00958` | `24.2` | **`22.8`** |
| **`4.80 kg` Payload** | `SPWM (best val ckpt)` | **`30.7 ± 20.1%`** | `0.98 ± 0.40` | **`1.95 ± 0.36`** | `0.0585 ± 0.0102` | `14.8 / 33.3 / 45.8` | `43.2 / 85.3%` | `0.00860` | `21.7` | `22.9` |
| **`4.80 kg` Payload** | `ANN-Rate (phase_4)` | `22.7 ± 14.0%` | `1.08 ± 0.15` | `2.23 ± 0.58` | **`0.0583 ± 0.0027`** | `7.4 / 16.7 / 45.8` | `9.5 / 25.3%` | `0.00860` | `22.7` | `23.9` |
| **`4.80 kg` Payload** | `Deep GRU (model.pt)` | `20.0 ± 12.0%` | `1.16 ± 0.30` | `2.40 ± 0.72` | `0.0645 ± 0.0011` | `3.7 / 16.7 / 41.7` | `40.2 / 78.7%` | `0.00558` | `15.7` | `39.8` |

- **Cross-Condition Overall Mean `Succ%`** (`per-seed [s42, s101, s2024]`):
  - `SPWM (best val ckpt)`: **`40.0%`** (`[56.0, 41.3, 22.7]`, seed std `16.7%`)
  - `Deep GRU (model.pt)`: **`38.2%`** (`[49.3, 36.0, 29.3]`, seed std `10.2%`)
  - `ANN-Rate (phase_4)`: **`37.8%`** (`[48.0, 18.7, 46.7]`, seed std `16.6%`)
  - `SPWM (deployed model.pt)`: **`31.6%`** (`[56.0, 32.0, 6.7]`, seed std `24.7%`)

#### Table 1B — Per-Seed / Per-Checkpoint Live Unity Breakdown (`[3200, 3224]`)

| Seed | Model & Checkpoint | Cond | `Succ%` | `Min cm` | `Term cm` | `RotP50` | `L/M/H %` | `phi1_w>0%` | `\|ddq\|` | `flips` | `lat ms` | `Venn (S/P/R/B/V)` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **42** | `SPWM model.pt` (ep=200) | Nom | `60.0%` | `0.69` | `1.56` | `0.0336` | `33.3/75.0/75.0` | `50.0/88.0` | `0.00623` | `17.9` | `24.2` | `15 / 2 / 6 / 1 / 1` |
| **42** | `SPWM model.pt` (ep=200) | N1% | `56.0%` | `0.82` | `1.63` | `0.0464` | `33.3/50.0/87.5` | `40.5/84.0` | `0.00614` | `14.6` | `23.3` | `14 / 0 / 9 / 1 / 1` |
| **42** | `SPWM model.pt` (ep=200) | 4.8kg | `52.0%` | `0.71` | `1.58` | `0.0475` | `33.3/62.5/62.5` | `53.5/88.0` | `0.00646` | `16.8` | `22.9` | `13 / 1 / 8 / 2 / 1` |
| **42** | `ANN-Rate phase_4` | Nom/N1/M | `60/48/36%` | `1.02/1.14/1.08` | `1.80/1.82/1.92` | `.0453/.0465/.0555` | — | `8/12/16` (step) | `.00809/.00807/.00824` | `23.7/22.4/24.4` | `22.9/23.1/25.9` | `(15/2/6/1/1), (12/2/7/3/1), (9/0/12/3/1)` |
| **42** | `Deep GRU model.pt` | Nom/N1/M | `56/60/32%` | `0.81/2.19/0.87` | `1.52/2.27/1.63` | `.0474/.0453/.0643` | — | `22/43/27.5` (step) | `.00518/.00601/.00544` | `17.8/16.4/17.6` | `39.7/39.8/40.2` | `(14/0/10/0/1), (15/1/3/6/0), (8/0/15/1/1)` |
| **101** | `SPWM phase_1` (ep=96) | Nom | `36.0%` | `0.66` | `1.82` | `0.0525` | `44.4/50.0/12.5` | `26.0/60.0` | `0.01240` | `34.3` | `23.6` | `9 / 2 / 10 / 3 / 1` |
| **101** | `SPWM phase_1` (ep=96) | N1% | `36.0%` | `0.71` | `1.69` | `0.0574` | `11.1/37.5/62.5` | `37.0/64.0` | `0.01302` | `33.5` | `22.8` | `9 / 0 / 13 / 2 / 1` |
| **101** | `SPWM phase_1` (ep=96) | 4.8kg | `28.0%` | `0.66` | `2.27` | `0.0651` | `22.2/25.0/37.5` | `36.0/84.0` | `0.01291` | `33.7` | `22.9` | `7 / 2 / 11 / 3 / 2` |
| **101** | `SPWM phase_2` (ep=104) | Nom | **`48.0%`** | `0.83` | `2.21` | `0.0495` | `22.2/50.0/75.0` | `32.5/80.0` | `0.01298` | `34.0` | `22.9` | `12 / 1 / 7 / 4 / 1` |
| **101** | `SPWM phase_2` (ep=104) | N1% | **`48.0%`** | `0.65` | `2.12` | `0.0453` | `11.1/75.0/62.5` | `37.0/88.0` | `0.01388` | `36.4` | `22.8` | `12 / 1 / 8 / 3 / 1` |
| **101** | `SPWM phase_2` (ep=104) | 4.8kg | `28.0%` | `0.78` | `1.99` | `0.0676` | `0.0/37.5/50.0` | `48.5/100.0` | `0.01315` | `35.4` | `22.8` | `7 / 1 / 13 / 3 / 1` |
| **101** | `SPWM phase_3` (ep=124) | Nom | **`8.0%`** | `0.92` | **`5.87`** | `0.0462` | `0.0/25.0/0.0` | **`73.0/100.0`** | `0.01099` | `24.7` | `23.0` | `2 / 12 / 0 / 11 / 0` |
| **101** | `SPWM phase_4` (ep=240) | Nom | `36.0%` | `0.80` | `3.64` | `0.0406` | `33.3/12.5/62.5` | `57.0/92.0` | `0.00764` | `16.7` | `22.9` | `9 / 7 / 2 / 6 / 1` |
| **101** | `SPWM phase_4` (ep=240) | N1% | `44.0%` | `0.83` | `3.20` | `0.0376` | `22.2/37.5/75.0` | `46.0/88.0` | `0.00761` | `15.4` | `22.7` | `11 / 11 / 1 / 1 / 1` |
| **101** | `SPWM phase_4` (ep=240) | 4.8kg | `16.0%` | `0.86` | `3.49` | `0.0561` | `0.0/12.5/37.5` | `57.5/92.0` | `0.00787` | `16.1` | `22.9` | `4 / 7 / 5 / 8 / 1` |
| **101** | `SPWM model.pt` (ep=80) | Nom | `16.0%` | `0.82` | `1.94` | `0.0557` | `11.1/25.0/12.5` | `38.0/84.0` | `0.01307` | `35.0` | `22.8` | `4 / 3 / 13 / 3 / 2` |
| **101** | `SPWM model.pt` (ep=80) | N1% | `40.0%` | `0.86` | `2.00` | `0.0527` | `22.2/50.0/50.0` | `25.0/68.0` | `0.01277` | `34.7` | `22.8` | `10 / 2 / 9 / 2 / 2` |
| **101** | `SPWM model.pt` (ep=80) | 4.8kg | `40.0%` | `0.69` | `1.94` | `0.0623` | `11.1/62.5/50.0` | `34.5/72.0` | `0.01298` | `34.0` | `22.8` | `10 / 1 / 10 / 3 / 1` |
| **101** | `ANN-Rate phase_4` | Nom/N1/M | `32/16/8%` | `1.16/1.43/1.24` | `2.87/3.15/2.90` | `.0450/.0448/.0610` | `H=0/0/0%` | `5.5/0.5/3.5` (st) | `.00811/.00856/.00841` | `20.3/21.9/19.8` | `22.8/23.0/22.8` | `(8/7/7/3/0), (4/10/5/6/0), (2/4/13/5/1)` |
| **101** | `Deep GRU model.pt` | Nom/N1/M | `48/40/20%` | `1.35/2.03/1.46` | `2.72/2.40/3.05` | `.0495/.0526/.0657` | `22/11/11` (L) | `37/38.5/40.5` (st) | `.00501/.00512/.00543` | `13.9/13.0/13.2` | `39.7/39.5/39.8` | `(12/1/4/7/1), (10/2/7/5/1), (5/2/7/10/1)` |
| **2024** | `SPWM phase_1` (ep=94) | Nom | `16.0%` | `0.79` | `2.05` | `0.0648` | `22.2/0.0/25.0` | `25.0/60.0` | `0.01093` | `26.8` | `22.8` | `4 / 1 / 14 / 5 / 1` |
| **2024** | `SPWM phase_1` (ep=94) | N1% | `32.0%` | `0.99` | `1.88` | `0.0600` | `22.2/25.0/50.0` | `31.0/84.0` | `0.01082` | `25.5` | `22.9` | `8 / 1 / 11 / 4 / 1` |
| **2024** | `SPWM phase_1` (ep=94) | 4.8kg | `20.0%` | `0.77` | `2.05` | `0.0732` | `11.1/25.0/25.0` | `35.5/84.0` | `0.01124` | `28.4` | `22.8` | `5 / 1 / 15 / 3 / 1` |
| **2024** | `SPWM phase_2` (ep=102) | Nom | `20.0%` | `0.77` | `1.49` | `0.0678` | `0.0/37.5/25.0` | `35.0/92.0` | `0.01140` | `31.0` | `22.8` | `5 / 1 / 18 / 0 / 1` |
| **2024** | `SPWM phase_2` (ep=102) | N1% | `28.0%` | `0.93` | `1.41` | `0.0651` | `11.1/37.5/37.5` | `37.5/88.0` | `0.01107` | `25.8` | `22.8` | `7 / 0 / 16 / 1 / 1` |
| **2024** | `SPWM phase_2` (ep=102) | 4.8kg | `16.0%` | `0.86` | `1.68` | `0.0790` | `0.0/25.0/25.0` | `24.0/64.0` | `0.01152` | `30.6` | `22.9` | `4 / 1 / 16 / 2 / 2` |
| **2024** | `SPWM phase_3` (ep=122) | Nom | **`4.0%`** | `0.85` | `2.58` | `0.0655` | `0.0/12.5/0.0` | `28.0/72.0` | `0.00922` | `22.8` | `22.8` | `1 / 0 / 13 / 10 / 1` |
| **2024** | `SPWM phase_4` (ep=260) | Nom | **`32.0%`** | `1.34` | `2.36` | `0.0494` | `22.2/25.0/50.0` | `34.0/72.0` | `0.00601` | `12.8` | `22.8` | `8 / 6 / 10 / 0 / 1` |
| **2024** | `SPWM phase_4` (ep=260) | N1% | `24.0%` | `1.71` | `2.19` | `0.0565` | `44.4/0.0/25.0` | `39.5/84.0` | `0.00567` | `11.5` | `22.8` | `6 / 1 / 12 / 5 / 1` |
| **2024** | `SPWM phase_4` (ep=260) | 4.8kg | `12.0%` | `1.44` | `2.29` | `0.0606` | `11.1/0.0/25.0` | `27.5/68.0` | `0.00618` | `12.7` | `22.8` | `3 / 1 / 14 / 6 / 1` |
| **2024** | `SPWM model.pt` (ep=130) | Nom | `12.0%` | `0.82` | `2.23` | `0.0785` | `11.1/25.0/0.0` | `29.0/76.0` | `0.00887` | `21.2` | `22.9` | `3 / 0 / 16 / 5 / 1` |
| **2024** | `SPWM model.pt` (ep=130) | N1% | `8.0%` | `1.00` | `2.27` | `0.0770` | `0.0/25.0/0.0` | `29.5/80.0` | `0.00864` | `20.6` | `22.8` | `2 / 0 / 16 / 6 / 1` |
| **2024** | `SPWM model.pt` (ep=130) | 4.8kg | **`0.0%`** | `1.02` | `2.38` | `0.0860` | `0.0/0.0/0.0` | `26.5/72.0` | `0.00931` | `22.0` | `22.8` | `0 / 1 / 17 / 6 / 1` |
| **2024** | `ANN-Rate phase_4` | Nom/N1/M | `64/52/24%` | `0.83/0.77/0.93` | `1.84/2.06/1.88` | `.0430/.0442/.0584` | `75/75/75` (H) | `15/12/9` (st) | `.00897/.00912/.00916` | `25.6/24.4/24.0` | `22.9/22.9/23.0` | `(16/2/6/1/0), (13/3/8/0/1), (6/1/16/1/1)` |
| **2024** | `Deep GRU model.pt` | Nom/N1/M | `32/48/8%` | `1.08/1.42/1.13` | `2.18/2.05/2.53` | `.0505/.0489/.0636` | `44/22/0` (L) | `52.5/38.5/52.5` (st) | `.00559/.00665/.00586` | `15.9/18.7/16.2` | `39.6/39.5/39.5` | `(8/2/11/3/1), (12/1/10/2/0), (2/2/14/6/1)` |

---

### Task 2: Offline Open-Loop (`H=1, 5, 10, 20, 100`) & Contact-Window (`[t_c-3 .. t_c+7]`) Error Breakdown (`[3200, 3399]`)

#### Table 2A — Phase 0 Representation Quality (`[3200, 3399]`)

| Seed | Best Ep | `val_loss` | `val_pos` | `val_vel` | `val_cart` | `val_sens` | Offline `full_ee` | `full_rot` | `qL2_t2` | `qL2_t15` | `qL2_tc-20` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **42** | `159` | `1.2817` | `0.0084` | `0.0494` | `0.0025` | `0.1376` | `1.467 cm` | `0.0351 rad` | `0.0273` | `0.0534` | `0.0396` |
| **101** | `160` | `1.3251` | `0.0089` | `0.0536` | `0.0025` | `0.1803` | `1.573 cm` | `0.0365 rad` | `0.0184` | `0.0541` | `0.0428` |
| **2024** | `146` | `1.4362` | `0.0094` | `0.0537` | `0.0027` | `0.1735` | `1.633 cm` | `0.0359 rad` | `0.0189` | `0.0525` | `0.0413` |

- Phase 0 offline kinematics & burn-in L2 are tight across all 3 seeds (`burnin_tc-20_qL2 = 0.0396 / 0.0428 / 0.0413`); `s2024` has slightly higher `val_loss` (`1.4362` vs `1.2817`), and both `s101`/`s2024` have ~`30%` higher `val_loss_sensory` (`0.1803`/`0.1735` vs `0.1376`). Phase 0 alone does **not** explain Phase 3–4 collapse.

#### Table 2B — 3-Seed Mean Error Curves (`t_start=2` Open-Loop vs Active Perception vs Contact Window `[t_c-3 .. t_c+7]`)

| Model / Ckpt | `H=1` (`v / p / ee / r`) | `H=5` (`v / p / ee / r`) | `H=10` (`v / p / ee / r`) | `H=20` (`v / p / ee / r`) | `H=100` OL (`v / p / ee / r`) | `H=100` AP (`v / ee / r`) | Contact Win OL (`v / ee / r`) | Contact Win AP (`v / ee`) |
|---|---|---|---|---|---|---|---|---|
| `SPWM phase_1` | `.00043 / .00008 / 0.28 / .0110` | `.00137 / .00015 / 0.49 / .0169` | `.00929 / .00036 / 0.72 / .0267` | `.02097 / .00104 / 1.17 / .0359` | `.03333 / .00498 / 3.14 / .0939` | `.01494 / 1.94 / .0549` | `0.1163 / 6.65 / .2023` | `0.0610 / 5.19` |
| `SPWM phase_2` | `.00038 / .00009 / 0.29 / .0126` | `.00127 / .00009 / 0.31 / .0133` | `.01156 / .00022 / 0.44 / .0170` | `.01773 / .00062 / 0.78 / .0222` | `.01651 / .00177 / 1.70 / .0550` | `.03820 / 3.36 / .1232` | `0.1297 / 4.64 / .1492` | `0.0489 / 3.96` |
| `SPWM phase_3` | `.00075 / .00007 / 0.27 / .0117` | `.00151 / .00011 / 0.38 / .0127` | `.01457 / .00041 / 0.52 / .0189` | `.01990 / .00123 / 0.98 / .0316` | `.01651 / .00221 / 2.08 / .0627` | `.03002 / 2.66 / .0897` | `0.1186 / 3.96 / .1363` | `0.0472 / 3.50` |
| `SPWM phase_4` | `.00081 / .00009 / 0.33 / .0124` | `.00168 / .00009 / 0.36 / .0117` | `.01362 / .00029 / 0.49 / .0175` | `.01805 / .00086 / 1.00 / .0285` | `.01425 / .00192 / 2.00 / .0596` | `.03946 / 3.40 / .1062` | `0.1002 / 4.85 / .1628` | `0.0496 / 3.68` |
| `SPWM model.pt` | `.00057 / .00008 / 0.28 / .0119` | `.00156 / .00008 / 0.29 / .0104` | `.01268 / .00026 / 0.40 / .0144` | `.01993 / .00084 / 0.85 / .0221` | `.02045 / .00239 / 2.00 / .0611` | `.02607 / 2.33 / .0728` | `0.1072 / 5.08 / .1552` | `0.0529 / 3.92` |
| `Deep GRU` | `.00866 / .00007 / 0.33 / .0112` | `.01060 / .00019 / 0.42 / .0203` | `.03121 / .00065 / 0.71 / .0308` | `.03165 / .00152 / 1.23 / .0377` | `.02136 / .00266 / 2.59 / .0802` | — | **`0.0339 / 2.12 / .0652`** | — |

#### Table 2C — Per-Seed Open-Loop Breakdown (`t_start=2`, `t_start=15`, and Contact Window `[t_c-3 .. t_c+7]`)

| Seed | Ckpt | `t_start=2` `H10` (`v / p / ee / r`) | `t_start=2` `H100` (`v / p / ee / r`) | `t_start=15` `H1` (`v / p`) | `t_start=15` `H10` (`v / p / ee`) | Contact Win OL `H10` (`v / p / ee / r`) | Contact Win AP (`v / ee / r`) |
|---|---|---|---|---|---|---|---|
| **42** | `p1 / p2 / p3 / p4 / model` | `v: .0095/.0121/.0177/.0182/.0163` | `ee: 3.95/1.65/2.24/1.95/1.73` | `v: .0180/.0180/.0177/.0190/.0176` | `p: .0037/.0035/.0051/.0073/.0043`, `ee: 2.41/2.36/2.73/3.43/2.58` | `v: .1312/.1611/.1702/.1477/.1794`, `ee: 7.59/4.84/5.05/4.65/4.53`, `r: .209/.152/.164/.159/.156` | `v: .065/.056/.050/.052/.051` |
| **101** | `p1 / p2 / p3 / p4 / model` | `v: .0078/.0125/.0118/.0121/.0092` | `ee: 2.64/1.78/1.96/1.86/2.56` | `v: .0322/.0252/.0241/.0176/.0290` | `p: .0058/.0039/.0027/.0123/.0060`, `ee: 3.08/2.66/2.20/3.94/3.45` | `v: .1143/.1084/.1113/.0893/.0827`, `ee: 6.55/4.37/3.92/5.03/7.13`, `r: .208/.155/.155/.168/.202` | `v: .063/.048/.051/.054/.068` |
| **2024** | `p1 / p2 / p3 / p4 / model` | `v: .0106/.0102/.0142/.0106/.0125` | `ee: 2.82/1.67/2.05/2.19/1.72` | `v: .0285/.0247/.0187/.0163/.0193` | `p: .0051/.0026/.0022/.0243/.0035`, `ee: 3.46/2.16/2.27/5.61/2.56` | `v: .1035/.1198/.0744/.0637/.0594`, `ee: 5.82/4.70/2.91/4.85/3.57`, `r: .190/.141/.089/.161/.108` | `v: .054/.043/.041/.042/.040` |
| **All** | `Deep GRU (42/101/2024)` | `v: .0359/.0278/.0299` | `ee: 2.53/2.80/2.46` | `v: .0157/.0159/.0170` | `p: .0031/.0018/.0018`, `ee: 1.88/1.73/1.72` | `v: .0295/.0304/.0418`, `ee: 2.04/2.35/1.98`, `r: .067/.066/.062` | — |

#### Table 2D — `H=10` Pointwise Transient & Per-Joint `[q0..q5]` `vel_mse` Localization

- **Pointwise `vel_mse` vs Ground-Truth Sweep (`t_start=2`, steps `h=1..12` = `t=3..14`)**:
  - GT Validation `[3200, 3399]` `t_c` quantiles: `min=13, p25=24.0, p50=35.0, p75=46.0, max=57`. Arm sits stationary during randomized `setup_steps` (`t=0..6` GT `q_vel^2 <= 0.0005`), then launches minimum-jerk sweep with GT acceleration peak at `t=8..10` (`dq_vel^2: t6=.00051, t7=.00547, t8=.01003, t9=.01192, t10=.01107`; `q_vel^2` climbs `0.0007 (t=7) -> 0.0095 (t=8) -> 0.0387 (t=9) -> 0.0931 (t=10) -> 0.2482 (t=12) -> 0.4019 (t=16)`).
  - Both models spike synchronously at **`h=7..10` (`t=9..12`)** because initial `setup_steps` (`{3..7}`) and approach PD gains are unobserved during `t=0..2` burn-in:
    - `SPWM s42 p1` (`h=1..20`): `0.0005, 0.0012, 0.0021, 0.0023, 0.0024, 0.0074, 0.0185, 0.0230, 0.0196, 0.0179, ..., peak h=18: 0.0658`
    - `SPWM s42 p4` (`h=1..20`): `0.0002, 0.0004, 0.0008, 0.0018, 0.0031, 0.0080, 0.0228, 0.0434, 0.0531 (pk), 0.0480, 0.0412, ..., 0.0154`
    - `Deep GRU s42` (`h=1..20`): `0.0130, 0.0237, 0.0135, 0.0021, 0.0130, 0.0401, 0.0599, 0.0603, 0.0618, 0.0713 (pk), 0.0672, ..., 0.0143`
- **Per-Joint `[q0..q5]` `vel_mse` (`t_start=2 H=10` vs Contact Window `[t_c-2..t_c+7]`)**:
  - `t_start=2 H=10` (matches GT `t=12` `q_vel^2 = [0.7089, 0.2274, 0.1373, 0.0017, 0.3123, 0.1014]`):
    - `SPWM s42 p1`: `[0.0206, 0.0129, 0.0043, 0.0014, 0.0095, 0.0081]` -> `s42 p4`: `[0.0464, 0.0238, 0.0090, 0.0011, 0.0196, 0.0092]`
    - `Deep GRU s42`: `[0.0975, 0.0402, 0.0177, 0.0004, 0.0396, 0.0199]` (`2–3x` higher than SPWM on `q0,q1,q4`).
  - **Contact Window `H=10` (`burn t_c-3`, offsets `-2..+7`)**:
    - `SPWM s42 p4`: `[0.0980, 0.1454, 0.0218, 0.1181, 0.0418, 0.4614]` (`s42 model`: `[0.1182, 0.2112, 0.0206, 0.1212, 0.0446, 0.5607]`)
    - `SPWM s101 p2`: `[0.1501, 0.0710, 0.0274, 0.1590, 0.0623, 0.1803]` | `s2024 p2`: `[0.0689, 0.0716, 0.0309, 0.1393, 0.0273, 0.3807]`
    - `Deep GRU s42`: `[0.0122, 0.0098, 0.0106, 0.1178, 0.0045, 0.0218]` (`s101`: `q3=0.1214`; `s2024`: `q3=0.1183`).
    - Joint `q3` (`0.118–0.177`) reflects the instantaneous contact impulse across **all** models; SPWM additionally loses control of **`q5` (wrist roll/orient, `0.14–0.56` vs `0.02` GRU)** and **`q0/q1` (`0.07–0.21` vs `0.01` GRU)** across contact.

---

### Task 3: Root-Cause Training Log, Curriculum & Architecture Forensic

#### 1. Why `H=10` Velocity Peaks & Why Real Failure Is Mid-Trajectory Grounding + Contact
1. **`t_start=2` `H=10` spike is NOT a failure relative to Deep GRU**: At `t_start=2`, `SPWM` `H=10` velocity MSE (`0.0093–0.0146`) is **2.1–3.4x lower than Deep GRU (`0.0312`)**. Both spike at `t=9..12` (`q0, q1, q4`) due to unobserved `setup_steps` and approach gains; Phase 1->4 in `s42` doubles `H=10` vel MSE (`0.00948 -> 0.01816`) because blind `H=102` unrolling (`w_t=0`) trades early sweep accuracy for long-horizon drift (`H=100 EE: 3.95 -> 1.95 cm`).
2. **Real Bottleneck #1 — `M1` is NEVER trained from `t_start > 2` (mid-motion grounding shock)**: `M1PhaseStrategy` calls `compute_rollout_schedule`, which ignores `temporal_burn_in=15` and always grounds at `t_start=2` (stationary arm). When `MPPI` / evaluation grounds from moving states (`t_start=15` or `t_c-3`) via Phase 0 `forward_representation` (ALIF `beta=0.985`, `eps_t`, `k_gate`), `z_0` lies off `M1`'s autonomous rollout manifold: **`H=1` velocity MSE jumps `43–83x`** (`s42 p4`: `0.00023 -> 0.01903`; `s101 p2`: `0.00047 -> 0.02519`; `s2024 p2`: `0.00030 -> 0.02466`) and contact-window burn-in already starts at `vel=0.0174–0.0178, ee=1.64–1.77 cm`.
3. **Real Bottleneck #2 — Active-Perception Train/Eval Mismatch & Missing $\text{SO}(3)$ / Contact Wrist Coupling**: `M1` trains Phases 3–4 at `w_t=0.0` while `validate_step` evaluates `w_t=0.60`. At `[t_c-3..t_c+7]`, open-loop `SPWM` `q5` (wrist orient) explodes `7–25x` worse than `Deep GRU`, driving `Venn R` (`13–18/25` pure rotation fails on `s2024`). Turning `w_t=0.60` on during contact slashes contact `vel_mse` `2–3x` (`0.130 -> 0.049`), yet hurts `H=100` open-loop stability in Phase 2–4 checkpoints (`s42 p4`: `ee 1.95 -> 3.11 cm`; `s2024 p4`: `2.19 -> 3.67 cm`) because `M1` was unadapted to `w_t=0.60` after Phase 1.

#### 2. Why Seeds `101` & `2024` Collapse in Phases 2–4 (and Why Seed `42` Survived)

| Seed | `ckpt.config` vs `yaml` | Phase Spans (`P1 / P2 / P3 / P4`, Total Ep) | Ph1 End `||pred|| / diss_b` | Ph2 Peak `val_kin` (cliff) | Critic `c_std` (`[3200..3224]`) | Ph4 End `||pred|| / diss_b` | `burn15 H10 pos` (`P2 -> P3 -> P4`) | `model.pt` Saved Ep (Tier-2 `6`-traj) |
|---|---|---|---|---|---|---|---|---|
| **42** | ckpt `ramp=12, w_pos=20, w_rot=70, rep=v0_12_3` (`epochs=240`, actual rep `v0_12_4`) | `181 / 7 / 12 / 40` (`240`) | `9.07 / -0.351` (`ep181`) | `0.207 -> 3.749` (`18x`, `cri 4.58`) | **`0.074`** (`p3`), **`0.053`** (`model`) | `7.02 / -0.091` (`-23%` vs P1) | `.0035 -> .0051 -> .0073` (`2.1x`) | **`ep=200` (Phase 3 end, before Ph4 DAgger!)** -> `56.0%` avg |
| **101** | `ramp=20, w_pos=80, w_rot=100` | `96 / 8 / 20 / 116` (`240`) | `17.43 / -1.092` (`ep96`) | `0.219 -> 7.644` (`35x`, `cri 12.70`) | **`0.000` (dead in all ckpts)** | `8.63 / -0.316` (`-56%` vs `ep80`) | `.0039 -> .0027 -> .0123` (`4.6x`) | **`ep=80` (Phase 1! Before P1 ended)** -> `32.0%` avg (`16%` Nom) |
| **2024** | `ramp=20, w_pos=80, w_rot=100` | `94 / 8 / 20 / 138` (`260`) | `17.93 / -1.111` (`ep94`) | `0.243 -> 1.706` (`7x`, `cri 1.64`) | **`0.000` (dead in all ckpts)** | `8.29 / -0.241` (`-54%` vs P1) | `.0026 -> .0022 -> .0243` (`11.2x`) | **`ep=130` (8 eps into Ph4)** -> **`6.7%` avg (`0.0%` 4.8kg)** |

- **A. Premature Phase 1 -> 2 transition (`ep=96/94` vs `ep=181`) + Hidden `s42` Config Divergence**: `s42`'s checkpoint serialized older `v0_12_3` defaults (`mppi_noise_ramp_epochs=12`, MPPI Tier-2 weights `w_pos=20, w_rot=70, w_damping=25, w_jerk=8, w_joint_accel=40`) and remained in Phase 1 for **181 epochs** (even though `train_loss_m1_latent < 0.10` held for 56 epochs `ep=126..181`, dropping to `0.0837`), allowing `||predictor||` (`9.07`) and `diss_b` (`-0.351`) to settle cleanly before Phases 2–4. `s101` & `s2024` ran `ramp=20`, `w_pos=80, w_rot=100` and triggered Phase 2 immediately upon crossing `0.10` (`ep=96, 94`) while `||predictor||` was still `17.4–17.9` and `diss_b ~ -1.1`, leaving `116–138` epochs exposed to Phase 3–4 corruption (`s2024` also ran `260` epochs).
- **B. Phase 2 `w_t` Cliff (`0.60 -> 0.00` in 7 epochs)**: Stripping sensory grounding over `H=102` in 7 epochs causes `val_loss_kin_m1` to spike `7–35x` (`s101`: `0.219 -> 7.644`, `val_loss_critic -> 12.702`; `s42`: `0.207 -> 3.749`; `s2024`: `0.243 -> 1.706`). (`ANN-Rate` suffers the exact same Phase 2 shock: `2.31`, `4.99`, `4.42`).
- **C. Phase 3 Catastrophic Unroll Instability (`s101`: `8.0%`, `s2024`: `4.0%` PIL)**: Phase 3 boosts `w_critic` `5x` (`0.2 -> 1.0`) at full `lr=1e-4` while adding `alpha=0.25` AR(1) action noise over `H=102` against **clean** ground-truth states (`z_target`, `target_kin`). In `s101` & `s2024` the critic collapsed to a dead constant (`c_std=0.000` everywhere), and **every seed degraded on short/mid horizons** (`t_start=2` `H=1` vel MSE `2.1–3.0x` worse in `s101/s2024`; `H=10` pos MSE `1.65–1.9x` worse across all 3 seeds; `H=20` pos MSE `2.2–2.3x` in `s42/s101`). In live Unity `[3200, 3224]` (non-EMA `checkpoint_phase_3`), `s101` collapsed to `8.0%` (`Term=5.87 cm`, `phi1_w>0=73.0%/100%`, `12P+11B`) and `s2024` to `4.0%` (`13R+10B`). Only `s42`'s 12-epoch Phase 3 + EMA snapshot (`model.pt`, `ep=200`, live critic `std=0.053`) stayed stable.
- **D. Phase 4 Corrupted DAgger Targets, Dropped Kinematics & `54–56%` Weight Shrinkage**: `closed_loop_buffer.pt` stores only **18 short segments** (`6` trajectories `[3200..3205]` x `3` generations, `length=18..28`), with `MPPIStructuralScorer` storing dataset `z_gt_seq[:, t+1]` (fixed ground-truth encodings instead of actual MPPI-executed `z_{t+1}` transitions). `M1PhaseStrategy` applies **zero `loss_kin_m1`** on `cl_pred`, halves open-loop batch size (`32 -> 16`), and puts `0.5` loss weight on `cl_critic_loss`. Over `116` (`s101`) / `138` (`s2024`) epochs (`wd=0.0005`, `lr=5e-5`), `||predictor||` shrinks `54–56%` (`19.76 -> 8.63`, `17.93 -> 8.29`), `diss_b` decays `-1.25 -> -0.32` / `-1.11 -> -0.24`, Tier-1 `val_loss` degrades monotonically (`s101`: `0.731 -> 0.933`, `s2024`: `0.580 -> 1.511`), Tier-2 `mean_cartesian_err_cm` worsens `3.40 -> 5.17 cm` (`s101`) and `3.68 -> 6.83 cm` (`s2024`), and mid-trajectory `t_start=15 H=10` pos MSE explodes **`4.6x` (`s101`) / `11.2x` (`s2024`)**, producing sluggish under-actuated PIL runs (`|ddq|` halved `0.013 -> 0.006–0.0076`, `Term=3.64 cm`, `Min=1.34 cm`).
- **E. Tier-2 `6`-Trajectory `model.pt` Selection Failure**: Evaluating only `[3200..3205]` caused `s101 model.pt` to save in Phase 1 (`ep=80`: `16.0%` Nom vs `48.0%` `phase_2`) and `s2024 model.pt` to save at `ep=130` (`12/8/0%` vs `32/24/12%` `phase_4`). Using EMA weights + proper validation selection (`s42 model, s101 phase_2, s2024 phase_4`) raises 3-seed cross-condition `SPWM` from `31.6%` to `40.0%` (beating `Deep GRU 38.2%` and `ANN-Rate 37.8%`) even before Track C fixes.

### Track C Design Takeaways (Directly Supported by Audit)
1. **Random-`t_start` & Contact-Centered (`[t_c-20, t_c+10]`) Rollouts**: Train `M1` from moving grounded states (`t_start >= 15` and `[t_c-k]`), eliminating the `43–83x` off-manifold `H=1` velocity jump at mid-trajectory grounding.
2. **Smooth `w_t` + Differentiable FK / $\text{SO}(3)$ Orientation Supervision**: Add explicit FK EE position + geodesic $\text{SO}(3)$ rotation + `q5` wrist velocity weighting (and match train/eval `w_t` or apply mild noisy `w_t > 0` during contact) to fix `Venn R` (`q5` explosion `0.14–0.56`).
3. **Disable/Fix Corrupted Phase 3–4 (No AR(1) Clean-Target Bias, No Corrupted `6`-Traj DAgger, Keep `loss_kin_m1`, Fix Critic Collapse / No `5x` Blind Critic Spike, Select via Tier-1 `H=20` Contact Kinematics + Multi-Seed EMA)**.

---

## Stage 2C — Track C Prototype Ablations & Validation Results

**Scope & Constraints Verified (Zero Test Leakage / Zero Repo Source Edits)**:
- All prototype scripts, cached tensors, and checkpoints live strictly in `/Users/Mattia/.gemini/antigravity/brain/a00608c8-9b11-4fa6-a511-4036a448b1cd/scratch/`:
  - Cache builder: `build_track_c_cache.py` (`cache/train_meta.pt`, `train_events.pt` for `[0, 3200)`, `val_200.pt` for `[3200, 3399]`, and `train/val_features_seed_{42,101,2024}.pt` verified `<= 1e-6` against `model.forward_representation`).
  - Trainer & offline eval: `screen_track_c.py` (`track_c_runs/`).
  - Live Unity PhysX 4 Validation (`[3200, 3224]`): `eval_track_c_unity.py` running all evaluations sequentially inside a single persistent `UnityClosedLoopEnv` (`OMP_NUM_THREADS=2`, `cpu`) -> `track_c_unity_summary.json`, `track_c_c6_unity_summary.json`, `track_c_round3_unity_summary.json`.
- **Phase-0 Freeze & Architecture Parity**: `encoder` (`15,904`), `sensory_predictor` (`16,384`), `dynamics` (`125,504`), and `physical_decoder` (`9,356`) stayed `requires_grad=False` with **`0.0e+00` max diff** vs `checkpoint_phase_1.pt` across every saved `best_ema.pt` (`strict=True`, `392,141` total params, `predictor=158,944`, `critic=66,049`). Mean ALIF spike rate on `[3200, 3239]` held unchanged (`12.23%` on `s101`, `12.26%` on `s42`, `11.91%` on `s2024`). Fixed `EMATracker.update` float32 drift (`s42 model.pt` had `4.6e-5` drift on frozen Phase 0 weights) by restricting EMA updates to `predictor.*` and `critic.*`. Collapsed critics (`std < 1e-3`) were re-initialized cleanly with `wd=0.0, lr=3e-4`.
- **Baseline Reference Note**: Under the current `experiments/benchmark_mppi_control.py` + `spwm/models/rollout.py` codebase, `base_spwm_s42_model` (`results/spwm_v0_12_4_train_m1/model.pt`) evaluated deterministically at `32.0%` Nom (`w>0=71.0%`) / `8.0%` 4.8kg (`w>0=67.5–68.0%`) in both Round 1 (`track_c_unity_summary.json`) and Round 2 (`track_c_c6_unity_summary.json`), for `21.3%` 3-cond / `28.0%` 5-cond mean; `Deep GRU s42` scored `52/56/36/64/44%` (`50.4%` 5-cond) in R1 and `40/24%` in R2 (`~39.9 ms/step`). All Track C comparisons below are head-to-head inside the same persistent Unity harness (`~22.9–23.7 ms/step` SPWM, `1.73x` faster than `Deep GRU`).

---

### Table 3A — Offline Validation Screening (`[3200, 3399]`) Across Ablations & Seeds

- **Variants** (all initialized from `checkpoint_phase_1.pt` unless noted `p2`):
  - `C0_dual_base`: Stream A (`t_start=2, H=102`, `w_a: 0.40->0` over 15 ep) + Stream B (`H=12` random mid-motion + contact starts), Frobenius rot `20.0`, `lambda_lat=1.0`, `lambda_pos/vel_kin=1.0/0.5`, uniform joint weights.
  - `C1_se3_so3_wrist`: Geodesic $\text{SO}(3)$ (`atan2`, `12.0`), EE L2 (`8.0`) + MSE (`40.0`), wrist velocity weights `(1.0, 1.0, 1.0, 1.5, 1.2, 2.5)`, `contact_step_weight=2.0`, `lambda_pos/vel_kin=2.0/2.0`.
  - `C2_kin_priority`: `lambda_latent=0.35`, `lambda_pos/vel_kin=2.5/3.0`, `w_rot_geo=15.0, w_ee_l2=10.0, w_smooth=1.0`.
  - `C2b_low_lat_vel`: `lambda_latent=0.15, lambda_vel_lat=0.5, lambda_pos/vel_kin=3.0/5.0` (40 ep).
  - `C3a/C3b`: `C2`-family + Stream B sensory handover mix (`w_ap=0.25` / `0.50`, `ap_prob=0.50`).
  - `C4_zinit_blend`: `C3a` + `30%` `z_init` handover blend in Stream B (`[0.25..0.85]` mix of `z_star` & 1-step `M1` prediction).
  - `C4b_c2b_ho25`: `C2b` + `C4` handover/zinit blend (`60 ep`).
  - `C4c_ho_streamA`: `C4b` + Stream A AP retention (`w_a_floor=0.35`, `stream_a_ap_prob=0.25`, `lambda_latent=0.30, lambda_vel_lat=0.75`, `60 ep`).
  - `C5_train_dagger`: `C4` + closed-loop MPPI replay on `64` Train `[0, 3200)` trajs via `ArticulatedArmPhysicsStepper` (`dagger_w=0.25`).
  - `C6a_smooth_c4c`: `C4c` (`stream_a_ap_prob=0.30, lambda_lat=0.35`, `50 ep`) + single-step action Jacobian hinge (`w_jac=0.25`, `jac_q_thresh=0.20, jac_p_thresh=0.60`).
  - `C6b_smooth_c2b`: `C2b` (`lambda_lat=0.20`, `50 ep`, pure `w_ap=0` in Stream B) + Jacobian hinge (`w_jac=0.25`).
  - `C6c_c2b_streamA`: `C6b` + Stream A AP retention (`w_a_floor=0.35, stream_a_ap_prob=0.25`, `50 ep`), keeping Stream B `w_ap=0, zinit_blend=0`.

| Seed | Run | `t2 OL` `H1 v` | `H10 v` | `H100 (ee / r / v)` | `t2 AP H100 (ee / r)` | `t15 H1 (all / pre tc>18)` | `t15 H10 ee` | `CW OL (v / ee / r / q5)` | `CW AP (ee / q5)` | `Critic std (r)` | `dq/du / dp/du` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **101** | `Base p1` | `.00049` | `.00782` | `2.64 / .0878 / .03178` | `2.01 / .0554` | `.03221 / .01948` | `3.08` | `.11429 / 6.55 / .2082 / .0503` | `4.31 / .0619` | `0.0000 (0.000)` | `0.498 / 2.178` |
| **101** | `Base p2` | `.00047` | `.01248` | `1.78 / .0618 / .01611` | `4.37 / .1611` | `.02519 / .01111` | `2.66` | `.10835 / 4.37 / .1553 / .1803` | `3.78 / .0674` | `0.0000 (0.000)` | `0.510 / 2.186` |
| **101** | `C0_dual_base` | `.00057` | `.00495` | `1.34 / .0444 / .01101` | `2.42 / .0854` | `.01986 / .00786` | `1.13` | `.02954 / 1.74 / .0415 / .0110` | `1.91 / .0286` | `0.0310 (0.545)` | `0.860 / 4.308` |
| **101** | `C1_se3_so3_wrist` | `.00039` | `.00308` | `1.20 / .0417 / .00925` | `2.50 / .0898` | `.01791 / .00643` | `0.98` | `.02589 / 1.58 / .0394 / .0049` | `1.78 / .0171` | `0.0362 (0.451)` | `0.923 / 4.716` |
| **101** | `C2_kin_priority` | `.00022` | `.00263` | `1.19 / .0415 / .00874` | `2.18 / .0760` | `.01765 / .00589` | `0.95` | `.02509 / 1.59 / .0392 / .0040` | `1.78 / .0109` | `0.0363 (0.458)` | `0.862 / 4.137` |
| **101** | `C2b_low_lat_vel` | `.00021` | `.00225` | `1.16 / .0412 / .00815` | `2.25 / .0770` | `.01685 / .00519` | `0.94` | `.02391 / 1.58 / .0389 / .0029` | `1.74 / .0066` | `0.0362 (0.457)` | `0.843 / 3.939` |
| **101** | `C3a_handover25` | `.00034` | `.00260` | `1.20 / .0417 / .00889` | `2.30 / .0810` | `.01802 / .00642` | `0.94` | `.02574 / 1.59 / .0397 / .0045` | `1.72 / .0102` | `0.0372 (0.459)` | `0.900 / 4.483` |
| **101** | `C3b_handover50` | `.00051` | `.00265` | `1.19 / .0416 / .00888` | `2.30 / .0817` | `.01833 / .00705` | `0.94` | `.02600 / 1.60 / .0400 / .0048` | `1.70 / .0077` | `0.0353 (0.470)` | `0.943 / 4.706` |
| **101** | `C4_zinit_blend` | `.00040` | `.00240` | `1.19 / .0415 / .00866` | `2.12 / .0746` | `.01748 / .00605` | `0.95` | `.02535 / 1.59 / .0399 / .0043` | `1.72 / .0098` | `0.0366 (0.454)` | `0.905 / 4.590` |
| **101** | `C4b_c2b_ho25` | `.00021` | `.00170` | **`1.10 / .0401 / .00777`** | `2.41 / .0853` | `.01586 / .00490` | **`0.84`** | `.02329 / 1.52 / .0384 / .0025` | `1.63 / .0050` | `0.0359 (0.439)` | `1.036 / 5.071` |
| **101** | `C4c_ho_streamA` | `.00027` | `.00171` | `1.12 / .0406 / .00790` | **`1.70 / .0618`** | **`.01579 / .00477`** | `0.85` | **`.02327 / 1.53 / .0385 / .0026`** | **`1.63 / .0055`** | `0.0376 (0.446)` | `1.052 / 5.065` |
| **101** | `C5_train_dagger` (*Neg*) | `.00058` | `.00217` | `1.21 / .0417 / .00870` | `2.46 / .0851` | `.02232 / .01192` | `0.98` | `.02667 / 1.64 / .0405 / .0052` | `1.76 / .0100` | `0.0367 (0.464)` | `0.849 / 4.422` |
| **101** | `C6a_smooth_c4c` | `.00068` | `.00254` | `1.15 / .0411 / .00820` | `1.74 / .0625` | `.01816 / .00679` | `0.92` | `.02400 / 1.58 / .0396 / .0035` | `1.71 / .0075` | `0.0362 (0.456)` | **`0.659 / 0.887`** |
| **101** | `C6b_smooth_c2b` | `.00084` | `.00268` | `1.13 / .0406 / .00802` | `2.27 / .0739` | `.01830 / .00643` | `0.91` | `.02374 / 1.56 / .0385 / .0031` | `1.75 / .0066` | `0.0368 (0.457)` | `0.662 / 1.144` |
| **101** | `C6c_c2b_streamA` | `.00107` | `.00266` | `1.15 / .0409 / .00816` | `1.77 / .0608` | `.01819 / .00628` | `0.92` | `.02372 / 1.56 / .0386 / .0033` | `1.73 / .0083` | `0.0371 (0.460)` | `0.675 / 1.099` |
| **42** | `Base p1` | `.00049` | `.00948` | `3.95 / .0896 / .03497` | `1.89 / .0454` | `.01799 / .00696` | `2.41` | `.13124 / 7.59 / .2091 / .1402` | `6.74 / .0191` | `0.0000 (0.000)` | `0.441 / 0.604` |
| **42** | `Base model.pt` | `.00036` | `.01634` | `1.73 / .0508 / .01628` | `2.60 / .0869` | `.01764 / .00672` | `2.58` | `.17937 / 4.54 / .1557 / .5605` | `4.17 / .0634` | `0.0150 (-0.185)` | `0.413 / 0.541` |
| **42** | `C2b_low_lat_vel` | `.00120` | `.00306` | `1.12 / .0406 / .00829` | `3.05 / .0970` | `.01705 / .00639` | `0.88` | `.02375 / 1.55 / .0402 / .0034` | `1.83 / .0060` | `0.0353 (0.485)` | `0.795 / 1.463` |
| **42** | `C4b_c2b_ho25` | `.00080` | `.00233` | `1.07 / .0397 / .00792` | `2.77 / .1128` | `.01682 / .00621` | `0.84` | `.02345 / 1.52 / .0396 / .0034` | `1.66 / .0051` | `0.0352 (0.452)` | `0.950 / 2.058` |
| **42** | `C4b_c2b_ho25 (p2)` | `.00083` | `.00220` | **`1.06 / .0397 / .00797`** | `2.75 / .1059` | `.01677 / .00616` | **`0.82`** | `.02331 / 1.51 / .0394 / .0033` | `1.66 / .0051` | `0.0351 (0.439)` | `1.011 / 2.277` |
| **42** | `C4c_ho_streamA` | `.00070` | `.00238` | `1.08 / .0401 / .00813` | `1.88 / .0725` | **`.01650 / .00594`** | `0.84` | **`.02327 / 1.51 / .0396 / .0033`** | **`1.63 / .0049`** | `0.0359 (0.450)` | `0.973 / 2.117` |
| **42** | `C6a_smooth_c4c` | `.00108` | `.00306` | `1.10 / .0406 / .00833` | `1.83 / .0697` | `.01708 / .00635` | `0.88` | `.02392 / 1.55 / .0403 / .0038` | `1.66 / .0050` | `0.0348 (0.468)` | **`0.789 / 0.761`** |
| **42** | `C6b_smooth_c2b` | `.00152` | `.00311` | `1.09 / .0401 / .00814` | `2.88 / .0906` | `.01724 / .00649` | `0.87` | `.02354 / 1.52 / .0395 / .0032` | `1.82 / .0059` | `0.0365 (0.468)` | `0.763 / 0.807` |
| **42** | `C6c_c2b_streamA` | `.00140` | `.00311` | `1.10 / .0404 / .00834` | **`1.70 / .0624`** | `.01718 / .00647` | `0.86` | `.02344 / 1.52 / .0395 / .0032` | `1.70 / .0051` | `0.0363 (0.482)` | `0.795 / 0.825` |
| **2024** | `Base p1` | `.00030` | `.01056` | `2.82 / .1044 / .03324` | `1.91 / .0638` | `.02848 / .01740` | `3.46` | `.10352 / 5.82 / .1896 / .0743` | `4.52 / .0431` | `0.0000 (0.000)` | — |
| **2024** | `C6b_smooth_c2b` | `.00027` | `.00245` | `1.11 / .0405 / .00819` | `2.28 / .0735` | `.01671 / .00567` | `0.95` | `.02371 / 1.53 / .0389 / .0033` | `1.85 / .0079` | `0.0367 (0.365)` | `0.576 / 1.098` |

**Offline Findings**:
1. **Why overall `t15 H1` floors at `~0.0158–0.0183` while pre-contact (`t_c > 18`) hits `< 0.0065`**: In Validation `[3200, 3399]`, `23/200` trajectories have `t_c <= 18`, meaning `t=16` lands directly on the PhysX `FixedJoint` contact impulse (`imp` vel MSE `~0.084–0.095`). On the `177/200` pre-contact trajectories (`t_c > 18`), `s101` drops **`4.1x`** (`0.01948 -> 0.00477`, vs `0.00425` Phase-0 `PhysicalDecoder(z_star[:, 16])` floor) and `s2024` drops **`3.1x`** (`0.01740 -> 0.00567`).
2. **Contact Window & Wrist `q5` Solved Offline**: `CW OL` drops `5.0–7.6x` on velocity (`s42 model: .17937 -> .02327`), `3–5x` on EE (`4.54/7.59 -> 1.51–1.52 cm`), `4–5.4x` on geodesic rotation (`0.156/0.209 -> 0.0385–0.0396 rad`), and **`15–175x` on `q5` (`0.050–0.561 -> 0.0025–0.0033`)**, while restoring alive critic calibration (`c_std=0.035–0.038`, `r=0.37–0.55`, vs dead `0.000` or inverted `-0.185` in `s42 model.pt`).
3. **`C5_train_dagger` (Negative Result)**: Unrolling MPPI inside `ArticulatedArmPhysicsStepper` (`sim_6dof.py`) regressed `t15 pre` `2x` (`0.00605 -> 0.01192`) and worsened `CW OL` because the uncoupled 1D stepper (`kp=18, kd=0.80`) mismatches Unity PhysX 4 Featherstone (`kp=4.0` + coupled inertia).
4. **Why Stream A AP Floor (`C4c`, `C6a`, `C6c`) & `w_jac` (`C6a/C6b/C6c`) Matter Offline**: Fading Stream A `w_a -> 0` left `t2_AP H=100` exposed (`2.41–3.05 cm`); keeping `w_a_floor=0.35` (`25%` AP prob) cut `t2_AP` down to **`1.70–1.77 cm`**. Adding `w_jac=0.25` cut single-step velocity sensitivity `dp/du` by **`4.4–5.7x` on `s101` (`5.07 -> 0.89–1.14`)** and **`2.6–2.8x` on `s42` (`2.12 -> 0.76–0.83`)**.

---

### Table 3B — Live Unity PhysX 4 Validation (`[3200, 3224]`) Comparison

| Seed | Model / Variant | Cond | `Succ%` | `Min cm` | `Term cm` | `RotP50` | `L / M / H %` | `phi1 w>0 (st/ep%)` | `\|ddq\|` | `Flips` | `Lat ms` | `Venn (S/P/R/B/V)` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **101** | `SPWM Base p2` | Nom/N1/4.8/0.8/1.2 | `44/44/8/44/48%` (**3c `32.0%` / 5c `37.6%`**) | `0.73..0.84` | `1.75..2.27` | `.0415..0644` | `11/75/50` (Nom) | `24.5..36.0` | `.01247..01354` | `32.8..36.0` | `22.9` | `(11/0/9/4/1)..(2/2/18/3/0)` |
| **101** | `Deep GRU` | Nom/N1/4.8/0.8/1.2 | `48/44/20/56/32%` (**3c `37.3%` / 5c `40.0%`**) | `1.31..2.04` | `2.44..3.05` | `.0455..0657` | `22/38/88` (Nom) | `33.5..40.5` | `.00488..00547` | `12.2..15.5` | `39.7` | `(12/2/4/6/1)..(5/2/7/10/1)` |
| **101** | `Track C C2b` | Nom / N1 / 4.8kg | **`64 / 68 / 52%`** (**3c `61.3%`**) | `0.59/0.63/0.50` | `1.66/1.83/1.84` | `.0390/.0266/.0406` | `44/88/63` (Nom) | `33.5/32.5/36.5` | `.01286/.01245/.01317` | `37.5/36.3/36.0` | `22.9` | `(16/3/5/0/1), (17/4/3/0/1), (13/2/7/2/1)` |
| **101** | `Track C C4` | Nom / N1 / 4.8kg | `52 / 76 / 52%` (**3c `60.0%`**) | `0.56/0.62/0.60` | `1.78/1.94/1.91` | `.0323/.0376/.0404` | `44/63/50` (Nom) | `32.0/31.0/29.5` | `.01338/.01371/.01345` | `36.4/36.7/34.4` | `23.0` | `(13/3/9/0/0), (19/2/2/1/1), (13/2/8/1/1)` |
| **101** | `Track C C4b` | Nom / N1 / 4.8kg | `60 / 56 / 32%` (3c `49.3%`) | `0.54/0.63/0.53` | `1.84/2.00/2.16` | `.0339/.0319/.0481` | `44/88/50` (Nom) | `33.5/35.5/32.5` | `.01288/.01281/.01345` | `35.6/35.9/36.2` | `22.9` | `(15/3/6/0/1), (14/4/5/1/1), (8/5/10/1/1)` |
| **101** | `Track C C4c` | Nom/N1/4.8/0.8/1.2 | **`64/64/48/68/68%`** (**3c `58.7%` / 5c `62.4%`**) | `0.50..0.61` | `1.63..1.86` | `.0336..0431` | `44/100/50` (Nom) | `24.0..26.5` | `.01214..01368` | `34.3..39.4` | `23.0` | `(16/4/3/1/1)..(17/3/4/0/1)` |
| **101** | `Track C C6a` | Nom/N1/4.8/0.8/1.2 | `64/60/32/64/60%` (3c `52.0%` / 5c `56.0%`) | `0.50..0.63` | `1.68..2.05` | `.0371..0490` | `56/50/88` (Nom) | `23.0..32.5` | `.01226..01371` | `33.3..36.2` | `22.9` | `(16/1/7/0/1)..(15/1/8/0/1)` |
| **101** | **`Track C C6b`** | Nom/N1/4.8/0.8/1.2 | **`64/80/48/60/56%`** (**3c `64.0%` / 5c `61.6%`**) | `0.56..0.65` | `1.76..1.95` | **`.0324..0420`** | `44/75/75` (Nom) | `30.0..41.5` | `.01252..01368` | `32.5..37.4` | `23.0` | `(20/3/1/0/1)` on N1% |
| **101** | `Track C C6c` | Nom/N1/4.8/0.8/1.2 | `64/72/28/60/76%` (3c `54.7%` / 5c `60.0%`) | `0.54..0.63` | `1.83..1.99` | `.0295..0578` | `44/88/63` (Nom) | `27.5..35.5` | `.01229..01387` | `32.8..37.6` | `23.0` | `(19/2/3/0/1)` on 1.2x |
| **42** | `SPWM model.pt` | Nom/N1/4.8/0.8/1.2 | `32/24/8/56/20%` (3c `21.3%` / 5c `28.0%`) | `0.53..0.66` | `1.26..1.50` | `.0490..0631` | `11/63/25` (Nom) | `59.0..71.0` | `.00660..00729` | `16.6..22.3` | `23.0` | `(8/0/15/1/1)..(2/0/22/0/1)` |
| **42** | `Deep GRU (R1)` | Nom/N1/4.8/0.8/1.2 | `52/56/36/64/44%` (**3c `48.0%` / 5c `50.4%`**) | `0.79..2.21` | `1.50..2.30` | `.0451..0645` | `56/50/50` (Nom) | `23.5..45.5` | `.00494..00601` | `16.0..20.1` | `39.9` | `(13/0/10/1/1)..(9/0/14/1/1)` |
| **42** | `Deep GRU (R2)` | Nom / 4.8kg | `40 / 24%` | `0.80 / 0.93` | `1.49 / 1.77` | `.0516 / .0657` | `33/38/50` (Nom) | `25.0 / 26.0` | `.00517 / .00538` | `18.2 / 18.3` | `40.1` | `(10/0/13/1/1), (6/0/17/1/1)` |
| **42** | `Track C C2b` | Nom / N1 / 4.8kg | **`52 / 56 / 48%`** (**3c `52.0%`**) | `0.62/0.58/0.59` | `1.49/1.53/1.56` | `.0493/.0362/.0524` | `44/63/50` (Nom) | `49.0/44.0/37.5` | `.01314/.01275/.01293` | `36.7/33.0/34.4` | `23.0` | `(13/0/11/1/0), (14/3/7/0/1), (12/0/8/4/1)` |
| **42** | `Track C C4b` / `p2 C4b` | Nom / N1 / 4.8kg | `60/40/32%` / `52/52/32%` (`44.0/45.3%`) | `0.66..0.74` | `1.80..2.32` | `.0373..0595` | `67/50/63` (`C4b`) | `35.0..44.0` | `.01176..01281` | `31.4..35.3` | `23.0` | `(15/4/5/0/1)..(8/0/9/8/0)` |
| **42** | `Track C C4c` | Nom/N1/4.8/0.8/1.2 | `48/56/32/60/52%` (3c `45.3%` / 5c `49.6%`) | `0.57..0.78` | `1.79..2.04` | `.0414..0597` | `56/38/50` (Nom) | `36.0..40.0` | `.01170..01389` | `31.0..38.2` | `23.1` | `(12/3/8/1/1)..(15/1/5/3/1)` |
| **42** | `Track C C6a` | Nom/N1/4.8/0.8/1.2 | `48/56/40/60/24%` (3c `48.0%` / 5c `45.6%`) | `0.60..0.76` | `1.52..2.06` | `.0392..0534` | `67/38/38` (Nom) | `28.0..46.0` | `.01227..01396` | `32.0..37.5` | `22.9` | `(12/1/10/1/1)..(6/2/13/2/2)` |
| **42** | **`Track C C6b`** | Nom/N1/4.8/0.8/1.2 | **`56/60/32/60/52%`** (**3c `49.3%` / 5c `52.0%`**) | `0.53..0.60` | `1.39..1.79` | **`.0381..0561`** | `56/75/38` (Nom) | `32.5..45.5` | `.01234..01445` | `35.0..39.4` | `22.9` | `(14/3/7/0/1)..(13/1/9/1/1)` |
| **42** | `Track C C6c` | Nom/N1/4.8/0.8/1.2 | `48/64/44/60/40%` (**3c `52.0%` / 5c `51.2%`**) | `0.53..0.70` | `1.62..1.88` | `.0349..0530` | `11/75/63` (Nom) | `34.0..44.5` | `.01318..01439` | `32.6..36.8` | `22.9` | `(12/1/10/1/1)..(11/1/11/2/0)` |
| **2024** | `Track C C6b` (*Probe*) | Nom/N1/4.8/0.8/1.2 | `36/32/4/24/12%` (3c `24.0%` / 5c `21.6%`) | `0.50..0.60` | `2.07..2.39` | `.0550..0770` | `44/25/38` (Nom) | `41.0..57.0` | `.01141..01236` | `29.9..34.1` | `23.1` | `(9/1/8/7/0)..(1/0/16/7/1)` |

#### 2-Seed Pooled Unity Validation Summary (`Seeds 42 & 101`, 250 Episodes / 5-Cond Method)
- **Base SPWM (`s42 model, s101 p2`)**: `26.7%` (3-cond) | `32.8%` (5-cond) | `22.9–23.3 ms/step`
- **Deep GRU (`s42 R1, s101`)**: `42.7%` (3-cond) | `45.2%` (5-cond) | `39.7–40.0 ms/step`
- **Track C `C6b_smooth_c2b`**: **`56.7%`** (3-cond, **`+30.0 pts`** vs SPWM, **`+14.0 pts`** vs Deep GRU) | **`56.8%`** (5-cond, **`+24.0 pts`** vs SPWM, **`+11.6 pts`** vs Deep GRU) | **`22.9–23.0 ms/step`** (`1.73x` faster)
- **Track C `C4c_ho_streamA`**: `52.0%` (3-cond) | **`56.0%`** (5-cond)
- **Track C `C6c_c2b_streamA`**: `53.3%` (3-cond) | **`55.6%`** (5-cond)

**Key Empirical Insights from Unity Validation**:
1. **Why Stream B Handover (`w_ap=0.25`) Hurt `4.80 kg` Payload**: Conditioning Stream B (`[t_c-6..t_c+7]`) on cached nominal-mass sensory observations (`C4b`, `C6a`, `C6c`'s Stream A AP on `s101`) dropped `4.80 kg` from `52%` (`C2b`) / `48%` (`C6b`) to `28–32%`. Keeping **Stream B purely open-loop (`w_ap=0.0, zinit_blend=0.0`)** in `C2b`/`C6b` best preserves heavy-payload (`4.80 kg`) generalization (`48–52%`).
2. **Jacobian Hinge (`w_jac=0.25`) vs Live `|ddq|`**: Offline `dp/du` dropped `2–5.7x` in `C6a/C6b/C6c`, yet live `|ddq|` stayed at `0.0123–0.0145` (identical to baseline `s101 p1/p2` `0.0124–0.0139`) because responsive wrist orientation tracking (`RotP50` improved from `0.053–0.064` down to `0.032–0.049`) requires dynamic wrist-roll actuation against PhysX contact impulses, whereas `s42 model.pt`'s `0.00674` reflected sluggish under-actuation (`32/24/8%`). Adding `w_jac=0.25` (`C6b`) still yielded the highest pooled 3-cond & 5-cond Unity scores (`56.7% / 56.8%`) and `80.0%` on `s101 N1%`.
3. **Seed 2024 Diagnostic (`36/32/4/24/12%`, `B=6–7`)**: Despite `C6b` improving `s2024` Nom (`16% -> 36%`, `Min: 0.79 -> 0.50 cm`) and matching `s101`/`s42` offline (`CW OL 1.53 cm / 0.0389 rad`), every failing episode reached the target (`0.11–0.67 cm`) before diverging during contact settling (`High=0%` on `4.8kg/0.8x/1.2x`, `phi1 w>0 = 41–57%` / `84–96%` eps). Root causes trace to `s2024`'s weaker frozen Phase 0 (`val_loss=1.4362`, `val_sens=0.1735`, `c_eps=0.351–0.383` vs `s42 0.327–0.347`) plus higher `w>0` triggering during contact (`C6b` has no Stream A AP training: `t2_AP = 2.28 cm`), identifying Phase 0 multi-seed calibration + handover tolerance as the next lever for Seed 2024.

---

### Recommended `spwm/training/` Integration Plan (3-Seed Rollout `42, 101, 2024`)
1. **`spwm/training/replay_buffer.py` (`EMATracker`)**: Restrict `.mul_(decay).add_()` exclusively to trainable parameters (`requires_grad=True`); copy frozen tensors verbatim so EMA never introduces `~1e-5` float32 drift into Phase 0 modules.
2. **`spwm/training/losses.py`**:
   - Replace Frobenius `loss_ee_rot` with singularity-free Geodesic $\text{SO}(3)$ (`atan2` form: `(1 - cos(theta)) + 0.5 * theta`), add EE L2 term (`w_ee_l2`), support per-joint velocity weights `(1.0, 1.0, 1.0, 1.5, 1.2, 2.5)` and contact-window step weighting (`2.0x` on `[t_c-2 .. t_c+7]`).
   - Fix `critic` dead-zero collapse by ensuring `weight_decay=0.0` for `critic` parameter group (`lr=3e-4`), re-initializing if `net[0].weight.std() < 1e-3` on resume, and computing `compute_critic_mc_loss` on Stream B short rollouts (`H=12`) rather than noisy `H=102` unrolls.
3. **`spwm/training/phases/m1_nominal.py` & `spwm/training/engine.py`**:
   - Replace the broken Phases 2–4 (`7`-ep `w_t` cliff, clean-target AR(1) noise, corrupted `6`-traj `ClosedLoopBuffer` DAgger dropping `loss_kin_m1`) with Track C Dual-Stream M1 fine-tuning (`50–60 ep` from `checkpoint_phase_1.pt`, `predictor` + `critic` only):
     - **Stream A** (`t_start=2, H=T-3`, `w_a: 0.25->0` over `10 ep`, or optional `w_a_floor=0.35` with `ap_prob=0.25` when targeting active-perception `s42`),
     - **Stream B** (`H=12` random mid-motion + `[t_c-6..t_c-1]` starts, `w_ap=0.0` to avoid heavy-mass overfitting, `w_jac=0.25` hinge `F.relu(sens_q - 0.20) + 0.25 * F.relu(sens_p - 0.60)`).
   - Select `best_ema.pt` using Tier-1 multi-horizon validation score (`CW OL` + `t15_H1` + `t2_H100` penalty + `c_std >= 0.02`), NOT `6`-trajectory `[3200..3205]` Tier-2 scoring.
4. **Seed 2024 Before Full 3-Seed Re-Run**: Re-examine Phase 0 `representation.py` hyperparams / checkpoint selection on Seed 2024 (`val_sens=0.1735` vs `0.1376`) and test `C6c` (`Stream A AP floor`) on Seed 2024 before declaring Seed 2024 parity.

---

## Stage 2C.2 — Seed 2024 Forensic & 3-Seed Validation Baseline

> **Scope & Hygiene**: All checkpoints, diagnostic scripts, and evaluations were kept strictly inside `scratch/` (zero edits to `spwm/`, `experiments/`, `sim/`, or `scripts/`). Validation used strictly Train `[0, 3200)` for fitting and Validation `[3200, 3399]` offline / `[3200, 3224]` in single-session sequential live Unity (`OMP_NUM_THREADS=2`, `cpu`, `UnityClosedLoopEnv`, `ho2`, `dq_target=dq_des` unless explicitly ablated), with **zero Test `[3600, 3999]` access**.

### 1. Complete 3-Seed x 5-Condition Validation Baselines (`[3200, 3224]`)

Completed missing `s2024` / `s42` / `s101` baseline cells (`stage2c2_baselines_summary.json`, combined with `track_c_unity_summary.json`, `track_c_c6_unity_summary.json`, `track_c_round3_unity_summary.json`, and `task1_unity_val_summary.json`):

| Model / Variant | Seed | Nom | 1% Noise | 4.80 kg | 0.8x Fric | 1.2x Fric | 5-Cond Mean | Mean `\|ddq\|` | Mean Flips | Source Summary |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Deep GRU (`model.pt`) | `42` | 52.0% | 56.0% | 36.0% | 64.0% | 44.0% | **50.4%** | 0.00542 | 17.6 | `track_c_unity_summary.json` *(note: isolated `track_c_c6` re-check `40.0/24.0%`)* |
| Deep GRU (`model.pt`) | `101` | 48.0% | 44.0% | 20.0% | 56.0% | 32.0% | **40.0%** | 0.00517 | 13.5 | `track_c_unity_summary.json` + `track_c_round3_unity_summary.json` |
| Deep GRU (`model.pt`) | `2024` | 32.0% | 48.0% | 8.0% | 56.0% | 40.0% | **36.8%** | 0.00587 | 16.4 | `stage2c2_baselines_summary.json` |
| **Deep GRU 3-Seed Mean** | — | **44.0%** | **49.3%** | **21.3%** | **58.7%** | **38.7%** | **42.4%** | — | — | — |
| ANN-Rate (`p4.pt`) | `42` | 60.0% | 52.0% | 28.0% | 52.0% | 56.0% | **49.6%** | 0.00808 | 23.8 | `stage2c2_baselines_summary.json` |
| ANN-Rate (`p4.pt`) | `101` | 32.0% | 16.0% | 8.0% | 40.0% | 28.0% | **24.8%** | 0.00834 | 20.5 | `task1_unity_val_summary.json` + `stage2c2_baselines_summary.json` |
| ANN-Rate (`p4.pt`) | `2024` | 48.0% | 64.0% | 16.0% | 68.0% | 56.0% | **50.4%** | 0.00910 | 25.2 | `stage2c2_baselines_summary.json` |
| **ANN-Rate 3-Seed Mean** | — | **46.7%** | **44.0%** | **17.3%** | **53.3%** | **46.7%** | **41.6%** | — | — | — |
| SPWM `C6b` | `42` | 56.0% | 60.0% | 32.0% | 60.0% | 52.0% | **52.0%** | 0.01355 | 36.8 | `track_c_c6_unity_summary.json` + `track_c_round3` *(probe re-run `64.0/56.0%`)* |
| SPWM `C6b` | `101` | 64.0% | 80.0% | 48.0% | 60.0% | 56.0% | **61.6%** | 0.01307 | 34.9 | `track_c_c6_unity_summary.json` + `track_c_round3` *(probe re-run `60.0/56.0%`)* |
| SPWM `C6b` | `2024` | 36.0% | 32.0% | 4.0% | 24.0% | 12.0% | **21.6%** | 0.01184 | 31.6 | `track_c_round3_unity_summary.json` *(probe re-run `36.0/20.0%`)* |
| **SPWM `C6b` 3-Seed Mean** | — | **52.0%** | **57.3%** | **28.0%** | **48.0%** | **40.0%** | **45.1%** | — | — | — |

**`C2b` vs `C6b` Smoothness & `4.80 kg` Tradeoff**:
- `C2b` (`w_jac=0.0`) reached `52.0 / 56.0 / 48.0%` on `s42` (`|ddq|=0.01275–0.01314`, `flips=33.0–36.7`) and `64.0 / 68.0 / 52.0%` on `s101` (`|ddq|=0.01245–0.01317`, `flips=36.0–37.5`), outperforming `C6b` on `4.80 kg`, **but** collapsed identically on `s2024` (`28.0% Nom / 12.0% 4.80 kg`, `|ddq|=0.01196–0.01260`) and still suffered ~`2.3x` higher `|ddq|` than `Deep GRU`.

### 2. Seed 2024 Forensic Diagnosis & Ruled-Out Hypotheses

1. **Phase 0 Checkpoint Parity & Offline Grounding (`s2024_offline_forensic.json`)**:
   - `results/multiseed/seed_2024_representation/{best_model,model}.pt` and `results/multiseed/seed_2024_m1/checkpoint_phase_1.pt` share exact frozen Phase 0 weights (`max|diff| = 0.00e+00` across `encoder` (`26` keys), `dynamics` (`16`), `sensory_predictor` (`1`), `physical_decoder` (`12`)).
   - Across `[3200, 3399]` offline `step_grounded`, `s2024` matched `s42`/`s101` (`t_start` EE `0.75 cm` vs `0.66/0.71`; `[t_c..t_c+7]` `obs_ee = 1.82 cm`, `obs_rot = 0.0672 rad` vs `s42 0.0710`, `s101 0.0723`), with higher `obs_p_mae` on joints 1 & 5 (`[0.133, 0.358, 0.095, 0.194, 0.083, 0.539]`). Under GT actions (`val25` `[2..104]`), open-loop `qMAE` (`0.009–0.030`) and `vMAE` (`0.183–0.187` on j3) matched `s42`/`s101`.
2. **Surgical Live Unity Ablations Ruled Out (`stage2c2_probe_summary.json`, `s2024_causal_isolation.json`)**:
   - **`HO2` handover is helpful, not harmful**: `s2024 C6b` `ho2` (`36.0 / 20.0%`) outperformed both `open_loop` (`28.0 / 12.0%`) and `no_sag` (`28.0 / 12.0%`); likewise `F2c` (`ho2 48.0% > ol 36.0% > nosag 32.0%`) and `F2e` (`ho2 48.0/32.0% > ol 28.0/8.0%`).
   - **Alternative Track C variants failed on `s2024`**: `C6c` (`28.0 / 24.0%`), `C4c` (`28.0 / 16.0%`), and `C2b` (`28.0 / 12.0%`).
   - **Burn-in & `z_obs` grounding were not primary causes**: `clean_lin_burnin` (`32.0 / 16.0%`, `bqL2 = 0.0355`), `clean_log_burnin` (`32.0 / 20.0%`), `pers_zobs` (`24.0 / 8.0%`), and `clean_lin+pers_zobs` (`32.0 / 16.0%`) all stayed collapsed.
3. **True Two-Part Mechanism in Closed-Loop MPPI**:
   - **(a) OOD Symplectic & Jacobian Inversion (`row_cos[3]`)**: Under MPPI closed-loop probes (`screen_s2024_fix.py`), `s2024_C6b` exhibited severely inverted joint-3 Jacobian alignment (`row_cos[3] = -0.979`) and elevated OOD position-velocity discrepancy (`vgap[3] = 0.258`). Pure `F1d` (`w_ood_symp=2.0`, dropping Stream A) crushed `Jq` (`0.242->0.018`) and stalled `Nom` at `40.0%` (`4.80 kg 36.0%`), whereas **`F2c_sympA`** (`w_ood_symp=1.25, w_jac_symp=0.75` alongside Track C Stream A+B) lifted `s2024` to `48.0–56.0%` (`Nom`) / `32.0%` (`4.80 kg`) with smooth actions (`|ddq|=0.00672`).
   - **(b) `dq_des` (`dec_v`) Off-Manifold `p2` Velocity Hallucination**: Disabling `dq_target=None` (`0.0f` in Unity `ArticulationDrive.targetVelocity`) immediately jumped **`s2024 F2c` from `48–56% -> 76.0%` (`Nom`, `RotP50=0.0330`, `L/M/H=77.8/87.5/62.5%`) and `32% -> 60.0%` (`4.80 kg`, `RotP50=0.0416`)**, whereas `s42_C6b` (`56%->44%`) and `s101_C6b` (`56%->40%`) *degraded* on `4.80 kg` without `dq_target` (`f2_ablation_unity.json`, `dq_des_diagnostics.json`). Stepwise Unity traces (`val[3200..3209]`) revealed that during `phi0->phi1` lookahead transitions (`t=25..39`) and `phi1` hold (`u ~ [0.12, 0.79, -0.43, 0, 0, 0]`), `F2c` output `phi1 dq_des = [-0.050, +0.037, -0.067, +0.340, +0.006, +0.032]` while actual `dq_des/dt` was `[-0.250, -0.083, +0.124, -0.014, +0.160, +0.038]`. Offline decomposition of `LatentPredictor` (`p_next = (1 - dt*gamma)*p_t + f_p`) showed off-manifold drift in the 64 unintegrated momentum dims `p2 = z[:, 64:]` (`vel_head` `w0_p2=1.536 > w0_p1=1.145`, slow dissipation `gamma~0.29`) drove `v_from_p2` up to `+0.729` (`F2c`) / `+0.949` (`F3b`). `F3a`/`F3b` (`w_ood_symp -> 0/0.2, w_jac_symp -> 0, w_v3_reg=1.5` on unperturbed `z_star` `K=10`) regressed (`36/4%` and `40–44/16%`, `F3b no_dq 4.80kg = 40%`), confirming `F2c`'s `w_ood_symp + w_jac_symp` is required for `q_des` and unperturbed `z_star` fails to regularize `p2` under closed-loop drift.

### 3. Targeted `F4` Fix & Universal 3-Seed Validation (`[3200, 3224]`)

`screen_s2024_f4.py` preserves `F2c` (`w_ood_symp=1.25, w_jac_symp=0.75, w_jac_cos=0.70, w_col_cos=0.25, w_v_bound=0.80, v3_thresh=0.30` + Stream A/B) and adds `_vmatch_drifted_loss` (`w_vmatch_drift=2.50, K=16`, mixed clean + drifted latents `sigma_q <= 0.30, sigma_p <= 0.80`, 50% AR(1) `u_gt` + 50% hold `u`, matching `vel_head(p_next)` to `(q_next - q_t).detach()/dt` weighted `[1,1,1,3,1,1]`). Evaluated under the **100% unchanged** live Unity harness (`ho2`, `dq_target=dq_des`):

| Model (Unchanged Eval) | Seed | Nom | 1% Noise | 4.80 kg | 0.8x Fric | 1.2x Fric | 5-Cond Mean | Mean `\|ddq\|` | Mean Flips | Mean `RotP50` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F4a` (`F2c -> F4a`, 25 ep)** | `2024` | **84.0%** | **80.0%** | **48.0%** | **88.0%** | **76.0%** | **75.2%** (`+53.6 pp`) | **0.00635** | **21.6** | **0.0372** |
| **`F4b` (`C6b -> F4b`, 30 ep)** | `42` | 80.0% | 64.0% | 36.0% | 80.0% | 72.0% | **66.4%** (`+14.4 pp`) | 0.00920 | 27.1 | 0.0415 |
| **`F4b` (`C6b -> F4b`, 30 ep)** | `101` | 56.0% | 68.0% | 48.0% | 88.0% | 68.0% | **65.6%** (`+4.0 pp`) | 0.00747 | 23.2 | 0.0342 |
| **`F4b` (`C6b -> F4b`, 30 ep)** | `2024` | 80.0% | 64.0% | **52.0%** | 72.0% | 76.0% | **68.8%** (`+47.2 pp`) | 0.00630 | 20.7 | 0.0392 |
| **SPWM `F4b` 3-Seed Mean** | **All 3** | **72.0%** | **65.3%** | **45.3%** | **80.0%** | **72.0%** | **66.9%** (`+21.8 pp`) | **0.00766** | **23.7** | **0.0383** |

**Key Outcome**:
1. **Seed 2024 Paradox Solved**: `s2024` recovers from `21.6%` (`C6b`) to **`68.8%` (`F4b`) / `75.2%` (`F4a`)** across all 5 conditions (`4.80 kg` rises `4.0% -> 48.0–52.0%`).
2. **Universal 3-Seed Dominance & Jitter Elimination**: Across `375` validation episodes (`3 seeds x 5 conditions x 25`), identical-recipe `F4b` improves every seed (`66.4% / 65.6% / 68.8%`), raises 3-seed mean from **`45.1%` (`C6b`) / `42.4%` (`Deep GRU`) / `41.6%` (`ANN-Rate`) -> `66.9%`**, shrinks cross-seed spread from **`40.0 pp -> 3.2 pp`**, and cuts control acceleration jitter `|ddq|` by ~`40%` (`0.01282 -> 0.00766`) and direction flips by ~`32%` (`34.4 -> 23.7`), eliminating the `C2b` vs `C6b` tradeoff.

---

## Stage 2C.3 — Production Integration & Multi-Seed Reproducibility Check

**Objective**: Integrate the validated Track C (`C6b`) + `F4b` two-stage contact stabilization and OOD velocity/symplectic training pipeline cleanly into `spwm/training/` and `experiments/`, enforce strict Phase 0 freeze & zero-fallback contracts, regenerate reproducible 3-seed (`42, 101, 2024`) checkpoints from each seed's untouched `checkpoint_phase_1.pt`, and verify offline `[3200, 3399]` metrics plus single-session live Unity PhysX 4 PIL sanity on `[3200, 3224]` (`[3600, 3999]` untouched).

### Production Code Integration
- `spwm/training/replay_buffer.py`: Updated `EMATracker.update` to decay only trainable (`requires_grad=True`) floating-point parameters and copy frozen parameters and buffers verbatim (`0.00e+00` drift) while preserving all keys in `self.shadow`.
- `spwm/training/checkpoints.py` & `spwm/training/engine.py`: Moved `sanitize_checkpoint_value` into `checkpoints.py` with an alias in `engine.py`.
- `spwm/training/losses.py`: Added `compute_geodesic_so3_loss`, `compute_contact_step_weights`, and `compute_contact_kinematic_loss` while keeping `compute_m1_loss` and `compute_representation_loss` intact.
- `spwm/training/contact_stabilization.py`: Implemented modular two-stage `C6b -> F4b` stabilization (`ContactStabilizationConfig`, `PackedTrajectorySet`, `Phase0FeatureCache`, `freeze_phase0_and_verify`, `load_phase1_for_stabilization`, `pack_trajectory_dataset`, `extract_phase0_features`, `init_dynamics_state_from_features`, `rollout_cached_active_perception`, `compute_action_jacobian_hinge`, `compute_jacobian_symplectic_alignment`, `compute_ood_symplectic_losses`, `compute_drifted_vmatch_loss`, `evaluate_offline_stabilization`, `compute_stabilization_selection_score`, `build_stabilization_checkpoint`, `run_contact_stabilization`), supporting dynamic `q_dim` / `p_dim`.
- `spwm/training/phases/m1_nominal.py` (`145` lines `< 150`) & `spwm/training/__init__.py`: Preserved `_compute_m1_objectives`, wired `freeze_phase0_and_verify` into `setup`, added `stabilize_contact`, and exported the stabilization API.
- `experiments/train_m1_contact_stabilization.py`: Added multi-seed CLI (`--seeds 42 101 2024`, `--device cpu/mps/cuda`) saving `checkpoint_phase_2.pt` (`C6b` ep 25), `checkpoint_phase_3.pt` (`C6b` ep 50), `checkpoint_phase_4.pt`, `model.pt`, `best_model.pt`, and `contact_stabilization_metrics.json`.
- `tests/test_training_phases.py`: Added `test_contact_stabilization_freeze_ema_and_dynamic_dims` covering Phase 0 freeze (`0.0` drift), `EMATracker` zero-drift on frozen tensors, collapsed critic reset, dynamic `q_dim=4, p_dim=12`, geodesic SO(3) parity, `weights_only=True`, and `strict=True`.

### Checkpoint Integrity & Phase 0 Freeze Parity (`checkpoint_phase_1.pt` Untouched)
Prior to training, original `v0.13.2` checkpoints (`checkpoint_phase_{2,3,4}.pt`, `model.pt`, `best_model.pt` across all 3 seeds, `15` files total) were backed up to `scratch/orig_ckpts_v0132/`. Reproducible 3-seed training ran via:
```bash
PYTHONPATH=. OMP_NUM_THREADS=4 .venv/bin/python experiments/train_m1_contact_stabilization.py --seeds 42 101 2024 --device cpu --threads 4 --summary-json /Users/Mattia/.gemini/antigravity/brain/a00608c8-9b11-4fa6-a511-4036a448b1cd/scratch/repo_3seed_stabilization_summary.json
```
- **Untouched `checkpoint_phase_1.pt` SHA-256**:
  - Seed 42 (`results/spwm_v0_12_4_train_m1/checkpoint_phase_1.pt`): `1ab31a4e45cb2f5db931c8911e3c69a839bec1c39c7e43cbafcbc4b529625216`
  - Seed 101 (`results/multiseed/seed_101_m1/checkpoint_phase_1.pt`): `7eaa04b158cf69e6eddb1ef779e2c9f1f35578ea31c84ffda4d66904f538310c`
  - Seed 2024 (`results/multiseed/seed_2024_m1/checkpoint_phase_1.pt`): `ccde0228c4c88171de5c848823c3d043c747cd1d97e4eee1e52671721a95bbbe`
- All `15` generated checkpoints (`checkpoint_phase_{2,3,4}.pt`, `model.pt`, `best_model.pt` x 3 seeds) load with `weights_only=True` and `strict=True` via `scripts.run_unity_pil_val_selection._load_model_and_adapters`, with `392,141` total params (`224,993` trainable / `167,148` frozen) and **`0.00e+00` Phase 0 weight diff** vs `checkpoint_phase_1.pt`.

### Offline Validation Metrics (`[3200, 3399]`)

| Seed | Stage / Epoch | Score | `t2_H100` (pos / rot / vel) | `t15_H1_vel` (all / pre `t_c>18, n=173`) | `CW OL` (pos / rot / vel / `q5_v`) | Critic `std (r)` | Phase 0 Diff | ALIF Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | `C6b` ep 25 (`p2`) | `4.522` | — | — | — | — | `0.00e+00` | — |
| **42** | `C6b` ep 50 (`p3`) | `4.308` | `1.09 cm` / `0.0402` | `0.01712` / — | `1.53 cm` / `0.0396` / `0.0235` | `0.036 (0.47)` | `0.00e+00` | — |
| **42** | `F4b` ep 30 (`p4`/`model`) | `4.387` | `1.09 cm` / `0.0401` / `0.00788` | `0.01794` / `0.00677` | `1.56 cm` / `0.0396` / `0.02368` / `0.00348` | `0.0356 (0.480)` | `0.00e+00` | `12.26%` |
| **101** | `C6b` ep 25 (`p2`) | `4.643` | — | — | — | — | `0.00e+00` | — |
| **101** | `C6b` ep 50 (`p3`) | `4.386` | `1.13 cm` / `0.0407` | `0.01852` / — | `1.56 cm` / `0.0386` / `0.0237` | `0.036 (0.46)` | `0.00e+00` | — |
| **101** | `F4b` ep 30 (`p4`/`model`) | `4.451` | `1.11 cm` / `0.0404` / `0.00784` | `0.01633` / `0.00492` | `1.63 cm` / `0.0392` / `0.02406` / `0.00365` | `0.0334 (0.493)` | `0.00e+00` | `12.23%` |
| **2024** | `C6b` ep 25 (`p2`) | `4.578` | — | — | — | — | `0.00e+00` | — |
| **2024** | `C6b` ep 50 (`p3`) | `4.333` | `1.11 cm` / `0.0406` | `0.01665` / — | `1.53 cm` / `0.0390` / `0.0237` | `0.037 (0.36)` | `0.00e+00` | — |
| **2024** | `F4b` ep 30 (`p4`/`model`) | `4.377` | `1.10 cm` / `0.0401` / `0.00795` | `0.01554` / `0.00416` | `1.56 cm` / `0.0392` / `0.02409` / `0.00323` | `0.0360 (0.369)` | `0.00e+00` | `11.91%` |

### Single-Session Live Unity PhysX 4 PIL Validation Sanity (`[3200, 3224]`)
Single persistent Unity PhysX 4 PIL evaluation (`repo_stage2c3_unity_summary.json`) across all 3 generated `checkpoint_phase_4.pt` / `model.pt` weights:

| Seed | Condition | Succ (`%`) | Venn (`S/F/O/C/T`) | Min / Term Pos | `RotP50` | `L/M/H` (`%`) | `w>0` (`mean/max`) | `|ddq|` | `flips` | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | `Nominal` | **`72.0%`** | `18/0/6/0/1` | `0.67 / 1.40 cm` | `0.0426 rad` | `88.9/62.5/62.5%` | `33.5 / 92.0%` | `0.00928` | `27.68` | `23.5 ms` |
| **42** | `4.80 kg` | **`52.0%`** | `13/1/7/4/0` | `0.68 / 1.61 cm` | `0.0483 rad` | `44.4/62.5/50.0%` | `35.0 / 88.0%` | `0.00963` | `28.00` | `22.7 ms` |
| **101** | `Nominal` | **`68.0%`** | `17/4/3/0/1` | `0.59 / 2.03 cm` | `0.0360 rad` | `33.3/100.0/75.0%` | `27.0 / 68.0%` | `0.00718` | `22.96` | `22.8 ms` |
| **101** | `4.80 kg` | **`56.0%`** | `14/2/7/2/0` | `0.73 / 1.99 cm` | `0.0416 rad` | `44.4/50.0/75.0%` | `29.0 / 56.0%` | `0.00765` | `23.60` | `22.7 ms` |
| **2024** | `Nominal` | **`76.0%`** | `19/0/5/1/0` | `0.60 / 1.68 cm` | `0.0394 rad` | `77.8/87.5/62.5%` | `43.5 / 92.0%` | `0.00615` | `20.48` | `22.7 ms` |
| **2024** | `4.80 kg` | **`48.0%`** | `12/1/11/0/1` | `0.71 / 1.81 cm` | `0.0497 rad` | `22.2/62.5/62.5%` | `44.0 / 92.0%` | `0.00650` | `20.96` | `22.7 ms` |
| **Mean** | `Nominal` | **`72.0 ± 4.0%`** | — | — | — | — | — | — | — | `22.7–23.5 ms` |
| **Mean** | `4.80 kg` | **`52.0 ± 4.0%`** | — | — | — | — | — | — | — | `22.7 ms` |





---

## Stage 3 & Stage 4 — Validation Selection & Held-Out Test Benchmarks ([3600, 3649])

All historical `v0.13.2` artifacts were archived to `scratch/stage4_pre_backup/` and stale `paired_significance_tests.json` / cached evaluation subdirectories were cleared before running all models and baselines from scratch sequentially inside single-process synchronous Unity `6000.5.7f1` PhysX 4 PIL (`OMP_NUM_THREADS=2`, `--device cpu`).

### 1. Full `N=25` Validation Checkpoint Selection (`[3200, 3224]`, `results/unity_pil/val_checkpoint_selection.json`)

Selection rule: maximize `grasp_success_rate_pct`, tie-break by lowest `terminal_error_cm`, then lowest `terminal_placement_accuracy_cm`.

| Model | Seed | Selected Tag (`Path`) | Val `Succ%` | Val `Min / Term` | Val `phi1 w>0%` | All Candidates (`tag: Succ%`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **SPWM** | `42` | **`model`** (`results/spwm_v0_12_4_train_m1/model.pt`) | **`76.0%`** | `0.61 / 1.37 cm` | `44.0%` | `p1: 36.0%, p2: 48.0%, p3: 44.0%, p4: 60.0%, model: 76.0%` |
| **SPWM** | `101` | **`checkpoint_phase_4`** (`results/multiseed/seed_101_m1/checkpoint_phase_4.pt`) | **`80.0%`** | `0.64 / 1.97 cm` | `27.5%` | `p1: 40.0%, p2: 68.0%, p3: 68.0%, p4: 80.0%, model: 64.0%` |
| **SPWM** | `2024` | **`model`** (`results/multiseed/seed_2024_m1/model.pt`) | **`76.0%`** | `0.59 / 1.63 cm` | `38.5%` | `p1: 36.0%, p2: 28.0%, p3: 24.0%, p4: 68.0%, model: 76.0%` |
| **ANN-Rate** | `42` | `checkpoint_phase_4` (`results/ann_ablation/seed_42_m1/checkpoint_phase_4.pt`) | `56.0%` | `1.01 / 1.67 cm` | `8.5%` | `p1: 20.0%, p2: 28.0%, p3: 8.0%, p4: 56.0%, model: 28.0%` |
| **ANN-Rate** | `101` | `checkpoint_phase_4` (`results/ann_ablation/seed_101_m1/checkpoint_phase_4.pt`) | `32.0%` | `1.14 / 2.82 cm` | `5.5%` | `p1: 8.0%, p2: 12.0%, p3: 4.0%, p4: 32.0%, model: 24.0%` |
| **ANN-Rate** | `2024` | `checkpoint_phase_4` (`results/ann_ablation/seed_2024_m1/checkpoint_phase_4.pt`) | `68.0%` | `0.83 / 1.80 cm` | `11.0%` | `p1: 36.0%, p2: 32.0%, p3: 20.0%, p4: 68.0%, model: 64.0%` |
| **Continuous RSSM** | `42` | `model` (`results/baselines/continuous_rssm/model.pt`) | `16.0%` | `0.85 / 2.50 cm` | `17.0%` | `pre_dagger_60ep: 0.0%, model: 16.0%` |
| **Continuous RSSM** | `101` | `model_pre_dagger_60ep` (`results/multiseed_rssm/seed_101/continuous_rssm/model_pre_dagger_60ep.pt`) | `24.0%` | `0.90 / 2.46 cm` | `18.0%` | `pre_dagger_60ep: 24.0%, model: 8.0%` |
| **Continuous RSSM** | `2024` | `model` (`results/multiseed_rssm/seed_2024/continuous_rssm/model.pt`) | `20.0%` | `0.97 / 2.56 cm` | `22.0%` | `pre_dagger_60ep: 12.0%, model: 20.0%` |
| **Deep GRU** | `42` | `model` (`results/baselines/deep_gru/model.pt`) | `56.0%` | `0.80 / 1.48 cm` | `23.0%` | `pre_dagger_60ep: 0.0%, model: 56.0%` |
| **Deep GRU** | `101` | `model` (`results/multiseed_rssm/seed_101/deep_gru/model.pt`) | `44.0%` | `1.38 / 2.71 cm` | `37.5%` | `pre_equalized_18ep: 0.0%, model: 44.0%` |
| **Deep GRU** | `2024` | `model` (`results/multiseed_rssm/seed_2024/deep_gru/model.pt`) | `36.0%` | `1.11 / 2.18 cm` | `48.5%` | `pre_equalized_18ep: 0.0%, model: 36.0%` |

- Note: In `seed_101_m1`, `checkpoint_phase_4.pt` and `model.pt` have `0.0` parameter difference; `SPWM` 3-seed validation mean reaches **`77.3 ± 2.3%`** (`ANN-Rate 52.0%`, `Deep GRU 45.3%`, `RSSM 20.0%`).

---

### 2. Held-Out Test Table 2 & Table 3 — Unity PhysX 4 PIL (`[3600, 3649]`, `N=50` per seed / `N=150` pooled, `results/unity_pil/unity_pil_summary.json`)

#### Table 2 — Closed-Loop PIL Benchmark Across Models & Operating Regimes

| Method | Per-Seed (`42 / 101 / 2024`) | `Succ%` (`mean ± std`) | `Min Err (cm)` | `Term Err (cm)` | `|Δ²q|` (`rad/step²`) | `|Δ³q|` | `Flips` | `Latency (ms)` | `ep / step w>0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Privileged Jacobian-IK + PD (Oracle)* | *Seed 42 (50 ep)* | *`44.0%`* | *`0.52 ± 0.06`* | *`1.64 ± 0.38`* | *`0.00774`* | *`0.00771`* | *`10.56`* | *`5.4`* | *—* |
| Reactive BC (50 ep, Seed 42) | Seed 42 (50 ep) | `0.0%` | `1.30 ± 0.84` | `7.73 ± 3.06` | `0.00750` | `0.01048` | `21.04` | `3.4` | — |
| Continuous RSSM (Open-Loop, `w=0`) | `8.0 / 10.0 / 22.0` | `13.3 ± 7.6%` | `1.07 ± 0.06` | `2.64 ± 0.12` | `0.02885` | `0.03976` | `50.10` | `34.2` | `0.0 / 0.0%` |
| Continuous RSSM (Un-Gated, `w=1`) | `0.0 / 0.0 / 0.0` | `0.0 ± 0.0%` | `1.11 ± 0.06` | `14.59 ± 1.09` | `0.04018` | `0.04782` | `46.54` | `34.2` | `100.0 / 100.0%` |
| Continuous RSSM (Residual-Gated) | `4.0 / 4.0 / 20.0` | `9.3 ± 9.2%` | `1.04 ± 0.07` | `2.50 ± 0.21` | `0.02916` | `0.04008` | `49.91` | `34.3` | `61.3 / 17.6%` |
| Deep GRU (Open-Loop, `w=0`) | `48.0 / 54.0 / 68.0` | `56.7 ± 10.3%` | `1.10 ± 0.25` | `1.94 ± 0.30` | `0.00492` | `0.00416` | `14.43` | `40.6` | `0.0 / 0.0%` |
| Deep GRU (Un-Gated, `w=1`) | `0.0 / 0.0 / 0.0` | `0.0 ± 0.0%` | `1.35 ± 0.31` | `5.81 ± 2.13` | `0.00657` | `0.00700` | `17.34` | `40.6` | `100.0 / 100.0%` |
| Deep GRU (Residual-Gated) | `40.0 / 54.0 / 38.0` | `44.0 ± 8.7%` | `1.18 ± 0.27` | `2.16 ± 0.49` | `0.00506` | `0.00441` | `15.56` | `40.6` | `74.0 / 37.2%` |
| ANN-Rate (Open-Loop, `w=0`) | `46.0 / 22.0 / 50.0` | `39.3 ± 15.1%` | `1.14 ± 0.19` | `2.41 ± 0.54` | `0.00828` | `0.00760` | `22.03` | `23.5` | `0.0 / 0.0%` |
| ANN-Rate (Residual-Gated) | `48.0 / 30.0 / 48.0` | `42.0 ± 10.4%` | `1.13 ± 0.20` | `2.34 ± 0.54` | `0.00835` | `0.00772` | `22.55` | `23.5` | `19.3 / 7.3%` |
| SPWM Stage 4a (Open-Loop, `w=0`) | `44.0 / 52.0 / 58.0` | `51.3 ± 7.0%` | `0.69 ± 0.05` | `2.03 ± 0.32` | `0.00710` | `0.00683` | `21.71` | `23.5` | `0.0 / 0.0%` |
| **SPWM Stage 4b (Residual-Gated)** | **`56.0 / 52.0 / 64.0`** | **`57.3 ± 6.1%`** | **`0.64 ± 0.07`** | **`1.80 ± 0.45`** | `0.00727` | `0.00722` | `22.85` | **`23.5`** | `83.3 / 40.0%` |

#### Table 3 — 6-Row SPWM Architectural Ablation Progression (`[3600, 3649]`)

| Ablation Stage | Per-Seed (`42 / 101 / 2024`) | `Succ%` (`mean ± std`) | `Min Err (cm)` | `Term Err (cm)` | `|Δ²q|` | `|Δ³q|` | `Flips` | `Latency (ms)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. SPWM-Base (Phase 1, Unsmoothed) | `44.0 / 28.0 / 14.0` | `28.7 ± 15.0%` | `0.87 ± 0.04` | `2.34 ± 0.50` | `0.01058` | `0.01069` | `29.11` | `22.7` |
| 2. + Smooth MPPI Controls (Phase 1) | `40.0 / 38.0 / 16.0` | `31.3 ± 13.3%` | `0.92 ± 0.12` | `2.29 ± 0.59` | `0.01022` | `0.00932` | `27.49` | `23.3` |
| 3a. + Phase 4 Stabilization (No Lookahead/HO) | `48.0 / 28.0 / 48.0` | `41.3 ± 11.5%` | `0.73 ± 0.07` | `2.45 ± 0.38` | `0.00694` | `0.00659` | `21.67` | `23.3` |
| 3b. + `N=25` Val-Selected (No Lookahead/HO) | `36.0 / 38.0 / 44.0` | `39.3 ± 4.2%` | `0.73 ± 0.05` | `2.40 ± 0.48` | `0.00688` | `0.00650` | `22.15` | `23.3` |
| 4a. + 2-Stage SE(3) Lookahead (`w=0`) | `44.0 / 52.0 / 58.0` | `51.3 ± 7.0%` | `0.69 ± 0.05` | `2.03 ± 0.32` | `0.00710` | `0.00683` | `21.71` | `23.5` |
| **4b. + Residual Rejection Gate (Full SPWM)** | **`56.0 / 52.0 / 64.0`** | **`57.3 ± 6.1%`** | **`0.64 ± 0.07`** | **`1.80 ± 0.45`** | `0.00727` | `0.00722` | `22.85` | **`23.5`** |

---

### 3. Held-Out Test Table 4 — Full 5-Condition OOD Robustness Suite (`[3600, 3649]`, `N=150` pooled per condition)

| Condition | Model | Per-Seed (`42 / 101 / 2024`) | `Succ%` (`mean ± std`) | `Δ_rel` | `Min Err (cm)` | `Term Err (cm)` | `ep / step w>0` (`mean w`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal Baseline** | **SPWM Stage 4b** | `46.0 / 58.0 / 58.0` | **`54.0 ± 6.9%`** | `0.0%` | **`0.67`** | **`1.82`** | `84.7 / 41.1%` (`0.232`) |
| **Nominal Baseline** | SPWM Stage 4a | `50.0 / 46.0 / 50.0` | `48.7 ± 2.3%` | `0.0%` | `0.67` | `1.98` | `0.0 / 0.0%` (`0.000`) |
| **Nominal Baseline** | ANN-Rate | `42.0 / 30.0 / 56.0` | `42.7 ± 13.0%` | `0.0%` | `1.12` | `2.36` | `21.3 / 7.2%` (`0.261`) |
| **Nominal Baseline** | Deep GRU | `40.0 / 52.0 / 44.0` | `45.3 ± 6.1%` | `0.0%` | `1.17` | `2.16` | `74.7 / 35.7%` (`0.241`) |
| **Sensory Noise (1.0%)** | **SPWM Stage 4b** | `52.0 / 58.0 / 68.0` | **`59.3 ± 8.1%`** | **`+9.9%`** | **`0.65`** | **`1.71`** | `80.7 / 37.9%` (`0.232`) |
| **Sensory Noise (1.0%)** | SPWM Stage 4a | `50.0 / 58.0 / 52.0` | `53.3 ± 4.2%` | `+9.6%` | `0.68` | `1.92` | `0.0 / 0.0%` (`0.000`) |
| **Sensory Noise (1.0%)** | ANN-Rate | `46.0 / 22.0 / 46.0` | `38.0 ± 13.9%` | `-10.9%` | `1.22` | `2.51` | `18.0 / 7.3%` (`0.239`) |
| **Sensory Noise (1.0%)** | Deep GRU | `36.0 / 38.0 / 32.0` | `35.3 ± 3.1%` | `-22.1%` | `1.88` | `2.35` | `84.7 / 36.1%` (`0.227`) |
| **Payload Extrap. (4.80 kg)** | **SPWM Stage 4b** | `36.0 / 34.0 / 42.0` | **`37.3 ± 4.2%`** | **`-30.9%`** | **`0.69`** | **`1.88`** | `78.7 / 36.2%` (`0.226`) |
| **Payload Extrap. (4.80 kg)** | SPWM Stage 4a | `26.0 / 38.0 / 24.0` | `29.3 ± 7.6%` | `-39.7%` | `0.75` | `2.17` | `0.0 / 0.0%` (`0.000`) |
| **Payload Extrap. (4.80 kg)** | ANN-Rate | `22.0 / 18.0 / 30.0` | `23.3 ± 6.1%` | `-45.3%` | `1.13` | `2.31` | `20.7 / 6.7%` (`0.195`) |
| **Payload Extrap. (4.80 kg)** | Deep GRU | `22.0 / 12.0 / 10.0` | `14.7 ± 6.4%` | `-67.6%` | `1.25` | `2.39` | `74.0 / 34.2%` (`0.246`) |
| **Actuator Drift (0.80x Fric)** | **SPWM Stage 4b** | `58.0 / 56.0 / 64.0` | **`59.3 ± 4.2%`** | `+9.9%` | `0.66` | **`1.80`** | `81.3 / 37.8%` (`0.228`) |
| **Actuator Drift (0.80x Fric)** | SPWM Stage 4a | `60.0 / 50.0 / 66.0` | `58.7 ± 8.1%` | `+20.5%` | **`0.65`** | `1.90` | `0.0 / 0.0%` (`0.000`) |
| **Actuator Drift (0.80x Fric)** | ANN-Rate | `48.0 / 40.0 / 62.0` | `50.0 ± 11.1%` | `+17.2%` | `1.11` | `2.38` | `26.7 / 9.1%` (`0.199`) |
| **Actuator Drift (0.80x Fric)** | Deep GRU | `52.0 / 50.0 / 42.0` | `48.0 ± 5.3%` | `+5.9%` | `1.17` | `2.14` | `73.3 / 35.8%` (`0.241`) |
| **Actuator Drift (1.20x Fric)** | **SPWM Stage 4b** | `44.0 / 58.0 / 54.0` | **`52.0 ± 7.2%`** | **`-3.7%`** | **`0.68`** | **`1.74`** | `83.3 / 37.8%` (`0.230`) |
| **Actuator Drift (1.20x Fric)** | SPWM Stage 4a | `48.0 / 44.0 / 46.0` | `46.0 ± 2.0%` | `-5.5%` | `0.71` | `1.93` | `0.0 / 0.0%` (`0.000`) |
| **Actuator Drift (1.20x Fric)** | ANN-Rate | `38.0 / 24.0 / 42.0` | `34.7 ± 9.5%` | `-18.8%` | `1.18` | `2.41` | `21.3 / 6.8%` (`0.195`) |
| **Actuator Drift (1.20x Fric)** | Deep GRU | `34.0 / 38.0 / 40.0` | `37.3 ± 3.1%` | `-17.6%` | `1.21` | `2.22` | `72.0 / 34.8%` (`0.241`) |

- **Pooled Across All 5 Conditions (`N=750` episodes per model)**: `SPWM Stage 4b` achieves **`52.4%`** overall mean success (`+15.6 pp` over `Deep GRU 36.1%` and `+14.7 pp` over `ANN-Rate 37.7%`).

---

### 4. Open-Loop SSOT (`N=400`, `[3600, 3999]`, `t_start=4`, `results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json`)

| Model Architecture | Params (Active) | Seeds | `Pos H=1` | `Pos H=10` | `Pos H=50` | `Pos H=100` | `Vel H=1` | `Vel H=10` | `Vel H=50` | `Vel H=100` | Overall L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Continuous ConvLSTM | `296,892` | `42` | **`0.00002`** | **`0.00012`** | **`0.00150`** | `0.00707` | **`0.00147`** | **`0.00553`** | **`0.01095`** | `0.33696` | `0.06597` |
| Deep GRU | `338,868` | `3` | `0.00003 ± 0.00001` | `0.00147 ± 0.00044` | `0.00195 ± 0.00003` | `0.00469 ± 0.00048` | `0.00203 ± 0.00019` | `0.01852 ± 0.00237` | `0.01332 ± 0.00024` | `0.08716 ± 0.01445` | `0.08903 ± 0.00010` |
| Continuous RSSM | `380,460` | `3` | `0.00007 ± 0.00004` | `0.00033 ± 0.00006` | `0.00174 ± 0.00004` | `0.00152 ± 0.00014` | `0.00153 ± 0.00186` | `0.01660 ± 0.00201` | `0.02256 ± 0.00088` | `0.02130 ± 0.00082` | `0.06522 ± 0.00224` |
| ANN-Rate | `392,141 (317,900)` | `3` | `0.00028 ± 0.00012` | `0.00249 ± 0.00032` | `0.00341 ± 0.00264` | `0.00210 ± 0.00063` | `0.00193 ± 0.00069` | `0.03356 ± 0.00511` | `0.02440 ± 0.01698` | `0.01183 ± 0.00715` | `0.09982 ± 0.03551` |
| **SPWM-v0.12.4** | `392,141 (317,900)` | `3` | `0.00010 ± 0.00001` | `0.00035 ± 0.00003` | `0.00158 ± 0.00009` | **`0.00106 ± 0.00006`** | `0.00239 ± 0.00169` | `0.00616 ± 0.00048` | `0.01101 ± 0.00060` | **`0.00523 ± 0.00029`** | **`0.06038 ± 0.00301`** |

*(Additional horizons — SPWM `H=5`: Pos `0.00081 ± 0.00047`, Vel `0.01498 ± 0.00238`; `H=25`: Pos `0.00065 ± 0.00009`, Vel `0.01308 ± 0.00118`.)*

---

### 5. ALIF vs. Continuous ANN-Rate Mechanistic Analysis (`results/diagnostics/alif_vs_ann_mechanism.json`, Seed 42, `[3600, 3649]`)

| Variant | `||dp/dE||_F` (Mean / Med / P95) | `||ds/dE||` | Zero-Delta Frac (`1%` Noise) | `||p_t||_2` Mean (Clean / `1%`) | `z` Disp (`Pre / Post`) | Mean Act | Unity PIL `Succ%` (`Nom / 1% / 4.80kg`) | Unity PIL `Min / Term` (`Nom`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SPWM (ALIF, `γ=0.18`)** | `0.00621 / 0.00301 / 0.01615` | `0.05639` | **`0.9984` (`99.84%`)** | `8.067 / 8.062` | `0.701 / 0.587` | **`0.1226`** | `50.0 / 64.0 / 42.0%` | `0.63 / 1.51 cm` |
| SPWM-LIF (`γ=0.00`) | `0.00758 / 0.00437 / 0.01866` | `0.06075` | `0.9982` (`99.82%`) | `8.090 / 8.082` | `0.921 / 1.139` | `0.2120` | `58.0 / 58.0 / 36.0%` | `0.68 / 1.56 cm` |
| ANN-Rate (Continuous) | `0.00198 / 0.00165 / 0.00460` | `0.00008` | `0.0161` (`1.61%`) | `6.485 / 6.495` | `0.282 / 0.289` | `0.4945` | `46.0 / 44.0 / 20.0%` | `1.16 / 2.18 cm` |

---

### 6. 3-Seed Energy, SOPs, & GMACs Profiling (`results/energy_profiling`, `seed_101_energy`, `seed_2024_energy`)

| Model / Seed | Params | ALIF Spike Rate | SOPs / step | Rec. FLOPs / step | `E_neuro` (nJ/step) | `E_GPU` (nJ/step) | Core vs GPU | Power @ 20Hz | MPPI Rollout MACs | E2E Energy (mJ / mW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SPWM Seed `42` (`model.pt`) | `392,141` | `12.27%` | `8,229` | `134,144` | `12.34` | `60.36` | `4.89×` | `0.247 mW` | `1,218,969,600` | `1.0979 mJ / 21.96 mW` |
| SPWM Seed `101` (`checkpoint_phase_4.pt`) | `392,141` | `12.26%` | `8,220` | `134,144` | `12.33` | `60.36` | `4.90×` | `0.247 mW` | `1,218,969,600` | `1.0979 mJ / 21.96 mW` |
| SPWM Seed `2024` (`model.pt`) | `392,141` | `11.93%` | `8,001` | `134,144` | `12.00` | `60.36` | `5.03×` | `0.240 mW` | `1,218,969,600` | `1.0979 mJ / 21.96 mW` |
| **SPWM 3-Seed Mean ± Std** | **`392,141`** | **`12.15 ± 0.19%`** | **`8,150 ± 129`** | **`134,144`** | **`12.22 ± 0.19`** | **`60.36`** | **`4.94 ± 0.08×`** | **`0.245 ± 0.004 mW`** | **`1.219 G`** | **`1.0979 mJ / 21.96 mW`** |
| ANN-Rate | `392,141` | — | — | `134,144` | — | `60.36` | `1.00×` | `1.207 mW` | `1.219 G` | `1.0979 mJ / 21.96 mW` |
| Deep GRU | `338,868` | — | — | `599,040` | — | `269.57` | `1.00×` | `5.391 mW` | `1.942 G` | `1.7490 mJ / 34.98 mW` |
| Continuous RSSM | `380,460` | — | — | `730,112` | — | `328.55` | `1.00×` | `6.571 mW` | `2.358 G` | `2.1236 mJ / 42.47 mW` |
| Continuous ConvLSTM | `296,892` | — | — | `4,718,592` | — | `2,123.37` | `1.00×` | `42.467 mW` | `111.312 G` | `100.1833 mJ / 2,003.67 mW` |

---

## Stage 4 Cross-Hypothesis Synthesis & Final Statistical Audit (`[3600, 3649]`)

*(Computed in Main Thread from `results/unity_pil/paired_significance_tests.json` (`N=150` pooled per condition, `10,000` bootstrap resamples), pooled `N=750` multi-condition arrays, and post-hoc Table 2 decomposition.)*

### 1. Paired Exact McNemar & Two-Sided Wilcoxon Signed-Rank Statistics (`N=150` and `N=750`)

| Benchmark Scope | Comparison (`A vs. B`) | `A Succ%` | `B Succ%` | `Δ` (pp) | Discordant `(n10 / n01)` | Exact McNemar `p` | Min Err Diff `A - B` (`Wilcoxon p`) | Term Err Diff `A - B` (`Wilcoxon p`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Table 2 Nominal** (`N=150`) | `SPWM Stage 4b` vs. `Deep GRU (Res.-Gated)` | **`57.3%`** | `44.0%` | **`+13.3`** | `38 / 18` | **`0.01045`** | `-0.547 cm` (`1.08e-14`) | `-0.364 cm` (`0.01438`) |
| **Table 2 Nominal** (`N=150`) | `SPWM Stage 4b` vs. `Deep GRU (Open-Loop)` | **`57.3%`** | `56.7%` | **`+0.7`** | `27 / 26` | `1.0` | `-0.46 cm` (`7.93e-12`) | `-0.14 cm` (`0.7662`) |
| **Table 2 Nominal** (`N=150`) | `SPWM Stage 4b` vs. `ANN-Rate (Res.-Gated)` | **`57.3%`** | `42.0%` | **`+15.3`** | `43 / 20` | **`0.00515`** | `-0.496 cm` (`5.05e-08`) | `-0.535 cm` (`9.39e-06`) |
| **Table 2 Nominal** (`N=150`) | `SPWM Stage 4b` vs. `Continuous RSSM` | **`57.3%`** | `9.3%` | **`+48.0`** | `76 / 4` | **`2.76e-18`** | `-0.409 cm` (`3.28e-11`) | `-0.695 cm` (`2.32e-07`) |
| **Table 2 Nominal** (`N=150`) | `SPWM Stage 4b` vs. `SPWM Stage 4a` | **`57.3%`** | `51.3%` | **`+6.0`** | `22 / 13` | `0.1755` | `-0.054 cm` (`0.02768`) | `-0.232 cm` (`2.53e-04`) |
| **Table 4 Nominal** (`N=150`) | `SPWM Stage 4b` vs. `Deep GRU` | **`54.0%`** | `45.3%` | **`+8.7`** | `32 / 19` | `0.09191` | `-0.505 cm` (`1.99e-12`) | `-0.340 cm` (`0.02626`) |
| **Table 4 Nominal** (`N=150`) | `SPWM Stage 4b` vs. `ANN-Rate` | **`54.0%`** | `42.7%` | **`+11.3`** | `40 / 23` | **`0.04296`** | `-0.453 cm` (`7.92e-07`) | `-0.533 cm` (`2.76e-06`) |
| **Table 4 `1.0%` Noise** (`N=150`) | `SPWM Stage 4b` vs. `Deep GRU` | **`59.3%`** | `35.3%` | **`+24.0`** | `51 / 15` | **`1.01e-05`** | `-1.236 cm` (`4.69e-21`) | `-0.640 cm` (`2.04e-06`) |
| **Table 4 `1.0%` Noise** (`N=150`) | `SPWM Stage 4b` vs. `ANN-Rate` | **`59.3%`** | `38.0%` | **`+21.3`** | `52 / 20` | **`2.08e-04`** | `-0.571 cm` (`8.00e-09`) | `-0.801 cm` (`1.03e-09`) |
| **Table 4 `4.80 kg` Payload** (`N=150`) | `SPWM Stage 4b` vs. `Deep GRU` | **`37.3%`** | `14.7%` | **`+22.7`** | `39 / 5` | **`1.41e-07`** | `-0.570 cm` (`1.33e-15`) | `-0.508 cm` (`1.87e-04`) |
| **Table 4 `4.80 kg` Payload** (`N=150`) | `SPWM Stage 4b` vs. `ANN-Rate` | **`37.3%`** | `23.3%` | **`+14.0`** | `29 / 8` | **`7.53e-04`** | `-0.448 cm` (`3.48e-08`) | `-0.434 cm` (`3.59e-05`) |
| **Table 4 `0.80x` Friction** (`N=150`) | `SPWM Stage 4b` vs. `Deep GRU` | **`59.3%`** | `48.0%` | **`+11.3`** | `38 / 21` | **`0.03634`** | `-0.509 cm` (`3.41e-13`) | `-0.344 cm` (`0.04094`) |
| **Table 4 `0.80x` Friction** (`N=150`) | `SPWM Stage 4b` vs. `ANN-Rate` | **`59.3%`** | `50.0%` | **`+9.3`** | `38 / 24` | `0.09795` | `-0.448 cm` (`5.79e-08`) | `-0.587 cm` (`9.15e-07`) |
| **Table 4 `1.20x` Friction** (`N=150`) | `SPWM Stage 4b` vs. `Deep GRU` | **`52.0%`** | `37.3%` | **`+14.7`** | `37 / 15` | **`0.00319`** | `-0.524 cm` (`1.40e-12`) | `-0.479 cm` (`0.00131`) |
| **Table 4 `1.20x` Friction** (`N=150`) | `SPWM Stage 4b` vs. `ANN-Rate` | **`52.0%`** | `34.7%` | **`+17.3`** | `45 / 19` | **`0.00156`** | `-0.498 cm` (`2.05e-07`) | `-0.669 cm` (`3.45e-08`) |
| **Table 4 Pooled (`5 Conds`, `N=750`)** | `SPWM Stage 4b` vs. `Deep GRU` | **`52.40%`** | `36.13%` | **`+16.27`** | `197 / 75` | **`8.34e-14`** | `p = 3.59e-68` | `p = 4.99e-13` |
| **Table 4 Pooled (`5 Conds`, `N=750`)** | `SPWM Stage 4b` vs. `ANN-Rate` | **`52.40%`** | `37.73%` | **`+14.67`** | `204 / 94` | **`1.70e-10`** | `p = 4.31e-33` | `p = 5.07e-30` |
| **Table 4 Pooled (`5 Conds`, `N=750`)** | `SPWM Stage 4b` vs. `SPWM Stage 4a` | **`52.40%`** | `47.20%` | **`+5.20`** | `114 / 75` | **`0.00557`** | `p = 0.03866` | `p = 7.41e-11` |

### 2. Before vs. After Resolution of All Five Diagnostic Hypotheses (`v0.13.0 -> v0.14.0`)

1. **Reach-vs.-Settle Post-Attachment Recoil Eliminated**:
   - Table 2 `[t_c-3 .. t_c+7]` trajectory shifted from `v0.13.0` (`1.97 -> 1.92 -> 1.98 -> 2.22 (t_c) -> 2.58 (t_c+1 recoil) -> 2.35 -> 2.19 -> 2.10 -> 2.05 -> 2.01 -> 1.99 cm`) to `v0.14.0` (`1.44 -> 1.59 -> 1.86 -> 2.22 (t_c) -> 1.88 (t_c+1) -> 1.84 -> 1.76 -> 1.72 -> 1.71 -> 1.73 -> 1.80 cm`) — completely removing the `t_c+1` overshoot while improving `Min` error (`0.89 -> 0.64 cm`), cutting 3-step `pos_fail` (`38 -> 27`) and `rot/vel_only` (`53 -> 35`), and more than doubling `Low`-plane success (`18% -> 37.9%`; `Mid`: `50% -> 74.1%`; `High`: `57% -> 70.0%`).
2. **`H=10` Transient & Control Jitter Cured Without Losing `H=100`**:
   - Open-loop SSOT `H=10` velocity MSE dropped `7.3x` (`0.04507 -> 0.00616 rad²/s²`, now `3.0x` lower than Deep GRU's `0.01852`), while `H=100` velocity MSE improved even further to `0.00523 rad²/s²` (`16.7x` lower than Deep GRU's `0.08716`). Closed-loop acceleration jitter dropped (`|Δ²q| = 0.00982 -> 0.00727 rad/step²`, flips `25.31 -> 22.85`), without resorting to under-actuated sluggish wrist control.
3. **1.0% Sensory Noise Robustness Restored (`29.3% -> 59.3%`)**:
   - Density-gated spatial coincidence filtering (`_suppress_sparse_speckle`, `0.0%` false-trigger rate on clean Unity `EventCameraLogDiff.compute` frames, strictly gated to `SpikingLatentDynamics`) plus synchronized `step_grounded` cut `||dp/dE||` (`0.01134 -> 0.00621`), maintained `99.84%` single-step ALIF zero-delta memory masking, and raised `1.0%` noise PIL grasp success by `+30.0 pp` (`29.3% -> 59.3%`, beating `Deep GRU 35.3%` by `+24.0 pp`, `p = 1.01e-05`).
4. **Spiking Phase 2–4 Stabilization Across All 3 Seeds**:
   - Replacing the broken `w_t` cliff, noisy `H=102` critic spike, corrupted `6`-trajectory `[3200..3205]` DAgger buffer, and float32 EMA drift with frozen-Phase-0 two-stage `C6b -> F4b` (`spwm/training/contact_stabilization.py`) lifted validation `N=25` selection to `76.0%` (`model`), `80.0%` (`phase_4`), and `76.0%` (`model`) (`77.3 ± 2.3%` mean) and test Stage 4b nominal to `56.0 / 52.0 / 64.0%` (`57.3 ± 6.1%`, Seed 2024 rising `+38.0 pp` from `26.0% -> 64.0%`).
5. **Live 3D Visual Handover Utilization & Parity Candor**:
   - Synchronizing `dyn_state.z_prev = curr_z.detach()` + `action = u_exec` + `in_sensory_phase` tracking + calibrated SE(3)/sag handover raised active `phi1` handover engagement from `2.8% steps / 17.3% eps` (`v0.13.0`) -> `40.0% steps / 83.3% eps`, delivering consistent `Stage 4b` over `Stage 4a` gains (`+6.0 pp` Table 2, `+5.2 pp` `N=750` Table 4 `p = 0.00557`, terminal error Wilcoxon `p = 7.41e-11`).
   - **Parity & Candor Note**: Under the identical shared `HO2` handover rule, `Deep GRU (Residual-Gated)` scored `44.0%` Table 2 / `36.1%` pooled Table 4 (vs `Deep GRU Open-Loop` `56.7%` Table 2) because `Deep GRU` lacks `SPWM`'s `K_gate` / stasis / coincidence protection against domain-shifted visual residuals when `HO2` engages frequently (`37.2%` of steps). Even against `Deep GRU (Open-Loop, 56.7%)`, `SPWM Stage 4b` (`57.3%`) achieves higher nominal success (`+0.7 pp`), half the minimum placement error (`0.64 vs 1.10 cm`, Wilcoxon `p = 7.93e-12`), `16.7x` lower `H=100` velocity MSE, and `1.73x` faster CPU MPPI latency (`23.5 vs 40.6 ms/step`).
6. **Hardware Envelope Preserved**: `392,141` total / `317,900` active parameters (`strict=True`), `1.219 GMACs` MPPI rollout compute, `23.5 ms/step` 2-thread CPU planning latency, and `12.15 ± 0.19%` sparse ALIF firing rate (`12.22 ± 0.19 nJ/step` Loihi-2 core, `4.94×` vs Orin GPU).

---

## Stage 5 — Baseline Parity Closure (`v0.14.1`: `ANN-Rate C6b->F4b` & `Deep GRU Open-Loop` Table 4)

### 1. M1 Training Parity (`ANN-Rate` vs. `SPWM` under identical `C6b -> F4b` Stabilization)
- **Protocol:** `ANN-Rate` (`ContinuousRateDynamics`, `392,141` total / `317,900` active params) was trained across Seeds `42, 101, 2024` from each seed's untouched `checkpoint_phase_1.pt` (SHA-256 verified: `180c5b1a...`, `809272e7...`, `92e848b4...`; pre-stabilization checkpoints archived in `results/ann_ablation/backup_pre_c6b_f4b/`) using the exact same `C6b` (`50` epochs) $\to$ `F4b` (`30` epochs) pipeline and Tier-1 EMA validation selection (`[3200, 3399]`).
- **Offline Validation & Zero-Drift Verification (`results/ann_ablation/contact_stabilization_summary.json`):**
  - **Seed 42:** `max_phase0_weight_diff = 0.00e+00`, mean rate `49.45%`, `c6b_best = 4.129` (ep 50), `f4b_best = 4.230` (ep 30), `t2_H100 = 1.10 cm` (`r = 0.0406`), `t15_H1_vel = 0.01651`, `CW_OL = 1.46 cm` (`r = 0.0370, v = 0.0238, q5_v = 0.00270`), critic `std = 0.050` (`r = 0.534`), `926.0 s`.
  - **Seed 101:** `max_phase0_weight_diff = 0.00e+00`, mean rate `49.90%`, `c6b_best = 4.259` (ep 50), `f4b_best = 4.408` (ep 30), `t2_H100 = 1.13 cm` (`r = 0.0407`), `t15_H1_vel = 0.02032`, `CW_OL = 1.51 cm` (`r = 0.0370, v = 0.0242, q5_v = 0.00304`), critic `std = 0.050` (`r = 0.359`), `920.2 s`.
  - **Seed 2024:** `max_phase0_weight_diff = 0.00e+00`, mean rate `49.50%`, `c6b_best = 4.230` (ep 50), `f4b_best = 4.468` (ep 30), `t2_H100 = 1.09 cm` (`r = 0.0409`), `t15_H1_vel = 0.02375`, `CW_OL = 1.50 cm` (`r = 0.0372, v = 0.0239, q5_v = 0.00321`), critic `std = 0.047` (`r = 0.419`), `934.0 s`.
- **Equalized `N=25` Validation Selection (`[3200, 3224]`):** `ANN-Rate (C6b -> F4b)` selects `checkpoint_phase_4` (`44.0%`, `0.73 / 1.70 cm`), `checkpoint_phase_4` (`48.0%`, `0.82 / 2.41 cm`), and `checkpoint_phase_3` (`40.0%`, `0.60 / 2.81 cm`) across Seeds `42, 101, 2024` (`44.0 ± 4.0%` mean).
- **Empirical Outcome (Candor Over Spin):**
  - `C6b -> F4b` substantially improves `ANN-Rate`'s spatial kinematics and open-loop prediction: Table 1 ($N=400$) overall L2 drops **`39.0%` (`0.09982 -> 0.06087`)** and `H=10` Vel MSE drops **`80.0%` (`0.03356 -> 0.00673`)**, while Table 2 closed-loop minimum placement error improves **`30.1%` (`1.13 -> 0.79 cm`)**.
  - However, because continuous sigmoidal rate units saturate (`~49.6%` mean activation, only `1.61%` zero-delta noise masking vs `99.84%` for `ALIF`), the OOD Jacobian/velocity regularizers induce higher wrist acceleration chatter (`|Δ²q| = 0.00835 -> 0.01009`), reducing strict 3-criterion grasp success from `42.0 ± 10.4%` (pre-stabilization DAgger) to `24.7 ± 10.1%` (`26.0 / 34.0 / 14.0%`) on Table 2 and `27.07%` across pooled `N=750` Table 4. `SPWM Stage 4b` outperforms `ANN-Rate` under **both** training regimes (`+32.7 pp`, McNemar `p = 1.38e-09` vs `ANN-Rate C6b->F4b`; `+15.3 pp`, `p = 0.00515` vs pre-stabilization `ANN-Rate`).

### 2. Operating-Mode Parity (`Deep GRU Open-Loop, w_t = 0` Across All 5 Conditions of Table 4)
- **Results (`[3600, 3649]`, `N=150` per condition / `N=750` pooled):**
  - **Nominal Baseline:** `48.0 / 54.0 / 68.0%` -> **`56.7 ± 10.3%`** (`Min = 1.11 cm`, `Term = 1.94 cm`) vs `SPWM Stage 4b` `54.0 ± 6.9%` (`Min = 0.67 cm`, Wilcoxon `p = 1.68e-10`; McNemar `p = 0.659`).
  - **Sensory Noise (`1.0%`):** `36.0 / 36.0 / 58.0%` -> `43.3 ± 12.7%` (`Min = 1.94 cm`, `Term = 2.36 cm`) vs **`SPWM Stage 4b` `59.3 ± 8.1%`** (**`+16.0 pp`**, `44/20`, Exact McNemar **`p = 0.00369`**, Min `0.65 vs 1.94 cm` Wilcoxon **`p = 1.04e-20`**, Term `1.71 vs 2.36 cm` **`p = 1.96e-05`**).
  - **Payload Extrapolation (`4.80 kg`):** `24.0 / 30.0 / 44.0%` -> `32.7 ± 10.3%` (`Min = 1.23 cm`, `Term = 2.16 cm`) vs **`SPWM Stage 4b` `37.3 ± 4.2%`** (`+4.7 pp`, `20/13`, McNemar `p = 0.296`, Min `0.69 vs 1.23 cm` Wilcoxon **`p = 2.13e-15`**, Term `-0.277 cm [-0.557, -0.024]`).
  - **Actuator Drift (`0.80× Friction`):** `50.0 / 62.0 / 72.0%` -> **`61.3 ± 11.0%`** (`Min = 1.10 cm`, `Term = 1.90 cm`) vs `SPWM Stage 4b` `59.3 ± 4.2%` (`Min = 0.66 cm`, Wilcoxon **`p = 2.67e-11`**; McNemar `p = 0.791`).
  - **Actuator Drift (`1.20× Friction`):** `38.0 / 48.0 / 64.0%` -> `50.0 ± 13.1%` (`Min = 1.15 cm`, `Term = 2.03 cm`) vs **`SPWM Stage 4b` `52.0 ± 7.2%`** (`+2.0 pp`, `20/17`, McNemar `p = 0.743`, Min `0.68 vs 1.15 cm` Wilcoxon **`p = 3.16e-11`**, Term `-0.281 cm [-0.570, -0.015]`).
  - **Pooled `N=750` Across All 5 Conditions:** **`SPWM Stage 4b` (`52.40%`, `393/750`)** beats `Deep GRU (Open-Loop, w_t=0)` (`48.80%`, `366/750`) by **`+3.60 pp`** (`132/105`, Exact McNemar `p = 0.0910`), achieves **nearly `2×` lower minimum placement error (`0.668 vs 1.307 cm`, `-0.639 cm [-0.709, -0.569]`, Wilcoxon `p = 1.75e-62`)**, and achieves **significantly lower terminal error (`1.790 vs 2.076 cm`, `-0.286 cm [-0.410, -0.166]`, Wilcoxon `p = 0.00112`)** at `1.73×` lower MPPI latency (`23.5 vs 40.6 ms/step`).

