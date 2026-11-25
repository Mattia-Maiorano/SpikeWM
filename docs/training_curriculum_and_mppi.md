# 02 — Training Curriculum, Loss Formulations & MPPI Control (v0.15.0)

---

## 1. Phase 0: Grounded State Estimator (`train_representation`)

Implemented in [RepresentationPhaseStrategy](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/representation.py#L15-L123) (`123` lines) using config [results/spwm_v0_12_4_train_representation/config.yaml](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_representation/config.yaml):

* **Gradient Isolation (`representation.py:21-31,47-51`):** `predictor` and `critic` are frozen (`requires_grad=False`); only `encoder`, `dynamics`, `sensory_predictor`, and `physical_decoder` train. `dynamics.action_proj` is zero-initialized ([dynamics.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/dynamics.py#L84)).
* **Optimizer & Cosine Schedule (`representation.py:34-45,100-103`):** Adam across 5 parameter groups:
  * `encoder`, `dynamics` (non-`beta_`), `sensory_predictor`: `lr = 1e-4` (`TrainingConfig.learning_rate`), `weight_decay = 5e-4`.
  * `dynamics` (`beta_*` leak parameters): `lr = 0.5 * 1e-4 = 5e-5`, `weight_decay = 0.0`.
  * `physical_decoder`: `probe_lr = 2e-4`, `probe_weight_decay = 1e-4`.
  * Cosine annealing scales all parameter group LRs from $1.0\times \to 0.20\times$ across `epochs = 160` (`grad_clip_norm = 0.8`).
* **Phase 0 Total Loss ([losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L124-L200)):**
  $$\mathcal{L}_{\text{Phase 0}} = \lambda_{\text{kin}}\mathcal{L}_{\text{kinematic}} + \lambda_{\text{deriv}}\mathcal{L}_{\text{deriv}} + \lambda_{\text{smooth}}\mathcal{L}_{\text{smooth}} + \lambda_{\text{kin\_sm}}\mathcal{L}_{\text{kin\_smooth}} + \lambda_{\text{spk}}\mathcal{L}_{\text{spike\_bal}} + \lambda_{\text{sens}}\mathcal{L}_{\text{sensory}}$$
  with defaults (`LossConfig`, `config.py:303-315`): $\lambda_{\text{kin}}=5.0$, $\lambda_{\text{deriv}}=1.0$, $\lambda_{\text{smooth}}=0.1$, $\lambda_{\text{kin\_sm}}=0.5$, $\lambda_{\text{spk}}=0.25$, $\lambda_{\text{sens}}=1.0$:
  1. `l_kinematic`: $\operatorname{MSE}_{\text{sum}}(\hat{\mathbf{q}}^*, \mathbf{q}^*) + \operatorname{MSE}_{\text{sum}}(\hat{\mathbf{p}}^*, \mathbf{p}^*)/\sigma_v^2 + 40.0\big(\operatorname{MSE}_{\text{sum}}(\mathbf{p}_{\text{ee}}, \mathbf{p}_{\text{ee}}^*) + 0.5\,\operatorname{MSE}_F(\mathbf{R}_{\text{ee}}, \mathbf{R}_{\text{ee}}^*)\big)$ via [DifferentiableForwardKinematics](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/kinematics.py#L52).
  2. `l_derivative`: $\operatorname{MSE}_{\text{sum}}(\mathbf{q}_{t+1}-\mathbf{q}_t, \Delta t\,\mathbf{p}_t[:, :q_{\text{dim}}])$.
  3. `l_smoothness`: $\operatorname{SmoothL1}_{\beta=0.1,\text{sum}}(\mathbf{p}_{t+1}, \mathbf{p}_t)$.
  4. `l_kinematic_smooth` (`losses.py:95-121,166-168`): Calls `_decoded_kinematic_temporal_loss(..., reduce_joint_sum=True)` summing across joints: finite-difference velocity loss + `0.25 * vel_mid` consistency + `0.5 * ddq_loss`, where `ddq_pred = (pos_pred[:, 2:] - 2*pos_pred[:, 1:-1] + pos_pred[:, :-2]) / dt`.
  5. `l_spike_balance` (`losses.py:171-180`): $\sum_i (\bar{s}_i - 0.12)^2 + 4.0\sum_i \operatorname{ReLU}(0.02 - \bar{s}_i)^2 + 2.0\sum_i \operatorname{ReLU}(\bar{s}_i - 0.45)^2$ (`target_spike_rate = 0.12`).
  6. `l_sensory`: $\operatorname{MSE}_{\text{sum}}(\boldsymbol{\varepsilon}_t, \mathbf{0})$.
* **Scoped Checkpoint Handoff ([checkpoints.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/checkpoints.py#L68-L91)):** `load_representation_checkpoint` loads `encoder`, `sensory_predictor`, `dynamics`, and `physical_decoder` each with `strict=True`, leaving `predictor` and `critic` untouched.

---

## 2. Phase 1 Warmup (`train_m1`) & `v0.14.2` Two-Stage Contact Stabilization (`C6b -> F4b`)

### 2.1 Phase 1 Nominal Warmup & Legacy Latch Curriculum (`train_m1`)
Implemented in [M1PhaseStrategy](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/m1_nominal.py#L24-L145) (`145` lines) and orchestrated by [BaseTrainer](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/engine.py#L190-L316) using [results/spwm_v0_12_4_train_m1/config.yaml](file:///Users/Mattia/Desktop/Studies/Temp/results/spwm_v0_12_4_train_m1/config.yaml):

* **Frozen Representation & Optimizer (`m1_nominal.py:27-39`, `engine.py:236-239`):** Representation stays in `eval()` with `requires_grad=False`. Adam updates `model.predictor` and `model.critic` (`lr = 1e-4`, `weight_decay = 5e-4`, dropping to `5e-5` in Latch Phase 4).
* **Base Phase 1 Loss ([losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L203-L298)):**
  $$\mathcal{L}_{\text{Phase 1}} = \mathcal{L}_{M_1,\text{latent}} + 1.0\,\mathcal{L}_{\text{kin\_M1}} + w_{\text{critic}}\,\mathcal{L}_{\text{critic}}$$
  including latent MSE with `2.0x` position / `3.0x` velocity contact-window weights, decoded SE(3) Frobenius/position MSE, and discounted Monte Carlo value critic $V^*_t = \|\mathbf{p}_{\text{ee}}-\mathbf{p}^*_{\text{ee}}\|_2 + (1 - \cos\theta_{\text{err}}) + 0.95\,V^*_{t+1}$.
* **Original 4-Phase Latch Forensic (`noise.py:46-154`, superseded after `checkpoint_phase_1.pt`):**
  1. Phase 1 (`w_t = 0.60`, `alpha = 0.0`, `dagger_ratio = 0.0`) produces clean `checkpoint_phase_1.pt` before the irreversible Phase 2 cliff (`7`-epoch `w_t -> 0` drop), noisy full-horizon `H=102` critic spike, and corrupted `6`-trajectory (`[3200..3205]`) Python-ODE DAgger buffer degraded Seeds `101` and `2024` in later phases.
  2. Therefore, the canonical `v0.14.2` pipeline preserves each seed's untouched **`checkpoint_phase_1.pt`** and executes [M1PhaseStrategy.stabilize_contact](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/phases/m1_nominal.py#L136-L145) (`C6b -> F4b`), overwriting `checkpoint_phase_2.pt`, `checkpoint_phase_3.pt`, `checkpoint_phase_4.pt`, `model.pt`, and `best_model.pt` cleanly.

### 2.2 Canonical `v0.14.2` Two-Stage Contact Stabilization & OOD Symplectic Alignment (`C6b -> F4b`)
Implemented in [spwm/training/contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py) and [experiments/train_m1_contact_stabilization.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_m1_contact_stabilization.py) using [ContactStabilizationConfig](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L46-L104):

* **Frozen Phase 0 Parity & Zero-Drift EMA:** `freeze_phase0_and_verify` freezes all `167,148` Phase 0 parameters and updates only the `224,993` trainable `predictor + critic` weights (`392,141` total). Because float32 EMA previously drifted frozen batch/projection tensors slightly across restarts, [EMATracker.update](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/replay_buffer.py#L50-L66) now updates only `requires_grad` float tensors (`ema_decay = 0.990`), guaranteeing exact **`max_phase0_weight_diff = 0.0` (`0.00e+00`)** across all seeds (`42, 101, 2024`).
* **Alive Critic & Optimizer:** Adam with `CosineAnnealingLR` updates `predictor` (`wd_predictor = 1e-4`) and `critic` (`lr_critic = 3e-4`, **`weight_decay = 0.0`** to prevent prior weight-decay collapse). Cached Phase 0 features (`Phase0FeatureCache`) accelerate `batch_size = 64` dual-stream rollouts (see [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) Section 1.1 for per-seed `critic_corr` and MPS wall-clock metrics).
* **Stage 1 — `C6b` Contact-Window & Wrist Stabilization (`50` epochs, `lr_predictor: 1e-4 -> 2e-5`):**
  * **Dual-Stream BPTT:** Combines full-horizon Stream A (`stream_a_weight = 1.0`, `t_start = 2`, active-perception blend `w_a` fading `0.25 -> 0.0` linearly over `10` epochs) with `H=12` mid-motion/contact-window open-loop Stream B (`stream_b_weight = 1.5`, `_sample_stream_b_starts`: `50%` pre-contact `[t_c-6, t_c-1]`, `40%` early `[min, t_c-7]`, `10%` post-contact `[t_c, t_c+6]`).
  * **Contact-Window Geodesic & Wrist-Weighted Loss ([losses.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L301-L436)):** [compute_contact_step_weights](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L323-L334) emphasizes `[t_c - 2, t_c + 10]` (`pre_steps=2, post_steps=10, contact_step_weight = 2.0`). [compute_contact_kinematic_loss](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L337-L436) combines:
    * Latent MSE ($\lambda_{\text{latent}} = 0.20$, $\lambda_{\text{pos\_lat}} = 1.0$, $\lambda_{\text{vel\_lat}} = 0.5$).
    * Decoded joint kinematics with wrist-weighted velocity ($\lambda_{\text{pos\_kin}} = 3.0$, $\lambda_{\text{vel\_kin}} = 5.0$, `joint_vel_weights = (1.0, 1.0, 1.0, 1.5, 1.2, 2.5)` targeting distal wrist lag/chatter on `q_3..q_5`).
    * Explicit Cartesian L2 + MSE (`w_ee_mse = 40.0`, `w_ee_l2 = 10.0`), singularity-free $\text{SO}(3)$ geodesic error `(1 - cos theta) + 0.5*theta` via [compute_geodesic_so3_loss](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/losses.py#L301-L320) (`w_rot_geo = 15.0`, `w_rot_frob = 0.0`), decoded smoothness (`w_smooth = 1.0`), and Stream-B Monte Carlo critic (`w_critic = 0.25`).
  * **Action-Jacobian Sensitivity Hinge ([compute_action_jacobian_hinge](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L554-L577)):** Finite-difference hinge (`du ~ N(0, 0.05^2)`) weighted by `w_jac = 0.25` penalizes excessive action sensitivity $\operatorname{ReLU}(S_q - 0.20) + 0.25\operatorname{ReLU}(S_p - 0.60)$. Saves mid snapshot at ep `25` (`checkpoint_phase_2.pt`) and EMA winner to `checkpoint_phase_3.pt`.
* **Stage 2 — `F4b` OOD Velocity & Symplectic Alignment (`30` epochs, `lr_predictor: 1e-4 -> 1e-5`, initialized from end-`C6b` winner):**
  Adds three targeted regularizers atop the dual-stream `C6b` objective to eliminate off-manifold action-Jacobian sign-flips (especially Seed 2024 `q_3` / mid-trajectory velocity blowups under OOD MPPI actions):
  1. **Exact Row/Column Jacobian Symplectic Alignment ([compute_jacobian_symplectic_alignment](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L580-L618)):** Differentiates $J_q = \partial \hat{\mathbf{q}}_{t+1}/\partial \mathbf{u}_t$ and $J_v = \partial \hat{\mathbf{p}}_{t+1}/\partial \mathbf{u}_t$ (`n_jac = 16`), enforcing positive row/column cosine alignment (`w_row = 0.70`, `w_col = 0.25`, margin `0.5`) plus scaled symplectic matching `0.75 * 10.0 * ||J_q - dt * J_v||^2`.
  2. **OOD AR(1) Symplectic & Velocity-Bound Rollout ([compute_ood_symplectic_losses](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L621-L669)):** Rolls `M1` forward `k_ood = 6` steps under AR(1) action perturbations ($\beta = 0.70$, $\sigma_{\text{ood}} = 0.35$, `n_ood = 32`), penalizing discrete-velocity mismatch `(q_t - q_{t-1})/dt - v_t` (`w_ood_symp = 1.25`) and excessive speed (`w_v_bound = 0.80` for `|v| > 2.2` plus `2x` penalty on `|v_3| > 0.30`).
  3. **Drifted-Latent Velocity-Match Loss ([compute_drifted_vmatch_loss](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L672-L729)):** Perturbs starting latents ($\sigma_q \le 0.30$, $\sigma_p \le 0.80$, `80%` probability) and rolls `k_drift = 16` steps under mixed `50%` OOD-perturbed expert actions / `50%` perturbed grasping-hold anchors, matching decoded velocity `vel_head(p_t)` toward detached finite differences `((q_t - q_{t-1})/dt).detach()` with `joint_weights = (1.0, 1.0, 1.0, 3.0, 1.0, 1.0)` and `w_vmatch_drift = 2.50`.
* **Tier-1 Multi-Horizon EMA Validation Selection ([compute_stabilization_selection_score](file:///Users/Mattia/Desktop/Studies/Temp/spwm/training/contact_stabilization.py#L891-L916)):** Selects strictly on the offline validation slice `[3200, 3399]` (`--val-end 3400` default within `[3200, 3600)`, zero test leakage) minimizing:
  $$\text{score} = \text{cw\_ee\_cm} + 25\,\text{cw\_rot} + 15\,\text{cw\_vel} + 10\,\text{cw\_q5\_vel} + 25\,\text{t15\_h1\_vel} + 0.5\,\text{t15\_h10\_ee} + 0.5\,\text{t2\_h100\_ee} + \text{penalties}$$
  with penalty triggers if `t2_h100_ee > 1.85 cm` or `critic_std < 0.02`. Emits `checkpoint_phase_4.pt`, `model.pt`, `best_model.pt`, and `contact_stabilization_metrics.json`.

---

## 3. Open-Loop Soft-Fade vs. Closed-Loop Residual Handover

1. **Open-Loop Rollout Soft-Fade ([rollout.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/models/rollout.py#L208-L277)):** During `phase_flags == 1`, `rollout_latent` blends $\mathbf{z}_{t+1} = (1 - w_t)\mathbf{z}_{\text{pred}} + w_t \mathbf{z}_{\text{grounded}}$ where $w_t = \operatorname{clamp}(g_{\text{steps}} / 4, 0, 1) \cdot w_{\max}$ ($w_{\max} = 0.60$, reaching `0.15 -> 0.30 -> 0.45 -> 0.60` only while `act_val > activity_threshold` in `dynamics.py:192-195`). Upon entering `phase_flags == 2`, `fade_counter == 1` applies $0.50\,w_{\max} = 0.30$, then drops to `0.00`.
2. **Synchronized Closed-Loop `step_grounded` ([benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L498-L560)):** At every closed-loop step, `step_grounded` synchronizes `sync_state.z_prev = curr_z.detach()` to the active MPPI latent state and passes the actually executed physical action `action = u_exec.unsqueeze(0)` (instead of stale internal action/latent buffers), updates `SpikingLatentDynamics` via density-gated `_suppress_sparse_speckle` (`p_g > 0.005`), and preserves exact `in_sensory_phase = (phase_flags[t] == 1)` tracking with `grounded_steps = 0` outside $\phi_t = 1$.
3. **Calibrated SE(3) & Sag-Aware Residual-Gated Handover (`HO2`, [benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L236-L264)):** During $\phi_t = 1$, live Unity 3D `EventCameraLogDiff.compute` frames produce $\mathbf{z}_{\text{obs}}$ via `step_grounded` (`SPWM` / `ANN-Rate`) or `step_online` (`ContinuousRSSM` / `DeepGRUPredictor`). Under `--baseline-handover-mode residual_gated` (default), decoded SE(3) errors `dist_pred`, `rot_pred`, `dist_obs`, `rot_obs` against `target_final_mat` govern $w_t$ identically across all architectures:
   * **Hard position override:** `dist_pred > tau` (`0.026 m` default) **and** `dist_obs < 0.025 m` **and** `rot_obs < 0.049 rad` $\implies w_t = 0.85$.
   * **Orientation correction branch:** `rot_pred > 0.045 rad` **and** `rot_obs < rot_pred - 0.005` **and** `dist_obs < 0.030 m` **and** `rot_obs < 0.055 rad` $\implies w_t = 0.50$.
   * **Position residual scaling:** `dist_obs < dist_pred` **and** `rot_obs < 0.08 rad` $\implies w_t = 0.40 \cdot \operatorname{clip}((\text{dist\_pred} - 0.020) / 0.035,\, 0,\, 1)$.
   * Otherwise: $w_t = 0.00$ (**3-branch RGH**). Calibrated `HO2` + synchronized `step_grounded` (`action = u_exec`) delivers consistent closed-loop improvements over `Stage 4a` ($w_t \equiv 0$; see [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md) Section 3.1).

---

## 4. MPPI Control & `N=25` Held-Out Validation Selection

* **Latent MPPI Cost ([mppi_controller.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_controller.py#L406-L551), [MPPIConfig](file:///Users/Mattia/Desktop/Studies/Temp/spwm/contracts/config.py#L341-L370)):** Evaluates `K=256`, `H=10`, `N_iter=3`, `temperature=0.20`, `nominal_update_gamma=0.60`, `max_action_delta=0.10`, `noise_sigma=0.08` (`1.6x` shoulder, `1.4x` elbow, `noise_beta=0.90`):
  $$\mathcal{C}_k = \sum_{h=1}^{H}\Big[w_{\text{pos}}\|\mathbf{p}_{\text{ee},h}-\mathbf{p}^*_h\|_2 + w_{\text{rot}}\big((1-\cos\theta_h) + 0.5\,\theta_h\big) + w_{\text{jerk}}\|\Delta\mathbf{u}_h\|_2^2 - w_{\text{prog}}\,\alpha_h\,(\Delta\mathbf{p}_h\cdot \hat{\mathbf{d}}_h) + w_{\text{damp}}(1-\alpha_h)\|\Delta\mathbf{p}_h\|_2\Big]$$
  $$+\; w_{\text{j\_acc}}\sum \|\Delta^2\hat{\mathbf{q}}_h\|_2^2 + w_{\text{j\_lim}}\sum \big(\operatorname{ReLU}(\hat{\mathbf{q}}_h - \mathbf{q}_{\max}) + \operatorname{ReLU}(\mathbf{q}_{\min} - \hat{\mathbf{q}}_h)\big)^2 + \gamma^H (w_{\text{critic}}\,w_{\text{pos}}\,V(\mathbf{z}_H))$$
  with `w_pos=80.0`, `w_rot=100.0`, `w_jerk=4.0`, `w_progress=50.0`, `w_damping=12.0`, `w_joint_accel=15.0`, `w_joint_limit=50.0`, `w_critic=0.0`, `gamma_discount=0.95`, and deadband factor $\alpha_h = \operatorname{clamp}((e_{\text{pos},h} - 0.03)/0.10, 0, 1)$.
  * **Aligned Episode Indexing & 2-Stage SE(3) Lookahead ([benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L328-L429)):** `t_contact = obs0.grasp_lock_step` (from `ActiveGraspLockStep` = `setupHoldSteps + _activeBlindApproachSteps` / `approachEnd` in [UnityClosedLoopBridge.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/UnityClosedLoopBridge.cs#L331) and [ActionConditionedController.cs](file:///Users/Mattia/Desktop/Studies/Temp/sim/Assets/Scripts/ActionConditionedController.cs#L115), strictly asserted `== p1[0] + 7`), evaluating the loaded-heft window `t_start = max(5, t_contact - 20)` to `t_end = min(t_contact + 10, q_gt.shape[0] - 1)` (`104` for `T=105`) with `u_exec` parity. Horizon steps `t + tau <= t_contact` target `target_grasp_mat`, while `t + tau > t_contact` track the per-step loaded-heft trajectory `all_target_mats[min(t + tau, t_end)]` (`FK(q*_{min(t + tau, t_end)})`).
  * **Grasp Success Criteria ([mppi_scorer.py](file:///Users/Mattia/Desktop/Studies/Temp/spwm/evaluation/mppi_scorer.py#L21-L61)):** An episode succeeds iff (i) `t == t_contact` `< 3.0 cm` proximity-gated latching succeeds (`payload_attached == True`), (ii) end-effector position error stays `< 3.0 cm` across the final settling window, (iii) terminal $\text{SO}(3)$ orientation error `< 0.05 rad`, and (iv) terminal joint velocity $\|\dot{\mathbf{q}}(t_{\text{grasp}})\|_2 < \tau_{\text{vel}} = \max(1.5, 1.1\|\dot{\mathbf{q}}^*_{t_{\text{grasp}}}\|_2)\,\text{rad/s}$.
* **Equalized Unity PhysX 4 `N=25` Validation Selection (`[3200, 3224]`, [run_unity_pil_val_selection.py](file:///Users/Mattia/Desktop/Studies/Temp/scripts/run_unity_pil_val_selection.py)):**
  Before any test evaluation on `[3600, 3649]`, all `42` candidate checkpoints across `SPWM` (5 per seed: `checkpoint_phase_1..4`, `model`), `ANN-Rate` (5 per seed), `Continuous RSSM` (2 per seed: `model_pre_dagger_60ep`, `model`), and `Deep GRU` (2 per seed: `model_pre_equalized_18ep`, `model`) are evaluated identically in Unity PhysX 4 PIL (`results/unity_pil/val_checkpoint_selection.json`). Winners per seed are selected by `max(grasp_success_rate_pct)`, with deterministic tie-breakers `min(terminal_error_cm)` then `min(terminal_placement_accuracy_cm)`.
* **Optimization & Training Budget Parity ([training_budget_parity.json](file:///Users/Mattia/Desktop/Studies/Temp/results/unity_pil/training_budget_parity.json)):** Both `SPWM` and `ANN-Rate` train Phase 0 (`160` epochs, disjoint), Phase 1 (`240/240/260` epochs for `SPWM` seeds `42/101/2024`; `240/240/240` epochs for `ANN-Rate` to `checkpoint_phase_1.pt`), and the identical two-stage `C6b -> F4b` stabilization (Section 2.2). `Continuous RSSM` and `Deep GRU` backpropagate end-to-end across full 105-step trajectories with AR(1) + DAgger replay.
* **Per-Seed Results & Wall-Clock Tables:** See [benchmarks_evidence_and_replication.md](file:///Users/Mattia/Desktop/Studies/Temp/docs/benchmarks_evidence_and_replication.md#L11-L38) Sections 1.1–1.2 for all per-seed `C6b -> F4b` parity metrics, `N=25` validation selection outcomes, and MPS wall-clock budgets.

---

## 5. Training Replication Commands

```bash
# 1. Phase 0: Representation Estimator (160 epochs)
.venv/bin/python experiments/train.py \
  --config results/spwm_v0_12_4_train_representation/config.yaml \
  --mode train_representation --epochs 160 --output-dir results/spwm_v0_12_4_train_representation

# 2. Phase 1 Warmup + Multi-Seed Pre-Stabilization Checkpoints (Seeds 42, 101, 2024)
.venv/bin/python experiments/train.py \
  --config results/spwm_v0_12_4_train_m1/config.yaml \
  --mode train_m1 --epochs 240 --weighted-sampling \
  --representation-checkpoint results/spwm_v0_12_4_train_representation/model.pt \
  --output-dir results/spwm_v0_12_4_train_m1
.venv/bin/python experiments/train_multiseed.py \
  --seeds 101 --rep-epochs 160 --m1-epochs 240 --output-dir results/multiseed
.venv/bin/python experiments/train_multiseed.py \
  --seeds 2024 --rep-epochs 160 --m1-epochs 260 --output-dir results/multiseed

# 3. Canonical v0.14.2 M1 Contact Stabilization & OOD Symplectic Alignment (C6b -> F4b) for SPWM & ANN-Rate
PYTHONPATH=. .venv/bin/python experiments/train_m1_contact_stabilization.py \
  --model-type spwm --seeds 42 101 2024 --device mps
PYTHONPATH=. .venv/bin/python experiments/train_m1_contact_stabilization.py \
  --model-type ann_rate --seeds 42 101 2024 --device mps

# 4. Parameter-Matched ANN-Rate Base Phase 0 + Phase 1 Warmup (per seed, 160 rep + 240 M1 epochs)
.venv/bin/python experiments/train_ann_ablation.py --seed 42 --output-dir results/ann_ablation

# 5. Equalized Continuous Recurrent Baselines (Multi-Step SE(3) + AR(1) + ClosedLoopBuffer DAgger)
.venv/bin/python experiments/train_baselines.py \
  --config results/spwm_v0_12_4_train_m1/config.yaml \
  --checkpoint results/spwm_v0_12_4_train_m1/model.pt \
  --m1-metrics results/spwm_v0_12_4_train_m1/metrics_spwm_v0_12_4.json \
  --models deep_gru --seed 101 --epochs 80 --patience 20 --lr 3e-4 \
  --enable-dagger-ar1 --ar1-warmup-epochs 10 --ar1-ramp-epochs 20 --ar1-target-alpha 0.25 \
  --dagger-start-epoch 15 --dagger-frequency 5 --device mps --output-dir results/multiseed_rssm/seed_101
```

---

## 6. Baselines & Three PIL Operating Regimes

1. **Reactive Behavior Cloning (`ReactiveBCPolicy`, `322,210` params; [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py#L44-L105,L295-L373)):** `EventEncoder` (`15,904`) + `GRUCell(134, 242)` (`274,428`) + `MLP(242 -> 128 -> 6)` (`31,878`), trained `50` epochs (`scheduled_sampling -> 0.50`, `MSE + 0.1 * action_smooth`).
2. **Privileged State-Oracle Jacobian-IK + PD (`mode == "fixed_pd"`; [benchmark_classical_and_bc.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_classical_and_bc.py#L108-L138,L231-L242)):** Reads true physical joint angles `q_phys` directly without vision (`OnlineEventCameraStream` uncalled) and uses oracle `t_c`; calibrated to `2.85 kg` mean payload (`kp = 18.0`, `kd = 0.80`; supports both `--unity-pil` Unity PhysX 4 and legacy Python ODE).
3. **Equalized Baseline Training & 3 PIL Operating Regimes (`ContinuousRSSM` & `DeepGRUPredictor`; [train_baselines.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/train_baselines.py), [benchmark_mppi_control.py](file:///Users/Mattia/Desktop/Studies/Temp/experiments/benchmark_mppi_control.py#L160-L193,L498-L560)):**
   * **Equalized AR(1) + DAgger Training (`--enable-dagger-ar1`):** `80`-step AR(1) rollouts (`beta=0.90`, `sigma=0.08`, `alpha -> 0.25`) + `ClosedLoopBuffer` DAgger (`10% -> 50%`).
   * **Three Evaluated PIL Operating Regimes (`--baseline-handover-mode`):**
     * **`open_loop` (`--disable-handover`, $w_t \equiv 0$):** Prior/feedback rollout without online visual updates.
     * **`ungated` (`--baseline-handover-mode ungated`, $w_t \equiv 1.0$):** Unconditional `curr_z = z_obs` replacement on every $\phi_t=1$ step.
     * **`residual_gated` (`--baseline-handover-mode residual_gated`, default):** Applies synchronized `HO2` `_compute_residual_handover_weight` identically to `SPWM`, `ANN-Rate`, `ContinuousRSSM`, and `DeepGRUPredictor` (`curr_z = (1 - w_t)*z_pred + w_t*z_obs`).
