# 02 — Training Curriculum, Target-Agnostic Gating & MPPI Control (v0.16.2)

---

## 1. Phase 0: Grounded State Estimator (`train_representation`)

Implemented in [RepresentationPhaseStrategy](../spwm/training/phases/representation.py) using [configs/train_representation.yaml](../configs/train_representation.yaml) (and [configs/train_representation_lif.yaml](../configs/train_representation_lif.yaml) with `gamma: 0.0` for `SPWM-LIF`):

* **Gradient Isolation:** `predictor` ($M_1$) is frozen; only `encoder`, `dynamics`, `sensory_predictor`, and `physical_decoder` train.
* **Optimizer & Schedule:** Adam (`160` epochs, cosine annealing $1.0\times \to 0.20\times$, `grad_clip_norm = 0.8`) across `encoder`/`dynamics`/`sensory_predictor` (`lr = 1e-4`, `wd = 5e-4`), leak parameters `beta_*` (`lr = 5e-5`, `wd = 0`), and `physical_decoder` (`lr = 2e-4`, `wd = 1e-4`).
* **Loss ([losses.py](../spwm/training/losses.py)):** Combines decoded joint + SE(3) kinematics ($\lambda_{\text{kin}} = 5.0$), latent velocity consistency ($\lambda_{\text{deriv}} = 1.0$), momentum smoothness ($\lambda_{\text{smooth}} = 0.1$), temporal kinematic smoothness ($\lambda_{\text{kin\_sm}} = 0.5$), firing-rate balance targeting `12%` ($\lambda_{\text{spk}} = 0.25$; `0.0` for `ANN-Rate`), and top-down sensory prediction error ($\lambda_{\text{sens}} = 1.0$).

---

## 2. Phase 1 (`train_m1`) & Uniform General Two-Stage Contact Stabilization (`CW → SA`)

### 2.1 Phase 1 Nominal Handoff
[M1PhaseStrategy](../spwm/training/phases/m1_nominal.py) freezes all `167,148` Phase 0 weights (`max_phase0_diff == 0.0` strictly enforced by zero-drift [EMATracker.update](../spwm/training/replay_buffer.py#L50-L66)) and trains `predictor` (`158,944` trainable params) up to an epoch cap of `epochs = 240` (`configs/train_m1.yaml` / `train_m1_lif.yaml`), terminating early as soon as the natural Phase 1 → Phase 2 curriculum latch triggers (`train_loss_m1_latent < 0.10`, `target_end_phase: 1`) and saving `checkpoint_phase_1.pt`.

* **Exact Phase-1 Latent Loss ([losses.py](../spwm/training/losses.py#L203-L268)):**
  $$\mathcal{L}_{M_1,\text{latent}} = \lambda_{\text{latent}}\big(\lambda_{\text{pos}}\,\operatorname{mean}(w_{\text{pos}}(t)(\hat{\mathbf{q}}_t - \mathbf{q}^*_t)^2) + \lambda_{\text{vel}}\,\operatorname{mean}(w_{\text{vel}}(t)(\hat{\mathbf{p}}_t - \mathbf{p}^*_t)^2)\big)$$
  with $\lambda_{\text{latent}} = 1.0$, $\lambda_{\text{pos}} = 1.0$, $\lambda_{\text{vel}} = 1.5$, contact-window weights $w_{\text{pos}}(t) = 2.0$ on $[h_0 - 5, h_{\text{end}} + 10)$ and $w_{\text{vel}}(t) = 3.0$ on $[h_0, h_{\text{end}} + 12)$ (`1.0` elsewhere, where $[h_0, h_{\text{end}}]$ spans `flags_rollout == 1`; any DAgger batch transitions are concatenated with weight `1.0`). Total Phase-1 loss adds decoded kinematic/SE(3) loss (`1.0 * loss_kin_m1`).

### 2.2 Uniform General `CW → SA` (`ContactStabilizationConfig.uniform()`)
Implemented in [spwm/training/contact_stabilization.py](../spwm/training/contact_stabilization.py) (`uniform_general = True`) and run identically for all 3 seeds (`42, 101, 2024`) of `SPWM`, `SPWM-LIF`, and `ANN-Rate` with **zero Unity PIL checkpoint screening**:

* **Uniform Generalization Weights:** Uniform joint velocity weights `(1, 1, 1, 1, 1, 1)` and uniform drifted-latent joint weights `(1, 1, 1, 1, 1, 1)` with **zero** joint-specific heuristics or asymmetric penalties.
* **Stage 1 — Contact-Window Stabilization (`CW`, `50` epochs, `lr: 1e-4 → 2e-5`):**
  $$\mathcal{L}_{\text{CW}} = w_A\,\mathcal{L}_{\text{Stream\,A}} + w_B\,\big(\mathcal{L}_{\text{Stream\,B}} + \mathcal{L}_{\text{Jac}}\big) \qquad (w_A = 1.0,\; w_B = 0.5)$$
  Stream A (full-horizon rollout with AR(1) action perturbation `stream_a_ar1_alpha = 0.25`, active-perception weight $w_a: 0.25 \to 0.0$ over `10` epochs, `enable_dagger_cl = False`) and Stream B (`H = 12` open-loop contact-window rollout, `w_max = 0.0`) both minimize `compute_contact_kinematic_loss` ([losses.py](../spwm/training/losses.py#L337-L420)) with contact step weights $w_t = 2.0$ on $[t_c - 2, t_c + 10]$ (`1.0` elsewhere): phase-space anchored latent MSE ($\lambda_{\text{lat}} = 1.0$: $\lambda_{q,\text{lat}} = 1.0$, $\lambda_{p,\text{lat}} = 1.5$), decoded joint MSE ($\lambda_{q,\text{kin}} = 3.0$, $\lambda_{p,\text{kin}} = 5.0$), SE(3) EE MSE/L2 ($40.0 / 10.0$), geodesic $\mathrm{SO}(3)$ ($15.0$), and temporal smoothness ($1.0$). $\mathcal{L}_{\text{Jac}}$ (`compute_action_jacobian_hinge`) is a single-step finite-difference directional sensitivity hinge with $\delta\mathbf{u} \sim \mathcal{N}(0, 0.05^2 I)$ clipped to $[-1, 1]$:
  $$\mathcal{L}_{\text{Jac}} = 0.25\,\Big(\mathbb{E}\big[\operatorname{ReLU}(\text{sens}_q - 0.20)\big] + 0.25\,\mathbb{E}\big[\operatorname{ReLU}(\text{sens}_p - 0.60)\big]\Big), \qquad \text{sens}_x = \frac{\|\hat{\mathbf{x}}(\mathbf{u}_0 + \delta\mathbf{u}) - \hat{\mathbf{x}}(\mathbf{u}_0)\|_2^2}{\max(\|\delta\mathbf{u}\|_2^2, 10^{-6})}.$$
* **Stage 2 — Symplectic Alignment (`SA`, `30` epochs, `lr: 1e-4 → 1e-5`):** Initializes from the best Stage-1 EMA checkpoint and minimizes
  $$\mathcal{L}_{\text{SA}} = \mathcal{L}_{\text{base}} + \mathcal{L}_{\text{jcos}} + \mathcal{L}_{\text{jsymp}} + \mathcal{L}_{\text{ood\_symp}} + \mathcal{L}_{\text{v\_bound}} + \mathcal{L}_{\text{vmatch\_drift}}, \qquad \mathcal{L}_{\text{base}} = \mathcal{L}_{\text{CW}}$$
  (`f4b_stream_a_w_start = 0.25` fading over `10` epochs), adding: (i) exact autograd action-Jacobian row/column cosine alignment $\mathcal{L}_{\text{jcos}} = 0.70\,\mathbb{E}[\operatorname{ReLU}(0.5 - \cos_{\text{row}}(\mathbf{J}_q, \mathbf{J}_v))] + 0.25\,\mathbb{E}[\operatorname{ReLU}(0.5 - \cos_{\text{col}}(\mathbf{J}_q, \mathbf{J}_v))]$ and Frobenius-style symplectic matching $\mathcal{L}_{\text{jsymp}} = 0.75 \cdot 10.0 \cdot \operatorname{mean}((\mathbf{J}_q - \Delta t\,\mathbf{J}_v)^2)$ (`n_jac = min(16, B)`); (ii) `k_ood = 6` AR(1) (`σ = 0.35`, `β = 0.70`) OOD rollouts $\mathcal{L}_{\text{ood\_symp}} = 1.25\,\operatorname{mean}(((\hat{\mathbf{q}}_t - \hat{\mathbf{q}}_{t-1})/\Delta t - \hat{\dot{\mathbf{q}}}_t)^2)$ and velocity bound $\mathcal{L}_{\text{v\_bound}} = 0.80\,\operatorname{mean}(\operatorname{ReLU}(|\hat{\dot{\mathbf{q}}}_t| - 2.2)^2)$; and (iii) `k_drift = 16` drifted-latent (`σ_q = 0.30, σ_p = 0.80`) rollouts $\mathcal{L}_{\text{vmatch\_drift}} = 2.50\,\operatorname{mean}(w_{\text{step}}(t)\,(\hat{\dot{\mathbf{q}}}_t - \operatorname{sg}[(\hat{\mathbf{q}}_t - \hat{\mathbf{q}}_{t-1})/\Delta t])^2)$ (`w_step = 0.75` for $t < 4$, `1.5` for $t \ge 4$).
* **Offline SI-Unit Selection & Pure Stage-2 Lock:** Within each stage, EMA checkpoints are selected strictly on offline `Val [3200, 3399]` via a 4-term SI-unit score (`compute_stabilization_selection_score` in [spwm/training/contact_stabilization.py](../spwm/training/contact_stabilization.py#L939-L957)) combining contact-window EE error (m), contact-window $\mathrm{SO}(3)$ geodesic error (rad), contact-window velocity RMSE scaled by $\Delta t = 0.05\text{ s}$ (`0.05 * sqrt(vel_mse)`, in rad), and `H = 100` open-loop EE error (m). **Protocol lock:** Every model (`SPWM`, `SPWM-LIF`, `ANN-Rate`) unconditionally evaluates its best **Stage-2 (`SA`) EMA checkpoint** (`checkpoint_phase_4.pt`) across all 3 seeds — zero cross-stage rollback and zero Unity PIL screening.

### 2.2.1 Promoted `v0.16.2` Preset (`ContactStabilizationConfig.v0_16_2()`) & Split Hygiene
Promoted in [spwm/training/contact_stabilization.py](../spwm/training/contact_stabilization.py) (`--preset v0.16.2` in [train_m1_contact_stabilization.py](../experiments/training/train_m1_contact_stabilization.py), preserving `uniform()` unchanged for `v0.16.0` reproducibility):

* **$\text{Null}(D_q)$ Gauge-Invariance Regularizer ($\mathcal{L}_{\text{null}}$):** Applied across both `C6b` (`50` epochs) and `F4b` (`30` epochs) with `w_null = 2.0`, `null_samples = 32`, and $\epsilon \sim \mathcal{U}(1.5, 2.5)$ matching real off-manifold $z_q$ drift:
  $$\mathcal{L}_{\text{null}} = w_{\text{null}}\,\mathbb{E}\left[\left\|f_p\!\left(z_q + \epsilon\,P_{\text{null}}\eta,\, z_p,\, u\right) - f_p(z_q, z_p, u)\right\|_2^2\right]$$
  where $P_{\text{null}}$ projects random unit vectors $\eta$ onto $\text{Null}(J_{D_q}(z_q))$ via modified Gram–Schmidt on the frozen `physical_decoder.pos_head` Jacobian (Phase 0 remains 100% frozen with zero inference latency overhead). Across 3 `SPWM (v0.16.2)` seeds at $t_c + 6$, this reduces $\|J_{f_p}\Delta z_q^{\text{null}}\|$ to **`0.1746 ± 0.0139`** (vs. `0.524` on `v0.16.0`, `-66.7%`).
* **Self-Referenced Pre-F4b Control-Gain Preservation:** Keeps Stream A active at a non-zero floor (`stream_a_w_floor = 0.4`, `f4b_stream_a_w_start = 0.4`, `stream_a_weight = 1.0`, `stream_b_weight = 0.5`, `stream_a_ar1_alpha = 0.25`) across all `30` F4b epochs and measures the incoming `phase_3` model's own mean $\|\partial q_{t+1}/\partial u_t\|_F$ at $t_c + 6$ (`measure_pre_f4b_jq_anchor`), enforcing a lower-bound hinge `f4b_w_gain_floor = 8.0` at `f4b_gain_anchor_ratio = 0.95` inside `compute_jacobian_symplectic_alignment`.
* **Train-Only `ClosedLoopBuffer` Split Hygiene:** Both [train.py](../experiments/training/train.py) and [train_baselines.py](../experiments/training/train_baselines.py) sample `ClosedLoopBuffer` rollouts strictly from `Train [0, 3199]` with runtime leakage assertions (`max(trajectory_ids) < 3200`).

### 2.3 Genuine Trained-From-Scratch 3-Seed `SPWM-LIF` ($\gamma = 0.0$) Provenance
To avoid any inference-time distribution shift from zeroing $\gamma$ on ALIF-trained weights, `SPWM-LIF` was trained from scratch across all 3 seeds (`42, 101, 2024`) with `neuron.gamma = 0.0` locked (`configs/train_representation_lif.yaml` → `configs/train_m1_lif.yaml` → `ContactStabilizationConfig.uniform()`), saved under `results/cw_sa_uniform/spwm_lif_trained_seed{42,101,2024}/` ([spwm_lif_trained_provenance.json](../results/cw_sa_uniform/spwm_lif_trained_provenance.json)):
* **Phase 0 Convergence:** Seed 42 `ep 156`, Seed 101 `ep 154`, Seed 2024 `ep 157` (`max_phase0_diff == 0.0` through Phase 1 and Stage-2 SA on all 3 seeds).
* **Phase 1 & Uniform `CW → SA` Convergence:** All 3 seeds completed their natural Phase 1 → Phase 2 curriculum transition under identical `target_end_phase: 1` termination (Seed 42 `ep 83, best 70`, continuous from Epoch 1; Seeds 101 & 2024 resumed cleanly from Epoch 26 with full Adam optimizer, EMA, curriculum, and replay state restored from Epoch 25, reaching `ep 83, best 40` and `ep 79, best 45`) and converged cleanly under Uniform `CW → SA` (`50 + 30` epochs; Stage-2 SA Val score `0.0792 / 0.0808 / 0.0804`, `max_phase0_diff == 0.0`).

---

## 3. Target-Agnostic Online Visual Gating

Implemented in `_apply_target_agnostic_visual_gate` ([benchmark_mppi_control.py](../experiments/eval/benchmark_mppi_control.py#L253-L308)) with **zero access to target poses or pass/fail thresholds**, tuned strictly on `Val [3200, 3224]`:

* **Primary Mode — Innovation-Bounded Trust-Region Gate (`trust_region`, `w_max = 0.10, τ = 0.15 rad`):**
  Active during $\phi_t = 1$ (canonical 14-step contact window `[t_c - 7, t_c + 6]`). Whenever filtered event activity `act > 0.001` and decoded joint-angle innovation $\delta_q = \|\hat{\mathbf{q}}_{\text{obs}} - \hat{\mathbf{q}}_{\text{pred}}\|_2 < \tau$, blends:
  $$w_t = w_{\max}\left(1 - \frac{\delta_q}{\tau}\right), \qquad \mathbf{z}_t = (1 - w_t)\mathbf{z}_{\text{pred}} + w_t\mathbf{z}_{\text{obs}}$$
  Otherwise $w_t = 0.0$ ($\mathbf{z}_t = \mathbf{z}_{\text{pred}}$), rejecting noisy visual spikes while damping slow drift.
* **Episode Initialization, Burn-In Guard & Background ALIF Stepping ($\phi_t = 0$):** `run_episode` ([benchmark_mppi_control.py](../experiments/eval/benchmark_mppi_control.py#L424)) enforces `assert actions is not None` so ground-truth burn-in actions are always passed during initialization (preventing silent recurrent/LIF state corruption). At $t = t_{\text{start}}$, `ground_initial_state` ([rollout.py](../spwm/models/rollout.py#L141-L169)) initializes zero ALIF states $(\mathbf{V}_0, \mathbf{A}_0, \mathbf{s}_0) = (\mathbf{0}, \mathbf{0}, \mathbf{0})$ and `z_prev = 0` and assimilates burn-in frames $t = 0, \dots, t_{\text{start}}$ via `step_grounded(..., in_sensory_phase=True, unconstrained=True, actions=actions)`. Continuous deployment gating across extended rollouts is supported directly via `--force-phi-all-steps` (`--t-start-override 5 --t-end-override 104`). During closed-loop steps where $\phi_t = 0$, ALIF states $(\mathbf{V}_t, \mathbf{A}_t, \mathbf{s}_t)$ **do not pause**—they step in the background via `step_grounded(..., in_sensory_phase=False, unconstrained=False)` using the live sensory prediction error $\boldsymbol{\varepsilon}_t$ and action $\mathbf{u}_t$ (suppressing keypoint position correction while updating `memory_state` and `ema_spikes`), after which `curr_z = z_pred` and `dyn_state.z_prev` is re-synchronized to `curr_z.detach()` with `grounded_steps = 0`.
* **Secondary / Ablation Mode — `open_loop` ($w_t \equiv 0.0$):** Pure autonomous latent rollout without online visual fusion.
* **Un-Gated Ablation (`ungated`, $w_t \equiv 1.0$):** Unfiltered replacement $\mathbf{z}_t = \mathbf{z}_{\text{obs}}$ on every $\phi_t = 1$ step.

---

## 4. Latent MPPI Control, Episode Window & Exact Success Rubric

* **Latent MPPI ([mppi_controller.py](../spwm/evaluation/mppi_controller.py)):** Evaluates `K = 256` AR(1)-correlated (`β = 0.90`, `σ = 0.08`, `1.6×` shoulder, `1.4×` elbow) action trajectories over `H = 10` steps for `N_iter = 3` iterations (`7,680` latent steps/cycle, `22.43 ms/step` on CPU), minimizing SE(3) position (`w_pos = 80`), geodesic orientation (`w_rot = 100`), progress/damping (`50 / 12`), action jerk (`4`), joint acceleration (`15`), and joint limits (`50`).
* **Canonical Evaluation Window & 2-Stage SE(3) Lookahead:** Evaluates `t ∈ [max(5, t_c - 20), min(t_c + 10, 104)]` (`31` steps = `1.55 s`). Horizon steps $t + \tau \le t_c$ target the latch pose $\text{FK}(\mathbf{q}^*_{t_c})$; steps $t + \tau > t_c$ track the time-varying loaded-lift target $\text{FK}(\mathbf{q}^*_{\min(t+\tau, t_{\text{end}})})$.
* **Exact 4-Criterion Task Success Rubric ([benchmark_mppi_control.py](../experiments/eval/benchmark_mppi_control.py#L679-L696), [mppi_scorer.py](../spwm/evaluation/mppi_scorer.py#L21-L28)):** An episode succeeds iff all four hold:
  1. **Proximity-Gated Latching:** End-effector within `< 3.0 cm` of target at $t = t_c$ (`payload_attached == True`).
  2. **Settling Window:** End-effector position error `< 3.0 cm` across all 3 final steps `[t_end - 2, t_end]`.
  3. **Terminal Orientation:** `final_rot_error_rad < 0.05 rad` at $t = t_{\text{end}}$ (evaluated against the terminal pose `all_target_mats[t_end]`, never `grasp_rot_error_rad`).
  4. **Terminal Velocity Stability:** $\|\dot{\mathbf{q}}(t_{\text{end}})\|_2 < \tau_{\text{vel}}$, where:
     $$\tau_{\text{vel}} = \begin{cases} \max(1.5,\; 1.1\,\|\dot{\mathbf{q}}^*(t_{\text{end}})\|_2) & \text{if } \|\dot{\mathbf{q}}^*(t_{\text{end}})\|_2 > 1.5 \\ 1.5\;\text{rad/s} & \text{otherwise} \end{cases}$$

---

## 5. Equalized Baselines & Checkpoint Selection Rules

All baselines share Guardrail 2 deterministic seeding, the universal coincidence filter, and zero Unity PIL Val screening:
1. **Privileged State-Oracle Jacobian-IK + PD (`benchmark_classical_and_bc.py`):** Reads true joint angles `q_phys` without vision and uses oracle `t_c`; native Unity `ArticulationBody` drive multipliers tuned strictly on `Val [3200, 3249]` (`stiffness_scale = 3.0`, `damping_scale = 1.0` → `98.0%` Val, `99.0%` Test).
2. **Reactive BC (`322,210` params):** `EventEncoder` + `GRUCell(134, 242)` + `MLP(242 → 128 → 6)` trained 50 epochs with scheduled sampling.
3. **Deep GRU (`338,868` params):** 2-layer GRU (`hidden_dim = 164`) trained with AR(1) + DAgger (`results/baselines/seed_*/deep_gru/model.pt` selected by lowest offline Val loss across all 3 seeds).
4. **Continuous RSSM (`380,460` params):** Deterministic `d = 256` + stochastic `s = 32` RSSM. Across all 3 seeds, DAgger triggered genuine offline Val-loss divergence at epochs 61–62 (`0.4171 → 0.4349` s42, `0.4265 → 0.4403` s101, `0.4338 → 0.4670 / 0.4505` s2024); `model_pre_dagger_60ep.pt` is therefore selected strictly by lowest offline Val loss.
5. **1-to-1 Equalized 50-Epoch Baselines (`results/baselines_equalized/seed_{42,101,2024}/`):** To eliminate model-agnostic selection and contact-window loss asymmetries, `Deep GRU` and `Cont. RSSM` are also fine-tuned from their base checkpoints with SPWM `C6b`-matched hyperparameters (`--epochs 50 --patience 50 --lr 1e-4 --lr-min 2e-5 --weight-decay 1e-4 --batch-size 64 --grad-clip 0.8 --contact-window-loss --selection-metric score_s`), saving both `model.pt` (`val_loss`) and `model_best_s.pt` (`S`).
6. **ANN-Rate (`326,092` params):** Parameter-matched continuous leaky rate ablation trained with the identical Phase 0 → Phase 1 → Uniform `CW → SA` pipeline (`checkpoint_phase_4.pt` selected unconditionally).
