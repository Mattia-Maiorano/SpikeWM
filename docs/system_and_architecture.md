# 01 — System, Contracts, World Physics & Neural Architecture (v1.0.0)

---

## 1. Repository Layout & Layer Dependency Architecture

### 1.1 Core Library & Directory Layout
* **`spwm/`:** Core library organized into 4 strict dependency layers plus `utils/` ([reproducibility.py](../spwm/utils/reproducibility.py)) and `version.py`:
  * **Layer 0 (`spwm/contracts/`):** [config.py](../spwm/contracts/config.py), [tensors.py](../spwm/contracts/tensors.py), [states.py](../spwm/contracts/states.py), [protocols.py](../spwm/contracts/protocols.py), [version.py](../spwm/contracts/version.py).
  * **Layer 1 (`spwm/models/`):** [encoder.py](../spwm/models/encoder.py), [neurons.py](../spwm/models/neurons.py), [memory.py](../spwm/models/memory.py), [dynamics.py](../spwm/models/dynamics.py), [predictors.py](../spwm/models/predictors.py), [kinematics.py](../spwm/models/kinematics.py), [rollout.py](../spwm/models/rollout.py) *(universal density-gated `_suppress_sparse_speckle`)*, [world_model.py](../spwm/models/world_model.py), [ann_ablation.py](../spwm/models/ann_ablation.py), [baselines.py](../spwm/models/baselines.py).
  * **Layer 1 (`spwm/data/`):** [event_camera.py](../spwm/data/event_camera.py), [datasets.py](../spwm/data/datasets.py), [io_unity.py](../spwm/data/io_unity.py), [sim_6dof.py](../spwm/data/sim_6dof.py), [unity_env.py](../spwm/data/unity_env.py), [unity_episode_meta.py](../spwm/data/unity_episode_meta.py).
  * **Layer 2 (`spwm/training/`):** [engine.py](../spwm/training/engine.py), [losses.py](../spwm/training/losses.py), [metrics.py](../spwm/training/metrics.py), [noise.py](../spwm/training/noise.py), [checkpoints.py](../spwm/training/checkpoints.py), [replay_buffer.py](../spwm/training/replay_buffer.py) *(zero-drift frozen-parameter `EMATracker.update`)*, [contact_stabilization.py](../spwm/training/contact_stabilization.py) *(`ContactStabilizationConfig.v0_16_2()`, supporting `SpikeWM`, `SpikeWM-LIF`, and `ANNWorldModel`)*, [diagnostics.py](../spwm/training/diagnostics.py), `phases/` ([representation.py](../spwm/training/phases/representation.py), [m1_nominal.py](../spwm/training/phases/m1_nominal.py)).
  * **Layer 3 (`spwm/evaluation/`):** [evaluator.py](../spwm/evaluation/evaluator.py), [mppi_controller.py](../spwm/evaluation/mppi_controller.py), [mppi_scorer.py](../spwm/evaluation/mppi_scorer.py), [mppi.py](../spwm/evaluation/mppi.py), [robustness.py](../spwm/evaluation/robustness.py), [visualizer.py](../spwm/evaluation/visualizer.py), [metrics_resume.py](../spwm/evaluation/metrics_resume.py).
* **`configs/`:** [train_representation.yaml](../configs/train_representation.yaml), [train_m1.yaml](../configs/train_m1.yaml), [train_representation_lif.yaml](../configs/train_representation_lif.yaml) (`gamma: 0.0`), [train_m1_lif.yaml](../configs/train_m1_lif.yaml) (`gamma: 0.0`).
* **`figures/`:** Output directory for canonical TMLR publication figures generated locally on demand via `scripts/figures/build_all_figs.py` (gitignored: `fig1_architecture.{pdf,png}`, `fig2_event_protocol.{pdf,png}`, `fig3_robustness_pareto.{pdf,png}`, `fig4_nullspace.{pdf,png}`).
* **`results/final_paper_ssot_n300.json`:** Sole canonical Single Source of Truth JSON for Tables I–VI, Figures 1–4, and the 100-step visual-gating diagnostic.
* **`sim/`:** Unity `6000.5.7f1` project (`Assets/`, `Packages/`, `ProjectSettings/`) and gitignored `ExportedTrajectories/` (`4,000` `.json.gz` episodes).

### 1.2 Layer Rules & Anti-Fallback Policy
* **Dependency Rule:** Lower layers never import higher layers (`Layer 0` zero internal deps; `Layer 1` imports `Layer 0`; `Layer 2` imports `Layers 0–1` and `spwm.utils`; `Layer 3` imports `Layers 0–2` and `spwm.utils`).
* **Zero-Drift Frozen EMA & Strict Loading:** [EMATracker.update](../spwm/training/replay_buffer.py#L50-L66) updates only trainable floating-point tensors (`requires_grad == True`), guaranteeing `max_phase0_weight_diff == 0.0` across all seeds. All checkpoint loads enforce `strict=True`.
* **AST Enforcement:** 3-argument `getattr`, ternary `hasattr` fallbacks, `strict=False` loads, silent `except` blocks, and silent `dict.get` config fallbacks are banned and verified by [scripts/scan_fallbacks.py](../scripts/scan_fallbacks.py) and [tests/test_anti_fallback.py](../tests/test_anti_fallback.py).

---

## 2. Physical World, Simulator & Dataset Splits

### 2.1 Unity `6000.5.7f1` Articulated Arm & PhysX 4 Featherstone Solver
* **Engine & Solver:** Unity `6000.5.7f1`, macro timestep $\Delta t = 0.05\,\text{s}$ (`20 Hz`), `physicsSubSteps = 5` ($\Delta t_{\text{fixed}} = 0.01\,\text{s}$ / `100 Hz`), `24` solver position / `8` velocity iterations.
* **Gravity & Native Drives:** Every `ArticulationBody` link has `ab.useGravity = true` hardcoded in `ArticulatedRobotRig.cs` (no gravity-compensation toggle). Actuation writes target positions/velocities to `ArticulationBody.xDrive` using per-joint native stiffness/damping (`setupHoldSteps = 6`).
* **7-Segment Kinematic Chain ([ArticulatedRobotRig.cs](../sim/Assets/Scripts/ArticulatedRobotRig.cs#L722-L833), [kinematics.py](../spwm/models/kinematics.py#L18-L49)):** Zero-configuration height `2.02 m`.

| Link | Parent | Anchor $(0, \Delta y, 0)$ [m] | Mass [kg] | Limits [deg] | Native Drive Stiffness / Damping / MaxForce | Rotation Axis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Base_Root` | `-1` | `1.25` | `20.0` | Fixed | — | — |
| `Shoulder_Pan` ($q_0$) | `0` | `0.05` | `2.5` | `[-120, 120]` | `300 / 75 / 600` | `(0.0, 1.0, 0.0)` |
| `Shoulder_Lift` ($q_1$) | `1` | `0.05` | `2.2` | `[-90, 185]` | `320 / 80 / 600` | `(1.0, 0.0, 0.0)` |
| `Elbow_Flex` ($q_2$) | `2` | `0.28` | `1.6` | `[-155, 15]` | `260 / 65 / 500` | `(0.5375, -0.2756, -0.7969)` |
| `Wrist_Pitch` ($q_3$) | `3` | `0.25` | `0.6` | `[-95, 95]` | `200 / 50 / 350` | `(0.5375, -0.2756, -0.7969)` |
| `Wrist_Yaw` ($q_4$) | `4` | `0.04` | `0.5` | `[-75, 75]` | `180 / 45 / 300` | `(0.0, 0.0, -1.0)` |
| `Wrist_Roll` ($q_5$) | `5` | `0.04` (tip `+0.06`) | `0.5` | `[-180, 180]` | `150 / 40 / 250` | `(0.0, 1.0, 0.0)` |

* **Payloads & Rigid Latching:** Three elevation planes (`Low < 1.08 m`, `Mid [1.08, 1.18) m`, `High >= 1.18 m`), forward reach `[0.42, 0.52] m`, nominal mass $m \in [1.20, 4.50]\,\text{kg}$, geometries `Sphere` / `Box` / `ElongatedCylinder`, rigidly latched via `FixedJoint` at $t = t_c$ whenever end-effector proximity `< 3.0 cm`.

### 2.2 Dataset Splits & Synchronous Unity Bridge
* **Strict Partitioning ([datasets.py](../spwm/data/datasets.py)):** `4,000` Unity PhysX 4 trajectories (`T = 105` steps, `4×32×32` dual-camera log-events at `20 Hz`) partitioned strictly by ID into **Train `[0, 3200)`**, **Val `[3200, 3600)`** (`[3200, 3600)` for offline `CW → SA` model selection; `[3200, 3224]` / `[3200, 3249]` for target-agnostic gate, oracle drive tuning, and component ablations), and **Test `[3600, 4000)`** (`[3600, 3699]` for `N = 300` 3-seed PIL evaluation; `[3600, 4000)` for `N = 400` open-loop rollout evaluation).
* **Synchronous Bridge & Causal Outer Servo Lead:** [UnityClosedLoopBridge.cs](../sim/Assets/Scripts/UnityClosedLoopBridge.cs) renders live global + wrist `RenderTexture` frames via `EventCameraLogDiff.compute` over localhost TCP. On the Python evaluation side ([benchmark_mppi_control.py](../experiments/eval/benchmark_mppi_control.py#L574-L575), [benchmark_classical_and_bc.py](../experiments/eval/benchmark_classical_and_bc.py#L284-L304)), all `--unity-pil` controllers share the causal outer proportional lead `q_cmd = q_des + 4.0 * (q_des - curr_q_phys)`, `u_pd = clip(q_cmd / 3.14, -1.0, 1.0)`.
* **Determinism & PhysX Warm-Start Note:** Every episode enforces Guardrail 2 deterministic seeding (`ep_seed = int(model_seed) * 100000 + int(traj_id)`) immediately prior to rollout. Because PhysX 4 Featherstone retains subtle internal solver warm-start state across sequential resets in a persistent Unity process, single-episode repeatability is guaranteed within identical episode orderings and verified via [tests/test_unity_bridge_parity.py](../tests/test_unity_bridge_parity.py).

---

## 3. Neural Architecture & Verified Parameter Census

### 3.1 Exact Parameter Count Breakdown (`configs/train_m1.yaml`)

| Model / Submodule | Total Params | Active Inference Params | Inactive Params & Notes |
| :--- | :---: | :---: | :--- |
| `encoder` (`conv` + `wrist_stem` + `fusion_head` + `proj`) | `15,904` | `15,904` | Dual-camera `4×32×32 → 8×8` SpatialSoftmax (`0` params) $\to 128$-d |
| `sensory_predictor` (`Linear(128, 128, bias=False)`) | `16,384` | `16,384` | Top-down error prediction $\hat{\mathbf{x}}_t = \mathbf{W}_{\text{sens}}\mathbf{z}_{t-1}$ |
| `dynamics` (256 ALIF neurons + projections + norm) | `125,504` | `117,312` | `8,192` legacy `W_vel.weight` buffer retained for `strict=True`; velocity uses `p[..., :32]` |
| `predictor` ($M_1$ backbone + force/dissipation/restorative heads) | `158,944` | `158,944` | Dissipative phase-space attractor $M_1(\mathbf{z}_t, \mathbf{u}_t)$ |
| `physical_decoder` (`pos_head` + `vel_head`) | `9,356` | `9,356` | Decodes $\hat{\mathbf{q}} \in \mathbb{R}^6$, $\hat{\dot{\mathbf{q}}} \in \mathbb{R}^6$ |
| **`SpikeWM` / `SpikeWM-LIF` Total** | **`326,092`** | **`317,900`** | **`8,192` inactive** (legacy `W_vel.weight`) |
| `ANNWorldModel` (`SpikeWM-Rate` / `ANN-Rate`, [ann_ablation.py](../spwm/models/ann_ablation.py)) | `326,092` | `317,900` | Parameter-matched continuous leaky sigmoidal rate ablation |
| `ContinuousRSSM` ([baselines.py](../spwm/models/baselines.py)) | `380,460` | `380,460` | Deterministic `d=256` GRU + `s=32` stochastic latent |
| `DeepGRUPredictor` ([baselines.py](../spwm/models/baselines.py)) | `338,868` | `338,868` | 2-layer `hidden_dim=164` GRU |
| `ContinuousConvLSTM` ([baselines.py](../spwm/models/baselines.py)) | `296,892` | `296,892` | Spatial 2D ConvLSTM (`hidden_channels=56`, open-loop Table II & energy Table VI) |

### 3.2 Core Forward Equations
1. **Universal Spatial Coincidence Filter (`_suppress_sparse_speckle`, [rollout.py](../spwm/models/rollout.py#L29-L96)):** Enabled identically across **all** models (`SpikeWM`, `SpikeWM-LIF`, `SpikeWM-Rate`, `Deep GRU`, `Cont. RSSM`, `Reactive BC`). Whenever isolated single-pixel density $p_g > 0.005$ on global channels (`0:2`), per-camera coincidence masks retain pixels satisfying `(n3_cam >= 1) & (n5_cam >= 2)` across `3×3` and `5×5` neighborhoods. Measured clean-frame false-activation rate across all `159,476` Nominal `N = 300` frames is **`0.097%`** (`154 / 159,476`).
2. **Dual-Stream Visual Encoder ([encoder.py](../spwm/models/encoder.py)):** $\mathcal{F}_{\text{fuse}}(\mathbf{E}_t) = \operatorname{conv}(\mathbf{E}_t) + \operatorname{fusion\_head}(\operatorname{wrist\_stem}(\mathbf{E}_t[:, 2{:}4])) \in \mathbb{R}^{B \times 16 \times 8 \times 8}$ (`882,688` MACs/step = `794.42 nJ/step` = `15.89 μW` at 20 Hz on Orin GPU `0.9 pJ/MAC`), where `conv` (`4→16→32`, two stride-2 `3×3` convs with `GroupNorm` + `SiLU`) and `wrist_stem` (`2→16→32`, identical stride-2 `3×3` stem on the egocentric wrist ON/OFF channels) each terminate in a `1×1` convolution (`Conv2d(32, 16, kernel_size=1)`) and fuse via element-wise residual addition before `SpatialSoftmax` and projection to $\mathbf{x}_t \in \mathbb{R}^{128}$.
3. **Dual-Timescale ALIF Memory ([neurons.py](../spwm/models/neurons.py), [memory.py](../spwm/models/memory.py)):** Two pools of `128` neurons (`N = 256`), $\beta_{\text{mem}} \in [0.50, 0.98]$ (init `0.80`), $\beta_{\text{adapt}} \in [0.80, 0.995]$ (init `0.90` reactive, `0.985` deep), $V_{\text{th},0} = 1.0$, $\gamma = 0.18$ (`0.0` for `SpikeWM-LIF`), and `AtanSurrogate` ($\alpha = 2.0$):
   $$\mathbf{V}_t = \beta_{\text{mem}}\mathbf{V}_{t-1} + \mathbf{I}_{\text{soma}, t} - \mathbf{s}_{t-1}V_{\text{th},0}, \quad \mathbf{A}_t = \beta_{\text{adapt}}\mathbf{A}_{t-1} + \mathbf{s}_{t-1}, \quad \mathbf{s}_t = \Theta(\mathbf{V}_t - (V_{\text{th},0} + \gamma \mathbf{A}_t))$$
4. **Spiking Latent Dynamics & Stasis Gating ([dynamics.py](../spwm/models/dynamics.py)):**
   $$\mathbf{I}_{\text{soma}, t} = \mathbf{W}_{\text{in}}\boldsymbol{\varepsilon}_t + \mathbf{b}_{\text{in}} + \mathbf{W}_p\mathbf{p}_{t-1} + \mathbf{W}_q\mathbf{q}_{t-1} + \mathbf{W}_u\mathbf{u}_t, \quad \mathbf{p}_t = \operatorname{LayerNorm}\big(\mathbf{W}_{sp}\mathbf{s}_t + \mathbf{b}_{sp} + \mathbf{W}_m \tanh(\mathbf{V}_t)\big)$$
   $$\mathbf{v}_{p,\text{eff}} = \tanh\!\left(\frac{a_t}{\sigma_{\text{stasis}}}\right)\mathbf{p}_t[:, :32], \quad \mathbf{q}_t = \mathbf{q}_{t-1} + \Delta t\,\mathbf{v}_{p,\text{eff}} + K_{\text{gate}}(a_t)\,\operatorname{clip\_norm}(\mathbf{k}_t - \mathbf{q}_{t-1}, 0.50)$$
   During Phase 0 representation training (`SPWM.step` / `forward_representation_with_spikes` in [world_model.py](../spwm/models/world_model.py#L253-L270)), neither $\hat{\mathbf{x}}_t = \mathbf{W}_{\text{sens}}\mathbf{z}_{t-1}$ nor $\boldsymbol{\varepsilon}_t = \mathbf{x}_t - \hat{\mathbf{x}}_t$ (nor $\mathbf{p}_{t-1}, \mathbf{q}_{t-1}$ in $\mathbf{I}_{\text{soma}, t}$) is detached.
   *Strict per-layer core operations (1 step):* Continuous dense MACs = `108,032` (`sensory_predictor` `128×128 = 16,384`, `input_proj` `128×256 = 32,768`, `recurrent_proj` `96×256 = 24,576`, `q_proj` `32×256 = 8,192`, `action_proj` `6×256 = 1,536`, `fuse_mems(tanh(V_t))` `256×96 = 24,576`; legacy `W_vel` is not executed). Binary presynaptic spike SOPs = `24,576 × r_spk` exclusively on `fuse_spikes(s_t)` (`256×96`).
5. **Parameter-Matched Continuous Ablation (`ANN-Rate`, [ann_ablation.py](../spwm/models/ann_ablation.py)):** Substitutes the 256 ALIF neurons with two 128-unit continuous leaky sigmoidal rate pools (`ContinuousRateMemory`) sharing identical projection shapes (`326,092` total / `317,900` active params):
   $$\mathbf{m}_t^{(i)} = \tilde{\boldsymbol{\beta}}_i \odot \mathbf{m}_{t-1}^{(i)} + (1 - \tilde{\boldsymbol{\beta}}_i) \odot (\mathbf{g}_i \odot \mathbf{I}_t^{(i)}), \quad \tilde{\boldsymbol{\beta}}_i = \operatorname{clamp}(\boldsymbol{\beta}_{\text{mem}}^{(i)}, 0.01, 0.999), \quad \mathbf{r}_t^{(i)} = \sigma(\mathbf{m}_t^{(i)})$$
   $$\mathbf{p}_t = \operatorname{LayerNorm}\big(\mathbf{W}_{sp}\mathbf{r}_t + \mathbf{b}_{sp} + \mathbf{W}_m \tanh(\mathbf{m}_t)\big)$$
   Because $\mathbf{r}_t \in (0, 1)^{256}$ is continuous, all 7 core projections (`sensory_predictor`, `input_proj`, `recurrent_proj`, `q_proj`, `action_proj`, `fuse_spikes`, `fuse_mems`) execute as dense MACs (`132,608` MACs/step, `0` SOPs).
6. **Action-Conditioned Dissipative Surrogate $M_1$ ([predictors.py](../spwm/models/predictors.py)):**
   $$\mathbf{h}_t = \operatorname{Backbone}([\mathbf{z}_t, \mathbf{u}_t]), \quad \gamma_t = \sigma(\mathbf{W}_{\text{diss}}\mathbf{h}_t + b_{\text{diss}}), \quad \hat{\mathbf{p}}_{t+1} = (1 - \Delta t\,\gamma_t)\mathbf{p}_t + \mathbf{f}_p(\mathbf{h}_t), \quad \hat{\mathbf{q}}_{t+1} = \mathbf{q}_t + \Delta t\big(\hat{\mathbf{p}}_{t+1}[:, :32] + \mathbf{f}_q(\mathbf{h}_t)\big)$$

---

## 4. Standalone Architecture, Hyperparameter & Protocol Reference Table

| Category | Parameter / Rule | Locked Value | Source |
| :--- | :--- | :--- | :--- |
| **Simulator** | Engine / Macro Rate / Sub-steps | Unity `6000.5.7f1` PhysX 4 / `20 Hz` (`Δt=0.05s`) / `5` (`100 Hz`) | `ArticulatedRobotRig.cs` |
| **Simulator** | Native Drive Stiffness / Damping | `300, 320, 260, 200, 180, 150` / `75, 80, 65, 50, 45, 40` (`useGravity=true`) | `ArticulatedRobotRig.cs` |
| **Perception** | Event Input / Coincidence Filter | `4×32×32` (Global + Wrist ON/OFF), universal `p_g > 0.005`, `n3>=1 & n5>=2` | `spwm/models/rollout.py` |
| **Perception** | Latent Split / ALIF Pools | `latent_dim=128` (`q=32, p=96`), `2×128` neurons, `γ=0.18` (`0.0` LIF) | `configs/train_m1.yaml` |
| **Perception** | Stasis Gate / Activity Floor | `activity_threshold=0.001`, `stasis_sigma=0.003`, `max_k_gate=0.35`, `clip=0.50` | `configs/train_m1.yaml` |
| **Parameters** | SpikeWM Total / Active / Inactive | `326,092` / `317,900` / `8,192` (legacy `W_vel.weight`) | `final_paper_ssot_n300.json` |
| **Training** | Phase 0 / Phase 1 / `v0.16.2` `CW→SA` | `160` ep / `train_m1` handoff / `50 CW + 30 SA` ep (`λ_lat=1.0, λ_q=1.0, λ_p=1.5, w_A=1.0, w_B=0.5, α_AR1=0.25, stream_a_w_floor=0.4, f4b_gain_anchor_ratio=0.95, f4b_w_gain_floor=8.0, w_null=2.0, eps∈[1.5,2.5], enable_dagger_cl=False`, uniform `(1,1,1,1,1,1)` weights, pure Stage-2 EMA) | `contact_stabilization.py` |
| **Visual Gate** | Primary Mode (`trust_region`) | Target-agnostic: `act > 0.001` & `\|\|q_obs - q_pred\|\|_2 < 0.15 rad`, `w_max = 0.10` (`--force-phi-all-steps` for continuous `H=100` TR) | `benchmark_mppi_control.py` |
| **Visual Gate** | Secondary / Un-Gated Modes | `open_loop` (`w_t = 0.0`) / `Un-Gated` (`w_t = 1.0`) on `φ_t = 1` (`[t_c-7, t_c+6]`) | `benchmark_mppi_control.py` |
| **MPPI** | Rollout Budget & Noise | `K=256`, `H=10`, `N_iter=3` (`7,680` steps/cycle), `σ=0.08`, `β=0.90`, `T=0.20` | `configs/train_m1.yaml` |
| **MPPI** | Cost Weights | `w_pos=80`, `w_rot=100`, `w_prog=50`, `w_damp=12`, `w_jerk=4`, `w_j_acc=15`, `w_j_lim=50` | `configs/train_m1.yaml` |
| **Eval Protocol** | Deterministic Seeding & Burn-In Guard | `ep_seed = int(model_seed) * 100000 + int(traj_id)` across `{42, 101, 2024}`; `assert actions is not None` enforced in `run_episode` | `benchmark_mppi_control.py` |
| **Eval Protocol** | 4-Criterion Task Success Rubric | (i) Latch `< 3.0 cm` @ `t_c`; (ii) Settling `< 3.0 cm` final 3 steps; (iii) `final_rot_error_rad < 0.05 rad`; (iv) `\|\|q_dot\|\|_2 < (max(1.5, 1.1\|\|q_dot*\|\|_2) if \|\|q_dot*\|\|_2 > 1.5 else 1.5)` | `mppi_scorer.py:21-28`, `benchmark_mppi_control.py:782-799` |
| **Energy Model** | Hardware Constants & Core Ops (`20 Hz`) | Loihi-2 `1.5 pJ/SOP` (`fuse_spikes(s_t)` only: `2,986.2 ± 47.4` SOPs/step), Orin GPU `0.9 pJ/MAC` (`SpikeWM` `108,032` MACs → `101.71 nJ` / `2.03 μW`; `SpikeWM-Rate` `132,608` MACs → `119.35 nJ` / `2.39 μW`; `EventEncoder` `882,688` MACs → `794.42 nJ` / `15.89 μW`) | [experiments/eval/profile_energy_sops.py](../experiments/eval/profile_energy_sops.py) |
