Offline open-loop prediction errors in learned world models routinely fail to predict closed-loop stability when an articulated manipulator encounters abrupt physical impulses and noisy visual streams. Under synchronous physics-in-the-loop control, dense recurrent baselines with strong single-step rollout accuracy diverge when live visual observations are fused after impact or corrupted by background event noise. This letter introduces the Spiking Predictive World Model (SPWM), a lightweight architecture (317,900 active inference parameters) that decouples sparse, adaptive event-driven state estimation from continuous dissipative phase-space planning. A dual-camera event front-end with density-gated spatial coincidence filtering drives a two-timescale Adaptive Leaky Integrate-and-Fire (ALIF) state estimator with anti-evanescence stasis gating, while a compact action-conditioned dissipative surrogate ($\mathcal{M}_1$) executes batched Model Predictive Path Integral (MPPI) rollouts in latent $(\mathbf{q}, \mathbf{p})$ coordinates. Freezing the spiking estimator and stabilizing $\mathcal{M}_1$ via a two-stage contact-window and out-of-distribution (OOD) symplectic alignment curriculum eliminates post-contact recoil while preserving real-time planning at $23.5$~ms per step on CPU ($1.73\times$ faster than Deep GRU). Evaluated across 3 seeds in a synchronous Unity PhysX~4 Featherstone simulator with live 3D log-event rendering on abrupt payload-attachment tasks, SPWM achieves $57.3 \pm 6.1\%$ nominal grasp success, $0.64 \pm 0.07$~cm minimum end-effector error, and $1.80 \pm 0.45$~cm terminal error. Unlike Deep GRU and Continuous RSSM, which degrade when closing the live visual loop, SPWM gains $+6.0$~pp nominally and $+5.20$~pp across $N = 750$ pooled OOD episodes ($p = 0.00557$) from residual-gated visual handover. Across five zero-shot OOD regimes spanning $1.0\%$ event noise, $4.80$~kg payload extrapolation, and $0.80\times$/$1.20\times$ joint-damping shifts, SPWM reaches $52.40\%$ pooled success ($0.668$~cm mean minimum error), outperforming residual-gated Deep GRU by $+16.27$~pp ($p = 8.34 \times 10^{-14}$) and parameter-matched continuous ANN-Rate by $+25.33$~pp ($p = 2.40 \times 10^{-29}$). Energy profiling separates standby monitoring from active control: at $12.15 \pm 0.19\%$ firing rate, the ALIF core reduces standby monitoring power by $4.94 \pm 0.08\times$ ($0.244$~mW vs.\ $1.207$~mW) relative to ANN-Rate, while the compact $\mathcal{M}_1$ backbone cuts active end-to-end closed-loop power ($21.96$~mW) by $1.59\times$ and $1.93\times$ against Deep GRU and Continuous RSSM.

\begin{IEEEkeywords}
Spiking neural networks, world models, visual manipulation, model predictive control, neuromorphic perception.
\end{IEEEkeywords}

# Introduction

\IEEEPARstart{M}{odel-based} visual control relies on learned latent dynamics to predict physical state transitions and optimize action sequences online. Standard world-model evaluations measure open-loop rollout error over offline expert trajectories, implicitly assuming that low multi-step mean squared error (MSE) yields stable closed-loop execution. During impulse-driven visual manipulation---where a 6-DOF arm intercepts an object and absorbs an instantaneous payload attachment---this assumption breaks down. Small off-manifold action perturbations generated during Model Predictive Path Integral (MPPI) search induce Jacobian sign flips, distal wrist chatter, and post-contact recoil that never appear on offline replay. Equally problematic is closing the sensory loop: fusing live 3D event streams into dense recurrent hidden states (Deep GRU, Continuous RSSM) causes un-gated closed-loop collapse ($0.0\%$ grasp success) and still degrades performance under calibrated residual gating.

Event cameras capture high-rate motion discontinuities without motion blur, yet pairing sparse visual streams with trajectory optimization exposes a structural tension between perception and planning. Perception benefits from asynchronous, thresholded sparsity that rejects isolated background noise, holds state across quiescent intervals (preventing static evanescence), and adapts firing thresholds across sudden impact transients. Trajectory optimization via MPPI, by contrast, requires thousands of parallel forward rollouts (7,680 state transitions per control cycle) over continuous action hypotheses within a $50$~ms ($20$~Hz) control budget. Executing spiking recurrence inside every MPPI rollout sacrifices parallel arithmetic throughput, whereas replacing spiking perception with dense continuous rates (ANN-Rate, Deep GRU) exposes the latent state to continuous noise leakage and post-impact dispersion.

This work resolves that tension by decoupling perception from imagination inside a unified $(\mathbf{q}, \mathbf{p})$ latent phase space. A sparse, dual-timescale Adaptive Leaky Integrate-and-Fire (ALIF) front-end processes live 3D event streams once per physical control step, acting as an algorithmic inductive bias for noise isolation, anti-evanescence state holding, and post-impact latent contraction. A separate, compact action-conditioned dissipative surrogate ($\mathcal{M}_1$) performs batched continuous rollouts in the same frozen phase space without re-invoking visual or spiking layers. All primary evaluations execute in a synchronous Unity PhysX~4 Featherstone physics-in-the-loop (PIL) environment with live GPU-rendered 3D log-event cameras, equalized validation-split checkpoint selection, and matched training curricula across baselines.

The main contributions of this letter are:
- *Decoupled Spiking-Perception and Dissipative-Planning Architecture:* A 317,900-active-parameter world model pairing a density-gated coincidence filter and two-timescale ALIF estimator with a continuous dissipative $(\mathbf{q}, \mathbf{p})$ rollout surrogate ($\mathcal{M}_1$) that runs MPPI at $23.5$~ms per step on CPU.
- \textit{Frozen-Representation Contact Stabilization and OOD Symplectic Alignment ($\text{C6b} \to \text{F4b}$):} A two-stage training protocol for $\mathcal{M}_1$ that enforces contact-window $\mathrm{SE}(3)$ geodesic accuracy, exact action-Jacobian symplectic alignment, and drifted-latent velocity consistency while guaranteeing zero drift (`0.00e+00`) on frozen Phase~0 perceptual weights.
- *Closed-Loop Visual Loop-Closure Analysis in Synchronous PhysX~4 PIL:* Empirical evidence across 3 seeds and $N = 750$ zero-shot OOD episodes showing that SPWM improves when fusing live 3D events via synchronized residual-gated handover (HO2), whereas dense recurrent baselines degrade, alongside a controlled coincidence-filter parity ablation isolating the architectural contribution of discrete ALIF dynamics.
- *Mechanistic and Two-Regime Energy Accounting:* Diagnostic verification linking ALIF spike-memory masking ($99.84\%$ zero-delta fraction under $1.0\%$ noise) and post-impact dispersion contraction to OOD grasp retention, paired with a transparent separation of standby neuromorphic monitoring ($4.94\times$ core reduction) from active end-to-end MPPI energy ($1.0979$~mJ/step).

\fbox{\parbox{0.94\columnwidth}{*[Figure 1 Placeholder: Decoupled SPWM System Overview]*}}
\caption{Decoupled SPWM system overview showing the synchronous Unity PhysX~4 Featherstone simulator and live dual-camera 3D event loop feeding the sparse ALIF phase-space estimator once per step, separated from the batched continuous dissipative surrogate $\mathcal{M}_1$ inside the 2-stage $\mathrm{SE}(3)$ MPPI planner and residual-gated handover (HO2).}

# Related Work

Latent world models such as Recurrent State-Space Models (RSSMs) and multi-layer gated recurrent networks learn compact transition dynamics from sensory observations to support model-based planning and MPPI control. When trained purely via one-step or teacher-forced open-loop prediction, these models suffer from compounding covariate shift under closed-loop sampling-based optimization. Standard mitigations---autoregressive action-noise injection and closed-loop DAgger replay---reduce drift on smooth trajectories, yet dense recurrent hidden states remain sensitive to abrupt contact discontinuities and live sensory injection. Because recurrent transition and observation updates share entangled hidden representations, injecting noisy or slightly mismatched online visual frames perturbs velocity estimates and destabilizes MPPI trajectories. Decoupling the frozen event-driven state estimator from an action-conditioned rollout model $\mathcal{M}_1$ isolates perceptual state estimation from off-manifold planning perturbations.

Physics-informed neural dynamics constrain latent transitions using Hamiltonian, Lagrangian, or Port-Hamiltonian structure to enforce energy conservation or bounded dissipation. Strict conservative or skew-symmetric priors ($\mathbf{W}_{\text{rec}} = \mathbf{J} - \mathbf{R}$) are ill-suited to impulse-driven manipulation, where rigid payload attachment injects instantaneous kinetic energy discontinuities and actuator drives apply non-conservative forces. Indeed, constraining SPWM's recurrent dynamics to skew-symmetric Port-Hamiltonian operators with hard reflections caused severe long-horizon freezing ($0.0919$~rad at $H=1$ degrading to $1.1479$~rad at $H=100$), and applying $\mathbf{J}-\mathbf{R}$ to momentum updates increased single-step error by $+280\%$. Retaining a structured $(\mathbf{q}, \mathbf{p})$ phase-space partition while learning an unconstrained, state-dependent dissipative field $(\gamma_t, \mathbf{f}_p, \mathbf{f}_q)$ preserves kinematic interpretability and symplectic position-velocity consistency without suppressing non-conservative impulse absorption.

Event-based neuromorphic perception processes asynchronous log-intensity changes for high-speed tracking and low-power robotic control. Spiking neural networks (SNNs) are frequently motivated by edge energy efficiency, yet event-driven sparsity also imposes an algorithmic inductive bias: sub-threshold membrane integration and adaptive spike thresholds filter isolated background events and regulate firing bursts after sharp sensory transients. Prior neuromorphic control evaluations often rely on open-loop kinematic replay, simplified diagonal-inertia ODEs, or reactive policies that lack multi-step lookahead across payload changes. By integrating an ALIF visual estimator directly into a synchronous Featherstone rigid-body loop with batched MPPI planning and comparing against parameter-matched continuous-rate (ANN-Rate) and unadapted LIF controls under identical stabilization and coincidence-filtering pipelines, this work separates neuromorphic algorithmic robustness from hardware-level energy savings.

# Methodology

## Decoupled Phase-Space Architecture

SPWM partitions its 128-dimensional latent state into generalized configuration coordinates $\mathbf{q}_t \in \mathbb{R}^{32}$ and generalized momentum-velocity features $\mathbf{p}_t \in \mathbb{R}^{96}$, yielding $\mathbf{z}_t = [\mathbf{q}_t, \mathbf{p}_t] \in \mathbb{R}^{128}$. The 32-dimensional configuration subspace matches the 16 two-dimensional spatial keypoints extracted from vision, while the leading 32 channels of $\mathbf{p}_t$ serve as latent velocity. This representation supports two distinct pathways: a sparse spiking estimator that processes live visual events once per control cycle ($\Delta t = 0.05\,\text{s}$), and a continuous dissipative surrogate $\mathcal{M}_1$ that predicts multi-step trajectories inside MPPI.

*Dual-Camera Event Encoder and Coincidence Filter.* At each macro step $t$, live static global and egocentric wrist event cameras produce a four-channel log-difference frame $\mathbf{E}_t \in \mathbb{R}^{4 \times 32 \times 32}$ (positive and negative polarities per camera). Before visual encoding, SPWM applies a density-gated spatial coincidence filter (`\_suppress\_sparse\_speckle`) to suppress isolated uniform background activity without attenuating clean edge events. The filter computes the isolated single-pixel fraction $p_g$ over global-camera pixels having zero active neighbors in a $3 \times 3$ window. Only when $p_g > \theta_{\text{dens}}$ ($\theta_{\text{dens}} = 0.005$) does it mask each camera's channels to retain pixels with at least one active neighbor in a $3 \times 3$ window and at least two in a $5 \times 5$ window. On clean nominal Unity event frames, this gate incurs a $0.0\%$ false-activation rate, whereas under $1.0\%$ uniform background noise it triggers on $99.3$--$99.7\%$ of frames. Filtered frames pass through a convolutional backbone combining global features with a dedicated wrist stem ($\operatorname{conv}(\mathbf{E}_t) + \operatorname{fusion\_head}(\operatorname{wrist\_stem}(\mathbf{E}_t[:, 2{:}4])) \in \mathbb{R}^{16 \times 8 \times 8}$), followed by SpatialSoftmax to yield 2D keypoints $\mathbf{k}_t \in [-1, 1]^{32}$ and a linear-LayerNorm-SiLU projection $\mathbf{x}_t \in \mathbb{R}^{128}$.

*Dual-Timescale ALIF State Estimator and Stasis Gating.* A linear top-down predictor generates sensory prediction residuals $\boldsymbol{\varepsilon}_t = \mathbf{x}_t - \mathbf{W}_{\text{sens}}\mathbf{z}_{t-1}$, which combine with recurrent latent states and executed actions $\mathbf{u}_t \in \mathbb{R}^6$ to form the somatic drive:
$$
\mathbf{I}_{\text{soma}, t} = \mathbf{W}_{\text{in}}\boldsymbol{\varepsilon}_t + \mathbf{W}_p\mathbf{p}_{t-1} + \mathbf{W}_q\mathbf{q}_{t-1} + \mathbf{W}_u\mathbf{u}_t.
$$
This drive excites two pools of 128 Adaptive Leaky Integrate-and-Fire neurons (256 total) with learnable clamped membrane decay $\beta_{\text{mem}} \in [0.50, 0.98]$ and dual adaptation timescales $\beta_{\text{adapt}} \in [0.80, 0.995]$ initialized to $0.90$ (reactive pool) and $0.985$ (deep pool):
$$
\mathbf{V}_t &= \beta_{\text{mem}}\mathbf{V}_{t-1} + \mathbf{I}_{\text{soma}, t} - \mathbf{s}_{t-1}V_{\text{th},0}, \\
\mathbf{A}_t &= \beta_{\text{adapt}}\mathbf{A}_{t-1} + \mathbf{s}_{t-1}, \\
\mathbf{s}_t &= \Theta\!\big(\mathbf{V}_t - (V_{\text{th},0} + \gamma \mathbf{A}_t)\big),
$$
with baseline threshold $V_{\text{th},0} = 1.0$, adaptation coupling $\gamma = 0.18$, and an arctangent surrogate gradient ($\alpha = 2.0$) during Phase~0 training. Fused spikes and sub-threshold membrane potentials update momentum as $\mathbf{p}_t = \operatorname{LayerNorm}(\mathbf{W}_{sp}\mathbf{s}_t + \mathbf{W}_m \tanh(\mathbf{V}_t))$.

Event cameras become silent when motion pauses, which causes standard leaky estimators to drift toward zero (``evanescence''). To preserve static posture while gating visual corrections strictly by event signal-to-noise ratio, SPWM computes channel-max event activity $a_t = \max(\operatorname{mean}|E_{\text{global}}|, \operatorname{mean}|E_{\text{wrist}}|)$ and applies anti-evanescence stasis damping ($\sigma_{\text{stasis}} = 0.003$, $\theta_{\text{act}} = 0.001$):
$$
\mathbf{v}_{p,\text{eff}} &= \tanh\!\left(\frac{a_t}{\sigma_{\text{stasis}}}\right)\mathbf{p}_t[:, :32], \quad a_{\text{eff}} = \max(0, a_t - \theta_{\text{act}}), \\
K_{\text{gate}} &= \operatorname{ramp}(g_{\text{steps}})\!\left(1 - e^{-\operatorname{softplus}(g)\,a_{\text{eff}}}\right) \nonumber \\
&\quad \times K_{\max} \tanh^2\!\left(\frac{a_{\text{eff}}}{\sigma_{\text{stasis}}}\right), \\
\mathbf{q}_t &= \mathbf{q}_{t-1} + \Delta t\,\mathbf{v}_{p,\text{eff}} + K_{\text{gate}}\,\operatorname{clip\_norm}(\mathbf{k}_t - \mathbf{q}_{t-1}, 0.50),
$$
where $K_{\max} = 0.35$ and $\operatorname{ramp}(g_{\text{steps}})$ rises linearly over 4 active sensory steps. When $a_t \to 0$, both $\mathbf{v}_{p,\text{eff}}$ and $K_{\text{gate}}$ vanish smoothly so $\mathbf{q}_t$ holds its estimate without decay. Recalibrating $\theta_{\text{act}}$ from $0.012$ to $0.001$ eliminated static attractor deadlock and reduced Phase~1 validation loss by $40.4\%$ ($0.00722$ to $0.00430$). A lightweight zero-lag `PhysicalDecoder` maps $\mathbf{q}_t$ and $\mathbf{p}_t$ directly to predicted joint positions $\hat{\mathbf{q}}^*_t \in \mathbb{R}^6$ and velocities $\hat{\mathbf{p}}^*_t \in \mathbb{R}^6$ without causal EMA filtering, which previously introduced phase lag ($12.5\%$ higher velocity error).

\textit{Compact Dissipative Surrogate ($\mathcal{M}_1$).} Inside MPPI, batched rollouts operate purely in latent space via an action-conditioned MLP backbone $\mathbf{h}_t = \operatorname{Backbone}([\mathbf{z}_t, \mathbf{u}_t])$ that predicts state-dependent dissipation $\gamma_t = \sigma(\mathbf{W}_{\text{diss}}\mathbf{h}_t + b_{\text{diss}})$ (bias initialized at $-2.0$) alongside momentum forcing $\mathbf{f}_p(\mathbf{h}_t)$ and restorative configuration drift $\mathbf{f}_q(\mathbf{h}_t)$:
$$
\hat{\mathbf{p}}_{t+1} &= (1 - \Delta t\,\gamma_t)\mathbf{p}_t + \mathbf{f}_p(\mathbf{h}_t), \\
\hat{\mathbf{q}}_{t+1} &= \mathbf{q}_t + \Delta t\!\left(\hat{\mathbf{p}}_{t+1}[:, :32] + \mathbf{f}_q(\mathbf{h}_t)\right).
$$
Because $\mathcal{M}_1$ contains only 158,944 parameters and requires no convolutional or spiking operations during imagination, evaluating 7,680 rollouts per step remains within real-time CPU budgets.

## Frozen-Representation Two-Stage Contact Stabilization

Training proceeds in disjoint phases so that planning gradients never distort the event-grounded phase space. In Phase~0 (160 epochs), $\mathcal{M}_1$ is frozen while the encoder, ALIF dynamics, sensory predictor, and `PhysicalDecoder` train under differentiable forward kinematics ($\mathrm{SE}(3)$ end-effector error), joint finite-difference derivative consistency, momentum smoothness, sensory prediction error, and a spike-rate balance term targeting $12\%$ firing rate. In Phase~1 warmup, all 167,148 Phase~0 weights are frozen (`eval()`, `requires\_grad=False`) while $\mathcal{M}_1$ (together with an auxiliary training-only Monte Carlo value critic disabled at inference, $w_{\text{critic}} = 0.0$) learns nominal rollouts.

Closed-loop failures after Phase~1 stem from two distinct dynamics pathologies: (i)~distal wrist lag and orientation drift across the instantaneous payload attachment window $[t_c - 2, t_c + 7]$, and (ii)~off-manifold action-Jacobian sign flips and velocity blowups when MPPI explores actions outside the expert distribution. To resolve both without corrupting Phase~0 perception, SPWM applies a two-stage stabilization curriculum ($\text{C6b} \to \text{F4b}$) starting from the untouched Phase~1 checkpoint, updating only trainable parameters in the exponential moving average (`EMATracker`) so frozen Phase~0 weights maintain exact `0.00e+00` maximum drift across all seeds.

*Stage 1 (C6b, 50 epochs) --- Contact-Window and Wrist Stabilization:* Dual-stream backpropagation through time (BPTT) pairs full-horizon rollouts (with an active-perception blend fading from $0.25$ to $0.0$ over 10 epochs) with open-loop $H=12$ mid-motion segments heavily sampled around contact ($50\%$ pre-contact, $40\%$ early, $10\%$ post-contact). The objective doubles loss weights inside $[t_c - 2, t_c + 7]$, up-weights distal wrist velocities ($q_3$--$q_5$), replaces Frobenius rotation error with singularity-free $\mathrm{SO}(3)$ geodesic error $(1 - \cos\theta) + 0.5\theta$, and adds a finite-difference action-Jacobian hinge that bounds excessive sensitivity to small control perturbations.

*Stage 2 (F4b, 30 epochs) --- OOD Symplectic Alignment:* Initialized from the C6b EMA winner, Stage~2 adds three regularizers targeting off-manifold MPPI instability. First, exact Jacobian symplectic alignment differentiates $\mathbf{J}_q = \partial \hat{\mathbf{q}}_{t+1}/\partial \mathbf{u}_t$ and $\mathbf{J}_v = \partial \hat{\mathbf{p}}_{t+1}/\partial \mathbf{u}_t$, enforcing positive row/column cosine alignment and matching $\|\mathbf{J}_q - \Delta t\,\mathbf{J}_v\|^2$ so position and velocity responses agree in sign under arbitrary action queries. Second, 6-step rollouts driven by correlated AR(1) action perturbations ($\beta = 0.70$, $\sigma_{\text{ood}} = 0.35$) penalize discrete-velocity mismatch $(\hat{\mathbf{q}}_t - \hat{\mathbf{q}}_{t-1})/\Delta t - \hat{\mathbf{v}}_t$ and excessive joint speeds. Third, 16-step rollouts from perturbed latent initial conditions under mixed expert and grasping-hold actions match decoded velocities to detached finite-difference joint rates, preventing runaway velocity drift during sustained post-impact settling. Model selection within $\text{C6b} \to \text{F4b}$ uses a multi-horizon offline score computed strictly on the held-out validation slice ($[3200, 3399]$).

\subsection{Latent MPPI with 2-Stage $\mathrm{SE}(3)$ Lookahead and Residual-Gated Visual Handover}

At each control step $t$, MPPI optimizes an action sequence over horizon $H = 10$ by drawing $K = 256$ correlated AR(1) perturbation trajectories ($\beta = 0.90$, temperature $0.20$) across $N_{\text{iter}} = 3$ refinement iterations (7,680 rollouts/step). Each candidate trajectory $k$ is rolled out through $\mathcal{M}_1$ and decoded via differentiable forward kinematics to score:
$$
\mathcal{C}_k = \sum_{h=1}^{H}\Big[ &w_{\text{pos}}\|\mathbf{p}_{\text{ee},h}-\mathbf{p}^*_h\|_2 + w_{\text{rot}}\big((1-\cos\theta_h) + 0.5\,\theta_h\big) \nonumber \\
&+ w_{\text{jerk}}\|\Delta\mathbf{u}_h\|_2^2 - w_{\text{prog}}\,\alpha_h\,(\Delta\mathbf{p}_h\cdot \hat{\mathbf{d}}_h) \nonumber \\
&+ w_{\text{damp}}(1-\alpha_h)\|\Delta\mathbf{p}_h\|_2\Big] + \mathcal{C}_{\text{kin}},
$$
where $\alpha_h = \operatorname{clamp}((e_{\text{pos},h} - 0.03)/0.10, 0, 1)$ transitions smoothly from directional progress incentives far from the target to terminal velocity damping inside $3$~cm, and $\mathcal{C}_{\text{kin}}$ penalizes joint acceleration $\|\Delta^2 \hat{\mathbf{q}}_h\|_2^2$ and joint-limit violations. To anticipate the payload attachment transition without triggering premature recoil, 2-Stage $\mathrm{SE}(3)$ Lookahead assigns horizon steps $t + \tau \le t_c$ to the pre-attachment grasp pose and steps $t + \tau > t_c$ to the post-attachment target pose.

Closing the visual loop during the active sensory phase ($\phi_t = 1$) requires synchronizing the estimator with the controller and rejecting transient observation outliers. At every step, `step\_grounded` synchronizes the estimator's previous latent state to the active MPPI latent state ($\mathbf{z}_{\text{prev}} \leftarrow \mathbf{z}_t$) and feeds the executed physical command $\mathbf{u}_{\text{exec}}$, preventing stale-buffer divergence. During $\phi_t = 1$, live 3D events yield an observed latent state $\mathbf{z}_{\text{obs}}$, which blends with the $\mathcal{M}_1$ prediction as $\mathbf{z}_{t+1} = (1 - w_t)\mathbf{z}_{\text{pred}} + w_t\mathbf{z}_{\text{obs}}$ using the calibrated residual-gated handover rule (HO2). Decoded $\mathrm{SE}(3)$ position and rotation errors for $\mathbf{z}_{\text{pred}}$ (`dist\_pred`, `rot\_pred`) and $\mathbf{z}_{\text{obs}}$ (`dist\_obs`, `rot\_obs`) select $w_t$ via four guarded branches: (i)~a hard position override ($w_t = 0.85$) when prediction drifts past $2.6$~cm while observation is well-aligned ($< 2.5$~cm, $< 0.049$~rad), (ii)~an orientation correction branch ($w_t = 0.50$) when $`rot\_pred` > 0.045$~rad and `rot\_obs` improves orientation by at least $0.005$~rad, (iii)~continuous residual scaling ($w_t \in [0, 0.40]$) when observation improves position over prediction under bounded orientation error, and (iv)~late post-contact sag adaptation ($w_t = 0.25$) for $t \ge t_c$ when $\mathcal{M}_1$ predicts tight convergence ($< 2.2$~cm, $< 0.035$~rad) yet live events reveal physical payload sag ($`dist\_obs` > `dist\_pred` + 0.006$~m or $`rot\_obs` > `rot\_pred` + 0.018$~rad) within trust bounds ($< 4.5$~cm, $< 0.085$~rad); otherwise $w_t = 0.0$.

# Experimental Setup

*Synchronous Unity PhysX~4 Bridge and Task Geometry.* All closed-loop benchmarks execute inside a headless Unity 6000.5.7f1 PhysX~4 Featherstone simulator ($20$~Hz macro control, $\Delta t = 0.05\,\text{s}$, 5 physics sub-steps at $100$~Hz, 24 position and 8 velocity solver iterations) coupled over a synchronous TCP bridge. A 6-DOF articulated arm ($2.02$~m zero-configuration height) intercepts procedural `Sphere`, `Box`, and `ElongatedCylinder` payloads spanning masses $m \in [1.20, 4.50]\,\text{kg}$ across three elevation planes (Low ${\sim}1.04$~m, Mid ${\sim}1.14$~m, High ${\sim}1.26$~m) at $[0.42, 0.52]$~m forward reach. Live static global and wrist `RenderTexture` cameras invoke `EventCameraLogDiff.compute` each step to synthesize $4 \times 32 \times 32$ log-event frames ($174.6$ mean events/step, $2.00$~cm median grounded FK error on live events). Open-loop bridge parity verified `0.00e+00`~rad waypoint replay error and $3.50 \times 10^{-3}$~rad mean explicit action-step discrepancy against offline logged trajectories. The dataset contains 4,000 105-step trajectories partitioned strictly into Train $[0, 3200)$, Val $[3200, 3600)$, and unseen Test $[3600, 4000)$.

*Simulation Boundaries and Shared Interface.* To ensure strict experimental transparency, three simulation boundaries are held identical across SPWM and every learned baseline. First, payload attachment at $t \ge t_c$ is modeled via a rigid palm-latch constraint (`FixedJoint`) rather than compliant multi-finger contact friction. Second, the contact timing $t_c$ (used by 2-stage lookahead and sag handover) and proprioceptive joint angles $\mathbf{q}_{\text{phys},t}$ inside the shared causal outer proportional servo lead $\mathbf{q}_{\text{cmd}} = \mathbf{q}_{\text{des}} + 4.0(\mathbf{q}_{\text{des}} - \mathbf{q}_{\text{phys},t})$ are provided identically to all closed-loop controllers. Third, actuator-drift OOD evaluations perturb joint-damping/friction scales ($0.80\times$ and $1.20\times$) within the Unity PhysX articulation drives.

*Grasp Success Criteria and Validation Protocol.* An episode on unseen test trajectories $[3600, 3649]$ ($N = 50\text{ episodes} \times 3\text{ seeds } \{42, 101, 2024\} = 150$ episodes per condition) counts as a grasp success if and only if all three criteria hold simultaneously:
- End-effector position error remains strictly below $3.0$~cm throughout the final 3-step settling window.
- Terminal $\mathrm{SO}(3)$ orientation error is strictly below $0.05$~rad.
- Terminal joint velocity satisfies $\|\dot{\mathbf{q}}(t_{\text{grasp}})\|_2 < \max(1.5, 1.1\|\dot{\mathbf{q}}^*_{t_{\text{grasp}}}\|_2)\,\text{rad/s}$.

Before touching the test split, all 42 saved candidate checkpoints across SPWM, ANN-Rate, Deep GRU, and Continuous RSSM were evaluated identically inside Unity PhysX~4 PIL on a held-out $N = 25$ validation slice ($[3200, 3224]$), selecting each seed's winner by maximum grasp success with deterministic terminal-error tie-breakers (full validation logs, hyperparameter tables, and parameter censuses appear in the Repo). On $[3200, 3224]$, selected SPWM checkpoints achieved $77.3 \pm 2.3\%$ validation success versus $45.3 \pm 10.1\%$ for Deep GRU, $44.0 \pm 4.0\%$ for ANN-Rate, and $20.0 \pm 4.0\%$ for Continuous RSSM.

*Baselines, Parity Controls, Statistics, and Energy Accounting.* SPWM (392,141 total / 317,900 active inference parameters) is benchmarked against six controls: (i)~ANN-Rate (392,141 / 317,900 params), a 1:1 parameter-matched continuous leaky sigmoidal rate ablation trained with the exact same Phase~0, Phase~1, and $\text{C6b} \to \text{F4b}$ stabilization pipeline (with pre-stabilization DAgger checkpoints also reported for candor); (ii)~SPWM-LIF ($\gamma = 0.0$), an unadapted spiking ablation on Seed~42; (iii)~Deep GRU (338,868 params, 2-layer GRU) and Continuous RSSM (380,460 params), trained end-to-end with AR(1) perturbations and closed-loop DAgger replay and evaluated across open-loop ($w_t \equiv 0$), un-gated ($w_t \equiv 1.0$), and shared residual-gated (HO2) regimes; (iv)~Continuous ConvLSTM (296,892 params) for open-loop comparison; and (v)~single-seed reference controllers, namely Reactive BC (322,210 params) and a non-visual Privileged Jacobian-IK + PD state oracle ($k_p = 18.0$, $k_d = 0.80$). To isolate spiking dynamics from front-end denoising under $1.0\%$ uniform event noise, a dedicated coincidence-filter parity ablation enables `\_suppress\_sparse\_speckle` on frozen Deep GRU and ANN-Rate models. Paired binary grasp outcomes are tested with Exact McNemar's test, and paired spatial errors use two-sided Wilcoxon signed-rank tests with 10,000-resample bootstrap $95\%$ confidence intervals (full paired test tables appear in the Repo). Energy modeling separates always-on standby core operation (Loihi-2 at $1.5$~pJ/SOP excluding passive leakage vs.\ Jetson Orin GPU at $0.9$~pJ/MAC) from active end-to-end closed-loop steps including the shared `EventEncoder` (882,688 MACs, $794.4$~nJ) and 7,680 MPPI rollouts at $20$~Hz. All training runs on Apple M2 `mps`, and all PIL latency measurements execute on Apple M2 `cpu` (`OMP\_NUM\_THREADS=2`).

# Results \& Analysis

## Open-Loop Rollout vs.\ Closed-Loop Nominal Performance

Table~ summarizes open-loop multi-step prediction on $N = 400$ unseen test trajectories ($[3600, 3999]$, $t_{\text{start}} = 4$), while Table~ reports closed-loop Unity PhysX~4 PIL control on $[3600, 3649]$ across 3 seeds ($N = 150$). Comparing the two tables exposes the central open-loop versus closed-loop disconnect. On short open-loop horizons ($H = 1$ to $H = 10$), Continuous ConvLSTM and Continuous RSSM achieve lower position MSE ($0.00002$ and $0.00007$ at $H = 1$) than SPWM ($0.00010$), and ANN-Rate ($\text{C6b} \to \text{F4b}$) reaches the lowest $H = 1$ velocity MSE ($0.00098$) and nearly matches SPWM in overall $L_2$ rollout error ($0.06087$ vs.\ $0.06038$). Over long horizons ($H = 100$), however, dense recurrent models accumulate severe velocity drift ($0.33696$ for ConvLSTM, $0.08716$ for Deep GRU, $0.02130$ for RSSM), whereas SPWM holds the lowest $H = 100$ position ($0.00106$) and velocity ($0.00523$, $16.7\times$ lower than Deep GRU) MSE.

\caption{Open-Loop SSOT Rollout MSE on Unseen Test Split ($N = 400$, $t_{\text{start}} = 4$)}

\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lrrrrrrrr@{}}

Model Architecture & Active Params & Pos $H{=}1$ & Pos $H{=}10$ & Pos $H{=}100$ & Vel $H{=}1$ & Vel $H{=}10$ & Vel $H{=}100$ & Overall $L_2$ \\

Continuous ConvLSTM (1 seed) & 296,892 & 0.00002 & 0.00012 & 0.00707 & 0.00147 & 0.00553 & 0.33696 & 0.06597 \\
Deep GRU (3 seeds) & 338,868 & 0.00003 & 0.00147 & 0.00469 & 0.00203 & 0.01852 & 0.08716 & 0.08903 \\
Continuous RSSM (3 seeds) & 380,460 & 0.00007 & 0.00033 & 0.00152 & 0.00153 & 0.01660 & 0.02130 & 0.06522 \\
ANN-Rate ($\text{C6b}\to\text{F4b}$, 3 seeds) & 317,900 & 0.00016 & 0.00030 & 0.00118 & 0.00098 & 0.00673 & 0.00577 & 0.06087 \\
\textbf{SPWM ($\text{C6b}\to\text{F4b}$, 3 seeds)} & **317,900** & 0.00010 & 0.00035 & **0.00106** & 0.00239 & 0.00616 & **0.00523** & **0.06038** \\

\end{tabular}

In synchronous Unity PhysX~4 PIL (Table~), open-loop ranking fails to predict closed-loop control quality. Reactive BC fails completely ($0.0\%$ success, $7.73$~cm terminal error), and the non-visual Privileged Jacobian-IK + PD oracle reaches only $44.0\%$ because a fixed-gain PD loop tuned to mean payload mass struggles across $1.20$--$4.50$~kg attachments. Continuous RSSM attains $13.3 \pm 7.6\%$ open-loop and $9.3 \pm 9.2\%$ residual-gated despite outperforming Deep GRU in Table~ overall $L_2$ ($0.06522$ vs.\ $0.08903$). Even more revealing is the effect of live visual loop closure: un-gated online fusion ($w_t = 1.0$) drives both Continuous RSSM ($14.59$~cm terminal error) and Deep GRU ($5.81$~cm terminal error) to $0.0\%$ grasp success. Under the identical calibrated HO2 residual gate, Deep GRU still drops $-12.7$~pp from its open-loop ceiling ($56.7 \pm 10.3\%$ to $44.0 \pm 8.7\%$). By contrast, SPWM Stage~4b actively benefits from live 3D visual loop closure, engaging HO2 on $83.3\%$ of episodes ($40.0\%$ of $\phi_t = 1$ steps) to improve grasp success from $51.3 \pm 7.0\%$ (Stage~4a, $w_t \equiv 0$) to $57.3 \pm 6.1\%$, while lowering minimum error to $0.64 \pm 0.07$~cm and terminal error to $1.80 \pm 0.45$~cm. Against residual-gated Deep GRU, SPWM Stage~4b delivers $+13.3$~pp higher grasp success ($p = 0.0105$), $-0.547$~cm lower minimum error ($p = 1.08 \times 10^{-14}$), $-0.364$~cm lower terminal error ($p = 0.0144$), and $1.73\times$ lower CPU planning latency ($23.5$~ms vs.\ $40.6$~ms). Against open-loop Deep GRU, nominal grasp success is statistically tied ($57.3\%$ vs.\ $56.7\%$, $p = 1.0$), yet SPWM Stage~4b achieves $1.72\times$ tighter spatial minimum error ($0.64$ vs.\ $1.10$~cm, $p = 7.93 \times 10^{-12}$) at nearly half the planning latency.

*Caption: 3-Seed Nominal Unity PhysX~4 Closed-Loop PIL Benchmark ($[3600, 3649]$, $N = 150$)*

\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccc@{}}

Method & PIL Succ (\%) & Min Err (cm) & Term Err (cm) & $\|\Delta^2 \mathbf{q}\|$ & Flips & Latency (ms) & $w{>}0$ Ep / $\phi_1$ (\%) \\

Privileged Jacobian-IK + PD (Oracle, 1 seed) & 44.0 & $0.52 \pm 0.06$ & $1.64 \pm 0.38$ & 0.00774 & 10.56 & 5.4 & --- \\
Reactive BC (322,210 params, 1 seed) & 0.0 & $1.30 \pm 0.84$ & $7.73 \pm 3.06$ & 0.00750 & 21.04 & 3.4 & --- \\

Continuous RSSM (Open-Loop, $w_t{=}0$) & $13.3 \pm 7.6$ & $1.07 \pm 0.06$ & $2.64 \pm 0.12$ & 0.02885 & 50.10 & 34.2 & 0.0 / 0.0 \\
Continuous RSSM (Un-Gated, $w_t{=}1.0$) & $0.0 \pm 0.0$ & $1.11 \pm 0.06$ & $14.59 \pm 1.09$ & 0.04018 & 46.54 & 34.2 & 100.0 / 100.0 \\
Continuous RSSM (Residual-Gated) & $9.3 \pm 9.2$ & $1.04 \pm 0.07$ & $2.50 \pm 0.21$ & 0.02916 & 49.91 & 34.3 & 61.3 / 17.6 \\
Deep GRU (Open-Loop, $w_t{=}0$) & $56.7 \pm 10.3$ & $1.10 \pm 0.25$ & $1.94 \pm 0.30$ & 0.00492 & 14.43 & 40.6 & 0.0 / 0.0 \\
Deep GRU (Un-Gated, $w_t{=}1.0$) & $0.0 \pm 0.0$ & $1.35 \pm 0.31$ & $5.81 \pm 2.13$ & 0.00657 & 17.34 & 40.6 & 100.0 / 100.0 \\
Deep GRU (Residual-Gated) & $44.0 \pm 8.7$ & $1.18 \pm 0.27$ & $2.16 \pm 0.49$ & 0.00506 & 15.56 & 40.6 & 74.0 / 37.3 \\
ANN-Rate ($\text{C6b}\to\text{F4b}$, Open-Loop) & $25.3 \pm 11.0$ & $0.82 \pm 0.03$ & $2.39 \pm 0.78$ & 0.01000 & 25.27 & 23.2 & 0.0 / 0.0 \\
ANN-Rate ($\text{C6b}\to\text{F4b}$, Residual-Gated) & $24.7 \pm 10.1$ & $0.79 \pm 0.05$ & $2.36 \pm 0.72$ & 0.01009 & 26.41 & 23.2 & 24.7 / 10.3 \\
ANN-Rate (Pre-$\text{C6b}\to\text{F4b}$ DAgger, Res.-Gated) & $42.0 \pm 10.4$ & $1.13 \pm 0.20$ & $2.34 \pm 0.54$ & 0.00835 & 22.55 & 23.5 & 19.3 / 7.3 \\

SPWM Stage 4a (Open-Loop, $w_t \equiv 0$) & $51.3 \pm 7.0$ & $0.69 \pm 0.05$ & $2.03 \pm 0.32$ & 0.00710 & 21.71 & 23.5 & 0.0 / 0.0 \\
**SPWM Stage 4b (Residual-Gated, HO2)** & $\mathbf{57.3 \pm 6.1}$ & $\mathbf{0.64 \pm 0.07}$ & $\mathbf{1.80 \pm 0.45}$ & 0.00727 & 22.85 & **23.5** & 83.3 / 40.0 \\

\end{tabular}

Two diagnostic observations clarify ANN-Rate behavior in Table~. Applying identical $\text{C6b} \to \text{F4b}$ stabilization to ANN-Rate reduces its open-loop $L_2$ rollout error by $39.0\%$ ($0.09982$ to $0.06087$) and cuts closed-loop minimum error by $30.1\%$ ($1.13$ to $0.79$~cm). Yet because ANN-Rate's continuous sigmoidal activations saturate near $49.6\%$ mean rate without discrete adaptive thresholding, aggressive OOD Jacobian alignment amplifies wrist chatter ($|\Delta^2 \mathbf{q}|$ rising from $0.00835$ to $0.01009$), reducing strict 3-criterion grasp success from $42.0 \pm 10.4\%$ (pre-stabilization DAgger) to $24.7 \pm 10.1\%$. SPWM Stage~4b exceeds both regimes substantially ($+32.7$~pp, $p = 1.38 \times 10^{-9}$ vs.\ stabilized ANN-Rate).

## Disentangled Ablation Progression and Recoil Elimination

Table~ isolates each architectural and algorithmic stage of SPWM across 3 seeds. Adding smooth MPPI controls to the Phase~1 warmup baseline lifts grasp success modestly from $28.7\%$ to $31.3\%$ while reducing joint acceleration and sign flips. Introducing $\text{C6b} \to \text{F4b}$ contact stabilization (Stage~3a) cuts joint acceleration by $32.1\%$ ($0.01022$ to $0.00694$), reduces minimum error from $0.92$ to $0.73$~cm, and boosts grasp success by $+10.0$~pp ($41.3\%$), while $N = 25$ validation selection (Stage~3b) tightens inter-seed variance from $\pm 11.5\%$ to $\pm 4.2\%$. Adding 2-stage $\mathrm{SE}(3)$ lookahead (Stage~4a) delivers the largest single jump in grasp success ($+12.0$~pp, $39.3\%$ to $51.3\%$) and cuts terminal error from $2.40$ to $2.03$~cm by steering the arm smoothly across $t_c$ rather than reacting belatedly to the target switch. Finally, enabling synchronized HO2 residual-gated visual handover (Stage~4b) adds another $+6.0$~pp ($57.3 \pm 6.1\%$) and produces statistically significant reductions in both minimum error ($-0.054$~cm, $p = 0.0277$) and terminal error ($-0.232$~cm, $p = 2.53 \times 10^{-4}$).

*Caption: 3-Seed Disentangled SPWM Ablation Progression ($[3600, 3649]$, $N = 150$)*

\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{@{}lcccccc@{}}

Ablation Stage & PIL Succ (\%) & Min Err (cm) & Term Err (cm) & $\|\Delta^2 \mathbf{q}\|$ & Flips & Latency (ms) \\

1.\ SPWM-Base (Phase 1 Warmup, Unsmoothed) & $28.7 \pm 15.0$ & $0.87 \pm 0.04$ & $2.34 \pm 0.50$ & 0.01058 & 29.11 & 22.7 \\
2.\ $+$ Smooth MPPI Controls (Phase 1) & $31.3 \pm 13.3$ & $0.92 \pm 0.12$ & $2.29 \pm 0.59$ & 0.01022 & 27.49 & 23.3 \\
3a.\ $+$ Phase 4 Stabilization ($\text{C6b}\to\text{F4b}$, No LA/HO) & $41.3 \pm 11.5$ & $0.73 \pm 0.07$ & $2.45 \pm 0.38$ & 0.00694 & 21.67 & 23.3 \\
3b.\ $+$ $N{=}25$ Val-Selected (No Lookahead/HO) & $39.3 \pm 4.2$ & $0.73 \pm 0.05$ & $2.40 \pm 0.48$ & 0.00688 & 22.15 & 23.3 \\
4a.\ $+$ 2-Stage $\mathrm{SE}(3)$ Lookahead ($w_t \equiv 0$) & $51.3 \pm 7.0$ & $0.69 \pm 0.05$ & $2.03 \pm 0.32$ & 0.00710 & 21.71 & 23.5 \\
**4b.\ $+$ Residual-Gated Handover (HO2, Full SPWM)** & $\mathbf{57.3 \pm 6.1}$ & $\mathbf{0.64 \pm 0.07}$ & $\mathbf{1.80 \pm 0.45}$ & 0.00727 & 22.85 & 23.5 \\

\end{tabular}

Post-hoc forensic decomposition of SPWM Stage~4b across all 150 nominal episodes confirms complete elimination of post-attachment recoil. Mean end-effector error across $[t_c - 3, \dots, t_c + 7]$ evolves monotonically from $1.44 \to 1.59 \to 1.86 \to 2.22$~cm at $t_c$, then drops immediately to $1.88$~cm at $t_c + 1$ and settles through $1.84 \to 1.76 \to 1.72 \to 1.71 \to 1.73 \to 1.80$~cm, removing the $2.58$~cm $t_c + 1$ recoil spike seen prior to synchronized HO2 and $\text{C6b} \to \text{F4b}$. Every episode ($150/150$) reaches within $3.0$~cm of the target ($0\%$ reach failure). Among the $64/150$ failed episodes, $35/150$ fail exclusively on the strict $< 0.05$~rad $\mathrm{SO}(3)$ wrist-orientation threshold while meeting spatial settling, $27/150$ exceed $3.0$~cm during the final 3-step settling window, $22/150$ exhibit post-contact impulse divergence, and only $2/150$ violate terminal joint velocity. Stratifying by geometry and mass shows strong mid-plane ($74.1\%$, $40/54$) and high-plane ($70.0\%$, $21/30$) grasp rates, while low-plane targets ($37.9\%$, $25/66$) and heavy payloads ($47.9\%$, $23/48$ vs.\ $62.7\%$ light and $60.8\%$ medium) concentrate the remaining wrist-orientation errors.

\fbox{\parbox{0.94\columnwidth}{*[Figure 2 Placeholder: Contact-Window Recoil Elimination \& Forensic Breakdown]*}}

*Caption: End-effector position error trajectory across the contact window $[t_c - 3, t_c + 7]$ showing elimination of the $2.58$~cm $t_c+1$ recoil spike in SPWM Stage~4b, paired with the $N = 150$ forensic failure-mode and plane/mass stratification breakdown.*

## Zero-Shot OOD Robustness, Coincidence Parity, and ALIF Mechanism

Table~ reports zero-shot generalization across five Unity PhysX~4 PIL conditions ($N = 150$ episodes per condition, $N = 750$ pooled per model) without retraining or threshold re-tuning. Note that running the nominal condition as a fresh evaluation pass inside the persistent Unity `-batchmode` Metal/PhysX process introduces minor floating-point and solver-state variance ($54.0 \pm 6.9\%$ vs.\ $57.3 \pm 6.1\%$ in Table~).

*Caption: Zero-Shot OOD Robustness Across 5 Unity PhysX~4 Conditions ($N = 150$ Each, $N = 750$ Pooled). Entries Report Grasp Success (\%) / Min Error (cm) / Term Error (cm).*

\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccc@{}}

Condition & SPWM 4b (HO2) & SPWM 4a ($w_t \equiv 0$) & ANN-Rate ($\text{C6b}\to\text{F4b}$, RG) & Deep GRU (OL, $w_t{=}0$) & Deep GRU (RG) \\

Nominal Baseline & 54.0 / 0.67 / 1.82 & 48.7 / 0.67 / 1.98 & 38.0 / 0.83 / 2.52 & 56.7 / 1.11 / 1.94 & 45.3 / 1.17 / 2.16 \\
Sensory Noise ($1.0\%$) & **59.3 / 0.65 / 1.71** & 53.3 / 0.68 / 1.92 & 29.3 / 0.80 / 2.50 & 43.3 / 1.94 / 2.36 & 35.3 / 1.88 / 2.35 \\
Payload Extrap.\ ($4.80$~kg) & **37.3 / 0.69 / 1.88** & 29.3 / 0.75 / 2.17 & 14.0 / 0.83 / 2.55 & 32.7 / 1.23 / 2.16 & 14.7 / 1.25 / 2.39 \\
Actuator Drift ($0.80\times$) & 59.3 / 0.66 / 1.80 & 58.7 / 0.65 / 1.90 & 26.0 / 0.79 / 2.35 & 61.3 / 1.10 / 1.90 & 48.0 / 1.17 / 2.14 \\
Actuator Drift ($1.20\times$) & **52.0 / 0.68 / 1.74** & 46.0 / 0.71 / 1.93 & 28.0 / 0.82 / 2.52 & 50.0 / 1.15 / 2.03 & 37.3 / 1.21 / 2.22 \\

**Pooled ($N = 750$)** & **52.40 / 0.668 / 1.790** & 47.20 / 0.692 / 1.979 & 27.07 / 0.815 / 2.491 & 48.80 / 1.307 / 2.076 & 36.13 / 1.337 / 2.252 \\

\end{tabular}

Under $1.0\%$ uniform background event noise, both Deep GRU (OL) and Deep GRU (RG) lose more than $22\%$ relative grasp success ($43.3\%$ and $35.3\%$) while their minimum placement error inflates to $1.88$--$1.94$~cm. SPWM Stage~4b maintains $59.3 \pm 8.1\%$ grasp success and $0.65$~cm minimum error ($+16.0$~pp, $p = 0.00369$ over Deep GRU (OL); $+24.0$~pp, $p = 1.01 \times 10^{-5}$ over Deep GRU (RG)). Under unseen $4.80$~kg payload extrapolation (exceeding the $4.50$~kg training maximum), SPWM Stage~4b retains $37.3 \pm 4.2\%$ grasp success and $0.69$~cm minimum error---outperforming SPWM Stage~4a by $+8.0$~pp ($29.3\%$, with $-0.288$~cm terminal error reduction, $p = 4.71 \times 10^{-6}$), confirming that HO2 sag adaptation actively corrects unmodeled payload droop. Residual-gated Deep GRU ($14.7\%$) and ANN-Rate ($14.0\%$) collapse under $4.80$~kg payloads ($p \le 1.41 \times 10^{-7}$ vs.\ SPWM Stage~4b). Across all 750 pooled episodes, SPWM Stage~4b ($52.40\%$) significantly surpasses SPWM Stage~4a ($+5.20$~pp, $p = 0.00557$), Deep GRU (RG) ($+16.27$~pp, $p = 8.34 \times 10^{-14}$), and ANN-Rate ($+25.33$~pp, $p = 2.40 \times 10^{-29}$; $+14.67$~pp, $p = 1.70 \times 10^{-10}$ vs.\ pre-stabilization ANN-Rate at $37.73\%$). Even against Deep GRU (OL) at its interference-free ceiling ($48.80\%$), SPWM Stage~4b holds a $+3.60$~pp pooled grasp edge ($p = 0.0910$) while delivering nearly $2\times$ lower minimum error ($0.668$ vs.\ $1.307$~cm, Wilcoxon $p = 1.75 \times 10^{-62}$) and significantly lower terminal error ($1.790$ vs.\ $2.076$~cm, $p = 0.00112$).

\fbox{\parbox{0.94\columnwidth}{*[Figure 3 Placeholder: Five-Condition Zero-Shot OOD Comparison]*}}

*Caption: Five-condition zero-shot OOD comparison across Nominal, $1.0\%$ Sensory Noise, $4.80$~kg Payload Extrapolation, and $0.80\times$/$1.20\times$ Actuator Drift, illustrating both grasp success retention and the $2\times$ spatial precision advantage of SPWM Stage~4b over Deep GRU and ANN-Rate.*

*Coincidence-Filter Parity Control ($1.0\%$ Noise).* To separate the effect of front-end speckle rejection from spiking recurrent dynamics, Table~ enables SPWM's exact density-gated coincidence filter (`\_suppress\_sparse\_speckle`) on frozen Deep GRU and ANN-Rate models under $1.0\%$ noise ($N = 150$). Adding the filter genuinely aids every continuous baseline: Deep GRU (OL) gains $+8.7$~pp ($43.3\%$ to $52.0\%$, reducing minimum error by $-0.535$~cm, $p = 2.41 \times 10^{-7}$), Deep GRU (RG) gains $+4.7$~pp ($35.3\%$ to $40.0\%$), and pre-stabilization ANN-Rate gains $+8.7$~pp ($38.0\%$ to $46.7\%$). Nevertheless, a substantial spiking margin remains even when every baseline receives identical coincidence filtering: SPWM Stage~4b ($59.3\%$, $0.65$~cm Min, $1.71$~cm Term) still outperforms filtered Deep GRU (RG) by $+19.3$~pp ($p = 4.22 \times 10^{-4}$), filtered ANN-Rate (Stab.) by $+26.7$~pp ($p = 1.11 \times 10^{-6}$), and filtered ANN-Rate (Pre-Stab.) by $+12.7$~pp ($p = 0.0319$), and preserves a $-0.762$~cm minimum-error reduction ($p = 1.45 \times 10^{-16}$) and $-0.430$~cm terminal-error reduction ($p = 0.0456$) over filtered Deep GRU (OL) ($52.0\%$, $1.41$~cm Min).

*Caption: Coincidence-Filter Parity Ablation Under $1.0\%$ Sensory Noise ($N = 150$)*

\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{@{}lccccc@{}}

Model + Front-End ($1.0\%$ Noise) & Succ (\%) & $\Delta$ vs.\ Unfiltered & Min Err (cm) & Term Err (cm) & SPWM Margin ($\Delta$~pp / McNemar $p$) \\

**SPWM Stage 4b (Reference)** & $\mathbf{59.3 \pm 8.1}$ & --- & $\mathbf{0.65 \pm 0.04}$ & $\mathbf{1.71 \pm 0.41}$ & --- \\
Deep GRU (OL) + Filter & $52.0 \pm 12.2$ & $+8.7$~pp & $1.41 \pm 0.12$ & $2.14 \pm 0.07$ & $+7.3$~pp ($0.152$) \\
Deep GRU (RG) + Filter & $40.0 \pm 4.0$ & $+4.7$~pp & $1.43 \pm 0.09$ & $2.28 \pm 0.19$ & $+19.3$~pp ($4.22\times 10^{-4}$) \\
ANN-Rate (Stab., RG) + Filter & $32.7 \pm 12.2$ & $+3.3$~pp & $0.80 \pm 0.11$ & $2.42 \pm 0.68$ & $+26.7$~pp ($1.11\times 10^{-6}$) \\
ANN-Rate (Pre-Stab., RG) + Filter & $46.7 \pm 1.2$ & $+8.7$~pp & $1.07 \pm 0.02$ & $2.15 \pm 0.35$ & $+12.7$~pp ($0.0319$) \\

\end{tabular}

*ALIF vs.\ LIF vs.\ ANN-Rate Mechanistic Diagnostics.* Single-seed (Seed~42) perturbation diagnostics explain why this residual advantage persists. Under $1.0\%$ noise, discrete thresholding masks $99.84\%$ of single-step spike-memory perturbations in SPWM (ALIF, $\gamma = 0.18$) and $99.82\%$ in SPWM-LIF ($\gamma = 0.00$), whereas ANN-Rate leaves $98.39\%$ of units continuously perturbed ($1.61\%$ zero-delta fraction, $0.4945$ mean activation). Comparing ALIF against unadapted LIF isolates the role of threshold adaptation across impulses: while LIF fires at $0.2120$ mean rate and expands latent dispersion across payload attachment ($0.921 \to 1.139$), ALIF maintains sparse $0.1226$ firing and contracts pre-to-post-attachment latent dispersion ($0.701 \to 0.587$). Although LIF slightly edges ALIF on Seed~42 nominal ($58.0\%$ vs.\ $50.0\%$), ALIF delivers $+6.0$~pp higher grasp success under $1.0\%$ noise ($64.0\%$ vs.\ $58.0\%$) and $+6.0$~pp higher success under $4.80$~kg payload extrapolation ($42.0\%$ vs.\ $36.0\%$), with tighter nominal placement ($0.63$ / $1.51$~cm vs.\ $0.68$ / $1.56$~cm).

\fbox{\parbox{0.94\columnwidth}{*[Figure 4 Placeholder: Mechanistic Comparison of ALIF, LIF, and ANN-Rate]*}}

*Caption: Mechanistic comparison of ALIF, LIF, and ANN-Rate showing single-step zero-delta masking ($99.84\%$ vs.\ $1.61\%$), pre-to-post-impact latent dispersion contraction ($0.701 \to 0.587$ vs.\ LIF expansion $0.921 \to 1.139$), and OOD grasp retention.*

## Standby-Core vs.\ Active End-to-End Energy Profile

Table~ separates neuromorphic standby monitoring from active MPPI planning across 3 seeds. Because SPWM's ALIF core averages $8,150 \pm 129$ synaptic operations per step ($12.15 \pm 0.19\%$ firing rate), mapping the core onto Loihi-2 ($1.5$~pJ/SOP, excluding passive leakage) consumes $12.22 \pm 0.19$~nJ/step ($0.244 \pm 0.004$~mW at $20$~Hz), representing a $4.94 \pm 0.08\times$ standby core reduction relative to ANN-Rate ($60.36$~nJ, $1.207$~mW) and $22.1\times$/$26.9\times$ reductions relative to Deep GRU ($269.57$~nJ) and Continuous RSSM ($328.55$~nJ) on Jetson Orin GPU ($0.9$~pJ/MAC). During active closed-loop control, however, batched MPPI rollouts (7,680 steps) dominate total energy ($1.219$~G MACs for SPWM and ANN-Rate), yielding identical active end-to-end power ($1.0979$~mJ/step, $21.96$~mW) for both. Even in the active regime, decoupling perception from a compact 158,944-parameter $\mathcal{M}_1$ backbone reduces end-to-end closed-loop energy by $1.59\times$ relative to Deep GRU ($1.7490$~mJ, $34.98$~mW) and $1.93\times$ relative to Continuous RSSM ($2.1236$~mJ, $42.47$~mW).

*Caption: 3-Seed Standby Core vs.\ Active End-to-End Closed-Loop Energy ($20$~Hz)*

\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccc@{}}

Architecture & Core Ops / Step & Standby Core (nJ) & Standby Power & Core Saving vs.\ GPU & MPPI MACs / Step & Active E2E (mJ) & Active Power \\

**SPWM (3 seeds)** & $8,150 \pm 129$ SOPs & $\mathbf{12.22 \pm 0.19}$ & $\mathbf{0.244 \pm 0.004}$~mW & $\mathbf{4.94 \pm 0.08\times}$ & **1.219~G** & **1.0979** & **21.96~mW** \\
ANN-Rate (Orin GPU) & 67,072 MACs & 60.36 & 1.207~mW & $1.00\times$ & 1.219~G & 1.0979 & 21.96~mW \\
Deep GRU (Orin GPU) & 299,520 MACs & 269.57 & 5.391~mW & $1.00\times$ & 1.942~G & 1.7490 & 34.98~mW \\
Continuous RSSM (Orin GPU) & 365,056 MACs & 328.55 & 6.571~mW & $1.00\times$ & 2.358~G & 2.1236 & 42.47~mW \\
Continuous ConvLSTM (Orin GPU) & 2,359,296 MACs & 2,123.37 & 42.467~mW & $1.00\times$ & 111.312~G & 100.1833 & 2,003.67~mW \\

\end{tabular}

# Limitations \& Conclusion

Several simulation and task boundaries remain open for future hardware deployment. First, payload attachment uses a rigid `FixedJoint` palm-latch constraint rather than compliant multi-finger contact dynamics, omitting pre-grasp slip and micro-rebound transients. Second, although the synchronous Unity PhysX~4 bridge validates live 3D log-event rendering and non-diagonal Featherstone inertia coupling, transferring to physical event cameras requires calibrating real sensor refractory noise, asynchronous packet jitter, and unmodeled actuator backlash. Third, the shared control interface provides contact timing $t_c$ and proprioceptive joint feedback $\mathbf{q}_{\text{phys},t}$ across all evaluated controllers; replacing known $t_c$ with an online visual-proprioceptive contact detector is a direct next step. Fourth, forensic decomposition reveals that $35/150$ nominal episodes fail solely on the $< 0.05$~rad terminal $\mathrm{SO}(3)$ wrist-orientation criterion---concentrated on low-plane targets ($37.9\%$ success) and heavy payloads ($47.9\%$)---even when end-effector position settles well within $3.0$~cm. Finally, energy figures use standard per-operation models ($1.5$~pJ/SOP excluding static neuromorphic leakage vs.\ $0.9$~pJ/MAC) rather than board-level power measurements.

Across open-loop rollouts, synchronous PhysX~4 closed-loop manipulation, five zero-shot OOD regimes, and controlled parity ablations, the empirical evidence points to a concrete architectural principle for embodied world models: perception and imagination impose conflicting inductive biases under physical impulses. A sparse, adaptive spiking front-end isolates background event noise, preserves static state through anti-evanescence gating, and contracts post-impact latent dispersion so that live 3D visual loop closure improves control rather than destabilizing it. Separating that frozen estimator from a compact, contact-stabilized dissipative $(\mathbf{q}, \mathbf{p})$ surrogate allows real-time MPPI planning with high spatial precision, lower active energy than dense recurrent baselines, and nearly fivefold standby monitoring power savings during dormant perception.
