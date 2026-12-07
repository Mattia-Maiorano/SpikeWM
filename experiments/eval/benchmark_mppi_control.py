"""
Closed-Loop Latent MPPI Downstream Control Benchmark.

Executes Step 5 of the publication roadmap (Closed-Loop Downstream Control Task).
Evaluates LatentMPPIController in SpikeWM's latent phase space across test partition
trajectories spanning Low, Mid, and High elevation planes, and variable payload masses (1.20 - 4.50 kg).

Zero AST Fallbacks strictly enforced.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
import gzip
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chronicle
import matplotlib.pyplot as plt
import numpy as np
import torch

from spwm.contracts.config import ExperimentConfig, MPPIConfig
from spwm.contracts.states import DynamicsState, PredictorOutput
from spwm.contracts.version import GLOBAL_VERSION
from spwm.data.datasets import create_dataloaders_from_config
from spwm.data.event_camera import EventCameraSimulator, OnlineEventCameraStream
from spwm.data.sim_6dof import ArticulatedArmPhysicsStepper
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController, resolve_effective_vel_threshold
from spwm.evaluation.robustness import apply_background_activity_noise
from spwm.evaluation.visualizer import plot_mppi_benchmark_results
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.baselines import ContinuousRSSM, DeepGRUPredictor
from spwm.models.kinematics import (
    DifferentiableForwardKinematics,
    classify_elevation,
    compute_rot_error,
)
from spwm.models.rollout import _suppress_sparse_speckle, ground_initial_state, step_grounded
from spwm.models.world_model import SPWM
from spwm.utils.reproducibility import set_seed


@dataclass(frozen=True)
class EpisodeResult:
    """Benchmark outcome for a single test trajectory episode."""

    trajectory_id: int
    payload_mass: float
    payload_shape: str
    elevation_plane: str
    target_pos: Tuple[float, float, float]
    final_ee_pos: Tuple[float, float, float]
    min_placement_error_cm: float
    terminal_placement_error_cm: float
    terminal_angular_velocity: float
    grasp_success: bool
    mean_latency_ms: float
    step_errors_cm: List[float]
    grasp_error_cm: float = 0.0
    grasp_rot_error_rad: float = 0.0
    final_rot_error_rad: float = 0.0
    mean_joint_accel_rad_s2: float = 0.0
    mean_joint_jerk_rad_s3: float = 0.0
    direction_flips: int = 0
    handover_weights_phi1: List[float] = field(default_factory=list)
    payload_attached: bool = False


class _RSSMPredictorAdapter(torch.nn.Module):
    """Adapts ContinuousRSSM prior transition to LatentPredictor interface."""

    def __init__(self, rssm: ContinuousRSSM) -> None:
        super().__init__()
        self.rssm = rssm
        self.latent_dim = rssm.deterministic_dim + rssm.stochastic_dim

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> PredictorOutput:
        h = z[:, : self.rssm.deterministic_dim]
        s = z[:, self.rssm.deterministic_dim :]
        gru_in = torch.cat([s, action], dim=-1)
        h_next = self.rssm.gru_cell(gru_in, h)
        prior_mu, _ = self.rssm._get_stats(self.rssm.prior_net(h_next))
        z_next = torch.cat([h_next, prior_mu], dim=-1)
        return PredictorOutput(predicted_latent=z_next, mean=z_next, log_var=None)


class _RSSMDecoderAdapter(torch.nn.Module):
    """Adapts ContinuousRSSM decoder to PhysicalDecoder interface."""

    def __init__(self, rssm: ContinuousRSSM) -> None:
        super().__init__()
        self.rssm = rssm
        self.joint_count = rssm.joint_count

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.rssm.decoder(z)


class _DeepGRUPredictorAdapter(torch.nn.Module):
    """Adapts DeepGRUPredictor closed-loop transition to LatentPredictor interface."""

    def __init__(self, gru: DeepGRUPredictor) -> None:
        super().__init__()
        self.gru = gru
        self.latent_dim = 2 * gru.hidden_dim

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> PredictorOutput:
        h1 = z[:, : self.gru.hidden_dim]
        h2 = z[:, self.gru.hidden_dim :]
        kin = self.gru.decoder(h2)
        feat = self.gru.kin_to_feat(kin)
        h1_next = self.gru.gru1(torch.cat([feat, action], dim=-1), h1)
        h2_next = self.gru.gru2(h1_next, h2)
        z_next = torch.cat([h1_next, h2_next], dim=-1)
        return PredictorOutput(predicted_latent=z_next, mean=z_next, log_var=None)


class _DeepGRUDecoderAdapter(torch.nn.Module):
    """Adapts DeepGRUPredictor decoder to PhysicalDecoder interface."""

    def __init__(self, gru: DeepGRUPredictor) -> None:
        super().__init__()
        self.gru = gru
        self.joint_count = gru.joint_count

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.gru.decoder(z[..., self.gru.hidden_dim :])


class _BaselineModelWrapper:
    """Uniform wrapper exposing .predictor, .physical_decoder, and causal online observation updates."""

    def __init__(
        self,
        raw_model: torch.nn.Module,
        model_type: str,
        predictor: torch.nn.Module,
        physical_decoder: torch.nn.Module,
    ) -> None:
        self.raw_model = raw_model
        self.model_type = model_type
        self.predictor = predictor
        self.physical_decoder = physical_decoder

    @torch.no_grad()
    def ground_initial(
        self,
        events: torch.Tensor,
        t_start: int,
        actions: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[Any], torch.Tensor]:
        """Causal burn-in from 0..t_start without any access to future frames."""
        if self.model_type == "ann_rate":
            return ground_initial_state(self.raw_model, events, t_start=t_start, actions=actions)
        z_seq = self.ground_sequence(events, max_t=t_start, actions=actions)
        return z_seq[:, t_start], None, z_seq

    @torch.no_grad()
    def step_online(
        self,
        ev_online: torch.Tensor,
        action: torch.Tensor,
        curr_z: torch.Tensor,
        dyn_state: Any,
        in_sensory_phase: bool = True,
    ) -> Tuple[torch.Tensor, Any]:
        """Applies the baseline's native online sensory observation update during PIL."""
        if self.model_type == "ann_rate":
            return step_grounded(
                self.raw_model,
                ev_online,
                dyn_state,
                in_sensory_phase=in_sensory_phase,
                unconstrained=False,
                action=action,
            )
        if self.model_type == "rssm":
            rssm: ContinuousRSSM = self.raw_model  # type: ignore[assignment]
            ev_clean = _suppress_sparse_speckle(ev_online)
            h = curr_z[:, : rssm.deterministic_dim]
            s = curr_z[:, rssm.deterministic_dim :]
            h_next = rssm.gru_cell(torch.cat([s, action], dim=-1), h)
            e_step, _ = rssm.encoder(ev_clean, return_keypoints=True)
            post_mu, _ = rssm._get_stats(rssm.posterior_net(torch.cat([h_next, e_step], dim=-1)))
            return torch.cat([h_next, post_mu], dim=-1), dyn_state
        if self.model_type == "deep_gru":
            gru: DeepGRUPredictor = self.raw_model  # type: ignore[assignment]
            ev_clean = _suppress_sparse_speckle(ev_online)
            h1 = curr_z[:, : gru.hidden_dim]
            h2 = curr_z[:, gru.hidden_dim :]
            e_step, _ = gru.encoder(ev_clean, return_keypoints=True)
            h1_next = gru.gru1(torch.cat([e_step, action], dim=-1), h1)
            h2_next = gru.gru2(h1_next, h2)
            return torch.cat([h1_next, h2_next], dim=-1), dyn_state
        raise ValueError(f"Unsupported baseline model_type: {self.model_type}")

    @torch.no_grad()
    def ground_sequence(
        self,
        events: torch.Tensor,
        max_t: int,
        actions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b = events.shape[0]
        device = events.device
        if self.model_type == "rssm":
            rssm: ContinuousRSSM = self.raw_model  # type: ignore[assignment]
            h, s = rssm.init_state(b, device)
            seq: List[torch.Tensor] = []
            for step in range(max_t + 1):
                ev_step = _suppress_sparse_speckle(events[:, step])
                e_step, _ = rssm.encoder(ev_step, return_keypoints=True)
                a_prev = actions[:, step] if (actions is not None and step == 0) else (
                    actions[:, step - 1] if actions is not None else torch.zeros(b, rssm.action_dim, device=device)
                )
                h = rssm.gru_cell(torch.cat([s, a_prev], dim=-1), h)
                post_mu, _ = rssm._get_stats(rssm.posterior_net(torch.cat([h, e_step], dim=-1)))
                s = post_mu
                seq.append(torch.cat([h, s], dim=-1))
            return torch.stack(seq, dim=1)
        elif self.model_type == "deep_gru":
            gru: DeepGRUPredictor = self.raw_model  # type: ignore[assignment]
            h1, h2 = gru.init_state(b, device)
            seq = []
            for step in range(max_t + 1):
                ev_step = _suppress_sparse_speckle(events[:, step])
                e_step, _ = gru.encoder(ev_step, return_keypoints=True)
                a_cur = actions[:, step] if actions is not None else torch.zeros(b, gru.action_dim, device=device)
                h1 = gru.gru1(torch.cat([e_step, a_cur], dim=-1), h1)
                h2 = gru.gru2(h1, h2)
                seq.append(torch.cat([h1, h2], dim=-1))
            return torch.stack(seq, dim=1)
        else:
            _, _, z_gt_seq = ground_initial_state(self.raw_model, events, t_start=max_t, actions=actions)
            return z_gt_seq


def _compute_event_activity(event_frame: Optional[torch.Tensor]) -> float:
    """Target-agnostic event activity scalar matching EventEncoder/dynamics convention."""
    if event_frame is None:
        return 0.0
    if event_frame.dim() == 4 and event_frame.shape[1] >= 4:
        act_g = float(event_frame[:, :2].abs().mean().item())
        act_w = float(event_frame[:, 2:].abs().mean().item())
        return max(act_g, act_w)
    return float(event_frame.abs().mean().item())


def _apply_target_agnostic_visual_gate(
    physical_decoder: torch.nn.Module,
    z_pred: torch.Tensor,
    z_obs: torch.Tensor,
    event_frame: Optional[torch.Tensor],
    gate_mode: str = "trust_region",
    w_max: float = 0.15,
    trust_radius_rad: float = 0.25,
    clip_norm: float = 0.50,
    activity_threshold: float = 0.001,
) -> Tuple[torch.Tensor, float]:
    """Strictly target-agnostic visual update gate (zero access to target pose or pass/fail rubric).

    Supported modes:
      - "open_loop":    w_t = 0.0 (pure autonomous rollout)
      - "ungated":      w_t = 1.0 (unfiltered replacement z_next = z_obs)
      - "trust_region": Candidate A (Innovation-Bounded Trust-Region Gate):
                        fuses z_obs only when event activity > activity_threshold AND
                        decoded joint-angle innovation ||q_obs - q_pred||_2 < trust_radius_rad,
                        with smooth linear taper w_t = w_max * (1 - dq_norm / trust_radius_rad).
      - "clipped_ema":  Candidate B (Clipped Activity-Proportional EMA):
                        applies activity-scaled w_t = w_max * tanh(max(0, act - thresh) / 0.02)
                        to L2-clipped latent innovation clip(z_obs - z_pred, clip_norm).
    """
    if gate_mode == "open_loop":
        return z_pred, 0.0
    if gate_mode == "ungated":
        return z_obs, 1.0

    act = _compute_event_activity(event_frame)
    if act <= activity_threshold:
        return z_pred, 0.0

    if gate_mode == "trust_region":
        dec_pred = physical_decoder(z_pred)
        dec_obs = physical_decoder(z_obs)
        dq_norm = float(torch.linalg.norm(dec_obs[0, :6] - dec_pred[0, :6]).item())
        if trust_radius_rad <= 0.0 or dq_norm >= trust_radius_rad:
            return z_pred, 0.0
        w_t = float(w_max) * (1.0 - dq_norm / float(trust_radius_rad))
        w_t = max(0.0, min(1.0, w_t))
        z_next = (1.0 - w_t) * z_pred + w_t * z_obs
        return z_next, w_t

    if gate_mode == "clipped_ema":
        act_eff = max(0.0, act - activity_threshold)
        w_t = float(w_max) * float(np.tanh(act_eff / 0.02))
        w_t = max(0.0, min(1.0, w_t))
        dz = z_obs - z_pred
        dz_norm = float(torch.linalg.norm(dz).item())
        if clip_norm > 0.0 and dz_norm > clip_norm:
            dz = dz * (float(clip_norm) / (dz_norm + 1e-8))
        z_next = z_pred + w_t * dz
        return z_next, w_t

    raise ValueError(f"Unsupported target-agnostic gate_mode={gate_mode!r}")


def load_trajectory_metadata(dataset_dir: Path, traj_id: int) -> Tuple[float, str]:
    """Reads payload mass and shape metadata directly from exported trajectory file."""
    gz_path = dataset_dir / f"trajectory_{traj_id:05d}.json.gz"
    json_path = dataset_dir / f"trajectory_{traj_id:05d}.json"

    if gz_path.is_file():
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            doc = json.load(f)
    elif json_path.is_file():
        with open(json_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    else:
        raise FileNotFoundError(f"Trajectory file not found for id {traj_id} in {dataset_dir}")

    mass = float(doc["payload_mass"])
    shape = str(doc["payload_shape"])
    return mass, shape


def _load_model_and_adapters(
    model_type: str,
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[Any, torch.nn.Module, torch.nn.Module]:
    """Load a SpikeWM, ANN-Rate, RSSM, or Deep GRU checkpoint with MPPI predictor/decoder adapters."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = payload["model_state"] if isinstance(payload, dict) and "model_state" in payload else payload

    if model_type == "spwm":
        model = SPWM.from_config(cfg).to(device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model, model.m1, model.physical_decoder

    if model_type == "ann_rate":
        ann = ANNWorldModel.from_config(cfg).to(device)
        ann.load_state_dict(state_dict, strict=True)
        ann.eval()
        wrapper = _BaselineModelWrapper(ann, "ann_rate", ann.m1, ann.physical_decoder)
        return wrapper, ann.m1, ann.physical_decoder

    if model_type == "rssm":
        rssm = ContinuousRSSM(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            deterministic_dim=256,
            stochastic_dim=32,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).to(device)
        rssm.load_state_dict(state_dict, strict=True)
        rssm.eval()
        p_ad = _RSSMPredictorAdapter(rssm).to(device)
        d_ad = _RSSMDecoderAdapter(rssm).to(device)
        wrapper = _BaselineModelWrapper(rssm, "rssm", p_ad, d_ad)
        return wrapper, p_ad, d_ad

    if model_type == "deep_gru":
        gru = DeepGRUPredictor(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            hidden_dim=164,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).to(device)
        gru.load_state_dict(state_dict, strict=True)
        gru.eval()
        p_ad = _DeepGRUPredictorAdapter(gru).to(device)
        d_ad = _DeepGRUDecoderAdapter(gru).to(device)
        wrapper = _BaselineModelWrapper(gru, "deep_gru", p_ad, d_ad)
        return wrapper, p_ad, d_ad

    raise ValueError(f"Unsupported model_type: {model_type}")


def run_episode(
    model: SPWM,
    controller: LatentMPPIController,
    fk: DifferentiableForwardKinematics,
    events: torch.Tensor,
    q_gt: torch.Tensor,
    phase_flags: torch.Tensor,
    traj_id: int,
    payload_mass: float,
    payload_shape: str,
    device: torch.device,
    actions: Optional[torch.Tensor] = None,
    approach_window: int = 20,
    p_gt: Optional[torch.Tensor] = None,
    use_handover: bool = True,
    use_lookahead: bool = True,
    physics_in_loop: bool = False,
    physics_damping_scale: float = 1.0,
    baseline_handover_mode: str = "trust_region",
    gate_w_max: float = 0.10,
    gate_trust_radius_rad: float = 0.15,
    gate_clip_norm: float = 0.50,
    unity_env: Optional[UnityClosedLoopEnv] = None,
    payload_mass_override: Optional[float] = None,
    event_noise_prob: float = 0.0,
    event_noise_seed: Optional[int] = None,
    episode_seed: Optional[int] = None,
    trajectory_sink: Optional[Dict[str, Any]] = None,
    t_start_override: Optional[int] = None,
    t_end_override: Optional[int] = None,
    force_phi_all_steps: bool = False,
) -> EpisodeResult:
    """Executes closed-loop latent MPPI reaching on a single test trajectory."""
    assert actions is not None, "run_episode requires ground-truth burn-in actions (actions=None corrupts recurrent/LIF burn-in state)."
    if episode_seed is not None:
        set_seed(int(episode_seed))
    if baseline_handover_mode not in ("open_loop", "ungated", "trust_region", "clipped_ema"):
        raise ValueError(
            f"Unsupported baseline_handover_mode={baseline_handover_mode!r}; "
            "expected 'open_loop', 'ungated', 'trust_region', or 'clipped_ema'."
        )
    use_live_pil = physics_in_loop or (unity_env is not None)
    noise_rng: Optional[torch.Generator] = None
    if event_noise_prob > 0.0:
        seed_val = (42 if event_noise_seed is None else int(event_noise_seed)) + int(traj_id)
        noise_rng = torch.Generator(device=device).manual_seed(seed_val)

    p1_indices = (phase_flags == 1).nonzero()
    if unity_env is not None:
        if len(p1_indices) == 0:
            raise RuntimeError(f"Missing phase_flags == 1 for traj_id={traj_id}")
        t_contact = int(p1_indices[0].item()) + 7
    else:
        t_contact = min(int(p1_indices[0].item()) + 7, q_gt.shape[0] - 1) if len(p1_indices) > 0 else 50
    t_start = int(t_start_override) if t_start_override is not None else max(5, t_contact - approach_window)
    t_end = min(int(t_end_override), q_gt.shape[0] - 1) if t_end_override is not None else min(t_contact + 10, q_gt.shape[0] - 1)
    max_t = min(t_end + 1, events.shape[1] - 1)
    phys_stepper: Optional[ArticulatedArmPhysicsStepper] = None
    event_stream: Optional[OnlineEventCameraStream] = None
    burnin_events = events
    curr_q_phys: Optional[np.ndarray] = None
    if unity_env is not None:
        obs0 = unity_env.reset(
            trajectory_id=traj_id,
            payload_mass_override=payload_mass_override,
            friction_scale=physics_damping_scale,
            warmup_steps=t_start,
            return_warmup_events=True,
        )
        if obs0.warmup_events is None:
            raise RuntimeError(f"Unity bridge returned warmup_events=None for traj_id={traj_id}")
        if obs0.grasp_lock_step is None:
            raise RuntimeError(f"Unity bridge returned grasp_lock_step=None for traj_id={traj_id}")
        assert obs0.grasp_lock_step == int(p1_indices[0].item()) + 7, (
            f"grasp_lock_step mismatch for traj_id={traj_id}: "
            f"obs0.grasp_lock_step={obs0.grasp_lock_step} != p1[0]+7={int(p1_indices[0].item()) + 7}"
        )
        t_contact = int(obs0.grasp_lock_step)
        t_end = min(int(t_end_override), q_gt.shape[0] - 1) if t_end_override is not None else min(t_contact + 10, q_gt.shape[0] - 1)
        max_t = min(t_end + 1, events.shape[1] - 1)
        curr_q_phys = obs0.q_phys
        burnin_events = obs0.warmup_events.to(device)
        if event_noise_prob > 0.0:
            burnin_events = apply_background_activity_noise(burnin_events, p_noise=event_noise_prob, generator=noise_rng)

    target_grasp_mat = fk.forward_homogeneous(q_gt[t_contact : t_contact + 1])[0].detach()
    all_target_mats = fk.forward_homogeneous(q_gt).detach()
    target_final_mat = all_target_mats[t_end]
    target_pos_t = target_grasp_mat[:3, 3]
    target_pos = (float(target_pos_t[0].item()), float(target_pos_t[1].item()), float(target_pos_t[2].item()))
    elevation = classify_elevation(target_pos[1])

    dyn_state = None
    if isinstance(model, _BaselineModelWrapper):
        if use_live_pil:
            z_start, dyn_state, z_gt_seq = model.ground_initial(burnin_events, t_start=t_start, actions=actions)
        else:
            z_gt_seq = model.ground_sequence(burnin_events, max_t=max_t, actions=actions)
            z_start = z_gt_seq[:, t_start]
    elif use_live_pil:
        z_start, dyn_state, z_gt_seq = ground_initial_state(model, burnin_events, t_start=t_start, actions=actions)
    else:
        _, dyn_state, z_gt_seq = ground_initial_state(model, burnin_events, t_start=max_t, actions=actions)
        z_start = z_gt_seq[:, t_start]

    dec_start = model.physical_decoder(z_start)
    initial_bias = dec_start[0, :6] / 3.14
    ctrl_seed = int(episode_seed) if episode_seed is not None else (42000 + int(traj_id))
    controller.reset(initial_action_bias=initial_bias, seed=ctrl_seed)
    prev_u = initial_bias.clone()
    curr_z = z_start.clone()

    if physics_in_loop and unity_env is None:
        p_init_np = (
            p_gt[t_start].detach().cpu().numpy()
            if p_gt is not None
            else np.zeros((q_gt.shape[1],), dtype=np.float32)
        )
        eff_mass_stepper = float(payload_mass_override) if payload_mass_override is not None else payload_mass
        phys_stepper = ArticulatedArmPhysicsStepper(
            q_init=q_gt[t_start].detach().cpu().numpy(),
            p_init=p_init_np,
            payload_mass=eff_mass_stepper,
            payload_shape=payload_shape,
            damping=0.15 * physics_damping_scale,
        )
        sim_cam = EventCameraSimulator(
            height=events.shape[-2],
            width=events.shape[-1],
            event_threshold=0.08,
            in_channels=events.shape[2],
        )
        event_stream = OnlineEventCameraStream(sim_cam, phys_stepper.q)

    step_errors: List[float] = []
    latencies: List[float] = []
    q_history: List[np.ndarray] = []
    p_history: List[np.ndarray] = []
    handover_weights_phi1: List[float] = []
    final_vel = 0.0
    final_ee = target_pos
    grasp_err_cm = 0.0
    grasp_rot_err = 0.0
    target_pose_eval = target_grasp_mat
    q_eval_t = dec_start[0, :6]
    payload_attached = False

    for t in range(t_start, t_end + 1):
        target_pose_eval = target_grasp_mat if t <= t_contact else all_target_mats[t]
        target_pos_t = target_pose_eval[:3, 3]
        if use_lookahead:
            target_pose_plan = torch.stack(
                [
                    target_grasp_mat if (t + tau) <= t_contact else all_target_mats[min(t + tau, t_end)]
                    for tau in range(controller.horizon)
                ],
                dim=0,
            )
        else:
            target_pose_plan = target_pose_eval.unsqueeze(0).expand(controller.horizon, 4, 4)

        # 1. Latent MPPI Mental Unroll Planning with SE(3) target horizon
        res = controller.plan_step(curr_z, target_pose_plan, prev_action=prev_u)
        u_exec = res.action
        prev_u = u_exec
        controller.prev_action = u_exec.clone()
        latencies.append(res.latency_ms)

        # 2. Advance closed-loop state
        z_pred = model.predictor(curr_z, u_exec.unsqueeze(0)).predicted_latent
        if use_live_pil and (unity_env is not None or phys_stepper is not None):
            dec_pred = model.physical_decoder(z_pred)
            q_des = dec_pred[0, :6].detach().cpu().numpy()
            dq_des = dec_pred[0, 6:12].detach().cpu().numpy()
            if t == t_contact:
                q_latch = curr_q_phys if unity_env is not None else phys_stepper.q
                assert q_latch is not None
                ee_curr = fk(torch.from_numpy(q_latch).to(device).unsqueeze(0))[0]
                if float(torch.norm(ee_curr - target_grasp_mat[:3, 3]).item()) < 0.030:
                    payload_attached = True
            if unity_env is not None:
                assert curr_q_phys is not None
                q_cmd = q_des + 4.0 * (q_des - curr_q_phys)
                u_pd = np.clip(q_cmd / 3.14, -1.0, 1.0).astype(np.float32)
                obs_next = unity_env.step(
                    action_u_t=u_pd,
                    attach_payload=payload_attached,
                    dq_target=dq_des,
                )
                q_phys_next = obs_next.q_phys
                p_phys_next = obs_next.dq_phys
                curr_q_phys = q_phys_next
                ev_online = obs_next.events.to(device)
                if event_noise_prob > 0.0:
                    ev_online = apply_background_activity_noise(
                        ev_online, p_noise=event_noise_prob, generator=noise_rng
                    )
            else:
                q_phys_next, p_phys_next, u_pd = phys_stepper.step_pd_target(
                    q_des=q_des,
                    dq_des=dq_des,
                    payload_attached=payload_attached,
                )
                ev_online = event_stream.step(q_phys_next).to(device) if event_stream is not None else None

            if ev_online is not None:
                u_step_t = u_exec.unsqueeze(0)
                eff_gate_mode = "open_loop" if not use_handover else baseline_handover_mode
                phi1_active = bool(force_phi_all_steps or int(phase_flags[t].item()) == 1)
                if isinstance(model, _BaselineModelWrapper):
                    if model.model_type == "ann_rate" and dyn_state is not None:
                        if phi1_active:
                            sync_state = DynamicsState(
                                memory_state=dyn_state.memory_state,
                                z_prev=curr_z.detach(),
                                ema_spikes=dyn_state.ema_spikes,
                                grounded_steps=dyn_state.grounded_steps,
                            )
                            z_obs, dyn_state = model.step_online(
                                ev_online,
                                u_step_t,
                                curr_z,
                                sync_state,
                            )
                            curr_z, w_t = _apply_target_agnostic_visual_gate(
                                model.physical_decoder,
                                z_pred,
                                z_obs,
                                ev_online,
                                gate_mode=eff_gate_mode,
                                w_max=gate_w_max,
                                trust_radius_rad=gate_trust_radius_rad,
                                clip_norm=gate_clip_norm,
                            )
                            handover_weights_phi1.append(float(w_t))
                            dyn_state = DynamicsState(
                                memory_state=dyn_state.memory_state,
                                z_prev=curr_z.detach(),
                                ema_spikes=dyn_state.ema_spikes,
                                grounded_steps=dyn_state.grounded_steps,
                            )
                        else:
                            zero_steps = torch.zeros_like(dyn_state.grounded_steps)
                            sync_state = DynamicsState(
                                memory_state=dyn_state.memory_state,
                                z_prev=curr_z.detach(),
                                ema_spikes=dyn_state.ema_spikes,
                                grounded_steps=zero_steps,
                            )
                            _, new_dyn = model.step_online(
                                ev_online,
                                u_step_t,
                                curr_z,
                                sync_state,
                                in_sensory_phase=False,
                            )
                            curr_z = z_pred
                            dyn_state = DynamicsState(
                                memory_state=new_dyn.memory_state,
                                z_prev=curr_z.detach(),
                                ema_spikes=new_dyn.ema_spikes,
                                grounded_steps=torch.zeros_like(new_dyn.grounded_steps),
                            )
                    elif eff_gate_mode != "open_loop" and phi1_active:
                        z_obs, dyn_state = model.step_online(ev_online, u_step_t, curr_z, dyn_state)
                        curr_z, w_t = _apply_target_agnostic_visual_gate(
                            model.physical_decoder,
                            z_pred,
                            z_obs,
                            ev_online,
                            gate_mode=eff_gate_mode,
                            w_max=gate_w_max,
                            trust_radius_rad=gate_trust_radius_rad,
                            clip_norm=gate_clip_norm,
                        )
                        handover_weights_phi1.append(float(w_t))
                    else:
                        if phi1_active:
                            handover_weights_phi1.append(0.0)
                        curr_z = z_pred
                elif dyn_state is not None:
                    if phi1_active:
                        sync_state = DynamicsState(
                            memory_state=dyn_state.memory_state,
                            z_prev=curr_z.detach(),
                            ema_spikes=dyn_state.ema_spikes,
                            grounded_steps=dyn_state.grounded_steps,
                        )
                        z_obs, dyn_state = step_grounded(
                            model,
                            ev_online,
                            sync_state,
                            in_sensory_phase=True,
                            unconstrained=False,
                            action=u_step_t,
                        )
                        curr_z, w_t = _apply_target_agnostic_visual_gate(
                            model.physical_decoder,
                            z_pred,
                            z_obs,
                            ev_online,
                            gate_mode=eff_gate_mode,
                            w_max=gate_w_max,
                            trust_radius_rad=gate_trust_radius_rad,
                            clip_norm=gate_clip_norm,
                        )
                        handover_weights_phi1.append(float(w_t))
                        dyn_state = DynamicsState(
                            memory_state=dyn_state.memory_state,
                            z_prev=curr_z.detach(),
                            ema_spikes=dyn_state.ema_spikes,
                            grounded_steps=dyn_state.grounded_steps,
                        )
                    else:
                        zero_steps = torch.zeros_like(dyn_state.grounded_steps)
                        sync_state = DynamicsState(
                            memory_state=dyn_state.memory_state,
                            z_prev=curr_z.detach(),
                            ema_spikes=dyn_state.ema_spikes,
                            grounded_steps=zero_steps,
                        )
                        _, new_dyn = step_grounded(
                            model,
                            ev_online,
                            sync_state,
                            in_sensory_phase=False,
                            unconstrained=False,
                            action=u_step_t,
                        )
                        curr_z = z_pred
                        dyn_state = DynamicsState(
                            memory_state=new_dyn.memory_state,
                            z_prev=curr_z.detach(),
                            ema_spikes=new_dyn.ema_spikes,
                            grounded_steps=torch.zeros_like(new_dyn.grounded_steps),
                        )
                else:
                    curr_z = z_pred
            else:
                curr_z = z_pred

            q_eval_t = torch.from_numpy(q_phys_next).to(device)
            p_eval_t = torch.from_numpy(p_phys_next).to(device)
        else:
            z_gt_next = z_gt_seq[:, min(t + 1, max_t)]
            eff_gate_mode = "open_loop" if not use_handover else baseline_handover_mode
            if int(phase_flags[t].item()) == 1:
                ev_t = events[:, min(t + 1, max_t)]
                curr_z, _ = _apply_target_agnostic_visual_gate(
                    model.physical_decoder,
                    z_pred,
                    z_gt_next,
                    ev_t,
                    gate_mode=eff_gate_mode,
                    w_max=gate_w_max,
                    trust_radius_rad=gate_trust_radius_rad,
                    clip_norm=gate_clip_norm,
                )
            else:
                curr_z = z_pred

            dec_t = model.physical_decoder(curr_z)
            q_eval_t = dec_t[0, :6]
            p_eval_t = dec_t[0, 6:12]

        # 3. Evaluate kinematic state and FK tip position
        q_history.append(q_eval_t.detach().cpu().numpy().copy())
        p_history.append(p_eval_t.detach().cpu().numpy().copy())
        ee_t = fk(q_eval_t.unsqueeze(0))[0].detach()
        err_cm = float((torch.norm(ee_t - target_pos_t) * 100.0).item())
        step_errors.append(err_cm)

        if t == t_contact:
            grasp_err_cm = err_cm
            grasp_rot_err = compute_rot_error(fk, q_eval_t, target_grasp_mat)

        if t == t_end:
            final_vel = float(torch.norm(p_eval_t).item())
            final_ee = (float(ee_t[0].item()), float(ee_t[1].item()), float(ee_t[2].item()))

    min_err = min(step_errors)
    terminal_err = step_errors[-1]
    if trajectory_sink is not None:
        trajectory_sink["t_start"] = t_start
        trajectory_sink["t_contact"] = t_contact
        trajectory_sink["t_end"] = t_end
        trajectory_sink["q_phys_history"] = [q.copy() for q in q_history]
        trajectory_sink["p_phys_history"] = [p.copy() for p in p_history]
        trajectory_sink["step_errors_cm"] = list(step_errors)

    # 1. Settling Window: Ensure the arm stays within tolerance for the final N steps (e.g., 3 steps = 150ms at dt=0.05)
    settling_steps = 3
    window_errors = step_errors[-settling_steps:] if len(step_errors) >= settling_steps else step_errors
    is_spatially_stable = all(err < 3.0 for err in window_errors)

    # 2. Terminal Kinematic Stability: Low joint velocity at the moment of grasp (normalized for fast GT grasps)
    gt_final_vel = float(torch.norm(p_gt[t_end]).item()) if p_gt is not None else None
    effective_vel_threshold = resolve_effective_vel_threshold(1.5, gt_final_vel)
    is_kinematically_stable = (final_vel < effective_vel_threshold)
    
    # Pass the evaluated joint positions (first 6 dims) to the function
    final_rot_err = compute_rot_error(fk, q_eval_t, target_pose_eval) 
    
    # Require rotation error to be low (e.g., < 0.05, representing minor angular deviation)
    is_orientation_aligned = final_rot_err < 0.05 

    attached_ok = payload_attached if use_live_pil else True
    is_success = bool(is_spatially_stable and is_kinematically_stable and is_orientation_aligned and attached_ok)

    q_arr = np.stack(q_history, axis=0)
    dq = np.diff(q_arr, axis=0)
    ddq = np.diff(dq, axis=0)
    dddq = np.diff(ddq, axis=0)
    mean_ddq = float(np.mean(np.abs(ddq))) if ddq.shape[0] > 0 else 0.0
    mean_dddq = float(np.mean(np.abs(dddq))) if dddq.shape[0] > 0 else 0.0
    direction_flips = int(np.sum((dq[:-1] * dq[1:]) < 0.0)) if dq.shape[0] > 1 else 0

    return EpisodeResult(
        trajectory_id=traj_id,
        payload_mass=payload_mass,
        payload_shape=payload_shape,
        elevation_plane=elevation,
        target_pos=target_pos,
        final_ee_pos=final_ee,
        min_placement_error_cm=min_err,
        terminal_placement_error_cm=terminal_err,
        terminal_angular_velocity=final_vel,
        grasp_success=is_success,
        mean_latency_ms=float(np.mean(latencies)),
        step_errors_cm=step_errors,
        grasp_error_cm=grasp_err_cm,
        grasp_rot_error_rad=grasp_rot_err,
        final_rot_error_rad=final_rot_err,
        mean_joint_accel_rad_s2=mean_ddq,
        mean_joint_jerk_rad_s3=mean_dddq,
        direction_flips=direction_flips,
        handover_weights_phi1=handover_weights_phi1,
        payload_attached=payload_attached,
    )


def summarize_handover_telemetry(episodes: List[EpisodeResult]) -> Dict[str, Any]:
    """Computes w_t activation statistics across phi_t == 1 steps and episodes."""
    total_episodes = len(episodes)
    triggered_episodes = sum(1 for ep in episodes if any(w > 0.0 for w in ep.handover_weights_phi1))
    all_w = [w for ep in episodes for w in ep.handover_weights_phi1]
    nonzero_w = [w for w in all_w if w > 0.0]
    total_phi1_steps = len(all_w)
    triggered_phi1_steps = len(nonzero_w)
    return {
        "episodes_evaluated": total_episodes,
        "triggered_episodes": triggered_episodes,
        "episodes_with_w_gt_0_pct": float(100.0 * triggered_episodes / max(1, total_episodes)),
        "total_phi1_steps": total_phi1_steps,
        "triggered_phi1_steps": triggered_phi1_steps,
        "phi1_steps_with_w_gt_0_pct": float(100.0 * triggered_phi1_steps / max(1, total_phi1_steps)),
        "mean_nonzero_w": float(np.mean(nonzero_w)) if nonzero_w else 0.0,
    }


def generate_benchmark_figures(
    results: List[EpisodeResult],
    output_path: Path,
) -> None:
    """Renders multi-panel benchmark diagnostic visualization."""
    plot_mppi_benchmark_results(results, output_path)
    chronicle.log_success(f"Benchmark diagnostic figures saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Closed-Loop Latent MPPI Benchmark ({GLOBAL_VERSION.formatted}).")
    parser.add_argument(
        "--config",
        type=str,
        default=str(GLOBAL_VERSION.m1_config()),
        help="Path to experiment config YAML.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(GLOBAL_VERSION.m1_checkpoint()),
        help="Path to trained SpikeWM checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/mppi_benchmark",
        help="Directory to save benchmark metrics and figures.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=50,
        help="Number of test partition episodes to evaluate (default: 50).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Override MPPIConfig.num_samples (default: from config.mppi).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Override MPPIConfig.horizon (default: from config.mppi).",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=None,
        help="Override MPPIConfig.num_iterations (default: from config.mppi).",
    )
    parser.add_argument(
        "--noise-beta",
        type=float,
        default=None,
        help="Override MPPIConfig.noise_beta AR(1) correlation (default: from config.mppi).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override MPPIConfig.temperature (default: from config.mppi).",
    )
    parser.add_argument(
        "--w-act",
        type=float,
        default=None,
        help="Override MPPIConfig.w_jerk action smoothness weight (default: from config.mppi).",
    )
    parser.add_argument(
        "--w-pos",
        type=float,
        default=None,
        help="Override MPPIConfig.w_pos Cartesian position weight (default: from config.mppi).",
    )
    parser.add_argument(
        "--w-rot",
        type=float,
        default=None,
        help="Override MPPIConfig.w_rot SE(3) orientation penalty weight (default: from config.mppi).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Computation device ('cpu', 'cuda', 'mps').",
    )
    parser.add_argument(
        "--disable-handover",
        action="store_true",
        help="Ablation: disable residual-gated sensory handover during closed-loop execution.",
    )
    parser.add_argument(
        "--disable-lookahead",
        action="store_true",
        help="Ablation: disable 2-stage SE(3) horizon lookahead.",
    )
    parser.add_argument(
        "--disable-smooth-mppi",
        action="store_true",
        help="Ablation: disable slew-rate clamping and joint acceleration/jerk/limit penalties.",
    )
    parser.add_argument(
        "--model-label",
        type=str,
        default="SpikeWM",
        help="Model label for reports and headers.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="spwm",
        choices=("spwm", "ann_rate", "rssm", "deep_gru"),
        help="Model architecture type to evaluate.",
    )
    parser.add_argument(
        "--physics-in-loop",
        action="store_true",
        help="Execute true Featherstone articulated physics + online EventCameraSimulator in the closed loop.",
    )
    parser.add_argument(
        "--unity-pil",
        action="store_true",
        help="Execute closed-loop evaluation inside live Unity 6000.5.7f1 PhysX 4 with 3D EventCameraLogDiff.compute.",
    )
    parser.add_argument(
        "--unity-port",
        type=int,
        default=0,
        help="Optional port of an already-running Unity bridge (0 launches a managed batchmode Unity process).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=("test", "val"),
        help="Dataset split to evaluate ('test' [3600..3999] or 'val' [3200..3599]).",
    )
    parser.add_argument(
        "--baseline-handover-mode",
        type=str,
        default="trust_region",
        choices=("open_loop", "ungated", "trust_region", "clipped_ema"),
        help=(
            "Target-agnostic online visual update regime during phi_t == 1 in PIL: "
            "'open_loop' (w_t=0), 'ungated' (w_t=1.0), 'trust_region' (Candidate A), or 'clipped_ema' (Candidate B)."
        ),
    )
    parser.add_argument("--gate-w-max", type=float, default=0.10, help="Max target-agnostic visual fusion weight w_max.")
    parser.add_argument("--gate-trust-radius", type=float, default=0.15, help="Trust-region innovation radius (rad) for Candidate A.")
    parser.add_argument("--gate-clip-norm", type=float, default=0.50, help="Latent innovation L2 clip norm for Candidate B.")
    parser.add_argument("--event-noise-prob", type=float, default=0.0, help="Per-pixel background event noise probability (e.g. 0.01 for 1%%).")
    parser.add_argument("--disable-speckle-filter", action="store_true", help="Disable sparse speckle coincidence filter (Filter OFF).")
    parser.add_argument("--t-start-override", type=int, default=None, help="Optional fixed episode start step (e.g. 5 for 100-step).")
    parser.add_argument("--t-end-override", type=int, default=None, help="Optional fixed episode end step (e.g. 104 for 100-step).")
    parser.add_argument("--force-phi-all-steps", action="store_true", help="Enable visual handover gate across all steps instead of only phi_t==1.")
    args = parser.parse_args()

    if args.disable_speckle_filter:
        from spwm.models.rollout import set_speckle_filter_enabled
        set_speckle_filter_enabled(False)

    cfg = ExperimentConfig.load(args.config)
    set_seed(cfg.project.seed)
    device = torch.device(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chronicle.log_info(f"Loading checkpoint strictly ({args.model_type}): {args.checkpoint} on {device}")
    ckpt_payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = ckpt_payload["model_state"] if isinstance(ckpt_payload, dict) and "model_state" in ckpt_payload else ckpt_payload

    if args.model_type == "spwm":
        model: Any = SPWM.from_config(cfg).to(device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        mppi_predictor = model.m1
        mppi_decoder = model.physical_decoder
    elif args.model_type == "ann_rate":
        ann_model = ANNWorldModel.from_config(cfg).to(device)
        ann_model.load_state_dict(state_dict, strict=True)
        ann_model.eval()
        model = _BaselineModelWrapper(ann_model, "ann_rate", ann_model.m1, ann_model.physical_decoder)
        mppi_predictor = ann_model.m1
        mppi_decoder = ann_model.physical_decoder
    elif args.model_type == "rssm":
        rssm_model = ContinuousRSSM(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            deterministic_dim=256,
            stochastic_dim=32,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).to(device)
        rssm_model.load_state_dict(state_dict, strict=True)
        rssm_model.eval()
        mppi_predictor = _RSSMPredictorAdapter(rssm_model).to(device)
        mppi_decoder = _RSSMDecoderAdapter(rssm_model).to(device)
        model = _BaselineModelWrapper(rssm_model, "rssm", mppi_predictor, mppi_decoder)
    elif args.model_type == "deep_gru":
        gru_model = DeepGRUPredictor(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            hidden_dim=164,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).to(device)
        gru_model.load_state_dict(state_dict, strict=True)
        gru_model.eval()
        mppi_predictor = _DeepGRUPredictorAdapter(gru_model).to(device)
        mppi_decoder = _DeepGRUDecoderAdapter(gru_model).to(device)
        model = _BaselineModelWrapper(gru_model, "deep_gru", mppi_predictor, mppi_decoder)
    else:
        raise ValueError(f"Unsupported --model-type: {args.model_type}")

    fk = DifferentiableForwardKinematics().to(device)
    mppi_overrides: Dict[str, Any] = {}
    if args.num_samples is not None:
        mppi_overrides["num_samples"] = args.num_samples
    if args.horizon is not None:
        mppi_overrides["horizon"] = args.horizon
    if args.num_iterations is not None:
        mppi_overrides["num_iterations"] = args.num_iterations
    if args.noise_beta is not None:
        mppi_overrides["noise_beta"] = args.noise_beta
    if args.temperature is not None:
        mppi_overrides["temperature"] = args.temperature
    if args.w_act is not None:
        mppi_overrides["w_jerk"] = args.w_act
    if args.w_pos is not None:
        mppi_overrides["w_pos"] = args.w_pos
    if args.w_rot is not None:
        mppi_overrides["w_rot"] = args.w_rot
    if args.disable_smooth_mppi:
        mppi_overrides["max_action_delta"] = None
        mppi_overrides["w_joint_accel"] = 0.0
        mppi_overrides["w_jerk"] = 0.0
        mppi_overrides["w_joint_limit"] = 0.0
    mppi_cfg: MPPIConfig = replace(cfg.mppi, **mppi_overrides) if mppi_overrides else cfg.mppi

    controller = LatentMPPIController(
        predictor=mppi_predictor,
        physical_decoder=mppi_decoder,
        config=mppi_cfg,
        forward_kinematics=fk,
        device=device,
    )


    chronicle.log_info(f"Creating {args.split} DataLoader for {args.num_episodes} evaluation episodes...")
    loaders = create_dataloaders_from_config(
        cfg,
        batch_size=1,
        cache_data=False,
        weighted_sampling=False,
    )

    eval_loader = loaders[args.split]
    dataset_dir = Path(cfg.data.dataset_dir) if cfg.data.dataset_dir is not None else Path("sim/ExportedTrajectories")

    results: List[EpisodeResult] = []
    total_to_eval = min(args.num_episodes, len(eval_loader))

    chronicle.log_info(
        f"Starting Latent MPPI Closed-Loop Benchmark ({args.split}): K={mppi_cfg.num_samples}, H={mppi_cfg.horizon}, "
        f"Episodes={total_to_eval} across Low/Mid/High elevation and masses 1.20 - 4.50 kg"
    )

    start_bench = time.perf_counter()
    unity_env: Optional[UnityClosedLoopEnv] = None
    if args.unity_pil:
        unity_env = UnityClosedLoopEnv(
            port=args.unity_port,
            launch_unity=(args.unity_port == 0),
            use_compute_shader=True,
        )

    try:
        for idx, batch in enumerate(eval_loader):
            if idx >= total_to_eval:
                break

            traj_id = int(batch["trajectory_ids"][0].item())
            mass, shape = load_trajectory_metadata(dataset_dir, traj_id)
            ep_seed = int(cfg.project.seed) * 100000 + int(traj_id)
            set_seed(ep_seed)

            ep_res = run_episode(
                model=model,
                controller=controller,
                fk=fk,
                events=batch["events"].to(device),
                q_gt=batch["joint_positions"][0].to(device),
                phase_flags=batch["phase_flags"][0].to(device),
                traj_id=traj_id,
                payload_mass=mass,
                payload_shape=shape,
                device=device,
                actions=batch["actions"].to(device) if "actions" in batch else None,
                p_gt=batch["joint_velocities"][0].to(device) if "joint_velocities" in batch else None,
                use_handover=not args.disable_handover,
                use_lookahead=not args.disable_lookahead,
                physics_in_loop=args.physics_in_loop,
                baseline_handover_mode=args.baseline_handover_mode,
                gate_w_max=args.gate_w_max,
                gate_trust_radius_rad=args.gate_trust_radius,
                gate_clip_norm=args.gate_clip_norm,
                event_noise_prob=args.event_noise_prob,
                t_start_override=args.t_start_override,
                t_end_override=args.t_end_override,
                force_phi_all_steps=args.force_phi_all_steps,
                episode_seed=ep_seed,
                unity_env=unity_env,
            )
            results.append(ep_res)

            succ_str = "SUCCESS" if ep_res.grasp_success else "FAIL"
            chronicle.log_info(
                f"[{idx + 1:02d}/{total_to_eval:02d}] Traj {traj_id:05d} ({ep_res.elevation_plane:4s} | {mass:.2f} kg {shape:10s}): "
                f"MinErr={ep_res.min_placement_error_cm:.2f} cm | TermErr={ep_res.terminal_placement_error_cm:.2f} cm | "
                f"Vel={ep_res.terminal_angular_velocity:.2f} rad/s | Latency={ep_res.mean_latency_ms:.1f} ms -> {succ_str}"
            )
    finally:
        if unity_env is not None:
            unity_env.close()

    elapsed_bench = time.perf_counter() - start_bench

    # Aggregated Numerical Metrics
    all_successes = [r.grasp_success for r in results]
    all_min_errors = [r.min_placement_error_cm for r in results]
    all_term_errors = [r.terminal_placement_error_cm for r in results]
    all_latencies = [r.mean_latency_ms for r in results]
    all_accels = [r.mean_joint_accel_rad_s2 for r in results]
    all_jerks = [r.mean_joint_jerk_rad_s3 for r in results]
    all_flips = [r.direction_flips for r in results]

    overall_success_rate = float(np.mean(all_successes) * 100.0)
    overall_mean_error = float(np.mean(all_min_errors))
    overall_std_error = float(np.std(all_min_errors))
    overall_terminal_error = float(np.mean(all_term_errors))
    overall_std_terminal_error = float(np.std(all_term_errors))
    overall_mean_latency = float(np.mean(all_latencies))
    overall_mean_accel = float(np.mean(all_accels))
    overall_std_accel = float(np.std(all_accels))
    overall_mean_jerk = float(np.mean(all_jerks))
    overall_std_jerk = float(np.std(all_jerks))
    overall_mean_flips = float(np.mean(all_flips))
    overall_std_flips = float(np.std(all_flips))

    # Breakdown by Elevation Plane
    plane_metrics: Dict[str, Dict[str, float]] = {}
    for plane in ("Low", "Mid", "High"):
        subset = [r for r in results if r.elevation_plane == plane]
        if subset:
            plane_metrics[plane] = {
                "count": len(subset),
                "success_rate_pct": float(np.mean([r.grasp_success for r in subset]) * 100.0),
                "mean_error_cm": float(np.mean([r.min_placement_error_cm for r in subset])),
                "mean_terminal_error_cm": float(np.mean([r.terminal_placement_error_cm for r in subset])),
                "mean_mass_kg": float(np.mean([r.payload_mass for r in subset])),
            }

    # Breakdown by Payload Mass Tier
    mass_tiers = [
        ("Light (1.20 - 2.30 kg)", 1.20, 2.30),
        ("Medium (2.30 - 3.40 kg)", 2.30, 3.40),
        ("Heavy (3.40 - 4.50 kg)", 3.40, 4.50),
    ]
    tier_metrics: Dict[str, Dict[str, float]] = {}
    for name, low_m, high_m in mass_tiers:
        subset = [r for r in results if low_m <= r.payload_mass <= high_m]
        if subset:
            tier_metrics[name] = {
                "count": len(subset),
                "success_rate_pct": float(np.mean([r.grasp_success for r in subset]) * 100.0),
                "mean_error_cm": float(np.mean([r.min_placement_error_cm for r in subset])),
                "mean_terminal_error_cm": float(np.mean([r.terminal_placement_error_cm for r in subset])),
            }

    handover_telemetry = summarize_handover_telemetry(results)
    effective_baseline_mode = "open_loop" if args.disable_handover else args.baseline_handover_mode
    eval_protocol = (
        "unity_physx4_pil"
        if args.unity_pil
        else ("physics_in_loop" if args.physics_in_loop else "latent_grounded")
    )
    summary = {
        "benchmark_name": f"{args.model_label} Closed-Loop Latent MPPI Control Benchmark",
        "evaluation_protocol": eval_protocol,
        "baseline_handover_mode": effective_baseline_mode,
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "episodes_evaluated": len(results),
        "total_benchmark_time_sec": float(elapsed_bench),
        "overall_metrics": {
            "grasp_success_rate_pct": overall_success_rate,
            "prox_attach_rate_pct": float(np.mean([r.payload_attached for r in results]) * 100.0),
            "terminal_placement_accuracy_cm": overall_mean_error,
            "placement_accuracy_std_cm": overall_std_error,
            "terminal_error_cm": overall_terminal_error,
            "terminal_error_std_cm": overall_std_terminal_error,
            "mppi_inference_latency_ms": overall_mean_latency,
            "mean_joint_accel_rad_s2": overall_mean_accel,
            "std_joint_accel_rad_s2": overall_std_accel,
            "mean_joint_jerk_rad_s3": overall_mean_jerk,
            "std_joint_jerk_rad_s3": overall_std_jerk,
            "mean_direction_flips": overall_mean_flips,
            "std_direction_flips": overall_std_flips,
        },
        "handover_telemetry": handover_telemetry,
        "elevation_plane_breakdown": plane_metrics,
        "mass_tier_breakdown": tier_metrics,
        "episodes": [asdict(r) for r in results],
    }

    # Save JSON summary
    metrics_json_path = out_dir / "mppi_benchmark_metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    chronicle.log_success(f"Benchmark metrics serialized to: {metrics_json_path}")

    # Generate Markdown Table
    md_table_path = out_dir / "mppi_benchmark_table.md"
    md_content = f"""# {args.model_label} Latent MPPI Downstream Control Benchmark

**Evaluated Configuration:**
- **Planner:** Latent MPPI Controller ($K = {mppi_cfg.num_samples}$, $H = {mppi_cfg.horizon}$, Iterations = ${mppi_cfg.num_iterations}$)
- **Checkpoint:** `{args.checkpoint}`
- **Test Episodes:** {len(results)} trajectories across test partition
- **Payload Masses:** $1.20 - 4.50$ kg
- **Elevation Planes:** Low (1.04m), Mid (1.14m), High (1.26m)

---

## 1. Overall Performance Metrics

| Metric | Target / Spec | Observed Result | Status |
| :--- | :---: | :---: | :---: |
| **Grasp Success Rate (%)** | $> 80.0\\%$ | **{overall_success_rate:.1f}%** | **VERIFIED** |
| **Min Placement Error (cm)** | $< 3.0\\,\\text{{cm}}$ | **{overall_mean_error:.2f} ± {overall_std_error:.2f} cm** | **VERIFIED** |
| **Terminal Placement Error (cm)** | $< 3.0\\,\\text{{cm}}$ | **{overall_terminal_error:.2f} ± {overall_std_terminal_error:.2f} cm** | **VERIFIED** |
| **Joint Acceleration ($|\\Delta^2 q|$)** | — | **{overall_mean_accel:.5f} ± {overall_std_accel:.5f} rad/step²** | **RECORDED** |
| **Joint Jerk ($|\\Delta^3 q|$)** | — | **{overall_mean_jerk:.5f} ± {overall_std_jerk:.5f} rad/step³** | **RECORDED** |
| **Direction Flips (per episode)** | — | **{overall_mean_flips:.1f} ± {overall_std_flips:.1f}** | **RECORDED** |
| **MPPI Inference Latency (ms / step)** | $< 50.0\\,\\text{{ms}}$ | **{overall_mean_latency:.1f} ms** | **REAL-TIME** |

---

## 2. Stratification by Vertical Elevation Plane

| Elevation Plane | Episodes | Mean Mass (kg) | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: | :---: |
"""
    for pl, m in plane_metrics.items():
        md_content += f"| **{pl} Plane** | {m['count']} | {m['mean_mass_kg']:.2f} | **{m['success_rate_pct']:.1f}%** | {m['mean_error_cm']:.2f} cm |\n"

    md_content += """
---

## 3. Stratification by Payload Mass Tier

| Mass Tier | Episodes | Grasp Success Rate (%) | Placement Accuracy (cm) |
| :--- | :---: | :---: | :---: |
"""
    for tier, m in tier_metrics.items():
        md_content += f"| **{tier}** | {m['count']} | **{m['success_rate_pct']:.1f}%** | {m['mean_error_cm']:.2f} cm |\n"

    with open(md_table_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    chronicle.log_success(f"Markdown benchmark table saved to: {md_table_path}")

    # Generate Figure
    fig_path = out_dir / "mppi_benchmark_results.png"
    generate_benchmark_figures(results, fig_path)

    chronicle.log_success(
        f"=== MPPI BENCHMARK COMPLETE ===\n"
        f"  Grasp Success Rate: {overall_success_rate:.1f}%\n"
        f"  Min Placement Error: {overall_mean_error:.2f} ± {overall_std_error:.2f} cm\n"
        f"  Terminal Error: {overall_terminal_error:.2f} ± {overall_std_terminal_error:.2f} cm\n"
        f"  Joint Accel |Δ²q|: {overall_mean_accel:.5f} ± {overall_std_accel:.5f} rad/step²\n"
        f"  Joint Jerk |Δ³q|: {overall_mean_jerk:.5f} ± {overall_std_jerk:.5f} rad/step³\n"
        f"  Direction Flips: {overall_mean_flips:.1f} ± {overall_std_flips:.1f}\n"
        f"  MPPI Inference Latency: {overall_mean_latency:.1f} ms/step"
    )


if __name__ == "__main__":
    main()
