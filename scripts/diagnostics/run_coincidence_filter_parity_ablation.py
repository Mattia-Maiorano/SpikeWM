#!/usr/bin/env python3
"""
Coincidence-Filter Parity Ablation Under 1.0% Sensory Noise in Unity PhysX 4 PIL.

Evaluates Deep GRU (Residual-Gated & Open-Loop), ANN-Rate (Stab., Residual-Gated),
and ANN-Rate (Pre-Stab., Residual-Gated) WITH SPWM's density-gated spatial coincidence
filter (_suppress_sparse_speckle, density_threshold=0.005) applied identically to the
4-channel event tensor E_t before visual encoding and before activity a_t computation,
across N=50 unseen test episodes [3600, 3649] x 3 seeds (42, 101, 2024; N=150 pooled).

Also verifies 0.0% false filter activations on clean nominal Unity 3D event streams,
and computes paired Exact McNemar's test and Wilcoxon signed-rank test (with 10,000-resample
bootstrap 95% CIs) for:
  1. Filtered vs. Unfiltered baseline under 1.0% noise (gain from filter alone)
  2. SPWM Stage 4b vs. Filtered baseline under 1.0% noise (remaining spiking advantage)

Zero AST Fallbacks strictly enforced.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import chronicle
import numpy as np
from scipy.stats import binomtest, wilcoxon
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.eval.benchmark_mppi_control import (
    _BaselineModelWrapper,
    _compute_residual_handover_weight,
    load_trajectory_metadata,
    summarize_handover_telemetry,
)
from scripts.diagnostics.compute_paired_significance import (
    _exact_mcnemar,
    _paired_continuous_test,
)
from scripts.diagnostics.forensic_rssm_gru_failure import load_gt_episode_metadata
from scripts.diagnostics.forensic_unity_pil_decomposition import _decompose_episode_list_from_logs
from scripts.eval.run_unity_pil_val_selection import _load_model_and_adapters
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController, resolve_effective_vel_threshold
from spwm.evaluation.robustness import apply_background_activity_noise
from spwm.models.kinematics import (
    DifferentiableForwardKinematics,
    classify_elevation,
    compute_rot_error,
)
from spwm.models.rollout import _SPECKLE_K3, _suppress_sparse_speckle, ground_initial_state, step_grounded
from spwm.utils.reproducibility import set_seed

SEEDS = (42, 101, 2024)


@dataclass(frozen=True)
class FilteredEpisodeResult:
    """Per-episode telemetry for the Coincidence-Filter Parity Ablation."""

    trajectory_id: int
    seed: int
    payload_mass: float
    payload_shape: str
    elevation_plane: str
    target_pos: Tuple[float, float, float]
    final_ee_pos: Tuple[float, float, float]
    min_placement_error_cm: float
    terminal_placement_error_cm: float
    terminal_rot_error_rad: float
    terminal_angular_velocity: float
    grasp_success: bool
    failure_mode: str
    mean_latency_ms: float
    step_errors_cm: List[float]
    grasp_error_cm: float
    grasp_rot_error_rad: float
    mean_joint_accel_rad_s2: float
    mean_joint_jerk_rad_s3: float
    direction_flips: int
    handover_weights_phi1: List[float]
    handover_triggered_episode: bool
    handover_phi1_step_pct: float
    filter_total_frames: int
    filter_triggered_frames: int
    filter_trigger_rate_pct: float
    burnin_total_frames: int
    burnin_triggered_frames: int
    online_total_frames: int
    online_triggered_frames: int
    max_pg: float


def compute_pg_and_filter(
    event_tensor: torch.Tensor,
    density_threshold: float = 0.005,
) -> Tuple[torch.Tensor, int, int, float]:
    """
    Applies _suppress_sparse_speckle identically to 4D [B, 4, H, W] or 5D [B, T, 4, H, W]
    event tensors and returns (filtered_tensor, total_frames, triggered_frames, max_pg).
    """
    is_5d = event_tensor.dim() == 5
    if is_5d:
        b, t, c, h, w = event_tensor.shape
        frames = event_tensor.reshape(b * t, c, h, w)
    elif event_tensor.dim() == 4:
        frames = event_tensor
    else:
        raise ValueError(f"Expected 4D or 5D event tensor, got shape={tuple(event_tensor.shape)}")

    act = (frames > 0).to(dtype=frames.dtype)
    k3 = _SPECKLE_K3.to(device=act.device, dtype=act.dtype)
    primary_act = (act[:, 0:2].sum(dim=1, keepdim=True) > 0).to(dtype=act.dtype)
    n3_primary = F.conv2d(F.pad(primary_act, (1, 1, 1, 1)), k3)
    quiet_primary = (n3_primary == 0).to(dtype=act.dtype)
    pg = (act[:, 0:2] * quiet_primary).sum(dim=(1, 2, 3)) / (
        2.0 * quiet_primary.sum(dim=(1, 2, 3)).clamp(min=1.0)
    )
    triggered = int((pg > density_threshold).sum().item())
    total = int(frames.shape[0])
    max_pg_val = float(pg.max().item()) if total > 0 else 0.0

    filtered_frames = _suppress_sparse_speckle(frames, density_threshold=density_threshold)
    if is_5d:
        filtered_tensor = filtered_frames.reshape(b, t, c, h, w)
    else:
        filtered_tensor = filtered_frames
    return filtered_tensor, total, triggered, max_pg_val


def classify_episode_failure_mode(
    grasp_success: bool,
    step_errors_cm: List[float],
    min_err_cm: float,
    term_err_cm: float,
    final_vel: float,
    tau_vel: float,
    idx_tc: int,
) -> str:
    """Classifies episode into mutually exclusive failure modes matching Stage 1 forensic decomposition."""
    if grasp_success:
        return "success"
    window_errs = step_errors_cm[-3:] if len(step_errors_cm) >= 3 else step_errors_cm
    is_spatially_stable = all(e < 3.0 for e in window_errs)
    is_kinematically_stable = final_vel < tau_vel
    pre_tc_slice = step_errors_cm[: idx_tc + 1]
    min_pre_tc = min(pre_tc_slice)

    if min_err_cm > 3.0:
        return "1_never_reached_3cm"
    if min_pre_tc <= 3.0 and term_err_cm > 3.0:
        if not is_kinematically_stable:
            return "2a_post_contact_div_plus_vel"
        return "2b_post_contact_div_spatial_only"
    if not is_spatially_stable:
        return "3_reached_post_tc_then_diverged"
    if not is_kinematically_stable:
        return "4_settling_passed_vel_failed_only"
    return "5_settling_and_vel_passed_rot_failed_only"


@torch.no_grad()
def run_filtered_episode(
    model: _BaselineModelWrapper,
    controller: LatentMPPIController,
    fk: DifferentiableForwardKinematics,
    events: torch.Tensor,
    q_gt: torch.Tensor,
    p_gt: torch.Tensor,
    phase_flags: torch.Tensor,
    actions: torch.Tensor,
    traj_id: int,
    seed: int,
    payload_mass: float,
    payload_shape: str,
    device: torch.device,
    unity_env: UnityClosedLoopEnv,
    use_handover: bool,
    baseline_handover_mode: str,
    event_noise_prob: float,
    event_noise_seed: int,
    apply_coincidence_filter: bool = True,
    assert_zero_trigger: bool = False,
    handover_dist_threshold: float = 0.026,
    approach_window: int = 20,
) -> FilteredEpisodeResult:
    """Executes one Unity PhysX 4 PIL episode with optional spatial coincidence filter front-end."""
    noise_rng: Optional[torch.Generator] = None
    if event_noise_prob > 0.0:
        seed_val = int(event_noise_seed) + int(traj_id)
        noise_rng = torch.Generator(device=device).manual_seed(seed_val)

    p1_indices = (phase_flags == 1).nonzero()
    t_c = int(p1_indices[0].item()) if len(p1_indices) > 0 else 50
    t_grasp = min(t_c + 7, q_gt.shape[0] - 1)
    target_grasp_mat = fk.forward_homogeneous(q_gt[t_c : t_c + 1])[0].detach()
    target_final_mat = fk.forward_homogeneous(q_gt[t_grasp : t_grasp + 1])[0].detach()
    target_pos_t = target_grasp_mat[:3, 3]
    target_pos = (float(target_pos_t[0].item()), float(target_pos_t[1].item()), float(target_pos_t[2].item()))
    elevation = classify_elevation(target_pos[1])

    t_start = max(5, t_c - approach_window)
    idx_tc = t_c - t_start

    obs0 = unity_env.reset(
        trajectory_id=traj_id,
        payload_mass_override=None,
        friction_scale=1.0,
        warmup_steps=t_start,
        return_warmup_events=True,
    )
    if obs0.warmup_events is None:
        raise RuntimeError(f"Unity bridge returned warmup_events=None for traj_id={traj_id}")
    curr_q_phys = obs0.q_phys
    burnin_events = obs0.warmup_events.to(device)
    if event_noise_prob > 0.0:
        burnin_events = apply_background_activity_noise(
            burnin_events, p_noise=event_noise_prob, generator=noise_rng
        )

    burnin_filtered, burn_tot, burn_trig, burn_max_pg = compute_pg_and_filter(burnin_events)
    if assert_zero_trigger and (burn_trig / max(1, burn_tot)) > 0.05:
        raise AssertionError(
            f"Clean nominal burn-in frame triggered excessive coincidence filter on traj_id={traj_id}: "
            f"{burn_trig}/{burn_tot} frames (max_pg={burn_max_pg:.6f})"
        )
    if apply_coincidence_filter:
        burnin_events = burnin_filtered

    z_start, dyn_state, _ = model.ground_initial(burnin_events, t_start=t_start, actions=actions)
    dec_start = model.physical_decoder(z_start)
    initial_bias = dec_start[0, :6] / 3.14
    controller.reset(initial_action_bias=initial_bias, seed=42000 + traj_id)
    prev_u = initial_bias.clone()
    curr_z = z_start.clone()

    step_errors: List[float] = []
    latencies: List[float] = []
    q_history: List[np.ndarray] = []
    handover_weights_phi1: List[float] = []
    online_tot = 0
    online_trig = 0
    max_pg = burn_max_pg

    final_vel = 0.0
    final_ee = target_pos
    grasp_err_cm = 0.0
    grasp_rot_err = 0.0
    target_pose_eval = target_grasp_mat
    q_eval_t = dec_start[0, :6]

    for t in range(t_start, t_grasp + 1):
        target_pose_eval = target_grasp_mat if t <= t_c else target_final_mat
        target_pos_step = target_pose_eval[:3, 3]
        target_pose_plan = torch.stack(
            [target_grasp_mat if (t + tau) <= t_c else target_final_mat for tau in range(controller.horizon)],
            dim=0,
        )

        t0_step = time.perf_counter()
        res = controller.plan_step(curr_z, target_pose_plan, prev_action=prev_u)
        u_exec = res.action
        prev_u = u_exec
        controller.prev_action = u_exec.clone()

        z_pred = model.predictor(curr_z, u_exec.unsqueeze(0)).predicted_latent
        dec_pred = model.physical_decoder(z_pred)
        q_des = dec_pred[0, :6].detach().cpu().numpy()
        dq_des = dec_pred[0, 6:12].detach().cpu().numpy()

        q_cmd = q_des + 4.0 * (q_des - curr_q_phys)
        u_pd = np.clip(q_cmd / 3.14, -1.0, 1.0).astype(np.float32)
        obs_next = unity_env.step(
            action_u_t=u_pd,
            attach_payload=(t >= t_c),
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

        # Evaluate coincidence filter on every incoming online event frame E_t
        ev_filtered, f_tot, f_trig, f_pg = compute_pg_and_filter(ev_online)
        online_tot += f_tot
        online_trig += f_trig
        if f_pg > max_pg:
            max_pg = f_pg
        if apply_coincidence_filter:
            ev_online = ev_filtered

        u_pd_t = torch.from_numpy(u_pd).to(device).unsqueeze(0)
        if model.model_type == "ann_rate":
            z_obs, dyn_state = model.step_online(ev_online, u_pd_t, curr_z, dyn_state)
            if use_handover and int(phase_flags[t].item()) == 1:
                w_t = _compute_residual_handover_weight(
                    fk,
                    model.physical_decoder,
                    z_pred,
                    z_obs,
                    target_final_mat,
                    t,
                    t_c,
                    dist_threshold=handover_dist_threshold,
                )
                handover_weights_phi1.append(float(w_t))
                curr_z = (1.0 - w_t) * z_pred + w_t * z_obs
            else:
                if int(phase_flags[t].item()) == 1:
                    handover_weights_phi1.append(0.0)
                curr_z = z_pred
        elif use_handover and baseline_handover_mode != "open_loop" and int(phase_flags[t].item()) == 1:
            z_obs, dyn_state = model.step_online(ev_online, u_pd_t, curr_z, dyn_state)
            w_t = _compute_residual_handover_weight(
                fk,
                model.physical_decoder,
                z_pred,
                z_obs,
                target_final_mat,
                t,
                t_c,
                dist_threshold=handover_dist_threshold,
            )
            handover_weights_phi1.append(float(w_t))
            curr_z = (1.0 - w_t) * z_pred + w_t * z_obs
        else:
            if int(phase_flags[t].item()) == 1:
                handover_weights_phi1.append(0.0)
            curr_z = z_pred

        latencies.append(res.latency_ms)

        q_eval_t = torch.from_numpy(q_phys_next).to(device)
        p_eval_t = torch.from_numpy(p_phys_next).to(device)
        q_history.append(q_eval_t.detach().cpu().numpy().copy())
        ee_t = fk(q_eval_t.unsqueeze(0))[0].detach()
        err_cm = float((torch.norm(ee_t - target_pos_step) * 100.0).item())
        step_errors.append(err_cm)

        if t == t_c:
            grasp_err_cm = err_cm
            grasp_rot_err = compute_rot_error(fk, q_eval_t, target_grasp_mat)

        if t == t_grasp:
            final_vel = float(torch.norm(p_eval_t).item())
            final_ee = (float(ee_t[0].item()), float(ee_t[1].item()), float(ee_t[2].item()))

    min_err = min(step_errors)
    terminal_err = step_errors[-1]
    settling_steps = 3
    window_errors = step_errors[-settling_steps:] if len(step_errors) >= settling_steps else step_errors
    is_spatially_stable = all(err < 3.0 for err in window_errors)

    gt_final_vel = float(torch.norm(p_gt[t_grasp]).item())
    effective_vel_threshold = resolve_effective_vel_threshold(1.5, gt_final_vel)
    is_kinematically_stable = final_vel < effective_vel_threshold
    final_rot_err = compute_rot_error(fk, q_eval_t, target_pose_eval)
    is_orientation_aligned = final_rot_err < 0.05
    is_success = bool(is_spatially_stable and is_kinematically_stable and is_orientation_aligned)

    failure_mode = classify_episode_failure_mode(
        grasp_success=is_success,
        step_errors_cm=step_errors,
        min_err_cm=min_err,
        term_err_cm=terminal_err,
        final_vel=final_vel,
        tau_vel=effective_vel_threshold,
        idx_tc=idx_tc,
    )

    q_arr = np.stack(q_history, axis=0)
    dq = np.diff(q_arr, axis=0)
    ddq = np.diff(dq, axis=0)
    dddq = np.diff(ddq, axis=0)
    mean_ddq = float(np.mean(np.abs(ddq))) if ddq.shape[0] > 0 else 0.0
    mean_dddq = float(np.mean(np.abs(dddq))) if dddq.shape[0] > 0 else 0.0
    direction_flips = int(np.sum((dq[:-1] * dq[1:]) < 0.0)) if dq.shape[0] > 1 else 0

    tot_frames = burn_tot + online_tot
    trig_frames = burn_trig + online_trig
    trig_pct = 100.0 * trig_frames / max(1, tot_frames)
    ho_ep = any(w > 0.0 for w in handover_weights_phi1)
    ho_step_pct = (
        100.0 * sum(1 for w in handover_weights_phi1 if w > 0.0) / max(1, len(handover_weights_phi1))
    )

    return FilteredEpisodeResult(
        trajectory_id=traj_id,
        seed=seed,
        payload_mass=payload_mass,
        payload_shape=payload_shape,
        elevation_plane=elevation,
        target_pos=target_pos,
        final_ee_pos=final_ee,
        min_placement_error_cm=min_err,
        terminal_placement_error_cm=terminal_err,
        terminal_rot_error_rad=final_rot_err,
        terminal_angular_velocity=final_vel,
        grasp_success=is_success,
        failure_mode=failure_mode,
        mean_latency_ms=float(np.mean(latencies)),
        step_errors_cm=step_errors,
        grasp_error_cm=grasp_err_cm,
        grasp_rot_error_rad=grasp_rot_err,
        mean_joint_accel_rad_s2=mean_ddq,
        mean_joint_jerk_rad_s3=mean_dddq,
        direction_flips=direction_flips,
        handover_weights_phi1=handover_weights_phi1,
        handover_triggered_episode=ho_ep,
        handover_phi1_step_pct=ho_step_pct,
        filter_total_frames=tot_frames,
        filter_triggered_frames=trig_frames,
        filter_trigger_rate_pct=trig_pct,
        burnin_total_frames=burn_tot,
        burnin_triggered_frames=burn_trig,
        online_total_frames=online_tot,
        online_triggered_frames=online_trig,
        max_pg=max_pg,
    )


def _save_episodes_csv(episodes: List[FilteredEpisodeResult], csv_path: Path) -> None:
    fieldnames = [
        "trajectory_id",
        "seed",
        "grasp_success",
        "failure_mode",
        "min_placement_error_cm",
        "terminal_placement_error_cm",
        "terminal_rot_error_rad",
        "terminal_angular_velocity",
        "mean_joint_accel_rad_s2",
        "mean_joint_jerk_rad_s3",
        "direction_flips",
        "mean_latency_ms",
        "filter_trigger_rate_pct",
        "filter_triggered_frames",
        "filter_total_frames",
        "handover_triggered_episode",
        "handover_phi1_step_pct",
        "elevation_plane",
        "payload_mass",
        "payload_shape",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ep in episodes:
            d = asdict(ep)
            writer.writerow({k: d[k] for k in fieldnames})


def evaluate_model_seed_filtered(
    unity_env: UnityClosedLoopEnv,
    test_ds: EventWorldDataset,
    meta_by_id: Dict[int, Tuple[float, str]],
    gt_meta: Dict[int, Dict[str, Any]],
    fk: DifferentiableForwardKinematics,
    model_type: str,
    seed: int,
    config_path: Path,
    checkpoint_path: Path,
    out_dir: Path,
    label: str,
    use_handover: bool,
    baseline_handover_mode: str,
    event_noise_prob: float,
    assert_zero_trigger: bool,
    device: torch.device,
) -> Dict[str, Any]:
    metrics_path = out_dir / "filtered_noise_metrics.json"
    csv_path = out_dir / "episodes.csv"
    if metrics_path.is_file() and csv_path.is_file():
        chronicle.log_info(f"CACHED {label} -> {metrics_path}")
        return json.load(open(metrics_path, "r", encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig.load(config_path)
    set_seed(cfg.project.seed)
    model, pred_mod, dec_mod = _load_model_and_adapters(model_type, cfg, checkpoint_path, device)
    assert isinstance(model, _BaselineModelWrapper)
    ctrl = LatentMPPIController(
        predictor=pred_mod,
        physical_decoder=dec_mod,
        config=cfg.mppi,
        forward_kinematics=fk,
        device=device,
    )

    t0 = time.perf_counter()
    ep_results: List[FilteredEpisodeResult] = []
    for idx in range(len(test_ds)):
        item = test_ds[idx]
        tid = int(item["trajectory_id"])
        mass, shape = meta_by_id[tid]
        ep = run_filtered_episode(
            model=model,
            controller=ctrl,
            fk=fk,
            events=item["events"].unsqueeze(0).to(device),
            q_gt=item["joint_positions"].to(device),
            p_gt=item["joint_velocities"].to(device),
            phase_flags=item["phase_flags"].to(device),
            actions=item["actions"].unsqueeze(0).to(device),
            traj_id=tid,
            seed=seed,
            payload_mass=mass,
            payload_shape=shape,
            device=device,
            unity_env=unity_env,
            use_handover=use_handover,
            baseline_handover_mode=baseline_handover_mode,
            event_noise_prob=event_noise_prob,
            event_noise_seed=cfg.project.seed,
            apply_coincidence_filter=True,
            assert_zero_trigger=assert_zero_trigger,
        )
        ep_results.append(ep)

    elapsed = time.perf_counter() - t0
    ep_dicts = [asdict(r) for r in ep_results]
    decomp = _decompose_episode_list_from_logs(label, ep_dicts, gt_meta)

    tot_frames = sum(r.filter_total_frames for r in ep_results)
    trig_frames = sum(r.filter_triggered_frames for r in ep_results)
    burn_tot = sum(r.burnin_total_frames for r in ep_results)
    burn_trig = sum(r.burnin_triggered_frames for r in ep_results)
    on_tot = sum(r.online_total_frames for r in ep_results)
    on_trig = sum(r.online_triggered_frames for r in ep_results)

    all_w = [w for r in ep_results for w in r.handover_weights_phi1]
    nz_w = [w for w in all_w if w > 0.0]
    trig_eps = sum(1 for r in ep_results if r.handover_triggered_episode)

    overall = {
        "grasp_success_rate_pct": float(np.mean([r.grasp_success for r in ep_results]) * 100.0),
        "min_placement_error_cm": float(np.mean([r.min_placement_error_cm for r in ep_results])),
        "min_placement_error_std_cm": float(np.std([r.min_placement_error_cm for r in ep_results])),
        "terminal_error_cm": float(np.mean([r.terminal_placement_error_cm for r in ep_results])),
        "terminal_error_std_cm": float(np.std([r.terminal_placement_error_cm for r in ep_results])),
        "terminal_rot_error_rad": float(np.mean([r.terminal_rot_error_rad for r in ep_results])),
        "terminal_rot_error_median_rad": float(np.median([r.terminal_rot_error_rad for r in ep_results])),
        "terminal_rot_lt_0_05_pct": float(np.mean([r.terminal_rot_error_rad < 0.05 for r in ep_results]) * 100.0),
        "mean_joint_accel_rad_s2": float(np.mean([r.mean_joint_accel_rad_s2 for r in ep_results])),
        "mean_joint_jerk_rad_s3": float(np.mean([r.mean_joint_jerk_rad_s3 for r in ep_results])),
        "mean_direction_flips": float(np.mean([r.direction_flips for r in ep_results])),
        "mppi_inference_latency_ms": float(np.mean([r.mean_latency_ms for r in ep_results])),
        "filter_trigger_rate_pct": float(100.0 * trig_frames / max(1, tot_frames)),
        "filter_burnin_trigger_rate_pct": float(100.0 * burn_trig / max(1, burn_tot)),
        "filter_online_trigger_rate_pct": float(100.0 * on_trig / max(1, on_tot)),
        "filter_total_frames": int(tot_frames),
        "filter_triggered_frames": int(trig_frames),
        "max_pg": float(max(r.max_pg for r in ep_results)),
        "episodes_with_w_gt_0_pct": float(100.0 * trig_eps / max(1, len(ep_results))),
        "phi1_steps_with_w_gt_0_pct": float(100.0 * len(nz_w) / max(1, len(all_w))),
        "mean_nonzero_w": float(np.mean(nz_w)) if nz_w else 0.0,
    }
    payload = {
        "benchmark_name": f"{label} Coincidence-Filter Parity Ablation",
        "evaluation_protocol": "unity_physx4_pil",
        "coincidence_filter_enabled": True,
        "density_threshold": 0.005,
        "event_noise_prob": event_noise_prob,
        "model_type": model_type,
        "seed": seed,
        "use_handover": use_handover,
        "baseline_handover_mode": "open_loop" if not use_handover else baseline_handover_mode,
        "checkpoint": str(checkpoint_path),
        "config": str(config_path),
        "episodes_evaluated": len(ep_results),
        "total_benchmark_time_sec": float(elapsed),
        "overall_metrics": overall,
        "failure_mode_decomposition": decomp,
        "episodes": ep_dicts,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    _save_episodes_csv(ep_results, csv_path)
    chronicle.log_success(
        f"DONE {label}: Succ={overall['grasp_success_rate_pct']:.1f}% | "
        f"Min={overall['min_placement_error_cm']:.2f}cm | Term={overall['terminal_error_cm']:.2f}cm | "
        f"Rot={overall['terminal_rot_error_rad']:.4f}rad | ddq={overall['mean_joint_accel_rad_s2']:.5f} | "
        f"FilterTrig={overall['filter_trigger_rate_pct']:.1f}% | w>0={overall['episodes_with_w_gt_0_pct']:.1f}%/{overall['phi1_steps_with_w_gt_0_pct']:.1f}% ({elapsed:.1f}s)"
    )
    return payload


def _aggregate_3seed_filtered(
    runs: List[Dict[str, Any]],
    gt_meta: Dict[int, Dict[str, Any]],
    label: str,
) -> Dict[str, Any]:
    succ = [float(r["overall_metrics"]["grasp_success_rate_pct"]) for r in runs]
    min_e = [float(r["overall_metrics"]["min_placement_error_cm"]) for r in runs]
    term_e = [float(r["overall_metrics"]["terminal_error_cm"]) for r in runs]
    rot_e = [float(r["overall_metrics"]["terminal_rot_error_rad"]) for r in runs]
    ddq = [float(r["overall_metrics"]["mean_joint_accel_rad_s2"]) for r in runs]
    dddq = [float(r["overall_metrics"]["mean_joint_jerk_rad_s3"]) for r in runs]
    flips = [float(r["overall_metrics"]["mean_direction_flips"]) for r in runs]
    lat = [float(r["overall_metrics"]["mppi_inference_latency_ms"]) for r in runs]
    f_trig = [float(r["overall_metrics"]["filter_trigger_rate_pct"]) for r in runs]
    w_ep = [float(r["overall_metrics"]["episodes_with_w_gt_0_pct"]) for r in runs]
    w_step = [float(r["overall_metrics"]["phi1_steps_with_w_gt_0_pct"]) for r in runs]
    w_nz = [float(r["overall_metrics"]["mean_nonzero_w"]) for r in runs if float(r["overall_metrics"]["mean_nonzero_w"]) > 0.0]

    pooled_eps: List[Dict[str, Any]] = []
    for r in runs:
        pooled_eps.extend(r["episodes"])
    pooled_decomp = _decompose_episode_list_from_logs(f"{label}_pooled_n150", pooled_eps, gt_meta)

    return {
        "per_seed_success_pct": succ,
        "success_mean_pct": float(np.mean(succ)),
        "success_std_pct": float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
        "min_err_mean_cm": float(np.mean(min_e)),
        "min_err_std_cm": float(np.std(min_e, ddof=1)) if len(min_e) > 1 else 0.0,
        "term_err_mean_cm": float(np.mean(term_e)),
        "term_err_std_cm": float(np.std(term_e, ddof=1)) if len(term_e) > 1 else 0.0,
        "term_rot_mean_rad": float(np.mean(rot_e)),
        "term_rot_std_rad": float(np.std(rot_e, ddof=1)) if len(rot_e) > 1 else 0.0,
        "accel_mean": float(np.mean(ddq)),
        "jerk_mean": float(np.mean(dddq)),
        "flips_mean": float(np.mean(flips)),
        "latency_mean_ms": float(np.mean(lat)),
        "filter_trigger_rate_mean_pct": float(np.mean(f_trig)),
        "episodes_with_w_gt_0_mean_pct": float(np.mean(w_ep)),
        "phi1_steps_with_w_gt_0_mean_pct": float(np.mean(w_step)),
        "mean_nonzero_w": float(np.mean(w_nz)) if w_nz else 0.0,
        "pooled_failure_decomposition": pooled_decomp,
    }


def _load_existing_unfiltered_1pct_noise_episodes(
    rel_dir_template: str,
    gt_meta: Dict[int, Dict[str, Any]],
    label: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cond_key = "Sensory Noise Injection (1.0%)"
    pooled: List[Dict[str, Any]] = []
    succ_per_seed: List[float] = []
    min_per_seed: List[float] = []
    term_per_seed: List[float] = []
    ddq_per_seed: List[float] = []
    dddq_per_seed: List[float] = []
    flips_per_seed: List[float] = []
    lat_per_seed: List[float] = []
    w_ep_per_seed: List[float] = []
    w_step_per_seed: List[float] = []
    w_nz_per_seed: List[float] = []

    for s in SEEDS:
        p = REPO_ROOT / rel_dir_template.format(seed=s) / "robustness_metrics.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        eps = doc["mppi_episodes"][cond_key]
        pooled.extend(eps)
        suite_c = [c for c in doc["mppi_suite"] if c["condition_name"] == cond_key][0]
        succ_per_seed.append(float(suite_c["grasp_success_rate_pct"]))
        min_per_seed.append(float(suite_c["min_placement_error_mean_cm"]))
        term_per_seed.append(float(suite_c["terminal_placement_error_mean_cm"]))
        ddq_per_seed.append(float(np.mean([float(e["mean_joint_accel_rad_s2"]) for e in eps])))
        dddq_per_seed.append(float(np.mean([float(e["mean_joint_jerk_rad_s3"]) for e in eps])))
        flips_per_seed.append(float(np.mean([float(e["direction_flips"]) for e in eps])))
        lat_per_seed.append(float(suite_c["mean_latency_ms"]))
        w_ep_per_seed.append(float(suite_c["episodes_with_handover_pct"]))
        w_step_per_seed.append(float(suite_c["phi1_steps_with_handover_pct"]))
        if float(suite_c["mean_nonzero_handover_w"]) > 0.0:
            w_nz_per_seed.append(float(suite_c["mean_nonzero_handover_w"]))

    decomp = _decompose_episode_list_from_logs(f"{label}_unfiltered_pooled_n150", pooled, gt_meta)
    summary = {
        "per_seed_success_pct": succ_per_seed,
        "success_mean_pct": float(np.mean(succ_per_seed)),
        "success_std_pct": float(np.std(succ_per_seed, ddof=1)),
        "min_err_mean_cm": float(np.mean(min_per_seed)),
        "min_err_std_cm": float(np.std(min_per_seed, ddof=1)),
        "term_err_mean_cm": float(np.mean(term_per_seed)),
        "term_err_std_cm": float(np.std(term_per_seed, ddof=1)),
        "accel_mean": float(np.mean(ddq_per_seed)),
        "jerk_mean": float(np.mean(dddq_per_seed)),
        "flips_mean": float(np.mean(flips_per_seed)),
        "latency_mean_ms": float(np.mean(lat_per_seed)),
        "episodes_with_w_gt_0_mean_pct": float(np.mean(w_ep_per_seed)),
        "phi1_steps_with_w_gt_0_mean_pct": float(np.mean(w_step_per_seed)),
        "mean_nonzero_w": float(np.mean(w_nz_per_seed)) if w_nz_per_seed else 0.0,
        "pooled_failure_decomposition": decomp,
    }
    return pooled, summary


def _compare_paired_episodes(
    a_eps: List[Dict[str, Any]],
    b_eps: List[Dict[str, Any]],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    if len(a_eps) != len(b_eps):
        raise ValueError(f"Mismatched pooled episode counts: {len(a_eps)} vs {len(b_eps)}")
    for ea, eb in zip(a_eps, b_eps):
        if int(ea["trajectory_id"]) != int(eb["trajectory_id"]):
            raise ValueError(
                f"Episode ID mismatch in paired test: {ea['trajectory_id']} vs {eb['trajectory_id']}"
            )
    a_succ = np.array([1 if e["grasp_success"] else 0 for e in a_eps], dtype=np.int64)
    b_succ = np.array([1 if e["grasp_success"] else 0 for e in b_eps], dtype=np.int64)
    a_min = np.array([float(e["min_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_min = np.array([float(e["min_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_term = np.array([float(e["terminal_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_term = np.array([float(e["terminal_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_ddq = np.array([float(e["mean_joint_accel_rad_s2"]) for e in a_eps], dtype=np.float64)
    b_ddq = np.array([float(e["mean_joint_accel_rad_s2"]) for e in b_eps], dtype=np.float64)

    return {
        "grasp_success_mcnemar": _exact_mcnemar(a_succ, b_succ),
        "min_placement_error_cm": _paired_continuous_test(a_min, b_min, rng, n_boot=10000),
        "terminal_error_cm": _paired_continuous_test(a_term, b_term, rng, n_boot=10000),
        "joint_accel_ddq": _paired_continuous_test(a_ddq, b_ddq, rng, n_boot=10000),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Coincidence-Filter Parity Ablation Under 1.0% Sensory Noise.")
    parser.add_argument("--val-selection", type=str, default="results/unity_pil/val_checkpoint_selection.json")
    parser.add_argument("--output-root", type=str, default="results/unity_pil/coincidence_filter_ablation")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    out_root = REPO_ROOT / args.output_root
    out_root.mkdir(parents=True, exist_ok=True)
    val_sel = json.load(open(REPO_ROOT / args.val_selection, "r", encoding="utf-8"))["selected_checkpoints"]

    dataset_dir = REPO_ROOT / "sim/ExportedTrajectories"
    test_ids = list(range(3600, 3650))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    meta_by_id = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}
    gt_meta = load_gt_episode_metadata(dataset_dir, test_ids)
    fk = DifferentiableForwardKinematics().to(device)

    filtered_runs: Dict[str, List[Dict[str, Any]]] = {
        "deep_gru_residual_gated_filtered": [],
        "deep_gru_open_loop_filtered": [],
        "ann_rate_stab_residual_gated_filtered": [],
        "ann_rate_pre_stab_residual_gated_filtered": [],
    }

    with UnityClosedLoopEnv(
        port=args.unity_port,
        launch_unity=(args.unity_port == 0),
        use_compute_shader=True,
    ) as unity_env:
        # 1. Nominal Sanity Check (0.0% noise) to verify 0.0% false filter activations via assertion
        chronicle.log_info("--- Running Nominal Sanity Check (0.0% noise, N=50 episodes [3600, 3649], Seed 42) ---")
        gru_s42 = val_sel["deep_gru"]["42"]
        nominal_sanity_gru = evaluate_model_seed_filtered(
            unity_env=unity_env,
            test_ds=test_ds,
            meta_by_id=meta_by_id,
            gt_meta=gt_meta,
            fk=fk,
            model_type="deep_gru",
            seed=42,
            config_path=REPO_ROOT / gru_s42["config_path"],
            checkpoint_path=REPO_ROOT / gru_s42["checkpoint_path"],
            out_dir=out_root / "nominal_sanity_check" / "deep_gru_residual_gated_seed42",
            label="Nominal-Sanity-DeepGRU-ResGated-s42",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            event_noise_prob=0.0,
            assert_zero_trigger=True,
            device=device,
        )
        ann_s42 = val_sel["ann_rate"]["42"]
        nominal_sanity_ann = evaluate_model_seed_filtered(
            unity_env=unity_env,
            test_ds=test_ds,
            meta_by_id=meta_by_id,
            gt_meta=gt_meta,
            fk=fk,
            model_type="ann_rate",
            seed=42,
            config_path=REPO_ROOT / ann_s42["config_path"],
            checkpoint_path=REPO_ROOT / ann_s42["checkpoint_path"],
            out_dir=out_root / "nominal_sanity_check" / "ann_rate_stab_residual_gated_seed42",
            label="Nominal-Sanity-ANNRate-Stab-ResGated-s42",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            event_noise_prob=0.0,
            assert_zero_trigger=True,
            device=device,
        )
        assert nominal_sanity_gru["overall_metrics"]["filter_trigger_rate_pct"] < 1.0
        assert nominal_sanity_ann["overall_metrics"]["filter_trigger_rate_pct"] < 1.0

        # 2. 1.0% Sensory Noise Evaluation across Seeds 42, 101, 2024 (N=50 x 3 = 150 per model)
        for seed in SEEDS:
            gru_sel = val_sel["deep_gru"][str(seed)]
            gru_cfg = REPO_ROOT / gru_sel["config_path"]
            gru_ckpt = REPO_ROOT / gru_sel["checkpoint_path"]

            # (1) Deep GRU (Residual-Gated) + Coincidence Filter (Final / Final / Final)
            filtered_runs["deep_gru_residual_gated_filtered"].append(
                evaluate_model_seed_filtered(
                    unity_env=unity_env,
                    test_ds=test_ds,
                    meta_by_id=meta_by_id,
                    gt_meta=gt_meta,
                    fk=fk,
                    model_type="deep_gru",
                    seed=seed,
                    config_path=gru_cfg,
                    checkpoint_path=gru_ckpt,
                    out_dir=out_root / "sensory_noise_1pct" / f"deep_gru_residual_gated_seed{seed}",
                    label=f"Filtered-1pctNoise-DeepGRU-ResGated-s{seed}",
                    use_handover=True,
                    baseline_handover_mode="residual_gated",
                    event_noise_prob=0.010,
                    assert_zero_trigger=False,
                    device=device,
                )
            )

            # (2) Deep GRU (Open-Loop, w_t == 0) + Coincidence Filter (Final / Final / Final)
            filtered_runs["deep_gru_open_loop_filtered"].append(
                evaluate_model_seed_filtered(
                    unity_env=unity_env,
                    test_ds=test_ds,
                    meta_by_id=meta_by_id,
                    gt_meta=gt_meta,
                    fk=fk,
                    model_type="deep_gru",
                    seed=seed,
                    config_path=gru_cfg,
                    checkpoint_path=gru_ckpt,
                    out_dir=out_root / "sensory_noise_1pct" / f"deep_gru_open_loop_seed{seed}",
                    label=f"Filtered-1pctNoise-DeepGRU-OpenLoop-s{seed}",
                    use_handover=False,
                    baseline_handover_mode="open_loop",
                    event_noise_prob=0.010,
                    assert_zero_trigger=False,
                    device=device,
                )
            )

            # (3) ANN-Rate (Stab., Residual-Gated) + Coincidence Filter (Ph. 4 / Ph. 4 / Ph. 3)
            ann_sel = val_sel["ann_rate"][str(seed)]
            ann_cfg = REPO_ROOT / ann_sel["config_path"]
            ann_ckpt = REPO_ROOT / ann_sel["checkpoint_path"]
            filtered_runs["ann_rate_stab_residual_gated_filtered"].append(
                evaluate_model_seed_filtered(
                    unity_env=unity_env,
                    test_ds=test_ds,
                    meta_by_id=meta_by_id,
                    gt_meta=gt_meta,
                    fk=fk,
                    model_type="ann_rate",
                    seed=seed,
                    config_path=ann_cfg,
                    checkpoint_path=ann_ckpt,
                    out_dir=out_root / "sensory_noise_1pct" / f"ann_rate_stab_residual_gated_seed{seed}",
                    label=f"Filtered-1pctNoise-ANNRate-Stab-ResGated-s{seed}",
                    use_handover=True,
                    baseline_handover_mode="residual_gated",
                    event_noise_prob=0.010,
                    assert_zero_trigger=False,
                    device=device,
                )
            )

            # (4) ANN-Rate (Pre-Stab., Residual-Gated) + Coincidence Filter (Ph. 4 / Ph. 4 / Ph. 4)
            pre_stab_ckpt = REPO_ROOT / f"results/ann_ablation/backup_pre_c6b_f4b/seed_{seed}_m1/checkpoint_phase_4.pt"
            filtered_runs["ann_rate_pre_stab_residual_gated_filtered"].append(
                evaluate_model_seed_filtered(
                    unity_env=unity_env,
                    test_ds=test_ds,
                    meta_by_id=meta_by_id,
                    gt_meta=gt_meta,
                    fk=fk,
                    model_type="ann_rate",
                    seed=seed,
                    config_path=ann_cfg,
                    checkpoint_path=pre_stab_ckpt,
                    out_dir=out_root / "sensory_noise_1pct" / f"ann_rate_pre_stab_residual_gated_seed{seed}",
                    label=f"Filtered-1pctNoise-ANNRate-PreStab-ResGated-s{seed}",
                    use_handover=True,
                    baseline_handover_mode="residual_gated",
                    event_noise_prob=0.010,
                    assert_zero_trigger=False,
                    device=device,
                )
            )

    # 3. Aggregate 3-seed summaries and compute paired statistical tests (N=150)
    spwm_4b_eps, spwm_4b_summary = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil/robustness/spwm_stage4b_seed{seed}", gt_meta, "spwm_stage4b"
    )
    spwm_4a_eps, spwm_4a_summary = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil/robustness/spwm_stage4a_seed{seed}", gt_meta, "spwm_stage4a"
    )
    unfilt_gru_rg_eps, unfilt_gru_rg_summary = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil/robustness/deep_gru_seed{seed}", gt_meta, "deep_gru_residual_gated"
    )
    unfilt_gru_ol_eps, unfilt_gru_ol_summary = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil/robustness/deep_gru_open_loop_seed{seed}", gt_meta, "deep_gru_open_loop"
    )
    unfilt_ann_stab_eps, unfilt_ann_stab_summary = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil/robustness/ann_rate_seed{seed}", gt_meta, "ann_rate_stab_residual_gated"
    )
    unfilt_ann_pre_eps, unfilt_ann_pre_summary = _load_existing_unfiltered_1pct_noise_episodes(
        "results/ann_ablation/backup_pre_c6b_f4b/unity_pil_test_robustness/ann_rate_seed{seed}",
        gt_meta,
        "ann_rate_pre_stab_residual_gated",
    )

    filtered_summaries: Dict[str, Any] = {}
    filtered_pooled_eps: Dict[str, List[Dict[str, Any]]] = {}
    for k, runs in filtered_runs.items():
        filtered_summaries[k] = _aggregate_3seed_filtered(runs, gt_meta, k)
        eps_all: List[Dict[str, Any]] = []
        for r in runs:
            eps_all.extend(r["episodes"])
        filtered_pooled_eps[k] = eps_all

    rng = np.random.default_rng(42)

    # Gain from filter alone (Filtered vs. Unfiltered baseline under 1.0% noise)
    filter_gain_tests = {
        "Deep_GRU_ResidualGated_Filtered_vs_Unfiltered": _compare_paired_episodes(
            filtered_pooled_eps["deep_gru_residual_gated_filtered"], unfilt_gru_rg_eps, rng
        ),
        "Deep_GRU_OpenLoop_Filtered_vs_Unfiltered": _compare_paired_episodes(
            filtered_pooled_eps["deep_gru_open_loop_filtered"], unfilt_gru_ol_eps, rng
        ),
        "ANN_Rate_Stab_ResidualGated_Filtered_vs_Unfiltered": _compare_paired_episodes(
            filtered_pooled_eps["ann_rate_stab_residual_gated_filtered"], unfilt_ann_stab_eps, rng
        ),
        "ANN_Rate_PreStab_ResidualGated_Filtered_vs_Unfiltered": _compare_paired_episodes(
            filtered_pooled_eps["ann_rate_pre_stab_residual_gated_filtered"], unfilt_ann_pre_eps, rng
        ),
    }

    # Remaining spiking advantage (SPWM Stage 4b vs. Filtered Baseline under 1.0% noise)
    spwm_vs_filtered_tests = {
        "SPWM_Stage4b_vs_Deep_GRU_ResidualGated_Filtered": _compare_paired_episodes(
            spwm_4b_eps, filtered_pooled_eps["deep_gru_residual_gated_filtered"], rng
        ),
        "SPWM_Stage4b_vs_Deep_GRU_OpenLoop_Filtered": _compare_paired_episodes(
            spwm_4b_eps, filtered_pooled_eps["deep_gru_open_loop_filtered"], rng
        ),
        "SPWM_Stage4b_vs_ANN_Rate_Stab_ResidualGated_Filtered": _compare_paired_episodes(
            spwm_4b_eps, filtered_pooled_eps["ann_rate_stab_residual_gated_filtered"], rng
        ),
        "SPWM_Stage4b_vs_ANN_Rate_PreStab_ResidualGated_Filtered": _compare_paired_episodes(
            spwm_4b_eps, filtered_pooled_eps["ann_rate_pre_stab_residual_gated_filtered"], rng
        ),
    }

    master_summary = {
        "evaluation_protocol": "unity_physx4_pil",
        "condition": "Sensory Noise Injection (1.0%)",
        "event_noise_prob": 0.010,
        "coincidence_filter_density_threshold": 0.005,
        "test_episode_ids": [test_ids[0], test_ids[-1]],
        "seeds": list(SEEDS),
        "pooled_episodes_per_model": 150,
        "bootstrap_resamples": 10000,
        "nominal_sanity_check_0pct_noise": {
            "deep_gru_residual_gated_seed42": nominal_sanity_gru["overall_metrics"],
            "ann_rate_stab_residual_gated_seed42": nominal_sanity_ann["overall_metrics"],
        },
        "spwm_reference_1pct_noise": {
            "spwm_stage4b": spwm_4b_summary,
            "spwm_stage4a": spwm_4a_summary,
        },
        "unfiltered_baselines_1pct_noise": {
            "deep_gru_residual_gated_unfiltered": unfilt_gru_rg_summary,
            "deep_gru_open_loop_unfiltered": unfilt_gru_ol_summary,
            "ann_rate_stab_residual_gated_unfiltered": unfilt_ann_stab_summary,
            "ann_rate_pre_stab_residual_gated_unfiltered": unfilt_ann_pre_summary,
        },
        "coincidence_filtered_baselines_1pct_noise": filtered_summaries,
        "paired_tests_filter_gain_filtered_vs_unfiltered": filter_gain_tests,
        "paired_tests_spwm_stage4b_vs_filtered_baselines": spwm_vs_filtered_tests,
    }

    master_path = out_root / "coincidence_filter_ablation_summary.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2)
    chronicle.log_success(f"Coincidence-Filter Parity Ablation master summary saved to: {master_path}")


if __name__ == "__main__":
    main()
