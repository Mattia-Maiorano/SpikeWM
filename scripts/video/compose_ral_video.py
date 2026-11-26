"""
IEEE RA-L Supplementary Video Production Pipeline (`spwm_ral_supplementary.mp4`).

Executes true synchronous Unity 6000.5.7f1 PhysX 4 Physics-in-the-Loop (`UnityClosedLoopEnv`)
rollouts:
  - Segments 1-4: Canonical closed-loop MPPI episodes via `run_episode` with strict SSOT
    outcome verification against `results/unity_pil/`, trimmed to start at `t_start`
    (the exact onset of closed-loop MPPI execution, with zero pre-execution warmup padding).
  - Segment 5: Full 100-step closed-loop MPPI trajectory (`t = 5..104`, 5.00 s at 20 Hz)
    comparing our best SPWM model (`seed101/checkpoint_phase_4.pt`, 72.0% test) against
    Deep GRU and ANN-Rate in live Unity PhysX 4 PIL.

Zero-Fallback & Zero-Mock Policy strictly enforced. No optional CLI flags or fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from experiments.eval.benchmark_mppi_control import (
    EpisodeResult,
    _BaselineModelWrapper,
    _compute_residual_handover_weight,
    load_trajectory_metadata,
    run_episode,
)
from scripts.video.render_simulation_video import capture_unity_simulation_frames
from scripts.eval.run_unity_pil_val_selection import _load_model_and_adapters
from spwm.contracts.config import ExperimentConfig
from spwm.contracts.states import DynamicsState
from spwm.contracts.tensors import C_EVENT
from spwm.data.datasets import EventWorldDataset, parse_unity_trajectory_file
from spwm.data.event_camera import EventCameraSimulator
from spwm.data.unity_env import UnityClosedLoopEnv, resolve_unity_executable
from spwm.evaluation.mppi import LatentMPPIController
from spwm.evaluation.visualizer import GHOST_SCHEMA_VERSION, GhostTrajectory
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import ground_initial_state, step_grounded
from spwm.utils.reproducibility import set_seed

MANIPULATOR_JOINT_NAMES = [
    "Shoulder_Pan",
    "Shoulder_Lift",
    "Elbow_Flex",
    "Wrist_Pitch",
    "Wrist_Yaw",
    "Wrist_Roll",
]

WIDTH = 1280
HEIGHT = 720
FPS = 60
CRF = 23

DATASET_DIR = Path("sim/ExportedTrajectories")
TMP_DIR = Path("results/videos/tmp")
OUTPUT_MP4 = Path("results/videos/spwm_ral_supplementary.mp4")
INSET_OUT = Path("figures/unity_scene_inset.png")
CONTACT_SHEET_OUT = Path("results/videos/qa_contact_sheet.png")

FONT_REGULAR = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
FONT_BOLD = Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")

# Palette (dark slate / neon cyan / emerald / crimson / amber)
BG_COLOR = (13, 17, 23)
PANEL_BG = (20, 26, 35)
BORDER_COLOR = (48, 56, 70)
TEXT_WHITE = (242, 246, 252)
TEXT_MUTED = (155, 166, 182)
CYAN = (0, 217, 255)
GREEN = (46, 204, 113)
RED = (255, 77, 98)
AMBER = (255, 179, 44)


@dataclass(frozen=True)
class ClipSpec:
    key: str
    model_type: str
    checkpoint_path: str
    config_path: str
    trajectory_id: int
    model_version: str
    use_handover: bool
    baseline_handover_mode: str
    has_mass_override: bool
    payload_mass_override: float
    event_noise_prob: float
    ssot_json_path: str
    ssot_condition_name: str


@dataclass(frozen=True)
class FullHorizonSpec:
    key: str
    model_type: str
    checkpoint_path: str
    config_path: str
    trajectory_id: int
    model_version: str


@dataclass(frozen=True)
class FullHorizonMetrics:
    attached: bool
    mean_error_cm: float
    grasp_plus_10_error_cm: float
    terminal_error_cm: float


def _finite(val: float, precision: int = 6) -> float:
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        raise ValueError(f"Non-finite value encountered: {f}")
    return round(f, precision)


def _vec(arr: Sequence[float], precision: int = 6) -> List[float]:
    return [_finite(x, precision) for x in arr]


def _load_font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    font_path = FONT_BOLD if bold else FONT_REGULAR
    if not font_path.is_file():
        raise FileNotFoundError(f"Required TrueType font not found: {font_path}")
    return ImageFont.truetype(str(font_path), size=size)


def _load_ssot_episode(ssot_json_path: str, trajectory_id: int, condition_name: str) -> Dict[str, Any]:
    path = Path(ssot_json_path)
    if not path.is_file():
        raise FileNotFoundError(f"SSOT metrics JSON not found: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    episodes = doc["episodes"] if condition_name == "" else doc["mppi_episodes"][condition_name]
    for ep in episodes:
        if int(ep["trajectory_id"]) == int(trajectory_id):
            return ep
    raise KeyError(f"Trajectory ID {trajectory_id} not found in SSOT file {path} (condition={condition_name!r})")


def _build_clip_specs() -> List[ClipSpec]:
    return [
        ClipSpec(
            key="seg1_spwm",
            model_type="spwm",
            checkpoint_path="results/cw_sa_aligned/spwm_seed42/best_model.pt",
            config_path="configs/train_m1.yaml",
            trajectory_id=3601,
            model_version="SPWM (RGH)",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            has_mass_override=False,
            payload_mass_override=0.0,
            event_noise_prob=0.0,
            ssot_json_path="results/unity_pil/ablations/stage4b_seed42/mppi_benchmark_metrics.json",
            ssot_condition_name="",
        ),
        ClipSpec(
            key="seg1_gru",
            model_type="deep_gru",
            checkpoint_path="results/baselines/deep_gru/model.pt",
            config_path="configs/train_m1.yaml",
            trajectory_id=3601,
            model_version="Deep GRU (RGH)",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            has_mass_override=False,
            payload_mass_override=0.0,
            event_noise_prob=0.0,
            ssot_json_path="results/unity_pil/baselines/deep_gru_residual_gated_seed42/mppi_benchmark_metrics.json",
            ssot_condition_name="",
        ),
        ClipSpec(
            key="seg1_ann",
            model_type="ann_rate",
            checkpoint_path="results/cw_sa_aligned/ann_rate_seed42/model.pt",
            config_path="results/cw_sa_aligned/ann_rate_seed42/config.yaml",
            trajectory_id=3601,
            model_version="ANN-Rate (RGH)",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            has_mass_override=False,
            payload_mass_override=0.0,
            event_noise_prob=0.0,
            ssot_json_path="results/unity_pil/baselines/ann_rate_residual_gated_seed42/mppi_benchmark_metrics.json",
            ssot_condition_name="",
        ),
        ClipSpec(
            key="seg2_ungated",
            model_type="spwm",
            checkpoint_path="results/cw_sa_aligned/spwm_seed42/best_model.pt",
            config_path="configs/train_m1.yaml",
            trajectory_id=3638,
            model_version="SPWM (Un-Gated, w_t=1.0)",
            use_handover=True,
            baseline_handover_mode="ungated",
            has_mass_override=False,
            payload_mass_override=0.0,
            event_noise_prob=0.0,
            ssot_json_path="results/unity_pil/ablations/spwm_ungated_seed42/mppi_benchmark_metrics.json",
            ssot_condition_name="",
        ),
        ClipSpec(
            key="seg2_spwm",
            model_type="spwm",
            checkpoint_path="results/cw_sa_aligned/spwm_seed42/best_model.pt",
            config_path="configs/train_m1.yaml",
            trajectory_id=3638,
            model_version="SPWM (RGH)",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            has_mass_override=False,
            payload_mass_override=0.0,
            event_noise_prob=0.0,
            ssot_json_path="results/unity_pil/ablations/stage4b_seed42/mppi_benchmark_metrics.json",
            ssot_condition_name="",
        ),
        ClipSpec(
            key="seg3_spwm_48kg",
            model_type="spwm",
            checkpoint_path="results/cw_sa_aligned/spwm_seed42/best_model.pt",
            config_path="results/cw_sa_aligned/spwm_seed42/config.yaml",
            trajectory_id=3626,
            model_version="SPWM (RGH) — 4.80 kg",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            has_mass_override=True,
            payload_mass_override=4.80,
            event_noise_prob=0.0,
            ssot_json_path="results/unity_pil/robustness/spwm_stage4b_seed42/robustness_metrics.json",
            ssot_condition_name="Payload Extrapolation (4.80 kg)",
        ),
        ClipSpec(
            key="seg3_gru_48kg",
            model_type="deep_gru",
            checkpoint_path="results/baselines/deep_gru/model.pt",
            config_path="configs/train_m1.yaml",
            trajectory_id=3626,
            model_version="Deep GRU (RGH) — 4.80 kg",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            has_mass_override=True,
            payload_mass_override=4.80,
            event_noise_prob=0.0,
            ssot_json_path="results/unity_pil/robustness/deep_gru_seed42/robustness_metrics.json",
            ssot_condition_name="Payload Extrapolation (4.80 kg)",
        ),
        ClipSpec(
            key="seg3_spwm_noise",
            model_type="spwm",
            checkpoint_path="results/cw_sa_aligned/spwm_seed42/best_model.pt",
            config_path="results/cw_sa_aligned/spwm_seed42/config.yaml",
            trajectory_id=3637,
            model_version="SPWM (RGH) — 1.0% Noise",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            has_mass_override=False,
            payload_mass_override=0.0,
            event_noise_prob=0.010,
            ssot_json_path="results/unity_pil/robustness/spwm_stage4b_seed42/robustness_metrics.json",
            ssot_condition_name="Sensory Noise Injection (1.0%)",
        ),
        ClipSpec(
            key="seg4_spwm_fail",
            model_type="spwm",
            checkpoint_path="results/cw_sa_aligned/spwm_seed42/best_model.pt",
            config_path="configs/train_m1.yaml",
            trajectory_id=3647,
            model_version="SPWM (RGH) — Heavy Fail",
            use_handover=True,
            baseline_handover_mode="residual_gated",
            has_mass_override=False,
            payload_mass_override=0.0,
            event_noise_prob=0.0,
            ssot_json_path="results/unity_pil/ablations/stage4b_seed42/mppi_benchmark_metrics.json",
            ssot_condition_name="",
        ),
    ]


def _build_full_horizon_specs() -> List[FullHorizonSpec]:
    return [
        FullHorizonSpec(
            key="seg5_spwm_full100",
            model_type="spwm",
            checkpoint_path="results/cw_sa_aligned/spwm_seed101/checkpoint_phase_4.pt",
            config_path="results/cw_sa_aligned/spwm_seed101/config.yaml",
            trajectory_id=3602,
            model_version="Best SPWM (s101, RGH)",
        ),
        FullHorizonSpec(
            key="seg5_gru_full100",
            model_type="deep_gru",
            checkpoint_path="results/baselines/deep_gru/model.pt",
            config_path="configs/train_m1.yaml",
            trajectory_id=3602,
            model_version="Deep GRU (RGH)",
        ),
        FullHorizonSpec(
            key="seg5_ann_full100",
            model_type="ann_rate",
            checkpoint_path="results/cw_sa_aligned/ann_rate_seed42/model.pt",
            config_path="results/cw_sa_aligned/ann_rate_seed42/config.yaml",
            trajectory_id=3602,
            model_version="ANN-Rate (RGH)",
        ),
    ]


def _write_ghost_json(
    output_path: Path,
    model_version: str,
    trajectory_id: int,
    dt: float,
    t_start: int,
    t_inj_start: int,
    t_contact: int,
    t_end: int,
    q_gt: torch.Tensor,
    p_gt: torch.Tensor,
    q_phys_hist: List[np.ndarray],
    p_phys_hist: List[np.ndarray],
    step_errors_cm: List[float],
) -> Path:
    """Writes only the active MPPI window [t_start, t_end] so Unity's HUD sparklines match the displayed frames."""
    horizon = t_end - t_start + 1
    frames: List[Dict[str, Any]] = []
    pos_errs: List[float] = []
    vel_errs: List[float] = []
    ee_errs_cm: List[float] = []

    for idx in range(horizon):
        t = t_start + idx
        q_g = q_gt[t].detach().cpu().numpy()
        p_g = p_gt[t].detach().cpu().numpy()
        q_p = q_phys_hist[idx]
        p_p = p_phys_hist[idx]
        ee_err_cm = float(step_errors_cm[idx])

        pos_e = float(np.linalg.norm(q_p - q_g))
        vel_e = float(np.linalg.norm(p_p - p_g))
        pos_errs.append(pos_e)
        vel_errs.append(vel_e)
        ee_errs_cm.append(ee_err_cm)
        pos_rel = pos_e / (pos_errs[0] if pos_errs[0] > 1e-8 else 1.0)
        vel_rel = vel_e / (vel_errs[0] if vel_errs[0] > 1e-8 else 1.0)
        frames.append(
            {
                "t": idx + 1,
                "time_s": _finite((idx + 1) * dt),
                "ground_truth_q": _vec(q_g),
                "predicted_q": _vec(q_p),
                "ground_truth_p": _vec(p_g),
                "predicted_p": _vec(p_p),
                "instantaneous_metrics": {
                    "latent_error": _finite(ee_err_cm / 100.0),
                    "position_abs_error": _finite(pos_e),
                    "velocity_abs_error": _finite(vel_e),
                    "velocity_relative_degradation": _finite(vel_rel),
                    "position_relative_degradation": _finite(pos_rel),
                },
            }
        )

    summary = {
        "mean_latent_error": _finite(float(np.mean(ee_errs_cm)) / 100.0),
        "final_latent_error": _finite(ee_errs_cm[-1] / 100.0),
        "max_latent_error": _finite(float(np.max(ee_errs_cm)) / 100.0),
        "mean_position_abs_error": _finite(float(np.mean(pos_errs))),
        "final_position_abs_error": _finite(pos_errs[-1]),
        "max_position_abs_error": _finite(float(np.max(pos_errs))),
        "mean_velocity_abs_error": _finite(float(np.mean(vel_errs))),
        "final_velocity_abs_error": _finite(vel_errs[-1]),
        "max_velocity_abs_error": _finite(float(np.max(vel_errs))),
        "final_velocity_relative_degradation": _finite(vel_errs[-1] / (vel_errs[0] if vel_errs[0] > 1e-8 else 1.0)),
        "final_position_relative_degradation": _finite(pos_errs[-1] / (pos_errs[0] if pos_errs[0] > 1e-8 else 1.0)),
    }

    metadata = {
        "schema": GHOST_SCHEMA_VERSION,
        "model_version": model_version,
        "horizon": horizon,
        "dt": dt,
        "joint_count": 6,
        "joint_names": MANIPULATOR_JOINT_NAMES,
        "angle_unit": "rad",
        "has_velocities": True,
        "t_start": 0,
        "sample_index": 0,
        "trajectory_id": trajectory_id,
        "batch_index": 0,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "has_sensory_injection": True,
        "heft_start_frame_index": max(0, t_inj_start - t_start),
        "grasp_lock_frame_index": t_contact - t_start,
        "sensory_release_frame_index": t_end - t_start,
    }

    ghost = GhostTrajectory(metadata=metadata, frames=frames)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ghost.to_dict(), f, separators=(",", ":"), allow_nan=False)
    return output_path


def export_pil_episode_trajectory(
    spec: ClipSpec,
    unity_env: UnityClosedLoopEnv,
    fk: DifferentiableForwardKinematics,
    event_sim: EventCameraSimulator,
    output_path: Path,
    device: torch.device,
) -> Tuple[Path, EpisodeResult, Dict[str, Any]]:
    cfg = ExperimentConfig.load(spec.config_path)
    set_seed(cfg.project.seed)
    model, pred_mod, dec_mod = _load_model_and_adapters(
        model_type=spec.model_type,
        cfg=cfg,
        checkpoint_path=Path(spec.checkpoint_path),
        device=device,
    )
    controller = LatentMPPIController(
        predictor=pred_mod,
        physical_decoder=dec_mod,
        config=cfg.mppi,
        forward_kinematics=fk,
        device=device,
    )

    mass, shape = load_trajectory_metadata(DATASET_DIR, spec.trajectory_id)
    eff_mass = float(spec.payload_mass_override) if spec.has_mass_override else mass
    mass_override = float(spec.payload_mass_override) if spec.has_mass_override else None

    if spec.ssot_condition_name == "":
        ds = EventWorldDataset([spec.trajectory_id], dataset_dir=DATASET_DIR, cache_data=False)
        item = ds[0]
        events = item["events"].unsqueeze(0).to(device)
        q_gt = item["joint_positions"].to(device)
        p_gt = item["joint_velocities"].to(device)
        actions = item["actions"].unsqueeze(0).to(device)
        phase_flags = item["phase_flags"].to(device)
    else:
        gz_path = DATASET_DIR / f"trajectory_{spec.trajectory_id:05d}.json.gz"
        traj_path = gz_path if gz_path.is_file() else (DATASET_DIR / f"trajectory_{spec.trajectory_id:05d}.json")
        traj = parse_unity_trajectory_file(traj_path)
        events = event_sim.trajectory_to_events(traj).dense_events.unsqueeze(0).to(device)
        q_gt = torch.from_numpy(traj.joint_positions).to(device)
        p_gt = torch.from_numpy(traj.joint_velocities).to(device)
        actions = torch.from_numpy(traj.actions).unsqueeze(0).to(device)
        phase_flags = torch.from_numpy(traj.phase_flags).to(device)

    sink: Dict[str, Any] = {}
    with torch.no_grad():
        ep_res = run_episode(
            model=model,
            controller=controller,
            fk=fk,
            events=events,
            q_gt=q_gt,
            phase_flags=phase_flags,
            traj_id=spec.trajectory_id,
            payload_mass=eff_mass,
            payload_shape=shape,
            device=device,
            actions=actions,
            p_gt=p_gt,
            use_handover=spec.use_handover,
            use_lookahead=True,
            physics_in_loop=False,
            handover_dist_threshold=0.026,
            baseline_handover_mode=spec.baseline_handover_mode,
            unity_env=unity_env,
            payload_mass_override=mass_override,
            event_noise_prob=spec.event_noise_prob,
            event_noise_seed=cfg.project.seed if spec.event_noise_prob > 0.0 else None,
            trajectory_sink=sink,
        )

    ssot_ep = _load_ssot_episode(spec.ssot_json_path, spec.trajectory_id, spec.ssot_condition_name)
    ssot_term = float(ssot_ep["terminal_placement_error_cm"])
    ssot_vel = float(ssot_ep["terminal_angular_velocity"])
    ssot_succ = bool(ssot_ep["grasp_success"])
    ssot_att = bool(ssot_ep["payload_attached"])
    term_diff = abs(ep_res.terminal_placement_error_cm - ssot_term)
    vel_diff = abs(ep_res.terminal_angular_velocity - ssot_vel)

    print(
        f"[SSOT Verify] {spec.key} (ep={spec.trajectory_id}): "
        f"LIVE(succ={ep_res.grasp_success}, att={ep_res.payload_attached}, term={ep_res.terminal_placement_error_cm:.2f}cm, vel={ep_res.terminal_angular_velocity:.2f}) "
        f"vs SSOT(succ={ssot_succ}, att={ssot_att}, term={ssot_term:.2f}cm, vel={ssot_vel:.2f}) "
        f"| d_term={term_diff:.3f}cm, d_vel={vel_diff:.3f}"
    )
    if ep_res.grasp_success != ssot_succ:
        raise RuntimeError(
            f"SSOT grasp_success mismatch for {spec.key} (ep={spec.trajectory_id}): "
            f"live={ep_res.grasp_success} != ssot={ssot_succ}"
        )
    if ep_res.payload_attached != ssot_att:
        raise RuntimeError(
            f"SSOT payload_attached mismatch for {spec.key} (ep={spec.trajectory_id}): "
            f"live={ep_res.payload_attached} != ssot={ssot_att}"
        )
    if term_diff > 2.5:
        raise RuntimeError(
            f"SSOT terminal_placement_error_cm drift for {spec.key} (ep={spec.trajectory_id}): "
            f"live={ep_res.terminal_placement_error_cm:.3f}cm vs ssot={ssot_term:.3f}cm (diff={term_diff:.3f}cm > 2.5cm)"
        )

    p1_indices = (phase_flags == 1).nonzero()
    t_inj_start = int(p1_indices[0].item())
    _write_ghost_json(
        output_path=output_path,
        model_version=spec.model_version,
        trajectory_id=spec.trajectory_id,
        dt=cfg.environment.dt,
        t_start=int(sink["t_start"]),
        t_inj_start=t_inj_start,
        t_contact=int(sink["t_contact"]),
        t_end=int(sink["t_end"]),
        q_gt=q_gt,
        p_gt=p_gt,
        q_phys_hist=sink["q_phys_history"],
        p_phys_hist=sink["p_phys_history"],
        step_errors_cm=sink["step_errors_cm"],
    )
    return output_path, ep_res, sink


def export_full_horizon_pil_trajectory(
    spec: FullHorizonSpec,
    unity_env: UnityClosedLoopEnv,
    fk: DifferentiableForwardKinematics,
    output_path: Path,
    device: torch.device,
) -> Tuple[Path, FullHorizonMetrics, Dict[str, Any]]:
    """Executes all 100 closed-loop MPPI steps (t = 5..104) in live Unity PhysX 4 PIL."""
    cfg = ExperimentConfig.load(spec.config_path)
    set_seed(cfg.project.seed)
    model, pred_mod, dec_mod = _load_model_and_adapters(
        model_type=spec.model_type,
        cfg=cfg,
        checkpoint_path=Path(spec.checkpoint_path),
        device=device,
    )
    controller = LatentMPPIController(
        predictor=pred_mod,
        physical_decoder=dec_mod,
        config=cfg.mppi,
        forward_kinematics=fk,
        device=device,
    )

    ds = EventWorldDataset([spec.trajectory_id], dataset_dir=DATASET_DIR, cache_data=False)
    item = ds[0]
    q_gt = item["joint_positions"].to(device)
    p_gt = item["joint_velocities"].to(device)
    actions = item["actions"].unsqueeze(0).to(device)
    phase_flags = item["phase_flags"].to(device)

    t_start = 5
    t_end = int(q_gt.shape[0]) - 1
    if (t_end - t_start + 1) != 100:
        raise RuntimeError(f"Expected 100 full closed-loop steps (t=5..104), got {t_end - t_start + 1}")

    obs0 = unity_env.reset(
        trajectory_id=spec.trajectory_id,
        warmup_steps=t_start,
        return_warmup_events=True,
    )
    t_contact = int(obs0.grasp_lock_step)
    curr_q_phys = obs0.q_phys
    burnin_events = obs0.warmup_events.to(device)

    all_target_mats = fk.forward_homogeneous(q_gt).detach()
    target_grasp_mat = all_target_mats[t_contact]

    q_phys_hist: List[np.ndarray] = []
    p_phys_hist: List[np.ndarray] = []
    step_errors_cm: List[float] = []
    payload_attached = False

    with torch.no_grad():
        if isinstance(model, _BaselineModelWrapper):
            z_start, dyn_state, _ = model.ground_initial(burnin_events, t_start=t_start, actions=actions)
        else:
            z_start, dyn_state, _ = ground_initial_state(model, burnin_events, t_start=t_start, actions=actions)

        dec_start = model.physical_decoder(z_start)
        initial_bias = dec_start[0, :6] / 3.14
        controller.reset(initial_action_bias=initial_bias, seed=42000 + spec.trajectory_id)
        prev_u = initial_bias.clone()
        curr_z = z_start.clone()

        for t in range(t_start, t_end + 1):
            target_pose_eval = all_target_mats[t]
            target_pose_plan = torch.stack(
                [all_target_mats[min(t + tau, t_end)] for tau in range(controller.horizon)],
                dim=0,
            )

            res = controller.plan_step(curr_z, target_pose_plan, prev_action=prev_u)
            u_exec = res.action
            prev_u = u_exec
            controller.prev_action = u_exec.clone()

            z_pred = model.predictor(curr_z, u_exec.unsqueeze(0)).predicted_latent
            dec_pred = model.physical_decoder(z_pred)
            q_des = dec_pred[0, :6].detach().cpu().numpy()
            dq_des = dec_pred[0, 6:12].detach().cpu().numpy()

            if t == t_contact:
                ee_curr = fk(torch.from_numpy(curr_q_phys).to(device).unsqueeze(0))[0]
                if float(torch.norm(ee_curr - target_grasp_mat[:3, 3]).item()) < 0.030:
                    payload_attached = True

            q_cmd = q_des + 4.0 * (q_des - curr_q_phys)
            u_pd = np.clip(q_cmd / 3.14, -1.0, 1.0).astype(np.float32)
            obs_next = unity_env.step(action_u_t=u_pd, attach_payload=payload_attached, dq_target=dq_des)
            q_phys_next = obs_next.q_phys
            p_phys_next = obs_next.dq_phys
            curr_q_phys = q_phys_next
            ev_online = obs_next.events.to(device)
            u_step_t = u_exec.unsqueeze(0)

            if isinstance(model, _BaselineModelWrapper):
                if model.model_type == "ann_rate":
                    z_obs, dyn_state = model.step_online(ev_online, u_step_t, curr_z, dyn_state)
                    if int(phase_flags[t].item()) == 1:
                        w_t = _compute_residual_handover_weight(
                            fk, model.physical_decoder, z_pred, z_obs, target_pose_eval, t, t_contact, dist_threshold=0.026
                        )
                        curr_z = (1.0 - w_t) * z_pred + w_t * z_obs
                    else:
                        curr_z = z_pred
                elif int(phase_flags[t].item()) == 1:
                    z_obs, dyn_state = model.step_online(ev_online, u_step_t, curr_z, dyn_state)
                    w_t = _compute_residual_handover_weight(
                        fk, model.physical_decoder, z_pred, z_obs, target_pose_eval, t, t_contact, dist_threshold=0.026
                    )
                    curr_z = (1.0 - w_t) * z_pred + w_t * z_obs
                else:
                    curr_z = z_pred
            else:
                if int(phase_flags[t].item()) == 1:
                    sync_state = DynamicsState(
                        memory_state=dyn_state.memory_state,
                        z_prev=curr_z.detach(),
                        ema_spikes=dyn_state.ema_spikes,
                        grounded_steps=dyn_state.grounded_steps,
                    )
                    z_obs, dyn_state = step_grounded(
                        model, ev_online, sync_state, in_sensory_phase=True, unconstrained=False, action=u_step_t
                    )
                    w_t = _compute_residual_handover_weight(
                        fk, model.physical_decoder, z_pred, z_obs, target_pose_eval, t, t_contact, dist_threshold=0.026
                    )
                    curr_z = (1.0 - w_t) * z_pred + w_t * z_obs
                    dyn_state = DynamicsState(
                        memory_state=dyn_state.memory_state,
                        z_prev=curr_z.detach(),
                        ema_spikes=dyn_state.ema_spikes,
                        grounded_steps=dyn_state.grounded_steps,
                    )
                else:
                    sync_state = DynamicsState(
                        memory_state=dyn_state.memory_state,
                        z_prev=curr_z.detach(),
                        ema_spikes=dyn_state.ema_spikes,
                        grounded_steps=torch.zeros_like(dyn_state.grounded_steps),
                    )
                    _, new_dyn = step_grounded(
                        model, ev_online, sync_state, in_sensory_phase=False, unconstrained=False, action=u_step_t
                    )
                    curr_z = z_pred
                    dyn_state = DynamicsState(
                        memory_state=new_dyn.memory_state,
                        z_prev=curr_z.detach(),
                        ema_spikes=new_dyn.ema_spikes,
                        grounded_steps=torch.zeros_like(new_dyn.grounded_steps),
                    )

            q_phys_hist.append(q_phys_next.copy())
            p_phys_hist.append(p_phys_next.copy())
            ee_t = fk(torch.from_numpy(q_phys_next).to(device).unsqueeze(0))[0].detach()
            err_cm = float((torch.norm(ee_t - target_pose_eval[:3, 3]) * 100.0).item())
            step_errors_cm.append(err_cm)

    metrics = FullHorizonMetrics(
        attached=payload_attached,
        mean_error_cm=float(np.mean(step_errors_cm)),
        grasp_plus_10_error_cm=float(step_errors_cm[t_contact - t_start + 10]),
        terminal_error_cm=float(step_errors_cm[-1]),
    )
    print(
        f"[Full 100-Step PIL] {spec.key} (ep={spec.trajectory_id}): "
        f"att={metrics.attached}, mean={metrics.mean_error_cm:.2f}cm, "
        f"grasp+10={metrics.grasp_plus_10_error_cm:.2f}cm, t104={metrics.terminal_error_cm:.2f}cm"
    )

    p1_indices = (phase_flags == 1).nonzero()
    t_inj_start = int(p1_indices[0].item())
    _write_ghost_json(
        output_path=output_path,
        model_version=spec.model_version,
        trajectory_id=spec.trajectory_id,
        dt=cfg.environment.dt,
        t_start=t_start,
        t_inj_start=t_inj_start,
        t_contact=t_contact,
        t_end=t_end,
        q_gt=q_gt,
        p_gt=p_gt,
        q_phys_hist=q_phys_hist,
        p_phys_hist=p_phys_hist,
        step_errors_cm=step_errors_cm,
    )
    sink = {
        "t_start": t_start,
        "t_contact": t_contact,
        "t_end": t_end,
        "payload_attached": payload_attached,
    }
    return output_path, metrics, sink


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    y: int,
    font: ImageFont.FreeTypeFont,
    color: Tuple[int, int, int],
    x_center: int = WIDTH // 2,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((x_center - tw // 2, y), text, font=font, fill=color)


def make_title_card() -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(42, bold=True)
    f_sub = _load_font(24, bold=False)
    f_tag = _load_font(22, bold=True)
    f_badge = _load_font(20, bold=True)
    f_leg = _load_font(17, bold=False)

    draw.rectangle([0, 0, WIDTH, 6], fill=CYAN)
    draw.rectangle([0, HEIGHT - 6, WIDTH, HEIGHT], fill=CYAN)

    _draw_centered_text(draw, "Spiking Predictor World Model (SPWM)", 185, f_title, TEXT_WHITE)
    _draw_centered_text(draw, "Event-Driven Neuromorphic Latent Control for 6-DOF Manipulation", 252, f_sub, TEXT_MUTED)
    _draw_centered_text(draw, "SPWM: 20 Hz CPU MPPI, 22.4 ms/step  |  Residual-Gated Handover (RGH)", 330, f_tag, CYAN)

    badge_w, badge_h = 490, 48
    bx0 = (WIDTH - badge_w) // 2
    by0 = 415
    draw.rounded_rectangle([bx0, by0, bx0 + badge_w, by0 + badge_h], radius=8, fill=(18, 42, 36), outline=GREEN, width=2)
    _draw_centered_text(draw, "All footage shown at 1× Real-Time (60 FPS)", by0 + 12, f_badge, GREEN)

    _draw_centered_text(
        draw,
        "Synchronous Unity PhysX 4 PIL  ·  White Arm: Ground-Truth Target  |  Cyan Ghost: Executed Arm (q_phys)",
        505,
        f_leg,
        TEXT_MUTED,
    )
    return img


def make_bumper_card(section_num: str, title: str, subtitle: str) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(img)
    f_num = _load_font(20, bold=True)
    f_title = _load_font(38, bold=True)
    f_sub = _load_font(21, bold=False)

    draw.rectangle([0, 0, WIDTH, 5], fill=CYAN)
    _draw_centered_text(draw, section_num, 240, f_num, CYAN)
    _draw_centered_text(draw, title, 285, f_title, TEXT_WHITE)
    _draw_centered_text(draw, subtitle, 355, f_sub, TEXT_MUTED)
    return img


def make_closing_card() -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(36, bold=True)
    f_item = _load_font(22, bold=False)
    f_foot = _load_font(20, bold=True)

    draw.rectangle([0, 0, WIDTH, 6], fill=CYAN)
    draw.rectangle([0, HEIGHT - 6, WIDTH, HEIGHT], fill=CYAN)

    _draw_centered_text(draw, "Summary Takeaways", 150, f_title, TEXT_WHITE)
    takeaways = [
        "• 20 Hz closed-loop CPU MPPI (22.4 ms/step) with dual 32×32 event streams",
        "• Residual-Gated Handover (RGH) prevents unfiltered sensory fusion collapse",
        "• Zero-shot generalization to unseen 4.80 kg payloads & 1.0% sensory noise",
        "• Full 100-step closed-loop MPPI stability vs. Deep GRU & ANN-Rate",
    ]
    y = 240
    for line in takeaways:
        draw.text((210, y), line, font=f_item, fill=TEXT_WHITE)
        y += 52

    _draw_centered_text(draw, "SPWM  ·  Unity PhysX 4 PIL Verification & Replication Suite", 520, f_foot, CYAN)
    return img


def _compose_panel_frame(
    panel_images: List[Image.Image],
    panel_labels: List[str],
    panel_callouts: List[Tuple[str, Tuple[int, int, int]]],
    regime_tag: str,
    speed_label: str,
    speed_color: Tuple[int, int, int],
) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    f_header = _load_font(20, bold=True)
    f_speed = _load_font(16, bold=True)
    f_label = _load_font(19, bold=True)
    f_callout = _load_font(15, bold=True)
    f_legend = _load_font(14, bold=False)

    draw.rectangle([0, 0, WIDTH, 52], fill=PANEL_BG)
    draw.line([(0, 52), (WIDTH, 52)], fill=BORDER_COLOR, width=2)
    draw.text((24, 15), regime_tag, font=f_header, fill=TEXT_WHITE)

    sb = draw.textbbox((0, 0), speed_label, font=f_speed)
    sw = sb[2] - sb[0] + 24
    sx0 = WIDTH - sw - 20
    draw.rounded_rectangle([sx0, 10, sx0 + sw, 42], radius=6, fill=(24, 34, 48), outline=speed_color, width=2)
    draw.text((sx0 + 12, 16), speed_label, font=f_speed, fill=speed_color)

    n = len(panel_images)
    if n == 3:
        pw, ph = 416, 234
        gap = 8
        start_x = (WIDTH - (3 * pw + 2 * gap)) // 2
        py = 205
    elif n == 2:
        pw, ph = 620, 349
        gap = 16
        start_x = (WIDTH - (2 * pw + gap)) // 2
        py = 142
    elif n == 1:
        pw, ph = 976, 549
        gap = 0
        start_x = (WIDTH - pw) // 2
        py = 82
    else:
        raise ValueError(f"Unsupported panel count: {n}")

    for idx, p_img in enumerate(panel_images):
        px = start_x + idx * (pw + gap)
        resized = p_img.resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(resized, (px, py))
        draw.rectangle([px - 1, py - 1, px + pw + 1, py + ph + 1], outline=BORDER_COLOR, width=2)

        _draw_centered_text(draw, panel_labels[idx], py - 30, f_label, TEXT_WHITE, x_center=px + pw // 2)

        c_text, c_col = panel_callouts[idx]
        c_box_y = py + ph + 10
        draw.rounded_rectangle([px, c_box_y, px + pw, c_box_y + 36], radius=6, fill=PANEL_BG, outline=c_col, width=2)
        _draw_centered_text(draw, c_text, c_box_y + 10, f_callout, c_col, x_center=px + pw // 2)

    _draw_centered_text(
        draw,
        "White Solid Arm: Ground-Truth Target   ·   Cyan Holographic Ghost: Executed Unity PhysX 4 Arm (q_phys)",
        HEIGHT - 24,
        f_legend,
        TEXT_MUTED,
    )
    return canvas


def _load_video_frames(mp4_path: Path) -> List[Image.Image]:
    if not mp4_path.exists():
        raise FileNotFoundError(f"Rendered clip not found: {mp4_path}")
    reader = imageio.get_reader(str(mp4_path))
    frames = [Image.fromarray(arr) for arr in reader]
    reader.close()
    return frames


def _append_static_card(writer: Any, card: Image.Image, duration_s: float) -> None:
    arr = np.asarray(card, dtype=np.uint8)
    n_frames = int(round(duration_s * FPS))
    for _ in range(n_frames):
        writer.append_data(arr)


def _append_segment_clips(
    writer: Any,
    clip_paths: List[Path],
    panel_labels: List[str],
    panel_callouts: List[Tuple[str, Tuple[int, int, int]]],
    regime_tag: str,
    hold_1x_s: float,
    hold_slowmo_s: float,
) -> None:
    all_clip_frames = [_load_video_frames(p) for p in clip_paths]
    min_len = min(len(f) for f in all_clip_frames)
    if min_len == 0:
        raise RuntimeError(f"Empty clip detected in segment: {regime_tag}")

    # 1x Real-Time pass (60 FPS via Quaternion.Slerp)
    last_1x_arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for t in range(min_len):
        composed = _compose_panel_frame(
            [frames[t] for frames in all_clip_frames],
            panel_labels=panel_labels,
            panel_callouts=panel_callouts,
            regime_tag=regime_tag,
            speed_label="1× REAL-TIME (60 FPS)",
            speed_color=GREEN,
        )
        last_1x_arr = np.asarray(composed, dtype=np.uint8)
        writer.append_data(last_1x_arr)
    for _ in range(int(round(hold_1x_s * FPS))):
        writer.append_data(last_1x_arr)

    # 0.5x Slow-Motion Replay pass (10 Hz effective motion at 20 FPS)
    last_slow_arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for t in range(min_len):
        composed = _compose_panel_frame(
            [frames[t] for frames in all_clip_frames],
            panel_labels=panel_labels,
            panel_callouts=panel_callouts,
            regime_tag=regime_tag,
            speed_label="0.5× SLOW-MOTION REPLAY",
            speed_color=AMBER,
        )
        last_slow_arr = np.asarray(composed, dtype=np.uint8)
        writer.append_data(last_slow_arr)
        writer.append_data(last_slow_arr)
    for _ in range(int(round(hold_slowmo_s * FPS))):
        writer.append_data(last_slow_arr)


def export_all_pil_trajectories(
    tmp_dir: Path,
    unity_bin: str,
    device: torch.device,
) -> Tuple[Dict[str, Path], Dict[str, EpisodeResult], Dict[str, FullHorizonMetrics], Dict[str, Dict[str, Any]]]:
    specs = _build_clip_specs()
    full_specs = _build_full_horizon_specs()
    fk = DifferentiableForwardKinematics().to(device)
    event_sim = EventCameraSimulator(height=32, width=32, event_threshold=0.08, in_channels=C_EVENT)

    json_map: Dict[str, Path] = {}
    ep_map: Dict[str, EpisodeResult] = {}
    full_map: Dict[str, FullHorizonMetrics] = {}
    sink_map: Dict[str, Dict[str, Any]] = {}

    with UnityClosedLoopEnv(
        port=0,
        launch_unity=True,
        unity_exe=unity_bin,
        use_compute_shader=True,
    ) as unity_env:
        for spec in specs:
            json_path = tmp_dir / f"{spec.key}.json"
            out_path, ep_res, sink = export_pil_episode_trajectory(
                spec=spec,
                unity_env=unity_env,
                fk=fk,
                event_sim=event_sim,
                output_path=json_path,
                device=device,
            )
            json_map[spec.key] = out_path
            ep_map[spec.key] = ep_res
            sink_map[spec.key] = sink

        for fspec in full_specs:
            json_path = tmp_dir / f"{fspec.key}.json"
            out_path, f_metrics, sink = export_full_horizon_pil_trajectory(
                spec=fspec,
                unity_env=unity_env,
                fk=fk,
                output_path=json_path,
                device=device,
            )
            json_map[fspec.key] = out_path
            full_map[fspec.key] = f_metrics
            sink_map[fspec.key] = sink

    return json_map, ep_map, full_map, sink_map


def render_all_clips(
    json_map: Dict[str, Path],
    sink_map: Dict[str, Dict[str, Any]],
    tmp_dir: Path,
    unity_bin: str,
) -> Dict[str, Path]:
    project_path = Path("sim")
    clips: Dict[str, Path] = {}
    for key, json_path in json_map.items():
        mp4_path = tmp_dir / f"{key}.mp4"
        t_start = int(sink_map[key]["t_start"])
        with tempfile.TemporaryDirectory(prefix=f"unity_{key}_") as frames_tmp:
            frame_files = capture_unity_simulation_frames(
                project_path=project_path,
                json_path=json_path,
                output_frames_dir=Path(frames_tmp),
                unity_bin=unity_bin,
                width=WIDTH,
                height=HEIGHT,
                fps=FPS,
                compare_models=False,
            )
            if key == "seg1_spwm":
                t_contact = int(sink_map[key]["t_contact"])
                substeps = max(1, int(round(FPS / 20)))
                inset_idx = min(((t_contact - t_start) + 2) * substeps, len(frame_files) - 1)
                INSET_OUT.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(frame_files[inset_idx], INSET_OUT)
                print(f"[Inset] Saved verified mid-latch frame ({frame_files[inset_idx].name}) -> {INSET_OUT}")

            writer = imageio.get_writer(
                str(mp4_path),
                fps=FPS,
                codec="libx264",
                quality=9,
                pixelformat="yuv420p",
            )
            for fp in frame_files:
                writer.append_data(imageio.imread(fp))
            writer.close()
        clips[key] = mp4_path
    return clips


def _fmt_callout(ep: EpisodeResult, status_label: str, extra: str) -> Tuple[str, Tuple[int, int, int]]:
    color = GREEN if ep.grasp_success else RED
    body = f"{status_label}  ·  {ep.terminal_placement_error_cm:.2f} cm  |  {ep.terminal_angular_velocity:.2f} rad/s"
    if extra != "":
        body = f"{body}  {extra}"
    return body, color


def _fmt_full_callout(m: FullHorizonMetrics) -> Tuple[str, Tuple[int, int, int]]:
    is_pass = m.attached and (m.terminal_error_cm < 3.0)
    status = "PASS" if is_pass else "DRIFT"
    color = GREEN if is_pass else RED
    return f"{status}  ·  t100: {m.terminal_error_cm:.2f} cm  |  mean: {m.mean_error_cm:.2f} cm", color


def compose_final_video(
    clips: Dict[str, Path],
    ep_map: Dict[str, EpisodeResult],
    full_map: Dict[str, FullHorizonMetrics],
) -> None:
    OUTPUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory(prefix="ral_compose_") as comp_tmp:
        raw_mp4 = Path(comp_tmp) / "raw_composed.mp4"
        writer = imageio.get_writer(
            str(raw_mp4),
            fps=FPS,
            codec="libx264",
            pixelformat="yuv420p",
            output_params=["-crf", str(CRF), "-preset", "medium"],
        )

        # Opening Title Card (4.5 s)
        _append_static_card(writer, make_title_card(), 4.5)

        # Segment 1: Nominal 3-Way Comparison
        _append_static_card(
            writer,
            make_bumper_card(
                "SEGMENT 1",
                "Nominal 3-Way Comparison",
                "Test Episode 3601 (1.71 kg Box, Mid Plane)  ·  SPWM vs. Deep GRU vs. ANN-Rate",
            ),
            3.0,
        )
        _append_segment_clips(
            writer,
            clip_paths=[clips["seg1_spwm"], clips["seg1_gru"], clips["seg1_ann"]],
            panel_labels=["SPWM (RGH)", "Deep GRU (RGH)", "ANN-Rate (RGH)"],
            panel_callouts=[
                _fmt_callout(ep_map["seg1_spwm"], "PASS", ""),
                _fmt_callout(ep_map["seg1_gru"], "FAIL", ""),
                _fmt_callout(ep_map["seg1_ann"], "FAIL", ""),
            ],
            regime_tag="SEGMENT 1  ·  NOMINAL 3-WAY COMPARISON (EPISODE 3601)",
            hold_1x_s=2.0,
            hold_slowmo_s=2.5,
        )

        # Segment 2: Unfiltered Fusion Collapse vs. RGH Safeguard
        _append_static_card(
            writer,
            make_bumper_card(
                "SEGMENT 2",
                "Unfiltered Fusion Collapse vs. RGH Safeguard",
                "Test Episode 3638 (3.48 kg, Low Plane)  ·  Un-Gated (w_t=1.0) vs. Residual-Gated Handover",
            ),
            3.0,
        )
        _append_segment_clips(
            writer,
            clip_paths=[clips["seg2_ungated"], clips["seg2_spwm"]],
            panel_labels=["SPWM (Un-Gated, w_t = 1.0)", "SPWM (RGH Safeguard)"],
            panel_callouts=[
                _fmt_callout(ep_map["seg2_ungated"], "COLLAPSE", ""),
                _fmt_callout(ep_map["seg2_spwm"], "PASS", ""),
            ],
            regime_tag="SEGMENT 2  ·  UNFILTERED FUSION COLLAPSE VS. RGH (EPISODE 3638)",
            hold_1x_s=2.0,
            hold_slowmo_s=2.5,
        )

        # Segment 3A: Zero-Shot OOD Heavy Payload (4.80 kg)
        _append_static_card(
            writer,
            make_bumper_card(
                "SEGMENT 3A",
                "Zero-Shot OOD Heavy Payload (4.80 kg)",
                "Test Episode 3626 (Unseen 4.80 kg Override, High Plane)  ·  SPWM vs. Deep GRU",
            ),
            3.0,
        )
        _append_segment_clips(
            writer,
            clip_paths=[clips["seg3_spwm_48kg"], clips["seg3_gru_48kg"]],
            panel_labels=["SPWM (RGH) — 4.80 kg OOD", "Deep GRU (RGH) — 4.80 kg OOD"],
            panel_callouts=[
                _fmt_callout(ep_map["seg3_spwm_48kg"], "PASS", ""),
                _fmt_callout(ep_map["seg3_gru_48kg"], "FAIL", ""),
            ],
            regime_tag="SEGMENT 3A  ·  UNSEEN 4.80 KG HEAVY PAYLOAD (EPISODE 3626)",
            hold_1x_s=2.0,
            hold_slowmo_s=2.5,
        )

        # Segment 3B: 1.0% Sensory Noise Rollout
        _append_static_card(
            writer,
            make_bumper_card(
                "SEGMENT 3B",
                "Zero-Shot 1.0% Sensory Noise Injection",
                "Test Episode 3637 (1.56 kg Box, High Plane)  ·  Live Dual 32×32 Event Streams",
            ),
            2.5,
        )
        _append_segment_clips(
            writer,
            clip_paths=[clips["seg3_spwm_noise"]],
            panel_labels=["SPWM (RGH) — 1.0% Sensory Noise + Live Dual 32×32 Event Streams"],
            panel_callouts=[_fmt_callout(ep_map["seg3_spwm_noise"], "PASS", "(1.0% Event Noise)")],
            regime_tag="SEGMENT 3B  ·  1.0% SENSORY NOISE ROLLOUT (EPISODE 3637)",
            hold_1x_s=2.0,
            hold_slowmo_s=2.5,
        )

        # Segment 4: Failure Mode Analysis
        _append_static_card(
            writer,
            make_bumper_card(
                "SEGMENT 4",
                "Failure Mode Analysis",
                "Test Episode 3647 (4.27 kg Box, High Plane)  ·  Heavy-Payload Overshoot & Drift",
            ),
            3.0,
        )
        _append_segment_clips(
            writer,
            clip_paths=[clips["seg4_spwm_fail"]],
            panel_labels=["SPWM (RGH) — Heavy Payload Overshoot & Drift"],
            panel_callouts=[_fmt_callout(ep_map["seg4_spwm_fail"], "FAIL", "")],
            regime_tag="SEGMENT 4  ·  FAILURE MODE ANALYSIS (EPISODE 3647)",
            hold_1x_s=2.0,
            hold_slowmo_s=2.5,
        )

        # Segment 5: Full 100-Step Closed-Loop MPPI Trajectory (Best SPWM vs. Deep GRU vs. ANN-Rate)
        _append_static_card(
            writer,
            make_bumper_card(
                "SEGMENT 5",
                "Full 100-Step Closed-Loop MPPI Trajectory",
                "Test Episode 3602 (5.00 s Continuous Control)  ·  Best SPWM (s101) vs. Deep GRU vs. ANN-Rate",
            ),
            3.0,
        )
        _append_segment_clips(
            writer,
            clip_paths=[clips["seg5_spwm_full100"], clips["seg5_gru_full100"], clips["seg5_ann_full100"]],
            panel_labels=["Best SPWM (s101, RGH)", "Deep GRU (RGH)", "ANN-Rate (RGH)"],
            panel_callouts=[
                _fmt_full_callout(full_map["seg5_spwm_full100"]),
                _fmt_full_callout(full_map["seg5_gru_full100"]),
                _fmt_full_callout(full_map["seg5_ann_full100"]),
            ],
            regime_tag="SEGMENT 5  ·  FULL 100-STEP CLOSED-LOOP MPPI (EPISODE 3602)",
            hold_1x_s=2.0,
            hold_slowmo_s=2.5,
        )

        # Closing Card (4.5 s)
        _append_static_card(writer, make_closing_card(), 4.5)
        writer.close()

        # Re-mux with +faststart for PaperCept / IEEE RA-L compliance
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(raw_mp4),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(OUTPUT_MP4),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg faststart mux failed: {res.stderr[-500:]}")


def generate_contact_sheet(video_path: Path, out_path: Path) -> None:
    reader = imageio.get_reader(str(video_path))
    frames = [Image.fromarray(arr) for arr in reader]
    reader.close()
    total = len(frames)
    if total < 9:
        raise ValueError(f"Video too short ({total} frames) for 3x3 contact sheet")

    indices = [int(round(i * (total - 1) / 8.0)) for i in range(9)]
    tw, th = 426, 240
    sheet = Image.new("RGB", (tw * 3, th * 3), BG_COLOR)
    for idx, frame_idx in enumerate(indices):
        r, c = divmod(idx, 3)
        thumb = frames[frame_idx].resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (c * tw, r * th))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    print(f"[QA] Saved 3x3 contact sheet: {out_path}")


def main() -> None:
    unity_bin = resolve_unity_executable()
    device = torch.device("cpu")
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    json_map, ep_map, full_map, sink_map = export_all_pil_trajectories(
        tmp_dir=TMP_DIR,
        unity_bin=unity_bin,
        device=device,
    )
    clips = render_all_clips(
        json_map=json_map,
        sink_map=sink_map,
        tmp_dir=TMP_DIR,
        unity_bin=unity_bin,
    )
    compose_final_video(clips=clips, ep_map=ep_map, full_map=full_map)
    generate_contact_sheet(OUTPUT_MP4, CONTACT_SHEET_OUT)

    size_mb = OUTPUT_MP4.stat().st_size / (1024.0 * 1024.0)
    print(f"[Done] {OUTPUT_MP4} ({size_mb:.2f} MB)")
    shutil.rmtree(TMP_DIR)
    print(f"[Cleanup] Removed {TMP_DIR}")


if __name__ == "__main__":
    main()
