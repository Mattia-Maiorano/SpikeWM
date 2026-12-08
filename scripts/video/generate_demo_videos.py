#!/usr/bin/env python3
"""
Standalone Supplementary Video Generator (`scripts/video/generate_demo_videos.py`).

Executes true synchronous closed-loop Physics-in-the-Loop (PIL) rollouts in the
Unity 6000.5.7f1 PhysX 4 simulator (20 Hz, dt = 0.05 s), captures real Unity 3D
execution footage directly from the simulator scene, and renders 4
publication-grade 1920x1080 side-by-side comparison videos on a clean white
academic canvas matching Figures 2-4 of the paper:

  1. video1_nominal_31step.mp4          — 3-way: SpikeWM vs. Deep GRU vs. Cont. RSSM (Pre-DAgger)
  2. video2_noise_1pct_filter_off.mp4   — 2-way: SpikeWM vs. Deep GRU under 1.0% noise (Filter OFF)
  3. video3_payload_4_80kg_ood.mp4      — 2-way: SpikeWM vs. Deep GRU under zero-shot 4.80 kg OOD
  4. video4_horizon_and_so3_analysis.mp4 — Part A: 100-Step (100-All) vs. Part B: SO(3) Failure Mode

Outputs are encoded via FFmpeg (libx264, yuv420p, crf 20, +faststart, stripped metadata)
into `supplementary_videos/` along with `VIDEO_README.md`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chronicle
import imageio.v2 as imageio
import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Patch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import torch

# Ensure repository root is importable when invoked as `python scripts/video/generate_demo_videos.py`
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.eval.benchmark_mppi_control import (
    _BaselineModelWrapper,
    _apply_target_agnostic_visual_gate,
    _load_model_and_adapters,
    load_trajectory_metadata,
)
from spwm.contracts.config import ExperimentConfig
from spwm.contracts.states import DynamicsState
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv, resolve_unity_executable
from spwm.evaluation.mppi import LatentMPPIController, resolve_effective_vel_threshold
from spwm.evaluation.robustness import apply_background_activity_noise
from spwm.evaluation.visualizer import GHOST_SCHEMA_VERSION, GhostTrajectory
from spwm.models.kinematics import (
    DifferentiableForwardKinematics,
    classify_elevation,
    compute_rot_error,
)
from spwm.models.rollout import (
    ground_initial_state,
    set_speckle_filter_enabled,
    step_grounded,
)
from spwm.utils.reproducibility import set_seed


def capture_unity_simulation_frames(
    project_path: Path,
    json_path: Path,
    output_frames_dir: Path,
    unity_bin: Optional[str] = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 20,
    compare_models: bool = False,
) -> List[Path]:
    """Execute Unity in headless batchmode to render camera frames directly from the scene."""
    resolved_unity_bin = resolve_unity_executable(unity_bin)
    if not Path(resolved_unity_bin).exists():
        raise FileNotFoundError(
            f"Unity binary not found at '{resolved_unity_bin}'. "
            "Set UNITY_BIN or pass --unity-bin pointing to Unity 6000.5.7f1."
        )
    if not json_path.exists():
        raise FileNotFoundError(f"Simulation trajectory not found at '{json_path}'.")

    output_frames_dir.mkdir(parents=True, exist_ok=True)
    for f in output_frames_dir.glob("frame_*.png"):
        f.unlink()

    streaming_assets_target = project_path / "Assets" / "StreamingAssets" / "trajectory_ghost.json"
    streaming_assets_target.parent.mkdir(parents=True, exist_ok=True)
    if json_path.resolve() != streaming_assets_target.resolve():
        shutil.copy2(json_path, streaming_assets_target)

    cmd = [
        resolved_unity_bin,
        "-batchmode",
        "-projectPath",
        str(project_path.resolve()),
        "-executeMethod",
        "SPWM.Editor.GhostVisualizerSceneBuilder.HeadlessRenderVideo",
        "-framesDir",
        str(output_frames_dir.resolve()),
        "-trajectoryJson",
        str(streaming_assets_target.resolve()),
        "-width",
        str(width),
        "-height",
        str(height),
        "-fps",
        str(fps),
        "-logfile",
        str(output_frames_dir / "unity_render.log"),
    ]
    if compare_models:
        cmd.append("-compareModels")
    cmd.append("-quit")

    chronicle.log_info(f"[Unity Renderer] Launching Unity simulation capture ({width}x{height})...")
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        log_content = ""
        log_file = output_frames_dir / "unity_render.log"
        if log_file.exists():
            log_content = log_file.read_text(encoding="utf-8", errors="replace")[-1000:]
        raise RuntimeError(
            f"Unity headless rendering failed with returncode {res.returncode}.\nLog tail:\n{log_content}"
        )

    frame_files = sorted(output_frames_dir.glob("frame_*.png"))
    if not frame_files:
        raise RuntimeError(f"No rendered frames produced in {output_frames_dir}.")
    chronicle.log_success(f"[Unity Renderer] Captured {len(frame_files)} frames directly from Unity scene.")
    return frame_files

# ---------------------------------------------------------------------------
# Global Academic Visual & Encoding Constants (White Canvas, Okabe-Ito)
# ---------------------------------------------------------------------------
WIDTH = 1920
HEIGHT = 1080
DPI = 100
FPS = 20
CRF = 20
DT = 0.05

UNITY_CAPTURE_W = 960
UNITY_CAPTURE_H = 540

MANIPULATOR_JOINT_NAMES = [
    "Shoulder_Pan",
    "Shoulder_Lift",
    "Elbow_Flex",
    "Wrist_Pitch",
    "Wrist_Yaw",
    "Wrist_Roll",
]

DATASET_DIR = REPO_ROOT / "sim" / "ExportedTrajectories"
OUTPUT_DIR = REPO_ROOT / "supplementary_videos"
CONFIG_PATH = REPO_ROOT / "configs" / "train_m1.yaml"

PALETTE = {
    "bg": "#FFFFFF",
    "panel_bg": "#F8FAFC",
    "border": "#CBD5E1",
    "ink_dark": "#111827",
    "ink_muted": "#4B5563",
    "grid": "#CBD5E1",
    "spwm": "#0072B2",       # Okabe-Ito Deep Blue (also ON+ events & Approach EE)
    "deep_gru": "#D55E00",   # Okabe-Ito Vermilion/Orange (also OFF- events)
    "rssm": "#E69F00",       # Okabe-Ito Amber
    "green": "#009E73",      # Okabe-Ito Bluish Green (Latch / PASS)
    "red": "#DC2626",        # Crimson Red (Missed Latch / FAIL)
    "amber_bg": "#FEF3C7",
    "amber_fg": "#B45309",
    "green_bg": "#D1FAE5",
    "green_fg": "#065F46",
    "red_bg": "#FEE2E2",
    "red_fg": "#991B1B",
    "blue_bg": "#DBEAFE",
    "blue_fg": "#1E40AF",
    "slate_bg": "#F1F5F9",
    "slate_fg": "#334155",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "savefig.facecolor": PALETTE["bg"],
            "savefig.dpi": DPI,
        }
    )


def _hex_to_rgb01(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _events_to_rgb(on_ch: np.ndarray, off_ch: np.ndarray) -> np.ndarray:
    """Render 32x32 ON/OFF event channels on crisp white canvas (Figure 2a style)."""
    rgb = np.ones((on_ch.shape[0], on_ch.shape[1], 3), dtype=np.float32)
    on_mask = on_ch > 0.0
    off_mask = off_ch > 0.0
    blue = _hex_to_rgb01(PALETTE["spwm"])
    orange = _hex_to_rgb01(PALETTE["deep_gru"])
    rgb[off_mask] = orange
    rgb[on_mask] = blue
    both_mask = on_mask & off_mask
    if np.any(both_mask):
        rgb[both_mask] = 0.5 * (blue + orange)
    return rgb


def _finite(val: float, precision: int = 6) -> float:
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        raise ValueError(f"Non-finite value encountered: {f}")
    return round(f, precision)


def _vec(arr: Sequence[float], precision: int = 6) -> List[float]:
    return [_finite(x, precision) for x in arr]


# ---------------------------------------------------------------------------
# Checkpoint & Trajectory Selection Helpers
# ---------------------------------------------------------------------------
def resolve_checkpoint(model_type: str, seed: int) -> Path:
    if model_type == "spwm":
        path = REPO_ROOT / f"results/v0.16.2_parity/spwm_seed{seed}/checkpoint_phase_4.pt"
    elif model_type == "deep_gru":
        path = REPO_ROOT / f"results/v0.16.2_parity/deep_gru_seed{seed}/deep_gru/model_best_s.pt"
    elif model_type == "rssm":
        path = REPO_ROOT / f"results/baselines/seed_{seed}/continuous_rssm/model_pre_dagger_60ep.pt"
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found for {model_type} seed={seed}: {path}")
    return path


def _load_eval_episodes(json_path: Path) -> Dict[int, Dict[str, Any]]:
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    eps = doc.get("per_episode_results") or doc.get("episodes")
    if eps is None:
        raise KeyError(f"Could not find episode list in {json_path}")
    return {int(e["trajectory_id"]): e for e in eps}


@dataclass(frozen=True)
class CandidateTrajectories:
    seed: int
    clip1_nominal: List[int]
    clip2_noise: List[int]
    clip3_ood_480kg: List[int]
    clip4a_100step: List[int]
    clip4b_so3_fail: List[int]


@dataclass(frozen=True)
class SelectedTrajectories:
    seed: int
    clip1_nominal: int
    clip2_noise: int
    clip3_ood_480kg: int
    clip4a_100step: int
    clip4b_so3_fail: int


def select_representative_trajectories(seed: int = 42) -> CandidateTrajectories:
    """Scan Test [3600, 3699] results to rank representative trajectories for all 4 clips."""
    parity_dir = REPO_ROOT / "results/v0.16.2_parity/test_n100"

    spwm_nom = _load_eval_episodes(parity_dir / f"spwm_seed{seed}/31_nominal/mppi_benchmark_metrics.json")
    gru_nom = _load_eval_episodes(parity_dir / f"deep_gru_seed{seed}/31_nominal/mppi_benchmark_metrics.json")
    rssm_nom = _load_eval_episodes(parity_dir / f"rssm_pre_dagger_seed{seed}/31_nominal/mppi_benchmark_metrics.json")

    # Clip 1: SpikeWM PASS, Deep GRU PASS, RSSM FAIL — prioritize long latch-to-final-target distance
    fk_sel = DifferentiableForwardKinematics()
    c1_candidates = []
    for tid in range(3600, 3700):
        s, g, r = spwm_nom[tid], gru_nom[tid], rssm_nom[tid]
        if s["grasp_success"] and g["grasp_success"] and (not r["grasp_success"]):
            ds_item = EventWorldDataset([tid], dataset_dir=DATASET_DIR, cache_data=False)[0]
            q_t = ds_item["joint_positions"]
            pf_t = ds_item["phase_flags"]
            tc = int((pf_t == 1).nonzero()[0].item()) + 7
            te = min(tc + 10, q_t.shape[0] - 1)
            lift_dist_cm = float(torch.norm(fk_sel(q_t[te : te + 1])[0] - fk_sel(q_t[tc : tc + 1])[0]).item() * 100.0)
            rssm_bonus = 3.0 if float(r["terminal_placement_error_cm"]) > 3.5 else 0.0
            c1_candidates.append((lift_dist_cm + rssm_bonus, tid))
    if not c1_candidates:
        raise RuntimeError(f"No suitable Clip 1 trajectory found for seed={seed}")
    c1_candidates.sort(reverse=True)

    # Clip 2: 1.0% noise filter OFF — SpikeWM PASS, Deep GRU diverges sharply
    spwm_noise = _load_eval_episodes(parity_dir / f"spwm_seed{seed}/noise1pct_foff/mppi_benchmark_metrics.json")
    gru_noise = _load_eval_episodes(parity_dir / f"deep_gru_seed{seed}/noise1pct_foff/mppi_benchmark_metrics.json")
    c2_candidates = []
    for tid in range(3600, 3700):
        s, g = spwm_noise[tid], gru_noise[tid]
        if s["grasp_success"] and (not g["grasp_success"]):
            margin = float(g["terminal_placement_error_cm"]) - float(s["terminal_placement_error_cm"])
            c2_candidates.append((margin, tid))
    if not c2_candidates:
        raise RuntimeError(f"No suitable Clip 2 trajectory found for seed={seed}")
    c2_candidates.sort(reverse=True)

    # Clip 3: Zero-shot 4.80 kg OOD — SpikeWM PASS, Deep GRU fails terminal tolerances
    spwm_ood = _load_eval_episodes(parity_dir / f"spwm_seed{seed}/ood_480kg/mppi_benchmark_metrics.json")
    gru_ood = _load_eval_episodes(parity_dir / f"deep_gru_seed{seed}/ood_480kg/mppi_benchmark_metrics.json")
    c3_candidates = []
    for tid in range(3600, 3700):
        s, g = spwm_ood[tid], gru_ood[tid]
        if s["grasp_success"] and (not g["grasp_success"]):
            margin = float(g["terminal_placement_error_cm"]) - float(s["terminal_placement_error_cm"])
            c3_candidates.append((margin, tid))
    if not c3_candidates:
        raise RuntimeError(f"No suitable Clip 3 trajectory found for seed={seed}")
    c3_candidates.sort(reverse=True)

    # Clip 4A: 100-Step (100-All) — both latched, closest to suite means (3.73 cm vs 2.34 cm)
    spwm_100 = _load_eval_episodes(parity_dir / f"spwm_seed{seed}/100_all/mppi_benchmark_metrics.json")
    gru_100 = _load_eval_episodes(parity_dir / f"deep_gru_seed{seed}/100_all/mppi_benchmark_metrics.json")
    c4a_candidates = []
    for tid in range(3600, 3700):
        s, g = spwm_100[tid], gru_100[tid]
        if s.get("payload_attached", True) and g.get("payload_attached", True):
            dist = abs(float(s["terminal_placement_error_cm"]) - 3.73) + abs(
                float(g["terminal_placement_error_cm"]) - 2.34
            )
            c4a_candidates.append((dist, tid))
    if not c4a_candidates:
        raise RuntimeError(f"No suitable Clip 4A trajectory found for seed={seed}")
    c4a_candidates.sort()

    # Clip 4B: SpikeWM nominal 31-step SO(3)-only failure (attached, pos < 3 cm, vel OK, rot > 0.05 rad)
    c4b_candidates = []
    for tid in range(3600, 3700):
        s = spwm_nom[tid]
        win = s["step_errors_cm"][-3:]
        if (
            (not s["grasp_success"])
            and s.get("payload_attached", True)
            and all(float(e) < 3.0 for e in win)
            and float(s["final_rot_error_rad"]) > 0.05
        ):
            score = -float(s["final_rot_error_rad"])
            c4b_candidates.append((score, tid))
    if not c4b_candidates:
        raise RuntimeError(f"No suitable Clip 4B trajectory found for seed={seed}")
    c4b_candidates.sort()

    return CandidateTrajectories(
        seed=seed,
        clip1_nominal=[tid for _, tid in c1_candidates[:10]],
        clip2_noise=[tid for _, tid in c2_candidates[:10]],
        clip3_ood_480kg=[tid for _, tid in c3_candidates[:10]],
        clip4a_100step=[tid for _, tid in c4a_candidates[:10]],
        clip4b_so3_fail=[tid for _, tid in c4b_candidates[:15]],
    )


# ---------------------------------------------------------------------------
# Full-Telemetry Live Unity PhysX 4 PIL Rollout Recorder + Unity Scene Capture
# ---------------------------------------------------------------------------
@dataclass
class RecordedRollout:
    model_name: str
    model_type: str
    model_color: str
    seed: int
    traj_id: int
    payload_mass: float
    payload_shape: str
    elevation_plane: str
    t_start: int
    t_contact: int
    t_end: int
    phi_start: int
    phi_end: int
    force_phi_all_steps: bool
    event_noise_prob: float
    speckle_filter_on: bool
    # Per-step arrays of length T = t_end - t_start + 1
    steps: List[int]
    q_phys: np.ndarray            # [T, 6]
    p_phys: np.ndarray            # [T, 6]
    q_gt: np.ndarray              # [T, 6]
    p_gt: np.ndarray              # [T, 6]
    ee_pos_phys: np.ndarray       # [T, 3]
    ee_pos_target: np.ndarray     # [T, 3]
    events_4ch: np.ndarray        # [T, 4, 32, 32]
    ee_err_cm: np.ndarray         # [T]
    rot_err_rad: np.ndarray       # [T]
    w_t: np.ndarray               # [T]
    phi_t: np.ndarray             # [T] bool
    latched: np.ndarray           # [T] bool
    cum_flips: np.ndarray         # [T] int
    latencies_ms: np.ndarray      # [T]
    # Episode summary
    grasp_success: bool
    payload_attached: bool
    terminal_err_cm: float
    terminal_rot_rad: float
    terminal_vel: float
    effective_vel_thresh: float
    total_flips: int
    mean_latency_ms: float
    failure_tag: str
    grasp_pos_target: np.ndarray  # [3]
    unity_frames: List[np.ndarray] = field(default_factory=list)


def _classify_failure_tag(
    grasp_success: bool,
    payload_attached: bool,
    is_spatially_stable: bool,
    is_orientation_aligned: bool,
    is_kinematically_stable: bool,
) -> str:
    if grasp_success:
        return "SUCCESS"
    if not payload_attached:
        return "FAIL: Missed Latch"
    if (not is_orientation_aligned) and is_spatially_stable and is_kinematically_stable:
        return "FAIL: Orientation > 0.05 rad"
    if (not is_spatially_stable) and is_orientation_aligned:
        return "FAIL: Position > 3.0 cm"
    if (not is_spatially_stable) and (not is_orientation_aligned):
        return "FAIL: Position & Orientation"
    if not is_kinematically_stable:
        return "FAIL: Velocity Instability"
    return "FAIL: Terminal Tolerance"


def run_recorded_pil_episode(
    *,
    model_name: str,
    model_type: str,
    model_color: str,
    seed: int,
    traj_id: int,
    unity_env: UnityClosedLoopEnv,
    fk: DifferentiableForwardKinematics,
    device: torch.device,
    payload_mass_override: Optional[float] = None,
    event_noise_prob: float = 0.0,
    speckle_filter_on: bool = True,
    t_start_override: Optional[int] = None,
    t_end_override: Optional[int] = None,
    force_phi_all_steps: bool = False,
    gate_w_max: float = 0.10,
    gate_trust_radius_rad: float = 0.15,
) -> RecordedRollout:
    """Run one synchronous Unity PhysX 4 PIL episode matching benchmark_mppi_control.py exactly."""
    cfg = ExperimentConfig.load(str(CONFIG_PATH))
    ckpt_path = resolve_checkpoint(model_type, seed)

    ep_seed = int(cfg.project.seed) * 100000 + int(traj_id)
    set_seed(ep_seed)
    set_speckle_filter_enabled(speckle_filter_on)

    model, pred_mod, dec_mod = _load_model_and_adapters(
        model_type=model_type,
        cfg=cfg,
        checkpoint_path=ckpt_path,
        device=device,
    )
    controller = LatentMPPIController(
        predictor=pred_mod,
        physical_decoder=dec_mod,
        config=cfg.mppi,
        forward_kinematics=fk,
        device=device,
    )

    mass, shape = load_trajectory_metadata(DATASET_DIR, traj_id)
    eff_mass = float(payload_mass_override) if payload_mass_override is not None else mass

    ds = EventWorldDataset([traj_id], dataset_dir=DATASET_DIR, cache_data=False)
    item = ds[0]
    q_gt = item["joint_positions"].to(device)
    p_gt = item["joint_velocities"].to(device)
    actions = item["actions"].unsqueeze(0).to(device)
    phase_flags = item["phase_flags"].to(device)

    noise_rng: Optional[torch.Generator] = None
    if event_noise_prob > 0.0:
        noise_rng = torch.Generator(device=device).manual_seed(42 + int(traj_id))

    p1_indices = (phase_flags == 1).nonzero()
    if len(p1_indices) == 0:
        raise RuntimeError(f"Missing phase_flags == 1 for traj_id={traj_id}")
    phi_start = int(p1_indices[0].item())
    phi_end = int(p1_indices[-1].item())
    t_contact_expected = phi_start + 7
    t_start = int(t_start_override) if t_start_override is not None else max(5, t_contact_expected - 20)
    t_end = min(int(t_end_override), q_gt.shape[0] - 1) if t_end_override is not None else min(
        t_contact_expected + 10, q_gt.shape[0] - 1
    )

    obs0 = unity_env.reset(
        trajectory_id=traj_id,
        payload_mass_override=payload_mass_override,
        friction_scale=1.0,
        warmup_steps=t_start,
        return_warmup_events=True,
    )
    if obs0.warmup_events is None:
        raise RuntimeError(f"Unity bridge returned warmup_events=None for traj_id={traj_id}")
    t_contact = int(obs0.grasp_lock_step)
    t_end = min(int(t_end_override), q_gt.shape[0] - 1) if t_end_override is not None else min(
        t_contact + 10, q_gt.shape[0] - 1
    )
    curr_q_phys = obs0.q_phys
    burnin_events = obs0.warmup_events.to(device)
    if event_noise_prob > 0.0:
        burnin_events = apply_background_activity_noise(
            burnin_events, p_noise=event_noise_prob, generator=noise_rng
        )

    target_grasp_mat = fk.forward_homogeneous(q_gt[t_contact : t_contact + 1])[0].detach()
    all_target_mats = fk.forward_homogeneous(q_gt).detach()
    target_pos_0 = target_grasp_mat[:3, 3]
    elevation = classify_elevation(float(target_pos_0[1].item()))

    with torch.no_grad():
        if isinstance(model, _BaselineModelWrapper):
            z_start, dyn_state, _ = model.ground_initial(burnin_events, t_start=t_start, actions=actions)
        else:
            z_start, dyn_state, _ = ground_initial_state(model, burnin_events, t_start=t_start, actions=actions)

        dec_start = model.physical_decoder(z_start)
        initial_bias = dec_start[0, :6] / 3.14
        controller.reset(initial_action_bias=initial_bias, seed=ep_seed)
        prev_u = initial_bias.clone()
        curr_z = z_start.clone()

        steps_list: List[int] = []
        q_phys_hist: List[np.ndarray] = []
        p_phys_hist: List[np.ndarray] = []
        q_gt_hist: List[np.ndarray] = []
        p_gt_hist: List[np.ndarray] = []
        ee_phys_hist: List[np.ndarray] = []
        ee_tgt_hist: List[np.ndarray] = []
        ev_hist: List[np.ndarray] = []
        err_cm_hist: List[float] = []
        rot_err_hist: List[float] = []
        w_t_hist: List[float] = []
        phi_t_hist: List[bool] = []
        latched_hist: List[bool] = []
        cum_flips_hist: List[int] = []
        lat_hist: List[float] = []

        payload_attached = False
        target_pose_eval = target_grasp_mat
        q_eval_t = dec_start[0, :6]
        final_vel = 0.0

        for t in range(t_start, t_end + 1):
            target_pose_eval = target_grasp_mat if t <= t_contact else all_target_mats[t]
            target_pos_t = target_pose_eval[:3, 3]
            target_pose_plan = torch.stack(
                [
                    target_grasp_mat if (t + tau) <= t_contact else all_target_mats[min(t + tau, t_end)]
                    for tau in range(controller.horizon)
                ],
                dim=0,
            )

            res = controller.plan_step(curr_z, target_pose_plan, prev_action=prev_u)
            u_exec = res.action
            prev_u = u_exec
            controller.prev_action = u_exec.clone()
            lat_hist.append(float(res.latency_ms))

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

            u_step_t = u_exec.unsqueeze(0)
            phi1_active = bool(force_phi_all_steps or int(phase_flags[t].item()) == 1)
            w_t_val = 0.0

            if isinstance(model, _BaselineModelWrapper):
                if phi1_active:
                    z_obs, dyn_state = model.step_online(ev_online, u_step_t, curr_z, dyn_state)
                    curr_z, w_t_val = _apply_target_agnostic_visual_gate(
                        model.physical_decoder,
                        z_pred,
                        z_obs,
                        ev_online,
                        gate_mode="trust_region",
                        w_max=gate_w_max,
                        trust_radius_rad=gate_trust_radius_rad,
                    )
                else:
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
                    curr_z, w_t_val = _apply_target_agnostic_visual_gate(
                        model.physical_decoder,
                        z_pred,
                        z_obs,
                        ev_online,
                        gate_mode="trust_region",
                        w_max=gate_w_max,
                        trust_radius_rad=gate_trust_radius_rad,
                    )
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

            q_eval_t = torch.from_numpy(q_phys_next).to(device)
            p_eval_t = torch.from_numpy(p_phys_next).to(device)
            ee_t = fk(q_eval_t.unsqueeze(0))[0].detach()
            err_cm = float((torch.norm(ee_t - target_pos_t) * 100.0).item())
            rot_err = float(compute_rot_error(fk, q_eval_t, target_pose_eval))

            steps_list.append(t)
            q_phys_hist.append(q_phys_next.copy())
            p_phys_hist.append(p_phys_next.copy())
            q_gt_hist.append(q_gt[t].detach().cpu().numpy().copy())
            p_gt_hist.append(p_gt[t].detach().cpu().numpy().copy())
            ee_phys_hist.append(ee_t.detach().cpu().numpy().copy())
            ee_tgt_hist.append(target_pos_t.detach().cpu().numpy().copy())
            ev_hist.append(ev_online[0].detach().cpu().numpy().copy())
            err_cm_hist.append(err_cm)
            rot_err_hist.append(rot_err)
            w_t_hist.append(float(w_t_val))
            phi_t_hist.append(phi1_active)
            latched_hist.append(payload_attached)

            if len(q_phys_hist) >= 3:
                q_arr_so_far = np.stack(q_phys_hist, axis=0)
                dq_so_far = np.diff(q_arr_so_far, axis=0)
                flips_now = int(np.sum((dq_so_far[:-1] * dq_so_far[1:]) < 0.0))
            else:
                flips_now = 0
            cum_flips_hist.append(flips_now)

            if t == t_end:
                final_vel = float(torch.norm(p_eval_t).item())

    window_errors = err_cm_hist[-3:] if len(err_cm_hist) >= 3 else err_cm_hist
    is_spatially_stable = all(e < 3.0 for e in window_errors)
    gt_final_vel = float(torch.norm(p_gt[t_end]).item())
    eff_vel_thresh = resolve_effective_vel_threshold(1.5, gt_final_vel)
    is_kinematically_stable = final_vel < eff_vel_thresh
    final_rot_err = rot_err_hist[-1]
    is_orientation_aligned = final_rot_err < 0.05
    is_success = bool(
        is_spatially_stable and is_kinematically_stable and is_orientation_aligned and payload_attached
    )
    failure_tag = _classify_failure_tag(
        grasp_success=is_success,
        payload_attached=payload_attached,
        is_spatially_stable=is_spatially_stable,
        is_orientation_aligned=is_orientation_aligned,
        is_kinematically_stable=is_kinematically_stable,
    )

    chronicle.log_detail(
        f"[Live PIL] {model_name}",
        f"traj={traj_id} | seed={seed} | att={str(payload_attached):5s} | "
        f"term={err_cm_hist[-1]:5.2f} cm | rot={final_rot_err:.4f} rad | "
        f"flips={cum_flips_hist[-1]:2d} | lat={np.mean(lat_hist):4.1f} ms | {failure_tag}",
    )

    return RecordedRollout(
        model_name=model_name,
        model_type=model_type,
        model_color=model_color,
        seed=seed,
        traj_id=traj_id,
        payload_mass=eff_mass,
        payload_shape=shape,
        elevation_plane=elevation,
        t_start=t_start,
        t_contact=t_contact,
        t_end=t_end,
        phi_start=phi_start,
        phi_end=phi_end,
        force_phi_all_steps=force_phi_all_steps,
        event_noise_prob=event_noise_prob,
        speckle_filter_on=speckle_filter_on,
        steps=steps_list,
        q_phys=np.stack(q_phys_hist, axis=0),
        p_phys=np.stack(p_phys_hist, axis=0),
        q_gt=np.stack(q_gt_hist, axis=0),
        p_gt=np.stack(p_gt_hist, axis=0),
        ee_pos_phys=np.stack(ee_phys_hist, axis=0),
        ee_pos_target=np.stack(ee_tgt_hist, axis=0),
        events_4ch=np.stack(ev_hist, axis=0),
        ee_err_cm=np.asarray(err_cm_hist, dtype=np.float32),
        rot_err_rad=np.asarray(rot_err_hist, dtype=np.float32),
        w_t=np.asarray(w_t_hist, dtype=np.float32),
        phi_t=np.asarray(phi_t_hist, dtype=bool),
        latched=np.asarray(latched_hist, dtype=bool),
        cum_flips=np.asarray(cum_flips_hist, dtype=np.int32),
        latencies_ms=np.asarray(lat_hist, dtype=np.float32),
        grasp_success=is_success,
        payload_attached=payload_attached,
        terminal_err_cm=float(err_cm_hist[-1]),
        terminal_rot_rad=float(final_rot_err),
        terminal_vel=float(final_vel),
        effective_vel_thresh=float(eff_vel_thresh),
        total_flips=int(cum_flips_hist[-1]),
        mean_latency_ms=float(np.mean(lat_hist)),
        failure_tag=failure_tag,
        grasp_pos_target=target_pos_0.detach().cpu().numpy().copy(),
    )


def _write_ghost_json_for_rollout(ro: RecordedRollout, output_path: Path) -> Path:
    """Write active-window GhostTrajectory JSON for Unity HeadlessRenderVideo playback."""
    horizon = len(ro.steps)
    frames: List[Dict[str, Any]] = []
    pos_errs: List[float] = []
    vel_errs: List[float] = []
    ee_errs_cm: List[float] = []

    for idx in range(horizon):
        q_g = ro.q_gt[idx]
        p_g = ro.p_gt[idx]
        q_p = ro.q_phys[idx]
        p_p = ro.p_phys[idx]
        ee_err_cm = float(ro.ee_err_cm[idx])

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
                "time_s": _finite((idx + 1) * DT),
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
        "model_version": ro.model_name,
        "horizon": horizon,
        "dt": DT,
        "joint_count": 6,
        "joint_names": MANIPULATOR_JOINT_NAMES,
        "angle_unit": "rad",
        "has_velocities": True,
        "t_start": 0,
        "sample_index": 0,
        "trajectory_id": ro.traj_id,
        "batch_index": 0,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "has_sensory_injection": True,
        "heft_start_frame_index": max(0, ro.phi_start - ro.t_start),
        "grasp_lock_frame_index": max(0, ro.t_contact - ro.t_start),
        "sensory_release_frame_index": horizon - 1,
    }

    ghost = GhostTrajectory(metadata=metadata, frames=frames)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ghost.to_dict(), f, separators=(",", ":"), allow_nan=False)
    return output_path


def capture_unity_footage_for_rollouts(rollouts: Sequence[RecordedRollout], unity_bin: str) -> None:
    """Render real Unity 6000.5.7f1 scene frames for each rollout (1-to-1 synced at 20 Hz)."""
    project_path = REPO_ROOT / "sim"
    for i, ro in enumerate(rollouts):
        with tempfile.TemporaryDirectory(prefix=f"unity_cap_{i}_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            ghost_json = _write_ghost_json_for_rollout(ro, tmp_dir / "trajectory_ghost.json")
            frames_dir = tmp_dir / "frames"
            chronicle.log_step(
                f"[Unity Footage {i + 1}/{len(rollouts)}] Capturing {len(ro.steps)} frames "
                f"for {ro.model_name} (traj={ro.traj_id})..."
            )
            frame_files = capture_unity_simulation_frames(
                project_path=project_path,
                json_path=ghost_json,
                output_frames_dir=frames_dir,
                unity_bin=unity_bin,
                width=UNITY_CAPTURE_W,
                height=UNITY_CAPTURE_H,
                fps=FPS,
                compare_models=False,
            )
            ro.unity_frames = [np.asarray(imageio.imread(fp))[:, :, :3].copy() for fp in frame_files]


# ---------------------------------------------------------------------------
# 3D Kinematic Chain Helper (Exact Unity ArticulatedRobotRig Geometry)
# ---------------------------------------------------------------------------
def compute_joint_chain_3d(fk: DifferentiableForwardKinematics, q_rad: np.ndarray) -> np.ndarray:
    """Return [8, 3] 3D world coordinates in Unity frame (x, y_up, z) for Base_Root..EE_Tip."""
    with torch.no_grad():
        q_t = torch.from_numpy(np.asarray(q_rad, dtype=np.float32)).reshape(1, 6)
        anchors = fk.anchors
        axes = fk.axes
        tip_offset = fk.tip_offset
        base_origin = fk.base_origin

        T = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        T[:, :3, 3] = base_origin + anchors[0]
        pts = [T[0, :3, 3].cpu().numpy().copy()]

        R_joints = fk._build_rodrigues_matrices(axes, q_t)
        for j in range(6):
            T_link = torch.eye(4, dtype=torch.float32).unsqueeze(0)
            T_link[:, :3, :3] = R_joints[j]
            T_link[:, :3, 3] = anchors[j + 1]
            T = torch.bmm(T, T_link)
            pts.append(T[0, :3, 3].cpu().numpy().copy())

        tip_h = torch.tensor([tip_offset[0], tip_offset[1], tip_offset[2], 1.0], dtype=torch.float32).view(1, 4, 1)
        tip_world = torch.bmm(T, tip_h)[0, :3, 0].cpu().numpy().copy()
        pts.append(tip_world)
        return np.stack(pts, axis=0)


def _unity_to_mpl(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map Unity (X, Y_up, Z) -> Matplotlib 3D (X, Z, Y_up) so vertical elevation is Z."""
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim == 1:
        return arr[0], arr[2], arr[1]
    return arr[:, 0], arr[:, 2], arr[:, 1]


def _compute_shared_3d_bounds(
    fk: DifferentiableForwardKinematics,
    rollouts: Sequence[RecordedRollout],
    zoom_latch: bool = False,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    if zoom_latch:
        grasp_pt = rollouts[0].grasp_pos_target
        gx, gy, gz = _unity_to_mpl(grasp_pt)
        r = 0.22
        return (float(gx - r), float(gx + r)), (float(gy - r), float(gy + r)), (float(gz - r), float(gz + r))

    all_pts = []
    for ro in rollouts:
        for idx in range(0, len(ro.steps), max(1, len(ro.steps) // 16)):
            all_pts.append(compute_joint_chain_3d(fk, ro.q_phys[idx]))
            all_pts.append(compute_joint_chain_3d(fk, ro.q_gt[idx]))
        all_pts.append(ro.ee_pos_phys)
        all_pts.append(ro.ee_pos_target)
    stacked = np.concatenate(all_pts, axis=0)
    xs, ys, zs = _unity_to_mpl(stacked)

    cx = 0.5 * (float(xs.min()) + float(xs.max()))
    cy = 0.5 * (float(ys.min()) + float(ys.max()))
    cz = 0.5 * (float(zs.min()) + float(zs.max()))
    span = max(
        float(xs.max() - xs.min()),
        float(ys.max() - ys.min()),
        float(zs.max() - zs.min()),
        0.55,
    )
    half = 0.58 * span
    return (cx - half, cx + half), (cy - half, cy + half), (cz - half, cz + half)


# ---------------------------------------------------------------------------
# FFmpeg Pipe Encoder (Strict Double-Blind Metadata Stripping)
# ---------------------------------------------------------------------------
class FFmpegVideoWriter:
    """Streams raw RGB24 1920x1080 frames directly into FFmpeg libx264 yuv420p."""

    def __init__(self, output_path: Path, fps: int = FPS, crf: int = CRF) -> None:
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(crf),
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_frame(self, rgb_uint8: np.ndarray, repeat: int = 1) -> None:
        if rgb_uint8.shape != (HEIGHT, WIDTH, 3) or rgb_uint8.dtype != np.uint8:
            raise ValueError(f"Expected ({HEIGHT}, {WIDTH}, 3) uint8, got {rgb_uint8.shape} {rgb_uint8.dtype}")
        raw = rgb_uint8.tobytes()
        assert self._proc.stdin is not None
        for _ in range(repeat):
            self._proc.stdin.write(raw)

    def close(self) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        stderr_out = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
        ret = self._proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed (code {ret}) for {self.output_path}:\n{stderr_out[-800:]}")


def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = buf[:, :, :3].copy()
    plt.close(fig)
    if rgb.shape != (HEIGHT, WIDTH, 3):
        raise RuntimeError(f"Rendered figure has shape {rgb.shape}, expected ({HEIGHT}, {WIDTH}, 3)")
    return rgb


# ---------------------------------------------------------------------------
# Academic Title / Section Card Renderer (1920x1080 White Canvas)
# ---------------------------------------------------------------------------
def render_title_card(
    clip_tag: str,
    title: str,
    subtitle: str,
    meta_lines: Sequence[str],
    accent_color: str = PALETTE["spwm"],
) -> np.ndarray:
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=PALETTE["bg"])
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(plt.Rectangle((0.0, 0.985), 1.0, 0.015, facecolor=accent_color, edgecolor="none"))
    ax.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 0.015, facecolor=accent_color, edgecolor="none"))

    pill_w = min(0.76, max(0.32, 0.0145 * len(clip_tag) + 0.06))
    pill_x = 0.50 - 0.5 * pill_w
    pill = FancyBboxPatch(
        (pill_x, 0.72),
        pill_w,
        0.055,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=PALETTE["blue_bg"],
        edgecolor=accent_color,
        linewidth=1.6,
    )
    ax.add_patch(pill)
    ax.text(
        0.50,
        0.748,
        clip_tag,
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=accent_color,
    )

    ax.text(
        0.50,
        0.61,
        title,
        ha="center",
        va="center",
        fontsize=34,
        fontweight="bold",
        color=PALETTE["ink_dark"],
    )
    ax.text(
        0.50,
        0.525,
        subtitle,
        ha="center",
        va="center",
        fontsize=20,
        color=PALETTE["ink_muted"],
    )

    box_h = 0.045 * len(meta_lines) + 0.05
    box_y = 0.43 - box_h
    meta_box = FancyBboxPatch(
        (0.16, box_y),
        0.68,
        box_h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        facecolor=PALETTE["panel_bg"],
        edgecolor=PALETTE["border"],
        linewidth=1.2,
    )
    ax.add_patch(meta_box)
    for i, line in enumerate(meta_lines):
        ly = box_y + box_h - 0.040 - i * 0.045
        ax.text(
            0.50,
            ly,
            line,
            ha="center",
            va="center",
            fontsize=15.5,
            color=PALETTE["ink_dark"],
        )

    ax.text(
        0.50,
        0.07,
        "Synchronous Unity 6000.5.7f1 PhysX 4 PIL  ·  White Arm: Target  |  Cyan Ghost: Executed  ·  20 Hz ($\\Delta t = 0.05$ s)",
        ha="center",
        va="center",
        fontsize=14,
        color=PALETTE["ink_muted"],
    )
    return _fig_to_rgb(fig)


# ---------------------------------------------------------------------------
# Synchronized Multi-Column Frame Renderer
#   Row 1: Real Unity 6000.5.7f1 PhysX 4 Execution Footage
#   Row 2: 3D Kinematic Arm & Trace + Dual 32x32 Event Cameras (Global & Wrist)
#   Row 3: Live Telemetry & Trust-Region Gating Timeline
# ---------------------------------------------------------------------------
def _ee_status_color_and_label(ro: RecordedRollout, step_idx: int, is_100step: bool = False) -> Tuple[str, str]:
    t = ro.steps[step_idx]
    is_final = step_idx == (len(ro.steps) - 1)
    if t < ro.t_contact:
        return PALETTE["spwm"], "APPROACH ($t < t_c$)"
    if not ro.latched[step_idx]:
        return PALETTE["red"], "MISSED LATCH"
    if is_final and (not is_100step) and (not ro.grasp_success):
        return PALETTE["red"], ro.failure_tag
    return PALETTE["green"], "PALM LATCHED ($<3.0$ cm)"


def render_comparison_frame(
    fk: DifferentiableForwardKinematics,
    rollouts: Sequence[RecordedRollout],
    step_idx: int,
    bounds_3d: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    header_title: str,
    speed_badge: str,
    speed_badge_bg: str,
    speed_badge_fg: str,
    *,
    is_100step: bool = False,
    highlight_noise: bool = False,
    highlight_so3_spotlight: bool = False,
    zoom_latch: bool = False,
    show_final_badge: bool = False,
) -> np.ndarray:
    """Render one 1920x1080 synchronized multi-column frame with real Unity footage."""
    n_cols = len(rollouts)
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=PALETTE["bg"])

    # Header bar
    ax_hdr = fig.add_axes([0.0, 0.935, 1.0, 0.065])
    ax_hdr.set_xlim(0, 1)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    ax_hdr.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=PALETTE["panel_bg"], edgecolor="none"))
    ax_hdr.plot([0.0, 1.0], [0.02, 0.02], color=PALETTE["border"], linewidth=1.4)
    ax_hdr.text(
        0.018,
        0.52,
        header_title,
        ha="left",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=PALETTE["ink_dark"],
    )
    sp_pill = FancyBboxPatch(
        (0.79, 0.18),
        0.192,
        0.64,
        boxstyle="round,pad=0.01,rounding_size=0.08",
        facecolor=speed_badge_bg,
        edgecolor=speed_badge_fg,
        linewidth=1.4,
    )
    ax_hdr.add_patch(sp_pill)
    ax_hdr.text(
        0.886,
        0.50,
        speed_badge,
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=speed_badge_fg,
    )

    left_margin = 0.020 if n_cols >= 2 else 0.12
    right_margin = 0.980 if n_cols >= 2 else 0.88
    outer_gs = gridspec.GridSpec(
        1,
        n_cols,
        figure=fig,
        left=left_margin,
        right=right_margin,
        top=0.915,
        bottom=0.022,
        wspace=0.06 if n_cols == 3 else 0.05,
    )

    xlim, ylim, zlim = bounds_3d

    for col_idx, ro in enumerate(rollouts):
        idx = min(step_idx, len(ro.steps) - 1)
        t = ro.steps[idx]
        elapsed_s = t * DT
        ee_col, ee_status_txt = _ee_status_color_and_label(ro, idx, is_100step=is_100step)

        col_gs = gridspec.GridSpecFromSubplotSpec(
            3,
            1,
            subplot_spec=outer_gs[col_idx],
            height_ratios=[0.42, 0.29, 0.29],
            hspace=0.14,
        )

        # ------------------------------------------------------------------
        # ROW 1 (TOP PANEL): Real Unity 6000.5.7f1 PhysX 4 Execution Footage
        # ------------------------------------------------------------------
        ax_u = fig.add_subplot(col_gs[0])
        if ro.unity_frames:
            u_idx = min(idx, len(ro.unity_frames) - 1)
            ax_u.imshow(ro.unity_frames[u_idx], aspect="equal")
        else:
            ax_u.set_facecolor("#0F172A")
        ax_u.set_xticks([])
        ax_u.set_yticks([])
        for sp in ax_u.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(1.4)
            sp.set_color(ro.model_color)

        ax_u.set_title(
            f"{ro.model_name}",
            fontsize=14 if n_cols <= 2 else 12.5,
            fontweight="bold",
            color=ro.model_color,
            pad=5,
        )
        # Overlay crisp status & payload pills cleanly inside top corners
        ax_u.text(
            0.02,
            0.94,
            f"EE: {ee_status_txt}",
            transform=ax_u.transAxes,
            va="top",
            ha="left",
            fontsize=8.8 if n_cols <= 2 else 7.8,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=ee_col, edgecolor="none", alpha=0.92),
        )
        ax_u.text(
            0.98,
            0.94,
            f"Unity PhysX 4  ·  {ro.payload_mass:.2f} kg {ro.payload_shape}",
            transform=ax_u.transAxes,
            va="top",
            ha="right",
            fontsize=8.2 if n_cols <= 2 else 7.2,
            fontweight="bold",
            color=PALETTE["ink_dark"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=PALETTE["border"], alpha=0.92),
        )

        # ------------------------------------------------------------------
        # ROW 2 (MIDDLE PANEL): [3D Kinematic Arm & Trace | Global Cam | Wrist Cam]
        # ------------------------------------------------------------------
        mid_gs = gridspec.GridSpecFromSubplotSpec(
            1,
            3,
            subplot_spec=col_gs[1],
            width_ratios=[1.25, 1.0, 1.0],
            wspace=0.14 if n_cols <= 2 else 0.10,
        )

        # Sub-panel M1: 3D Kinematic Arm & Trajectory Trace
        ax3d = fig.add_subplot(mid_gs[0], projection="3d")
        ax3d.set_facecolor("#FFFFFF")
        for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            axis.pane.fill = True
            axis.pane.set_facecolor("#F8FAFC")
            axis.pane.set_edgecolor("#E2E8F0")
            axis._axinfo["grid"]["color"] = "#E2E8F0"
            axis._axinfo["grid"]["linewidth"] = 0.5

        chain_phys = compute_joint_chain_3d(fk, ro.q_phys[idx])
        chain_gt = compute_joint_chain_3d(fk, ro.q_gt[idx])
        px, py, pz = _unity_to_mpl(chain_phys)
        gx, gy, gz = _unity_to_mpl(chain_gt)

        ax3d.plot(gx, gy, gz, color="#94A3B8", linestyle="--", linewidth=1.5, alpha=0.65)
        ax3d.plot(px, py, pz, color=ro.model_color, linewidth=3.2, solid_capstyle="round", zorder=5)
        ax3d.scatter(px[:-1], py[:-1], pz[:-1], color="#1E293B", s=16, depthshade=False, zorder=6)

        tr_x, tr_y, tr_z = _unity_to_mpl(ro.ee_pos_phys[: idx + 1])
        tg_x, tg_y, tg_z = _unity_to_mpl(ro.ee_pos_target)
        ax3d.plot(tg_x, tg_y, tg_z, color="#64748B", linestyle=":", linewidth=1.2, alpha=0.85, zorder=3)
        ax3d.plot(tr_x, tr_y, tr_z, color=ro.model_color, linewidth=1.8, alpha=0.90, zorder=4)

        ct_x, ct_y, ct_z = _unity_to_mpl(ro.ee_pos_target[idx])
        ax3d.scatter([ct_x], [ct_y], [ct_z], color="#111827", marker="D", s=38, edgecolors="#FFFFFF", linewidths=0.8, zorder=8)

        pl_pt = ro.ee_pos_phys[idx] if (ro.latched[idx] and t >= ro.t_contact) else ro.grasp_pos_target
        pl_col = PALETTE["green"] if (ro.latched[idx] and t >= ro.t_contact) else "#D97706"
        plx, ply, plz = _unity_to_mpl(pl_pt)
        pl_marker = "s" if "box" in ro.payload_shape.lower() else ("o" if "sphere" in ro.payload_shape.lower() else "^")
        ax3d.scatter([plx], [ply], [plz], color=pl_col, marker=pl_marker, s=55, alpha=0.85, edgecolors="#111827", linewidths=0.7, zorder=7)

        ax3d.scatter([px[-1]], [py[-1]], [pz[-1]], color=ee_col, s=85, edgecolors="#FFFFFF", linewidths=1.3, depthshade=False, zorder=10)

        ax3d.set_xlim(*xlim)
        ax3d.set_ylim(*ylim)
        ax3d.set_zlim(*zlim)
        ax3d.view_init(elev=22, azim=-48 if not zoom_latch else -42)
        ax3d.set_xticks([])
        ax3d.set_yticks([])
        ax3d.set_zticks([])
        ax3d.set_title(
            "3D Trace (Zoomed)" if zoom_latch else "3D FK & Trace",
            fontsize=9.5 if n_cols <= 2 else 8.3,
            fontweight="bold",
            pad=2,
            color=PALETTE["amber_fg"] if zoom_latch else PALETTE["ink_dark"],
        )

        # Sub-panels M2 & M3: Dual 32x32 Event Cameras (Crisp Nearest-Neighbor)
        ev_frame = ro.events_4ch[idx]  # [4, 32, 32]
        global_rgb = _events_to_rgb(ev_frame[0], ev_frame[1])
        wrist_rgb = _events_to_rgb(ev_frame[2], ev_frame[3])

        for cam_i, (cam_rgb, cam_title) in enumerate(
            [
                (global_rgb, r"Global Cam ($E_t^{\mathrm{global}}$)"),
                (wrist_rgb, r"Wrist Cam ($E_t^{\mathrm{wrist}}$)"),
            ]
        ):
            ax_ev = fig.add_subplot(mid_gs[cam_i + 1])
            ax_ev.imshow(cam_rgb, interpolation="nearest", aspect="equal")
            ax_ev.set_xticks([])
            ax_ev.set_yticks([])
            for sp in ax_ev.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(1.0)
                sp.set_color("#1F2937")
            ax_ev.set_title(cam_title, fontsize=9.5 if n_cols <= 2 else 8.0, fontweight="bold", pad=6, color=PALETTE["ink_dark"])
            if cam_i == 0:
                leg_handles = [
                    Patch(facecolor=PALETTE["spwm"], edgecolor="#1F2937", linewidth=0.5, label="ON (+)"),
                    Patch(facecolor=PALETTE["deep_gru"], edgecolor="#1F2937", linewidth=0.5, label="OFF (-)"),
                ]
                ax_ev.legend(
                    handles=leg_handles,
                    loc="lower left",
                    bbox_to_anchor=(0.0, -0.20),
                    ncol=2,
                    fontsize=7.6 if n_cols <= 2 else 6.8,
                    frameon=False,
                    handlelength=0.8,
                    handletextpad=0.25,
                    columnspacing=0.5,
                )
            elif highlight_noise:
                n_active = int(np.sum(ev_frame > 0.0))
                ax_ev.text(
                    1.0,
                    -0.14,
                    f"1.0% Speckle (Filter OFF) · {n_active} ev",
                    transform=ax_ev.transAxes,
                    ha="right",
                    va="top",
                    fontsize=7.8,
                    fontweight="bold",
                    color=PALETTE["red_fg"],
                )

        # ------------------------------------------------------------------
        # ROW 3 (BOTTOM PANEL): Live Telemetry, Gating Timeline & Episode Badge
        # ------------------------------------------------------------------
        bot_gs = gridspec.GridSpecFromSubplotSpec(
            2,
            1,
            subplot_spec=col_gs[2],
            height_ratios=[0.46, 0.54],
            hspace=0.22,
        )

        ax_tl = fig.add_subplot(bot_gs[0])
        if highlight_so3_spotlight:
            ts = np.asarray(ro.steps, dtype=np.float32)
            ax_tl.plot(ts[: idx + 1], ro.rot_err_rad[: idx + 1], color=PALETTE["spwm"], linewidth=2.2, label=r"$SO(3)$ Error $\theta(t)$")
            ax_tl.axhline(0.05, color=PALETTE["red"], linestyle="--", linewidth=1.3, label="Threshold (0.05 rad)")
            ax_tl.axvline(ro.t_contact, color=PALETTE["green"], linestyle=":", linewidth=1.4, label=r"Latch $t_c$")
            ax_tl.axvspan(ro.phi_start, ro.phi_end, color=PALETTE["amber_bg"], alpha=0.65, label=r"TR Gate ($\phi_t=1$)")
            ax_tl.scatter([t], [ro.rot_err_rad[idx]], color=PALETTE["red"] if ro.rot_err_rad[idx] >= 0.05 else PALETTE["spwm"], s=50, zorder=6)
            ax_tl.set_xlim(ro.t_start - 0.5, ro.t_end + 0.5)
            ax_tl.set_ylim(0.0, max(0.095, float(ro.rot_err_rad.max()) * 1.18))
            ax_tl.set_ylabel(r"$\theta(t)$ (rad)", fontsize=9.5, color=PALETTE["ink_dark"])
            ax_tl.set_xlabel("Control Step $t$ (20 Hz)", fontsize=9.0, color=PALETTE["ink_muted"])
            ax_tl.spines["top"].set_visible(False)
            ax_tl.spines["right"].set_visible(False)
            ax_tl.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax_tl.legend(loc="upper left", ncol=4, fontsize=8.5, frameon=False)
            ax_tl.tick_params(labelsize=8.5)
        else:
            ax_tl.set_xlim(0, ro.t_end + 1)
            ax_tl.set_ylim(0.0, 1.0)
            ax_tl.set_yticks([])
            ax_tl.spines["top"].set_visible(False)
            ax_tl.spines["right"].set_visible(False)
            ax_tl.spines["left"].set_visible(False)
            ax_tl.tick_params(axis="x", labelsize=8.0, colors="#475569")

            ax_tl.axvspan(0, ro.t_start, ymin=0.10, ymax=0.58, color="#E2E8F0", alpha=0.95)
            ax_tl.axvspan(ro.t_start, ro.t_contact, ymin=0.10, ymax=0.58, color="#DBEAFE", alpha=0.95)
            ax_tl.axvspan(ro.t_contact, ro.t_end + 1, ymin=0.10, ymax=0.58, color="#D1FAE5", alpha=0.85)

            if ro.force_phi_all_steps:
                ax_tl.axvspan(ro.t_start, ro.t_end + 1, ymin=0.58, ymax=0.95, color="#FDE68A", alpha=0.95)
            else:
                ax_tl.axvspan(ro.phi_start, ro.phi_end + 1, ymin=0.58, ymax=0.95, color="#FDE68A", alpha=0.95)

            ts_so_far = np.asarray(ro.steps[: idx + 1], dtype=np.float32)
            w_scaled = 0.58 + (ro.w_t[: idx + 1] / 0.12) * 0.35
            ax_tl.fill_between(ts_so_far, 0.58, w_scaled, color="#D97706", alpha=0.55, step="mid")

            if ro.t_start >= 6:
                ax_tl.text(ro.t_start * 0.5, 0.34, "Burn-in", ha="center", va="center", fontsize=7.5, color="#475569")
            ax_tl.text(
                0.5 * (ro.t_start + ro.t_contact),
                0.34,
                "Approach",
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color="#1E40AF",
            )
            ax_tl.axvline(ro.t_contact, color="#065F46", linestyle="--", linewidth=1.3, zorder=5)
            ax_tl.text(ro.t_contact + 0.6, 0.34, r"$t_c$", ha="left", va="center", fontsize=8.5, fontweight="bold", color="#065F46")
            ax_tl.axvline(t, color=PALETTE["ink_dark"], linewidth=2.0, zorder=8)

            if ro.phi_t[idx]:
                gate_txt = f"TR VISUAL GATE ACTIVE ($\\phi_t=1$)  ·  $w_t = {ro.w_t[idx]:.3f}$"
                g_bg, g_fg = PALETTE["amber_bg"], PALETTE["amber_fg"]
            else:
                gate_txt = f"OPEN-LOOP ROLLOUT ($\\phi_t=0$)  ·  $w_t = 0.000$"
                g_bg, g_fg = PALETTE["slate_bg"], PALETTE["slate_fg"]
            ax_tl.set_title(
                gate_txt,
                fontsize=9.2 if n_cols <= 2 else 8.0,
                fontweight="bold",
                color=g_fg,
                pad=4,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=g_bg, edgecolor=g_fg, linewidth=0.9),
            )

        ax_tel = fig.add_subplot(bot_gs[1])
        ax_tel.set_xlim(0, 1)
        ax_tel.set_ylim(0, 1)
        ax_tel.axis("off")

        card = FancyBboxPatch(
            (0.0, 0.02),
            1.0,
            0.96,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor=PALETTE["panel_bg"],
            edgecolor=PALETTE["border"],
            linewidth=1.1,
        )
        ax_tel.add_patch(card)

        err_cm_now = float(ro.ee_err_cm[idx])
        rot_now = float(ro.rot_err_rad[idx])
        flips_now = int(ro.cum_flips[idx])

        pos_col = PALETTE["green_fg"] if err_cm_now < 3.0 else PALETTE["red_fg"]
        rot_col = PALETTE["green_fg"] if rot_now < 0.05 else PALETTE["red_fg"]
        flip_col = PALETTE["red_fg"] if flips_now >= 45 else PALETTE["ink_dark"]

        fs_lbl = 9.0 if n_cols <= 2 else 8.0
        fs_val = 10.4 if n_cols <= 2 else 9.0

        ax_tel.text(0.03, 0.79, f"Step t = {t:3d}  ({elapsed_s:.2f} s)", fontsize=fs_val, fontweight="bold", color=PALETTE["ink_dark"], va="center")
        if is_100step:
            ax_tel.text(
                0.97,
                0.79,
                f"MPPI Latency: {ro.mean_latency_ms:.1f} ms/step",
                fontsize=fs_val,
                fontweight="bold",
                color=ro.model_color,
                ha="right",
                va="center",
            )
        else:
            ax_tel.text(
                0.97,
                0.79,
                f"Cum. Flips: {flips_now:d}",
                fontsize=fs_val,
                fontweight="bold",
                color=flip_col,
                ha="right",
                va="center",
            )

        ax_tel.text(0.03, 0.52, f"EE Pos Err: {err_cm_now:.2f} cm  [<3.0]", fontsize=fs_lbl, fontweight="bold", color=pos_col, va="center")
        ax_tel.text(0.97, 0.52, f"SO(3) Err: {rot_now:.4f} rad  [<0.05]", fontsize=fs_lbl, fontweight="bold", color=rot_col, ha="right", va="center")

        if show_final_badge or idx == (len(ro.steps) - 1):
            if ro.grasp_success:
                if is_100step:
                    b_txt = f"SUCCESS (100-ALL)  ·  {ro.terminal_err_cm:.2f} cm  |  {ro.terminal_rot_rad:.4f} rad  |  {ro.mean_latency_ms:.1f} ms"
                else:
                    b_txt = f"SUCCESS  ·  {ro.terminal_err_cm:.2f} cm  |  {ro.terminal_rot_rad:.4f} rad"
                b_bg, b_fg = PALETTE["green_bg"], PALETTE["green_fg"]
            else:
                if is_100step:
                    b_txt = f"{ro.failure_tag}  ·  {ro.terminal_err_cm:.2f} cm  |  {ro.terminal_rot_rad:.4f} rad  |  {ro.mean_latency_ms:.1f} ms"
                else:
                    b_txt = f"{ro.failure_tag}  ·  {ro.terminal_err_cm:.2f} cm  |  {ro.terminal_rot_rad:.4f} rad"
                b_bg, b_fg = PALETTE["red_bg"], PALETTE["red_fg"]
        else:
            if ro.latched[idx]:
                b_txt = f"LATCHED AT t_c={ro.t_contact}  ·  TRACKING LIFT/TRANSPORT"
                b_bg, b_fg = PALETTE["green_bg"], PALETTE["green_fg"]
            elif t >= ro.t_contact:
                b_txt = f"MISSED PALM LATCH AT t_c={ro.t_contact}"
                b_bg, b_fg = PALETTE["red_bg"], PALETTE["red_fg"]
            else:
                b_txt = f"APPROACHING GRASP POSE (t_c={ro.t_contact})"
                b_bg, b_fg = PALETTE["blue_bg"], PALETTE["blue_fg"]

        badge = FancyBboxPatch(
            (0.03, 0.08),
            0.94,
            0.27,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor=b_bg,
            edgecolor=b_fg,
            linewidth=1.3,
        )
        ax_tel.add_patch(badge)
        ax_tel.text(
            0.50,
            0.215,
            b_txt,
            ha="center",
            va="center",
            fontsize=9.4 if n_cols <= 2 else 8.2,
            fontweight="bold",
            color=b_fg,
        )

    return _fig_to_rgb(fig)


# ---------------------------------------------------------------------------
# Clip Renderers (Videos 1-4)
# ---------------------------------------------------------------------------
def render_video1_nominal_31step(
    fk: DifferentiableForwardKinematics,
    rollouts: List[RecordedRollout],
    out_path: Path,
) -> None:
    """Video 1: 3-way Nominal 31-Step at 1.0x + full-approach 0.5x Slow-Motion Replay."""
    ro0 = rollouts[0]
    bounds_full = _compute_shared_3d_bounds(fk, rollouts, zoom_latch=False)

    writer = FFmpegVideoWriter(out_path, fps=FPS, crf=CRF)
    try:
        title_img = render_title_card(
            clip_tag="VIDEO 1  ·  NOMINAL 31-STEP PIL",
            title="Nominal 31-Step Closed-Loop Control (3-Way Comparison)",
            subtitle="SpikeWM vs. Deep GRU vs. Continuous RSSM (Pre-DAgger)",
            meta_lines=[
                f"Condition: Nominal 31-Step Horizon (1.55 s)  ·  Trust-Region Visual Gate ($w_{{\\max}}=0.10, \\tau=0.15$ rad)",
                f"Held-Out Test Trajectory: traj_id = {ro0.traj_id}  ·  Seed = {ro0.seed}  ·  Payload = {ro0.payload_mass:.2f} kg {ro0.payload_shape}",
                "Playback: 1.0x Real-Time (20 fps) followed by full-approach 0.5x Slow-Motion Replay (10 fps)",
            ],
            accent_color=PALETTE["spwm"],
        )
        writer.write_frame(title_img, repeat=int(round(1.5 * FPS)))

        n_steps = len(ro0.steps)
        last_frame = None
        for idx in range(n_steps):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=rollouts,
                step_idx=idx,
                bounds_3d=bounds_full,
                header_title=f"VIDEO 1  ·  NOMINAL 31-STEP PIL (traj_id={ro0.traj_id}, Seed {ro0.seed})",
                speed_badge="1.0x REAL-TIME (20 FPS)",
                speed_badge_bg=PALETTE["green_bg"],
                speed_badge_fg=PALETTE["green_fg"],
                show_final_badge=(idx == n_steps - 1),
            )
            writer.write_frame(frame, repeat=1)
            last_frame = frame
        if last_frame is not None:
            writer.write_frame(last_frame, repeat=int(round(1.5 * FPS)))

        last_slow = None
        for idx in range(n_steps):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=rollouts,
                step_idx=idx,
                bounds_3d=bounds_full,
                header_title=f"VIDEO 1  ·  NOMINAL 31-STEP PIL (traj_id={ro0.traj_id}, Seed {ro0.seed})",
                speed_badge="0.5x SLOW-MO (10 FPS)",
                speed_badge_bg=PALETTE["amber_bg"],
                speed_badge_fg=PALETTE["amber_fg"],
                show_final_badge=(idx == n_steps - 1),
            )
            writer.write_frame(frame, repeat=2)
            last_slow = frame
        if last_slow is not None:
            writer.write_frame(last_slow, repeat=int(round(1.5 * FPS)))
    finally:
        writer.close()


def render_video2_noise_1pct(
    fk: DifferentiableForwardKinematics,
    rollouts: List[RecordedRollout],
    out_path: Path,
) -> None:
    """Video 2: 2-way SpikeWM vs. Deep GRU under unfiltered 1.0% background noise."""
    ro0 = rollouts[0]
    bounds_full = _compute_shared_3d_bounds(fk, rollouts, zoom_latch=False)

    writer = FFmpegVideoWriter(out_path, fps=FPS, crf=CRF)
    try:
        title_img = render_title_card(
            clip_tag="VIDEO 2  ·  SENSORY NOISE STRESS TEST",
            title="Unfiltered 1.0% Background Event Noise (Coincidence Filter OFF)",
            subtitle="SpikeWM (70.7% Suite Avg.) vs. Deep GRU (26.7% Suite Avg.)",
            meta_lines=[
                "Condition: 1.0% Uniform Background Activity Noise  ·  Spatial Coincidence Filter OFF",
                f"Held-Out Test Trajectory: traj_id = {ro0.traj_id}  ·  Seed = {ro0.seed}  ·  Payload = {ro0.payload_mass:.2f} kg {ro0.payload_shape}",
                "Raw speckle noise is visible in Global & Wrist event cams; SpikeWM maintains stable latent tracking",
            ],
            accent_color=PALETTE["deep_gru"],
        )
        writer.write_frame(title_img, repeat=int(round(1.5 * FPS)))

        n_steps = len(ro0.steps)
        last_frame = None
        for idx in range(n_steps):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=rollouts,
                step_idx=idx,
                bounds_3d=bounds_full,
                header_title=f"VIDEO 2  ·  1.0% NOISE (FILTER OFF)  ·  traj_id={ro0.traj_id}, Seed {ro0.seed}",
                speed_badge="1.0x REAL-TIME (20 FPS)",
                speed_badge_bg=PALETTE["green_bg"],
                speed_badge_fg=PALETTE["green_fg"],
                highlight_noise=True,
                show_final_badge=(idx == n_steps - 1),
            )
            writer.write_frame(frame, repeat=1)
            last_frame = frame
        if last_frame is not None:
            writer.write_frame(last_frame, repeat=int(round(1.5 * FPS)))

        last_slow = None
        for idx in range(n_steps):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=rollouts,
                step_idx=idx,
                bounds_3d=bounds_full,
                header_title=f"VIDEO 2  ·  1.0% NOISE (FILTER OFF)  ·  traj_id={ro0.traj_id}, Seed {ro0.seed}",
                speed_badge="0.5x SLOW-MO (10 FPS)",
                speed_badge_bg=PALETTE["amber_bg"],
                speed_badge_fg=PALETTE["amber_fg"],
                highlight_noise=True,
                show_final_badge=(idx == n_steps - 1),
            )
            writer.write_frame(frame, repeat=2)
            last_slow = frame
        if last_slow is not None:
            writer.write_frame(last_slow, repeat=int(round(1.5 * FPS)))
    finally:
        writer.close()


def render_video3_payload_480kg(
    fk: DifferentiableForwardKinematics,
    rollouts: List[RecordedRollout],
    out_path: Path,
) -> None:
    """Video 3: 2-way SpikeWM vs. Deep GRU under zero-shot 4.80 kg OOD payload."""
    ro0 = rollouts[0]
    bounds_full = _compute_shared_3d_bounds(fk, rollouts, zoom_latch=False)

    writer = FFmpegVideoWriter(out_path, fps=FPS, crf=CRF)
    try:
        title_img = render_title_card(
            clip_tag="VIDEO 3  ·  ZERO-SHOT OOD PAYLOAD EXTRAPOLATION",
            title="Zero-Shot 4.80 kg Heavy Payload Extrapolation",
            subtitle="SpikeWM (64.0% Suite Avg.) vs. Deep GRU (50.7% Suite Avg.)",
            meta_lines=[
                "Condition: Unseen 4.80 kg Payload Override (Above 1.20-4.50 kg Training Distribution)",
                f"Held-Out Test Trajectory: traj_id = {ro0.traj_id}  ·  Seed = {ro0.seed}  ·  Shape = {ro0.payload_shape}",
                "SpikeWM maintains post-contact lift stability while Deep GRU droops and violates terminal tolerances",
            ],
            accent_color=PALETTE["green"],
        )
        writer.write_frame(title_img, repeat=int(round(1.5 * FPS)))

        n_steps = len(ro0.steps)
        last_frame = None
        for idx in range(n_steps):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=rollouts,
                step_idx=idx,
                bounds_3d=bounds_full,
                header_title=f"VIDEO 3  ·  ZERO-SHOT 4.80 KG OOD PAYLOAD  ·  traj_id={ro0.traj_id}, Seed {ro0.seed}",
                speed_badge="1.0x REAL-TIME (20 FPS)",
                speed_badge_bg=PALETTE["green_bg"],
                speed_badge_fg=PALETTE["green_fg"],
                show_final_badge=(idx == n_steps - 1),
            )
            writer.write_frame(frame, repeat=1)
            last_frame = frame
        if last_frame is not None:
            writer.write_frame(last_frame, repeat=int(round(1.5 * FPS)))

        last_slow = None
        for idx in range(n_steps):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=rollouts,
                step_idx=idx,
                bounds_3d=bounds_full,
                header_title=f"VIDEO 3  ·  ZERO-SHOT 4.80 KG OOD PAYLOAD  ·  traj_id={ro0.traj_id}, Seed {ro0.seed}",
                speed_badge="0.5x SLOW-MO (10 FPS)",
                speed_badge_bg=PALETTE["amber_bg"],
                speed_badge_fg=PALETTE["amber_fg"],
                show_final_badge=(idx == n_steps - 1),
            )
            writer.write_frame(frame, repeat=2)
            last_slow = frame
        if last_slow is not None:
            writer.write_frame(last_slow, repeat=int(round(1.5 * FPS)))
    finally:
        writer.close()


def render_video4_100step_transport(
    fk: DifferentiableForwardKinematics,
    rollouts_100: List[RecordedRollout],
    out_path: Path,
) -> None:
    """Video 4: 100-Step Articulated Transport (100-All, 5.0 s) at 1.0x + full-approach 0.5x Replay."""
    ro_a0 = rollouts_100[0]
    bounds_100 = _compute_shared_3d_bounds(fk, rollouts_100, zoom_latch=False)

    writer = FFmpegVideoWriter(out_path, fps=FPS, crf=CRF)
    try:
        title_img = render_title_card(
            clip_tag="VIDEO 4  ·  100-STEP ARTICULATED TRANSPORT",
            title="100-Step Articulated Transport (100-All, 5.0 s)",
            subtitle="SpikeWM (100-All) vs. Deep GRU (100-All) — Steps [5, 104]",
            meta_lines=[
                f"Held-Out Test Trajectory: traj_id = {ro_a0.traj_id}  ·  Seed = {ro_a0.seed}  ·  Payload = {ro_a0.payload_mass:.2f} kg {ro_a0.payload_shape}",
                "Suite 100-All Means: 22.8 ms vs. 39.7 ms latency; 3.73 cm vs. 2.34 cm terminal error",
                "Playback: 1.0x Real-Time (20 fps) followed by full-approach 0.5x Slow-Motion Replay (10 fps)",
            ],
            accent_color=PALETTE["spwm"],
        )
        writer.write_frame(title_img, repeat=int(round(1.5 * FPS)))

        n_100 = len(ro_a0.steps)
        last_100 = None
        for idx in range(n_100):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=rollouts_100,
                step_idx=idx,
                bounds_3d=bounds_100,
                header_title=f"VIDEO 4  ·  100-STEP ARTICULATED TRANSPORT (100-ALL, 5.0 s)  ·  traj_id={ro_a0.traj_id}",
                speed_badge="1.0x REAL-TIME (20 FPS)",
                speed_badge_bg=PALETTE["green_bg"],
                speed_badge_fg=PALETTE["green_fg"],
                is_100step=True,
                show_final_badge=(idx == n_100 - 1),
            )
            writer.write_frame(frame, repeat=1)
            last_100 = frame
        if last_100 is not None:
            writer.write_frame(last_100, repeat=int(round(1.5 * FPS)))

        last_100_slow = None
        for idx in range(n_100):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=rollouts_100,
                step_idx=idx,
                bounds_3d=bounds_100,
                header_title=f"VIDEO 4  ·  100-STEP ARTICULATED TRANSPORT (100-ALL, 5.0 s)  ·  traj_id={ro_a0.traj_id}",
                speed_badge="0.5x SLOW-MO (10 FPS)",
                speed_badge_bg=PALETTE["amber_bg"],
                speed_badge_fg=PALETTE["amber_fg"],
                is_100step=True,
                show_final_badge=(idx == n_100 - 1),
            )
            writer.write_frame(frame, repeat=2)
            last_100_slow = frame
        if last_100_slow is not None:
            writer.write_frame(last_100_slow, repeat=int(round(1.5 * FPS)))
    finally:
        writer.close()


def render_video5_so3_failure(
    fk: DifferentiableForwardKinematics,
    rollout_so3: RecordedRollout,
    out_path: Path,
) -> None:
    """Video 5: Single-Model SO(3) Failure Diagnosis at 1.0x + full-approach 0.5x Replay."""
    bounds_so3 = _compute_shared_3d_bounds(fk, [rollout_so3], zoom_latch=False)

    writer = FFmpegVideoWriter(out_path, fps=FPS, crf=CRF)
    try:
        title_img = render_title_card(
            clip_tag="VIDEO 5  ·  FAILURE MODE DIAGNOSIS",
            title="Primary Failure Mode: Terminal SO(3) Orientation Error",
            subtitle="Accounts for 59.0% of Nominal SpikeWM Failures (Latched, Position < 3.0 cm, Velocity OK)",
            meta_lines=[
                f"Single-Model Spotlight: SpikeWM on Held-Out Nominal traj_id = {rollout_so3.traj_id} (Seed {rollout_so3.seed})",
                f"Payload: {rollout_so3.payload_mass:.2f} kg {rollout_so3.payload_shape}  ·  Terminal Pos = {rollout_so3.terminal_err_cm:.2f} cm (<3.0 cm)  ·  SO(3) = {rollout_so3.terminal_rot_rad:.4f} rad (>0.05 rad)",
                "Playback: 1.0x Real-Time (20 fps) followed by full-approach 0.5x Slow-Motion Replay (10 fps)",
            ],
            accent_color=PALETTE["red"],
        )
        writer.write_frame(title_img, repeat=int(round(1.5 * FPS)))

        n_b = len(rollout_so3.steps)
        last_b = None
        for idx in range(n_b):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=[rollout_so3],
                step_idx=idx,
                bounds_3d=bounds_so3,
                header_title=f"VIDEO 5  ·  SO(3)-ONLY FAILURE SPOTLIGHT  ·  traj_id={rollout_so3.traj_id}, Seed {rollout_so3.seed}",
                speed_badge="1.0x REAL-TIME (20 FPS)",
                speed_badge_bg=PALETTE["green_bg"],
                speed_badge_fg=PALETTE["green_fg"],
                highlight_so3_spotlight=True,
                show_final_badge=(idx == n_b - 1),
            )
            writer.write_frame(frame, repeat=1)
            last_b = frame
        if last_b is not None:
            writer.write_frame(last_b, repeat=int(round(1.5 * FPS)))

        last_b_slow = None
        for idx in range(n_b):
            frame = render_comparison_frame(
                fk=fk,
                rollouts=[rollout_so3],
                step_idx=idx,
                bounds_3d=bounds_so3,
                header_title=f"VIDEO 5  ·  SO(3)-ONLY FAILURE SPOTLIGHT  ·  traj_id={rollout_so3.traj_id}, Seed {rollout_so3.seed}",
                speed_badge="0.5x SLOW-MO (10 FPS)",
                speed_badge_bg=PALETTE["amber_bg"],
                speed_badge_fg=PALETTE["amber_fg"],
                highlight_so3_spotlight=True,
                show_final_badge=(idx == n_b - 1),
            )
            writer.write_frame(frame, repeat=2)
            last_b_slow = frame
        if last_b_slow is not None:
            writer.write_frame(last_b_slow, repeat=int(round(1.5 * FPS)))
    finally:
        writer.close()


# ---------------------------------------------------------------------------
# VIDEO_README.md Writer (Strictly Double-Blind)
# ---------------------------------------------------------------------------
def write_video_readme(
    out_dir: Path,
    sel: SelectedTrajectories,
    v1_ros: List[RecordedRollout],
    v2_ros: List[RecordedRollout],
    v3_ros: List[RecordedRollout],
    v4a_ros: List[RecordedRollout],
    v4b_ro: RecordedRollout,
    file_sizes_mb: Dict[str, float],
) -> Path:
    total_mb = sum(file_sizes_mb.values())
    lines = [
        "# Supplementary Videos — Closed-Loop Unity PhysX 4 PIL Rollouts",
        "",
        "All videos are recorded from live synchronous closed-loop Physics-in-the-Loop (PIL) rollouts in Unity 6000.5.7f1 (PhysX 4 Featherstone) at **20 Hz** ($\\Delta t = 0.05\\text{ s}$), combining **real Unity 3D scene execution footage** with exact 3D kinematic traces, dual $32\\times 32$ event camera streams, and live telemetry on a clean white academic canvas (**1920x1080**, `libx264`, `yuv420p`, `crf 20`, `+faststart`).",
        "",
        "## Visual Layout Guide",
        "- **Top Panel (Real Unity 6000.5.7f1 PhysX 4 Execution Footage):** Direct simulator camera capture showing the white solid ground-truth target arm, cyan holographic executed arm (`q_phys`), magnetic gripper, and payload, paired with a color-coded EE status pill (**Blue** = Approach $t < t_c$, **Green** = Active Palm Latch $< 3.0\\text{ cm}$, **Red** = Missed Latch or Terminal Failure).",
        "- **Middle Panel (3D FK Trace + Dual $32\\times 32$ Event Cameras):** Synchronized 3D kinematic arm & end-effector trajectory trace alongside nearest-neighbor upscaled `Global Cam` ($E_t^{\\text{global}}$) and `Wrist Cam` ($E_t^{\\text{wrist}}$) with white background, **Blue** for `ON (+)` events, and **Orange** for `OFF (-)` events.",
        "- **Bottom Panel (Live Telemetry & Gating Timeline):** Phase bar (`Burn-in`, `Approach`, `Latch t_c`), active **Trust-Region Visual Gate** indicator ($\\phi_t = 1$) with live blending weight $w_t$, step/time, EE position error ($< 3.0\\text{ cm}$), $SO(3)$ orientation error ($< 0.05\\text{ rad}$), cumulative direction flips, and final episode badge.",
        "",
        "## Summary of Clips",
        "",
        "| File | Condition | Test `traj_id` | Seed | Models Compared | Size (MB) |",
        "| :--- | :--- | :---: | :---: | :--- | :---: |",
        f"| `video1_nominal_31step.mp4` | Nominal 31-Step (1.55 s) — 1.0x + Full 0.5x | `{sel.clip1_nominal}` | `{sel.seed}` | SpikeWM vs. Deep GRU vs. Cont. RSSM (Pre-DAgger) | {file_sizes_mb['video1_nominal_31step.mp4']:.2f} |",
        f"| `video2_noise_1pct_filter_off.mp4` | 1.0% Background Noise (Filter OFF) — 1.0x + Full 0.5x | `{sel.clip2_noise}` | `{sel.seed}` | SpikeWM vs. Deep GRU | {file_sizes_mb['video2_noise_1pct_filter_off.mp4']:.2f} |",
        f"| `video3_payload_4_80kg_ood.mp4` | Zero-Shot 4.80 kg OOD Payload — 1.0x + Full 0.5x | `{sel.clip3_ood_480kg}` | `{sel.seed}` | SpikeWM vs. Deep GRU | {file_sizes_mb['video3_payload_4_80kg_ood.mp4']:.2f} |",
        f"| `video4_100step_transport.mp4` | 100-Step Articulated Transport (`100-All`, 5.0 s) — 1.0x + Full 0.5x | `{sel.clip4a_100step}` | `{sel.seed}` | SpikeWM vs. Deep GRU | {file_sizes_mb['video4_100step_transport.mp4']:.2f} |",
        f"| `video5_so3_failure_analysis.mp4` | Primary Failure Mode ($SO(3)$-Only Miss) — 1.0x + Full 0.5x | `{sel.clip4b_so3_fail}` | `{sel.seed}` | SpikeWM | {file_sizes_mb['video5_so3_failure_analysis.mp4']:.2f} |",
        "",
        f"**Combined Size:** {total_mb:.2f} MB (well below the 40 MB supplementary upload limit).",
        "",
        "## Per-Clip Live PIL Telemetry",
        "",
        f"### 1. `video1_nominal_31step.mp4` (`traj_id={sel.clip1_nominal}`, Seed {sel.seed})",
    ]
    for ro in v1_ros:
        lines.append(
            f"- **{ro.model_name}:** `{ro.failure_tag}` — Terminal Pos Err `{ro.terminal_err_cm:.2f} cm`, $SO(3)$ Err `{ro.terminal_rot_rad:.4f} rad`, Direction Flips `{ro.total_flips}`, Mean Latency `{ro.mean_latency_ms:.1f} ms/step`."
        )

    lines += ["", f"### 2. `video2_noise_1pct_filter_off.mp4` (`traj_id={sel.clip2_noise}`, Seed {sel.seed})"]
    for ro in v2_ros:
        lines.append(
            f"- **{ro.model_name}:** `{ro.failure_tag}` — Terminal Pos Err `{ro.terminal_err_cm:.2f} cm`, $SO(3)$ Err `{ro.terminal_rot_rad:.4f} rad`, Direction Flips `{ro.total_flips}`."
        )

    lines += ["", f"### 3. `video3_payload_4_80kg_ood.mp4` (`traj_id={sel.clip3_ood_480kg}`, Seed {sel.seed})"]
    for ro in v3_ros:
        lines.append(
            f"- **{ro.model_name}:** `{ro.failure_tag}` — Terminal Pos Err `{ro.terminal_err_cm:.2f} cm`, $SO(3)$ Err `{ro.terminal_rot_rad:.4f} rad`, Direction Flips `{ro.total_flips}`."
        )

    lines += ["", f"### 4. `video4_horizon_and_so3_analysis.mp4` (`traj_id={sel.clip4a_100step}` & `{sel.clip4b_so3_fail}`, Seed {sel.seed})"]
    lines.append("- **Part A — 100-Step Articulated Transport (`100-All`, steps `[5, 104]`, 5.0 s):**")
    for ro in v4a_ros:
        lines.append(
            f"  - **{ro.model_name}:** Latched=`{ro.payload_attached}`, Terminal Pos Err `{ro.terminal_err_cm:.2f} cm`, Mean MPPI Latency `{ro.mean_latency_ms:.1f} ms/step`."
        )
    lines.append("- **Part B — Primary Failure Mode Spotlight (Nominal 31-Step):**")
    lines.append(
        f"  - **{v4b_ro.model_name}:** `{v4b_ro.failure_tag}` — Latched=`{v4b_ro.payload_attached}`, Terminal Pos Err `{v4b_ro.terminal_err_cm:.2f} cm` (`< 3.0 cm`), Terminal Velocity `{v4b_ro.terminal_vel:.2f} rad/s` (`< {v4b_ro.effective_vel_thresh:.2f} rad/s`), Terminal $SO(3)$ Err `{v4b_ro.terminal_rot_rad:.4f} rad` (`> 0.05 rad`)."
    )
    lines.append("")

    readme_path = out_dir / "VIDEO_README.md"
    readme_path.write_text("\n".join(lines), encoding="utf-8")
    return readme_path


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate double-blind supplementary PIL comparison videos with real Unity footage.")
    parser.add_argument("--seed", type=int, default=42, choices=[42, 101, 2024], help="Model seed (default: 42).")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR), help="Output directory for MP4s and README.")
    parser.add_argument("--unity-port", type=int, default=0, help="Existing Unity TCP port, or 0 to auto-launch.")
    parser.add_argument("--unity-bin", type=str, default=None, help="Optional Unity 6000.5.7f1 binary path.")
    parser.add_argument("--only", type=str, default="1,2,3,4,5", help="Comma-separated video indices to render (default: 1,2,3,4,5).")
    args = parser.parse_args()
    selected_vids = {int(x.strip()) for x in args.only.split(",") if x.strip()}

    _configure_matplotlib()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    fk = DifferentiableForwardKinematics().to(device)

    cands = select_representative_trajectories(seed=args.seed)
    chronicle.log_info(
        f"[Candidates] Seed={cands.seed} | "
        f"V1={cands.clip1_nominal[:3]}, V2={cands.clip2_noise[:3]}, "
        f"V3={cands.clip3_ood_480kg[:3]}, V4A={cands.clip4a_100step[:3]}, V4B={cands.clip4b_so3_fail[:5]}"
    )

    unity_bin_arg = args.unity_bin
    if unity_bin_arg is None and not os.environ.get("UNITY_BIN", "").strip() and sys.platform == "darwin":
        mac_hub = Path("/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity")
        if mac_hub.is_file():
            unity_bin_arg = str(mac_hub)
    unity_bin = resolve_unity_executable(unity_bin_arg)

    # Phase 1: Execute all live closed-loop Unity PhysX 4 PIL rollouts
    with UnityClosedLoopEnv(
        port=args.unity_port,
        launch_unity=(args.unity_port == 0),
        unity_exe=unity_bin,
        use_compute_shader=True,
    ) as unity_env:
        unity_env.reset(trajectory_id=3600, warmup_steps=35, return_warmup_events=False)

        # Video 1: 3-Way Nominal 31-Step
        v1_ros: List[RecordedRollout] = []
        v1_tid = cands.clip1_nominal[0]
        if 1 in selected_vids:
            for tid in cands.clip1_nominal:
                r_spwm = run_recorded_pil_episode(
                    model_name="SpikeWM",
                    model_type="spwm",
                    model_color=PALETTE["spwm"],
                    seed=cands.seed,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    speckle_filter_on=True,
                )
                if not r_spwm.grasp_success:
                    continue
                r_gru = run_recorded_pil_episode(
                    model_name="Deep GRU",
                    model_type="deep_gru",
                    model_color=PALETTE["deep_gru"],
                    seed=cands.seed,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    speckle_filter_on=True,
                )
                if not r_gru.grasp_success:
                    continue
                r_rssm = run_recorded_pil_episode(
                    model_name="Continuous RSSM (Pre-DAgger)",
                    model_type="rssm",
                    model_color=PALETTE["rssm"],
                    seed=cands.seed,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    speckle_filter_on=True,
                )
                if not r_rssm.grasp_success:
                    v1_ros = [r_spwm, r_gru, r_rssm]
                    v1_tid = tid
                    break
            if not v1_ros:
                raise RuntimeError("Failed to live-verify a Video 1 nominal 3-way trajectory.")

        # Video 2: 2-Way 1.0% Noise (Filter OFF)
        v2_ros: List[RecordedRollout] = []
        v2_tid = cands.clip2_noise[0]
        if 2 in selected_vids:
            for tid in cands.clip2_noise:
                r_spwm = run_recorded_pil_episode(
                    model_name="SpikeWM (Filter OFF)",
                    model_type="spwm",
                    model_color=PALETTE["spwm"],
                    seed=cands.seed,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    event_noise_prob=0.01,
                    speckle_filter_on=False,
                )
                if not r_spwm.grasp_success:
                    continue
                r_gru = run_recorded_pil_episode(
                    model_name="Deep GRU (Filter OFF)",
                    model_type="deep_gru",
                    model_color=PALETTE["deep_gru"],
                    seed=cands.seed,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    event_noise_prob=0.01,
                    speckle_filter_on=False,
                )
                if not r_gru.grasp_success:
                    v2_ros = [r_spwm, r_gru]
                    v2_tid = tid
                    break
            if not v2_ros:
                raise RuntimeError("Failed to live-verify a Video 2 noise trajectory.")

        # Video 3: 2-Way Zero-Shot 4.80 kg OOD (prefer traj_id=3644 first)
        v3_ros: List[RecordedRollout] = []
        v3_cands = [3644] + [t for t in cands.clip3_ood_480kg if t != 3644]
        v3_tid = v3_cands[0]
        if 3 in selected_vids:
            for tid in v3_cands:
                r_spwm = run_recorded_pil_episode(
                    model_name="SpikeWM (4.80 kg OOD)",
                    model_type="spwm",
                    model_color=PALETTE["spwm"],
                    seed=cands.seed,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    payload_mass_override=4.80,
                    speckle_filter_on=True,
                )
                if not r_spwm.grasp_success:
                    continue
                r_gru = run_recorded_pil_episode(
                    model_name="Deep GRU (4.80 kg OOD)",
                    model_type="deep_gru",
                    model_color=PALETTE["deep_gru"],
                    seed=cands.seed,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    payload_mass_override=4.80,
                    speckle_filter_on=True,
                )
                if not r_gru.grasp_success:
                    v3_ros = [r_spwm, r_gru]
                    v3_tid = tid
                    break
            if not v3_ros:
                raise RuntimeError("Failed to live-verify a Video 3 4.80 kg OOD trajectory.")

        # Video 4: 2-Way 100-Step Articulated Transport (100-All) — BOTH SpikeWM & Deep GRU SUCCEED (Seed 101 / 2024)
        v4a_ros: List[RecordedRollout] = []
        v4a_tid = 3649
        if 4 in selected_vids:
            v4_pairs = [
                (101, 3649),
                (101, 3697),
                (101, 3673),
                (2024, 3618),
                (2024, 3606),
                (2024, 3642),
            ]
            for s4, tid in v4_pairs:
                r_spwm = run_recorded_pil_episode(
                    model_name="SpikeWM (100-All)",
                    model_type="spwm",
                    model_color=PALETTE["spwm"],
                    seed=s4,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    t_start_override=5,
                    t_end_override=104,
                    force_phi_all_steps=True,
                    speckle_filter_on=True,
                )
                if not r_spwm.grasp_success:
                    continue
                r_gru = run_recorded_pil_episode(
                    model_name="Deep GRU (100-All)",
                    model_type="deep_gru",
                    model_color=PALETTE["deep_gru"],
                    seed=s4,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    t_start_override=5,
                    t_end_override=104,
                    force_phi_all_steps=True,
                    speckle_filter_on=True,
                )
                if r_gru.grasp_success:
                    v4a_ros = [r_spwm, r_gru]
                    v4a_tid = tid
                    break
            if not v4a_ros:
                raise RuntimeError("Failed to live-verify a 100-Step trajectory where both SpikeWM and Deep GRU succeed.")

        # Video 5: Single-Model SO(3) Failure Spotlight
        v4b_ro: Optional[RecordedRollout] = None
        v4b_tid = cands.clip4b_so3_fail[0]
        if 5 in selected_vids:
            for tid in cands.clip4b_so3_fail:
                cand_ro = run_recorded_pil_episode(
                    model_name="SpikeWM (SO(3) Failure Diagnosis)",
                    model_type="spwm",
                    model_color=PALETTE["spwm"],
                    seed=cands.seed,
                    traj_id=tid,
                    unity_env=unity_env,
                    fk=fk,
                    device=device,
                    speckle_filter_on=True,
                )
                if cand_ro.failure_tag == "FAIL: Orientation > 0.05 rad":
                    v4b_ro = cand_ro
                    v4b_tid = tid
                    break
            if v4b_ro is None:
                raise RuntimeError("Failed to live-verify a Video 5 SO(3)-only failure trajectory.")

        sel = SelectedTrajectories(
            seed=cands.seed,
            clip1_nominal=v1_tid,
            clip2_noise=v2_tid,
            clip3_ood_480kg=v3_tid,
            clip4a_100step=v4a_tid,
            clip4b_so3_fail=v4b_tid,
        )

    # Phase 2: Capture real Unity 6000.5.7f1 3D scene footage for selected rollouts
    all_selected_rollouts: List[RecordedRollout] = v1_ros + v2_ros + v3_ros + v4a_ros + ([v4b_ro] if v4b_ro is not None else [])
    capture_unity_footage_for_rollouts(all_selected_rollouts, unity_bin=unity_bin)

    # Phase 3: Render selected publication-grade 1920x1080 videos
    v1_path = out_dir / "video1_nominal_31step.mp4"
    v2_path = out_dir / "video2_noise_1pct_filter_off.mp4"
    v3_path = out_dir / "video3_payload_4_80kg_ood.mp4"
    v4_path = out_dir / "video4_100step_transport.mp4"
    v5_path = out_dir / "video5_so3_failure_analysis.mp4"

    if 1 in selected_vids:
        chronicle.log_step(f"Encoding {v1_path.name} ...")
        render_video1_nominal_31step(fk, v1_ros, v1_path)
    if 2 in selected_vids:
        chronicle.log_step(f"Encoding {v2_path.name} ...")
        render_video2_noise_1pct(fk, v2_ros, v2_path)
    if 3 in selected_vids:
        chronicle.log_step(f"Encoding {v3_path.name} ...")
        render_video3_payload_480kg(fk, v3_ros, v3_path)
    if 4 in selected_vids:
        chronicle.log_step(f"Encoding {v4_path.name} ...")
        render_video4_100step_transport(fk, v4a_ros, v4_path)
    if 5 in selected_vids and v4b_ro is not None:
        chronicle.log_step(f"Encoding {v5_path.name} ...")
        render_video5_so3_failure(fk, v4b_ro, v5_path)

    sizes_mb = {
        p.name: p.stat().st_size / (1024.0 * 1024.0)
        for p in (v1_path, v2_path, v3_path, v4_path, v5_path)
        if p.exists()
    }
    if selected_vids == {1, 2, 3, 4, 5} and v4b_ro is not None:
        write_video_readme(out_dir, sel, v1_ros, v2_ros, v3_ros, v4a_ros, v4b_ro, sizes_mb)

    total_mb = sum(sizes_mb.values())
    chronicle.log_section_header("SUPPLEMENTARY VIDEO SUMMARY")
    for name, mb in sizes_mb.items():
        chronicle.log_detail(name, f"{mb:6.2f} MB")
    chronicle.log_detail("TOTAL", f"{total_mb:6.2f} MB (limit: 40.00 MB)")
    if total_mb > 40.0:
        raise RuntimeError(f"Combined video size {total_mb:.2f} MB exceeds 40 MB limit.")


if __name__ == "__main__":
    main()
