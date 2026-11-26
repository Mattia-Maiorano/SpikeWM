#!/usr/bin/env python3
"""
Stage 1 Forensic Failure Decomposition for Synchronous Unity PhysX 4 PIL.

Exports `results/unity_pil/forensic_unity_pil_decomposition.json` covering:
  1. Pooled Test [3600, 3649] (N=150 across Seeds 42, 101, 2024) for SPWM Stage 4b,
     SPWM Stage 4a, Equalized Deep GRU, ANN-Rate, and Continuous RSSM across Table 2
     Nominal and Table 4 (Nominal, 1.0% Sensory Noise, 4.80 kg Payload, 0.80x Friction,
     1.20x Friction).
  2. Held-out Validation [3200, 3224] across all candidate checkpoints in
     `val_checkpoint_selection.json`.
  3. Live Unity PhysX 4 validation tracing pass ([3200, 3224]) recording exact
     step-by-step position error, SO(3) orientation error across [t_c - 3, t_c + 7],
     joint-level tracking residuals, overlapping vs. mutually exclusive failure causes
     (3-step position >= 3.0 cm, terminal SO(3) >= 0.05 rad, terminal velocity >= tau_vel),
     and live 3D visual handover residuals (dist_pred, dist_obs, rot_pred, rot_obs, w_t).

Zero AST Fallbacks & Zero Test-Set Tuning strictly enforced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import chronicle
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.eval.benchmark_mppi_control import (
    _BaselineModelWrapper,
    _compute_residual_handover_weight,
    load_trajectory_metadata,
)
from scripts.diagnostics.forensic_rssm_gru_failure import (
    analyze_model_pil_log,
    load_gt_episode_metadata,
)
from scripts.eval.run_unity_pil_val_selection import _load_model_and_adapters
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController, resolve_effective_vel_threshold
from spwm.models.kinematics import (
    DifferentiableForwardKinematics,
    classify_elevation,
    compute_rot_error,
)
from spwm.models.rollout import ground_initial_state, step_grounded
from spwm.utils.reproducibility import set_seed


SEEDS = (42, 101, 2024)
TABLE4_CONDITIONS = (
    "Nominal Baseline",
    "Sensory Noise Injection (1.0%)",
    "Payload Extrapolation (4.80 kg)",
    "Actuator Drift (0.80x Friction)",
    "Actuator Drift (1.20x Friction)",
)


def _decompose_episode_list_from_logs(
    label: str,
    episodes: List[Dict[str, Any]],
    gt_meta: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Decompose an arbitrary list of logged episodes (including Table 4 conditions)."""
    n_eps = len(episodes)
    n_success = 0
    n_settle_fail = 0
    n_vel_fail = 0
    n_rot_only_fail = 0
    n_never_reached = 0
    n_post_contact_div = 0

    excl_never_reached = 0
    excl_post_div_vel = 0
    excl_post_div_spatial = 0
    excl_post_tc_div = 0
    excl_vel_only = 0
    excl_rot_only = 0

    offsets = list(range(-3, 8))
    err_by_offset: Dict[int, List[float]] = {o: [] for o in offsets}
    by_plane: Dict[str, Dict[str, int]] = {
        p: {"n": 0, "succ": 0, "settle_fail": 0, "rot_only": 0}
        for p in ("Low", "Mid", "High")
    }
    by_mass: Dict[str, Dict[str, int]] = {
        m: {"n": 0, "succ": 0, "settle_fail": 0, "rot_only": 0}
        for m in ("Light", "Medium", "Heavy")
    }

    min_errs: List[float] = []
    term_errs: List[float] = []
    tc_errs: List[float] = []
    tc_rots: List[float] = []
    final_vels: List[float] = []
    ddqs: List[float] = []
    flips: List[int] = []

    for ep in episodes:
        tid = int(ep["trajectory_id"])
        m = gt_meta[tid]
        idx_tc = int(m["idx_tc"])
        tau_vel = float(m["effective_vel_threshold"])

        errs = [float(x) for x in ep["step_errors_cm"]]
        min_err = float(ep["min_placement_error_cm"])
        term_err = float(ep["terminal_placement_error_cm"])
        final_vel = float(ep["terminal_angular_velocity"])
        grasp_err = float(ep["grasp_error_cm"])
        grasp_rot = float(ep["grasp_rot_error_rad"])
        is_succ = bool(ep["grasp_success"])

        min_errs.append(min_err)
        term_errs.append(term_err)
        tc_errs.append(grasp_err)
        tc_rots.append(grasp_rot)
        final_vels.append(final_vel)
        ddqs.append(float(ep["mean_joint_accel_rad_s2"]))
        flips.append(int(ep["direction_flips"]))

        for off in offsets:
            pos = idx_tc + off
            if 0 <= pos < len(errs):
                err_by_offset[off].append(errs[pos])

        plane = str(ep["elevation_plane"])
        mass = float(ep["payload_mass"])
        mass_bin = "Light" if mass < 2.30 else ("Medium" if mass < 3.40 else "Heavy")

        by_plane[plane]["n"] += 1
        by_mass[mass_bin]["n"] += 1

        if is_succ:
            n_success += 1
            by_plane[plane]["succ"] += 1
            by_mass[mass_bin]["succ"] += 1
            continue

        window_errs = errs[-3:] if len(errs) >= 3 else errs
        is_spatially_stable = all(e < 3.0 for e in window_errs)
        is_kinematically_stable = final_vel < tau_vel
        pre_tc_slice = errs[: idx_tc + 1]
        min_pre_tc = min(pre_tc_slice)

        if not is_spatially_stable:
            n_settle_fail += 1
            by_plane[plane]["settle_fail"] += 1
            by_mass[mass_bin]["settle_fail"] += 1
        if not is_kinematically_stable:
            n_vel_fail += 1

        if min_err > 3.0:
            n_never_reached += 1
            excl_never_reached += 1
        elif min_pre_tc <= 3.0 and term_err > 3.0:
            n_post_contact_div += 1
            if not is_kinematically_stable:
                excl_post_div_vel += 1
            else:
                excl_post_div_spatial += 1
        elif not is_spatially_stable:
            excl_post_tc_div += 1
        elif not is_kinematically_stable:
            excl_vel_only += 1
        else:
            n_rot_only_fail += 1
            excl_rot_only += 1
            by_plane[plane]["rot_only"] += 1
            by_mass[mass_bin]["rot_only"] += 1

    step_profile = {
        (f"t_c{off:+d}" if off != 0 else "t_c"): {
            "mean_cm": float(np.mean(err_by_offset[off])),
            "median_cm": float(np.median(err_by_offset[off])),
            "p90_cm": float(np.percentile(err_by_offset[off], 90)),
        }
        for off in offsets
    }

    return {
        "label": label,
        "n_episodes": n_eps,
        "n_success": n_success,
        "success_rate_pct": 100.0 * n_success / max(1, n_eps),
        "non_exclusive_observed": {
            "settling_window_ge_3cm": n_settle_fail,
            "terminal_vel_ge_tau_vel": n_vel_fail,
            "never_reached_le_3cm": n_never_reached,
            "post_contact_impulse_divergence": n_post_contact_div,
            "inferred_rot_only_fail_ge_0_05rad": n_rot_only_fail,
        },
        "mutually_exclusive_fails": {
            "1_never_reached_3cm": excl_never_reached,
            "2a_post_contact_div_plus_vel": excl_post_div_vel,
            "2b_post_contact_div_spatial_only": excl_post_div_spatial,
            "3_reached_post_tc_then_diverged": excl_post_tc_div,
            "4_settling_passed_vel_failed_only": excl_vel_only,
            "5_settling_and_vel_passed_rot_failed_only": excl_rot_only,
        },
        "summary_stats": {
            "min_err_cm_mean": float(np.mean(min_errs)),
            "tc_err_cm_mean": float(np.mean(tc_errs)),
            "term_err_cm_mean": float(np.mean(term_errs)),
            "tc_rot_rad_mean": float(np.mean(tc_rots)),
            "tc_rot_rad_median": float(np.median(tc_rots)),
            "tc_rot_lt_0_05_pct": float(100.0 * np.mean([r < 0.05 for r in tc_rots])),
            "final_vel_mean": float(np.mean(final_vels)),
            "mean_joint_accel_rad_s2": float(np.mean(ddqs)),
            "mean_direction_flips": float(np.mean(flips)),
        },
        "elevation_breakdown": by_plane,
        "mass_breakdown": by_mass,
        "step_error_profile_around_tc": step_profile,
    }


@torch.no_grad()
def _trace_validation_episodes_unity(
    unity_env: UnityClosedLoopEnv,
    val_ds: EventWorldDataset,
    meta_by_id: Dict[int, Tuple[float, str]],
    fk: DifferentiableForwardKinematics,
    model_type: str,
    seed: int,
    config_path: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Replays validation [3200, 3224] in Unity PhysX 4 to record exact step-by-step
    SO(3) orientation errors, position errors, overlapping failure intersections,
    and live 3D visual handover gate diagnostics (without touching test set).
    """
    cfg = ExperimentConfig.load(config_path)
    set_seed(cfg.project.seed)
    model, pred_mod, dec_mod = _load_model_and_adapters(model_type, cfg, checkpoint_path, device)
    ctrl = LatentMPPIController(
        predictor=pred_mod,
        physical_decoder=dec_mod,
        config=cfg.mppi,
        forward_kinematics=fk,
        device=device,
    )

    offsets = list(range(-3, 8))
    pos_by_off: Dict[int, List[float]] = {o: [] for o in offsets}
    rot_by_off: Dict[int, List[float]] = {o: [] for o in offsets}
    joint_err_tc_plus_7: List[np.ndarray] = []

    fail_pos = 0
    fail_rot = 0
    fail_vel = 0
    fail_pos_and_rot = 0
    fail_pos_only = 0
    fail_rot_only = 0
    fail_vel_any = 0
    n_success = 0

    final_rots: List[float] = []
    tc_rots: List[float] = []
    handover_diags: List[Dict[str, float]] = []

    for idx in range(len(val_ds)):
        item = val_ds[idx]
        tid = int(item["trajectory_id"])
        mass, shape = meta_by_id[tid]
        events = item["events"].unsqueeze(0).to(device)
        q_gt = item["joint_positions"].to(device)
        p_gt = item["joint_velocities"].to(device)
        phase_flags = item["phase_flags"].to(device)
        actions = item["actions"].unsqueeze(0).to(device)

        p1_indices = (phase_flags == 1).nonzero()
        t_c = int(p1_indices[0].item()) if len(p1_indices) > 0 else 50
        t_grasp = min(t_c + 7, q_gt.shape[0] - 1)
        t_start = max(5, t_c - 20)

        target_grasp_mat = fk.forward_homogeneous(q_gt[t_c : t_c + 1])[0].detach()
        target_final_mat = fk.forward_homogeneous(q_gt[t_grasp : t_grasp + 1])[0].detach()

        obs0 = unity_env.reset(
            trajectory_id=tid,
            payload_mass_override=None,
            friction_scale=1.0,
            warmup_steps=t_start,
            return_warmup_events=True,
        )
        assert obs0.warmup_events is not None
        curr_q_phys = obs0.q_phys
        burnin_events = obs0.warmup_events.to(device)

        if isinstance(model, _BaselineModelWrapper):
            z_start, dyn_state, _ = model.ground_initial(burnin_events, t_start=t_start, actions=actions)
        else:
            z_start, dyn_state, _ = ground_initial_state(model, burnin_events, t_start=t_start, actions=actions)

        dec_start = model.physical_decoder(z_start)
        initial_bias = dec_start[0, :6] / 3.14
        ctrl.reset(initial_action_bias=initial_bias, seed=42000 + tid)
        prev_u = initial_bias.clone()
        curr_z = z_start.clone()

        step_errs_cm: List[float] = []
        step_rots_rad: List[float] = []
        final_vel = 0.0
        final_rot = 0.0
        q_eval_t = dec_start[0, :6]

        for t in range(t_start, t_grasp + 1):
            target_pose_eval = target_grasp_mat if t <= t_c else target_final_mat
            target_pose_plan = torch.stack(
                [target_grasp_mat if (t + tau) <= t_c else target_final_mat for tau in range(ctrl.horizon)],
                dim=0,
            )
            res = ctrl.plan_step(curr_z, target_pose_plan, prev_action=prev_u)
            u_exec = res.action
            prev_u = u_exec
            ctrl.prev_action = u_exec.clone()

            z_pred = model.predictor(curr_z, u_exec.unsqueeze(0)).predicted_latent
            dec_pred = model.physical_decoder(z_pred)
            q_des = dec_pred[0, :6].detach().cpu().numpy()
            dq_des = dec_pred[0, 6:12].detach().cpu().numpy()

            q_cmd = q_des + 4.0 * (q_des - curr_q_phys)
            u_pd = np.clip(q_cmd / 3.14, -1.0, 1.0).astype(np.float32)
            obs_next = unity_env.step(action_u_t=u_pd, attach_payload=(t >= t_c), dq_target=dq_des)
            q_phys_next = obs_next.q_phys
            p_phys_next = obs_next.dq_phys
            curr_q_phys = q_phys_next
            ev_online = obs_next.events.to(device)
            u_pd_t = torch.from_numpy(u_pd).to(device).unsqueeze(0)

            if isinstance(model, _BaselineModelWrapper):
                if model.model_type == "ann_rate" or int(phase_flags[t].item()) == 1:
                    z_obs, dyn_state = model.step_online(ev_online, u_pd_t, curr_z, dyn_state)
                else:
                    z_obs = z_pred
            else:
                z_obs, dyn_state = step_grounded(
                    model, ev_online, dyn_state, in_sensory_phase=True, unconstrained=False, action=u_pd_t
                )

            if int(phase_flags[t].item()) == 1:
                ee_pred = fk(dec_pred[:, :6])[0].detach()
                dist_pred = float(torch.norm(ee_pred - target_final_mat[:3, 3]).item())
                rot_pred = compute_rot_error(fk, dec_pred[0, :6], target_final_mat)
                dec_obs = model.physical_decoder(z_obs)
                ee_obs = fk(dec_obs[:, :6])[0].detach()
                dist_obs = float(torch.norm(ee_obs - target_final_mat[:3, 3]).item())
                rot_obs = compute_rot_error(fk, dec_obs[0, :6], target_final_mat)
                w_t = _compute_residual_handover_weight(
                    fk, model.physical_decoder, z_pred, z_obs, target_final_mat, t, t_c, dist_threshold=0.026
                )
                handover_diags.append(
                    {
                        "t_minus_tc": float(t - t_c),
                        "dist_pred_m": dist_pred,
                        "dist_obs_m": dist_obs,
                        "rot_pred_rad": rot_pred,
                        "rot_obs_rad": rot_obs,
                        "w_t": float(w_t),
                    }
                )
                curr_z = (1.0 - w_t) * z_pred + w_t * z_obs
            else:
                curr_z = z_pred

            q_eval_t = torch.from_numpy(q_phys_next).to(device)
            p_eval_t = torch.from_numpy(p_phys_next).to(device)
            ee_t = fk(q_eval_t.unsqueeze(0))[0].detach()
            err_cm = float((torch.norm(ee_t - target_pose_eval[:3, 3]) * 100.0).item())
            rot_err = compute_rot_error(fk, q_eval_t, target_pose_eval)
            step_errs_cm.append(err_cm)
            step_rots_rad.append(rot_err)

            off = t - t_c
            if off in pos_by_off:
                pos_by_off[off].append(err_cm)
                rot_by_off[off].append(rot_err)

            if t == t_c:
                tc_rots.append(rot_err)
            if t == t_grasp:
                final_vel = float(torch.norm(p_eval_t).item())
                final_rot = rot_err
                final_rots.append(final_rot)
                joint_err_tc_plus_7.append((q_eval_t - q_gt[t_grasp, :6]).abs().cpu().numpy())

        window_errs = step_errs_cm[-3:]
        ok_pos = all(e < 3.0 for e in window_errs)
        gt_final_vel = float(torch.norm(p_gt[t_grasp]).item())
        tau_vel = resolve_effective_vel_threshold(1.5, gt_final_vel)
        ok_vel = final_vel < tau_vel
        ok_rot = final_rot < 0.05

        if ok_pos and ok_vel and ok_rot:
            n_success += 1
        if not ok_pos:
            fail_pos += 1
        if not ok_rot:
            fail_rot += 1
        if not ok_vel:
            fail_vel += 1
            fail_vel_any += 1
        if (not ok_pos) and (not ok_rot) and ok_vel:
            fail_pos_and_rot += 1
        elif (not ok_pos) and ok_rot and ok_vel:
            fail_pos_only += 1
        elif ok_pos and (not ok_rot) and ok_vel:
            fail_rot_only += 1

    joint_mae = np.mean(np.stack(joint_err_tc_plus_7, axis=0), axis=0)
    return {
        "model_type": model_type,
        "seed": seed,
        "checkpoint": str(checkpoint_path),
        "n_episodes": len(val_ds),
        "n_success": n_success,
        "success_rate_pct": 100.0 * n_success / len(val_ds),
        "overlapping_failures": {
            "total_pos_window_fail_ge_3cm": fail_pos,
            "total_rot_fail_ge_0_05rad": fail_rot,
            "total_vel_fail_ge_tau": fail_vel,
        },
        "exact_venn_partition": {
            "success": n_success,
            "pos_only": fail_pos_only,
            "rot_only": fail_rot_only,
            "pos_and_rot_overlap": fail_pos_and_rot,
            "vel_any": fail_vel_any,
        },
        "final_rot_rad_stats": {
            "mean": float(np.mean(final_rots)),
            "median": float(np.median(final_rots)),
            "p75": float(np.percentile(final_rots, 75)),
            "p90": float(np.percentile(final_rots, 90)),
            "lt_0_05_pct": float(100.0 * np.mean([r < 0.05 for r in final_rots])),
        },
        "tc_rot_rad_stats": {
            "mean": float(np.mean(tc_rots)),
            "median": float(np.median(tc_rots)),
            "lt_0_05_pct": float(100.0 * np.mean([r < 0.05 for r in tc_rots])),
        },
        "terminal_joint_abs_err_rad": [float(x) for x in joint_mae],
        "step_profile_tc_minus3_to_plus7": {
            (f"t_c{off:+d}" if off != 0 else "t_c"): {
                "pos_mean_cm": float(np.mean(pos_by_off[off])),
                "pos_median_cm": float(np.median(pos_by_off[off])),
                "rot_mean_rad": float(np.mean(rot_by_off[off])),
                "rot_median_rad": float(np.median(rot_by_off[off])),
                "rot_lt_0_05_pct": float(100.0 * np.mean([r < 0.05 for r in rot_by_off[off]])),
            }
            for off in offsets
        },
        "handover_phi1_diagnostics": {
            "n_steps": len(handover_diags),
            "dist_pred_median_m": float(np.median([d["dist_pred_m"] for d in handover_diags])),
            "dist_obs_median_m": float(np.median([d["dist_obs_m"] for d in handover_diags])),
            "rot_pred_median_rad": float(np.median([d["rot_pred_rad"] for d in handover_diags])),
            "rot_obs_median_rad": float(np.median([d["rot_obs_rad"] for d in handover_diags])),
            "frac_obs_better_pos": float(np.mean([d["dist_obs_m"] < d["dist_pred_m"] for d in handover_diags])),
            "frac_obs_better_rot": float(np.mean([d["rot_obs_rad"] < d["rot_pred_rad"] for d in handover_diags])),
            "frac_w_gt_0": float(np.mean([d["w_t"] > 0.0 for d in handover_diags])),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Forensic Unity PhysX 4 PIL Failure Decomposition.")
    parser.add_argument("--skip-unity-val-trace", action="store_true", help="Skip live Unity validation rotation tracing.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=0)
    parser.add_argument("--output-path", type=str, default="results/unity_pil/forensic_unity_pil_decomposition.json")
    args = parser.parse_args()

    dataset_dir = REPO_ROOT / "sim/ExportedTrajectories"
    test_ids = list(range(3600, 3650))
    val_ids = list(range(3200, 3225))
    test_meta = load_gt_episode_metadata(dataset_dir, test_ids)
    val_meta = load_gt_episode_metadata(dataset_dir, val_ids)

    # 1. Pooled N=150 Test Nominal (Table 2) decomposition
    table2_specs = {
        "SPWM_Stage4b": "results/unity_pil/ablations/stage4b_seed{seed}/mppi_benchmark_metrics.json",
        "SPWM_Stage4a": "results/unity_pil/ablations/stage4a_seed{seed}/mppi_benchmark_metrics.json",
        "Deep_GRU_ResidualGated": "results/unity_pil/baselines/deep_gru_residual_gated_seed{seed}/mppi_benchmark_metrics.json",
        "ANN_Rate_ResidualGated": "results/unity_pil/baselines/ann_rate_residual_gated_seed{seed}/mppi_benchmark_metrics.json",
        "Continuous_RSSM_ResidualGated": "results/unity_pil/baselines/rssm_residual_gated_seed{seed}/mppi_benchmark_metrics.json",
    }
    table2_report: Dict[str, Any] = {}
    for name, tmpl in table2_specs.items():
        pooled_eps: List[Dict[str, Any]] = []
        per_seed: Dict[str, Any] = {}
        for s in SEEDS:
            p = REPO_ROOT / tmpl.format(seed=s)
            doc = json.loads(p.read_text(encoding="utf-8"))
            pooled_eps.extend(doc["episodes"])
            per_seed[str(s)] = analyze_model_pil_log(f"{name}_s{s}", p, test_meta)
        table2_report[name] = {
            "pooled_n150": _decompose_episode_list_from_logs(f"{name}_pooled", pooled_eps, test_meta),
            "per_seed": per_seed,
        }

    # 2. Pooled N=150 Test Robustness (Table 4) decomposition across all 5 conditions
    table4_specs = {
        "SPWM_Stage4b": "results/unity_pil/robustness/spwm_stage4b_seed{seed}/robustness_metrics.json",
        "SPWM_Stage4a": "results/unity_pil/robustness/spwm_stage4a_seed{seed}/robustness_metrics.json",
        "Deep_GRU": "results/unity_pil/robustness/deep_gru_seed{seed}/robustness_metrics.json",
        "ANN_Rate": "results/unity_pil/robustness/ann_rate_seed{seed}/robustness_metrics.json",
    }
    table4_report: Dict[str, Any] = {}
    for name, tmpl in table4_specs.items():
        table4_report[name] = {}
        seed_docs = {
            s: json.loads((REPO_ROOT / tmpl.format(seed=s)).read_text(encoding="utf-8"))
            for s in SEEDS
        }
        for cname in TABLE4_CONDITIONS:
            pooled_eps = []
            for s in SEEDS:
                pooled_eps.extend(seed_docs[s]["mppi_episodes"][cname])
            table4_report[name][cname] = _decompose_episode_list_from_logs(f"{name}_{cname}", pooled_eps, test_meta)

    # 3. Validation [3200, 3224] all 42 candidate checkpoints from existing logs
    val_sel = json.loads((REPO_ROOT / "results/unity_pil/val_checkpoint_selection.json").read_text(encoding="utf-8"))
    val_candidates_report: List[Dict[str, Any]] = []
    for rec in val_sel["all_candidates"]:
        p = REPO_ROOT / rec["metrics_path"]
        doc = json.loads(p.read_text(encoding="utf-8"))
        decomp = _decompose_episode_list_from_logs(
            f"{rec['model_type']}_s{rec['seed']}_{rec['tag']}", doc["episodes"], val_meta
        )
        decomp["model_type"] = rec["model_type"]
        decomp["seed"] = rec["seed"]
        decomp["tag"] = rec["tag"]
        val_candidates_report.append(decomp)

    # 4. Live Unity PhysX 4 Validation [3200, 3224] rotation & handover trace
    val_live_trace: Dict[str, Any] = {}
    if not args.skip_unity_val_trace:
        device = torch.device(args.device)
        fk = DifferentiableForwardKinematics().to(device)
        val_ds = EventWorldDataset(val_ids, dataset_dir=dataset_dir, cache_data=True)
        meta_by_id = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in val_ids}

        trace_specs = [
            ("spwm_s42_phase4", "spwm", 42, "results/spwm_v0_12_4_train_m1/config.yaml", "results/spwm_v0_12_4_train_m1/checkpoint_phase_4.pt"),
            ("spwm_s101_phase1", "spwm", 101, "results/multiseed/seed_101_m1/config.yaml", "results/multiseed/seed_101_m1/checkpoint_phase_1.pt"),
            ("spwm_s101_phase4", "spwm", 101, "results/multiseed/seed_101_m1/config.yaml", "results/multiseed/seed_101_m1/checkpoint_phase_4.pt"),
            ("spwm_s2024_phase1", "spwm", 2024, "results/multiseed/seed_2024_m1/config.yaml", "results/multiseed/seed_2024_m1/checkpoint_phase_1.pt"),
            ("spwm_s2024_phase4", "spwm", 2024, "results/multiseed/seed_2024_m1/config.yaml", "results/multiseed/seed_2024_m1/checkpoint_phase_4.pt"),
            ("deep_gru_s42", "deep_gru", 42, "results/spwm_v0_12_4_train_m1/config.yaml", "results/baselines/deep_gru/model.pt"),
            ("ann_rate_s42_phase4", "ann_rate", 42, "results/ann_ablation/seed_42_m1/config.yaml", "results/ann_ablation/seed_42_m1/checkpoint_phase_4.pt"),
        ]
        with UnityClosedLoopEnv(
            port=args.unity_port,
            launch_unity=(args.unity_port == 0),
            use_compute_shader=True,
        ) as unity_env:
            for key, mtype, seed, cfg_p, ckpt_p in trace_specs:
                chronicle.log_info(f"[Stage 1 Val Trace] Tracing {key} on [3200, 3224]...")
                tr = _trace_validation_episodes_unity(
                    unity_env=unity_env,
                    val_ds=val_ds,
                    meta_by_id=meta_by_id,
                    fk=fk,
                    model_type=mtype,
                    seed=seed,
                    config_path=REPO_ROOT / cfg_p,
                    checkpoint_path=REPO_ROOT / ckpt_p,
                    device=device,
                )
                val_live_trace[key] = tr
                vp = tr["exact_venn_partition"]
                fr = tr["final_rot_rad_stats"]
                hd = tr["handover_phi1_diagnostics"]
                chronicle.log_info(
                    f"  {key:20s}: Succ={tr['n_success']}/25 ({tr['success_rate_pct']:.1f}%) | "
                    f"Venn(succ={vp['success']}, pos_only={vp['pos_only']}, rot_only={vp['rot_only']}, both={vp['pos_and_rot_overlap']}, vel={vp['vel_any']}) | "
                    f"final_rot p50={fr['median']:.4f} p75={fr['p75']:.4f} (<0.05={fr['lt_0_05_pct']:.1f}%) | "
                    f"phi1 obs<pred pos={hd['frac_obs_better_pos']*100:.1f}% rot={hd['frac_obs_better_rot']*100:.1f}% w>0={hd['frac_w_gt_0']*100:.1f}%"
                )

    payload = {
        "test_table2_n150_decomposition": table2_report,
        "test_table4_n150_decomposition": table4_report,
        "val_n25_candidates_decomposition": val_candidates_report,
        "val_n25_live_unity_rotation_and_handover_trace": val_live_trace,
    }
    out_path = REPO_ROOT / args.output_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    chronicle.log_success(f"Saved Stage 1 forensic decomposition to {out_path}")


if __name__ == "__main__":
    main()
