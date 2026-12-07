#!/usr/bin/env python3
"""
Surgical Task A Follow-Up: Full-Horizon [5, 104] Nominal with phi_t == 1 forced on ALL 100 steps.
Reuses Task A open_loop and TR (14-step) logs from results/unity_pil/diag_long_horizon_100step/.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from experiments.eval.benchmark_mppi_control import load_trajectory_metadata, run_episode
from scripts.eval.run_task_a_long_horizon_100step import (
    CKPTS,
    SEEDS,
    _aggregate_condition,
    _compare_modes,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController, resolve_effective_vel_threshold
from spwm.models.kinematics import DifferentiableForwardKinematics, compute_rot_error
from spwm.models.rollout import get_speckle_stats, reset_speckle_stats, set_speckle_filter_enabled
from spwm.models.world_model import SPWM
from spwm.utils.reproducibility import set_seed


def _compute_forensic_percentiles_and_relaxed(docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute p25/p50/p75 percentiles and relaxed-threshold pass rates at t=104 across N=300 episodes."""
    eps = [e for d in docs for e in d["episodes"]]
    ee = np.array([float(e["ee_err_104_cm"]) for e in eps], dtype=np.float64)
    rot = np.array([float(e["final_rot_104_rad"]) for e in eps], dtype=np.float64)
    ee_p25, ee_p50, ee_p75 = [float(x) for x in np.percentile(ee, [25, 50, 75])]
    rot_p25, rot_p50, rot_p75 = [float(x) for x in np.percentile(rot, [25, 50, 75])]
    return {
        "n_episodes": int(ee.size),
        "ee_104_cm_percentiles": {"p25": ee_p25, "p50": ee_p50, "p75": ee_p75},
        "rot_104_rad_percentiles": {"p25": rot_p25, "p50": rot_p50, "p75": rot_p75},
        "relaxed_pass_pct": {
            "ee_lt_3cm": float(np.mean(ee < 3.0) * 100.0),
            "ee_lt_5cm": float(np.mean(ee < 5.0) * 100.0),
            "ee_lt_10cm": float(np.mean(ee < 10.0) * 100.0),
            "rot_lt_005rad": float(np.mean(rot < 0.05) * 100.0),
            "rot_lt_015rad": float(np.mean(rot < 0.15) * 100.0),
            "rot_lt_030rad": float(np.mean(rot < 0.30) * 100.0),
            "joint_ee5_rot015": float(np.mean((ee < 5.0) & (rot < 0.15)) * 100.0),
            "joint_ee10_rot030": float(np.mean((ee < 10.0) & (rot < 0.30)) * 100.0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Surgical Task A Follow-Up: TR all-100-step (phi_t === 1)")
    parser.add_argument("--unity-port", type=int, default=5555)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--base-dir", type=str, default="results/unity_pil/diag_long_horizon_100step")
    parser.add_argument("--regime", type=str, default="nominal", choices=("nominal", "payload_480kg"))
    args = parser.parse_args()

    regime = args.regime
    mass_override: Optional[float] = 4.80 if regime == "payload_480kg" else None
    sub_name = "tr_all_steps_480kg" if regime == "payload_480kg" else "tr_all_steps_nominal"

    base_dir = Path(args.base_dir)
    out_dir = base_dir / sub_name
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cfg = ExperimentConfig.load("configs/train_m1.yaml")
    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    test_batches = [b for i, b in enumerate(loaders["test"]) if i < 100]
    dataset_dir = Path(cfg.data.dataset_dir) if cfg.data.dataset_dir is not None else Path("sim/ExportedTrajectories")
    fk = DifferentiableForwardKinematics().to(device)
    set_speckle_filter_enabled(True)

    missing = [s for s in SEEDS if not (out_dir / f"spwm_sa_{regime}_tr_all100_seed{s}.json").is_file()]
    unity_env: Optional[UnityClosedLoopEnv] = None
    if missing:
        unity_env = UnityClosedLoopEnv(port=args.unity_port, launch_unity=False, use_compute_shader=True)
        _ = unity_env.reset(trajectory_id=int(test_batches[0]["trajectory_ids"][0].item()), warmup_steps=5, return_warmup_events=True)

    try:
        for seed in SEEDS:
            out_path = out_dir / f"spwm_sa_{regime}_tr_all100_seed{seed}.json"
            if out_path.is_file():
                print(f"[SKIP] {out_path.name}", flush=True)
                continue

            ckpt = torch.load(CKPTS[seed], map_location=device, weights_only=False)
            state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            model = SPWM.from_config(cfg).to(device)
            model.load_state_dict(state, strict=True)
            model.eval()

            controller = LatentMPPIController(
                predictor=model.m1,
                physical_decoder=model.physical_decoder,
                config=cfg.mppi,
                forward_kinematics=fk,
                device=device,
            )

            reset_speckle_stats()
            ep_records: List[Dict[str, Any]] = []
            t0 = time.perf_counter()

            for batch in test_batches:
                traj_id = int(batch["trajectory_ids"][0].item())
                mass, shape = load_trajectory_metadata(dataset_dir, traj_id)
                eff_mass = float(mass_override) if mass_override is not None else mass
                ep_seed = int(seed) * 100000 + int(traj_id)
                set_seed(ep_seed)

                q_gt = batch["joint_positions"][0].to(device)
                p_gt = batch["joint_velocities"][0].to(device)
                phase_flags = batch["phase_flags"][0].to(device)
                events = batch["events"].to(device)
                actions = batch["actions"].to(device) if "actions" in batch else None

                sink: Dict[str, Any] = {}
                ep_res = run_episode(
                    model=model,
                    controller=controller,
                    fk=fk,
                    events=events,
                    q_gt=q_gt,
                    phase_flags=phase_flags,
                    traj_id=traj_id,
                    payload_mass=eff_mass,
                    payload_shape=shape,
                    device=device,
                    actions=actions,
                    p_gt=p_gt,
                    use_handover=True,
                    use_lookahead=True,
                    physics_in_loop=False,
                    baseline_handover_mode="trust_region",
                    gate_w_max=0.10,
                    gate_trust_radius_rad=0.15,
                    unity_env=unity_env,
                    payload_mass_override=mass_override,
                    episode_seed=ep_seed,
                    trajectory_sink=sink,
                    t_start_override=5,
                    t_end_override=104,
                    force_phi_all_steps=True,
                )

                t_start = int(sink["t_start"])
                t_c = int(sink["t_contact"])
                t_end = int(sink["t_end"])
                step_errs = sink["step_errors_cm"]
                q_hist = sink["q_phys_history"]
                all_target_mats = fk.forward_homogeneous(q_gt).detach()

                idx_tc = t_c - t_start
                idx_tc10 = min(t_c + 10, t_end) - t_start
                idx_end = t_end - t_start

                ee_err_tc10 = float(step_errs[idx_tc10])
                ee_err_104 = float(step_errs[idx_end])
                mean_post_ee = float(np.mean(step_errs[idx_tc : idx_end + 1]))

                post_rots = [
                    float(compute_rot_error(fk, torch.from_numpy(q_hist[s_idx]).to(device), all_target_mats[t_start + s_idx]))
                    for s_idx in range(idx_tc, idx_end + 1)
                ]
                rot_tc10 = float(post_rots[idx_tc10 - idx_tc])
                final_rot_104 = float(ep_res.final_rot_error_rad)
                mean_post_rot = float(np.mean(post_rots))

                crit_pos_ok = bool(all(e < 3.0 for e in step_errs[-3:]))
                gt_final_vel = float(torch.norm(p_gt[t_end]).item())
                vel_thresh = resolve_effective_vel_threshold(1.5, gt_final_vel)
                crit_vel_ok = bool(ep_res.terminal_angular_velocity < vel_thresh)
                crit_rot_ok = bool(final_rot_104 < 0.05)
                crit_latch_ok = bool(ep_res.payload_attached)

                rec = asdict(ep_res)
                rec.update(
                    {
                        "t_start": t_start,
                        "t_contact": t_c,
                        "t_end": t_end,
                        "ee_err_tc10_cm": ee_err_tc10,
                        "ee_err_104_cm": ee_err_104,
                        "mean_post_ee_err_cm": mean_post_ee,
                        "rot_tc10_rad": rot_tc10,
                        "final_rot_104_rad": final_rot_104,
                        "mean_post_rot_rad": mean_post_rot,
                        "crit_pos_ok": crit_pos_ok,
                        "crit_vel_ok": crit_vel_ok,
                        "crit_rot_ok": crit_rot_ok,
                        "crit_latch_ok": crit_latch_ok,
                        "effective_vel_threshold": float(vel_thresh),
                    }
                )
                ep_records.append(rec)

            elapsed = time.perf_counter() - t0
            succ_pct = float(np.mean([100.0 if r["grasp_success"] else 0.0 for r in ep_records]))
            doc = {
                "regime": regime,
                "payload_mass_override": mass_override,
                "use_live_pil": True,
                "mode": "trust_region_all100",
                "force_phi_all_steps": True,
                "seed": seed,
                "checkpoint": str(CKPTS[seed]),
                "window": [5, 104],
                "elapsed_s": elapsed,
                "speckle_stats": get_speckle_stats(),
                "episodes": ep_records,
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(doc, f, indent=2)
            print(
                f"[DONE] {out_path.name} | Succ@104={succ_pct:.1f}% | "
                f"EE@104={np.mean([r['ee_err_104_cm'] for r in ep_records]):.2f}cm | "
                f"Rot@104={np.mean([r['final_rot_104_rad'] for r in ep_records]):.4f}rad | {elapsed:.1f}s",
                flush=True,
            )
    finally:
        if unity_env is not None:
            unity_env.close()

    # Load Task A OL and TR-14step logs and compute 3-way comparison + forensic percentiles
    ol_docs = [json.load(open(base_dir / f"spwm_sa_{regime}_open_loop_seed{s}.json", "r", encoding="utf-8")) for s in SEEDS]
    tr14_docs = [json.load(open(base_dir / f"spwm_sa_{regime}_trust_region_seed{s}.json", "r", encoding="utf-8")) for s in SEEDS]
    tr100_docs = [json.load(open(out_dir / f"spwm_sa_{regime}_tr_all100_seed{s}.json", "r", encoding="utf-8")) for s in SEEDS]

    rng = np.random.default_rng(2026)
    summary = {
        "protocol": {
            "window": [5, 104],
            "regime": regime,
            "payload_mass_override": mass_override,
            "use_live_pil": True,
            "n_per_mode": 300,
            "seeds": list(SEEDS),
            "trust_region_params": {"w_max": 0.10, "tau_rad": 0.15},
            "force_phi_all_steps": True,
        },
        "modes": {
            "open_loop": _aggregate_condition(ol_docs),
            "tr_14step": _aggregate_condition(tr14_docs),
            "tr_all100": _aggregate_condition(tr100_docs),
        },
        "forensic_percentiles_and_relaxed": {
            "open_loop": _compute_forensic_percentiles_and_relaxed(ol_docs),
            "tr_14step": _compute_forensic_percentiles_and_relaxed(tr14_docs),
            "tr_all100": _compute_forensic_percentiles_and_relaxed(tr100_docs),
        },
        "paired_tests": {
            "tr_all100_vs_ol": _compare_modes(tr100_docs, ol_docs, rng),
            "tr_all100_vs_tr_14step": _compare_modes(tr100_docs, tr14_docs, rng),
        },
    }
    summary_path = out_dir / "tr_all100_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved follow-up summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
