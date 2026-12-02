"""Quarantined 31-step 4.80 kg OOD Unity-PIL evaluator on Val [3200, 3249] (N=50, seed 42).
Calls benchmark_mppi_control.run_episode(..., payload_mass_override=4.80) with exact parity.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from check_on_vs_off_manifold_gain import load_spwm
from experiments.eval.benchmark_mppi_control import load_trajectory_metadata, run_episode
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.utils.reproducibility import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train_m1.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--unity-port", type=int, default=55556)
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--payload-mass", type=float, default=4.80)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cpu")
    cfg = ExperimentConfig.load(args.config)
    model = load_spwm(cfg, Path(args.checkpoint), device)
    fk = DifferentiableForwardKinematics().to(device)
    controller = LatentMPPIController(
        predictor=model.predictor,
        physical_decoder=model.physical_decoder,
        forward_kinematics=fk,
        config=cfg.mppi,
        device=device,
    )

    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    val_loader = loaders["val"]
    dataset_dir = Path(cfg.data.dataset_dir)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with UnityClosedLoopEnv(port=args.unity_port, launch_unity=False, use_compute_shader=True) as unity_env:
        for idx, batch in enumerate(val_loader):
            if idx >= args.num_episodes:
                break
            tid = int(batch["trajectory_ids"][0].item())
            mass, shape = load_trajectory_metadata(dataset_dir, tid)
            ep_seed = int(cfg.project.seed) * 100000 + int(tid)
            set_seed(ep_seed)
            res = run_episode(
                model=model,
                controller=controller,
                fk=fk,
                events=batch["events"].to(device),
                q_gt=batch["joint_positions"][0].to(device),
                phase_flags=batch["phase_flags"][0].to(device),
                traj_id=tid,
                payload_mass=mass,
                payload_shape=shape,
                device=device,
                actions=batch["actions"].to(device),
                p_gt=batch["joint_velocities"][0].to(device),
                use_handover=True,
                use_lookahead=True,
                physics_in_loop=False,
                unity_env=unity_env,
                payload_mass_override=float(args.payload_mass),
                episode_seed=ep_seed,
            )
            results.append(res)

    succ = 100.0 * float(np.mean([r.grasp_success for r in results]))
    min_err = float(np.mean([r.min_placement_error_cm for r in results]))
    term_err = float(np.mean([r.terminal_placement_error_cm for r in results]))
    term_std = float(np.std([r.terminal_placement_error_cm for r in results]))
    flips = float(np.mean([r.direction_flips for r in results]))

    summary = {
        "checkpoint": str(args.checkpoint),
        "split": "val",
        "episodes_evaluated": len(results),
        "payload_mass_override_kg": float(args.payload_mass),
        "overall_metrics": {
            "grasp_success_rate_pct": succ,
            "terminal_placement_accuracy_cm": min_err,
            "terminal_error_cm": term_err,
            "terminal_error_std_cm": term_std,
            "mean_direction_flips": flips,
        },
    }
    out_json = out_dir / "ood_480kg_metrics.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"OOD {args.payload_mass:.2f} kg (N={len(results)}): Succ={succ:.1f}% | Min={min_err:.2f} cm | "
        f"Term={term_err:.2f}±{term_std:.2f} cm | Flips={flips:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
