#!/usr/bin/env python3
"""
Phase 3.1: Identical N=25 Held-Out Validation Checkpoint Selection ([3200, 3224]) in Unity PhysX 4 PIL.

Evaluates all candidate checkpoints per seed (42, 101, 2024) for SPWM, ANN-Rate, Continuous RSSM,
and Deep GRU inside a single persistent Unity PhysX 4 bridge on validation episodes [3200, 3224]
(zero test peeking), and records the winning checkpoint per (model, seed) in
`results/unity_pil/val_checkpoint_selection.json`.

Zero AST Fallbacks strictly enforced.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import chronicle
import numpy as np
import torch

from experiments.eval.benchmark_mppi_control import (
    EpisodeResult,
    _BaselineModelWrapper,
    _DeepGRUDecoderAdapter,
    _DeepGRUPredictorAdapter,
    _RSSMDecoderAdapter,
    _RSSMPredictorAdapter,
    load_trajectory_metadata,
    run_episode,
    summarize_handover_telemetry,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.baselines import ContinuousRSSM, DeepGRUPredictor
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.world_model import SPWM
from spwm.utils.reproducibility import set_seed


def _build_candidates() -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []

    spwm_dirs = {
        42: Path("results/spwm_v0_12_4_train_m1"),
        101: Path("results/multiseed/seed_101_m1"),
        2024: Path("results/multiseed/seed_2024_m1"),
    }
    for seed, d in spwm_dirs.items():
        cfg_path = d / "config.yaml"
        for tag in ("checkpoint_phase_1", "checkpoint_phase_2", "checkpoint_phase_3", "checkpoint_phase_4", "model"):
            ckpt_path = d / f"{tag}.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing SPWM candidate checkpoint: {ckpt_path}")
            candidates.append(
                {
                    "model_type": "spwm",
                    "seed": seed,
                    "tag": tag,
                    "config_path": str(cfg_path),
                    "checkpoint_path": str(ckpt_path),
                }
            )

    for seed in (42, 101, 2024):
        d = Path(f"results/ann_ablation/seed_{seed}_m1")
        cfg_path = d / "config.yaml"
        for tag in ("checkpoint_phase_1", "checkpoint_phase_2", "checkpoint_phase_3", "checkpoint_phase_4", "model"):
            ckpt_path = d / f"{tag}.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing ANN-Rate candidate checkpoint: {ckpt_path}")
            candidates.append(
                {
                    "model_type": "ann_rate",
                    "seed": seed,
                    "tag": tag,
                    "config_path": str(cfg_path),
                    "checkpoint_path": str(ckpt_path),
                }
            )

    rssm_dirs = {
        42: Path("results/baselines/continuous_rssm"),
        101: Path("results/multiseed_rssm/seed_101/continuous_rssm"),
        2024: Path("results/multiseed_rssm/seed_2024/continuous_rssm"),
    }
    base_cfg = Path("results/spwm_v0_12_4_train_m1/config.yaml")
    for seed, d in rssm_dirs.items():
        for tag in ("model_pre_dagger_60ep", "model"):
            ckpt_path = d / f"{tag}.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing RSSM candidate checkpoint: {ckpt_path}")
            candidates.append(
                {
                    "model_type": "rssm",
                    "seed": seed,
                    "tag": tag,
                    "config_path": str(base_cfg),
                    "checkpoint_path": str(ckpt_path),
                }
            )

    gru_specs = {
        42: (Path("results/baselines/deep_gru"), ("model_pre_dagger_60ep", "model")),
        101: (Path("results/multiseed_rssm/seed_101/deep_gru"), ("model_pre_equalized_18ep", "model")),
        2024: (Path("results/multiseed_rssm/seed_2024/deep_gru"), ("model_pre_equalized_18ep", "model")),
    }
    for seed, (d, tags) in gru_specs.items():
        for tag in tags:
            ckpt_path = d / f"{tag}.pt"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing Deep GRU candidate checkpoint: {ckpt_path}")
            candidates.append(
                {
                    "model_type": "deep_gru",
                    "seed": seed,
                    "tag": tag,
                    "config_path": str(base_cfg),
                    "checkpoint_path": str(ckpt_path),
                }
            )

    return candidates


def _load_model_and_adapters(
    model_type: str,
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[Any, torch.nn.Module, torch.nn.Module]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="N=25 Unity-PIL Validation Checkpoint Selection.")
    parser.add_argument("--num-episodes", type=int, default=25)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-root", type=str, default="results/unity_pil")
    parser.add_argument("--unity-port", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    out_root = Path(args.output_root)
    val_dir = out_root / "val_selection"
    val_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path("sim/ExportedTrajectories")
    val_ids = list(range(3200, 3200 + args.num_episodes))
    val_ds = EventWorldDataset(val_ids, dataset_dir=dataset_dir, cache_data=True)
    meta_by_id = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in val_ids}

    fk = DifferentiableForwardKinematics().to(device)
    candidates = _build_candidates()
    chronicle.log_info(
        f"Loaded {len(val_ids)} held-out validation trajectories [3200..{val_ids[-1]}]. "
        f"Evaluating {len(candidates)} candidate checkpoints in Unity-PIL."
    )

    unity_env: UnityClosedLoopEnv | None = None
    needed = [
        c for c in candidates
        if not (val_dir / f"{c['model_type']}_seed{c['seed']}_{c['tag']}" / "mppi_benchmark_metrics.json").is_file()
    ]
    if needed:
        unity_env = UnityClosedLoopEnv(
            port=args.unity_port,
            launch_unity=(args.unity_port == 0),
            use_compute_shader=True,
        )

    all_records: List[Dict[str, Any]] = []
    try:
        for idx, cand in enumerate(candidates):
            run_dir = val_dir / f"{cand['model_type']}_seed{cand['seed']}_{cand['tag']}"
            metrics_path = run_dir / "mppi_benchmark_metrics.json"
            if metrics_path.is_file():
                cached = json.load(open(metrics_path, "r", encoding="utf-8"))
                all_records.append(
                    {
                        "model_type": cand["model_type"],
                        "seed": cand["seed"],
                        "tag": cand["tag"],
                        "checkpoint_path": cand["checkpoint_path"],
                        "config_path": cand["config_path"],
                        "overall_metrics": cached["overall_metrics"],
                        "handover_telemetry": cached["handover_telemetry"],
                        "metrics_path": str(metrics_path),
                    }
                )
                chronicle.log_info(
                    f"[{idx + 1:02d}/{len(candidates):02d}] CACHED {cand['model_type']} s={cand['seed']} {cand['tag']}: "
                    f"Succ={cached['overall_metrics']['grasp_success_rate_pct']:.1f}%"
                )
                continue

            assert unity_env is not None
            run_dir.mkdir(parents=True, exist_ok=True)
            cfg = ExperimentConfig.load(cand["config_path"])
            set_seed(cfg.project.seed)
            model, pred_mod, dec_mod = _load_model_and_adapters(
                cand["model_type"], cfg, Path(cand["checkpoint_path"]), device
            )
            ctrl = LatentMPPIController(
                predictor=pred_mod,
                physical_decoder=dec_mod,
                config=cfg.mppi,
                forward_kinematics=fk,
                device=device,
            )

            t0 = time.perf_counter()
            ep_results: List[EpisodeResult] = []
            for item_idx in range(len(val_ds)):
                item = val_ds[item_idx]
                tid = int(item["trajectory_id"])
                mass, shape = meta_by_id[tid]
                ep = run_episode(
                    model=model,
                    controller=ctrl,
                    fk=fk,
                    events=item["events"].unsqueeze(0).to(device),
                    q_gt=item["joint_positions"].to(device),
                    phase_flags=item["phase_flags"].to(device),
                    traj_id=tid,
                    payload_mass=mass,
                    payload_shape=shape,
                    device=device,
                    actions=item["actions"].unsqueeze(0).to(device),
                    p_gt=item["joint_velocities"].to(device),
                    use_handover=True,
                    use_lookahead=True,
                    physics_in_loop=False,
                    handover_dist_threshold=0.026,
                    baseline_handover_mode="residual_gated",
                    unity_env=unity_env,
                )
                ep_results.append(ep)

            elapsed = time.perf_counter() - t0
            ho_stats = summarize_handover_telemetry(ep_results)
            overall = {
                "grasp_success_rate_pct": float(np.mean([r.grasp_success for r in ep_results]) * 100.0),
                "terminal_placement_accuracy_cm": float(np.mean([r.min_placement_error_cm for r in ep_results])),
                "placement_accuracy_std_cm": float(np.std([r.min_placement_error_cm for r in ep_results])),
                "terminal_error_cm": float(np.mean([r.terminal_placement_error_cm for r in ep_results])),
                "terminal_error_std_cm": float(np.std([r.terminal_placement_error_cm for r in ep_results])),
                "mppi_inference_latency_ms": float(np.mean([r.mean_latency_ms for r in ep_results])),
                "mean_joint_accel_rad_s2": float(np.mean([r.mean_joint_accel_rad_s2 for r in ep_results])),
                "mean_joint_jerk_rad_s3": float(np.mean([r.mean_joint_jerk_rad_s3 for r in ep_results])),
                "mean_direction_flips": float(np.mean([r.direction_flips for r in ep_results])),
            }
            payload = {
                "benchmark_name": f"{cand['model_type']} Validation Checkpoint Selection (seed {cand['seed']}, {cand['tag']})",
                "evaluation_protocol": "unity_physx4_pil",
                "split": "val",
                "checkpoint": cand["checkpoint_path"],
                "episodes_evaluated": len(ep_results),
                "total_benchmark_time_sec": float(elapsed),
                "overall_metrics": overall,
                "handover_telemetry": ho_stats,
                "episodes": [asdict(r) for r in ep_results],
            }
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

            all_records.append(
                {
                    "model_type": cand["model_type"],
                    "seed": cand["seed"],
                    "tag": cand["tag"],
                    "checkpoint_path": cand["checkpoint_path"],
                    "config_path": cand["config_path"],
                    "overall_metrics": overall,
                    "handover_telemetry": ho_stats,
                    "metrics_path": str(metrics_path),
                }
            )
            chronicle.log_success(
                f"[{idx + 1:02d}/{len(candidates):02d}] {cand['model_type']} s={cand['seed']} {cand['tag']}: "
                f"Succ={overall['grasp_success_rate_pct']:.1f}% | Min={overall['terminal_placement_accuracy_cm']:.2f}cm | "
                f"Term={overall['terminal_error_cm']:.2f}cm | w>0={ho_stats['phi1_steps_with_w_gt_0_pct']:.1f}% ({elapsed:.1f}s)"
            )
    finally:
        if unity_env is not None:
            unity_env.close()

    # Deterministic identical selection rule across ALL baselines:
    # maximize grasp_success_rate_pct, tie-break by lowest terminal_error_cm, then lowest min error.
    selected: Dict[str, Dict[str, Any]] = {}
    for model_type in ("spwm", "ann_rate", "rssm", "deep_gru"):
        selected[model_type] = {}
        for seed in (42, 101, 2024):
            group = [r for r in all_records if r["model_type"] == model_type and r["seed"] == seed]
            best = max(
                group,
                key=lambda r: (
                    float(r["overall_metrics"]["grasp_success_rate_pct"]),
                    -float(r["overall_metrics"]["terminal_error_cm"]),
                    -float(r["overall_metrics"]["terminal_placement_accuracy_cm"]),
                ),
            )
            selected[model_type][str(seed)] = {
                "selected_tag": best["tag"],
                "checkpoint_path": best["checkpoint_path"],
                "config_path": best["config_path"],
                "val_success_rate_pct": best["overall_metrics"]["grasp_success_rate_pct"],
                "val_terminal_error_cm": best["overall_metrics"]["terminal_error_cm"],
                "val_min_error_cm": best["overall_metrics"]["terminal_placement_accuracy_cm"],
                "val_phi1_w_gt_0_pct": best["handover_telemetry"]["phi1_steps_with_w_gt_0_pct"],
                "candidates": [
                    {
                        "tag": c["tag"],
                        "val_success_rate_pct": c["overall_metrics"]["grasp_success_rate_pct"],
                        "val_terminal_error_cm": c["overall_metrics"]["terminal_error_cm"],
                        "val_min_error_cm": c["overall_metrics"]["terminal_placement_accuracy_cm"],
                    }
                    for c in group
                ],
            }

    sel_path = out_root / "val_checkpoint_selection.json"
    with open(sel_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "evaluation_protocol": "unity_physx4_pil",
                "validation_episode_ids": val_ids,
                "selection_rule": "max(grasp_success_rate_pct), tie-break min(terminal_error_cm), min(terminal_placement_accuracy_cm)",
                "selected_checkpoints": selected,
                "all_candidates": all_records,
            },
            f,
            indent=2,
        )
    chronicle.log_success(f"Validation checkpoint selection saved to: {sel_path}")


if __name__ == "__main__":
    main()
