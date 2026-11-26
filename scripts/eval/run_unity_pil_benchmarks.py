#!/usr/bin/env python3
"""
Phase 1.3: Complete Closed-Loop Benchmarks & OOD Robustness Suite in True Unity PhysX 4 PIL.

Executes Tables 2, 3, and 4 on the 50 unseen test episodes [3600, 3649] across all 3 seeds
(42, 101, 2024) inside a persistent live Unity 6000.5.7f1 PhysX 4 bridge with live 3D
EventCameraLogDiff.compute events, using the N=25 held-out validation-selected checkpoints from
`results/unity_pil/val_checkpoint_selection.json`.

Zero AST Fallbacks strictly enforced.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import chronicle
import numpy as np
import torch

from experiments.eval.benchmark_classical_and_bc import ReactiveBCPolicy, eval_pil_baseline
from experiments.eval.benchmark_mppi_control import (
    EpisodeResult,
    load_trajectory_metadata,
    run_episode,
    summarize_handover_telemetry,
)
from experiments.eval.benchmark_robustness_stress_test import evaluate_mppi_suite
from scripts.eval.run_unity_pil_val_selection import _load_model_and_adapters
from spwm.contracts.config import ExperimentConfig, MPPIConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.utils.reproducibility import set_seed


def _eval_mppi_run(
    unity_env: UnityClosedLoopEnv,
    test_ds: EventWorldDataset,
    meta_by_id: Dict[int, Tuple[float, str]],
    fk: DifferentiableForwardKinematics,
    model_type: str,
    seed: int,
    config_path: Path,
    checkpoint_path: Path,
    out_dir: Path,
    label: str,
    use_handover: bool,
    use_lookahead: bool,
    smooth_mppi: bool,
    baseline_handover_mode: str,
    device: torch.device,
) -> Dict[str, Any]:
    metrics_path = out_dir / "mppi_benchmark_metrics.json"
    if metrics_path.is_file():
        chronicle.log_info(f"CACHED {label} -> {metrics_path}")
        return json.load(open(metrics_path, "r", encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig.load(config_path)
    set_seed(cfg.project.seed)
    model, pred_mod, dec_mod = _load_model_and_adapters(model_type, cfg, checkpoint_path, device)

    mppi_cfg: MPPIConfig = (
        cfg.mppi
        if smooth_mppi
        else replace(cfg.mppi, max_action_delta=None, w_joint_accel=0.0, w_jerk=0.0, w_joint_limit=0.0)
    )
    ctrl = LatentMPPIController(
        predictor=pred_mod,
        physical_decoder=dec_mod,
        config=mppi_cfg,
        forward_kinematics=fk,
        device=device,
    )

    t0 = time.perf_counter()
    ep_results: List[EpisodeResult] = []
    for idx in range(len(test_ds)):
        item = test_ds[idx]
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
            use_handover=use_handover,
            use_lookahead=use_lookahead,
            physics_in_loop=False,
            handover_dist_threshold=0.026,
            baseline_handover_mode=baseline_handover_mode,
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
        "std_joint_accel_rad_s2": float(np.std([r.mean_joint_accel_rad_s2 for r in ep_results])),
        "mean_joint_jerk_rad_s3": float(np.mean([r.mean_joint_jerk_rad_s3 for r in ep_results])),
        "std_joint_jerk_rad_s3": float(np.std([r.mean_joint_jerk_rad_s3 for r in ep_results])),
        "mean_direction_flips": float(np.mean([r.direction_flips for r in ep_results])),
        "std_direction_flips": float(np.std([r.direction_flips for r in ep_results])),
    }
    payload = {
        "benchmark_name": f"{label} Unity PhysX 4 PIL Benchmark",
        "evaluation_protocol": "unity_physx4_pil",
        "model_type": model_type,
        "seed": seed,
        "use_handover": use_handover,
        "use_lookahead": use_lookahead,
        "smooth_mppi": smooth_mppi,
        "baseline_handover_mode": "open_loop" if not use_handover else baseline_handover_mode,
        "split": "test",
        "checkpoint": str(checkpoint_path),
        "episodes_evaluated": len(ep_results),
        "total_benchmark_time_sec": float(elapsed),
        "overall_metrics": overall,
        "handover_telemetry": ho_stats,
        "episodes": [asdict(r) for r in ep_results],
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    chronicle.log_success(
        f"DONE {label}: Succ={overall['grasp_success_rate_pct']:.1f}% | Min={overall['terminal_placement_accuracy_cm']:.2f}cm | "
        f"Term={overall['terminal_error_cm']:.2f}cm | ddq={overall['mean_joint_accel_rad_s2']:.5f} | "
        f"w>0={ho_stats['phi1_steps_with_w_gt_0_pct']:.1f}% ({elapsed:.1f}s)"
    )
    return payload


def _eval_robustness_run(
    unity_env: UnityClosedLoopEnv,
    test_ids: List[int],
    dataset_dir: Path,
    fk: DifferentiableForwardKinematics,
    model_type: str,
    seed: int,
    config_path: Path,
    checkpoint_path: Path,
    out_dir: Path,
    label: str,
    use_handover: bool,
    baseline_handover_mode: str,
    device: torch.device,
) -> Dict[str, Any]:
    json_path = out_dir / "robustness_metrics.json"
    if json_path.is_file():
        chronicle.log_info(f"CACHED {label} -> {json_path}")
        return json.load(open(json_path, "r", encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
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

    t0 = time.perf_counter()
    with torch.no_grad():
        mppi_results, mppi_episodes = evaluate_mppi_suite(
            model=model,
            controller=ctrl,
            fk=fk,
            episode_ids=test_ids,
            dataset_dir=dataset_dir,
            device=device,
            seed=cfg.project.seed,
            physics_in_loop=False,
            handover_dist_threshold=0.026,
            baseline_handover_mode=baseline_handover_mode,
            unity_env=unity_env,
            use_handover=use_handover,
        )
    elapsed = time.perf_counter() - t0
    payload = {
        "benchmark_name": f"{label} Unity PhysX 4 PIL OOD Robustness Suite",
        "evaluation_protocol": "unity_physx4_pil",
        "model_type": model_type,
        "seed": seed,
        "use_handover": use_handover,
        "baseline_handover_mode": "open_loop" if not use_handover else baseline_handover_mode,
        "checkpoint": str(checkpoint_path),
        "split": "test",
        "mppi_benchmark_time_sec": float(elapsed),
        "mppi_suite": [asdict(m) for m in mppi_results],
        "mppi_episodes": mppi_episodes,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    chronicle.log_success(f"DONE {label} ({elapsed:.1f}s) -> {json_path}")
    return payload


def _aggregate_mppi_3seed(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    succ = [float(r["overall_metrics"]["grasp_success_rate_pct"]) for r in runs]
    min_e = [float(r["overall_metrics"]["terminal_placement_accuracy_cm"]) for r in runs]
    term_e = [float(r["overall_metrics"]["terminal_error_cm"]) for r in runs]
    ddq = [float(r["overall_metrics"]["mean_joint_accel_rad_s2"]) for r in runs]
    dddq = [float(r["overall_metrics"]["mean_joint_jerk_rad_s3"]) for r in runs]
    flips = [float(r["overall_metrics"]["mean_direction_flips"]) for r in runs]
    lat = [float(r["overall_metrics"]["mppi_inference_latency_ms"]) for r in runs]
    w_ep = [float(r["handover_telemetry"]["episodes_with_w_gt_0_pct"]) for r in runs]
    w_step = [float(r["handover_telemetry"]["phi1_steps_with_w_gt_0_pct"]) for r in runs]
    return {
        "per_seed_success_pct": succ,
        "success_mean_pct": float(np.mean(succ)),
        "success_std_pct": float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
        "min_err_mean_cm": float(np.mean(min_e)),
        "min_err_std_cm": float(np.std(min_e, ddof=1)) if len(min_e) > 1 else 0.0,
        "term_err_mean_cm": float(np.mean(term_e)),
        "term_err_std_cm": float(np.std(term_e, ddof=1)) if len(term_e) > 1 else 0.0,
        "accel_mean": float(np.mean(ddq)),
        "jerk_mean": float(np.mean(dddq)),
        "flips_mean": float(np.mean(flips)),
        "latency_mean_ms": float(np.mean(lat)),
        "episodes_with_w_gt_0_mean_pct": float(np.mean(w_ep)),
        "phi1_steps_with_w_gt_0_mean_pct": float(np.mean(w_step)),
    }


def _aggregate_robustness_3seed(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    cond_names = [c["condition_name"] for c in runs[0]["mppi_suite"]]
    out: Dict[str, Any] = {}
    for c_idx, cname in enumerate(cond_names):
        succ = [float(r["mppi_suite"][c_idx]["grasp_success_rate_pct"]) for r in runs]
        min_e = [float(r["mppi_suite"][c_idx]["min_placement_error_mean_cm"]) for r in runs]
        term_e = [float(r["mppi_suite"][c_idx]["terminal_placement_error_mean_cm"]) for r in runs]
        w_ep = [float(r["mppi_suite"][c_idx]["episodes_with_handover_pct"]) for r in runs]
        w_step = [float(r["mppi_suite"][c_idx]["phi1_steps_with_handover_pct"]) for r in runs]
        w_val = [float(r["mppi_suite"][c_idx]["mean_nonzero_handover_w"]) for r in runs]
        out[cname] = {
            "per_seed_success_pct": succ,
            "success_mean_pct": float(np.mean(succ)),
            "success_std_pct": float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
            "min_err_mean_cm": float(np.mean(min_e)),
            "term_err_mean_cm": float(np.mean(term_e)),
            "episodes_with_handover_mean_pct": float(np.mean(w_ep)),
            "phi1_steps_with_handover_mean_pct": float(np.mean(w_step)),
            "mean_nonzero_handover_w": float(np.mean(w_val)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete Unity PhysX 4 Closed-Loop Benchmarks.")
    parser.add_argument("--val-selection", type=str, default="results/unity_pil/val_checkpoint_selection.json")
    parser.add_argument("--output-root", type=str, default="results/unity_pil")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    out_root = Path(args.output_root)
    val_sel = json.load(open(args.val_selection, "r", encoding="utf-8"))["selected_checkpoints"]

    dataset_dir = Path("sim/ExportedTrajectories")
    test_ids = list(range(3600, 3650))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    meta_by_id = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}
    fk = DifferentiableForwardKinematics().to(device)

    spwm_dirs = {
        42: Path("results/spwm_v0_12_4_train_m1"),
        101: Path("results/multiseed/seed_101_m1"),
        2024: Path("results/multiseed/seed_2024_m1"),
    }

    with UnityClosedLoopEnv(
        port=args.unity_port,
        launch_unity=(args.unity_port == 0),
        use_compute_shader=True,
    ) as unity_env:
        # --- 1. Table 2 & Table 3 (Nominal Test [3600, 3649], 3 seeds) ---
        table2_runs: Dict[str, List[Dict[str, Any]]] = {
            "spwm_stage4a": [],
            "spwm_stage4b": [],
            "ann_rate_open_loop": [],
            "ann_rate_residual_gated": [],
            "rssm_open_loop": [],
            "rssm_ungated": [],
            "rssm_residual_gated": [],
            "deep_gru_open_loop": [],
            "deep_gru_ungated": [],
            "deep_gru_residual_gated": [],
        }
        table3_runs: Dict[str, List[Dict[str, Any]]] = {
            "stage1": [],
            "stage2": [],
            "stage3a": [],
            "stage3b": [],
            "stage4a": [],
            "stage4b": [],
        }

        for seed in (42, 101, 2024):
            s_dir = spwm_dirs[seed]
            s_cfg = s_dir / "config.yaml"
            spwm_val_sel = val_sel["spwm"][str(seed)]
            spwm_sel_ckpt = Path(spwm_val_sel["checkpoint_path"])

            # Table 3 stages 1..3a + 3b + 4a + 4b
            r1 = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed,
                s_cfg, s_dir / "checkpoint_phase_1.pt",
                out_root / "ablations" / f"stage1_seed{seed}",
                f"SPWM-Stage1-s{seed}",
                use_handover=False, use_lookahead=False, smooth_mppi=False,
                baseline_handover_mode="open_loop", device=device,
            )
            r2 = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed,
                s_cfg, s_dir / "checkpoint_phase_1.pt",
                out_root / "ablations" / f"stage2_seed{seed}",
                f"SPWM-Stage2-s{seed}",
                use_handover=False, use_lookahead=False, smooth_mppi=True,
                baseline_handover_mode="open_loop", device=device,
            )
            r3a = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed,
                s_cfg, s_dir / "checkpoint_phase_4.pt",
                out_root / "ablations" / f"stage3a_seed{seed}",
                f"SPWM-Stage3a-s{seed}",
                use_handover=False, use_lookahead=False, smooth_mppi=True,
                baseline_handover_mode="open_loop", device=device,
            )
            r3b = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed,
                s_cfg, spwm_sel_ckpt,
                out_root / "ablations" / f"stage3b_seed{seed}",
                f"SPWM-Stage3b-s{seed}",
                use_handover=False, use_lookahead=False, smooth_mppi=True,
                baseline_handover_mode="open_loop", device=device,
            )
            r4a = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed,
                s_cfg, spwm_sel_ckpt,
                out_root / "ablations" / f"stage4a_seed{seed}",
                f"SPWM-Stage4a-s{seed}",
                use_handover=False, use_lookahead=True, smooth_mppi=True,
                baseline_handover_mode="open_loop", device=device,
            )
            r4b = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed,
                s_cfg, spwm_sel_ckpt,
                out_root / "ablations" / f"stage4b_seed{seed}",
                f"SPWM-Stage4b-s{seed}",
                use_handover=True, use_lookahead=True, smooth_mppi=True,
                baseline_handover_mode="residual_gated", device=device,
            )
            table3_runs["stage1"].append(r1)
            table3_runs["stage2"].append(r2)
            table3_runs["stage3a"].append(r3a)
            table3_runs["stage3b"].append(r3b)
            table3_runs["stage4a"].append(r4a)
            table3_runs["stage4b"].append(r4b)
            table2_runs["spwm_stage4a"].append(r4a)
            table2_runs["spwm_stage4b"].append(r4b)

            # ANN-Rate (Val-selected)
            ann_sel = val_sel["ann_rate"][str(seed)]
            ann_cfg = Path(ann_sel["config_path"])
            ann_ckpt = Path(ann_sel["checkpoint_path"])
            table2_runs["ann_rate_open_loop"].append(
                _eval_mppi_run(
                    unity_env, test_ds, meta_by_id, fk, "ann_rate", seed,
                    ann_cfg, ann_ckpt,
                    out_root / "baselines" / f"ann_rate_open_loop_seed{seed}",
                    f"ANN-Rate-OpenLoop-s{seed}",
                    use_handover=False, use_lookahead=True, smooth_mppi=True,
                    baseline_handover_mode="open_loop", device=device,
                )
            )
            table2_runs["ann_rate_residual_gated"].append(
                _eval_mppi_run(
                    unity_env, test_ds, meta_by_id, fk, "ann_rate", seed,
                    ann_cfg, ann_ckpt,
                    out_root / "baselines" / f"ann_rate_residual_gated_seed{seed}",
                    f"ANN-Rate-ResidualGated-s{seed}",
                    use_handover=True, use_lookahead=True, smooth_mppi=True,
                    baseline_handover_mode="residual_gated", device=device,
                )
            )

            # Continuous RSSM (Val-selected, 3 regimes)
            rssm_sel = val_sel["rssm"][str(seed)]
            rssm_cfg = Path(rssm_sel["config_path"])
            rssm_ckpt = Path(rssm_sel["checkpoint_path"])
            for mode, flag in (("open_loop", False), ("ungated", True), ("residual_gated", True)):
                table2_runs[f"rssm_{mode}"].append(
                    _eval_mppi_run(
                        unity_env, test_ds, meta_by_id, fk, "rssm", seed,
                        rssm_cfg, rssm_ckpt,
                        out_root / "baselines" / f"rssm_{mode}_seed{seed}",
                        f"RSSM-{mode}-s{seed}",
                        use_handover=flag, use_lookahead=True, smooth_mppi=True,
                        baseline_handover_mode=mode, device=device,
                    )
                )

            # Deep GRU (Val-selected, 3 regimes)
            gru_sel = val_sel["deep_gru"][str(seed)]
            gru_cfg = Path(gru_sel["config_path"])
            gru_ckpt = Path(gru_sel["checkpoint_path"])
            for mode, flag in (("open_loop", False), ("ungated", True), ("residual_gated", True)):
                table2_runs[f"deep_gru_{mode}"].append(
                    _eval_mppi_run(
                        unity_env, test_ds, meta_by_id, fk, "deep_gru", seed,
                        gru_cfg, gru_ckpt,
                        out_root / "baselines" / f"deep_gru_{mode}_seed{seed}",
                        f"DeepGRU-{mode}-s{seed}",
                        use_handover=flag, use_lookahead=True, smooth_mppi=True,
                        baseline_handover_mode=mode, device=device,
                    )
                )

        # Classical Fixed-Gain Jacobian-IK + PD & Reactive BC
        classical_path = out_root / "classical_and_bc" / "classical_bc_pil_metrics.json"
        if classical_path.is_file():
            classical_payload = json.load(open(classical_path, "r", encoding="utf-8"))
        else:
            classical_path.parent.mkdir(parents=True, exist_ok=True)
            cfg0 = ExperimentConfig.load("results/spwm_v0_12_4_train_m1/config.yaml")
            set_seed(cfg0.project.seed)
            bc_policy = ReactiveBCPolicy(
                in_channels=cfg0.model.in_channels,
                height=cfg0.environment.height,
                width=cfg0.environment.width,
                encoder_dim=cfg0.model.encoder_dim,
                action_dim=cfg0.environment.action_dim,
                hidden_dim=242,
            ).to(device)
            bc_ckpt = torch.load(
                "results/baselines/classical_and_bc_pil/bc_policy.pt",
                map_location=device,
                weights_only=False,
            )
            bc_sd = bc_ckpt["model_state"] if "model_state" in bc_ckpt else bc_ckpt
            bc_policy.load_state_dict(bc_sd, strict=True)
            bc_policy.eval()

            pd_summary = eval_pil_baseline("fixed_pd", fk, test_ds, dataset_dir, device, num_episodes=50, unity_env=unity_env)
            bc_summary = eval_pil_baseline(
                "bc", fk, test_ds, dataset_dir, device, bc_policy=bc_policy, num_episodes=50, unity_env=unity_env
            )
            bc_summary["parameter_count"] = sum(p.numel() for p in bc_policy.parameters())
            classical_payload = {
                "evaluation_protocol": "unity_physx4_pil",
                "fixed_gain_pd_pil": pd_summary,
                "reactive_bc_pil": bc_summary,
            }
            with open(classical_path, "w", encoding="utf-8") as f:
                json.dump(classical_payload, f, indent=2)
            chronicle.log_success(f"Classical PD & Reactive BC Unity-PIL saved to: {classical_path}")

        # --- 2. Table 4: Full 50-Episode OOD Robustness Suite in Unity PhysX 4 ---
        rob_runs: Dict[str, List[Dict[str, Any]]] = {
            "spwm_stage4b": [],
            "spwm_stage4a": [],
            "ann_rate": [],
            "deep_gru": [],
            "deep_gru_open_loop": [],
        }
        for seed in (42, 101, 2024):
            spwm_sel = val_sel["spwm"][str(seed)]
            rob_runs["spwm_stage4b"].append(
                _eval_robustness_run(
                    unity_env, test_ids, dataset_dir, fk, "spwm", seed,
                    Path(spwm_sel["config_path"]), Path(spwm_sel["checkpoint_path"]),
                    out_root / "robustness" / f"spwm_stage4b_seed{seed}",
                    f"Rob-SPWM-Stage4b-s{seed}",
                    use_handover=True, baseline_handover_mode="residual_gated", device=device,
                )
            )
            rob_runs["spwm_stage4a"].append(
                _eval_robustness_run(
                    unity_env, test_ids, dataset_dir, fk, "spwm", seed,
                    Path(spwm_sel["config_path"]), Path(spwm_sel["checkpoint_path"]),
                    out_root / "robustness" / f"spwm_stage4a_seed{seed}",
                    f"Rob-SPWM-Stage4a-s{seed}",
                    use_handover=False, baseline_handover_mode="open_loop", device=device,
                )
            )
            ann_sel = val_sel["ann_rate"][str(seed)]
            rob_runs["ann_rate"].append(
                _eval_robustness_run(
                    unity_env, test_ids, dataset_dir, fk, "ann_rate", seed,
                    Path(ann_sel["config_path"]), Path(ann_sel["checkpoint_path"]),
                    out_root / "robustness" / f"ann_rate_seed{seed}",
                    f"Rob-ANN-Rate-s{seed}",
                    use_handover=True, baseline_handover_mode="residual_gated", device=device,
                )
            )
            gru_sel = val_sel["deep_gru"][str(seed)]
            rob_runs["deep_gru"].append(
                _eval_robustness_run(
                    unity_env, test_ids, dataset_dir, fk, "deep_gru", seed,
                    Path(gru_sel["config_path"]), Path(gru_sel["checkpoint_path"]),
                    out_root / "robustness" / f"deep_gru_seed{seed}",
                    f"Rob-DeepGRU-s{seed}",
                    use_handover=True, baseline_handover_mode="residual_gated", device=device,
                )
            )
            rob_runs["deep_gru_open_loop"].append(
                _eval_robustness_run(
                    unity_env, test_ids, dataset_dir, fk, "deep_gru", seed,
                    Path(gru_sel["config_path"]), Path(gru_sel["checkpoint_path"]),
                    out_root / "robustness" / f"deep_gru_open_loop_seed{seed}",
                    f"Rob-DeepGRU-OpenLoop-s{seed}",
                    use_handover=False, baseline_handover_mode="open_loop", device=device,
                )
            )

    summary = {
        "evaluation_protocol": "unity_physx4_pil",
        "test_episode_ids": [test_ids[0], test_ids[-1]],
        "num_episodes": len(test_ids),
        "table2": {k: _aggregate_mppi_3seed(v) for k, v in table2_runs.items()},
        "table2_classical_and_bc": classical_payload,
        "table3": {k: _aggregate_mppi_3seed(v) for k, v in table3_runs.items()},
        "table4": {k: _aggregate_robustness_3seed(v) for k, v in rob_runs.items()},
    }
    summary_path = out_root / "unity_pil_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    chronicle.log_success(f"Master Unity PhysX 4 PIL summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
