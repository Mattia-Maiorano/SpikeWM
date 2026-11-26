#!/usr/bin/env python3
"""
Master Aligned Evaluation Suite Runner (results/unity_pil_aligned/).

Runs the complete paper-ready evaluation suite under the newly aligned production codebase
without modifying training/benchmark logic or overwriting results/unity_pil/.

Stages:
  1. val       : N=25 Val selection [3200, 3224] across all architectures & 3 seeds.
  2. table1    : N=400 Open-Loop Rollout MSE [3600, 4000) for Table I.
  3. table2_3  : N=150 Nominal Unity PIL (Table II) + 6-Stage SPWM Ablation (Table III).
  4. table4    : N=150/cond (N=750 pooled) 5-Condition Zero-Shot OOD (Table IV).
  5. table5    : N=150 Coincidence-Filter Parity under 1.0% Noise (Table V).
  6. forensics : Fig. 2 trajectory/failure forensics + Fig. 4 ALIF vs LIF vs ANN-Rate + Paired Stats.
  7. summarize : Generates results/unity_pil_aligned/PAPER_TABLES_SUMMARY.md.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import chronicle
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.eval.benchmark_classical_and_bc import ReactiveBCPolicy, eval_pil_baseline
from experiments.eval.benchmark_mppi_control import (
    EpisodeResult,
    load_trajectory_metadata,
    run_episode,
    summarize_handover_telemetry,
)
from experiments.eval.benchmark_robustness_stress_test import evaluate_mppi_suite
from scripts.diagnostics.analyze_alif_vs_ann_mechanism import (
    _measure_representation_noise_and_dispersion,
    _measure_unity_pil_closed_loop_dynamics,
)
from scripts.diagnostics.compute_paired_significance import _compare_episode_lists
from scripts.diagnostics.run_coincidence_filter_parity_ablation import (
    _aggregate_3seed_filtered,
    _compare_paired_episodes,
    _load_existing_unfiltered_1pct_noise_episodes,
    evaluate_model_seed_filtered,
    load_gt_episode_metadata,
)
from scripts.eval.eval_table1_ssot import _aggregate_multiseed_rollout, _load_state, evaluate_model_rollout
from scripts.eval.run_unity_pil_val_selection import _load_model_and_adapters
from spwm.contracts.config import ExperimentConfig, MPPIConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController, resolve_effective_vel_threshold
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.baselines import ContinuousConvLSTM, ContinuousRSSM, DeepGRUPredictor
from spwm.models.kinematics import DifferentiableForwardKinematics, classify_elevation
from spwm.models.world_model import SPWM
from spwm.utils.reproducibility import set_seed

SEEDS = (42, 101, 2024)
OUT_ROOT = REPO_ROOT / "results/unity_pil_aligned"
DATASET_DIR = REPO_ROOT / "sim/ExportedTrajectories"


def _phase1_spwm_ckpt(seed: int) -> Path:
    p = REPO_ROOT / f"results/cw_sa_aligned/spwm_seed{seed}/checkpoint_phase_1.pt"
    if p.is_file():
        return p
    if seed == 42:
        p_orig = REPO_ROOT / "results/spwm_v0_12_4_train_m1/checkpoint_phase_1.pt"
        if p_orig.is_file():
            return p_orig
    raise FileNotFoundError(f"Missing SPWM Phase 1 checkpoint for seed {seed}")


def _build_val_candidates() -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []

    # 1. SPWM (CW->SA aligned)
    for seed in SEEDS:
        d = REPO_ROOT / f"results/cw_sa_aligned/spwm_seed{seed}"
        cfg_path = d / "config.yaml"
        tags = ["checkpoint_phase_2", "checkpoint_phase_3", "checkpoint_phase_4", "best_model", "model"]
        if (d / "checkpoint_phase_1.pt").is_file():
            tags.insert(0, "checkpoint_phase_1")
        for tag in tags:
            ckpt = d / f"{tag}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing SPWM candidate: {ckpt}")
            candidates.append({
                "model_type": "spwm",
                "seed": seed,
                "tag": tag,
                "config_path": str(cfg_path),
                "checkpoint_path": str(ckpt),
            })

    # 2. ANN-Rate (CW->SA aligned)
    for seed in SEEDS:
        d = REPO_ROOT / f"results/cw_sa_aligned/ann_rate_seed{seed}"
        cfg_path = d / "config.yaml"
        for tag in ("checkpoint_phase_1", "checkpoint_phase_2", "checkpoint_phase_3", "checkpoint_phase_4", "best_model", "model"):
            ckpt = d / f"{tag}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing ANN-Rate candidate: {ckpt}")
            candidates.append({
                "model_type": "ann_rate",
                "seed": seed,
                "tag": tag,
                "config_path": str(cfg_path),
                "checkpoint_path": str(ckpt),
            })

    # 3. ANN-Rate (Pre-CW->SA DAgger)
    for seed in SEEDS:
        d = REPO_ROOT / f"results/ann_ablation/backup_pre_c6b_f4b/seed_{seed}_m1"
        cfg_path = REPO_ROOT / f"results/ann_ablation/seed_{seed}_m1/config.yaml"
        for tag in ("checkpoint_phase_2", "checkpoint_phase_3", "checkpoint_phase_4", "best_model", "model"):
            ckpt = d / f"{tag}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing Pre-CW->SA ANN-Rate candidate: {ckpt}")
            candidates.append({
                "model_type": "ann_rate_pre",
                "seed": seed,
                "tag": tag,
                "config_path": str(cfg_path),
                "checkpoint_path": str(ckpt),
            })

    # 4. Continuous RSSM
    base_cfg = REPO_ROOT / "results/spwm_v0_12_4_train_m1/config.yaml"
    rssm_dirs = {
        42: REPO_ROOT / "results/baselines/continuous_rssm",
        101: REPO_ROOT / "results/multiseed_rssm/seed_101/continuous_rssm",
        2024: REPO_ROOT / "results/multiseed_rssm/seed_2024/continuous_rssm",
    }
    for seed, d in rssm_dirs.items():
        for tag in ("model_pre_dagger_60ep", "model"):
            ckpt = d / f"{tag}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing RSSM candidate: {ckpt}")
            candidates.append({
                "model_type": "rssm",
                "seed": seed,
                "tag": tag,
                "config_path": str(base_cfg),
                "checkpoint_path": str(ckpt),
            })

    # 5. Deep GRU
    gru_specs = {
        42: (REPO_ROOT / "results/baselines/deep_gru", ("model_pre_dagger_60ep", "model")),
        101: (REPO_ROOT / "results/multiseed_rssm/seed_101/deep_gru", ("model_pre_equalized_18ep", "model")),
        2024: (REPO_ROOT / "results/multiseed_rssm/seed_2024/deep_gru", ("model_pre_equalized_18ep", "model")),
    }
    for seed, (d, tags) in gru_specs.items():
        for tag in tags:
            ckpt = d / f"{tag}.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing Deep GRU candidate: {ckpt}")
            candidates.append({
                "model_type": "deep_gru",
                "seed": seed,
                "tag": tag,
                "config_path": str(base_cfg),
                "checkpoint_path": str(ckpt),
            })

    return candidates


def _adapter_type(model_type: str) -> str:
    return "ann_rate" if model_type == "ann_rate_pre" else model_type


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
    model, pred_mod, dec_mod = _load_model_and_adapters(_adapter_type(model_type), cfg, checkpoint_path, device)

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
        "prox_attach_rate_pct": float(np.mean([r.payload_attached for r in ep_results]) * 100.0),
        "grasp_success_rate_pct": float(np.mean([r.grasp_success for r in ep_results]) * 100.0),
        "terminal_placement_accuracy_cm": float(np.mean([r.min_placement_error_cm for r in ep_results])),
        "placement_accuracy_std_cm": float(np.std([r.min_placement_error_cm for r in ep_results])),
        "terminal_error_cm": float(np.mean([r.terminal_placement_error_cm for r in ep_results])),
        "terminal_error_std_cm": float(np.std([r.terminal_placement_error_cm for r in ep_results])),
        "final_rot_error_rad": float(np.mean([r.grasp_rot_error_rad for r in ep_results])),
        "final_rot_error_std_rad": float(np.std([r.grasp_rot_error_rad for r in ep_results])),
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
        "evaluation_protocol": "unity_physx4_pil_aligned",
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
        f"DONE {label}: Attach={overall['prox_attach_rate_pct']:.1f}% | Succ={overall['grasp_success_rate_pct']:.1f}% | "
        f"Min={overall['terminal_placement_accuracy_cm']:.2f}cm | Term={overall['terminal_error_cm']:.2f}cm | "
        f"Rot={overall['final_rot_error_rad']:.4f} | w>0={ho_stats['phi1_steps_with_w_gt_0_pct']:.1f}% ({elapsed:.1f}s)"
    )
    return payload


def run_val_selection(device: torch.device, unity_port: int) -> None:
    val_dir = OUT_ROOT / "val_selection"
    val_dir.mkdir(parents=True, exist_ok=True)
    val_ids = list(range(3200, 3225))
    val_ds = EventWorldDataset(val_ids, dataset_dir=DATASET_DIR, cache_data=True)
    meta_by_id = {tid: load_trajectory_metadata(DATASET_DIR, tid) for tid in val_ids}
    fk = DifferentiableForwardKinematics().to(device)

    candidates = _build_val_candidates()
    needed = [
        c for c in candidates
        if not (val_dir / f"{c['model_type']}_seed{c['seed']}_{c['tag']}" / "mppi_benchmark_metrics.json").is_file()
    ]
    unity_env: UnityClosedLoopEnv | None = None
    if needed:
        unity_env = UnityClosedLoopEnv(
            port=unity_port,
            launch_unity=(unity_port == 0),
            use_compute_shader=True,
        )

    all_records: List[Dict[str, Any]] = []
    try:
        for idx, cand in enumerate(candidates):
            run_dir = val_dir / f"{cand['model_type']}_seed{cand['seed']}_{cand['tag']}"
            metrics_path = run_dir / "mppi_benchmark_metrics.json"
            if metrics_path.is_file():
                cached = json.load(open(metrics_path, "r", encoding="utf-8"))
                all_records.append({
                    **cand,
                    "overall_metrics": cached["overall_metrics"],
                    "handover_telemetry": cached["handover_telemetry"],
                    "metrics_path": str(metrics_path),
                })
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
                _adapter_type(cand["model_type"]), cfg, Path(cand["checkpoint_path"]), device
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
                "prox_attach_rate_pct": float(np.mean([r.payload_attached for r in ep_results]) * 100.0),
                "grasp_success_rate_pct": float(np.mean([r.grasp_success for r in ep_results]) * 100.0),
                "terminal_placement_accuracy_cm": float(np.mean([r.min_placement_error_cm for r in ep_results])),
                "placement_accuracy_std_cm": float(np.std([r.min_placement_error_cm for r in ep_results])),
                "terminal_error_cm": float(np.mean([r.terminal_placement_error_cm for r in ep_results])),
                "terminal_error_std_cm": float(np.std([r.terminal_placement_error_cm for r in ep_results])),
                "final_rot_error_rad": float(np.mean([r.grasp_rot_error_rad for r in ep_results])),
                "mppi_inference_latency_ms": float(np.mean([r.mean_latency_ms for r in ep_results])),
                "mean_joint_accel_rad_s2": float(np.mean([r.mean_joint_accel_rad_s2 for r in ep_results])),
                "mean_joint_jerk_rad_s3": float(np.mean([r.mean_joint_jerk_rad_s3 for r in ep_results])),
                "mean_direction_flips": float(np.mean([r.direction_flips for r in ep_results])),
            }
            payload = {
                "benchmark_name": f"{cand['model_type']} Val Selection (seed {cand['seed']}, {cand['tag']})",
                "evaluation_protocol": "unity_physx4_pil_aligned",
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
            all_records.append({
                **cand,
                "overall_metrics": overall,
                "handover_telemetry": ho_stats,
                "metrics_path": str(metrics_path),
            })
            chronicle.log_success(
                f"[{idx + 1:02d}/{len(candidates):02d}] {cand['model_type']} s={cand['seed']} {cand['tag']}: "
                f"Succ={overall['grasp_success_rate_pct']:.1f}% | Term={overall['terminal_error_cm']:.2f}cm ({elapsed:.1f}s)"
            )
    finally:
        if unity_env is not None:
            unity_env.close()

    selected: Dict[str, Dict[str, Any]] = {}
    val_summary: Dict[str, Any] = {}
    for mtype in ("spwm", "ann_rate", "ann_rate_pre", "rssm", "deep_gru"):
        selected[mtype] = {}
        succs = []
        for seed in SEEDS:
            sub = [r for r in all_records if r["model_type"] == mtype and r["seed"] == seed]
            sub_sorted = sorted(
                sub,
                key=lambda r: (
                    -float(r["overall_metrics"]["grasp_success_rate_pct"]),
                    float(r["overall_metrics"]["terminal_error_cm"]),
                    float(r["overall_metrics"]["terminal_placement_accuracy_cm"]),
                ),
            )
            winner = sub_sorted[0]
            succs.append(float(winner["overall_metrics"]["grasp_success_rate_pct"]))
            selected[mtype][str(seed)] = {
                "selected_tag": winner["tag"],
                "checkpoint_path": winner["checkpoint_path"],
                "config_path": winner["config_path"],
                "val_success_rate_pct": float(winner["overall_metrics"]["grasp_success_rate_pct"]),
                "val_terminal_error_cm": float(winner["overall_metrics"]["terminal_error_cm"]),
                "val_min_error_cm": float(winner["overall_metrics"]["terminal_placement_accuracy_cm"]),
                "val_phi1_w_gt_0_pct": float(winner["handover_telemetry"]["phi1_steps_with_w_gt_0_pct"]),
                "candidates": [
                    {
                        "tag": r["tag"],
                        "val_success_rate_pct": float(r["overall_metrics"]["grasp_success_rate_pct"]),
                        "val_terminal_error_cm": float(r["overall_metrics"]["terminal_error_cm"]),
                        "val_min_error_cm": float(r["overall_metrics"]["terminal_placement_accuracy_cm"]),
                    }
                    for r in sub_sorted
                ],
            }
        val_summary[mtype] = {
            "per_seed_pct": succs,
            "mean_pct": float(np.mean(succs)),
            "std_pct": float(np.std(succs, ddof=1)),
        }

    out_path = OUT_ROOT / "val_checkpoint_selection.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "evaluation_protocol": "unity_physx4_pil_aligned",
                "val_episode_ids": [3200, 3224],
                "num_val_episodes": len(val_ids),
                "selection_rule": "max grasp_success_rate_pct, tie-break min terminal_error_cm, min min_err_cm",
                "val_summary": val_summary,
                "selected_checkpoints": selected,
            },
            f,
            indent=2,
        )
    chronicle.log_success(f"Saved Val selection -> {out_path}")


def run_table1(device: torch.device) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    val_sel = json.load(open(OUT_ROOT / "val_checkpoint_selection.json", "r", encoding="utf-8"))["selected_checkpoints"]
    cfg = ExperimentConfig.load(REPO_ROOT / "results/cw_sa_aligned/spwm_seed42/config.yaml")
    ds_test = EventWorldDataset(list(range(3600, 4000)), dataset_dir=DATASET_DIR)
    loader = DataLoader(ds_test, batch_size=32, shuffle=False)
    horizons = [1, 5, 10, 25, 50, 100]

    # 1. SPWM (CW->SA selected)
    spwm_per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in SEEDS:
        ckpt = Path(val_sel["spwm"][str(seed)]["checkpoint_path"])
        spwm = SPWM.from_config(cfg).to(device)
        spwm.load_state_dict(_load_state(ckpt, device), strict=True)
        res = evaluate_model_rollout(spwm, loader, device, horizons)
        res["parameter_count"] = sum(p.numel() for p in spwm.parameters())
        res["active_inference_params"] = res["parameter_count"] - sum(
            p.numel() for n, p in spwm.named_parameters() if n.startswith("critic.") or n.endswith("W_vel.weight")
        )
        spwm_per_seed[seed] = res
    spwm_res = _aggregate_multiseed_rollout(spwm_per_seed, horizons)

    # 2. ANN-Rate (CW->SA selected)
    ann_per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in SEEDS:
        ckpt = Path(val_sel["ann_rate"][str(seed)]["checkpoint_path"])
        ann = ANNWorldModel.from_config(cfg).to(device)
        ann.load_state_dict(_load_state(ckpt, device), strict=True)
        res = evaluate_model_rollout(ann, loader, device, horizons)
        res["parameter_count"] = sum(p.numel() for p in ann.parameters())
        res["active_inference_params"] = res["parameter_count"] - sum(
            p.numel() for n, p in ann.named_parameters() if n.startswith("critic.") or n.endswith("W_vel.weight")
        )
        ann_per_seed[seed] = res
    ann_res = _aggregate_multiseed_rollout(ann_per_seed, horizons)

    # 3. Continuous RSSM (selected)
    rssm_per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in SEEDS:
        ckpt = Path(val_sel["rssm"][str(seed)]["checkpoint_path"])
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
        rssm.load_state_dict(_load_state(ckpt, device), strict=True)
        res = evaluate_model_rollout(rssm, loader, device, horizons)
        res["parameter_count"] = sum(p.numel() for p in rssm.parameters())
        rssm_per_seed[seed] = res
    rssm_res = _aggregate_multiseed_rollout(rssm_per_seed, horizons)

    # 4. Deep GRU (selected)
    gru_per_seed: Dict[int, Dict[str, Any]] = {}
    for seed in SEEDS:
        ckpt = Path(val_sel["deep_gru"][str(seed)]["checkpoint_path"])
        gru = DeepGRUPredictor(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            hidden_dim=164,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).to(device)
        gru.load_state_dict(_load_state(ckpt, device), strict=True)
        res = evaluate_model_rollout(gru, loader, device, horizons)
        res["parameter_count"] = sum(p.numel() for p in gru.parameters())
        gru_per_seed[seed] = res
    gru_res = _aggregate_multiseed_rollout(gru_per_seed, horizons)

    # 5. Continuous ConvLSTM (1 seed)
    conv = ContinuousConvLSTM(
        in_channels=cfg.model.in_channels,
        height=cfg.environment.height,
        width=cfg.environment.width,
        hidden_channels=56,
        action_dim=cfg.environment.action_dim,
        joint_count=cfg.environment.joint_count,
    ).to(device)
    conv.load_state_dict(_load_state(REPO_ROOT / "results/baselines/continuous_convlstm/model.pt", device), strict=True)
    conv_res = evaluate_model_rollout(conv, loader, device, horizons)
    conv_res["parameter_count"] = sum(p.numel() for p in conv.parameters())

    out = {
        "SPWM": spwm_res,
        "ANN-Rate": ann_res,
        "Continuous RSSM": rssm_res,
        "Deep GRU": gru_res,
        "Continuous ConvLSTM": conv_res,
    }
    out_path = OUT_ROOT / "table1_open_loop_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    chronicle.log_success(f"Saved Table I open-loop metrics -> {out_path}")


def _aggregate_mppi_3seed(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _vals(key: str, sub: str = "overall_metrics") -> List[float]:
        return [float(r[sub][key]) for r in runs]

    ddof = 1 if len(runs) > 1 else 0
    return {
        "per_seed_success_pct": _vals("grasp_success_rate_pct"),
        "prox_attach_mean_pct": float(np.mean(_vals("prox_attach_rate_pct"))),
        "prox_attach_std_pct": float(np.std(_vals("prox_attach_rate_pct"), ddof=ddof)),
        "success_mean_pct": float(np.mean(_vals("grasp_success_rate_pct"))),
        "success_std_pct": float(np.std(_vals("grasp_success_rate_pct"), ddof=ddof)),
        "min_err_mean_cm": float(np.mean(_vals("terminal_placement_accuracy_cm"))),
        "min_err_std_cm": float(np.std(_vals("terminal_placement_accuracy_cm"), ddof=ddof)),
        "term_err_mean_cm": float(np.mean(_vals("terminal_error_cm"))),
        "term_err_std_cm": float(np.std(_vals("terminal_error_cm"), ddof=ddof)),
        "final_rot_mean_rad": float(np.mean(_vals("final_rot_error_rad"))),
        "final_rot_std_rad": float(np.std(_vals("final_rot_error_rad"), ddof=ddof)),
        "accel_mean": float(np.mean(_vals("mean_joint_accel_rad_s2"))),
        "accel_std": float(np.std(_vals("mean_joint_accel_rad_s2"), ddof=ddof)),
        "jerk_mean": float(np.mean(_vals("mean_joint_jerk_rad_s3"))),
        "flips_mean": float(np.mean(_vals("mean_direction_flips"))),
        "flips_std": float(np.std(_vals("mean_direction_flips"), ddof=ddof)),
        "latency_mean_ms": float(np.mean(_vals("mppi_inference_latency_ms"))),
        "latency_std_ms": float(np.std(_vals("mppi_inference_latency_ms"), ddof=ddof)),
        "episodes_with_w_gt_0_mean_pct": float(np.mean(_vals("episodes_with_w_gt_0_pct", "handover_telemetry"))),
        "phi1_steps_with_w_gt_0_mean_pct": float(np.mean(_vals("phi1_steps_with_w_gt_0_pct", "handover_telemetry"))),
    }


def run_table2_3(device: torch.device, unity_port: int) -> None:
    val_sel = json.load(open(OUT_ROOT / "val_checkpoint_selection.json", "r", encoding="utf-8"))["selected_checkpoints"]
    test_ids = list(range(3600, 3650))
    test_ds = EventWorldDataset(test_ids, dataset_dir=DATASET_DIR, cache_data=True)
    meta_by_id = {tid: load_trajectory_metadata(DATASET_DIR, tid) for tid in test_ids}
    fk = DifferentiableForwardKinematics().to(device)

    table2_runs: Dict[str, List[Dict[str, Any]]] = {
        "spwm_stage4a": [],
        "spwm_stage4b": [],
        "ann_rate_open_loop": [],
        "ann_rate_residual_gated": [],
        "ann_rate_pre_residual_gated": [],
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

    with UnityClosedLoopEnv(port=unity_port, launch_unity=(unity_port == 0), use_compute_shader=True) as unity_env:
        for seed in SEEDS:
            s_dir = REPO_ROOT / f"results/cw_sa_aligned/spwm_seed{seed}"
            s_cfg = s_dir / "config.yaml"
            spwm_sel_ckpt = Path(val_sel["spwm"][str(seed)]["checkpoint_path"])
            ph1_ckpt = _phase1_spwm_ckpt(seed)

            r1 = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed, s_cfg, ph1_ckpt,
                OUT_ROOT / "ablations" / f"stage1_seed{seed}", f"SPWM-Stage1-s{seed}",
                use_handover=False, use_lookahead=False, smooth_mppi=False, baseline_handover_mode="open_loop", device=device,
            )
            r2 = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed, s_cfg, ph1_ckpt,
                OUT_ROOT / "ablations" / f"stage2_seed{seed}", f"SPWM-Stage2-s{seed}",
                use_handover=False, use_lookahead=False, smooth_mppi=True, baseline_handover_mode="open_loop", device=device,
            )
            r3a = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed, s_cfg, s_dir / "model.pt",
                OUT_ROOT / "ablations" / f"stage3a_seed{seed}", f"SPWM-Stage3a-s{seed}",
                use_handover=False, use_lookahead=False, smooth_mppi=True, baseline_handover_mode="open_loop", device=device,
            )
            r3b = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed, s_cfg, spwm_sel_ckpt,
                OUT_ROOT / "ablations" / f"stage3b_seed{seed}", f"SPWM-Stage3b-s{seed}",
                use_handover=False, use_lookahead=False, smooth_mppi=True, baseline_handover_mode="open_loop", device=device,
            )
            r4a = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed, s_cfg, spwm_sel_ckpt,
                OUT_ROOT / "ablations" / f"stage4a_seed{seed}", f"SPWM-Stage4a-s{seed}",
                use_handover=False, use_lookahead=True, smooth_mppi=True, baseline_handover_mode="open_loop", device=device,
            )
            r4b = _eval_mppi_run(
                unity_env, test_ds, meta_by_id, fk, "spwm", seed, s_cfg, spwm_sel_ckpt,
                OUT_ROOT / "ablations" / f"stage4b_seed{seed}", f"SPWM-Stage4b-s{seed}",
                use_handover=True, use_lookahead=True, smooth_mppi=True, baseline_handover_mode="residual_gated", device=device,
            )
            table3_runs["stage1"].append(r1)
            table3_runs["stage2"].append(r2)
            table3_runs["stage3a"].append(r3a)
            table3_runs["stage3b"].append(r3b)
            table3_runs["stage4a"].append(r4a)
            table3_runs["stage4b"].append(r4b)
            table2_runs["spwm_stage4a"].append(r4a)
            table2_runs["spwm_stage4b"].append(r4b)

            ann_sel = val_sel["ann_rate"][str(seed)]
            table2_runs["ann_rate_open_loop"].append(
                _eval_mppi_run(
                    unity_env, test_ds, meta_by_id, fk, "ann_rate", seed,
                    Path(ann_sel["config_path"]), Path(ann_sel["checkpoint_path"]),
                    OUT_ROOT / "baselines" / f"ann_rate_open_loop_seed{seed}", f"ANN-Rate-OL-s{seed}",
                    use_handover=False, use_lookahead=True, smooth_mppi=True, baseline_handover_mode="open_loop", device=device,
                )
            )
            table2_runs["ann_rate_residual_gated"].append(
                _eval_mppi_run(
                    unity_env, test_ds, meta_by_id, fk, "ann_rate", seed,
                    Path(ann_sel["config_path"]), Path(ann_sel["checkpoint_path"]),
                    OUT_ROOT / "baselines" / f"ann_rate_residual_gated_seed{seed}", f"ANN-Rate-RGH-s{seed}",
                    use_handover=True, use_lookahead=True, smooth_mppi=True, baseline_handover_mode="residual_gated", device=device,
                )
            )

            ann_pre_sel = val_sel["ann_rate_pre"][str(seed)]
            table2_runs["ann_rate_pre_residual_gated"].append(
                _eval_mppi_run(
                    unity_env, test_ds, meta_by_id, fk, "ann_rate_pre", seed,
                    Path(ann_pre_sel["config_path"]), Path(ann_pre_sel["checkpoint_path"]),
                    OUT_ROOT / "baselines" / f"ann_rate_pre_residual_gated_seed{seed}", f"ANN-Rate-Pre-RGH-s{seed}",
                    use_handover=True, use_lookahead=True, smooth_mppi=True, baseline_handover_mode="residual_gated", device=device,
                )
            )

            rssm_sel = val_sel["rssm"][str(seed)]
            for mode, flag in (("open_loop", False), ("ungated", True), ("residual_gated", True)):
                table2_runs[f"rssm_{mode}"].append(
                    _eval_mppi_run(
                        unity_env, test_ds, meta_by_id, fk, "rssm", seed,
                        Path(rssm_sel["config_path"]), Path(rssm_sel["checkpoint_path"]),
                        OUT_ROOT / "baselines" / f"rssm_{mode}_seed{seed}", f"RSSM-{mode}-s{seed}",
                        use_handover=flag, use_lookahead=True, smooth_mppi=True, baseline_handover_mode=mode, device=device,
                    )
                )

            gru_sel = val_sel["deep_gru"][str(seed)]
            for mode, flag in (("open_loop", False), ("ungated", True), ("residual_gated", True)):
                table2_runs[f"deep_gru_{mode}"].append(
                    _eval_mppi_run(
                        unity_env, test_ds, meta_by_id, fk, "deep_gru", seed,
                        Path(gru_sel["config_path"]), Path(gru_sel["checkpoint_path"]),
                        OUT_ROOT / "baselines" / f"deep_gru_{mode}_seed{seed}", f"DeepGRU-{mode}-s{seed}",
                        use_handover=flag, use_lookahead=True, smooth_mppi=True, baseline_handover_mode=mode, device=device,
                    )
                )

        # Classical Fixed-Gain Jacobian-IK + PD & Reactive BC
        classical_path = OUT_ROOT / "classical_and_bc" / "classical_bc_pil_metrics.json"
        if classical_path.is_file():
            classical_payload = json.load(open(classical_path, "r", encoding="utf-8"))
        else:
            classical_path.parent.mkdir(parents=True, exist_ok=True)
            cfg0 = ExperimentConfig.load(REPO_ROOT / "results/cw_sa_aligned/spwm_seed42/config.yaml")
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
                REPO_ROOT / "results/baselines/classical_and_bc_pil/bc_policy.pt",
                map_location=device,
                weights_only=False,
            )
            bc_sd = bc_ckpt["model_state"] if "model_state" in bc_ckpt else bc_ckpt
            bc_policy.load_state_dict(bc_sd, strict=True)
            bc_policy.eval()

            pd_summary = eval_pil_baseline("fixed_pd", fk, test_ds, DATASET_DIR, device, num_episodes=50, unity_env=unity_env)
            bc_summary = eval_pil_baseline(
                "bc", fk, test_ds, DATASET_DIR, device, bc_policy=bc_policy, num_episodes=50, unity_env=unity_env
            )
            bc_summary["parameter_count"] = sum(p.numel() for p in bc_policy.parameters())
            classical_payload = {
                "evaluation_protocol": "unity_physx4_pil_aligned",
                "fixed_gain_pd_pil": pd_summary,
                "reactive_bc_pil": bc_summary,
            }
            with open(classical_path, "w", encoding="utf-8") as f:
                json.dump(classical_payload, f, indent=2)
            chronicle.log_success(f"Saved Classical & BC -> {classical_path}")

    summary = {
        "evaluation_protocol": "unity_physx4_pil_aligned",
        "table2": {k: _aggregate_mppi_3seed(v) for k, v in table2_runs.items()},
        "table2_classical_and_bc": classical_payload,
        "table3": {k: _aggregate_mppi_3seed(v) for k, v in table3_runs.items()},
    }
    with open(OUT_ROOT / "table2_table3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    chronicle.log_success("Saved Table II & Table III summary.")


def _eval_robustness_run(
    unity_env: UnityClosedLoopEnv,
    test_ids: List[int],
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
    model, pred_mod, dec_mod = _load_model_and_adapters(_adapter_type(model_type), cfg, checkpoint_path, device)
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
            dataset_dir=DATASET_DIR,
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
        "evaluation_protocol": "unity_physx4_pil_aligned",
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


def _aggregate_robustness_3seed(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    cond_names = [c["condition_name"] for c in runs[0]["mppi_suite"]]
    out: Dict[str, Any] = {}
    all_succ_ep: List[float] = []
    all_min_ep: List[float] = []
    all_term_ep: List[float] = []
    for c_idx, cname in enumerate(cond_names):
        succ = [float(r["mppi_suite"][c_idx]["grasp_success_rate_pct"]) for r in runs]
        min_e = [float(r["mppi_suite"][c_idx]["min_placement_error_mean_cm"]) for r in runs]
        term_e = [float(r["mppi_suite"][c_idx]["terminal_placement_error_mean_cm"]) for r in runs]
        w_ep = [float(r["mppi_suite"][c_idx]["episodes_with_handover_pct"]) for r in runs]
        w_step = [float(r["mppi_suite"][c_idx]["phi1_steps_with_handover_pct"]) for r in runs]
        w_val = [float(r["mppi_suite"][c_idx]["mean_nonzero_handover_w"]) for r in runs]
        for r in runs:
            eps = r["mppi_episodes"][cname]
            all_succ_ep.extend([100.0 if e["grasp_success"] else 0.0 for e in eps])
            all_min_ep.extend([float(e["min_placement_error_cm"]) for e in eps])
            all_term_ep.extend([float(e["terminal_placement_error_cm"]) for e in eps])
        out[cname] = {
            "per_seed_success_pct": succ,
            "success_mean_pct": float(np.mean(succ)),
            "success_std_pct": float(np.std(succ, ddof=1)) if len(succ) > 1 else 0.0,
            "min_err_mean_cm": float(np.mean(min_e)),
            "min_err_std_cm": float(np.std(min_e, ddof=1)) if len(min_e) > 1 else 0.0,
            "term_err_mean_cm": float(np.mean(term_e)),
            "term_err_std_cm": float(np.std(term_e, ddof=1)) if len(term_e) > 1 else 0.0,
            "episodes_with_handover_mean_pct": float(np.mean(w_ep)),
            "phi1_steps_with_handover_mean_pct": float(np.mean(w_step)),
            "mean_nonzero_handover_w": float(np.mean(w_val)),
        }
    out["POOLED_750"] = {
        "success_mean_pct": float(np.mean(all_succ_ep)),
        "min_err_mean_cm": float(np.mean(all_min_ep)),
        "term_err_mean_cm": float(np.mean(all_term_ep)),
    }
    return out


def run_table4(device: torch.device, unity_port: int) -> None:
    val_sel = json.load(open(OUT_ROOT / "val_checkpoint_selection.json", "r", encoding="utf-8"))["selected_checkpoints"]
    test_ids = list(range(3600, 3650))
    fk = DifferentiableForwardKinematics().to(device)

    rob_runs: Dict[str, List[Dict[str, Any]]] = {
        "spwm_stage4b": [],
        "spwm_stage4a": [],
        "ann_rate": [],
        "ann_rate_pre": [],
        "deep_gru": [],
        "deep_gru_open_loop": [],
    }
    with UnityClosedLoopEnv(port=unity_port, launch_unity=(unity_port == 0), use_compute_shader=True) as unity_env:
        for seed in SEEDS:
            spwm_sel = val_sel["spwm"][str(seed)]
            rob_runs["spwm_stage4b"].append(_eval_robustness_run(
                unity_env, test_ids, fk, "spwm", seed,
                Path(spwm_sel["config_path"]), Path(spwm_sel["checkpoint_path"]),
                OUT_ROOT / "robustness" / f"spwm_stage4b_seed{seed}", f"Rob-SPWM-4b-s{seed}",
                use_handover=True, baseline_handover_mode="residual_gated", device=device,
            ))
            rob_runs["spwm_stage4a"].append(_eval_robustness_run(
                unity_env, test_ids, fk, "spwm", seed,
                Path(spwm_sel["config_path"]), Path(spwm_sel["checkpoint_path"]),
                OUT_ROOT / "robustness" / f"spwm_stage4a_seed{seed}", f"Rob-SPWM-4a-s{seed}",
                use_handover=False, baseline_handover_mode="open_loop", device=device,
            ))
            ann_sel = val_sel["ann_rate"][str(seed)]
            rob_runs["ann_rate"].append(_eval_robustness_run(
                unity_env, test_ids, fk, "ann_rate", seed,
                Path(ann_sel["config_path"]), Path(ann_sel["checkpoint_path"]),
                OUT_ROOT / "robustness" / f"ann_rate_seed{seed}", f"Rob-ANN-s{seed}",
                use_handover=True, baseline_handover_mode="residual_gated", device=device,
            ))
            ann_pre_sel = val_sel["ann_rate_pre"][str(seed)]
            rob_runs["ann_rate_pre"].append(_eval_robustness_run(
                unity_env, test_ids, fk, "ann_rate_pre", seed,
                Path(ann_pre_sel["config_path"]), Path(ann_pre_sel["checkpoint_path"]),
                OUT_ROOT / "robustness" / f"ann_rate_pre_seed{seed}", f"Rob-ANN-Pre-s{seed}",
                use_handover=True, baseline_handover_mode="residual_gated", device=device,
            ))
            gru_sel = val_sel["deep_gru"][str(seed)]
            rob_runs["deep_gru"].append(_eval_robustness_run(
                unity_env, test_ids, fk, "deep_gru", seed,
                Path(gru_sel["config_path"]), Path(gru_sel["checkpoint_path"]),
                OUT_ROOT / "robustness" / f"deep_gru_seed{seed}", f"Rob-GRU-RGH-s{seed}",
                use_handover=True, baseline_handover_mode="residual_gated", device=device,
            ))
            rob_runs["deep_gru_open_loop"].append(_eval_robustness_run(
                unity_env, test_ids, fk, "deep_gru", seed,
                Path(gru_sel["config_path"]), Path(gru_sel["checkpoint_path"]),
                OUT_ROOT / "robustness" / f"deep_gru_open_loop_seed{seed}", f"Rob-GRU-OL-s{seed}",
                use_handover=False, baseline_handover_mode="open_loop", device=device,
            ))

    out = {k: _aggregate_robustness_3seed(v) for k, v in rob_runs.items()}
    with open(OUT_ROOT / "table4_robustness_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    chronicle.log_success("Saved Table IV robustness summary.")


def run_table5(device: torch.device, unity_port: int) -> None:
    out_root = OUT_ROOT / "coincidence_filter_ablation"
    out_root.mkdir(parents=True, exist_ok=True)
    val_sel = json.load(open(OUT_ROOT / "val_checkpoint_selection.json", "r", encoding="utf-8"))["selected_checkpoints"]

    test_ids = list(range(3600, 3650))
    test_ds = EventWorldDataset(test_ids, dataset_dir=DATASET_DIR, cache_data=True)
    meta_by_id = {tid: load_trajectory_metadata(DATASET_DIR, tid) for tid in test_ids}
    gt_meta = load_gt_episode_metadata(DATASET_DIR, test_ids)
    fk = DifferentiableForwardKinematics().to(device)

    filtered_runs: Dict[str, List[Dict[str, Any]]] = {
        "deep_gru_residual_gated_filtered": [],
        "deep_gru_open_loop_filtered": [],
        "ann_rate_stab_residual_gated_filtered": [],
        "ann_rate_pre_stab_residual_gated_filtered": [],
    }

    with UnityClosedLoopEnv(port=unity_port, launch_unity=(unity_port == 0), use_compute_shader=True) as unity_env:
        for seed in SEEDS:
            gru_sel = val_sel["deep_gru"][str(seed)]
            filtered_runs["deep_gru_residual_gated_filtered"].append(evaluate_model_seed_filtered(
                unity_env=unity_env, test_ds=test_ds, meta_by_id=meta_by_id, gt_meta=gt_meta, fk=fk,
                model_type="deep_gru", seed=seed,
                config_path=Path(gru_sel["config_path"]), checkpoint_path=Path(gru_sel["checkpoint_path"]),
                out_dir=out_root / "sensory_noise_1pct" / f"deep_gru_residual_gated_seed{seed}",
                label=f"Filt-1pct-GRU-RGH-s{seed}",
                use_handover=True, baseline_handover_mode="residual_gated",
                event_noise_prob=0.010, assert_zero_trigger=False, device=device,
            ))
            filtered_runs["deep_gru_open_loop_filtered"].append(evaluate_model_seed_filtered(
                unity_env=unity_env, test_ds=test_ds, meta_by_id=meta_by_id, gt_meta=gt_meta, fk=fk,
                model_type="deep_gru", seed=seed,
                config_path=Path(gru_sel["config_path"]), checkpoint_path=Path(gru_sel["checkpoint_path"]),
                out_dir=out_root / "sensory_noise_1pct" / f"deep_gru_open_loop_seed{seed}",
                label=f"Filt-1pct-GRU-OL-s{seed}",
                use_handover=False, baseline_handover_mode="open_loop",
                event_noise_prob=0.010, assert_zero_trigger=False, device=device,
            ))
            ann_sel = val_sel["ann_rate"][str(seed)]
            filtered_runs["ann_rate_stab_residual_gated_filtered"].append(evaluate_model_seed_filtered(
                unity_env=unity_env, test_ds=test_ds, meta_by_id=meta_by_id, gt_meta=gt_meta, fk=fk,
                model_type="ann_rate", seed=seed,
                config_path=Path(ann_sel["config_path"]), checkpoint_path=Path(ann_sel["checkpoint_path"]),
                out_dir=out_root / "sensory_noise_1pct" / f"ann_rate_stab_residual_gated_seed{seed}",
                label=f"Filt-1pct-ANN-Stab-s{seed}",
                use_handover=True, baseline_handover_mode="residual_gated",
                event_noise_prob=0.010, assert_zero_trigger=False, device=device,
            ))
            ann_pre_sel = val_sel["ann_rate_pre"][str(seed)]
            filtered_runs["ann_rate_pre_stab_residual_gated_filtered"].append(evaluate_model_seed_filtered(
                unity_env=unity_env, test_ds=test_ds, meta_by_id=meta_by_id, gt_meta=gt_meta, fk=fk,
                model_type="ann_rate", seed=seed,
                config_path=Path(ann_pre_sel["config_path"]), checkpoint_path=Path(ann_pre_sel["checkpoint_path"]),
                out_dir=out_root / "sensory_noise_1pct" / f"ann_rate_pre_stab_residual_gated_seed{seed}",
                label=f"Filt-1pct-ANN-PreStab-s{seed}",
                use_handover=True, baseline_handover_mode="residual_gated",
                event_noise_prob=0.010, assert_zero_trigger=False, device=device,
            ))

    spwm_4b_eps, spwm_4b_sum = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil_aligned/robustness/spwm_stage4b_seed{seed}", gt_meta, "spwm_stage4b"
    )
    unfilt_gru_rg_eps, unfilt_gru_rg_sum = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil_aligned/robustness/deep_gru_seed{seed}", gt_meta, "deep_gru_residual_gated"
    )
    unfilt_gru_ol_eps, unfilt_gru_ol_sum = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil_aligned/robustness/deep_gru_open_loop_seed{seed}", gt_meta, "deep_gru_open_loop"
    )
    unfilt_ann_stab_eps, unfilt_ann_stab_sum = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil_aligned/robustness/ann_rate_seed{seed}", gt_meta, "ann_rate_stab_residual_gated"
    )
    unfilt_ann_pre_eps, unfilt_ann_pre_sum = _load_existing_unfiltered_1pct_noise_episodes(
        "results/unity_pil_aligned/robustness/ann_rate_pre_seed{seed}", gt_meta, "ann_rate_pre_stab_residual_gated"
    )

    filt_sums: Dict[str, Any] = {}
    filt_eps: Dict[str, List[Dict[str, Any]]] = {}
    for k, runs in filtered_runs.items():
        filt_sums[k] = _aggregate_3seed_filtered(runs, gt_meta, k)
        eps_all: List[Dict[str, Any]] = []
        for r in runs:
            eps_all.extend(r["episodes"])
        filt_eps[k] = eps_all

    rng = np.random.default_rng(42)
    vs_spwm_tests = {
        "SPWM_vs_Deep_GRU_ResGated_Filtered": _compare_paired_episodes(
            spwm_4b_eps, filt_eps["deep_gru_residual_gated_filtered"], rng
        ),
        "SPWM_vs_Deep_GRU_OpenLoop_Filtered": _compare_paired_episodes(
            spwm_4b_eps, filt_eps["deep_gru_open_loop_filtered"], rng
        ),
        "SPWM_vs_ANN_Rate_Stab_Filtered": _compare_paired_episodes(
            spwm_4b_eps, filt_eps["ann_rate_stab_residual_gated_filtered"], rng
        ),
        "SPWM_vs_ANN_Rate_PreStab_Filtered": _compare_paired_episodes(
            spwm_4b_eps, filt_eps["ann_rate_pre_stab_residual_gated_filtered"], rng
        ),
    }
    filter_gain_tests = {
        "Deep_GRU_ResGated_Filt_vs_Unfilt": _compare_paired_episodes(
            filt_eps["deep_gru_residual_gated_filtered"], unfilt_gru_rg_eps, rng
        ),
        "Deep_GRU_OpenLoop_Filt_vs_Unfilt": _compare_paired_episodes(
            filt_eps["deep_gru_open_loop_filtered"], unfilt_gru_ol_eps, rng
        ),
        "ANN_Rate_Stab_Filt_vs_Unfilt": _compare_paired_episodes(
            filt_eps["ann_rate_stab_residual_gated_filtered"], unfilt_ann_stab_eps, rng
        ),
        "ANN_Rate_PreStab_Filt_vs_Unfilt": _compare_paired_episodes(
            filt_eps["ann_rate_pre_stab_residual_gated_filtered"], unfilt_ann_pre_eps, rng
        ),
    }

    payload = {
        "evaluation_protocol": "unity_physx4_pil_aligned",
        "unfiltered_1pct_noise": {
            "spwm_stage4b": spwm_4b_sum,
            "deep_gru_residual_gated": unfilt_gru_rg_sum,
            "deep_gru_open_loop": unfilt_gru_ol_sum,
            "ann_rate_stab_residual_gated": unfilt_ann_stab_sum,
            "ann_rate_pre_stab_residual_gated": unfilt_ann_pre_sum,
        },
        "filtered_1pct_noise": filt_sums,
        "paired_tests_spwm_vs_filtered": vs_spwm_tests,
        "paired_tests_filter_gain": filter_gain_tests,
    }
    with open(out_root / "coincidence_filter_ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    chronicle.log_success("Saved Table V coincidence-filter summary.")


def run_forensics_and_stats(device: torch.device, unity_port: int) -> None:
    val_sel = json.load(open(OUT_ROOT / "val_checkpoint_selection.json", "r", encoding="utf-8"))["selected_checkpoints"]
    test_ids = list(range(3600, 3650))
    test_ds = EventWorldDataset(test_ids, dataset_dir=DATASET_DIR, cache_data=True)
    meta_by_id = {tid: load_trajectory_metadata(DATASET_DIR, tid) for tid in test_ids}
    gt_meta = load_gt_episode_metadata(DATASET_DIR, test_ids)
    fk = DifferentiableForwardKinematics().to(device)

    # 1. Fig. 2 Forensics for SPWM (RGH) Nominal N=150
    def _compute_fig2_forensics(
        root: Path,
        label: str,
        *,
        subdir_tmpl: str = "ablations/stage4b_seed{seed}",
        include_failures: bool = True,
    ) -> Dict[str, Any]:
        rel_offsets = list(range(-3, 11))  # [t_contact - 3, t_contact + 10]
        traj_curves: Dict[int, List[float]] = {off: [] for off in rel_offsets}
        fail_counts = {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "missed_latch": 0,
            "pos_ge_3cm": 0,
            "rot_ge_005rad": 0,
            "so3_only": 0,
            "vel_fail": 0,
        }
        by_plane: Dict[str, List[bool]] = {"Low": [], "Mid": [], "High": []}
        by_mass: Dict[str, List[bool]] = {"Light": [], "Med": [], "Heavy": []}

        for seed in SEEDS:
            p = root / subdir_tmpl.format(seed=seed) / "mppi_benchmark_metrics.json"
            if not p.is_file():
                continue
            doc = json.load(open(p, "r", encoding="utf-8"))
            for ep in doc["episodes"]:
                tid = int(ep["trajectory_id"])
                t_contact = int(gt_meta[tid]["t_c"]) + 7
                t_start = max(5, t_contact - 20)
                errs = ep["step_errors_cm"]
                for off in rel_offsets:
                    t = t_contact + off
                    idx = t - t_start
                    if 0 <= idx < len(errs):
                        traj_curves[off].append(float(errs[idx]))

                if include_failures:
                    fail_counts["total"] += 1
                    succ = bool(ep["grasp_success"])
                    if succ:
                        fail_counts["passed"] += 1
                    else:
                        fail_counts["failed"] += 1
                        attached = bool(ep["payload_attached"])
                        rot_err = float(ep["grasp_rot_error_rad"])
                        # Check terminal window [t_grasp-4 .. t_grasp]
                        t_grasp = int(gt_meta[tid]["t_grasp"])
                        w_start = max(0, (t_grasp - 4) - 4)
                        w_end = max(w_start + 1, (t_grasp - 4) + 1)
                        pos_ok = all(e < 3.0 for e in errs[w_start:w_end]) if len(errs) >= w_end else (float(ep["terminal_placement_error_cm"]) < 3.0)
                        rot_ok = rot_err < 0.05
                        if not attached:
                            fail_counts["missed_latch"] += 1
                        if not pos_ok:
                            fail_counts["pos_ge_3cm"] += 1
                        if not rot_ok:
                            fail_counts["rot_ge_005rad"] += 1
                        if attached and pos_ok and not rot_ok:
                            fail_counts["so3_only"] += 1
                        if attached and pos_ok and rot_ok:
                            fail_counts["vel_fail"] += 1

                    plane = ep["elevation_plane"]
                    if plane in by_plane:
                        by_plane[plane].append(succ)
                    mass = float(ep["payload_mass"])
                    m_bin = "Light" if mass < 2.2 else ("Med" if mass < 3.4 else "Heavy")
                    by_mass[m_bin].append(succ)

        return {
            "label": label,
            "ee_err_around_tc": {str(off): float(np.mean(vals)) if vals else float("nan") for off, vals in traj_curves.items()},
            "failure_modes": fail_counts if include_failures else {},
            "by_plane_success_pct": {k: float(np.mean(v) * 100.0) if v else 0.0 for k, v in by_plane.items()} if include_failures else {},
            "by_mass_success_pct": {k: float(np.mean(v) * 100.0) if v else 0.0 for k, v in by_mass.items()} if include_failures else {},
        }

    fig2_aligned = _compute_fig2_forensics(
        OUT_ROOT, "aligned_cw_sa", subdir_tmpl="ablations/stage4b_seed{seed}", include_failures=True
    )
    fig2_pre = _compute_fig2_forensics(
        OUT_ROOT,
        "ann_rate_pre_cw_sa_2stage_aligned",
        subdir_tmpl="baselines/ann_rate_pre_residual_gated_seed{seed}",
        include_failures=False,
    )

    # 2. Fig. 4 Seed 42 ALIF vs LIF vs ANN-Rate
    spwm_info = val_sel["spwm"]["42"]
    ann_info = val_sel["ann_rate"]["42"]
    spwm_cfg = ExperimentConfig.load(spwm_info["config_path"])
    ann_cfg = ExperimentConfig.load(ann_info["config_path"])
    lif_cfg = ExperimentConfig.load(REPO_ROOT / "results/cw_sa_aligned/spwm_lif_seed42/config.yaml")

    spwm_alif = SPWM.from_config(spwm_cfg).to(device)
    spwm_alif.load_state_dict(_load_state(Path(spwm_info["checkpoint_path"]), device), strict=True)
    spwm_alif.eval()

    spwm_lif = SPWM.from_config(lif_cfg).to(device)
    spwm_lif.load_state_dict(_load_state(REPO_ROOT / "results/cw_sa_aligned/spwm_lif_seed42/model.pt", device), strict=True)
    spwm_lif.eval()

    ann_raw = ANNWorldModel.from_config(ann_cfg).to(device)
    ann_raw.load_state_dict(_load_state(Path(ann_info["checkpoint_path"]), device), strict=True)
    ann_raw.eval()
    from experiments.eval.benchmark_mppi_control import _BaselineModelWrapper
    ann_wrap = _BaselineModelWrapper(ann_raw, "ann_rate", ann_raw.m1, ann_raw.physical_decoder)

    rep_alif = _measure_representation_noise_and_dispersion(spwm_alif, test_ds, 42, device)
    rep_lif = _measure_representation_noise_and_dispersion(spwm_lif, test_ds, 42, device)
    rep_ann = _measure_representation_noise_and_dispersion(ann_raw, test_ds, 42, device)

    with UnityClosedLoopEnv(port=unity_port, launch_unity=(unity_port == 0), use_compute_shader=True) as unity_env:
        ctrl_alif = LatentMPPIController(spwm_alif.m1, spwm_alif.physical_decoder, spwm_cfg.mppi, fk, device=device)
        pil_alif = _measure_unity_pil_closed_loop_dynamics(spwm_alif, spwm_alif, ctrl_alif, fk, test_ds, meta_by_id, unity_env, device, 42)

        ctrl_lif = LatentMPPIController(spwm_lif.m1, spwm_lif.physical_decoder, lif_cfg.mppi, fk, device=device)
        pil_lif = _measure_unity_pil_closed_loop_dynamics(spwm_lif, spwm_lif, ctrl_lif, fk, test_ds, meta_by_id, unity_env, device, 42)

        ctrl_ann = LatentMPPIController(ann_raw.m1, ann_raw.physical_decoder, ann_cfg.mppi, fk, device=device)
        pil_ann = _measure_unity_pil_closed_loop_dynamics(ann_wrap, ann_raw, ctrl_ann, fk, test_ds, meta_by_id, unity_env, device, 42)

    fig4_data = {
        "representation": {
            "spwm_alif": rep_alif,
            "spwm_lif": rep_lif,
            "ann_rate": rep_ann,
        },
        "unity_pil_ood": {
            "spwm_alif": pil_alif,
            "spwm_lif": pil_lif,
            "ann_rate": pil_ann,
        },
    }
    with open(OUT_ROOT / "forensics_and_fig2_fig4.json", "w", encoding="utf-8") as f:
        json.dump({"fig2_aligned": fig2_aligned, "fig2_pre_cw_sa": fig2_pre, "fig4_alif_lif_ann": fig4_data}, f, indent=2)

    # 3. Paired Significance Tests (McNemar + Wilcoxon + 10,000 bootstrap CIs)
    def _load_pooled(tmpl: str) -> List[Dict[str, Any]]:
        eps: List[Dict[str, Any]] = []
        for s in SEEDS:
            eps.extend(json.load(open(OUT_ROOT / tmpl.format(seed=s) / "mppi_benchmark_metrics.json"))["episodes"])
        return eps

    def _load_rob_pooled(tmpl: str) -> Dict[str, List[Dict[str, Any]]]:
        by_c: Dict[str, List[Dict[str, Any]]] = {}
        for s in SEEDS:
            doc = json.load(open(OUT_ROOT / "robustness" / tmpl.format(seed=s) / "robustness_metrics.json"))
            for cname, eps in doc["mppi_episodes"].items():
                by_c.setdefault(cname, []).extend(eps)
        return by_c

    rng = np.random.default_rng(42)
    spwm_4b = _load_pooled("ablations/stage4b_seed{seed}")
    spwm_4a = _load_pooled("ablations/stage4a_seed{seed}")
    ann_rg = _load_pooled("baselines/ann_rate_residual_gated_seed{seed}")
    ann_ol = _load_pooled("baselines/ann_rate_open_loop_seed{seed}")
    rssm_rg = _load_pooled("baselines/rssm_residual_gated_seed{seed}")
    gru_rg = _load_pooled("baselines/deep_gru_residual_gated_seed{seed}")
    gru_ol = _load_pooled("baselines/deep_gru_open_loop_seed{seed}")

    table2_tests = {
        "SPWM_vs_SPWM_OL": _compare_episode_lists(spwm_4b, spwm_4a, rng),
        "SPWM_vs_Deep_GRU_RGH": _compare_episode_lists(spwm_4b, gru_rg, rng),
        "SPWM_vs_Deep_GRU_OL": _compare_episode_lists(spwm_4b, gru_ol, rng),
        "SPWM_vs_ANN_Rate_RGH": _compare_episode_lists(spwm_4b, ann_rg, rng),
        "SPWM_vs_ANN_Rate_OL": _compare_episode_lists(spwm_4b, ann_ol, rng),
        "SPWM_vs_Continuous_RSSM_RGH": _compare_episode_lists(spwm_4b, rssm_rg, rng),
    }

    rob_4b = _load_rob_pooled("spwm_stage4b_seed{seed}")
    rob_4a = _load_rob_pooled("spwm_stage4a_seed{seed}")
    rob_ann = _load_rob_pooled("ann_rate_seed{seed}")
    rob_gru = _load_rob_pooled("deep_gru_seed{seed}")
    rob_gru_ol = _load_rob_pooled("deep_gru_open_loop_seed{seed}")

    table4_tests: Dict[str, Any] = {}
    all_4b, all_4a, all_ann, all_gru, all_gru_ol = [], [], [], [], []
    for cname in rob_4b:
        table4_tests[cname] = {
            "SPWM_vs_SPWM_OL": _compare_episode_lists(rob_4b[cname], rob_4a[cname], rng),
            "SPWM_vs_Deep_GRU_RGH": _compare_episode_lists(rob_4b[cname], rob_gru[cname], rng),
            "SPWM_vs_Deep_GRU_OL": _compare_episode_lists(rob_4b[cname], rob_gru_ol[cname], rng),
            "SPWM_vs_ANN_Rate_RGH": _compare_episode_lists(rob_4b[cname], rob_ann[cname], rng),
        }
        all_4b.extend(rob_4b[cname])
        all_4a.extend(rob_4a[cname])
        all_ann.extend(rob_ann[cname])
        all_gru.extend(rob_gru[cname])
        all_gru_ol.extend(rob_gru_ol[cname])

    table4_pooled = {
        "SPWM_vs_SPWM_OL": _compare_episode_lists(all_4b, all_4a, rng),
        "SPWM_vs_Deep_GRU_RGH": _compare_episode_lists(all_4b, all_gru, rng),
        "SPWM_vs_Deep_GRU_OL": _compare_episode_lists(all_4b, all_gru_ol, rng),
        "SPWM_vs_ANN_Rate_RGH": _compare_episode_lists(all_4b, all_ann, rng),
    }

    with open(OUT_ROOT / "paired_significance_tests.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "evaluation_protocol": "unity_physx4_pil_aligned",
                "table2_paired_tests": table2_tests,
                "table4_paired_tests": table4_tests,
                "table4_pooled_750_tests": table4_pooled,
            },
            f,
            indent=2,
        )
    chronicle.log_success("Saved forensics and paired significance tests.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aligned Evaluation Suite Runner")
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["val", "table1", "table2_3", "table4", "table5", "forensics", "all"],
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.stage in ("val", "all"):
        run_val_selection(device, args.unity_port)
    if args.stage in ("table1", "all"):
        run_table1(device)
    if args.stage in ("table2_3", "all"):
        run_table2_3(device, args.unity_port)
    if args.stage in ("table4", "all"):
        run_table4(device, args.unity_port)
    if args.stage in ("table5", "all"):
        run_table5(device, args.unity_port)
    if args.stage in ("forensics", "all"):
        run_forensics_and_stats(device, args.unity_port)


if __name__ == "__main__":
    main()
