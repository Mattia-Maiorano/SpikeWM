#!/usr/bin/env python3
"""
Phase 2.1: Hyperparameter Sensitivity Audit on ANN-Rate (Seed 42).

Executes a two-stage successive-halving sweep over the 3x3 grid:
  lr in {5e-5, 1e-4, 3e-4} x weight_decay in {1e-4, 5e-4, 1e-3}
across Phase 0 (RepresentationPhaseStrategy) + Phase 1 (M1PhaseStrategy) on MPS:
  - Stage 1: Full 9-config screening (5 Phase 0 epochs + 5 Phase 1 epochs, batch_size=64).
  - Stage 2: Refines the top-ranked config (lowest Phase 1 val_loss_m1) to 20 Phase 0 + 30 Phase 1 epochs.
  - Evaluates the Stage-2 tuned ANN-Rate checkpoint in Unity PhysX 4 PIL on [3600, 3649]
    and compares directly against the canonical (lr=1e-4, wd=5e-4) baseline.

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

from experiments.eval.benchmark_mppi_control import (
    EpisodeResult,
    _BaselineModelWrapper,
    load_trajectory_metadata,
    run_episode,
    summarize_handover_telemetry,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset, create_dataloaders_from_config
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.training.losses import SPWMLoss
from spwm.training.phases.m1_nominal import M1PhaseStrategy
from spwm.training.phases.representation import RepresentationPhaseStrategy
from spwm.utils.reproducibility import set_seed


LR_GRID = (5e-5, 1e-4, 3e-4)
WD_GRID = (1e-4, 5e-4, 1e-3)


def _train_single_config(
    base_cfg: ExperimentConfig,
    dataloaders: Dict[str, Any],
    lr: float,
    wd: float,
    rep_epochs: int,
    m1_epochs: int,
    run_dir: Path,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    metrics_path = run_dir / "config_metrics.json"
    ckpt_path = run_dir / "best_model.pt"
    if metrics_path.is_file() and ckpt_path.is_file():
        chronicle.log_info(f"CACHED ANN-Rate sweep config lr={lr:.0e}, wd={wd:.0e} -> {metrics_path}")
        return json.load(open(metrics_path, "r", encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    cfg_rep = replace(
        base_cfg,
        project=replace(base_cfg.project, seed=seed),
        training=replace(base_cfg.training, mode="train_representation", epochs=rep_epochs, learning_rate=lr, weight_decay=wd),
    )
    model = ANNWorldModel.from_config(cfg_rep).to(device)
    loss_fn = SPWMLoss.from_config(cfg_rep.loss).to(device)

    # Phase 0: Representation
    rep_strategy = RepresentationPhaseStrategy(model=model, cfg=cfg_rep, loss_fn=loss_fn, device=device)
    rep_strategy.setup()
    rep_strategy.verify_gradient_isolation()

    best_rep_val = float("inf")
    best_rep_state: Dict[str, torch.Tensor] | None = None
    rep_history: List[Dict[str, float]] = []

    t_start_total = time.perf_counter()
    for ep in range(1, rep_epochs + 1):
        t0 = time.perf_counter()
        tr_losses = [float(rep_strategy.train_step(b, epoch=ep)["train_loss"]) for b in dataloaders["train"]]
        va_losses: List[float] = []
        va_pos: List[float] = []
        for b in dataloaders["val"]:
            vm = rep_strategy.validate_step(b)
            va_losses.append(float(vm["val_loss"]))
            va_pos.append(float(vm["val_pos_err"]))
        mean_tr = float(np.mean(tr_losses))
        mean_va = float(np.mean(va_losses))
        mean_pos = float(np.mean(va_pos))
        dt_ep = time.perf_counter() - t0
        rep_history.append({
            "epoch": ep,
            "train_loss": mean_tr,
            "val_loss": mean_va,
            "val_pos_err": mean_pos,
            "duration": dt_ep,
        })
        if mean_va < best_rep_val:
            best_rep_val = mean_va
            best_rep_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        chronicle.log_info(
            f"[lr={lr:.0e} wd={wd:.0e}][Phase 0] Ep {ep:02d}/{rep_epochs:02d} | "
            f"Train={mean_tr:.4f} | Val={mean_va:.4f} | PosErr={mean_pos:.4f} | {dt_ep:.1f}s"
        )

    if best_rep_state is not None:
        model.load_state_dict(best_rep_state, strict=True)

    # Phase 1: M1 Latent Predictor
    cfg_m1 = replace(
        base_cfg,
        project=replace(base_cfg.project, seed=seed),
        training=replace(base_cfg.training, mode="train_m1", epochs=m1_epochs, learning_rate=lr, weight_decay=wd),
    )
    m1_strategy = M1PhaseStrategy(model=model, cfg=cfg_m1, loss_fn=loss_fn, device=device)
    m1_strategy.setup()
    m1_strategy.verify_gradient_isolation()

    best_m1_val = float("inf")
    best_m1_pos = float("inf")
    m1_history: List[Dict[str, float]] = []

    for ep in range(1, m1_epochs + 1):
        t0 = time.perf_counter()
        tr_m1 = [float(m1_strategy.train_step(b, epoch=ep)["train_loss_m1"]) for b in dataloaders["train"]]
        va_m1: List[float] = []
        va_pos_m1: List[float] = []
        for b in dataloaders["val"]:
            vm = m1_strategy.validate_step(b)
            va_m1.append(float(vm["val_loss_m1"]))
            va_pos_m1.append(float(vm["val_pos_err"]))
        mean_tr = float(np.mean(tr_m1))
        mean_va = float(np.mean(va_m1))
        mean_pos = float(np.mean(va_pos_m1))
        dt_ep = time.perf_counter() - t0
        m1_history.append({
            "epoch": ep,
            "train_loss_m1": mean_tr,
            "val_loss_m1": mean_va,
            "val_pos_err": mean_pos,
            "duration": dt_ep,
        })
        if mean_va < best_m1_val:
            best_m1_val = mean_va
            best_m1_pos = mean_pos
            torch.save({"model_state": model.state_dict(), "lr": lr, "wd": wd}, ckpt_path)
        chronicle.log_info(
            f"[lr={lr:.0e} wd={wd:.0e}][Phase 1] Ep {ep:02d}/{m1_epochs:02d} | "
            f"TrainM1={mean_tr:.4f} | ValM1={mean_va:.4f} | PosErr={mean_pos:.4f} | {dt_ep:.1f}s"
        )

    total_sec = time.perf_counter() - t_start_total
    result = {
        "lr": float(lr),
        "weight_decay": float(wd),
        "rep_epochs": int(rep_epochs),
        "m1_epochs": int(m1_epochs),
        "best_phase0_val_loss": float(best_rep_val),
        "best_phase1_val_loss_m1": float(best_m1_val),
        "best_phase1_val_pos_err": float(best_m1_pos),
        "wall_clock_sec": float(total_sec),
        "checkpoint_path": str(ckpt_path),
        "phase0_history": rep_history,
        "phase1_history": m1_history,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="ANN-Rate Hyperparameter Sensitivity Audit (Seed 42).")
    parser.add_argument("--config", type=str, default="results/ann_ablation/seed_42_m1/config.yaml")
    parser.add_argument("--output-dir", type=str, default="results/ann_ablation/tuning_audit_seed42")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stage1-rep-epochs", type=int, default=5)
    parser.add_argument("--stage1-m1-epochs", type=int, default=5)
    parser.add_argument("--stage2-rep-epochs", type=int, default=20)
    parser.add_argument("--stage2-m1-epochs", type=int, default=30)
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--unity-port", type=int, default=0)
    args = parser.parse_args()

    train_device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = ExperimentConfig.load(args.config)
    base_cfg = replace(base_cfg, data=replace(base_cfg.data, batch_size=args.batch_size))
    chronicle.log_info(
        f"Loading dataset (batch_size={args.batch_size}, train_device={train_device}) for ANN-Rate 3x3 tuning audit..."
    )
    dataloaders = create_dataloaders_from_config(
        base_cfg,
        batch_size=args.batch_size,
        cache_data=True,
        strict_dataset=True,
    )

    # Stage 1: Full 3x3 Grid Screening
    stage1_results: List[Dict[str, Any]] = []
    for lr in LR_GRID:
        for wd in WD_GRID:
            tag = f"stage1_lr{lr:.0e}_wd{wd:.0e}"
            res = _train_single_config(
                base_cfg=base_cfg,
                dataloaders=dataloaders,
                lr=lr,
                wd=wd,
                rep_epochs=args.stage1_rep_epochs,
                m1_epochs=args.stage1_m1_epochs,
                run_dir=out_dir / tag,
                seed=args.seed,
                device=train_device,
            )
            stage1_results.append(res)

    best_stage1 = min(stage1_results, key=lambda r: float(r["best_phase1_val_loss_m1"]))
    chronicle.log_success(
        f"Stage 1 winner: lr={best_stage1['lr']:.0e}, wd={best_stage1['weight_decay']:.0e} "
        f"(val_loss_m1={best_stage1['best_phase1_val_loss_m1']:.4f})"
    )

    # Stage 2: Refinement of Top Winner
    stage2_res = _train_single_config(
        base_cfg=base_cfg,
        dataloaders=dataloaders,
        lr=float(best_stage1["lr"]),
        wd=float(best_stage1["weight_decay"]),
        rep_epochs=args.stage2_rep_epochs,
        m1_epochs=args.stage2_m1_epochs,
        run_dir=out_dir / f"stage2_best_lr{best_stage1['lr']:.0e}_wd{best_stage1['weight_decay']:.0e}",
        seed=args.seed,
        device=train_device,
    )

    # Unity PhysX 4 PIL Evaluation on [3600, 3649] (CPU for low-latency single-sample MPPI)
    eval_device = torch.device("cpu")
    dataset_dir = Path("sim/ExportedTrajectories")
    test_ids = list(range(3600, 3650))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    meta_by_id = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}
    fk = DifferentiableForwardKinematics().to(eval_device)

    ann_tuned = ANNWorldModel.from_config(base_cfg).to(eval_device)
    ckpt = torch.load(stage2_res["checkpoint_path"], map_location=eval_device, weights_only=False)
    ann_tuned.load_state_dict(ckpt["model_state"], strict=True)
    ann_tuned.eval()
    ann_wrap = _BaselineModelWrapper(ann_tuned, "ann_rate", ann_tuned.m1, ann_tuned.physical_decoder)
    ctrl = LatentMPPIController(ann_tuned.m1, ann_tuned.physical_decoder, base_cfg.mppi, fk, device=eval_device)

    ep_results: List[EpisodeResult] = []
    with UnityClosedLoopEnv(
        port=args.unity_port,
        launch_unity=(args.unity_port == 0),
        use_compute_shader=True,
    ) as unity_env:
        for idx in range(len(test_ds)):
            item = test_ds[idx]
            tid = int(item["trajectory_id"])
            mass, shape = meta_by_id[tid]
            ep = run_episode(
                model=ann_wrap,
                controller=ctrl,
                fk=fk,
                events=item["events"].unsqueeze(0).to(eval_device),
                q_gt=item["joint_positions"].to(eval_device),
                phase_flags=item["phase_flags"].to(eval_device),
                traj_id=tid,
                payload_mass=mass,
                payload_shape=shape,
                device=eval_device,
                actions=item["actions"].unsqueeze(0).to(eval_device),
                p_gt=item["joint_velocities"].to(eval_device),
                use_handover=True,
                use_lookahead=True,
                physics_in_loop=False,
                handover_dist_threshold=0.026,
                baseline_handover_mode="residual_gated",
                unity_env=unity_env,
            )
            ep_results.append(ep)

    ho_stats = summarize_handover_telemetry(ep_results)
    tuned_pil_metrics = {
        "grasp_success_rate_pct": float(np.mean([r.grasp_success for r in ep_results]) * 100.0),
        "terminal_placement_accuracy_cm": float(np.mean([r.min_placement_error_cm for r in ep_results])),
        "terminal_error_cm": float(np.mean([r.terminal_placement_error_cm for r in ep_results])),
        "mean_joint_accel_rad_s2": float(np.mean([r.mean_joint_accel_rad_s2 for r in ep_results])),
        "handover_telemetry": ho_stats,
    }

    canonical_path = Path("results/unity_pil/baselines/ann_rate_residual_gated_seed42/mppi_benchmark_metrics.json")
    canonical_metrics = (
        json.load(open(canonical_path, "r", encoding="utf-8"))["overall_metrics"]
        if canonical_path.is_file()
        else None
    )

    summary = {
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr_grid": list(LR_GRID),
        "wd_grid": list(WD_GRID),
        "stage1_results": [
            {
                "lr": r["lr"],
                "weight_decay": r["weight_decay"],
                "best_phase0_val_loss": r["best_phase0_val_loss"],
                "best_phase1_val_loss_m1": r["best_phase1_val_loss_m1"],
                "best_phase1_val_pos_err": r["best_phase1_val_pos_err"],
                "wall_clock_sec": r["wall_clock_sec"],
            }
            for r in stage1_results
        ],
        "stage1_winner": {
            "lr": best_stage1["lr"],
            "weight_decay": best_stage1["weight_decay"],
            "best_phase1_val_loss_m1": best_stage1["best_phase1_val_loss_m1"],
        },
        "stage2_refined": {
            "lr": stage2_res["lr"],
            "weight_decay": stage2_res["weight_decay"],
            "rep_epochs": stage2_res["rep_epochs"],
            "m1_epochs": stage2_res["m1_epochs"],
            "best_phase0_val_loss": stage2_res["best_phase0_val_loss"],
            "best_phase1_val_loss_m1": stage2_res["best_phase1_val_loss_m1"],
            "best_phase1_val_pos_err": stage2_res["best_phase1_val_pos_err"],
            "wall_clock_sec": stage2_res["wall_clock_sec"],
            "checkpoint_path": stage2_res["checkpoint_path"],
            "unity_pil_test_metrics": tuned_pil_metrics,
        },
        "canonical_seed42_unity_pil_metrics": canonical_metrics,
    }
    summary_path = out_dir / "audit_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    chronicle.log_success(f"ANN-Rate hyperparameter audit summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
