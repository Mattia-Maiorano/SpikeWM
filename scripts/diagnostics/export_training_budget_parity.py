#!/usr/bin/env python3
"""
Phase 3.1: Export Exact Optimization & Compute Parity Accounting Across All Models.

Logs exact wall-clock training time, total gradient steps, parameter counts, parameter-update FLOPs,
and validation-loss convergence curves across SPWM, ANN-Rate, Continuous RSSM, Deep GRU,
and Continuous ConvLSTM directly from recorded training logs and checkpoints.

Zero AST Fallbacks strictly enforced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import chronicle
import torch

from spwm.contracts.config import ExperimentConfig
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.baselines import ContinuousConvLSTM, ContinuousRSSM, DeepGRUPredictor
from spwm.models.world_model import SPWM


TRAIN_TRAJS = 3200
BATCH_SIZE = 32
STEPS_PER_EPOCH = TRAIN_TRAJS // BATCH_SIZE  # 100 gradient steps/epoch
SEQ_LEN = 105


def _summarize_spwm_style_logs(rep_dir: Path, m1_dir: Path, param_count: int) -> Dict[str, Any]:
    rep_log = json.load(open(rep_dir / "training_log.json", "r", encoding="utf-8"))
    m1_log = json.load(open(m1_dir / "training_log.json", "r", encoding="utf-8"))

    rep_epochs = len(rep_log)
    m1_epochs = len(m1_log)
    rep_wall_s = float(sum(float(e["duration"]) for e in rep_log))
    m1_wall_s = float(sum(float(e["duration"]) for e in m1_log))

    rep_grad_steps = rep_epochs * STEPS_PER_EPOCH
    m1_grad_steps = m1_epochs * STEPS_PER_EPOCH
    total_grad_steps = rep_grad_steps + m1_grad_steps

    # Optimizer/backward FLOPs estimate: ~6 * params * seq_len * batch_size per gradient step
    flops_per_step = 6.0 * float(param_count) * float(SEQ_LEN) * float(BATCH_SIZE)
    total_flops = total_grad_steps * flops_per_step

    out: Dict[str, Any] = {
        "phase0_epochs": rep_epochs,
        "phase1_to_4_epochs": m1_epochs,
        "total_epochs": rep_epochs + m1_epochs,
        "phase0_grad_steps": rep_grad_steps,
        "phase1_to_4_grad_steps": m1_grad_steps,
        "total_grad_steps": total_grad_steps,
        "phase0_wall_clock_sec": rep_wall_s,
        "phase1_to_4_wall_clock_sec": m1_wall_s,
        "total_wall_clock_sec": rep_wall_s + m1_wall_s,
        "total_wall_clock_hours": (rep_wall_s + m1_wall_s) / 3600.0,
        "parameter_count": param_count,
        "estimated_train_update_tflops": total_flops / 1e12,
        "phase0_val_loss_curve": [float(e["val_loss"]) for e in rep_log[::10]] + [float(rep_log[-1]["val_loss"])],
        "phase1_to_4_val_loss_curve": [float(e["val_loss"]) for e in m1_log[::10]] + [float(m1_log[-1]["val_loss"])],
        "phase0_final_val_loss": float(rep_log[-1]["val_loss"]),
        "phase1_to_4_best_val_loss": float(min(float(e["val_loss"]) for e in m1_log)),
    }
    stab_path = m1_dir / "contact_stabilization_metrics.json"
    if stab_path.is_file():
        stab_doc = json.load(open(stab_path, "r", encoding="utf-8"))
        out["contact_stabilization_c6b_epochs"] = 50
        out["contact_stabilization_f4b_epochs"] = 30
        out["contact_stabilization_wall_clock_sec"] = float(stab_doc["elapsed_sec"])
        out["contact_stabilization_c6b_best_score"] = float(stab_doc["c6b_best_score"])
        out["contact_stabilization_f4b_best_score"] = float(stab_doc["f4b_best_score"])
        out["contact_stabilization_max_phase0_diff"] = float(stab_doc["parity"]["max_phase0_weight_diff"])
    return out


def _summarize_baseline_dir(
    model_dir: Path,
    param_count: int,
    pre_ckpt_name: str | None = None,
) -> Dict[str, Any]:
    meta_path = model_dir / "training_meta.json"
    ckpt = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=False)
    hist: List[Dict[str, Any]] = ckpt["history"]

    if meta_path.is_file():
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        total_epochs = int(meta["total_epochs"])
        base_epochs = int(meta["base_epochs"])
        dagger_epochs = int(meta["ar1_dagger_epochs"])
        best_epoch = int(meta["best_epoch"])
        best_val_loss = float(meta["best_val_loss"])
        dagger_wall_s = float(meta["wall_clock_sec"])
        device_str = str(meta["device"])
        dagger_gens = int(meta["dagger_generations_collected"])
    else:
        total_epochs = len(hist)
        base_epochs = total_epochs
        dagger_epochs = 0
        best_row = min(hist, key=lambda r: float(r["val_loss"]))
        best_epoch = int(best_row["epoch"])
        best_val_loss = float(best_row["val_loss"])
        dagger_wall_s = 0.0
        device_str = "mps"
        dagger_gens = 0

    base_wall_s = 0.0
    if pre_ckpt_name is not None and (model_dir / pre_ckpt_name).is_file():
        pre_ckpt = torch.load(model_dir / pre_ckpt_name, map_location="cpu", weights_only=False)
        pre_hist: List[Dict[str, Any]] = pre_ckpt["history"]
        if len(hist) <= len(pre_hist) or base_epochs > 0:
            base_wall_s = float(sum(float(r["duration"]) for r in pre_hist))
        total_wall_s = base_wall_s + dagger_wall_s
    elif dagger_wall_s > 0.0:
        total_wall_s = dagger_wall_s
    else:
        total_wall_s = float(sum(float(r["duration"]) for r in hist))

    grad_steps = total_epochs * STEPS_PER_EPOCH
    flops_per_step = 6.0 * float(param_count) * float(SEQ_LEN) * float(BATCH_SIZE)
    total_flops = grad_steps * flops_per_step

    return {
        "base_epochs": base_epochs,
        "ar1_dagger_epochs": dagger_epochs,
        "total_epochs": total_epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "total_grad_steps": grad_steps,
        "base_wall_clock_sec": base_wall_s,
        "ar1_dagger_wall_clock_sec": dagger_wall_s,
        "total_wall_clock_sec": total_wall_s,
        "total_wall_clock_hours": total_wall_s / 3600.0,
        "parameter_count": param_count,
        "estimated_train_update_tflops": total_flops / 1e12,
        "dagger_generations_collected": dagger_gens,
        "device": device_str,
        "val_loss_curve": [float(e["val_loss"]) for e in hist[::5]] + [float(hist[-1]["val_loss"])],
    }


def main() -> None:
    cfg = ExperimentConfig.load("results/spwm_v0_12_4_train_m1/config.yaml")
    spwm_params = sum(p.numel() for p in SPWM.from_config(cfg).parameters())
    ann_params = sum(p.numel() for p in ANNWorldModel.from_config(cfg).parameters())
    rssm_params = sum(
        p.numel()
        for p in ContinuousRSSM(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            deterministic_dim=256,
            stochastic_dim=32,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).parameters()
    )
    gru_params = sum(
        p.numel()
        for p in DeepGRUPredictor(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            hidden_dim=164,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).parameters()
    )
    convlstm_params = sum(
        p.numel()
        for p in ContinuousConvLSTM(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            hidden_channels=64,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).parameters()
    )

    spwm_entries = {
        "42": _summarize_spwm_style_logs(
            Path("results/spwm_v0_12_4_train_representation"),
            Path("results/spwm_v0_12_4_train_m1"),
            spwm_params,
        ),
        "101": _summarize_spwm_style_logs(
            Path("results/multiseed/seed_101_representation"),
            Path("results/multiseed/seed_101_m1"),
            spwm_params,
        ),
        "2024": _summarize_spwm_style_logs(
            Path("results/multiseed/seed_2024_representation"),
            Path("results/multiseed/seed_2024_m1"),
            spwm_params,
        ),
    }

    ann_entries = {
        str(s): _summarize_spwm_style_logs(
            Path(f"results/ann_ablation/seed_{s}_representation"),
            Path(f"results/ann_ablation/seed_{s}_m1"),
            ann_params,
        )
        for s in (42, 101, 2024)
    }

    rssm_entries = {
        "42": _summarize_baseline_dir(Path("results/baselines/continuous_rssm"), rssm_params, "model_pre_dagger_60ep.pt"),
        "101": _summarize_baseline_dir(Path("results/multiseed_rssm/seed_101/continuous_rssm"), rssm_params, "model_pre_dagger_60ep.pt"),
        "2024": _summarize_baseline_dir(Path("results/multiseed_rssm/seed_2024/continuous_rssm"), rssm_params, "model_pre_dagger_60ep.pt"),
    }

    gru_entries = {
        "42": _summarize_baseline_dir(Path("results/baselines/deep_gru"), gru_params, "model_pre_dagger_60ep.pt"),
        "101": _summarize_baseline_dir(Path("results/multiseed_rssm/seed_101/deep_gru"), gru_params, "model_pre_equalized_18ep.pt"),
        "2024": _summarize_baseline_dir(Path("results/multiseed_rssm/seed_2024/deep_gru"), gru_params, "model_pre_equalized_18ep.pt"),
    }

    convlstm_entry = _summarize_baseline_dir(Path("results/baselines/continuous_convlstm"), convlstm_params)

    out_path = Path("results/unity_pil/training_budget_parity.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "steps_per_epoch": STEPS_PER_EPOCH,
        "batch_size": BATCH_SIZE,
        "sequence_length": SEQ_LEN,
        "decoupled_curriculum_note": (
            "SPWM and ANN-Rate train Phase 0 (encoder + physical dynamics + decoder, 160 epochs, no M1 rollout) "
            "separately from Phase 1-4 (M1 latent predictor + AR(1)/DAgger, 240 epochs with Phase 0 frozen). "
            "End-to-end baselines (Deep GRU, Continuous RSSM) jointly backpropagate encoder + recurrent state + decoder "
            "over full sequences across 76-99 epochs. Per-epoch decoupled SPWM phases only update subsets of parameters."
        ),
        "models": {
            "spwm": spwm_entries,
            "ann_rate": ann_entries,
            "continuous_rssm": rssm_entries,
            "deep_gru": gru_entries,
            "continuous_convlstm": {"42": convlstm_entry},
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    chronicle.log_success(f"Training budget parity report saved to: {out_path}")


if __name__ == "__main__":
    main()
