"""Production CLI for Track C (C6b) + F4b Contact Stabilization & OOD Symplectic Alignment.

Trains ONLY `predictor` starting strictly from each seed's untouched
Phase 1 checkpoint (`checkpoint_phase_1.pt`), while keeping Phase 0 (`encoder`,
`dynamics`, `sensory_predictor`, `physical_decoder`) 100% frozen with zero drift.

Strict Split Isolation (Zero Test-Set Leakage):
  - Trains strictly on Train trajectories [0, 3200)
  - Evaluates and selects EMA checkpoints strictly on Validation [3200, val_end) with val_end <= 3600
  - Never accesses Test trajectories [3600, 3999]

Saves per seed:
  - `checkpoint_phase_2.pt` (mid-C6b snapshot, epoch 25)
  - `checkpoint_phase_3.pt` (end-C6b stabilized contact-window EMA winner)
  - `checkpoint_phase_4.pt`, `model.pt`, `best_model.pt` (validated F4b EMA winner)
  - `contact_stabilization_metrics.json` (Phase 0 parity, firing rate, offline val metrics)

Usage:
    PYTHONPATH=. .venv/bin/python experiments/training/train_m1_contact_stabilization.py --seeds 42 101 2024
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import chronicle
import torch

from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.world_model import SPWM
from spwm.training.contact_stabilization import (
    ContactStabilizationConfig,
    PackedTrajectorySet,
    Phase0FeatureCache,
    StabilizableWorldModel,
    evaluate_offline_stabilization,
    extract_phase0_features,
    freeze_phase0_and_verify,
    pack_trajectory_dataset,
    run_contact_stabilization,
)
from spwm.utils.reproducibility import set_seed


DEFAULT_SEED_DIRS: Dict[int, Path] = {
    42: Path("results/v0.16.2_parity/spwm_seed42"),
    101: Path("results/v0.16.2_parity/spwm_seed101"),
    2024: Path("results/v0.16.2_parity/spwm_seed2024"),
}

DEFAULT_ANN_SEED_DIRS: Dict[int, Path] = {
    42: Path("results/v0.16.2_parity/ann_rate_seed42"),
    101: Path("results/v0.16.2_parity/ann_rate_seed101"),
    2024: Path("results/v0.16.2_parity/ann_rate_seed2024"),
}


def _parse_seed_dirs(raw_overrides: List[str], seeds: List[int], model_type: str = "spwm") -> Dict[int, Path]:
    base_map = DEFAULT_ANN_SEED_DIRS if model_type == "ann_rate" else DEFAULT_SEED_DIRS
    mapping: Dict[int, Path] = dict(base_map)
    for item in raw_overrides:
        if "=" not in item:
            raise ValueError(f"Expected seed=path format for --output-dirs, got '{item}'")
        seed_str, dir_str = item.split("=", 1)
        mapping[int(seed_str)] = Path(dir_str)
    for seed in seeds:
        if seed not in mapping:
            raise ValueError(
                f"No directory mapping configured for seed {seed}. Pass --output-dirs {seed}=<path>."
            )
    return {seed: mapping[seed] for seed in seeds}


def _verify_split_isolation(train_ids: List[int], val_ids: List[int]) -> None:
    if not train_ids or not val_ids:
        raise ValueError("Train and validation trajectory ID lists must be non-empty.")
    if max(train_ids) >= 3200:
        raise RuntimeError(f"Leakage guard violated: max train ID {max(train_ids)} >= 3200.")
    if min(val_ids) < 3200 or max(val_ids) >= 3600:
        raise RuntimeError(
            f"Leakage guard violated: validation IDs [{min(val_ids)}, {max(val_ids)}] outside [3200, 3599]."
        )
    if not set(train_ids).isdisjoint(set(val_ids)):
        raise RuntimeError("Leakage guard violated: train and validation IDs overlap.")


@torch.no_grad()
def _measure_phase0_diff_and_spike_rate(
    model: StabilizableWorldModel,
    phase1_ckpt_path: Path,
    val_data: PackedTrajectorySet,
    device: torch.device,
    spike_eval_count: int = 40,
) -> Dict[str, Any]:
    ref_ckpt = torch.load(phase1_ckpt_path, map_location="cpu", weights_only=False)
    ref_state = ref_ckpt["model_state"]

    max_phase0_diff = 0.0
    for name, p in model.named_parameters():
        if not name.startswith("predictor."):
            diff = float((p.detach().cpu().float() - ref_state[name].cpu().float()).abs().max().item())
            if diff > max_phase0_diff:
                max_phase0_diff = diff

    n_spk = min(spike_eval_count, val_data.events.shape[0])
    ev_b = val_data.events[:n_spk].to(device=device, dtype=torch.float32)
    act_b = val_data.actions[:n_spk].to(device=device, dtype=torch.float32)
    _, _, spikes = model.forward_representation_with_spikes(ev_b, actions=act_b)
    mean_spike_rate = float(spikes.mean().item())

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    active_params = int(
        total_params
        - sum(p.numel() for p in model.dynamics.W_vel.parameters())
    )
    return {
        "max_phase0_weight_diff": max_phase0_diff,
        "mean_alif_firing_rate": mean_spike_rate,
        "mean_memory_activation": mean_spike_rate,
        "total_params": int(total_params),
        "active_params": int(active_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
    }


def _instantiate_model(model_type: str, cfg: ExperimentConfig, device: torch.device) -> StabilizableWorldModel:
    if model_type == "ann_rate":
        return ANNWorldModel.from_config(cfg).to(device)
    if model_type == "spwm":
        return SPWM.from_config(cfg).to(device)
    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'spwm' or 'ann_rate'.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train M1 Contact Stabilization (C6b -> F4b) from untouched Phase 1 checkpoints."
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="spwm",
        choices=["spwm", "ann_rate"],
        help="Model architecture to stabilize ('spwm' or 'ann_rate').",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 2024], help="Random seeds to stabilize.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "cuda"], help="Target torch device.")
    parser.add_argument("--threads", type=int, default=4, help="CPU intra-op thread count.")
    parser.add_argument("--dataset-dir", type=str, default="sim/ExportedTrajectories", help="Exported Unity trajectory dir.")
    parser.add_argument("--val-end", type=int, default=3600, help="Exclusive upper trajectory ID for validation (<= 3600).")
    parser.add_argument("--c6b-epochs", type=int, default=50, help="Stage 1 C6b stabilization epochs.")
    parser.add_argument("--f4b-epochs", type=int, default=30, help="Stage 2 F4b OOD symplectic alignment epochs.")
    parser.add_argument(
        "--output-dirs",
        type=str,
        nargs="*",
        default=[],
        help="Optional overrides as seed=path (defaults to canonical results/*_m1 directories).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional directory to persist/reuse packed train/val tensors and Phase 0 features.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="v0.16.2",
        choices=["uniform", "v0.16.2"],
        help="Contact stabilization preset ('uniform' for v0.16.0, 'v0.16.2' for self-referenced gain + Null(D_q) invariance).",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional path to write multi-seed stabilization summary JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(int(args.threads))
    device = torch.device(args.device)
    model_type = str(args.model_type)
    seed_dirs = _parse_seed_dirs(args.output_dirs, args.seeds, model_type=model_type)

    train_ids = list(range(0, 3200))
    val_ids = list(range(3200, int(args.val_end)))
    _verify_split_isolation(train_ids, val_ids)

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Unity trajectory dataset directory not found: {dataset_dir}")

    base_preset = (
        ContactStabilizationConfig.v0_16_2()
        if args.preset == "v0.16.2"
        else ContactStabilizationConfig.uniform()
    )
    stab_cfg = replace(
        base_preset,
        c6b_epochs=int(args.c6b_epochs),
        mid_snapshot_epoch=min(25, int(args.c6b_epochs)),
        f4b_epochs=int(args.f4b_epochs),
    )

    fk_cpu = DifferentiableForwardKinematics()
    cache_root = Path(args.cache_dir) if args.cache_dir is not None else None

    if cache_root is not None and (cache_root / "train_packed.pt").is_file() and (cache_root / "val_packed.pt").is_file():
        chronicle.log_info(f"Loading packed train/val datasets from {cache_root}...")
        train_raw = torch.load(cache_root / "train_packed.pt", map_location="cpu", weights_only=True)
        val_raw = torch.load(cache_root / "val_packed.pt", map_location="cpu", weights_only=True)
        train_data = PackedTrajectorySet(**train_raw)
        val_data = PackedTrajectorySet(**val_raw)
    else:
        t0_load = time.perf_counter()
        chronicle.log_info(f"Loading Train [0, 3200) and Val [3200, {args.val_end}) from {dataset_dir}...")
        train_ds = EventWorldDataset(
            trajectory_indices=train_ids,
            dataset_dir=dataset_dir,
            cache_data=True,
            strict_dataset=True,
        )
        val_ds = EventWorldDataset(
            trajectory_indices=val_ids,
            dataset_dir=dataset_dir,
            cache_data=True,
            strict_dataset=True,
        )
        train_data = pack_trajectory_dataset(train_ds, fk=fk_cpu)
        val_data = pack_trajectory_dataset(val_ds, fk=fk_cpu)
        chronicle.log_info(f"Packed {len(train_ds)} train & {len(val_ds)} val trajectories in {time.perf_counter() - t0_load:.1f}s.")
        if cache_root is not None:
            cache_root.mkdir(parents=True, exist_ok=True)
            torch.save(train_data.__dict__, cache_root / "train_packed.pt")
            torch.save(val_data.__dict__, cache_root / "val_packed.pt")

    if int(train_data.trajectory_ids.max().item()) >= 3200:
        raise RuntimeError("Packed train set contains trajectory ID >= 3200.")
    if int(val_data.trajectory_ids.min().item()) < 3200 or int(val_data.trajectory_ids.max().item()) >= 3600:
        raise RuntimeError("Packed val set contains trajectory ID outside [3200, 3599].")

    all_seed_summaries: Dict[str, Any] = {}
    fk_dev = DifferentiableForwardKinematics().to(device)

    for seed in args.seeds:
        seed_dir = seed_dirs[seed]
        cfg_path = seed_dir / "config.yaml"
        p1_path = seed_dir / "checkpoint_phase_1.pt"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing seed config: {cfg_path}")
        if not p1_path.is_file():
            raise FileNotFoundError(f"Missing untouched Phase 1 checkpoint: {p1_path}")

        chronicle.log_application_title(
            f"[{model_type.upper()}] Seed {seed}: Contact Stabilization (C6b -> F4b) | Dir={seed_dir}"
        )
        set_seed(seed)
        cfg = ExperimentConfig.load(cfg_path)
        model = _instantiate_model(model_type, cfg, device)

        train_feats: Phase0FeatureCache | None = None
        val_feats: Phase0FeatureCache | None = None
        if cache_root is not None:
            feat_prefix = f"{model_type}_" if model_type != "spwm" else ""
            tr_feat_p = cache_root / f"{feat_prefix}train_features_seed_{seed}.pt"
            va_feat_p = cache_root / f"{feat_prefix}val_features_seed_{seed}.pt"
            if tr_feat_p.is_file() and va_feat_p.is_file():
                train_feats = Phase0FeatureCache(**torch.load(tr_feat_p, map_location="cpu", weights_only=True))
                val_feats = Phase0FeatureCache(**torch.load(va_feat_p, map_location="cpu", weights_only=True))

        if train_feats is None or val_feats is None:
            # Extract features strictly from Phase 0 weights inside checkpoint_phase_1.pt
            p1_raw = torch.load(p1_path, map_location=device, weights_only=False)
            model.load_state_dict(p1_raw["model_state"], strict=True)
            t0_feat = time.perf_counter()
            train_feats = extract_phase0_features(model, train_data.events, train_data.actions, device=device)
            val_feats = extract_phase0_features(model, val_data.events, val_data.actions, device=device)
            chronicle.log_info(f"[Seed {seed}] Extracted frozen Phase 0 features in {time.perf_counter() - t0_feat:.1f}s.")
            if cache_root is not None:
                feat_prefix = f"{model_type}_" if model_type != "spwm" else ""
                cache_root.mkdir(parents=True, exist_ok=True)
                torch.save(train_feats.__dict__, cache_root / f"{feat_prefix}train_features_seed_{seed}.pt")
                torch.save(val_feats.__dict__, cache_root / f"{feat_prefix}val_features_seed_{seed}.pt")

        t0_seed = time.perf_counter()
        result = run_contact_stabilization(
            model=model,
            cfg=cfg,
            train_data=train_data,
            val_data=val_data,
            device=device,
            stab_cfg=stab_cfg,
            phase1_ckpt_path=p1_path,
            output_dir=seed_dir,
            train_feats=train_feats,
            val_feats=val_feats,
            seed=seed,
            verbose=True,
        )

        # Strict reload verification on checkpoint_phase_4.pt / model.pt
        verify_model = _instantiate_model(model_type, cfg, device)
        p4_ckpt = torch.load(seed_dir / "checkpoint_phase_4.pt", map_location=device, weights_only=True)
        verify_model.load_state_dict(p4_ckpt["model_state"], strict=True)
        freeze_phase0_and_verify(
            verify_model,
            reference_state=torch.load(p1_path, map_location="cpu", weights_only=False)["model_state"],
        )
        parity = _measure_phase0_diff_and_spike_rate(verify_model, p1_path, val_data, device=device)
        offline_val = evaluate_offline_stabilization(verify_model, fk_dev, val_data, val_feats, device=device)

        if parity["max_phase0_weight_diff"] > 0.0:
            raise AssertionError(
                f"Seed {seed} Phase 0 weights drifted by {parity['max_phase0_weight_diff']:.3e}!"
            )

        t2_long = offline_val["t2_ol"]["cumulative"][str(offline_val["t2_ol"]["max_h"])]
        t15_1 = offline_val["t15_ol"]["cumulative"]["1"]
        cw = offline_val["cw_ol"]
        elapsed_seed = time.perf_counter() - t0_seed

        seed_summary = {
            "model_type": model_type,
            "seed": seed,
            "output_dir": str(seed_dir),
            "elapsed_sec": float(elapsed_seed),
            "c6b_best_epoch": int(result["c6b"]["best_epoch"]),
            "c6b_best_score": float(result["c6b"]["best_score"]),
            "f4b_best_epoch": int(result["f4b"]["best_epoch"]),
            "f4b_best_score": float(result["f4b"]["best_score"]),
            "parity": parity,
            "offline_val": offline_val,
        }
        (seed_dir / "contact_stabilization_metrics.json").write_text(
            json.dumps(seed_summary, indent=2), encoding="utf-8"
        )
        all_seed_summaries[str(seed)] = seed_summary

        rate_label = "Mean rate" if model_type == "ann_rate" else "ALIF rate"
        chronicle.log_success(
            f"[Seed {seed}] Completed in {elapsed_seed:.1f}s | Phase0 diff={parity['max_phase0_weight_diff']:.2e} | "
            f"{rate_label}={parity['mean_alif_firing_rate'] * 100:.2f}% | "
            f"t2_H{offline_val['t2_ol']['max_h']}=({t2_long['ee_pos_cm']:.2f}cm, r={t2_long['rot_rad']:.4f}) | "
            f"t15_H1_v={t15_1['vel_mse']:.5f} | "
            f"CW_OL=({cw['ee_pos_cm']:.2f}cm, r={cw['rot_rad']:.4f}, v={cw['vel_mse']:.4f})"
        )

    if args.summary_json is not None:
        sum_path = Path(args.summary_json)
        sum_path.parent.mkdir(parents=True, exist_ok=True)
        sum_path.write_text(json.dumps(all_seed_summaries, indent=2), encoding="utf-8")
        chronicle.log_success(f"Saved multi-seed stabilization summary to: {sum_path}")


if __name__ == "__main__":
    main()
