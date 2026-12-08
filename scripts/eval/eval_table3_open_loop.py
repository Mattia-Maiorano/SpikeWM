"""Compute Table 3 Multi-Horizon Open-Loop Rollout Fidelity (Test [3600, 4000), N=400)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import chronicle
import numpy as np
import torch
from torch.utils.data import DataLoader

from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.baselines import DeepGRUPredictor
from spwm.models.rollout import set_speckle_filter_enabled
from spwm.models.world_model import SPWM

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PARITY_DIR = REPO_ROOT / "results" / "v0.16.2_parity"
SSOT_PATH = REPO_ROOT / "results" / "final_paper_ssot_n300.json"
SEEDS = (42, 101, 2024)


@torch.no_grad()
def evaluate_model_rollout(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    horizons: List[int],
    t_start: int = 4,
    max_h: int = 100,
) -> Dict[str, Any]:
    model.eval()
    pos_mse_all: List[torch.Tensor] = []
    vel_mse_all: List[torch.Tensor] = []
    pos_l2_all: List[torch.Tensor] = []

    for batch in loader:
        events = batch["events"].to(device)
        actions = batch["actions"].to(device)
        q_true = batch["joint_positions"][:, t_start + 1 : t_start + 1 + max_h, :6].to(device)
        p_true = batch["joint_velocities"][:, t_start + 1 : t_start + 1 + max_h, :6].to(device)

        res = model.rollout(events, actions=actions, horizon=max_h, t_start=t_start)
        q_pred = res.positions[..., :6]
        p_pred = res.velocities[..., :6]

        pos_mse_step = ((q_pred - q_true) ** 2).mean(dim=-1)
        vel_mse_step = ((p_pred - p_true) ** 2).mean(dim=-1)
        pos_l2_step = torch.norm(q_pred - q_true, dim=-1)

        pos_mse_all.append(pos_mse_step.cpu())
        vel_mse_all.append(vel_mse_step.cpu())
        pos_l2_all.append(pos_l2_step.cpu())

    pos_mse_mat = torch.cat(pos_mse_all, dim=0).numpy()
    vel_mse_mat = torch.cat(vel_mse_all, dim=0).numpy()
    pos_l2_mat = torch.cat(pos_l2_all, dim=0).numpy()

    return {
        "n_test": int(pos_mse_mat.shape[0]),
        "position_mse_per_horizon": {str(h): float(np.mean(pos_mse_mat[:, h - 1])) for h in horizons},
        "position_mse_std_per_horizon": {str(h): float(np.std(pos_mse_mat[:, h - 1])) for h in horizons},
        "velocity_mse_per_horizon": {str(h): float(np.mean(vel_mse_mat[:, h - 1])) for h in horizons},
        "velocity_mse_std_per_horizon": {str(h): float(np.std(vel_mse_mat[:, h - 1])) for h in horizons},
        "position_error_per_horizon": {str(h): float(np.mean(pos_l2_mat[:, h - 1])) for h in horizons},
        "position_error_std_per_horizon": {str(h): float(np.std(pos_l2_mat[:, h - 1])) for h in horizons},
        "overall_l2_mean": float(np.mean(pos_l2_mat)),
        "curve_l2_mean": [float(x) for x in np.mean(pos_l2_mat, axis=0)],
        "curve_l2_q25": [float(x) for x in np.percentile(pos_l2_mat, 25, axis=0)],
        "curve_l2_q75": [float(x) for x in np.percentile(pos_l2_mat, 75, axis=0)],
    }


def _aggregate_multiseed_rollout(
    seed_results: Dict[int, Dict[str, Any]],
    horizons: List[int],
) -> Dict[str, Any]:
    seeds = sorted(seed_results.keys())
    first = seed_results[seeds[0]]
    agg: Dict[str, Any] = {
        "n_test": first["n_test"],
        "seeds": seeds,
        "parameter_count": first["parameter_count"],
        "per_seed": {str(s): seed_results[s] for s in seeds},
        "position_mse_per_horizon": {},
        "position_mse_std_per_horizon": {},
        "position_mse_seed_std_per_horizon": {},
        "velocity_mse_per_horizon": {},
        "velocity_mse_std_per_horizon": {},
        "velocity_mse_seed_std_per_horizon": {},
        "position_error_per_horizon": {},
        "position_error_std_per_horizon": {},
        "position_error_seed_std_per_horizon": {},
    }
    if "active_inference_params" in first:
        agg["active_inference_params"] = first["active_inference_params"]

    ddof = 1 if len(seeds) > 1 else 0
    for h in horizons:
        hs = str(h)
        p_vals = [seed_results[s]["position_mse_per_horizon"][hs] for s in seeds]
        v_vals = [seed_results[s]["velocity_mse_per_horizon"][hs] for s in seeds]
        e_vals = [seed_results[s]["position_error_per_horizon"][hs] for s in seeds]
        agg["position_mse_per_horizon"][hs] = float(np.mean(p_vals))
        agg["position_mse_std_per_horizon"][hs] = float(np.mean([seed_results[s]["position_mse_std_per_horizon"][hs] for s in seeds]))
        agg["position_mse_seed_std_per_horizon"][hs] = float(np.std(p_vals, ddof=ddof))
        agg["velocity_mse_per_horizon"][hs] = float(np.mean(v_vals))
        agg["velocity_mse_std_per_horizon"][hs] = float(np.mean([seed_results[s]["velocity_mse_std_per_horizon"][hs] for s in seeds]))
        agg["velocity_mse_seed_std_per_horizon"][hs] = float(np.std(v_vals, ddof=ddof))
        agg["position_error_per_horizon"][hs] = float(np.mean(e_vals))
        agg["position_error_std_per_horizon"][hs] = float(np.mean([seed_results[s]["position_error_std_per_horizon"][hs] for s in seeds]))
        agg["position_error_seed_std_per_horizon"][hs] = float(np.std(e_vals, ddof=ddof))

    overalls = [seed_results[s]["overall_l2_mean"] for s in seeds]
    agg["overall_l2_mean"] = float(np.mean(overalls))
    agg["overall_l2_seed_std"] = float(np.std(overalls, ddof=ddof))
    agg["curve_l2_mean"] = first["curve_l2_mean"]
    agg["curve_l2_q25"] = first["curve_l2_q25"]
    agg["curve_l2_q75"] = first["curve_l2_q75"]
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Table 3 Open-Loop Rollout Fidelity (Test [3600, 4000), N=400).")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "mps", "cuda"], help="Target torch device.")
    args = parser.parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    cfg_alif = ExperimentConfig.load(REPO_ROOT / "configs" / "train_m1.yaml")
    cfg_lif = ExperimentConfig.load(REPO_ROOT / "configs" / "train_m1_lif.yaml")
    dataset_dir = Path(cfg_alif.data.dataset_dir)

    test400_ds = EventWorldDataset(list(range(3600, 4000)), dataset_dir=dataset_dir, cache_data=True)
    loader = DataLoader(test400_ds, batch_size=32, shuffle=False, num_workers=0)
    horizons: List[int] = [1, 10, 50, 100]
    set_speckle_filter_enabled(True)

    specs = [
        ("SPWM (v0.16.2)", "spwm", "checkpoint_phase_4.pt"),
        ("SPWM-LIF (v0.16.2)", "spwm_lif", "checkpoint_phase_4.pt"),
        ("ANN-Rate (v0.16.2)", "ann_rate", "checkpoint_phase_4.pt"),
        ("Deep GRU (eq_s, Train-only buffer)", "deep_gru", "deep_gru/model_best_s.pt"),
    ]

    results: Dict[str, Any] = {}
    for label, key, rel_ckpt in specs:
        seed_res: Dict[int, Dict[str, Any]] = {}
        for s in SEEDS:
            ckpt_path = PARITY_DIR / f"{key}_seed{s}" / rel_ckpt
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            if key == "spwm":
                m: torch.nn.Module = SPWM.from_config(cfg_alif).to(device)
            elif key == "spwm_lif":
                m = SPWM.from_config(cfg_lif).to(device)
            elif key == "ann_rate":
                m = ANNWorldModel.from_config(cfg_alif).to(device)
            elif key == "deep_gru":
                m = DeepGRUPredictor(
                    in_channels=cfg_alif.model.in_channels,
                    height=cfg_alif.environment.height,
                    width=cfg_alif.environment.width,
                    encoder_dim=cfg_alif.model.encoder_dim,
                    hidden_dim=164,
                    action_dim=cfg_alif.environment.action_dim,
                    joint_count=cfg_alif.environment.joint_count,
                ).to(device)
            else:
                raise ValueError(key)
            m.load_state_dict(sd, strict=True)
            m.eval()
            ev = evaluate_model_rollout(m, loader, device=device, horizons=horizons, t_start=4, max_h=100)
            ev["parameter_count"] = int(sum(p.numel() for p in m.parameters()))
            if key in ("spwm", "spwm_lif", "ann_rate"):
                inactive = sum(p.numel() for n, p in m.named_parameters() if n.endswith("W_vel.weight"))
                ev["active_inference_params"] = int(ev["parameter_count"] - inactive)
            seed_res[s] = ev
        agg = _aggregate_multiseed_rollout(seed_res, horizons)
        results[label] = agg
        chronicle.log_detail(
            f"[Table 3] {label}",
            f"H1={agg['position_mse_per_horizon']['1']:.5f} | "
            f"H10={agg['position_mse_per_horizon']['10']:.5f} | H50={agg['position_mse_per_horizon']['50']:.5f} | "
            f"H100={agg['position_mse_per_horizon']['100']:.5f} | VelH100={agg['velocity_mse_per_horizon']['100']:.5f} | "
            f"L2={agg['overall_l2_mean']:.5f}±{agg['overall_l2_seed_std']:.5f}",
        )

    # Preserve non-CW->SA / non-ClosedLoopBuffer baselines verbatim from SSOT
    with open(SSOT_PATH, "r", encoding="utf-8") as f:
        ssot = json.load(f)
    old_t2 = ssot["table2_open_loop_n400"]
    for keep_key in ("Continuous RSSM", "Continuous RSSM (eq_s)", "Continuous ConvLSTM"):
        results[keep_key] = old_t2[keep_key]

    out_path = PARITY_DIR / "table2_open_loop_n400_v0162.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    chronicle.log_file_saved(str(out_path))


if __name__ == "__main__":
    main()
