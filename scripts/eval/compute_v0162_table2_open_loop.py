"""Compute Table II Multi-Horizon Open-Loop Rollout Fidelity (Test [3600, 4000), N=400) for v0.16.2 checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

from scripts.eval.eval_table1_ssot import _aggregate_multiseed_rollout, evaluate_model_rollout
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


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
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
        print(
            f"[Table II] {label:34s} | H1={agg['position_mse_per_horizon']['1']:.5f} | "
            f"H10={agg['position_mse_per_horizon']['10']:.5f} | H50={agg['position_mse_per_horizon']['50']:.5f} | "
            f"H100={agg['position_mse_per_horizon']['100']:.5f} | VelH100={agg['velocity_mse_per_horizon']['100']:.5f} | "
            f"L2={agg['overall_l2_mean']:.5f}±{agg['overall_l2_seed_std']:.5f}",
            flush=True,
        )

    # Preserve parity-clean non-CW->SA / non-ClosedLoopBuffer baselines verbatim from SSOT
    with open(SSOT_PATH, "r", encoding="utf-8") as f:
        ssot = json.load(f)
    old_t2 = ssot["table2_open_loop_n400"]
    for keep_key in ("Continuous RSSM", "Continuous RSSM (eq_s)", "Continuous ConvLSTM"):
        results[keep_key] = old_t2[keep_key]

    out_path = PARITY_DIR / "table2_open_loop_n400_v0162.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
