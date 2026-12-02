"""Stage 1a: Train quarantined v0.16.2 w_null sweep (0.50, 0.75, 1.00) with
self-referenced phase_3 Jacobian anchor (anchor_ratio=0.95, stream_a_floor=0.40),
then run Step 3 offline verification gates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import spwm.training.contact_stabilization as cs
from check_on_vs_off_manifold_gain import load_spwm
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.models.kinematics import DifferentiableForwardKinematics
from train_v0162_ablations import CKPT_P3, OUT_DIR, run_ablation
from verify_step3_gates import evaluate_checkpoint, load_eval_episodes


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")

    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    train_ds = loaders["train"].dataset
    val_ds = loaders["val"].dataset

    fk_cpu = DifferentiableForwardKinematics()
    train_data = cs.pack_trajectory_dataset(train_ds, fk=fk_cpu)
    val_data = cs.pack_trajectory_dataset(val_ds, fk=fk_cpu)

    base_model = load_spwm(cfg, CKPT_P3, device)
    train_feats = cs.extract_phase0_features(base_model, train_data.events, train_data.actions, device=device)
    val_feats = cs.extract_phase0_features(base_model, val_data.events, val_data.actions, device=device)
    del base_model

    fk = DifferentiableForwardKinematics().to(device)

    variants = [
        ("exp3_wnull_050", 0.50),
        ("exp3_wnull_075", 0.75),
        ("exp3_wnull_100", 1.00),
    ]

    ckpts = []
    for name, w_null in variants:
        ckpt_path = run_ablation(
            name=name,
            use_gain_preserve=True,
            use_null_reg=True,
            cfg=cfg,
            train_data=train_data,
            val_data=val_data,
            train_feats=train_feats,
            val_feats=val_feats,
            fk=fk,
            device=device,
            w_null=w_null,
            stream_a_floor=0.40,
            anchor_ratio=0.95,
            w_gain_floor=8.0,
        )
        ckpts.append((name, ckpt_path))

    print(f"\n{'='*72}\nRunning Step 3 Offline Verification Gates...\n{'='*72}", flush=True)
    eval_episodes = load_eval_episodes(cfg)
    gate_results = []
    ref_list = [
        ("uniform_v1_ref", ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt"),
        ("exp3_wnull_200", OUT_DIR / "exp3_combined/checkpoint_phase_4.pt"),
    ]
    for lbl, cp in ref_list + ckpts:
        r = evaluate_checkpoint(cp, lbl, device, cfg, eval_episodes)
        gate_results.append(r)
        print(
            f"[{lbl:20s}] on={r['on_manifold_jac']:.4f} | null={r['pure_null_jac']:.4f} "
            f"(drop={r['null_gain_drop_pct']:+5.1f}%) | off={r['off_manifold_jac']:.4f} | "
            f"||J_fp*dz_null||={r['fp_dist_null_mean']:.3f} (vis={r['fp_dist_vis_mean']:.3f}) | "
            f"PASS={r['all_gates_pass']}",
            flush=True,
        )

    out_json = OUT_DIR / "stage1_wnull_gates.json"
    with open(out_json, "w") as f:
        json.dump(gate_results, f, indent=2)
    print(f"\nSaved Step 3 gate results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
