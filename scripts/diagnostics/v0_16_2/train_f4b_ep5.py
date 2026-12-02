"""Run 5 epochs of canonical F4b from v0.16.0_phase3 and save checkpoint_f4b_ep5.pt.
Zero changes to spwm/ or canonical checkpoints.
"""
from __future__ import annotations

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

OUT_DIR = Path(__file__).resolve().parent
CKPT_P3 = ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_3.pt"
OUT_CKPT = OUT_DIR / "checkpoint_f4b_ep5.pt"


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    sc = cs.ContactStabilizationConfig.uniform()

    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    train_ds = loaders["train"].dataset
    val_ds = loaders["val"].dataset

    fk_cpu = DifferentiableForwardKinematics()
    train_data = cs.pack_trajectory_dataset(train_ds, fk=fk_cpu)
    val_data = cs.pack_trajectory_dataset(val_ds, fk=fk_cpu)

    model = load_spwm(cfg, CKPT_P3, device)
    ref_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    cs.freeze_phase0_and_verify(model, reference_state=ref_state)
    fk = DifferentiableForwardKinematics().to(device)

    train_feats = cs.extract_phase0_features(model, train_data.events, train_data.actions, device=device)
    val_feats = cs.extract_phase0_features(model, val_data.events, val_data.actions, device=device)

    orig_eval = cs.evaluate_offline_stabilization
    call_idx = {"n": 0}

    def hooked_eval(m, *args, **kwargs):
        call_idx["n"] += 1
        ep_num = call_idx["n"] * sc.eval_frequency
        out = orig_eval(m, *args, **kwargs)
        if ep_num == 5:
            ckpt = torch.load(CKPT_P3, map_location="cpu", weights_only=False)
            ckpt["model_state"] = {k: v.detach().cpu() for k, v in m.state_dict().items()}
            ckpt["phase"] = 4
            ckpt["f4b_epoch"] = 5
            torch.save(ckpt, OUT_CKPT)
            print(f"Saved F4b epoch 5 checkpoint -> {OUT_CKPT}", flush=True)
            raise SystemExit(0)
        return out

    cs.evaluate_offline_stabilization = hooked_eval
    try:
        cs._run_stabilization_stage(
            stage_name="F4b",
            model=model,
            cfg=cfg,
            stab_cfg=sc,
            fk=fk,
            train_data=train_data,
            train_feats=train_feats,
            val_data=val_data,
            val_feats=val_feats,
            ref_state=ref_state,
            device=device,
            epochs=sc.f4b_epochs,
            lr_predictor=sc.f4b_lr_predictor,
            lr_min=sc.f4b_lr_min,
            w_a_start=sc.f4b_stream_a_w_start,
            w_a_fade_epochs=sc.f4b_stream_a_fade_epochs,
            use_f4b_losses=True,
            mid_snapshot_epoch=None,
            seed=42,
            verbose=False,
        )
    except SystemExit as e:
        if e.code != 0:
            raise
    finally:
        cs.evaluate_offline_stabilization = orig_eval


if __name__ == "__main__":
    main()
