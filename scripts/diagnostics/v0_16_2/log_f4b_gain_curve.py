"""Log ||dq_pred(t+1)/du_t||_F (on-manifold z_gt, pure Null(D_q) shift, off-manifold z_live)
at epochs 0, 5, 10, 20, 30 of canonical F4b starting from v0.16.0_phase3.
Zero changes to spwm/ or canonical checkpoints.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import spwm.training.contact_stabilization as cs
from check_on_vs_off_manifold_gain import compute_gain, load_spwm, project_null_zq
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import ground_initial_state

OUT_DIR = Path(__file__).resolve().parent
BUF_LATCHED = ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/train_pil_buffer_latched_n128.pt"
CKPT_P3 = ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_3.pt"


def eval_gain_snapshot(model, device, eval_episodes: list[dict]) -> dict:
    was_training = model.training
    model.eval()
    res = {k: {"jac": [], "d10": []} for k in ["on_manifold_gt", "pure_null_shift", "off_manifold_live"]}
    for ep in eval_episodes:
        events = ep["events"].to(device)
        actions_gt = ep["actions_gt"].to(device)
        be = ep["be"].to(device)
        ba = ep["ba"].to(device)
        u_pil = ep["u_pil"].to(device)
        t_eval = ep["t_eval"]
        s = ep["s"]

        with torch.no_grad():
            _, _, z_gt_seq = ground_initial_state(model, events, t_start=t_eval, actions=actions_gt)
            z_gt = z_gt_seq[:, t_eval]
            z_live, _, _ = ground_initial_state(model, be, t_start=5, actions=ba)
            for k in range(s):
                z_live = model.predictor(z_live, u_pil[k : k + 1]).predicted_latent
        z_null = project_null_zq(model, z_gt, z_live)

        for key, z_in in [
            ("on_manifold_gt", z_gt),
            ("pure_null_shift", z_null),
            ("off_manifold_live", z_live),
        ]:
            j, d10 = compute_gain(model.predictor, model.physical_decoder, z_in, u_pil, s)
            res[key]["jac"].append(j)
            res[key]["d10"].append(d10)

    if was_training:
        model.train()
    return {
        k: {
            "jac_fro_mean": float(np.mean(v["jac"])),
            "jac_fro_std": float(np.std(v["jac"])),
            "disp10_mean": float(np.mean(v["d10"])),
            "disp10_std": float(np.std(v["d10"])),
        }
        for k, v in res.items()
    }


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    sc = cs.ContactStabilizationConfig.uniform()

    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    train_ds = loaders["train"].dataset
    val_ds = loaders["val"].dataset

    # Prepare the exact N=16 latched episodes
    buf = torch.load(BUF_LATCHED, map_location="cpu", weights_only=False)
    latched_indices = [
        i for i in range(len(buf["latched"]))
        if buf["latched"][i] and (int(buf["contact_steps"][i]) + 16 < 104)
    ][:16]
    wanted_tids = {int(buf["trajectory_ids"][i].item()): i for i in latched_indices}

    eval_episodes = []
    for idx in range(len(train_ds)):
        s = train_ds[idx]
        tid = int(s["trajectory_id"])
        if tid in wanted_tids:
            bi = wanted_tids[tid]
            t_eval = int(buf["contact_steps"][bi].item()) + 6
            eval_episodes.append({
                "tid": tid,
                "events": s["events"].unsqueeze(0),
                "actions_gt": s["actions"].unsqueeze(0),
                "be": buf["burnin_events"][bi : bi + 1],
                "ba": buf["burnin_actions"][bi : bi + 1],
                "u_pil": buf["actions"][bi],
                "t_eval": t_eval,
                "s": t_eval - 5,
            })
        if len(eval_episodes) == len(wanted_tids):
            break
    print(f"Prepared {len(eval_episodes)} latched eval episodes.", flush=True)

    # Pack train/val datasets for F4b
    fk_cpu = DifferentiableForwardKinematics()
    train_data = cs.pack_trajectory_dataset(train_ds, fk=fk_cpu)
    val_data = cs.pack_trajectory_dataset(val_ds, fk=fk_cpu)

    # Load v0.16.0_phase3
    model = load_spwm(cfg, CKPT_P3, device)
    ref_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    cs.freeze_phase0_and_verify(model, reference_state=ref_state)
    fk = DifferentiableForwardKinematics().to(device)

    train_feats = cs.extract_phase0_features(model, train_data.events, train_data.actions, device=device)
    val_feats = cs.extract_phase0_features(model, val_data.events, val_data.actions, device=device)

    curve: dict[str, dict] = {}
    snap0 = eval_gain_snapshot(model, device, eval_episodes)
    curve["epoch_0"] = snap0
    print(
        f"[F4b ep  0] on={snap0['on_manifold_gt']['jac_fro_mean']:.4f} | "
        f"null={snap0['pure_null_shift']['jac_fro_mean']:.4f} | "
        f"off={snap0['off_manifold_live']['jac_fro_mean']:.4f}",
        flush=True,
    )

    # Hook evaluate_offline_stabilization to log at epochs 5, 10, 20, 30
    orig_eval = cs.evaluate_offline_stabilization
    call_idx = {"n": 0}
    target_epochs = {5, 10, 20, 30}

    def hooked_eval(m, *args, **kwargs):
        call_idx["n"] += 1
        ep_num = call_idx["n"] * sc.eval_frequency
        out = orig_eval(m, *args, **kwargs)
        if ep_num in target_epochs:
            snap = eval_gain_snapshot(m, device, eval_episodes)
            curve[f"epoch_{ep_num}"] = snap
            print(
                f"[F4b ep {ep_num:2d}] on={snap['on_manifold_gt']['jac_fro_mean']:.4f} | "
                f"null={snap['pure_null_shift']['jac_fro_mean']:.4f} | "
                f"off={snap['off_manifold_live']['jac_fro_mean']:.4f}",
                flush=True,
            )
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
    finally:
        cs.evaluate_offline_stabilization = orig_eval

    out_path = OUT_DIR / "f4b_gain_curve.json"
    with open(out_path, "w") as f:
        json.dump(curve, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
