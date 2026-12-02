"""Check ||dq_pred(t+1)/du_t||_F and 10-step dQ/du on pre-F4b C6b checkpoints
(v0.16.0 phase_2/phase_3, c6b_anchor_best, c6b_parity_best) on the exact same N=16 latched episodes.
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

from check_on_vs_off_manifold_gain import compute_gain, load_spwm, project_null_zq
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.models.rollout import ground_initial_state

OUT_DIR = Path(__file__).resolve().parent
BUF_LATCHED = ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/train_pil_buffer_latched_n128.pt"

CKPTS = {
    "v0.16.0_phase2_c6b": ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_2.pt",
    "v0.16.0_phase3": ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_3.pt",
    "c6b_anchor_best": ROOT / "results/archive/suite5_diagnostics/pilot_ablations/c6b_latent_anchor_s42/c6b_anchor_best.pt",
    "c6b_parity_best": ROOT / "results/archive/suite5_diagnostics/pilot_ablations/c6b_parity_s42/c6b_parity_best.pt",
}


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    buf = torch.load(BUF_LATCHED, map_location="cpu", weights_only=False)
    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    train_ds = loaders["train"].dataset

    latched_indices = [
        i for i in range(len(buf["latched"]))
        if buf["latched"][i] and (int(buf["contact_steps"][i]) + 16 < 104)
    ][:16]
    wanted_tids = {int(buf["trajectory_ids"][i].item()): i for i in latched_indices}

    tid_to_sample = {}
    for idx in range(len(train_ds)):
        s = train_ds[idx]
        tid = int(s["trajectory_id"])
        if tid in wanted_tids:
            tid_to_sample[tid] = s
        if len(tid_to_sample) == len(wanted_tids):
            break

    summary: dict = {}
    print("\n=== Pre-F4b C6b Control Gain at t_c + 6 (N=16) ===")
    for name, path in CKPTS.items():
        model = load_spwm(cfg, path, device)
        res = {k: {"jac": [], "d10": []} for k in ["on_manifold_gt", "pure_null_shift", "off_manifold_live"]}
        for tid, buf_i in wanted_tids.items():
            sample = tid_to_sample[tid]
            events = sample["events"].unsqueeze(0).to(device)
            actions_gt = sample["actions"].unsqueeze(0).to(device)
            be = buf["burnin_events"][buf_i : buf_i + 1].to(device)
            ba = buf["burnin_actions"][buf_i : buf_i + 1].to(device)
            u_pil = buf["actions"][buf_i].to(device)
            t_eval = int(buf["contact_steps"][buf_i].item()) + 6
            s = t_eval - 5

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

        summary[name] = {}
        for key, v in res.items():
            jm, js = float(np.mean(v["jac"])), float(np.std(v["jac"]))
            dm, ds = float(np.mean(v["d10"])), float(np.std(v["d10"]))
            summary[name][key] = {"jac_fro_mean": jm, "jac_fro_std": js, "disp10_mean": dm, "disp10_std": ds}
            print(f"  {name:20s} | {key:18s} | ||dQ/du||_F = {jm:.4f} ± {js:.4f} | 10-step dQ/du = {dm:.4f} ± {ds:.4f}")

    out_path = OUT_DIR / "check_c6b_pref4b_gain.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
