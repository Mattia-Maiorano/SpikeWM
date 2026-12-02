"""Step 3 Offline Verification Gates on train_pil_buffer_latched_n128.pt at t_c + 6.

Checks for any SPWM checkpoint:
  1. ||dq_pred(t+1)/du_t||_F on-manifold (target: 0.25 - 0.30)
  2. ||dq_pred(t+1)/du_t||_F off-manifold (target: 0.45 - 0.55)
  3. pure_null_shift gain drop vs on-manifold (target: < 10%)
  4. ||J_fp * Delta_z_q^null|| at t_c + 6 (target: substantially below 1.304)
  5. Null-to-vis force ratio and top-5 / top-10 null singular energy.

Usage:
  .venv/bin/python results/v0.16.2_inspection/verify_step3_gates.py --ckpt <path> [--label <name>]
"""
from __future__ import annotations

import argparse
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


def compute_null_force_metrics(model, z_gt: torch.Tensor, z_live: torch.Tensor, u_step: torch.Tensor) -> dict:
    """Compute ||J_fp * dz_q^null||, ||J_fp * dz_q^vis||, and ||f_p(z_null) - f_p(z_gt)||."""
    q_dim = model.q_dim
    zq_gt = z_gt[:, :q_dim].detach().clone().requires_grad_(True)
    zp_gt = z_gt[:, q_dim:].detach()
    dz_q = (z_live[:, :q_dim] - z_gt[:, :q_dim]).detach()

    # Jacobian of D_q at zq_gt: [6, q_dim]
    q_dec = model.physical_decoder.pos_head(zq_gt)
    J_dq_rows = []
    for j in range(q_dec.shape[-1]):
        g = torch.autograd.grad(q_dec[0, j], zq_gt, retain_graph=True)[0][0]
        J_dq_rows.append(g.detach())
    J_dq = torch.stack(J_dq_rows, dim=0)  # [6, q_dim]
    _, _, Vt = torch.linalg.svd(J_dq.cpu(), full_matrices=True)
    V_vis = Vt[:6].to(z_gt.device)   # [6, q_dim]
    V_null = Vt[6:].to(z_gt.device)  # [q_dim-6, q_dim]

    dz_vis = (dz_q @ V_vis.T) @ V_vis
    dz_null = (dz_q @ V_null.T) @ V_null

    # Jacobian of f_p wrt z_q at (zq_gt, zp_gt, u_step): [p_dim, q_dim]
    zq_req = z_gt[:, :q_dim].detach().clone().requires_grad_(True)
    zu = torch.cat([zq_req, zp_gt, u_step.detach()], dim=-1)
    fp = model.predictor.force_head(model.predictor.backbone(zu))
    p_dim = fp.shape[-1]
    J_fp_rows = []
    for k in range(p_dim):
        g = torch.autograd.grad(fp[0, k], zq_req, retain_graph=(k < p_dim - 1))[0][0]
        J_fp_rows.append(g.detach())
    J_fp = torch.stack(J_fp_rows, dim=0)  # [p_dim, q_dim]

    fp_dist_null = float((J_fp @ dz_null[0]).norm().item())
    fp_dist_vis = float((J_fp @ dz_vis[0]).norm().item())

    # Finite nonlinear f_p shift under exact z_q^null
    with torch.no_grad():
        zu_clean = torch.cat([z_gt[:, :q_dim], zp_gt, u_step], dim=-1)
        zu_null = torch.cat([z_gt[:, :q_dim] + dz_null, zp_gt, u_step], dim=-1)
        fp_clean = model.predictor.force_head(model.predictor.backbone(zu_clean))
        fp_null = model.predictor.force_head(model.predictor.backbone(zu_null))
        fp_finite_shift = float((fp_null - fp_clean).norm().item())

    return {
        "fp_dist_null": fp_dist_null,
        "fp_dist_vis": fp_dist_vis,
        "fp_finite_null_shift": fp_finite_shift,
    }


def evaluate_checkpoint(ckpt_path: Path, label: str, device: torch.device, cfg: ExperimentConfig, eval_episodes: list[dict]) -> dict:
    model = load_spwm(cfg, ckpt_path, device)
    model.eval()

    gains = {k: {"jac": [], "d10": []} for k in ["on_manifold_gt", "pure_null_shift", "off_manifold_live"]}
    null_metrics = {"fp_dist_null": [], "fp_dist_vis": [], "fp_finite_null_shift": []}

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
            gains[key]["jac"].append(j)
            gains[key]["d10"].append(d10)

        nm = compute_null_force_metrics(model, z_gt, z_live, u_pil[s : s + 1])
        for k, v in nm.items():
            null_metrics[k].append(v)

    on_jac = float(np.mean(gains["on_manifold_gt"]["jac"]))
    null_jac = float(np.mean(gains["pure_null_shift"]["jac"]))
    off_jac = float(np.mean(gains["off_manifold_live"]["jac"]))
    null_drop_pct = float(100.0 * (on_jac - null_jac) / max(on_jac, 1e-8))
    fp_null_mean = float(np.mean(null_metrics["fp_dist_null"]))
    fp_vis_mean = float(np.mean(null_metrics["fp_dist_vis"]))
    fp_fin_mean = float(np.mean(null_metrics["fp_finite_null_shift"]))

    gates = {
        "gate_on_manifold_0.25_0.30": bool(0.25 <= on_jac <= 0.30),
        "gate_off_manifold_0.45_0.55": bool(0.45 <= off_jac <= 0.55),
        "gate_null_drop_lt_10pct": bool(abs(null_drop_pct) < 10.0),
        "gate_fp_null_lt_0.65": bool(fp_null_mean < 0.65),
    }

    return {
        "label": label,
        "checkpoint": str(ckpt_path),
        "on_manifold_jac": on_jac,
        "pure_null_jac": null_jac,
        "off_manifold_jac": off_jac,
        "null_gain_drop_pct": null_drop_pct,
        "fp_dist_null_mean": fp_null_mean,
        "fp_dist_vis_mean": fp_vis_mean,
        "fp_null_to_vis_ratio": float(fp_null_mean / max(fp_vis_mean, 1e-8)),
        "fp_finite_null_shift_mean": fp_fin_mean,
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
    }


def load_eval_episodes(cfg: ExperimentConfig) -> list[dict]:
    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    train_ds = loaders["train"].dataset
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
    return eval_episodes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, nargs="+", required=True)
    parser.add_argument("--labels", type=str, nargs="+", default=None)
    parser.add_argument("--out", type=str, default=str(OUT_DIR / "step3_gates_results.json"))
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    eval_episodes = load_eval_episodes(cfg)

    labels = args.labels if args.labels and len(args.labels) == len(args.ckpt) else [Path(p).stem for p in args.ckpt]
    results = []
    for ckpt_str, lbl in zip(args.ckpt, labels):
        r = evaluate_checkpoint(Path(ckpt_str), lbl, device, cfg, eval_episodes)
        results.append(r)
        print(
            f"[{lbl}] on={r['on_manifold_jac']:.4f} | null={r['pure_null_jac']:.4f} "
            f"(drop={r['null_gain_drop_pct']:+.1f}%) | off={r['off_manifold_jac']:.4f} | "
            f"||J_fp*dz_null||={r['fp_dist_null_mean']:.3f} (vis={r['fp_dist_vis_mean']:.3f}, "
            f"fin={r['fp_finite_null_shift_mean']:.3f}) | PASS={r['all_gates_pass']}",
            flush=True,
        )

    out_path = Path(args.out)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
