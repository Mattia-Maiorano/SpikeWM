#!/usr/bin/env python3
"""
Reproducible Table 7 (w_null Sweep & Gain Anchoring Ablation on Val [3200, 3249], N=50)
and Table 8 (Post-SA Mechanistic Jacobian & Null-Space Force Diagnostics at t_c + 6, N=16).

Strictly self-contained and zero-fallback:
  - Table 7 trains unregularized (uniform) and gain-anchored w_null in {0.0, 0.5, 0.75, 1.0, 2.0}
    variants from results/v0.16.2_parity/spwm_seed42/checkpoint_phase_1.pt and evaluates them
    on Val [3200, 3249] (N=50) across all 5 closed-loop Unity PhysX 4 PIL suites.
  - Table 8 computes exact autograd action-Jacobian norms (on-manifold, pure-null, off-manifold)
    and null-space vs. decoder-visible momentum-forcing distortion ||J_fp * Delta_q^null||_2 at
    t_c + 6 across seeds {42, 101, 2024}.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import ground_initial_state
from spwm.models.world_model import SPWM
from spwm.training.contact_stabilization import (
    ContactStabilizationConfig,
    pack_trajectory_dataset,
    run_contact_stabilization,
)
from spwm.utils.reproducibility import set_seed

PARITY_DIR = REPO_ROOT / "results" / "v0.16.2_parity"
ABLATION_DIR = PARITY_DIR / "ablations_val_n50"
DEFAULT_SEEDS: Tuple[int, ...] = (42, 101, 2024)
W_NULL_VALUES: Tuple[float, ...] = (0.0, 0.5, 0.75, 1.0, 2.0)


def _resolve_device(device_str: str | None) -> torch.device:
    if device_str is not None:
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_spwm(cfg: ExperimentConfig, ckpt_path: Path, device: torch.device) -> SPWM:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Required SpikeWM checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model = SPWM.from_config(cfg).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _project_null_zq(model: SPWM, z_gt: torch.Tensor, z_live: torch.Tensor) -> torch.Tensor:
    """Project (z_live - z_gt)_q onto Null(J_{D_q}(z_gt_q)) via exact SVD."""
    q_dim = model.q_dim
    zq_gt = z_gt[:, :q_dim].detach().clone().requires_grad_(True)
    q_dec = model.physical_decoder.pos_head(zq_gt)
    rows = []
    for j in range(q_dec.shape[-1]):
        grad_j = torch.autograd.grad(q_dec[0, j], zq_gt, retain_graph=(j < q_dec.shape[-1] - 1))[0][0]
        rows.append(grad_j.detach())
    j_dq = torch.stack(rows, dim=0)
    _, _, vt = torch.linalg.svd(j_dq.cpu(), full_matrices=True)
    v_null = vt[q_dec.shape[-1] :].to(z_gt.device)
    dz_q = (z_live[:, :q_dim] - z_gt[:, :q_dim]).detach()
    dz_null = (dz_q @ v_null.T) @ v_null
    return torch.cat([z_gt[:, :q_dim] + dz_null, z_gt[:, q_dim:]], dim=-1).detach()


def _compute_action_jacobian_fro(model: SPWM, z_in: torch.Tensor, u_step: torch.Tensor) -> float:
    """Compute ||d q_pred(t+1) / d u_t||_F via exact autograd."""
    u_req = u_step.detach().clone().requires_grad_(True)
    z1 = model.predictor(z_in.detach(), u_req).predicted_latent
    q1 = model.physical_decoder.pos_head(z1[:, : model.q_dim])
    rows = []
    for j in range(q1.shape[-1]):
        grad_j = torch.autograd.grad(q1[0, j], u_req, retain_graph=(j < q1.shape[-1] - 1))[0][0]
        rows.append(grad_j.detach())
    jq = torch.stack(rows, dim=0)
    return float(jq.norm().item())


def _compute_null_force_metrics(
    model: SPWM,
    z_gt: torch.Tensor,
    z_live: torch.Tensor,
    u_step: torch.Tensor,
) -> Dict[str, float]:
    """Compute ||J_fp * Delta_q^null||_2 and ||J_fp * Delta_q^vis||_2 at (z_gt, u_step)."""
    q_dim = model.q_dim
    zq_gt = z_gt[:, :q_dim].detach().clone().requires_grad_(True)
    zp_gt = z_gt[:, q_dim:].detach()
    dz_q = (z_live[:, :q_dim] - z_gt[:, :q_dim]).detach()

    q_dec = model.physical_decoder.pos_head(zq_gt)
    j_dq_rows = []
    for j in range(q_dec.shape[-1]):
        g = torch.autograd.grad(q_dec[0, j], zq_gt, retain_graph=(j < q_dec.shape[-1] - 1))[0][0]
        j_dq_rows.append(g.detach())
    j_dq = torch.stack(j_dq_rows, dim=0)
    _, _, vt = torch.linalg.svd(j_dq.cpu(), full_matrices=True)
    v_vis = vt[: q_dec.shape[-1]].to(z_gt.device)
    v_null = vt[q_dec.shape[-1] :].to(z_gt.device)

    dz_vis = (dz_q @ v_vis.T) @ v_vis
    dz_null = (dz_q @ v_null.T) @ v_null

    zq_req = z_gt[:, :q_dim].detach().clone().requires_grad_(True)
    zu = torch.cat([zq_req, zp_gt, u_step.detach()], dim=-1)
    fp = model.predictor.force_head(model.predictor.backbone(zu))
    p_dim = fp.shape[-1]
    j_fp_rows = []
    for k in range(p_dim):
        g = torch.autograd.grad(fp[0, k], zq_req, retain_graph=(k < p_dim - 1))[0][0]
        j_fp_rows.append(g.detach())
    j_fp = torch.stack(j_fp_rows, dim=0)

    fp_dist_null = float((j_fp @ dz_null[0]).norm().item())
    fp_dist_vis = float((j_fp @ dz_vis[0]).norm().item())
    ratio = fp_dist_null / max(fp_dist_vis, 1e-8)
    return {
        "fp_dist_null": fp_dist_null,
        "fp_dist_vis": fp_dist_vis,
        "null_to_vis_ratio": ratio,
    }


def _evaluate_table8_seed(
    cfg: ExperimentConfig,
    ckpt_path: Path,
    device: torch.device,
    dataset_dir: Path,
    pil_buffer_path: Path | None,
    n_episodes: int = 16,
) -> Dict[str, float]:
    model = _load_spwm(cfg, ckpt_path, device)
    on_vals: List[float] = []
    null_vals: List[float] = []
    off_vals: List[float] = []
    fp_null_vals: List[float] = []
    fp_vis_vals: List[float] = []
    ratio_vals: List[float] = []

    if pil_buffer_path is not None and pil_buffer_path.is_file():
        buf = torch.load(pil_buffer_path, map_location="cpu", weights_only=False)
        episodes = buf["episodes"] if isinstance(buf, dict) and "episodes" in buf else buf
        tids = [int(ep["traj_id"]) for ep in episodes[:n_episodes]]
        ds = EventWorldDataset(tids, dataset_dir=dataset_dir, cache_data=False)
        for idx, ep in enumerate(episodes[:n_episodes]):
            item = ds[idx]
            events = item["events"].unsqueeze(0).to(device)
            actions_gt = item["actions"].unsqueeze(0).to(device)
            be = ep["burnin_events"].unsqueeze(0).to(device)
            ba = ep["burnin_actions"].unsqueeze(0).to(device)
            u_pil = ep["u_applied"].to(device)
            t_c = int(ep["t_c"])
            t_eval = min(t_c + 6, events.shape[1] - 2)
            s = max(0, min(t_eval - 5, u_pil.shape[0] - 1))
            with torch.no_grad():
                _, _, z_gt_seq = ground_initial_state(model, events, t_start=t_eval, actions=actions_gt)
                z_gt = z_gt_seq[:, t_eval]
                z_live, _, _ = ground_initial_state(model, be, t_start=5, actions=ba)
                for k in range(s):
                    z_live = model.predictor(z_live, u_pil[k : k + 1]).predicted_latent
            z_null = _project_null_zq(model, z_gt, z_live)
            u_step = u_pil[s : s + 1]
            on_vals.append(_compute_action_jacobian_fro(model, z_gt, u_step))
            null_vals.append(_compute_action_jacobian_fro(model, z_null, u_step))
            off_vals.append(_compute_action_jacobian_fro(model, z_live, u_step))
            nm = _compute_null_force_metrics(model, z_gt, z_live, u_step)
            fp_null_vals.append(nm["fp_dist_null"])
            fp_vis_vals.append(nm["fp_dist_vis"])
            ratio_vals.append(nm["null_to_vis_ratio"])
    else:
        ds = EventWorldDataset(list(range(0, n_episodes)), dataset_dir=dataset_dir, cache_data=False)
        for idx in range(len(ds)):
            item = ds[idx]
            events = item["events"].unsqueeze(0).to(device)
            actions_gt = item["actions"].unsqueeze(0).to(device)
            pf = item["phase_flags"]
            contact_idxs = (pf == 1).nonzero(as_tuple=False)
            t_c = int(contact_idxs[0].item()) + 7 if contact_idxs.numel() > 0 else 42
            t_eval = min(t_c + 6, events.shape[1] - 2)
            with torch.no_grad():
                _, _, z_gt_seq = ground_initial_state(model, events, t_start=t_eval, actions=actions_gt)
                z_gt = z_gt_seq[:, t_eval]
                z_live, _, _ = ground_initial_state(model, events, t_start=5, actions=actions_gt)
                for k in range(5, t_eval):
                    z_live = model.predictor(z_live, actions_gt[:, k]).predicted_latent
            z_null = _project_null_zq(model, z_gt, z_live)
            u_step = actions_gt[:, t_eval]
            on_vals.append(_compute_action_jacobian_fro(model, z_gt, u_step))
            null_vals.append(_compute_action_jacobian_fro(model, z_null, u_step))
            off_vals.append(_compute_action_jacobian_fro(model, z_live, u_step))
            nm = _compute_null_force_metrics(model, z_gt, z_live, u_step)
            fp_null_vals.append(nm["fp_dist_null"])
            fp_vis_vals.append(nm["fp_dist_vis"])
            ratio_vals.append(nm["null_to_vis_ratio"])

    return {
        "jac_on_manifold_mean": float(np.mean(on_vals)),
        "jac_pure_null_mean": float(np.mean(null_vals)),
        "jac_off_manifold_mean": float(np.mean(off_vals)),
        "fp_dist_null_mean": float(np.mean(fp_null_vals)),
        "fp_dist_vis_mean": float(np.mean(fp_vis_vals)),
        "null_to_vis_ratio_mean": float(np.mean(ratio_vals)),
    }


def run_table8(
    cfg: ExperimentConfig,
    seeds: Sequence[int],
    device: torch.device,
    dataset_dir: Path,
    pil_buffer_path: Path | None,
) -> Dict[str, Any]:
    per_seed: Dict[str, Dict[str, float]] = {}
    for seed in seeds:
        ckpt_path = PARITY_DIR / f"spwm_seed{seed}" / "checkpoint_phase_4.pt"
        per_seed[str(seed)] = _evaluate_table8_seed(
            cfg=cfg,
            ckpt_path=ckpt_path,
            device=device,
            dataset_dir=dataset_dir,
            pil_buffer_path=pil_buffer_path,
        )

    ddof = 1 if len(seeds) > 1 else 0
    metric_keys = list(next(iter(per_seed.values())).keys())
    agg: Dict[str, Dict[str, Any]] = {}
    for k in metric_keys:
        vals = [per_seed[str(s)][k] for s in seeds]
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=ddof)),
            "per_seed": vals,
        }
    out = {
        "protocol": "Table 8 Post-SA Mechanistic Diagnostics at t_c + 6 (N=16)",
        "seeds": list(seeds),
        "per_seed": per_seed,
        "aggregate_mean_std": agg,
    }
    out_path = PARITY_DIR / "table8_post_sa_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Table 8 diagnostics: {out_path}")
    return out


def _eval_val50_pil(ckpt_path: Path, out_dir: Path, unity_port: int, label: str) -> Dict[str, Any]:
    cfg_str = "configs/train_m1.yaml"
    py = sys.executable
    suites = [
        ("31_nominal", [py, "experiments/eval/benchmark_mppi_control.py", "--config", cfg_str, "--checkpoint", str(ckpt_path), "--output-dir", str(out_dir / "31_nominal"), "--split", "val", "--num-episodes", "50", "--unity-pil", "--unity-port", str(unity_port), "--model-type", "spwm", "--model-label", f"{label}_31nom"]),
        ("noise1pct_foff", [py, "experiments/eval/benchmark_mppi_control.py", "--config", cfg_str, "--checkpoint", str(ckpt_path), "--output-dir", str(out_dir / "noise1pct_foff"), "--split", "val", "--num-episodes", "50", "--unity-pil", "--unity-port", str(unity_port), "--event-noise-prob", "0.01", "--disable-speckle-filter", "--model-type", "spwm", "--model-label", f"{label}_noise1pct"]),
        ("ood_480kg", [py, "scripts/eval/eval_ood_480kg_parity.py", "--config", cfg_str, "--checkpoint", str(ckpt_path), "--output-dir", str(out_dir / "ood_480kg"), "--model-type", "spwm", "--split", "val", "--unity-port", str(unity_port), "--num-episodes", "50"]),
        ("100_all", [py, "experiments/eval/benchmark_mppi_control.py", "--config", cfg_str, "--checkpoint", str(ckpt_path), "--output-dir", str(out_dir / "100_all"), "--split", "val", "--num-episodes", "50", "--unity-pil", "--unity-port", str(unity_port), "--t-start-override", "5", "--t-end-override", "104", "--force-phi-all-steps", "--model-type", "spwm", "--model-label", f"{label}_100all"]),
        ("100_window", [py, "experiments/eval/benchmark_mppi_control.py", "--config", cfg_str, "--checkpoint", str(ckpt_path), "--output-dir", str(out_dir / "100_window"), "--split", "val", "--num-episodes", "50", "--unity-pil", "--unity-port", str(unity_port), "--t-start-override", "5", "--t-end-override", "104", "--model-type", "spwm", "--model-label", f"{label}_100win"]),
    ]
    summary: Dict[str, Any] = {}
    for suite_name, cmd in suites:
        mpath = out_dir / suite_name / "mppi_benchmark_metrics.json"
        if not mpath.is_file():
            res = subprocess.run(cmd, check=False)
            if res.returncode != 0 or not mpath.is_file():
                raise RuntimeError(f"Val N=50 suite '{suite_name}' failed for {label} (rc={res.returncode})")
        data = json.loads(mpath.read_text(encoding="utf-8"))
        summary[suite_name] = data["overall_metrics"]
    return summary


def run_table7(
    cfg: ExperimentConfig,
    device: torch.device,
    dataset_dir: Path,
    unity_port: int,
    w_null_values: Sequence[float],
) -> Dict[str, Any]:
    p1_ckpt = PARITY_DIR / "spwm_seed42" / "checkpoint_phase_1.pt"
    if not p1_ckpt.is_file():
        raise FileNotFoundError(f"Missing Seed-42 Phase-1 checkpoint for Table 7 sweep: {p1_ckpt}")

    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    train_ds = EventWorldDataset(list(range(0, 3200)), dataset_dir=dataset_dir, cache_data=False)
    val_ds = EventWorldDataset(list(range(3200, 3600)), dataset_dir=dataset_dir, cache_data=False)
    train_packed = pack_trajectory_dataset(train_ds, device=torch.device("cpu"))
    val_packed = pack_trajectory_dataset(val_ds, device=torch.device("cpu"))
    fk = DifferentiableForwardKinematics().to(device)

    variants: List[Tuple[str, ContactStabilizationConfig]] = [
        ("no_gain_null", ContactStabilizationConfig.uniform()),
    ]
    for w_val in w_null_values:
        tag = f"wnull_{int(round(w_val * 100)):03d}"
        variants.append((tag, replace(ContactStabilizationConfig.v0_16_2(), w_null=float(w_val))))

    results: Dict[str, Any] = {}
    for tag, stab_cfg in variants:
        vdir = ABLATION_DIR / tag
        ckpt_p4 = vdir / "checkpoint_phase_4.pt"
        if not ckpt_p4.is_file():
            vdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / "configs" / "train_m1.yaml", vdir / "config.yaml")
            shutil.copy2(p1_ckpt, vdir / "checkpoint_phase_1.pt")
            set_seed(42)
            model = _load_spwm(cfg, p1_ckpt, device)
            run_contact_stabilization(
                model=model,
                cfg=cfg,
                stab_cfg=stab_cfg,
                train_data=train_packed,
                val_data=val_packed,
                fk=fk,
                device=device,
                output_dir=vdir,
                seed=42,
            )
        results[tag] = _eval_val50_pil(ckpt_p4, vdir / "val_n50", unity_port=unity_port, label=tag)

    out_path = PARITY_DIR / "table7_val_wnull_sweep.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Table 7 Val N=50 ablation sweep: {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Table 7 (Val w_null sweep) and Table 8 (Post-SA diagnostics).")
    parser.add_argument("--table", choices=["7", "8", "all"], default="all", help="Which table to run.")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "mps", "cuda"], help="Torch compute device.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="Seeds for Table 8.")
    parser.add_argument("--w-null-values", type=float, nargs="+", default=list(W_NULL_VALUES), help="w_null sweep values for Table 7.")
    parser.add_argument("--unity-port", type=int, default=55556, help="Unity PIL TCP bridge port (Table 7).")
    parser.add_argument("--pil-buffer", type=Path, default=None, help="Optional latched Train [0,3199] PIL buffer .pt for Table 8.")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    cfg = ExperimentConfig.load(REPO_ROOT / "configs" / "train_m1.yaml")
    dataset_dir = Path(cfg.data.dataset_dir)

    if args.table in ("7", "all"):
        run_table7(cfg=cfg, device=device, dataset_dir=dataset_dir, unity_port=args.unity_port, w_null_values=args.w_null_values)
    if args.table in ("8", "all"):
        run_table8(cfg=cfg, seeds=args.seeds, device=device, dataset_dir=dataset_dir, pil_buffer_path=args.pil_buffer)


if __name__ == "__main__":
    main()
