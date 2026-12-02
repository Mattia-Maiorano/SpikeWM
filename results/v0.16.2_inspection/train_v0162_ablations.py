"""Quarantined v0.16.2 Training Ablations (zero edits to spwm/ or canonical checkpoints).

Runs 3 ablations starting from v0.16.0_phase3 (seed 42):
  1. exp1_gain_preserve: F4b with non-zero Stream A floor (0.40) + jq gain-floor hinge (>= 0.265).
  2. exp2_null_reg:      10 ep C6b + 30 ep F4b with Null(D_q) gauge-invariance regularizer L_null.
  3. exp3_combined:      10 ep C6b + 30 ep F4b combining (1) and (2).

Saves each winning EMA checkpoint under results/v0.16.2_inspection/<exp_name>/checkpoint_phase_4.pt
and automatically runs Step 3 offline verification gates on all 3 checkpoints.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import spwm.training.contact_stabilization as cs
from check_on_vs_off_manifold_gain import load_spwm
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.models.kinematics import DifferentiableForwardKinematics
from verify_step3_gates import evaluate_checkpoint, load_eval_episodes

OUT_DIR = Path(__file__).resolve().parent
CKPT_P3 = ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_3.pt"


def _sample_null_zq_directions(model, z_q: torch.Tensor) -> torch.Tensor:
    """Project random unit vectors onto Null(J_{D_q}(z_q)) using frozen pos_head.

    Args:
        model: SPWM with frozen physical_decoder.pos_head.
        z_q: [B, q_dim] detached tensor.

    Returns:
        Unit vectors in Null(D_q(z_q)) of shape [B, q_dim].
    """
    b_sz, q_dim = z_q.shape
    jc = model.joint_count
    zq_req = z_q.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        q_dec = model.physical_decoder.pos_head(zq_req)  # [B, jc]
        rows = []
        for j in range(jc):
            g = torch.autograd.grad(
                q_dec[:, j].sum(), zq_req, retain_graph=(j < jc - 1), create_graph=False
            )[0]
            rows.append(g.detach())
    # rows: list of jc tensors [B, q_dim] -> Modified Gram-Schmidt orthonormal basis of Row(J_Dq)
    basis: list[torch.Tensor] = []
    for r in rows:
        v = r
        for u_b in basis:
            proj = (v * u_b).sum(dim=-1, keepdim=True)
            v = v - proj * u_b
        norm = v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        basis.append(v / norm)

    eta = torch.randn_like(z_q)
    for u_b in basis:
        eta = eta - (eta * u_b).sum(dim=-1, keepdim=True) * u_b
    eta_unit = eta / eta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return eta_unit.detach()


def compute_null_invariance_loss(
    model,
    z_in: torch.Tensor,
    u_in: torch.Tensor,
    w_null: float = 2.0,
    eps_min: float = 1.5,
    eps_max: float = 2.5,
    n_samples: int = 32,
) -> torch.Tensor:
    """L_null = ||f_p(z_q + eps * P_null(eta), z_p, u) - f_p(z_q, z_p, u)||_2^2."""
    if w_null <= 0.0:
        return torch.zeros((), device=z_in.device, dtype=z_in.dtype)

    n = min(n_samples, z_in.shape[0])
    q_dim = model.q_dim
    z_sub = z_in[:n].detach()
    u_sub = u_in[:n].detach()
    zq = z_sub[:, :q_dim]
    zp = z_sub[:, q_dim:]

    eta_null = _sample_null_zq_directions(model, zq)
    eps = torch.empty((n, 1), device=z_in.device, dtype=z_in.dtype).uniform_(eps_min, eps_max)
    zq_pert = zq + eps * eta_null

    zu_clean = torch.cat([zq, zp, u_sub], dim=-1)
    zu_pert = torch.cat([zq_pert, zp, u_sub], dim=-1)
    fp_clean = model.predictor.force_head(model.predictor.backbone(zu_clean))
    fp_pert = model.predictor.force_head(model.predictor.backbone(zu_pert))

    # Also regularize restorative_q_head and dissipation_head gently? Keep exact f_p formula from spec.
    loss = (fp_pert - fp_clean).pow(2).sum(dim=-1).mean()
    return float(w_null) * loss


def make_gain_preserving_jsymp(
    orig_fn,
    target_jq_fro: float = 0.265,
    w_gain_floor: float = 8.0,
):
    """Wrap compute_jacobian_symplectic_alignment to add a lower-bound hinge on ||dq/du||_F."""

    def wrapped(
        model,
        z_in: torch.Tensor,
        u_in: torch.Tensor,
        dt: float,
        w_row: float,
        w_col: float,
        w_symp: float,
        jsymp_scale: float = 10.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        jc = model.joint_count
        u_req = u_in.detach().requires_grad_(True)
        z1 = model.m1(z_in.detach(), u_req).predicted_latent
        d1 = model.physical_decoder(z1)
        jq_rows = []
        jv_rows = []
        for k in range(jc):
            gq = torch.autograd.grad(d1[:, k].sum(), u_req, create_graph=True, retain_graph=True)[0]
            gv = torch.autograd.grad(d1[:, jc + k].sum(), u_req, create_graph=True, retain_graph=True)[0]
            jq_rows.append(gq)
            jv_rows.append(gv)
        jq = torch.stack(jq_rows, dim=1)
        jv = torch.stack(jv_rows, dim=1)

        l_cos = torch.zeros((), device=z_in.device, dtype=z_in.dtype)
        if w_row > 0.0:
            rc = F.cosine_similarity(jq, jv, dim=-1, eps=1e-6)
            l_cos = l_cos + float(w_row) * F.relu(0.5 - rc).mean()
        if w_col > 0.0:
            cc = F.cosine_similarity(jq, jv, dim=1, eps=1e-6)
            l_cos = l_cos + float(w_col) * F.relu(0.5 - cc).mean()

        l_symp = (
            float(w_symp) * float(jsymp_scale) * (jq - float(dt) * jv).pow(2).mean()
            if w_symp > 0.0
            else torch.zeros((), device=z_in.device, dtype=z_in.dtype)
        )

        # Control-gain floor hinge: zero whenever ||jq||_F >= target_jq_fro
        jq_fro = jq.flatten(1).norm(dim=-1)
        l_gain_floor = float(w_gain_floor) * F.relu(float(target_jq_fro) - jq_fro).pow(2).mean()
        return l_cos, l_symp + l_gain_floor

    return wrapped


def make_null_reg_jac_hinge(orig_hinge_fn, w_null: float, eps_min: float = 1.5, eps_max: float = 2.5):
    """Piggyback L_null onto compute_action_jacobian_hinge (runs in BOTH C6b and F4b)."""

    def wrapped(model, z0, u0, z1_clean, w_jac, jac_q_thresh, jac_p_thresh):
        base = orig_hinge_fn(model, z0, u0, z1_clean, w_jac, jac_q_thresh, jac_p_thresh)
        # Note: compute_action_jacobian_hinge is multiplied by stream_b_weight (0.5) in caller,
        # so scale by 2.0 to keep effective weight == w_null.
        l_null = compute_null_invariance_loss(
            model, z0, u0, w_null=2.0 * w_null, eps_min=eps_min, eps_max=eps_max, n_samples=32
        )
        return base + l_null

    return wrapped


def measure_phase3_jq_anchor(
    model,
    train_feats,
    train_data,
    device: torch.device,
    n_samples: int = 64,
) -> float:
    """Measure self-referenced mean ||dq_{t+1}/du_t||_F on incoming phase_3 model."""
    was_training = model.training
    model.eval()
    n = min(n_samples, train_feats.z_star.shape[0])
    t_idx = torch.clamp(train_data.t_c[:n], min=5, max=train_feats.z_star.shape[1] - 2)
    z_in = train_feats.z_star[torch.arange(n), t_idx].to(device)
    u_in = train_data.actions[torch.arange(n), t_idx].to(device).detach().requires_grad_(True)
    jc = model.joint_count
    with torch.enable_grad():
        z1 = model.m1(z_in, u_in).predicted_latent
        d1 = model.physical_decoder(z1)
        jq_rows = []
        for k in range(jc):
            gq = torch.autograd.grad(d1[:, k].sum(), u_in, retain_graph=(k < jc - 1))[0]
            jq_rows.append(gq.detach())
    jq = torch.stack(jq_rows, dim=1)
    ref_fro = float(jq.flatten(1).norm(dim=-1).mean().item())
    if was_training:
        model.train()
    return ref_fro


def run_ablation(
    name: str,
    use_gain_preserve: bool,
    use_null_reg: bool,
    cfg: ExperimentConfig,
    train_data,
    val_data,
    train_feats,
    val_feats,
    fk,
    device: torch.device,
    w_null: float = 2.0,
    stream_a_floor: float = 0.40,
    anchor_ratio: float = 0.95,
    w_gain_floor: float = 8.0,
) -> Path:
    print(f"\n{'='*72}\nRunning ablation: {name} (gain_preserve={use_gain_preserve}, null_reg={use_null_reg})\n{'='*72}", flush=True)
    t0 = time.perf_counter()

    exp_dir = OUT_DIR / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = exp_dir / "checkpoint_phase_4.pt"

    model = load_spwm(cfg, CKPT_P3, device)
    ref_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    cs.freeze_phase0_and_verify(model, reference_state=ref_state)

    orig_jsymp = cs.compute_jacobian_symplectic_alignment
    orig_jhinge = cs.compute_action_jacobian_hinge

    if use_gain_preserve:
        sc = cs.ContactStabilizationConfig.uniform(
            stream_a_w_floor=stream_a_floor,
            f4b_stream_a_w_start=stream_a_floor,
        )
        # Self-referenced phase_3 anchor (no hardcoded gain constant)
        ref_jq_fro = measure_phase3_jq_anchor(model, train_feats, train_data, device)
        target_jq_fro = anchor_ratio * ref_jq_fro
        print(f"[{name}] Self-referenced phase_3 ||dq/du||_F = {ref_jq_fro:.4f} -> floor = {target_jq_fro:.4f}", flush=True)
        cs.compute_jacobian_symplectic_alignment = make_gain_preserving_jsymp(
            orig_jsymp, target_jq_fro=target_jq_fro, w_gain_floor=w_gain_floor
        )
    else:
        sc = cs.ContactStabilizationConfig.uniform()

    if use_null_reg:
        cs.compute_action_jacobian_hinge = make_null_reg_jac_hinge(
            orig_jhinge, w_null=w_null, eps_min=1.5, eps_max=2.5
        )

    try:
        # If using L_null, run a 10-epoch C6b warm-adaptation with L_null before 30-epoch F4b
        if use_null_reg:
            print(f"[{name}] Stage 1 (C6b 10-ep warm-adaptation with L_null)...", flush=True)
            c6b_res = cs._run_stabilization_stage(
                stage_name=f"{name}_C6b",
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
                epochs=10,
                lr_predictor=sc.lr_predictor,
                lr_min=sc.lr_min,
                w_a_start=stream_a_floor if use_gain_preserve else sc.stream_a_w_start,
                w_a_fade_epochs=sc.stream_a_w_fade_epochs,
                use_f4b_losses=False,
                mid_snapshot_epoch=None,
                seed=42,
                verbose=True,
            )
            # Load best C6b EMA weights into model before F4b
            model.load_state_dict({k: v.to(device) for k, v in c6b_res["best_ckpt"]["model_state"].items()}, strict=True)
            cs.freeze_phase0_and_verify(model, reference_state=ref_state)

        print(f"[{name}] Stage 2 (F4b 30-ep)...", flush=True)
        f4b_res = cs._run_stabilization_stage(
            stage_name=f"{name}_F4b",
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
            verbose=True,
        )
    finally:
        cs.compute_jacobian_symplectic_alignment = orig_jsymp
        cs.compute_action_jacobian_hinge = orig_jhinge

    torch.save(f4b_res["best_ckpt"], out_ckpt)
    elapsed = time.perf_counter() - t0
    print(f"[{name}] Saved best EMA checkpoint (ep={f4b_res['best_epoch']}, score={f4b_res['best_score']:.3f}) -> {out_ckpt} ({elapsed:.1f}s)", flush=True)
    return out_ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, nargs="*", default=None, help="Subset of exp1_gain_preserve, exp2_null_reg, exp3_combined")
    parser.add_argument("--w-null", type=float, default=2.0)
    parser.add_argument("--stream-a-floor", type=float, default=0.40)
    parser.add_argument("--anchor-ratio", type=float, default=0.95)
    parser.add_argument("--w-gain-floor", type=float, default=8.0)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")

    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    train_ds = loaders["train"].dataset
    val_ds = loaders["val"].dataset

    fk_cpu = DifferentiableForwardKinematics()
    train_data = cs.pack_trajectory_dataset(train_ds, fk=fk_cpu)
    val_data = cs.pack_trajectory_dataset(val_ds, fk=fk_cpu)

    # Extract frozen Phase-0 features once (identical across all 3 ablations!)
    base_model = load_spwm(cfg, CKPT_P3, device)
    train_feats = cs.extract_phase0_features(base_model, train_data.events, train_data.actions, device=device)
    val_feats = cs.extract_phase0_features(base_model, val_data.events, val_data.actions, device=device)
    del base_model

    fk = DifferentiableForwardKinematics().to(device)

    plan = [
        ("exp1_gain_preserve", True, False),
        ("exp2_null_reg", False, True),
        ("exp3_combined", True, True),
    ]
    if args.only:
        plan = [p for p in plan if p[0] in set(args.only)]

    ckpts: list[Tuple[str, Path]] = []
    for name, gp, nr in plan:
        ckpt_path = run_ablation(
            name=name,
            use_gain_preserve=gp,
            use_null_reg=nr,
            cfg=cfg,
            train_data=train_data,
            val_data=val_data,
            train_feats=train_feats,
            val_feats=val_feats,
            fk=fk,
            device=device,
            w_null=args.w_null,
            stream_a_floor=args.stream_a_floor,
            anchor_ratio=args.anchor_ratio,
            w_gain_floor=args.w_gain_floor,
        )
        ckpts.append((name, ckpt_path))

    # Run Step 3 offline verification gates on all trained checkpoints (+ uniform_v1 reference)
    print(f"\n{'='*72}\nRunning Step 3 Offline Verification Gates...\n{'='*72}", flush=True)
    eval_episodes = load_eval_episodes(cfg)
    gate_results = []
    ref_ckpt = ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt"
    for lbl, cp in [("uniform_v1_ref", ref_ckpt)] + ckpts:
        r = evaluate_checkpoint(cp, lbl, device, cfg, eval_episodes)
        gate_results.append(r)
        print(
            f"[{lbl:20s}] on={r['on_manifold_jac']:.4f} | null={r['pure_null_jac']:.4f} "
            f"(drop={r['null_gain_drop_pct']:+5.1f}%) | off={r['off_manifold_jac']:.4f} | "
            f"||J_fp*dz_null||={r['fp_dist_null_mean']:.3f} (vis={r['fp_dist_vis_mean']:.3f}) | "
            f"PASS={r['all_gates_pass']}",
            flush=True,
        )

    out_json = OUT_DIR / "v0162_step3_gates.json"
    with open(out_json, "w") as f:
        json.dump(gate_results, f, indent=2)
    print(f"\nSaved Step 3 gate results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
