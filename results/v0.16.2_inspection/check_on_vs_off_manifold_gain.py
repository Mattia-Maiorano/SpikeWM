"""5-Minute Offline Check: Does Stage A (Null(D_q) drift) cause Stage B (low ||dq_pred/du||_F),
or are they independent?
Compares 1-step ||dq_pred(t+1)/du_t||_F and 10-step dQ/du at t_c+6:
  - uniform_v1: on-manifold (z_gt), off-manifold (z_live), and pure null-space shift (z_gt + P_null dz)
  - spwm_p1 (Stage 1): on-manifold (z_gt) vs off-manifold (z_live)
  - deep_gru_eq_s: on-manifold (grounded to t_c+6) vs off-manifold (open-loop PIL to t_c+6)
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

from experiments.eval.benchmark_mppi_control import _DeepGRUDecoderAdapter, _DeepGRUPredictorAdapter
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.models.baselines import DeepGRUPredictor
from spwm.models.rollout import ground_initial_state
from spwm.models.world_model import SPWM

OUT_DIR = Path(__file__).resolve().parent
BUF_LATCHED = ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/train_pil_buffer_latched_n128.pt"
CKPT_V1 = ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt"
CKPT_P1 = ROOT / "results/cw_sa_uniform/spwm_lif_trained_seed42/checkpoint_phase_1.pt"
CKPT_GRU = ROOT / "results/baselines_equalized/seed_42/deep_gru/model_best_s.pt"


def load_spwm(cfg: ExperimentConfig, ckpt_path: Path, device: torch.device) -> SPWM:
    model = SPWM.from_config(cfg).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = sd.get("model_state", sd.get("model_state_dict", sd))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def compute_gain(predictor, decoder, z_s: torch.Tensor, u_seq: torch.Tensor, s: int, eps: float = 1e-2) -> tuple[float, float]:
    """Return (1-step ||dq_pred(t+1)/du_t||_F, 10-step dQ/du)."""
    u0 = u_seq[s : s + 1]
    with torch.no_grad():
        z_next_0 = predictor(z_s, u0).predicted_latent
        q_next_0 = decoder(z_next_0)[:, :6]

        J_cols = []
        for j in range(6):
            du = torch.zeros_like(u0)
            du[0, j] = eps
            z_p = predictor(z_s, u0 + du).predicted_latent
            q_p = decoder(z_p)[:, :6]
            J_cols.append(((q_p - q_next_0) / eps).squeeze(0))
        J = torch.stack(J_cols, dim=1)
        jac_fro = float(torch.linalg.norm(J, ord="fro").item())

        z_r = z_s.clone()
        for k in range(10):
            z_r = predictor(z_r, u_seq[s + k : s + k + 1]).predicted_latent
        q_r10 = decoder(z_r)[:, :6]

        du_vec = torch.ones((1, 6), device=u0.device) * (eps / np.sqrt(6.0))
        z_rp = z_s.clone()
        for k in range(10):
            z_rp = predictor(z_rp, u_seq[s + k : s + k + 1] + du_vec).predicted_latent
        q_rp10 = decoder(z_rp)[:, :6]
        disp10 = float(((q_rp10 - q_r10).norm().item()) / eps)
    return jac_fro, disp10


def project_null_zq(model: SPWM, z_gt: torch.Tensor, z_live: torch.Tensor) -> torch.Tensor:
    """Return z_gt with ONLY the Null(D_q) component of (z_live - z_gt) added to z_q."""
    q_dim = model.latent_dim // 2
    z_q = z_gt[:, :q_dim].detach().clone().requires_grad_(True)
    z_p = z_gt[:, q_dim:].detach().clone()

    def dec_fn(zq_in: torch.Tensor) -> torch.Tensor:
        return model.physical_decoder(torch.cat([zq_in, z_p], dim=-1))[0, :6]

    J_D = torch.autograd.functional.jacobian(dec_fn, z_q).squeeze(1)  # (6, 64)
    _, _, Vh_D = torch.linalg.svd(J_D, full_matrices=True)
    V_vis = Vh_D[:6, :]

    dz = (z_live[:, :q_dim] - z_gt[:, :q_dim]).squeeze(0).detach()
    dz_vis = V_vis.T @ (V_vis @ dz)
    dz_null = dz - dz_vis
    z_out = z_gt.clone().detach()
    z_out[:, :q_dim] = z_gt[:, :q_dim] + dz_null.unsqueeze(0)
    return z_out


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    buf = torch.load(BUF_LATCHED, map_location="cpu", weights_only=False)
    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    train_ds = loaders["train"].dataset

    # Pick first 16 latched episodes with t_c + 16 < 104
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

    print(f"Loaded {len(tid_to_sample)}/{len(wanted_tids)} matching episodes.")

    m_v1 = load_spwm(cfg, CKPT_V1, device)
    m_p1 = load_spwm(cfg, CKPT_P1, device)

    gru = DeepGRUPredictor(
        in_channels=cfg.model.in_channels,
        height=cfg.environment.height,
        width=cfg.environment.width,
        encoder_dim=cfg.model.encoder_dim,
        hidden_dim=164,
        action_dim=cfg.environment.action_dim,
        joint_count=cfg.environment.joint_count,
    ).to(device)
    gru_sd = torch.load(CKPT_GRU, map_location=device, weights_only=False)["model_state"]
    gru.load_state_dict(gru_sd, strict=True)
    gru.eval()
    gru_pred = _DeepGRUPredictorAdapter(gru).to(device)
    gru_dec = _DeepGRUDecoderAdapter(gru).to(device)

    results: dict[str, dict[str, list[float]]] = {
        k: {"jac": [], "d10": []}
        for k in [
            "uniform_v1_on_manifold_gt",
            "uniform_v1_pure_null_shift",
            "uniform_v1_off_manifold_live",
            "spwm_p1_on_manifold_gt",
            "spwm_p1_off_manifold_live",
            "deep_gru_on_manifold_gt",
            "deep_gru_off_manifold_live",
        ]
    }

    for tid, buf_i in wanted_tids.items():
        sample = tid_to_sample[tid]
        events = sample["events"].unsqueeze(0).to(device)
        actions_gt = sample["actions"].unsqueeze(0).to(device)
        be = buf["burnin_events"][buf_i : buf_i + 1].to(device)
        ba = buf["burnin_actions"][buf_i : buf_i + 1].to(device)
        u_pil = buf["actions"][buf_i].to(device)
        t_c = int(buf["contact_steps"][buf_i].item())
        t_eval = t_c + 6
        s = t_eval - 5  # index in u_pil (which starts at t=5)

        # 1. uniform_v1
        with torch.no_grad():
            _, _, z_gt_seq = ground_initial_state(m_v1, events, t_start=t_eval, actions=actions_gt)
            z_gt = z_gt_seq[:, t_eval]
            z_live, _, _ = ground_initial_state(m_v1, be, t_start=5, actions=ba)
            for k in range(s):
                z_live = m_v1.predictor(z_live, u_pil[k : k + 1]).predicted_latent
        z_null = project_null_zq(m_v1, z_gt, z_live)

        for key, z_in in [
            ("uniform_v1_on_manifold_gt", z_gt),
            ("uniform_v1_pure_null_shift", z_null),
            ("uniform_v1_off_manifold_live", z_live),
        ]:
            j, d10 = compute_gain(m_v1.predictor, m_v1.physical_decoder, z_in, u_pil, s)
            results[key]["jac"].append(j)
            results[key]["d10"].append(d10)

        # 2. spwm_p1 (Stage 1)
        with torch.no_grad():
            _, _, z_gt_seq_p1 = ground_initial_state(m_p1, events, t_start=t_eval, actions=actions_gt)
            z_gt_p1 = z_gt_seq_p1[:, t_eval]
            z_live_p1, _, _ = ground_initial_state(m_p1, be, t_start=5, actions=ba)
            for k in range(s):
                z_live_p1 = m_p1.predictor(z_live_p1, u_pil[k : k + 1]).predicted_latent
        for key, z_in in [
            ("spwm_p1_on_manifold_gt", z_gt_p1),
            ("spwm_p1_off_manifold_live", z_live_p1),
        ]:
            j, d10 = compute_gain(m_p1.predictor, m_p1.physical_decoder, z_in, u_pil, s)
            results[key]["jac"].append(j)
            results[key]["d10"].append(d10)

        # 3. deep_gru_eq_s
        with torch.no_grad():
            h1 = torch.zeros((1, gru.hidden_dim), device=device)
            h2 = torch.zeros((1, gru.hidden_dim), device=device)
            for t in range(t_eval + 1):
                feat = gru.encoder(events[:, t])
                act = actions_gt[:, t - 1] if t > 0 else torch.zeros((1, 6), device=device)
                h1 = gru.gru1(torch.cat([feat, act], dim=-1), h1)
                h2 = gru.gru2(h1, h2)
            z_gt_gru = torch.cat([h1, h2], dim=-1)

            h1 = torch.zeros((1, gru.hidden_dim), device=device)
            h2 = torch.zeros((1, gru.hidden_dim), device=device)
            for t in range(6):
                feat = gru.encoder(be[:, t])
                act = ba[:, t - 1] if t > 0 else torch.zeros((1, 6), device=device)
                h1 = gru.gru1(torch.cat([feat, act], dim=-1), h1)
                h2 = gru.gru2(h1, h2)
            z_live_gru = torch.cat([h1, h2], dim=-1)
            for k in range(s):
                z_live_gru = gru_pred(z_live_gru, u_pil[k : k + 1]).predicted_latent

        for key, z_in in [
            ("deep_gru_on_manifold_gt", z_gt_gru),
            ("deep_gru_off_manifold_live", z_live_gru),
        ]:
            j, d10 = compute_gain(gru_pred, gru_dec, z_in, u_pil, s)
            results[key]["jac"].append(j)
            results[key]["d10"].append(d10)

    print("\n=== On-Manifold vs Off-Manifold Control Gain at t_c + 6 (N=16) ===")
    summary = {}
    for k, v in results.items():
        jm, js = float(np.mean(v["jac"])), float(np.std(v["jac"]))
        dm, ds = float(np.mean(v["d10"])), float(np.std(v["d10"]))
        summary[k] = {"jac_fro_mean": jm, "jac_fro_std": js, "disp10_mean": dm, "disp10_std": ds}
        print(f"  {k:30s} | ||dQ/du||_F = {jm:.4f} ± {js:.4f} | 10-step dQ/du = {dm:.4f} ± {ds:.4f}")

    out_path = OUT_DIR / "check_on_vs_off_manifold_gain.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
