"""Section 2: Plant-Gain Hypothesis & Open-Loop u_exec vs u_applied Rollout Audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spwm.contracts.config import ExperimentConfig
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import ground_initial_state
from spwm.models.world_model import SPWM

OUT_DIR = Path(__file__).resolve().parent

CKPTS = {
    "uniform_v1": ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt",
    "pil_dagger_v1": ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/uniform_v1_pil_dagger_seed42/checkpoint_phase_4.pt",
    "pil_dagger_v3": ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/uniform_v1_pil_dagger_v3_seed42/checkpoint_phase_4.pt",
}
DEEP_GRU_CKPT = ROOT / "results/baselines_equalized/seed_42/deep_gru/model_best_s.pt"
BUF_LATCHED = ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/train_pil_buffer_latched_n128.pt"
BUF_DIRECT = ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/train_pil_buffer_n128.pt"


def load_spwm(cfg: ExperimentConfig, ckpt_path: Path, device: torch.device) -> SPWM:
    model = SPWM.from_config(cfg).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = sd.get("model_state", sd.get("model_state_dict", sd))
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def burnin_spwm(model: SPWM, burnin_events: torch.Tensor, burnin_actions: torch.Tensor) -> torch.Tensor:
    """Burn-in from t=0..5 to get z_5. burnin_events: (B, 6, 4, 32, 32), burnin_actions: (B, 6, 6)."""
    with torch.no_grad():
        z, _, _ = ground_initial_state(model, burnin_events, t_start=5, actions=burnin_actions)
        return z


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    fk = DifferentiableForwardKinematics().to(device)

    buf = torch.load(BUF_LATCHED, map_location="cpu", weights_only=False)
    buf_dir = torch.load(BUF_DIRECT, map_location="cpu", weights_only=False)

    # 1. PD Saturation Audit on latched buffer [t_c+6, 104]
    actions_all = buf["actions"]  # (128, 100, 6), t=5..104 -> idx 0..99
    q_phys_all = buf["q_phys"]    # (128, 100, 6)
    tc_all = buf["contact_steps"] # (128,)
    latched_all = buf["latched"].bool()

    sat_elem_counts = []
    sat_step_counts = []
    sat_per_joint = np.zeros(6, dtype=np.float64)
    total_post_steps = 0

    for i in range(len(tc_all)):
        if not latched_all[i]:
            continue
        start_idx = max(0, int(tc_all[i].item()) + 6 - 5)
        if start_idx >= 99:
            continue
        u_post = actions_all[i, start_idx:]  # (L, 6)
        sat_mask = u_post.abs() >= 0.999
        sat_elem_counts.append(sat_mask.float().mean().item())
        sat_step_counts.append(sat_mask.any(dim=-1).float().mean().item())
        sat_per_joint += sat_mask.float().sum(dim=0).numpy()
        total_post_steps += u_post.shape[0]

    sat_per_joint /= max(1, total_post_steps)
    print("\n=== 1. 4.0x PD Boost Saturation Audit on Latched Buffer [t_c+6, 104] ===")
    print(f"  Element-wise saturation (|u_applied|>=0.999): {np.mean(sat_elem_counts)*100:.2f}%")
    print(f"  Step-wise saturation (any joint saturated):   {np.mean(sat_step_counts)*100:.2f}%")
    print(f"  Per-joint saturation (%): {[round(x*100, 2) for x in sat_per_joint]}")

    # 2. Plant-Gain Sensitivity (||dq_pred(t+1)/du_t||_F and 10-step displacement per unit ||du||)
    # Use first 24 latched episodes with t_c + 6 + 10 < 104
    sel_eps = [i for i in range(len(tc_all)) if latched_all[i] and (int(tc_all[i].item()) + 16 < 104)][:24]
    print(f"\n=== 2. Step-Wise Plant-Gain Sensitivity on {len(sel_eps)} Post-Contact States (t = t_c + 6) ===")

    # Real Unity empirical gain on those same post-contact windows
    unity_1step_dq_per_u = []
    unity_10step_dq_per_u = []
    for i in sel_eps:
        s = int(tc_all[i].item()) + 6 - 5
        dq1 = (q_phys_all[i, s + 1] - q_phys_all[i, s]).norm().item()
        u1 = actions_all[i, s].norm().item() + 1e-8
        dq10 = (q_phys_all[i, s + 10] - q_phys_all[i, s]).norm().item()
        u10 = actions_all[i, s : s + 10].norm(dim=-1).mean().item() + 1e-8
        unity_1step_dq_per_u.append(dq1 / u1)
        unity_10step_dq_per_u.append(dq10 / u10)

    print(
        f"  Real Unity (empirical) | 1-step ||dq||/||u|| = {np.mean(unity_1step_dq_per_u):.4f} | "
        f"10-step ||dq_10||/mean(||u||) = {np.mean(unity_10step_dq_per_u):.4f}"
    )

    gain_results: dict = {
        "unity_empirical": {
            "dq1_over_u_mean": float(np.mean(unity_1step_dq_per_u)),
            "dq10_over_u_mean": float(np.mean(unity_10step_dq_per_u)),
        }
    }

    rollout_results: dict = {}

    for name, ckpt_path in CKPTS.items():
        model = load_spwm(cfg, ckpt_path, device)
        jac_norms = []
        disp10_per_du = []
        dq1_over_u = []
        dq10_over_u = []

        # Also 10-step open-loop rollout error on [t_c+6, t_c+16] with u_applied vs u_unboosted (q_phys/3.14)
        err10_q_applied = []
        err10_ee_applied = []
        err10_q_unboost = []
        err10_ee_unboost = []

        for i in sel_eps:
            be = buf["burnin_events"][i : i + 1].to(device)
            ba = buf["burnin_actions"][i : i + 1].to(device)
            u_seq = actions_all[i].to(device)  # (100, 6)
            q_seq = q_phys_all[i].to(device)   # (100, 6)
            s = int(tc_all[i].item()) + 6 - 5

            with torch.no_grad():
                z = burnin_spwm(model, be, ba)
                for t in range(s):
                    z = model.predictor(z, u_seq[t : t + 1]).predicted_latent
                z_s = z.detach()

            # Local Jacobian ||dq_pred(t+1) / du_t||_F via finite differences (eps=1e-2)
            eps = 1e-2
            u0 = u_seq[s : s + 1]
            with torch.no_grad():
                q_s = model.physical_decoder(z_s)[:, :6]
                z_next_0 = model.predictor(z_s, u0).predicted_latent
                q_next_0 = model.physical_decoder(z_next_0)[:, :6]

                J_cols = []
                for j in range(6):
                    du = torch.zeros_like(u0)
                    du[0, j] = eps
                    z_p = model.predictor(z_s, u0 + du).predicted_latent
                    q_p = model.physical_decoder(z_p)[:, :6]
                    J_cols.append(((q_p - q_next_0) / eps).squeeze(0))
                J = torch.stack(J_cols, dim=1)  # (6, 6)
                jac_norms.append(torch.linalg.norm(J, ord="fro").item())

                # 1-step & 10-step baseline displacement
                dq1_over_u.append(((q_next_0 - q_s).norm().item()) / (u0.norm().item() + 1e-8))

                # 10-step open-loop rollout with u_applied
                z_r = z_s.clone()
                for k in range(10):
                    z_r = model.predictor(z_r, u_seq[s + k : s + k + 1]).predicted_latent
                q_r10 = model.physical_decoder(z_r)[:, :6]
                dq10_over_u.append(((q_r10 - q_s).norm().item()) / (u_seq[s : s + 10].norm(dim=-1).mean().item() + 1e-8))

                err10_q_applied.append((q_r10.squeeze(0) - q_seq[s + 10]).norm().item())
                ee_pred = fk.forward_homogeneous(q_r10)[0, :3, 3]
                ee_true = fk.forward_homogeneous(q_seq[s + 10 : s + 11])[0, :3, 3]
                err10_ee_applied.append((ee_pred - ee_true).norm().item() * 100.0)

                # 10-step displacement per unit ||du|| (perturb all 10 steps by +eps along unit vector)
                du_vec = torch.ones((1, 6), device=device) * (eps / np.sqrt(6.0))
                z_rp = z_s.clone()
                for k in range(10):
                    z_rp = model.predictor(z_rp, u_seq[s + k : s + k + 1] + du_vec).predicted_latent
                q_rp10 = model.physical_decoder(z_rp)[:, :6]
                disp10_per_du.append(((q_rp10 - q_r10).norm().item()) / eps)

                # 10-step open-loop rollout with unboosted u = clip(q_phys[t+1] / 3.14, -1, 1)
                z_u = z_s.clone()
                for k in range(10):
                    u_unb = torch.clamp(q_seq[s + k + 1 : s + k + 2] / 3.14, -1.0, 1.0)
                    z_u = model.predictor(z_u, u_unb).predicted_latent
                q_u10 = model.physical_decoder(z_u)[:, :6]
                err10_q_unboost.append((q_u10.squeeze(0) - q_seq[s + 10]).norm().item())
                ee_u = fk.forward_homogeneous(q_u10)[0, :3, 3]
                err10_ee_unboost.append((ee_u - ee_true).norm().item() * 100.0)

        gain_results[name] = {
            "jac_fro_mean": float(np.mean(jac_norms)),
            "jac_fro_std": float(np.std(jac_norms)),
            "disp10_per_du_mean": float(np.mean(disp10_per_du)),
            "dq1_over_u_mean": float(np.mean(dq1_over_u)),
            "dq10_over_u_mean": float(np.mean(dq10_over_u)),
        }
        rollout_results[name] = {
            "latched_u_applied_10step_q_rad": float(np.mean(err10_q_applied)),
            "latched_u_applied_10step_ee_cm": float(np.mean(err10_ee_applied)),
            "latched_u_unboosted_10step_q_rad": float(np.mean(err10_q_unboost)),
            "latched_u_unboosted_10step_ee_cm": float(np.mean(err10_ee_unboost)),
        }
        g = gain_results[name]
        r = rollout_results[name]
        print(
            f"  {name:15s} | ||dQ/du||_F = {g['jac_fro_mean']:.4f}±{g['jac_fro_std']:.4f} | "
            f"10-step dQ/du = {g['disp10_per_du_mean']:.4f} | "
            f"10-step EE err: u_applied={r['latched_u_applied_10step_ee_cm']:.2f} cm vs u_unboosted={r['latched_u_unboosted_10step_ee_cm']:.2f} cm"
        )

    # Also evaluate uniform_v1 on direct_u_exec buffer (train_pil_buffer_n128.pt)
    model_v1 = load_spwm(cfg, CKPTS["uniform_v1"], device)
    dir_q_err, dir_ee_err = [], []
    for i in range(24):
        s = min(80, max(10, int(buf_dir["contact_steps"][i].item()) + 6 - 5))
        be = buf_dir["burnin_events"][i : i + 1].to(device)
        ba = buf_dir["burnin_actions"][i : i + 1].to(device)
        u_seq = buf_dir["actions"][i].to(device)
        q_seq = buf_dir["q_phys"][i].to(device)
        with torch.no_grad():
            z = burnin_spwm(model_v1, be, ba)
            for t in range(s):
                z = model_v1.predictor(z, u_seq[t : t + 1]).predicted_latent
            for k in range(10):
                z = model_v1.predictor(z, u_seq[s + k : s + k + 1]).predicted_latent
            q_r10 = model_v1.physical_decoder(z)[:, :6]
            dir_q_err.append((q_r10.squeeze(0) - q_seq[s + 10]).norm().item())
            ee_pred = fk.forward_homogeneous(q_r10)[0, :3, 3]
            ee_true = fk.forward_homogeneous(q_seq[s + 10 : s + 11])[0, :3, 3]
            dir_ee_err.append((ee_pred - ee_true).norm().item() * 100.0)
    rollout_results["uniform_v1"]["direct_u_exec_10step_q_rad"] = float(np.mean(dir_q_err))
    rollout_results["uniform_v1"]["direct_u_exec_10step_ee_cm"] = float(np.mean(dir_ee_err))
    print(f"  uniform_v1 on direct_u_exec buffer (10-step): q={np.mean(dir_q_err):.4f} rad, EE={np.mean(dir_ee_err):.2f} cm")

    out = {
        "pd_saturation": {
            "elem_pct": float(np.mean(sat_elem_counts) * 100.0),
            "step_pct": float(np.mean(sat_step_counts) * 100.0),
            "per_joint_pct": [float(x * 100.0) for x in sat_per_joint],
        },
        "plant_gain": gain_results,
        "open_loop_10step_audit": rollout_results,
    }
    out_path = OUT_DIR / "sec2_plant_gain_and_action_audit.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
