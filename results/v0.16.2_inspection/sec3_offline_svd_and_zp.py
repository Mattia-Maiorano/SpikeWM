"""Section 3 (SVD null-space vs force-network sensitivity, z_p at t_c+6, z_q_live vs z_q_obs)
+ Section 1.2 (Winning vs Oracle MPPI cost breakdown at t=80..103)
+ Section 1.1 (Spatial XYZ & per-joint error decomposition on real Unity PIL latched rollouts).
Runs 100% offline using train_pil_buffer_latched_n128.pt + Val [3200..3249] dataset & existing logs.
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

from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import ground_initial_state
from spwm.models.world_model import SPWM
from spwm.utils.reproducibility import set_seed

OUT_DIR = Path(__file__).resolve().parent
CKPT_V1 = ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt"
BUF_LATCHED = ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/train_pil_buffer_latched_n128.pt"
T5_15_JSON = ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/t5_15_decomposition.json"
LATENT_TRACE_JSON = ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/latent_trace_and_oracle_reset.json"


def eval_mppi_cost_terms(
    controller: LatentMPPIController,
    model: SPWM,
    fk: DifferentiableForwardKinematics,
    z_curr: torch.Tensor,
    u_seq: torch.Tensor,
    u_prev: torch.Tensor,
    target_pose_plan: torch.Tensor,
    p_init: torch.Tensor,
    q_init: torch.Tensor,
    q_prev: torch.Tensor,
) -> dict[str, float]:
    H = u_seq.shape[0]
    z = z_curr.clone()
    q_list = []
    for k in range(H):
        z = model.predictor(z, u_seq[k : k + 1]).predicted_latent
        q_list.append(model.physical_decoder(z)[0, :6])
    q_hat = torch.stack(q_list, dim=0).unsqueeze(0)
    mats = fk.forward_homogeneous(q_hat.view(H, 6)).view(1, H, 4, 4)
    ee_pos = mats[:, :, :3, 3]
    R_ee = mats[:, :, :3, :3]

    target_coords = target_pose_plan[:, :3, 3]
    target_rot = target_pose_plan[:, :3, :3]
    target_pos_b = target_coords.unsqueeze(0)
    target_rot_b = target_rot.unsqueeze(0)

    pos_err = torch.norm(ee_pos - target_pos_b, p=2, dim=-1)
    pos_cost = float((controller.w_pos * pos_err.sum()).item())
    dist_factor = torch.clamp((pos_err - 0.03) / 0.10, 0.0, 1.0)

    r_rel = torch.matmul(R_ee.transpose(-1, -2), target_rot_b)
    trace_r = torch.diagonal(r_rel, dim1=-2, dim2=-1).sum(-1)
    cos_theta = torch.clamp((trace_r - 1.0) * 0.5, -1.0, 1.0)
    theta_err = torch.acos(torch.clamp(cos_theta, -0.999999, 0.999999))
    rot_cost = float((controller.w_rot * ((1.0 - cos_theta) + 0.5 * theta_err).sum()).item())

    u_b = u_seq.unsqueeze(0)
    delta_u = torch.cat([(u_b[:, 0] - u_prev.unsqueeze(0)).unsqueeze(1), u_b[:, 1:] - u_b[:, :-1]], dim=1)
    jerk_cost = float((controller.w_jerk * (delta_u ** 2).sum()).item())

    p_0 = p_init.view(1, 1, 3)
    p_traj = torch.cat([p_0, ee_pos], dim=1)
    delta_p = p_traj[:, 1:, :] - p_traj[:, :-1, :]

    dir_vec = target_pos_b - p_traj[:, :-1, :]
    dir_target = dir_vec / (torch.norm(dir_vec, dim=-1, keepdim=True) + 1e-6)
    step_progress = torch.sum(delta_p * dir_target, dim=-1)
    progress_cost = float((-(step_progress * controller.w_progress * dist_factor).sum()).item())

    ref_0 = p_init.view(1, 3)
    ref_traj = torch.cat([ref_0, target_coords], dim=0)
    delta_p_ref = (ref_traj[1:, :] - ref_traj[:-1, :]).unsqueeze(0)
    cart_vel = torch.norm(delta_p - delta_p_ref, dim=-1)
    damping_cost = float((controller.w_damping * cart_vel * (1.0 - dist_factor)).sum().item())

    q_seq = torch.cat([q_prev.view(1, 1, 6), q_init.view(1, 1, 6), q_hat], dim=1)
    q_accel = q_seq[:, 2:, :] - 2.0 * q_seq[:, 1:-1, :] + q_seq[:, :-2, :]
    joint_accel_cost = float((controller.w_joint_accel * (q_accel ** 2).sum()).item())

    limit_margin = torch.clamp(q_hat.abs() - 2.9, min=0.0)
    joint_limit_cost = float((controller.w_joint_limit * (limit_margin ** 2).sum()).item())

    total = pos_cost + rot_cost + jerk_cost + progress_cost + damping_cost + joint_accel_cost + joint_limit_cost
    return {
        "pos": pos_cost,
        "rot": rot_cost,
        "progress": progress_cost,
        "damping": damping_cost,
        "joint_accel": joint_accel_cost,
        "jerk": jerk_cost,
        "joint_limit": joint_limit_cost,
        "total": total,
        "pred_ee_err_end_cm": float(pos_err[0, -1].item() * 100.0),
    }


def compute_svd_nullspace(model: SPWM, z_live: torch.Tensor, z_ref: torch.Tensor, u_t: torch.Tensor) -> dict:
    q_dim = model.latent_dim // 2
    z_q = z_live[:, :q_dim].detach().clone().requires_grad_(True)
    z_p = z_live[:, q_dim:].detach().clone()
    u = u_t.detach().clone()

    def dec_fn(zq_in: torch.Tensor) -> torch.Tensor:
        return model.physical_decoder(torch.cat([zq_in, z_p], dim=-1))[0, :6]

    J_D = torch.autograd.functional.jacobian(dec_fn, z_q).squeeze(1)  # (6, 64)
    _, S_D, Vh_D = torch.linalg.svd(J_D, full_matrices=True)
    V_vis = Vh_D[:6, :]
    V_null = Vh_D[6:, :]

    def fp_fn(zq_in: torch.Tensor) -> torch.Tensor:
        z_next = model.predictor(torch.cat([zq_in, z_p], dim=-1), u).predicted_latent
        return z_next[0, q_dim:] - z_p[0]

    J_fp = torch.autograd.functional.jacobian(fp_fn, z_q).squeeze(1)  # (64, 64)
    J_fp_null = J_fp @ V_null.T
    S_fp_null = torch.linalg.svdvals(J_fp_null).detach().cpu().numpy()

    dz = (z_live[:, :q_dim] - z_ref[:, :q_dim]).squeeze(0).detach()
    dz_vis = V_vis.T @ (V_vis @ dz)
    dz_null = dz - dz_vis
    fp_vis = J_fp @ dz_vis
    fp_null = J_fp @ dz_null

    return {
        "S_D_top6": [float(x) for x in S_D.detach().cpu().numpy()],
        "S_fp_null_top5": [float(x) for x in S_fp_null[:5]],
        "fp_null_top5_energy_frac": float(np.sum(S_fp_null[:5] ** 2) / (np.sum(S_fp_null ** 2) + 1e-12)),
        "fp_null_top10_energy_frac": float(np.sum(S_fp_null[:10] ** 2) / (np.sum(S_fp_null ** 2) + 1e-12)),
        "dz_norm": float(dz.norm().item()),
        "dz_vis_norm": float(dz_vis.norm().item()),
        "dz_null_norm": float(dz_null.norm().item()),
        "null_frac": float((dz_null.norm() / (dz.norm() + 1e-8)).item()),
        "fp_vis_norm": float(fp_vis.norm().item()),
        "fp_null_norm": float(fp_null.norm().item()),
        "fp_null_to_vis_ratio": float((fp_null.norm() / (fp_vis.norm() + 1e-8)).item()),
    }


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    model = SPWM.from_config(cfg).to(device)
    sd = torch.load(CKPT_V1, map_location=device, weights_only=False)
    model.load_state_dict(sd["model_state"], strict=True)
    model.eval()
    fk = DifferentiableForwardKinematics().to(device)
    controller = LatentMPPIController(
        predictor=model.predictor,
        physical_decoder=model.physical_decoder,
        config=cfg.mppi,
    )
    q_dim = model.latent_dim // 2

    # --- A. Summarize existing t5_15_decomposition.json (Section 3.1 early z_q_live vs z_q_obs) ---
    with open(T5_15_JSON) as f:
        t5_15 = json.load(f)
    print("=== SECTION 3.1 (from t5_15_decomposition.json, Val [3200..3204]) ===")
    print("  keys:", list(t5_15.keys()))

    # --- B. Load latched PIL buffer + matching train dataset trajectories ---
    buf = torch.load(BUF_LATCHED, map_location="cpu", weights_only=False)
    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    train_ds = loaders["train"].dataset

    # Map trajectory_id -> dataset index for first 16 latched episodes
    latched_indices = [i for i in range(len(buf["latched"])) if buf["latched"][i] and int(buf["contact_steps"][i]) + 10 < 104][:16]
    wanted_tids = {int(buf["trajectory_ids"][i].item()): i for i in latched_indices}

    tid_to_sample = {}
    for idx in range(len(train_ds)):
        s = train_ds[idx]
        tid = int(s["trajectory_id"])
        if tid in wanted_tids:
            tid_to_sample[tid] = s
        if len(tid_to_sample) == len(wanted_tids):
            break

    print(f"\nLoaded {len(tid_to_sample)}/{len(wanted_tids)} matching train trajectories for SVD / z_p / XYZ / MPPI audit.")

    svd_list = []
    zp_list = []
    mppi_win_list = []
    mppi_ora_list = []
    xyz_post_list = []
    xyz_end_list = []
    q_err_end_list = []
    early_detour_list = []
    ee104_list = []

    for tid, buf_i in wanted_tids.items():
        if tid not in tid_to_sample:
            continue
        sample = tid_to_sample[tid]
        events = sample["events"].unsqueeze(0).to(device)
        actions_gt = sample["actions"].unsqueeze(0).to(device)
        q_gt = sample["joint_positions"].to(device)  # (T, 6)
        all_target_mats = fk.forward_homogeneous(q_gt)

        be = buf["burnin_events"][buf_i : buf_i + 1].to(device)
        ba = buf["burnin_actions"][buf_i : buf_i + 1].to(device)
        u_pil = buf["actions"][buf_i].to(device)      # (100, 6), t=5..104
        q_pil = buf["q_phys"][buf_i].to(device)       # (100, 6), t=5..104
        v_pil = buf["v_phys"][buf_i].to(device)       # (100, 6), t=5..104
        ee_pil = buf["ee_pos_phys"][buf_i].to(device) # (100, 3), t=5..104
        t_c = int(buf["contact_steps"][buf_i].item())

        # Spatial & joint error decomposition (Section 1.1) on real Unity PIL rollout
        s_post = max(0, t_c + 6 - 5)
        ee_tgt_seq = all_target_mats[5:105, :3, 3]
        dxyz_post = (ee_pil[s_post:] - ee_tgt_seq[s_post:]) * 100.0  # cm
        xyz_post_list.append(dxyz_post.mean(dim=0).detach().cpu().numpy())
        xyz_end_list.append(((ee_pil[-1] - ee_tgt_seq[-1]) * 100.0).detach().cpu().numpy())
        q_err_end_list.append((q_pil[-1] - q_gt[104]).detach().cpu().numpy())
        early_detour = float((q_pil[:11] - q_gt[5:16]).norm(dim=-1).max().item())
        early_detour_list.append(early_detour)
        ee104_list.append(float((ee_pil[-1] - ee_tgt_seq[-1]).norm().item() * 100.0))

        # Grounded GT sequence
        with torch.no_grad():
            _, _, z_gt_seq = ground_initial_state(model, events, t_start=104, actions=actions_gt)
            z_curr, _, _ = ground_initial_state(model, be, t_start=5, actions=ba)

        # Roll out along PIL trajectory to t_c+6 and to t=80..103
        for idx_step in range(99):
            t = 5 + idx_step
            if t == t_c + 6:
                z_gt_t = z_gt_seq[:, t]
                svd_list.append(compute_svd_nullspace(model, z_curr, z_gt_t, u_pil[idx_step : idx_step + 1]))
                zp_l = z_curr[0, q_dim:].detach()
                zp_g = z_gt_t[0, q_dim:].detach()
                zp_list.append({
                    "zp_live_norm": float(zp_l.norm().item()),
                    "zp_gt_norm": float(zp_g.norm().item()),
                    "zp_diff_norm": float((zp_l - zp_g).norm().item()),
                    "zp_cos_sim": float(torch.nn.functional.cosine_similarity(zp_l.unsqueeze(0), zp_g.unsqueeze(0)).item()),
                    "v_phys_norm": float(v_pil[idx_step].norm().item()),
                })

            # Section 1.2: MPPI cost breakdown at t=85, 90, 95, 100 (first 6 eps to stay fast)
            if len(mppi_win_list) < 24 and t in (85, 90, 95, 100):
                H = controller.horizon
                target_pose_plan = torch.stack([all_target_mats[min(t + tau, 104)] for tau in range(1, H + 1)], dim=0)
                p_init = ee_pil[idx_step]
                q_init = q_pil[idx_step]
                q_prev = q_pil[max(0, idx_step - 1)]
                u_prev = u_pil[max(0, idx_step - 1)]
                set_seed(42 * 100000 + tid + t)
                controller.reset()
                controller.prev_action = u_prev.clone()
                res = controller.plan_step(z_curr, target_pose_plan, prev_action=u_prev)
                u_seq_win = res.nominal_action_sequence.detach().clone()
                u_tgt_104 = torch.clamp(q_gt[104] / 3.14, -1.0, 1.0).unsqueeze(0).expand(H, 6)
                u_seq_ora = torch.clamp(u_seq_win + 0.15 * (u_tgt_104 - u_seq_win), -1.0, 1.0)
                mppi_win_list.append(eval_mppi_cost_terms(controller, model, fk, z_curr, u_seq_win, u_prev, target_pose_plan, p_init, q_init, q_prev))
                mppi_ora_list.append(eval_mppi_cost_terms(controller, model, fk, z_curr, u_seq_ora, u_prev, target_pose_plan, p_init, q_init, q_prev))

            with torch.no_grad():
                z_curr = model.predictor(z_curr, u_pil[idx_step : idx_step + 1]).predicted_latent

    # Print results
    xyz_end_arr = np.array(xyz_end_list)
    q_err_arr = np.array(q_err_end_list)
    print("\n=== SECTION 1.1: Spatial XYZ & Per-Joint Error Decomposition (Latched Unity PIL, N=16) ===")
    print(f"  Mean EE@104: {np.mean(ee104_list):.2f} cm | Early detour max ||q_phys-q_gt||_[5..15]: {np.mean(early_detour_list):.3f} rad")
    print(f"  dXYZ@104 mean (cm): ({xyz_end_arr[:,0].mean():+.2f}, {xyz_end_arr[:,1].mean():+.2f}, {xyz_end_arr[:,2].mean():+.2f})")
    print(f"  |dXYZ|@104 mean (cm): ({np.abs(xyz_end_arr[:,0]).mean():.2f}, {np.abs(xyz_end_arr[:,1]).mean():.2f}, {np.abs(xyz_end_arr[:,2]).mean():.2f})")
    print(f"  |dq|@104 per joint (rad): {[round(float(x), 4) for x in np.abs(q_err_arr).mean(axis=0)]}")
    print(f"  dq@104 signed mean (rad): {[round(float(x), 4) for x in q_err_arr.mean(axis=0)]}")

    print("\n=== SECTION 3.2: SVD Null-Space vs Force-Network Sensitivity at t_c+6 (N=16) ===")
    nf = np.mean([x["null_frac"] for x in svd_list])
    fp_n = np.mean([x["fp_null_norm"] for x in svd_list])
    fp_v = np.mean([x["fp_vis_norm"] for x in svd_list])
    t5 = np.mean([x["fp_null_top5_energy_frac"] for x in svd_list])
    t10 = np.mean([x["fp_null_top10_energy_frac"] for x in svd_list])
    print(f"  null_frac = {nf:.3f} | ||J_fp dz_null|| = {fp_n:.3f} vs ||J_fp dz_vis|| = {fp_v:.3f} (ratio = {fp_n/(fp_v+1e-8):.2f}x)")
    print(f"  J_fp null-space spectral energy: top-5 = {t5*100:.1f}%, top-10 = {t10*100:.1f}%")

    print("\n=== SECTION 3.3: z_p Inspection at t_c+6 (N=16) ===")
    print(
        f"  ||z_p_live||={np.mean([x['zp_live_norm'] for x in zp_list]):.3f}, "
        f"||z_p_gt||={np.mean([x['zp_gt_norm'] for x in zp_list]):.3f}, "
        f"||diff||={np.mean([x['zp_diff_norm'] for x in zp_list]):.3f}, "
        f"cos_sim={np.mean([x['zp_cos_sim'] for x in zp_list]):.3f}"
    )

    print("\n=== SECTION 1.2: Winning vs Oracle-Push MPPI Cost Breakdown (t=85..100, N=24 states) ===")
    for k in ["pos", "rot", "progress", "damping", "joint_accel", "jerk", "joint_limit", "total", "pred_ee_err_end_cm"]:
        wm = np.mean([x[k] for x in mppi_win_list])
        om = np.mean([x[k] for x in mppi_ora_list])
        print(f"  {k:18s} | win={wm:+8.3f} | oracle_push={om:+8.3f} | delta(ora-win)={om - wm:+8.3f}")

    out = {
        "sec1_1_spatial_joint": {
            "n": len(ee104_list),
            "ee104_mean_cm": float(np.mean(ee104_list)),
            "early_detour_mean_rad": float(np.mean(early_detour_list)),
            "dxyz_end_mean_cm": [float(x) for x in xyz_end_arr.mean(axis=0)],
            "dxyz_end_abs_mean_cm": [float(x) for x in np.abs(xyz_end_arr).mean(axis=0)],
            "dq_end_abs_mean_rad": [float(x) for x in np.abs(q_err_arr).mean(axis=0)],
            "dq_end_signed_mean_rad": [float(x) for x in q_err_arr.mean(axis=0)],
        },
        "sec3_2_svd": {
            "null_frac_mean": float(nf),
            "fp_null_norm_mean": float(fp_n),
            "fp_vis_norm_mean": float(fp_v),
            "fp_null_to_vis_ratio": float(fp_n / (fp_v + 1e-8)),
            "fp_null_top5_energy_frac": float(t5),
            "fp_null_top10_energy_frac": float(t10),
        },
        "sec3_3_zp": {
            "zp_live_norm_mean": float(np.mean([x["zp_live_norm"] for x in zp_list])),
            "zp_gt_norm_mean": float(np.mean([x["zp_gt_norm"] for x in zp_list])),
            "zp_diff_norm_mean": float(np.mean([x["zp_diff_norm"] for x in zp_list])),
            "zp_cos_sim_mean": float(np.mean([x["zp_cos_sim"] for x in zp_list])),
        },
        "sec1_2_mppi_cost": {
            k: {
                "win": float(np.mean([x[k] for x in mppi_win_list])),
                "oracle_push": float(np.mean([x[k] for x in mppi_ora_list])),
                "delta": float(np.mean([x[k] for x in mppi_ora_list]) - np.mean([x[k] for x in mppi_win_list])),
            }
            for k in ["pos", "rot", "progress", "damping", "joint_accel", "jerk", "joint_limit", "total", "pred_ee_err_end_cm"]
        },
    }
    out_path = OUT_DIR / "sec3_and_sec1_offline_audit.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
