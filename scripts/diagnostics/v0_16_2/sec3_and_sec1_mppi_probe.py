"""Section 3 (Latent z_q manifold, SVD null-space, z_p at t_c+6) + Section 1 Part 2 (MPPI cost breakdown at t=80..104).
Runs on Val [3200..3204] (N=5, seed 42) with UnityClosedLoopEnv for uniform_v1 (SPWM-v0.16.0).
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

from experiments.eval.benchmark_mppi_control import _apply_target_agnostic_visual_gate
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import ground_initial_state, step_grounded
from spwm.models.world_model import SPWM
from spwm.utils.reproducibility import set_seed

OUT_DIR = Path(__file__).resolve().parent
CKPT_V1 = ROOT / "results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt"


def _build_target_plan(
    t: int, t_contact: int, t_end: int, H: int,
    target_grasp_mat: torch.Tensor, all_target_mats: torch.Tensor,
) -> torch.Tensor:
    return torch.stack(
        [
            target_grasp_mat if (t + tau) <= t_contact else all_target_mats[min(t + tau, t_end)]
            for tau in range(1, H + 1)
        ],
        dim=0,
    )


def eval_mppi_cost_terms(
    controller: LatentMPPIController,
    model: SPWM,
    fk: DifferentiableForwardKinematics,
    z_curr: torch.Tensor,
    u_seq: torch.Tensor,  # (H, 6)
    u_prev: torch.Tensor, # (6,)
    target_pose_plan: torch.Tensor,  # (H, 4, 4)
    p_init: torch.Tensor, # (3,)
    q_init: torch.Tensor, # (6,)
    q_prev: torch.Tensor, # (6,)
) -> dict[str, float]:
    """Roll out u_seq in model and compute each MPPI cost term individually."""
    H = u_seq.shape[0]
    z = z_curr.clone()
    q_list = []
    for k in range(H):
        z = model.predictor(z, u_seq[k : k + 1]).predicted_latent
        q_list.append(model.physical_decoder(z)[0, :6])
    q_hat = torch.stack(q_list, dim=0).unsqueeze(0)  # (1, H, 6)
    mats = fk.forward_homogeneous(q_hat.view(H, 6)).view(1, H, 4, 4)
    ee_pos = mats[:, :, :3, 3]
    R_ee = mats[:, :, :3, :3]

    target_coords = target_pose_plan[:, :3, 3]
    target_rot = target_pose_plan[:, :3, :3]
    target_pos_b = target_coords.unsqueeze(0)
    target_rot_b = target_rot.unsqueeze(0)

    pos_err = torch.norm(ee_pos - target_pos_b, p=2, dim=-1)  # (1, H)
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

    # Joint limit barrier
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


def compute_svd_nullspace_analysis(
    model: SPWM, z_live: torch.Tensor, z_obs: torch.Tensor, z_gt: torch.Tensor, u_t: torch.Tensor,
) -> dict:
    """Compute D_q Jacobian SVD at z_q_live and force-network sensitivity to null-space vs visible Δz_q."""
    q_dim = model.latent_dim // 2
    z_q = z_live[:, :q_dim].detach().clone().requires_grad_(True)
    z_p = z_live[:, q_dim:].detach().clone()
    u = u_t.detach().clone()

    # 1. Position decoder Jacobian J_D: (6, 64)
    def dec_fn(zq_in: torch.Tensor) -> torch.Tensor:
        z_full = torch.cat([zq_in, z_p], dim=-1)
        return model.physical_decoder(z_full)[0, :6]

    J_D = torch.autograd.functional.jacobian(dec_fn, z_q).squeeze(1)  # (6, 64)
    U_D, S_D, Vh_D = torch.linalg.svd(J_D, full_matrices=True)
    V_vis = Vh_D[:6, :]   # (6, 64) row space of D_q
    V_null = Vh_D[6:, :]  # (58, 64) null space of D_q

    # 2. Force network Jacobian J_fp = d(z_p_next - z_p)/d(z_q): (64, 64)
    def fp_fn(zq_in: torch.Tensor) -> torch.Tensor:
        z_full = torch.cat([zq_in, z_p], dim=-1)
        z_next = model.predictor(z_full, u).predicted_latent
        return (z_next[0, q_dim:] - z_p[0])

    J_fp = torch.autograd.functional.jacobian(fp_fn, z_q).squeeze(1)  # (64, 64)

    # Project J_fp onto null space: J_fp_null = J_fp @ V_null^T -> (64, 58)
    J_fp_null = J_fp @ V_null.T
    S_fp_null = torch.linalg.svdvals(J_fp_null).detach().cpu().numpy()
    energy_top5 = float(np.sum(S_fp_null[:5] ** 2) / (np.sum(S_fp_null ** 2) + 1e-12))
    energy_top10 = float(np.sum(S_fp_null[:10] ** 2) / (np.sum(S_fp_null ** 2) + 1e-12))

    res = {
        "S_D_top6": [float(x) for x in S_D.detach().cpu().numpy()],
        "S_fp_null_top5": [float(x) for x in S_fp_null[:5]],
        "fp_null_top5_energy_frac": energy_top5,
        "fp_null_top10_energy_frac": energy_top10,
    }

    for tag, ref in [("vs_obs_live", z_obs[:, :q_dim]), ("vs_gt", z_gt[:, :q_dim])]:
        dz = (z_live[:, :q_dim] - ref).squeeze(0).detach()  # (64,)
        dz_vis = V_vis.T @ (V_vis @ dz)
        dz_null = dz - dz_vis
        fp_vis = J_fp @ dz_vis
        fp_null = J_fp @ dz_null
        res[tag] = {
            "dz_norm": float(dz.norm().item()),
            "dz_vis_norm": float(dz_vis.norm().item()),
            "dz_null_norm": float(dz_null.norm().item()),
            "null_frac": float((dz_null.norm() / (dz.norm() + 1e-8)).item()),
            "fp_vis_norm": float(fp_vis.norm().item()),
            "fp_null_norm": float(fp_null.norm().item()),
            "fp_null_to_vis_ratio": float((fp_null.norm() / (fp_vis.norm() + 1e-8)).item()),
        }
    return res


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    val_loader = loaders["val"]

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

    target_tids = {3200, 3201, 3202, 3203, 3204}
    env = UnityClosedLoopEnv(port=0, launch_unity=True, use_compute_shader=True)
    q_dim = model.latent_dim // 2

    all_ep_results = []
    try:
        for batch in val_loader:
            tid = int(batch["trajectory_id"][0].item())
            if tid not in target_tids:
                continue

            events = batch["events"].to(device)
            q_gt = batch["joint_positions"][0].to(device)
            v_gt = batch["joint_velocities"][0].to(device) if "joint_velocities" in batch else None
            actions = batch["actions"].to(device)
            phase_flags = batch["phase_flags"][0].to(device)
            p1_indices = (phase_flags == 1).nonzero()
            t_contact = int(p1_indices[0].item()) + 7
            t_start, t_end = 5, 104
            H = controller.horizon

            set_seed(int(cfg.project.seed) * 100000 + tid)
            _, _, z_gt_seq = ground_initial_state(model, events, t_start=t_end, actions=actions)
            z_curr, _, _ = ground_initial_state(model, events, t_start=t_start, actions=actions)

            all_target_mats = fk.forward_homogeneous(q_gt)
            target_grasp_mat = all_target_mats[t_contact].detach()

            obs0 = env.reset(trajectory_id=tid, start_step=t_start)
            curr_q_phys = torch.tensor(obs0.q_phys, device=device, dtype=torch.float32)
            prev_q_phys = curr_q_phys.clone()
            prev_u = actions[0, t_start - 1].clone()
            controller.reset()
            controller.prev_action = prev_u.clone()

            trace = []
            svd_res = None
            zp_inspect = None
            mppi_costs = []

            for t in range(t_start, t_end):
                target_pose_plan = _build_target_plan(t, t_contact, t_end, H, target_grasp_mat, all_target_mats)
                p_init = fk.forward_homogeneous(curr_q_phys.unsqueeze(0))[0, :3, 3]
                res = controller.plan(
                    z_curr=z_curr,
                    target_pose=target_pose_plan,
                    prev_action=prev_u,
                    p_init=p_init,
                    q_init=curr_q_phys,
                    q_prev=prev_q_phys,
                )
                u_exec = res.action
                u_seq_win = res.action_sequence  # (H, 6)

                # Section 1 Part 2: Winning vs Oracle MPPI cost breakdown at t = 80..103
                if t >= 80:
                    u_target_104 = torch.clamp(q_gt[t_end] / 3.14, -1.0, 1.0).unsqueeze(0).expand(H, 6)
                    u_seq_oracle = torch.clamp(u_seq_win + 0.15 * (u_target_104 - u_seq_win), -1.0, 1.0)
                    c_win = eval_mppi_cost_terms(controller, model, fk, z_curr, u_seq_win, prev_u, target_pose_plan, p_init, curr_q_phys, prev_q_phys)
                    c_ora = eval_mppi_cost_terms(controller, model, fk, z_curr, u_seq_oracle, prev_u, target_pose_plan, p_init, curr_q_phys, prev_q_phys)
                    mppi_costs.append({"t": t, "win": c_win, "oracle_push": c_ora})

                # Step predictor & Unity
                with torch.no_grad():
                    z_pred = model.predictor(z_curr, u_exec.unsqueeze(0)).predicted_latent
                    q_des = model.physical_decoder(z_pred)[0, :6]
                q_cmd = q_des + 4.0 * (q_des - curr_q_phys)
                u_applied_np = np.clip((q_cmd / 3.14).detach().cpu().numpy(), -1.0, 1.0).astype(np.float32)

                obs = env.step(action_u_t=u_applied_np, step_idx=t)
                next_q_phys = torch.tensor(obs.q_phys, device=device, dtype=torch.float32)
                next_v_phys = torch.tensor(obs.v_phys, device=device, dtype=torch.float32)
                ev_live = torch.tensor(obs.event_frame, device=device, dtype=torch.float32).unsqueeze(0)

                with torch.no_grad():
                    z_obs_live = model.encoder(ev_live)
                    z_next = _apply_target_agnostic_visual_gate(
                        z_pred=z_pred, z_obs=z_obs_live, w_max=0.10, r_trust=0.15
                    )

                t_next = t + 1
                z_gt_next = z_gt_seq[:, t_next]
                zq_live_vs_obs = float((z_next[:, :q_dim] - z_obs_live[:, :q_dim]).norm().item())
                zq_live_vs_gt = float((z_next[:, :q_dim] - z_gt_next[:, :q_dim]).norm().item())
                zq_obs_vs_gt = float((z_obs_live[:, :q_dim] - z_gt_next[:, :q_dim]).norm().item())
                q_phys_vs_gt = float((next_q_phys - q_gt[t_next]).norm().item())

                trace.append({
                    "t": t_next,
                    "dt_from_tc": t_next - t_contact,
                    "zq_live_vs_obs": zq_live_vs_obs,
                    "zq_live_vs_gt": zq_live_vs_gt,
                    "zq_obs_vs_gt": zq_obs_vs_gt,
                    "q_phys_vs_gt": q_phys_vs_gt,
                })

                # Section 3 Parts 2 & 3 at t_next == t_contact + 6
                if t_next == t_contact + 6:
                    svd_res = compute_svd_nullspace_analysis(model, z_next, z_obs_live, z_gt_next, u_exec.unsqueeze(0))
                    zp_l = z_next[0, q_dim:].detach()
                    zp_g = z_gt_next[0, q_dim:].detach()
                    dec_l = model.physical_decoder(z_next)[0].detach()
                    dec_g = model.physical_decoder(z_gt_next)[0].detach()
                    zp_inspect = {
                        "zp_live_norm": float(zp_l.norm().item()),
                        "zp_gt_norm": float(zp_g.norm().item()),
                        "zp_diff_norm": float((zp_l - zp_g).norm().item()),
                        "zp_cos_sim": float(torch.nn.functional.cosine_similarity(zp_l.unsqueeze(0), zp_g.unsqueeze(0)).item()),
                        "v_pred_live_norm": float(dec_l[6:12].norm().item()) if dec_l.numel() >= 12 else None,
                        "v_pred_gt_norm": float(dec_g[6:12].norm().item()) if dec_g.numel() >= 12 else None,
                        "v_phys_norm": float(next_v_phys.norm().item()),
                    }

                prev_q_phys = curr_q_phys
                curr_q_phys = next_q_phys
                prev_u = u_exec
                controller.prev_action = u_exec.clone()
                z_curr = z_next

            ee_end = fk.forward_homogeneous(curr_q_phys.unsqueeze(0))[0, :3, 3]
            ee_tgt = all_target_mats[t_end, :3, 3]
            ee_err_104 = float((ee_end - ee_tgt).norm().item() * 100.0)
            print(f"Traj {tid} (t_c={t_contact}) | EE@104={ee_err_104:.2f} cm | SVD null_frac(obs)={svd_res['vs_obs_live']['null_frac']:.3f}, fp_null/vis={svd_res['vs_obs_live']['fp_null_to_vis_ratio']:.2f}x")

            all_ep_results.append({
                "trajectory_id": tid,
                "t_contact": t_contact,
                "ee_err_104_cm": ee_err_104,
                "trace": trace,
                "svd_at_tc_plus_6": svd_res,
                "zp_at_tc_plus_6": zp_inspect,
                "mppi_costs_t80_103": mppi_costs,
            })
            if len(all_ep_results) == len(target_tids):
                break
    finally:
        env.close()

    # Aggregate & print summary
    print("\n=== SECTION 3.1: ||z_q_live - z_q_obs_live|| vs ||z_q_live - z_q_gt|| ===")
    for label, cond in [
        ("t=6..15 (early)", lambda r: 6 <= r["t"] <= 15),
        ("t_c-2..t_c+2 (contact)", lambda r: -2 <= r["dt_from_tc"] <= 2),
        ("t_c+6..104 (post-contact)", lambda r: r["dt_from_tc"] >= 6),
    ]:
        obs_vals = [r["zq_live_vs_obs"] for ep in all_ep_results for r in ep["trace"] if cond(r)]
        gt_vals = [r["zq_live_vs_gt"] for ep in all_ep_results for r in ep["trace"] if cond(r)]
        print(f"  {label:26s} | live-obs={np.mean(obs_vals):.3f} | live-gt={np.mean(gt_vals):.3f}")

    print("\n=== SECTION 3.2: SVD Null-Space vs Force-Network Sensitivity at t_c+6 ===")
    nf_obs = np.mean([ep["svd_at_tc_plus_6"]["vs_obs_live"]["null_frac"] for ep in all_ep_results])
    fp_null_obs = np.mean([ep["svd_at_tc_plus_6"]["vs_obs_live"]["fp_null_norm"] for ep in all_ep_results])
    fp_vis_obs = np.mean([ep["svd_at_tc_plus_6"]["vs_obs_live"]["fp_vis_norm"] for ep in all_ep_results])
    top5_e = np.mean([ep["svd_at_tc_plus_6"]["fp_null_top5_energy_frac"] for ep in all_ep_results])
    top10_e = np.mean([ep["svd_at_tc_plus_6"]["fp_null_top10_energy_frac"] for ep in all_ep_results])
    print(f"  vs_obs_live: null_frac={nf_obs:.3f} | ||J_fp dz_null||={fp_null_obs:.3f} vs ||J_fp dz_vis||={fp_vis_obs:.3f} ({fp_null_obs/fp_vis_obs:.2f}x)")
    print(f"  J_fp null-space spectral concentration: top-5={top5_e*100:.1f}%, top-10={top10_e*100:.1f}%")

    print("\n=== SECTION 3.3: z_p Inspection at t_c+6 ===")
    zp_l = np.mean([ep["zp_at_tc_plus_6"]["zp_live_norm"] for ep in all_ep_results])
    zp_g = np.mean([ep["zp_at_tc_plus_6"]["zp_gt_norm"] for ep in all_ep_results])
    zp_d = np.mean([ep["zp_at_tc_plus_6"]["zp_diff_norm"] for ep in all_ep_results])
    zp_c = np.mean([ep["zp_at_tc_plus_6"]["zp_cos_sim"] for ep in all_ep_results])
    print(f"  ||z_p_live||={zp_l:.3f}, ||z_p_gt||={zp_g:.3f}, ||diff||={zp_d:.3f}, cos_sim={zp_c:.3f}")

    print("\n=== SECTION 1.2: Winning vs Oracle-Push MPPI Cost Breakdown (t=80..103) ===")
    terms = ["pos", "rot", "progress", "damping", "joint_accel", "jerk", "joint_limit", "total", "pred_ee_err_end_cm"]
    for k in terms:
        w_m = np.mean([c["win"][k] for ep in all_ep_results for c in ep["mppi_costs_t80_103"]])
        o_m = np.mean([c["oracle_push"][k] for ep in all_ep_results for c in ep["mppi_costs_t80_103"]])
        print(f"  {k:18s} | win={w_m:+8.3f} | oracle_push={o_m:+8.3f} | delta(ora-win)={o_m - w_m:+8.3f}")

    out_path = OUT_DIR / "sec3_and_sec1_mppi_probe.json"
    with open(out_path, "w") as f:
        json.dump(all_ep_results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
