#!/usr/bin/env python3
"""
Task A.2: Full-Horizon 100-Step ([5, 104], 5.0 s) Articulated Visual-Gating Diagnostic
on locked 3-seed SPWM (Uniform SA) checkpoints across Nominal and Payload Extrap. (4.80 kg).

Modes:
  - open_loop    (w_t = 0.0)
  - trust_region (w_max = 0.10, tau = 0.15 rad)
  - ungated      (w_t = 1.0)

Resume-safe: skips any per-seed JSON already present in output dir.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import binomtest, wilcoxon
import torch

from experiments.eval.benchmark_mppi_control import (
    load_trajectory_metadata,
    run_episode,
    summarize_handover_telemetry,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController, resolve_effective_vel_threshold
from spwm.models.kinematics import DifferentiableForwardKinematics, compute_rot_error
from spwm.models.rollout import get_speckle_stats, reset_speckle_stats, set_speckle_filter_enabled
from spwm.models.world_model import SPWM
from spwm.utils.reproducibility import set_seed

SEEDS = (42, 101, 2024)
CKPTS = {
    42: Path("results/v0.16.2_parity/spwm_seed42/checkpoint_phase_4.pt"),
    101: Path("results/v0.16.2_parity/spwm_seed101/checkpoint_phase_4.pt"),
    2024: Path("results/v0.16.2_parity/spwm_seed2024/checkpoint_phase_4.pt"),
}
MODES = ("open_loop", "trust_region", "ungated")
REGIMES = (
    ("nominal", None),
    ("payload_480kg", 4.80),
)


def _exact_mcnemar(a_succ: np.ndarray, b_succ: np.ndarray) -> Dict[str, Any]:
    n11 = int(np.sum((a_succ == 1) & (b_succ == 1)))
    n10 = int(np.sum((a_succ == 1) & (b_succ == 0)))
    n01 = int(np.sum((a_succ == 0) & (b_succ == 1)))
    n00 = int(np.sum((a_succ == 0) & (b_succ == 0)))
    disc = n10 + n01
    p_val = 1.0 if disc == 0 else float(binomtest(min(n10, n01), n=disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_total": int(a_succ.size),
        "a_success_pct": float(np.mean(a_succ) * 100.0),
        "b_success_pct": float(np.mean(b_succ) * 100.0),
        "delta_pp": float((np.mean(a_succ) - np.mean(b_succ)) * 100.0),
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "p_mcnemar": p_val,
    }


def _paired_wilcoxon_boot(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    diff = a_vals - b_vals
    p_val = (
        1.0
        if int(np.sum(np.abs(diff) > 1e-12)) == 0
        else float(wilcoxon(a_vals, b_vals, alternative="two-sided", zero_method="wilcox").pvalue)
    )
    n = diff.size
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "a_mean": float(np.mean(a_vals)),
        "b_mean": float(np.mean(b_vals)),
        "diff_mean": float(np.mean(diff)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_wilcoxon": p_val,
    }


def _aggregate_condition(per_seed_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    all_eps: List[Dict[str, Any]] = []
    seed_succ = []
    for doc in per_seed_docs:
        eps = doc["episodes"]
        all_eps.extend(eps)
        seed_succ.append(float(np.mean([1.0 if e["grasp_success"] else 0.0 for e in eps]) * 100.0))

    n = len(all_eps)
    n_fail = sum(1 for e in all_eps if not e["grasp_success"])
    fail_pos = sum(1 for e in all_eps if not e["crit_pos_ok"])
    fail_rot = sum(1 for e in all_eps if not e["crit_rot_ok"])
    fail_vel = sum(1 for e in all_eps if not e["crit_vel_ok"])
    fail_latch = sum(1 for e in all_eps if not e["crit_latch_ok"])
    fail_rot_only = sum(
        1
        for e in all_eps
        if (not e["crit_rot_ok"]) and e["crit_pos_ok"] and e["crit_vel_ok"] and e["crit_latch_ok"]
    )
    fail_pos_only = sum(
        1
        for e in all_eps
        if (not e["crit_pos_ok"]) and e["crit_rot_ok"] and e["crit_vel_ok"] and e["crit_latch_ok"]
    )

    all_w = [w for e in all_eps for w in e.get("handover_weights_phi1", [])]
    nz_w = [w for w in all_w if w > 0.0]

    return {
        "n_episodes": n,
        "per_seed_success_pct": seed_succ,
        "success_104_mean_pct": float(np.mean(seed_succ)),
        "success_104_std_pct": float(np.std(seed_succ, ddof=1)) if len(seed_succ) > 1 else 0.0,
        "latch_tc_pct": float(np.mean([1.0 if e["payload_attached"] else 0.0 for e in all_eps]) * 100.0),
        "ee_err_tc10_cm": float(np.mean([e["ee_err_tc10_cm"] for e in all_eps])),
        "ee_err_104_cm": float(np.mean([e["ee_err_104_cm"] for e in all_eps])),
        "mean_post_ee_err_cm": float(np.mean([e["mean_post_ee_err_cm"] for e in all_eps])),
        "rot_tc10_rad": float(np.mean([e["rot_tc10_rad"] for e in all_eps])),
        "final_rot_104_rad": float(np.mean([e["final_rot_104_rad"] for e in all_eps])),
        "mean_post_rot_rad": float(np.mean([e["mean_post_rot_rad"] for e in all_eps])),
        "failure_breakdown_104": {
            "total_failures": n_fail,
            "fail_pos_ge_3cm": fail_pos,
            "fail_rot_ge_005rad": fail_rot,
            "fail_rot_only": fail_rot_only,
            "fail_pos_only": fail_pos_only,
            "fail_no_latch": fail_latch,
            "fail_vel_ge_thresh": fail_vel,
        },
        "handover_phi1_telemetry": {
            "total_phi1_steps": len(all_w),
            "triggered_phi1_steps": len(nz_w),
            "phi1_steps_w_gt_0_pct": float(100.0 * len(nz_w) / max(1, len(all_w))),
            "mean_nonzero_w": float(np.mean(nz_w)) if nz_w else 0.0,
        },
    }


def _compare_modes(a_docs: List[Dict[str, Any]], b_docs: List[Dict[str, Any]], rng: np.random.Generator) -> Dict[str, Any]:
    a_eps = [e for d in a_docs for e in d["episodes"]]
    b_eps = [e for d in b_docs for e in d["episodes"]]
    assert len(a_eps) == len(b_eps) == 300
    a_succ = np.array([1 if e["grasp_success"] else 0 for e in a_eps], dtype=np.int64)
    b_succ = np.array([1 if e["grasp_success"] else 0 for e in b_eps], dtype=np.int64)
    return {
        "mcnemar_success_104": _exact_mcnemar(a_succ, b_succ),
        "wilcoxon_ee_104_cm": _paired_wilcoxon_boot(
            np.array([e["ee_err_104_cm"] for e in a_eps], dtype=np.float64),
            np.array([e["ee_err_104_cm"] for e in b_eps], dtype=np.float64),
            rng,
        ),
        "wilcoxon_mean_post_ee_cm": _paired_wilcoxon_boot(
            np.array([e["mean_post_ee_err_cm"] for e in a_eps], dtype=np.float64),
            np.array([e["mean_post_ee_err_cm"] for e in b_eps], dtype=np.float64),
            rng,
        ),
        "wilcoxon_final_rot_104_rad": _paired_wilcoxon_boot(
            np.array([e["final_rot_104_rad"] for e in a_eps], dtype=np.float64),
            np.array([e["final_rot_104_rad"] for e in b_eps], dtype=np.float64),
            rng,
        ),
        "wilcoxon_mean_post_rot_rad": _paired_wilcoxon_boot(
            np.array([e["mean_post_rot_rad"] for e in a_eps], dtype=np.float64),
            np.array([e["mean_post_rot_rad"] for e in b_eps], dtype=np.float64),
            rng,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task A.2: 100-Step Full-Horizon Articulated Visual-Gating Diagnostic")
    parser.add_argument("--unity-port", type=int, default=5555)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="results/unity_pil/diag_long_horizon_100step")
    parser.add_argument("--num-episodes", type=int, default=100)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cfg = ExperimentConfig.load("configs/train_m1.yaml")
    loaders = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    test_batches = []
    for idx, batch in enumerate(loaders["test"]):
        if idx >= args.num_episodes:
            break
        test_batches.append(batch)

    dataset_dir = Path(cfg.data.dataset_dir) if cfg.data.dataset_dir is not None else Path("sim/ExportedTrajectories")
    fk = DifferentiableForwardKinematics().to(device)
    set_speckle_filter_enabled(True)

    # Check if all runs already exist before connecting to Unity
    missing = []
    for regime_name, _ in REGIMES:
        for mode in MODES:
            for seed in SEEDS:
                p = out_dir / f"spwm_sa_{regime_name}_{mode}_seed{seed}.json"
                if not p.is_file():
                    missing.append((regime_name, mode, seed))

    unity_env: Optional[UnityClosedLoopEnv] = None
    if missing:
        unity_env = UnityClosedLoopEnv(
            port=args.unity_port,
            launch_unity=False,
            use_compute_shader=True,
        )
        # 1 warmup reset to initialize Metal GPU compute shader buffers
        _ = unity_env.reset(trajectory_id=int(test_batches[0]["trajectory_ids"][0].item()), warmup_steps=5, return_warmup_events=True)

    loaded_models: Dict[int, SPWM] = {}
    t0_all = time.perf_counter()

    try:
        for regime_name, payload_override in REGIMES:
            for mode in MODES:
                for seed in SEEDS:
                    out_path = out_dir / f"spwm_sa_{regime_name}_{mode}_seed{seed}.json"
                    if out_path.is_file():
                        print(f"[SKIP] {out_path.name}", flush=True)
                        continue

                    if seed not in loaded_models:
                        ckpt = torch.load(CKPTS[seed], map_location=device, weights_only=False)
                        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
                        m = SPWM.from_config(cfg).to(device)
                        m.load_state_dict(state, strict=True)
                        m.eval()
                        loaded_models[seed] = m
                    model = loaded_models[seed]

                    controller = LatentMPPIController(
                        predictor=model.m1,
                        physical_decoder=model.physical_decoder,
                        config=cfg.mppi,
                        forward_kinematics=fk,
                        device=device,
                    )

                    reset_speckle_stats()
                    ep_records: List[Dict[str, Any]] = []
                    t0 = time.perf_counter()

                    for idx, batch in enumerate(test_batches):
                        traj_id = int(batch["trajectory_ids"][0].item())
                        mass, shape = load_trajectory_metadata(dataset_dir, traj_id)
                        ep_seed = int(seed) * 100000 + int(traj_id)
                        set_seed(ep_seed)

                        q_gt = batch["joint_positions"][0].to(device)
                        p_gt = batch["joint_velocities"][0].to(device)
                        phase_flags = batch["phase_flags"][0].to(device)
                        events = batch["events"].to(device)
                        actions = batch["actions"].to(device) if "actions" in batch else None

                        sink: Dict[str, Any] = {}
                        ep_res = run_episode(
                            model=model,
                            controller=controller,
                            fk=fk,
                            events=events,
                            q_gt=q_gt,
                            phase_flags=phase_flags,
                            traj_id=traj_id,
                            payload_mass=mass,
                            payload_shape=shape,
                            device=device,
                            actions=actions,
                            p_gt=p_gt,
                            use_handover=(mode != "open_loop"),
                            use_lookahead=True,
                            physics_in_loop=False,
                            baseline_handover_mode=mode,
                            gate_w_max=0.10,
                            gate_trust_radius_rad=0.15,
                            unity_env=unity_env,
                            payload_mass_override=payload_override,
                            episode_seed=ep_seed,
                            trajectory_sink=sink,
                            t_start_override=5,
                            t_end_override=104,
                        )

                        t_start = int(sink["t_start"])
                        t_c = int(sink["t_contact"])
                        t_end = int(sink["t_end"])
                        assert t_start == 5 and t_end == 104, f"Unexpected window [{t_start}, {t_end}]"

                        step_errs = sink["step_errors_cm"]
                        q_hist = sink["q_phys_history"]
                        all_target_mats = fk.forward_homogeneous(q_gt).detach()

                        idx_tc = t_c - t_start
                        idx_tc10 = min(t_c + 10, t_end) - t_start
                        idx_end = t_end - t_start

                        ee_err_tc10 = float(step_errs[idx_tc10])
                        ee_err_104 = float(step_errs[idx_end])
                        mean_post_ee = float(np.mean(step_errs[idx_tc : idx_end + 1]))

                        post_rots = []
                        for s_idx in range(idx_tc, idx_end + 1):
                            t_abs = t_start + s_idx
                            q_t = torch.from_numpy(q_hist[s_idx]).to(device)
                            post_rots.append(float(compute_rot_error(fk, q_t, all_target_mats[t_abs])))
                        rot_tc10 = float(post_rots[idx_tc10 - idx_tc])
                        final_rot_104 = float(ep_res.final_rot_error_rad)
                        mean_post_rot = float(np.mean(post_rots))

                        # Exact 4-criterion verification at t=104
                        crit_pos_ok = bool(all(e < 3.0 for e in step_errs[-3:]))
                        gt_final_vel = float(torch.norm(p_gt[t_end]).item())
                        vel_thresh = resolve_effective_vel_threshold(1.5, gt_final_vel)
                        crit_vel_ok = bool(ep_res.terminal_angular_velocity < vel_thresh)
                        crit_rot_ok = bool(final_rot_104 < 0.05)
                        crit_latch_ok = bool(ep_res.payload_attached)
                        assert bool(crit_pos_ok and crit_vel_ok and crit_rot_ok and crit_latch_ok) == bool(ep_res.grasp_success)

                        rec = asdict(ep_res)
                        rec.update(
                            {
                                "t_start": t_start,
                                "t_contact": t_c,
                                "t_end": t_end,
                                "ee_err_tc10_cm": ee_err_tc10,
                                "ee_err_104_cm": ee_err_104,
                                "mean_post_ee_err_cm": mean_post_ee,
                                "rot_tc10_rad": rot_tc10,
                                "final_rot_104_rad": final_rot_104,
                                "mean_post_rot_rad": mean_post_rot,
                                "crit_pos_ok": crit_pos_ok,
                                "crit_vel_ok": crit_vel_ok,
                                "crit_rot_ok": crit_rot_ok,
                                "crit_latch_ok": crit_latch_ok,
                                "effective_vel_threshold": float(vel_thresh),
                            }
                        )
                        ep_records.append(rec)

                    elapsed = time.perf_counter() - t0
                    succ_pct = float(np.mean([1.0 if r["grasp_success"] else 0.0 for r in ep_records]) * 100.0)
                    doc = {
                        "regime": regime_name,
                        "payload_mass_override": payload_override,
                        "mode": mode,
                        "seed": seed,
                        "checkpoint": str(CKPTS[seed]),
                        "window": [5, 104],
                        "elapsed_s": elapsed,
                        "speckle_stats": get_speckle_stats(),
                        "episodes": ep_records,
                    }
                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump(doc, f, indent=2)
                    print(
                        f"[DONE] {out_path.name} | Succ@104={succ_pct:.1f}% | "
                        f"EE@104={np.mean([r['ee_err_104_cm'] for r in ep_records]):.2f}cm | "
                        f"Rot@104={np.mean([r['final_rot_104_rad'] for r in ep_records]):.4f}rad | "
                        f"{elapsed:.1f}s",
                        flush=True,
                    )
    finally:
        if unity_env is not None:
            unity_env.close()

    # Aggregate & compute paired tests
    rng = np.random.default_rng(2026)
    summary: Dict[str, Any] = {
        "protocol": {
            "window": [5, 104],
            "n_steps": 100,
            "duration_s": 5.0,
            "seeds": list(SEEDS),
            "n_per_condition": 300,
            "universal_coincidence_filter": True,
            "trust_region_params": {"w_max": 0.10, "tau_rad": 0.15},
            "phase_flags_active_window": "[t_c - 7, t_c + 6] (14 steps)",
        },
        "regimes": {},
    }

    for regime_name, _ in REGIMES:
        docs_by_mode: Dict[str, List[Dict[str, Any]]] = {}
        regime_out: Dict[str, Any] = {"modes": {}, "paired_tests": {}}
        for mode in MODES:
            docs = []
            for seed in SEEDS:
                with open(out_dir / f"spwm_sa_{regime_name}_{mode}_seed{seed}.json", "r", encoding="utf-8") as f:
                    docs.append(json.load(f))
            docs_by_mode[mode] = docs
            regime_out["modes"][mode] = _aggregate_condition(docs)
        regime_out["paired_tests"]["tr_vs_ol"] = _compare_modes(docs_by_mode["trust_region"], docs_by_mode["open_loop"], rng)
        regime_out["paired_tests"]["tr_vs_ungated"] = _compare_modes(docs_by_mode["trust_region"], docs_by_mode["ungated"], rng)
        summary["regimes"][regime_name] = regime_out

    summary_path = out_dir / "task_a_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Task A summary to {summary_path} (total {time.perf_counter() - t0_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
