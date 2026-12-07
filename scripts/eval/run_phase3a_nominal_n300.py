#!/usr/bin/env python3
"""
Phase 3A: Universal Coincidence Filter + Pure Stage-2 (SA) Uniform CW->SA +
Full Nominal Test [3600, 3699] (N=300 pooled) Baselines & Classical Oracle Verification.

Locked specifications:
  - Universal coincidence filter active for ALL models; reports exact activation rate (%).
  - Pure Stage-2 (SA) EMA checkpoint (checkpoint_phase_4.pt) locked for all 3 seeds of
    SPWM and ANN-Rate (zero cross-stage rollback, zero Unity PIL Val screening).
  - Offline-Val selected checkpoints for Deep GRU (model.pt) and Cont. RSSM (model_pre_dagger_60ep.pt).
  - Classical Oracle (Priv. Jac-IK + PD) tuned strictly on Val [3200, 3249] (N=50) over
    stiffness_mult_scale in {1.0, 1.5, 2.0, 3.0} x damping_mult_scale in {0.5, 1.0, 1.5}.
  - Guardrail 2 deterministic per-episode seeding: model_seed * 100000 + traj_id.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import chronicle
import numpy as np
from scipy.stats import binomtest, wilcoxon
import torch

from experiments.eval.benchmark_classical_and_bc import ReactiveBCPolicy, eval_pil_baseline
from experiments.eval.benchmark_mppi_control import (
    _BaselineModelWrapper,
    _DeepGRUDecoderAdapter,
    _DeepGRUPredictorAdapter,
    _RSSMDecoderAdapter,
    _RSSMPredictorAdapter,
    load_trajectory_metadata,
    run_episode,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.evaluation.mppi_scorer import resolve_effective_vel_threshold
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.baselines import ContinuousRSSM, DeepGRUPredictor
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import get_speckle_stats, reset_speckle_stats
from spwm.models.world_model import SPWM


SEEDS = (42, 101, 2024)

# Offline-Val selected checkpoints (zero Unity PIL screening)
CKPTS = {
    "spwm_sa": {
        42: Path("results/v0.16.2_parity/spwm_seed42/checkpoint_phase_4.pt"),
        101: Path("results/v0.16.2_parity/spwm_seed101/checkpoint_phase_4.pt"),
        2024: Path("results/v0.16.2_parity/spwm_seed2024/checkpoint_phase_4.pt"),
    },
    "ann_rate_sa": {
        42: Path("results/v0.16.2_parity/ann_rate_seed42/checkpoint_phase_4.pt"),
        101: Path("results/v0.16.2_parity/ann_rate_seed101/checkpoint_phase_4.pt"),
        2024: Path("results/v0.16.2_parity/ann_rate_seed2024/checkpoint_phase_4.pt"),
    },
    "ann_rate_pre": {
        42: Path("results/cw_sa_uniform/provenance/ann_rate_seed42_phase1_handoff.pt"),
        101: Path("results/cw_sa_uniform/provenance/ann_rate_seed101_phase1_handoff.pt"),
        2024: Path("results/cw_sa_uniform/provenance/ann_rate_seed2024_phase1_handoff.pt"),
    },
    "deep_gru": {
        42: Path("results/baselines/seed_42/deep_gru/model.pt"),
        101: Path("results/baselines/seed_101/deep_gru/model.pt"),
        2024: Path("results/baselines/seed_2024/deep_gru/model.pt"),
    },
    "rssm": {
        42: Path("results/baselines/seed_42/continuous_rssm/model_pre_dagger_60ep.pt"),
        101: Path("results/baselines/seed_101/continuous_rssm/model_pre_dagger_60ep.pt"),
        2024: Path("results/baselines/seed_2024/continuous_rssm/model_pre_dagger_60ep.pt"),
    },
}

# Phase 2 SA JSONs already evaluated on Test [3600, 3699] with identical Guardrail 2 seeding
PHASE2_SA_REUSE = {
    ("spwm_sa", "open_loop", 101): Path("results/unity_pil/phase2_uniform_cw_sa/spwm_open_loop_seed101.json"),
    ("spwm_sa", "trust_region", 101): Path("results/unity_pil/phase2_uniform_cw_sa/spwm_trust_region_seed101.json"),
    ("ann_rate_sa", "open_loop", 42): Path("results/unity_pil/phase2_uniform_cw_sa/ann_rate_open_loop_seed42.json"),
    ("ann_rate_sa", "trust_region", 42): Path("results/unity_pil/phase2_uniform_cw_sa/ann_rate_trust_region_seed42.json"),
    ("ann_rate_sa", "open_loop", 101): Path("results/unity_pil/phase2_uniform_cw_sa/ann_rate_open_loop_seed101.json"),
    ("ann_rate_sa", "trust_region", 101): Path("results/unity_pil/phase2_uniform_cw_sa/ann_rate_trust_region_seed101.json"),
}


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
        "n11": n11, "n10": n10, "n01": n01, "n00": n00,
        "p_mcnemar": p_val,
    }


def _paired_wilcoxon_boot(a_vals: np.ndarray, b_vals: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> Dict[str, Any]:
    diff = a_vals - b_vals
    p_val = 1.0 if int(np.sum(np.abs(diff) > 1e-12)) == 0 else float(wilcoxon(a_vals, b_vals, alternative="two-sided", zero_method="wilcox").pvalue)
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


def _compare_paired(a_eps: List[Dict[str, Any]], b_eps: List[Dict[str, Any]], rng: np.random.Generator) -> Dict[str, Any]:
    a_succ = np.array([1 if e["grasp_success"] else 0 for e in a_eps], dtype=np.int64)
    b_succ = np.array([1 if e["grasp_success"] else 0 for e in b_eps], dtype=np.int64)
    a_min = np.array([float(e["min_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_min = np.array([float(e["min_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_term = np.array([float(e["terminal_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_term = np.array([float(e["terminal_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    return {
        "mcnemar": _exact_mcnemar(a_succ, b_succ),
        "min_err_cm": _paired_wilcoxon_boot(a_min, b_min, rng),
        "term_err_cm": _paired_wilcoxon_boot(a_term, b_term, rng),
    }


def _summarize_eps(eps: List[Dict[str, Any]]) -> Dict[str, float]:
    return {
        "success_pct": float(np.mean([100.0 if e["grasp_success"] else 0.0 for e in eps])),
        "latch_pct": float(np.mean([100.0 if e["payload_attached"] else 0.0 for e in eps])),
        "min_err_cm": float(np.mean([float(e["min_placement_error_cm"]) for e in eps])),
        "term_err_cm": float(np.mean([float(e["terminal_placement_error_cm"]) for e in eps])),
        "rot_rad": float(np.mean([float(e.get("final_rot_error_rad", e.get("final_rot_err", e.get("grasp_rot_error_rad", 0.0)))) for e in eps])),
        "ddq": float(np.mean([float(e["mean_joint_accel_rad_s2"]) for e in eps])),
        "flips": float(np.mean([float(e["direction_flips"]) for e in eps])),
        "latency_ms": float(np.mean([float(e["mean_latency_ms"]) for e in eps])),
    }


def _load_model(arch_key: str, ckpt_path: Path, cfg: ExperimentConfig, fk: DifferentiableForwardKinematics, device: torch.device) -> Tuple[Any, LatentMPPIController]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

    if arch_key == "spwm_sa":
        m = SPWM.from_config(cfg).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        return m, LatentMPPIController(m.m1, m.physical_decoder, cfg.mppi, fk, device=device)
    if arch_key in ("ann_rate_sa", "ann_rate_pre"):
        raw = ANNWorldModel.from_config(cfg).to(device)
        raw.load_state_dict(sd, strict=True)
        raw.eval()
        w = _BaselineModelWrapper(raw, "ann_rate", raw.m1, raw.physical_decoder)
        return w, LatentMPPIController(raw.m1, raw.physical_decoder, cfg.mppi, fk, device=device)
    if arch_key == "deep_gru":
        raw = DeepGRUPredictor(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            hidden_dim=164,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).to(device)
        raw.load_state_dict(sd, strict=True)
        raw.eval()
        mp, md = _DeepGRUPredictorAdapter(raw).to(device), _DeepGRUDecoderAdapter(raw).to(device)
        w = _BaselineModelWrapper(raw, "deep_gru", mp, md)
        return w, LatentMPPIController(mp, md, cfg.mppi, fk, device=device)
    if arch_key == "rssm":
        raw = ContinuousRSSM(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            deterministic_dim=256,
            stochastic_dim=32,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).to(device)
        raw.load_state_dict(sd, strict=True)
        raw.eval()
        mp, md = _RSSMPredictorAdapter(raw).to(device), _RSSMDecoderAdapter(raw).to(device)
        w = _BaselineModelWrapper(raw, "rssm", mp, md)
        return w, LatentMPPIController(mp, md, cfg.mppi, fk, device=device)
    raise ValueError(f"Unknown arch_key: {arch_key}")


def _compute_failure_breakdown(eps: List[Dict[str, Any]], test_ds: EventWorldDataset) -> Dict[str, int]:
    gt_vel_by_tid: Dict[int, float] = {}
    for i in range(len(test_ds)):
        item = test_ds[i]
        tid = int(item["trajectory_id"])
        pf = item["phase_flags"]
        t_c = int((pf == 1).nonzero()[0].item()) + 7
        t_end = min(t_c + 10, len(pf) - 1)
        gt_vel_by_tid[tid] = float(torch.norm(item["joint_velocities"][t_end]).item())

    counts = {
        "total": len(eps),
        "passed": 0,
        "failed": 0,
        "no_latch": 0,
        "pos_ge_3cm": 0,
        "final_rot_ge_005rad": 0,
        "vel_fail": 0,
        "so3_only": 0,
    }
    for e in eps:
        if e["grasp_success"]:
            counts["passed"] += 1
            continue
        counts["failed"] += 1
        no_latch = not bool(e["payload_attached"])
        win = e["step_errors_cm"][-3:] if len(e["step_errors_cm"]) >= 3 else e["step_errors_cm"]
        pos_fail = any(float(x) >= 3.0 for x in win)
        rot_fail = float(e["final_rot_error_rad"]) >= 0.05
        eff_thr = resolve_effective_vel_threshold(1.5, gt_vel_by_tid[int(e["trajectory_id"])])
        vel_fail = float(e["terminal_angular_velocity"]) >= eff_thr
        if no_latch:
            counts["no_latch"] += 1
        if pos_fail:
            counts["pos_ge_3cm"] += 1
        if rot_fail:
            counts["final_rot_ge_005rad"] += 1
        if vel_fail:
            counts["vel_fail"] += 1
        if rot_fail and (not no_latch) and (not pos_fail) and (not vel_fail):
            counts["so3_only"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3A: Universal Filter + Pure SA + Full Nominal Test [3600,3699]")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=5555)
    parser.add_argument("--out-dir", type=str, default="results/unity_pil/phase3a_nominal_n300")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path("sim/ExportedTrajectories")
    cfg = ExperimentConfig.load("configs/train_m1.yaml")
    fk = DifferentiableForwardKinematics().to(device)

    val50_ds = EventWorldDataset(list(range(3200, 3250)), dataset_dir=dataset_dir, cache_data=True)
    test_ids = list(range(3600, 3700))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    test_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}

    eval_spec = [
        ("spwm_sa", ("open_loop", "ungated", "trust_region")),
        ("ann_rate_sa", ("open_loop", "ungated", "trust_region")),
        ("ann_rate_pre", ("open_loop", "trust_region")),
        ("deep_gru", ("open_loop", "ungated", "trust_region")),
        ("rssm", ("open_loop", "ungated", "trust_region")),
    ]

    all_eps: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] = {
        k: {m: {} for m in modes} for k, modes in eval_spec
    }
    pd_val_grid: List[Dict[str, Any]] = []
    pd_test_res: Dict[str, Any] = {}
    bc_test_res: Dict[str, Any] = {}

    reset_speckle_stats()

    with UnityClosedLoopEnv(port=args.unity_port, launch_unity=(args.unity_port == 0), use_compute_shader=True) as unity_env:
        unity_env.reset(3600, warmup_steps=35, return_warmup_events=False)

        # 1. Tune Priv. Jac-IK + PD strictly on Val [3200, 3249] (N=50)
        chronicle.log_info("=== Part A: Tuning Priv. Jac-IK + PD on Val [3200, 3249] (N=50) ===")
        for ks in (1.0, 1.5, 2.0, 3.0):
            for kd in (0.5, 1.0, 1.5):
                res = eval_pil_baseline(
                    mode="fixed_pd", fk=fk, test_ds=val50_ds, dataset_dir=dataset_dir,
                    device=device, num_episodes=50, unity_env=unity_env,
                    stiffness_mult_scale=ks, damping_mult_scale=kd,
                )
                row = {
                    "stiffness_mult_scale": ks,
                    "damping_mult_scale": kd,
                    "val_success_pct": float(res["grasp_success_rate_pct"]),
                    "val_term_err_cm": float(res["terminal_error_cm"]),
                    "val_min_err_cm": float(res["terminal_placement_accuracy_cm"]),
                }
                pd_val_grid.append(row)
                chronicle.log_info(
                    f"  [PD Val50] ks={ks:.1f}, kd={kd:.1f} -> Succ={row['val_success_pct']:5.1f}%, Term={row['val_term_err_cm']:.2f}cm"
                )
        pd_val_grid.sort(key=lambda r: (-r["val_success_pct"], r["val_term_err_cm"], r["val_min_err_cm"]))
        best_pd = pd_val_grid[0]
        chronicle.log_success(
            f"Best Priv. Jac-IK + PD on Val [3200,3249]: ks={best_pd['stiffness_mult_scale']}, "
            f"kd={best_pd['damping_mult_scale']} (Val={best_pd['val_success_pct']:.1f}%)"
        )

        # Evaluate Val-selected Priv. Jac-IK + PD and Reactive BC on Test [3600, 3699] (N=100)
        pd_test_res = eval_pil_baseline(
            mode="fixed_pd", fk=fk, test_ds=test_ds, dataset_dir=dataset_dir,
            device=device, num_episodes=100, unity_env=unity_env,
            stiffness_mult_scale=best_pd["stiffness_mult_scale"],
            damping_mult_scale=best_pd["damping_mult_scale"],
        )
        with open(out_dir / "priv_jac_ik_pd_test100.json", "w", encoding="utf-8") as f:
            json.dump(pd_test_res, f, indent=2)
        chronicle.log_info(
            f"  [Test 3600-3699] Priv. Jac-IK + PD (ks={best_pd['stiffness_mult_scale']}, kd={best_pd['damping_mult_scale']}): "
            f"Succ={pd_test_res['grasp_success_rate_pct']:.1f}%, Term={pd_test_res['terminal_error_cm']:.2f}cm"
        )

        bc_ckpt_path = Path("results/baselines/seed_42/classical_and_bc_pil/bc_policy.pt")
        bc_policy = ReactiveBCPolicy().to(device)
        bc_sd = torch.load(bc_ckpt_path, map_location=device, weights_only=False)
        bc_policy.load_state_dict(bc_sd["model_state"] if isinstance(bc_sd, dict) and "model_state" in bc_sd else bc_sd, strict=True)
        bc_policy.eval()
        bc_test_res = eval_pil_baseline(
            mode="bc", fk=fk, test_ds=test_ds, dataset_dir=dataset_dir,
            device=device, bc_policy=bc_policy, num_episodes=100, unity_env=unity_env,
        )
        with open(out_dir / "reactive_bc_test100.json", "w", encoding="utf-8") as f:
            json.dump(bc_test_res, f, indent=2)
        chronicle.log_info(
            f"  [Test 3600-3699] Reactive BC (s42): Succ={bc_test_res['grasp_success_rate_pct']:.1f}%, Term={bc_test_res['terminal_error_cm']:.2f}cm"
        )

        # 2. Evaluate World Models on Test [3600, 3699] (N=100/seed, N=300 pooled)
        chronicle.log_info("=== Part B & C: World Models on Test [3600, 3699] (N=300, Universal Filter) ===")
        for arch_key, modes in eval_spec:
            for seed in SEEDS:
                ckpt_path = CKPTS[arch_key][seed]
                # Check if all modes for this (arch_key, seed) can be reused; load model only if needed
                modes_to_run = [m for m in modes if (arch_key, m, seed) not in PHASE2_SA_REUSE]
                model_ctrl = _load_model(arch_key, ckpt_path, cfg, fk, device) if modes_to_run else None

                for mode in modes:
                    if (arch_key, mode, seed) in PHASE2_SA_REUSE:
                        reuse_p = PHASE2_SA_REUSE[(arch_key, mode, seed)]
                        doc = json.load(open(reuse_p, "r", encoding="utf-8"))
                        eps = doc["episodes"]
                        all_eps[arch_key][mode][seed] = eps
                        with open(out_dir / f"{arch_key}_{mode}_seed{seed}.json", "w", encoding="utf-8") as f:
                            json.dump(doc, f, indent=2)
                        sm = _summarize_eps(eps)
                        chronicle.log_info(
                            f"  [Reuse] {arch_key:12s} | {mode:12s} | s{seed:4d} | "
                            f"Succ={sm['success_pct']:5.1f}% | Latch={sm['latch_pct']:5.1f}% | Term={sm['term_err_cm']:.2f}cm | Rot={sm['rot_rad']:.4f}"
                        )
                        continue

                    assert model_ctrl is not None
                    model, ctrl = model_ctrl
                    eps = []
                    for idx in range(len(test_ds)):
                        item = test_ds[idx]
                        tid = int(item["trajectory_id"])
                        mass, shape = test_meta[tid]
                        ep_seed = int(seed) * 100000 + int(tid)
                        ep = run_episode(
                            model=model,
                            controller=ctrl,
                            fk=fk,
                            events=item["events"].unsqueeze(0).to(device),
                            q_gt=item["joint_positions"].to(device),
                            phase_flags=item["phase_flags"].to(device),
                            traj_id=tid,
                            payload_mass=mass,
                            payload_shape=shape,
                            device=device,
                            actions=item["actions"].unsqueeze(0).to(device),
                            p_gt=item["joint_velocities"].to(device),
                            use_handover=(mode != "open_loop"),
                            use_lookahead=True,
                            physics_in_loop=False,
                            baseline_handover_mode=mode,
                            gate_w_max=0.10,
                            gate_trust_radius_rad=0.15,
                            episode_seed=ep_seed,
                            unity_env=unity_env,
                        )
                        eps.append(asdict(ep))

                    all_eps[arch_key][mode][seed] = eps
                    with open(out_dir / f"{arch_key}_{mode}_seed{seed}.json", "w", encoding="utf-8") as f:
                        json.dump({"arch": arch_key, "mode": mode, "seed": seed, "checkpoint": str(ckpt_path), "episodes": eps}, f, indent=2)
                    sm = _summarize_eps(eps)
                    chronicle.log_info(
                        f"  [Test]  {arch_key:12s} | {mode:12s} | s{seed:4d} | "
                        f"Succ={sm['success_pct']:5.1f}% | Latch={sm['latch_pct']:5.1f}% | Term={sm['term_err_cm']:.2f}cm | Rot={sm['rot_rad']:.4f}"
                    )

    speckle_stats = get_speckle_stats()
    chronicle.log_success(f"Universal Coincidence Filter on clean nominal frames: {speckle_stats}")

    # Aggregate Table I + Paired Statistical Significance (N=300) + Failure Breakdown
    table1: Dict[str, Any] = {
        "priv_jac_ik_pd": {
            "tuned_params": best_pd,
            **_summarize_eps(pd_test_res["episodes"]),
        },
        "reactive_bc": _summarize_eps(bc_test_res["episodes"]),
    }

    pooled: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for arch_key, modes in eval_spec:
        table1[arch_key] = {}
        for mode in modes:
            per_seed = [_summarize_eps(all_eps[arch_key][mode][s]) for s in SEEDS]
            p_eps: List[Dict[str, Any]] = []
            for s in SEEDS:
                p_eps.extend(all_eps[arch_key][mode][s])
            pooled[(arch_key, mode)] = p_eps
            table1[arch_key][mode] = {
                "per_seed_succ_pct": [x["success_pct"] for x in per_seed],
                "mean_succ_pct": float(np.mean([x["success_pct"] for x in per_seed])),
                "std_succ_pct": float(np.std([x["success_pct"] for x in per_seed], ddof=1)),
                "mean_latch_pct": float(np.mean([x["latch_pct"] for x in per_seed])),
                "mean_min_err_cm": float(np.mean([x["min_err_cm"] for x in per_seed])),
                "mean_term_err_cm": float(np.mean([x["term_err_cm"] for x in per_seed])),
                "mean_rot_rad": float(np.mean([x["rot_rad"] for x in per_seed])),
                "mean_ddq": float(np.mean([x["ddq"] for x in per_seed])),
                "mean_flips": float(np.mean([x["flips"] for x in per_seed])),
                "mean_latency_ms": float(np.mean([x["latency_ms"] for x in per_seed])),
            }

    rng = np.random.default_rng(42)
    ref_spwm = pooled[("spwm_sa", "trust_region")]
    paired_tests = {
        "spwm_sa_tr_vs_spwm_sa_ol": _compare_paired(ref_spwm, pooled[("spwm_sa", "open_loop")], rng),
        "spwm_sa_tr_vs_spwm_sa_ungated": _compare_paired(ref_spwm, pooled[("spwm_sa", "ungated")], rng),
        "spwm_sa_tr_vs_ann_sa_tr": _compare_paired(ref_spwm, pooled[("ann_rate_sa", "trust_region")], rng),
        "spwm_sa_tr_vs_ann_sa_ol": _compare_paired(ref_spwm, pooled[("ann_rate_sa", "open_loop")], rng),
        "spwm_sa_tr_vs_ann_pre_tr": _compare_paired(ref_spwm, pooled[("ann_rate_pre", "trust_region")], rng),
        "spwm_sa_tr_vs_ann_pre_ol": _compare_paired(ref_spwm, pooled[("ann_rate_pre", "open_loop")], rng),
        "spwm_sa_tr_vs_gru_tr": _compare_paired(ref_spwm, pooled[("deep_gru", "trust_region")], rng),
        "spwm_sa_tr_vs_gru_ol": _compare_paired(ref_spwm, pooled[("deep_gru", "open_loop")], rng),
        "spwm_sa_tr_vs_rssm_tr": _compare_paired(ref_spwm, pooled[("rssm", "trust_region")], rng),
        "spwm_sa_tr_vs_rssm_ol": _compare_paired(ref_spwm, pooled[("rssm", "open_loop")], rng),
    }

    failure_breakdown = _compute_failure_breakdown(ref_spwm, test_ds)

    summary = {
        "elapsed_sec": time.perf_counter() - t0,
        "universal_filter_stats": speckle_stats,
        "pd_val50_grid": pd_val_grid,
        "pd_val50_winner": best_pd,
        "selected_checkpoints": {k: {str(s): str(p) for s, p in v.items()} for k, v in CKPTS.items()},
        "table1_n300": table1,
        "paired_tests_n300": paired_tests,
        "spwm_sa_tr_failure_breakdown_n300": failure_breakdown,
    }
    summary_p = out_dir / "phase3a_summary.json"
    with open(summary_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    chronicle.log_success(f"Phase 3A complete in {summary['elapsed_sec']:.1f}s -> {summary_p}")


if __name__ == "__main__":
    main()
