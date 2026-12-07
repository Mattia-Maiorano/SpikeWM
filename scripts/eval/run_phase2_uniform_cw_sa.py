#!/usr/bin/env python3
"""
Phase 2: Clean General Uniform CW->SA Training, Offline Val [3200, 3399] Selection,
and 3-Seed Unity PhysX 4 Evaluation on Test [3600, 3699] (N=300 pooled).

Locked specification:
  - uniform_general=True: uniform joint_vel_weights, uniform f4b_drift_joint_weights,
    no 2.0 * vb_j3 term, SI-unit 4-term offline Val score.
  - Zero Unity PIL checkpoint screening: pick min offline Val score between Best CW EMA
    (checkpoint_phase_3.pt) and Best SA EMA (checkpoint_phase_4.pt).
  - Guardrail 2 deterministic per-episode seeding: model_seed * 100000 + traj_id.
  - Evaluate strictly in open_loop (w_t=0) and trust_region (w_max=0.10, tau=0.15 rad).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import chronicle
import numpy as np
from scipy.stats import binomtest, wilcoxon
import torch

from experiments.eval.benchmark_mppi_control import (
    _BaselineModelWrapper,
    load_trajectory_metadata,
    run_episode,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.world_model import SPWM
from spwm.training.contact_stabilization import (
    ContactStabilizationConfig,
    compute_stabilization_selection_score,
    pack_trajectory_dataset,
    run_contact_stabilization,
)
from spwm.utils.reproducibility import set_seed


SEEDS = (42, 101, 2024)

PHASE1_CKPTS = {
    ("spwm", 42): Path("results/cw_sa_uniform/provenance/spwm_seed42_phase1_handoff.pt"),
    ("spwm", 101): Path("results/cw_sa_uniform/provenance/spwm_seed101_phase1_handoff.pt"),
    ("spwm", 2024): Path("results/cw_sa_uniform/provenance/spwm_seed2024_phase1_handoff.pt"),
    ("ann_rate", 42): Path("results/cw_sa_uniform/provenance/ann_rate_seed42_phase1_handoff.pt"),
    ("ann_rate", 101): Path("results/cw_sa_uniform/provenance/ann_rate_seed101_phase1_handoff.pt"),
    ("ann_rate", 2024): Path("results/cw_sa_uniform/provenance/ann_rate_seed2024_phase1_handoff.pt"),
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


def _summarize_episodes(eps: List[Dict[str, Any]]) -> Dict[str, float]:
    return {
        "success_pct": float(np.mean([100.0 if e["grasp_success"] else 0.0 for e in eps])),
        "latch_pct": float(np.mean([100.0 if e["payload_attached"] else 0.0 for e in eps])),
        "min_err_cm": float(np.mean([float(e["min_placement_error_cm"]) for e in eps])),
        "term_err_cm": float(np.mean([float(e["terminal_placement_error_cm"]) for e in eps])),
        "rot_rad": float(np.mean([float(e.get("final_rot_error_rad", e["grasp_rot_error_rad"])) for e in eps])),
        "ddq": float(np.mean([float(e["mean_joint_accel_rad_s2"]) for e in eps])),
        "flips": float(np.mean([float(e["direction_flips"]) for e in eps])),
    }


def _extract_offline_row(ev_res: Dict[str, Any]) -> Dict[str, float]:
    t2_k = str(ev_res["t2_ol"]["max_h"])
    return {
        "score": compute_stabilization_selection_score(ev_res, uniform_general=True),
        "cw_ol_ee_cm": float(ev_res["cw_ol"]["ee_pos_cm"]),
        "t2_100_ee_cm": float(ev_res["t2_ol"]["cumulative"][t2_k]["ee_pos_cm"]),
        "cw_ol_rot_rad": float(ev_res["cw_ol"]["rot_rad"]),
        "cw_ol_vel_rmse": math.sqrt(max(0.0, float(ev_res["cw_ol"]["vel_mse"]))),
        "cw_ap_ee_cm": float(ev_res["cw_ap"]["ee_pos_cm"]),
        "t2_ap_100_ee_cm": float(ev_res["t2_ap"]["cumulative"][t2_k]["ee_pos_cm"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Uniform CW->SA Training + Offline Val Selection + Test [3600,3699] PIL")
    parser.add_argument("--train-device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--eval-device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=5555)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--ckpt-root", type=str, default="results/cw_sa_uniform")
    parser.add_argument("--out-dir", type=str, default="results/unity_pil/phase2_uniform_cw_sa")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path("sim/ExportedTrajectories")
    base_cfg = ExperimentConfig.load("configs/train_m1.yaml")
    stab_cfg = ContactStabilizationConfig.uniform()

    # Stage 1: Train Uniform CW->SA for all 6 (arch, seed) pairs
    offline_selection: Dict[str, Dict[str, Any]] = {"spwm": {}, "ann_rate": {}}

    if not args.skip_train:
        train_dev = torch.device(args.train_device)
        chronicle.log_info(f"=== Phase 2 Stage 1: Training Uniform CW->SA (6 models) on {train_dev} ===")
        train_ds = EventWorldDataset(list(range(0, 3200)), dataset_dir=dataset_dir, cache_data=True, strict_dataset=True)
        val_ds = EventWorldDataset(list(range(3200, 3400)), dataset_dir=dataset_dir, cache_data=True, strict_dataset=True)
        fk_cpu = DifferentiableForwardKinematics()
        train_data = pack_trajectory_dataset(train_ds, fk=fk_cpu)
        val_data = pack_trajectory_dataset(val_ds, fk=fk_cpu)
        chronicle.log_info(f"Packed Train={len(train_ds)}, Val={len(val_ds)} trajectories.")

        for arch in ("spwm", "ann_rate"):
            for seed in SEEDS:
                p1_path = PHASE1_CKPTS[(arch, seed)]
                if not p1_path.is_file():
                    raise FileNotFoundError(f"Missing Phase-1 checkpoint: {p1_path}")
                p1_ckpt = torch.load(p1_path, map_location="cpu", weights_only=False)
                p1_ep = p1_ckpt.get("epoch")
                p1_best = p1_ckpt.get("best_epoch")

                run_dir = ckpt_root / f"{arch}_seed{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                set_seed(seed)

                model = SPWM.from_config(base_cfg).to(train_dev) if arch == "spwm" else ANNWorldModel.from_config(base_cfg).to(train_dev)
                chronicle.log_info(f"--- Training Uniform CW->SA: {arch} seed={seed} from {p1_path} (ep={p1_ep}, best={p1_best}) ---")
                res = run_contact_stabilization(
                    model=model,
                    cfg=base_cfg,
                    train_data=train_data,
                    val_data=val_data,
                    device=train_dev,
                    stab_cfg=stab_cfg,
                    phase1_ckpt_path=p1_path,
                    output_dir=run_dir,
                    seed=seed,
                    verbose=True,
                )

                cw_ev = res["c6b"]["best_ckpt"]["offline_val"]
                sa_ev = res["f4b"]["best_ckpt"]["offline_val"]
                cw_row = _extract_offline_row(cw_ev)
                sa_row = _extract_offline_row(sa_ev)

                if cw_row["score"] <= sa_row["score"]:
                    winner_stage = "CW"
                    winner_path = str(run_dir / "checkpoint_phase_3.pt")
                    winner_row = cw_row
                else:
                    winner_stage = "SA"
                    winner_path = str(run_dir / "checkpoint_phase_4.pt")
                    winner_row = sa_row

                entry = {
                    "phase1_ckpt": str(p1_path),
                    "phase1_epoch": p1_ep,
                    "phase1_best_epoch": p1_best,
                    "cw_best_epoch": res["c6b"]["best_epoch"],
                    "sa_best_epoch": res["f4b"]["best_epoch"],
                    "cw_val": cw_row,
                    "sa_val": sa_row,
                    "winner_stage": winner_stage,
                    "winner_ckpt": winner_path,
                    "winner_val": winner_row,
                }
                offline_selection[arch][str(seed)] = entry
                with open(run_dir / "uniform_selection_meta.json", "w", encoding="utf-8") as f:
                    json.dump(entry, f, indent=2)
                chronicle.log_success(
                    f"[{arch} s{seed}] Winner={winner_stage} (score={winner_row['score']:.4f} | "
                    f"CW={cw_row['score']:.4f} vs SA={sa_row['score']:.4f} | "
                    f"cw_ol={winner_row['cw_ol_ee_cm']:.2f}cm, t2_ap_100={winner_row['t2_ap_100_ee_cm']:.2f}cm)"
                )
    else:
        for arch in ("spwm", "ann_rate"):
            for seed in SEEDS:
                meta_p = ckpt_root / f"{arch}_seed{seed}" / "uniform_selection_meta.json"
                offline_selection[arch][str(seed)] = json.load(open(meta_p, "r", encoding="utf-8"))

    # Stage 2: Unity PhysX 4 Evaluation on Test [3600, 3699] (N=100/seed, N=300 pooled)
    eval_dev = torch.device(args.eval_device)
    fk = DifferentiableForwardKinematics().to(eval_dev)
    test_ids = list(range(3600, 3700))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    test_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}

    chronicle.log_info(f"=== Phase 2 Stage 2: Evaluating 6 Offline-Val Winners on Test [3600, 3699] (N=300) ===")
    pil_results: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] = {
        a: {"open_loop": {}, "trust_region": {}} for a in ("spwm", "ann_rate")
    }

    with UnityClosedLoopEnv(port=args.unity_port, launch_unity=(args.unity_port == 0), use_compute_shader=True) as unity_env:
        # 1 warmup reset to initialize Metal GPU compute shader baseline
        unity_env.reset(3600, warmup_steps=35, return_warmup_events=False)

        for arch in ("spwm", "ann_rate"):
            for seed in SEEDS:
                win_ckpt = offline_selection[arch][str(seed)]["winner_ckpt"]
                ckpt = torch.load(win_ckpt, map_location=eval_dev, weights_only=False)
                sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

                if arch == "spwm":
                    model: Any = SPWM.from_config(base_cfg).to(eval_dev)
                    model.load_state_dict(sd, strict=True)
                    model.eval()
                    ctrl = LatentMPPIController(model.m1, model.physical_decoder, base_cfg.mppi, fk, device=eval_dev)
                else:
                    raw = ANNWorldModel.from_config(base_cfg).to(eval_dev)
                    raw.load_state_dict(sd, strict=True)
                    raw.eval()
                    model = _BaselineModelWrapper(raw, "ann_rate", raw.m1, raw.physical_decoder)
                    ctrl = LatentMPPIController(raw.m1, raw.physical_decoder, base_cfg.mppi, fk, device=eval_dev)

                for mode in ("open_loop", "trust_region"):
                    eps: List[Dict[str, Any]] = []
                    for idx in range(len(test_ds)):
                        item = test_ds[idx]
                        tid = int(item["trajectory_id"])
                        mass, shape = test_meta[tid]
                        ep_seed = int(seed) * 100000 + int(tid)
                        ep = run_episode(
                            model=model,
                            controller=ctrl,
                            fk=fk,
                            events=item["events"].unsqueeze(0).to(eval_dev),
                            q_gt=item["joint_positions"].to(eval_dev),
                            phase_flags=item["phase_flags"].to(eval_dev),
                            traj_id=tid,
                            payload_mass=mass,
                            payload_shape=shape,
                            device=eval_dev,
                            actions=item["actions"].unsqueeze(0).to(eval_dev),
                            p_gt=item["joint_velocities"].to(eval_dev),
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

                    pil_results[arch][mode][seed] = eps
                    ep_file = out_dir / f"{arch}_{mode}_seed{seed}.json"
                    with open(ep_file, "w", encoding="utf-8") as f:
                        json.dump({"arch": arch, "mode": mode, "seed": seed, "checkpoint": win_ckpt, "episodes": eps}, f, indent=2)
                    sm = _summarize_episodes(eps)
                    chronicle.log_info(
                        f"  [Test 3600-3699] {arch:8s} | {mode:12s} | s{seed:4d} | "
                        f"Succ={sm['success_pct']:5.1f}% | Latch={sm['latch_pct']:5.1f}% | "
                        f"Min={sm['min_err_cm']:.2f}cm | Term={sm['term_err_cm']:.2f}cm | Rot={sm['rot_rad']:.4f}"
                    )

    # Aggregate N=300 and sliced N=150 ([3600, 3649]) + paired tests
    rng = np.random.default_rng(42)

    def _agg(arch: str, mode: str, max_tid: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        per_seed = []
        pooled = []
        for s in SEEDS:
            sub = [e for e in pil_results[arch][mode][s] if int(e["trajectory_id"]) <= max_tid]
            per_seed.append(_summarize_episodes(sub))
            pooled.extend(sub)
        return {
            "per_seed_succ_pct": [x["success_pct"] for x in per_seed],
            "mean_succ_pct": float(np.mean([x["success_pct"] for x in per_seed])),
            "std_succ_pct": float(np.std([x["success_pct"] for x in per_seed], ddof=1)),
            "mean_latch_pct": float(np.mean([x["latch_pct"] for x in per_seed])),
            "mean_min_err_cm": float(np.mean([x["min_err_cm"] for x in per_seed])),
            "mean_term_err_cm": float(np.mean([x["term_err_cm"] for x in per_seed])),
            "mean_rot_rad": float(np.mean([x["rot_rad"] for x in per_seed])),
            "mean_ddq": float(np.mean([x["ddq"] for x in per_seed])),
            "mean_flips": float(np.mean([x["flips"] for x in per_seed])),
        }, pooled

    summary_300: Dict[str, Any] = {}
    summary_150: Dict[str, Any] = {}
    pooled_300: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    pooled_150: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for arch in ("spwm", "ann_rate"):
        summary_300[arch] = {}
        summary_150[arch] = {}
        for mode in ("open_loop", "trust_region"):
            summary_300[arch][mode], pooled_300[(arch, mode)] = _agg(arch, mode, 3699)
            summary_150[arch][mode], pooled_150[(arch, mode)] = _agg(arch, mode, 3649)

    paired_300 = {
        "spwm_vs_ann_open_loop": _compare_paired(pooled_300[("spwm", "open_loop")], pooled_300[("ann_rate", "open_loop")], rng),
        "spwm_vs_ann_trust_region": _compare_paired(pooled_300[("spwm", "trust_region")], pooled_300[("ann_rate", "trust_region")], rng),
        "spwm_tr_vs_ol": _compare_paired(pooled_300[("spwm", "trust_region")], pooled_300[("spwm", "open_loop")], rng),
        "ann_tr_vs_ol": _compare_paired(pooled_300[("ann_rate", "trust_region")], pooled_300[("ann_rate", "open_loop")], rng),
    }

    full_summary = {
        "elapsed_sec": time.perf_counter() - t0,
        "offline_val_selection_3200_3399": offline_selection,
        "test_3600_3699_n300": summary_300,
        "paired_tests_n300": paired_300,
        "test_3600_3649_n150_slice": summary_150,
    }
    out_summary = out_dir / "phase2_summary.json"
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    chronicle.log_success(f"Phase 2 complete in {full_summary['elapsed_sec']:.1f}s -> {out_summary}")


if __name__ == "__main__":
    main()
