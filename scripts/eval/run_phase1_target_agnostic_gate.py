#!/usr/bin/env python3
"""
Phase 1: Target-Agnostic Visual Update Gate Selection (Val [3200, 3224]) &
3-Seed Nominal Unity PhysX 4 Test Evaluation ([3600, 3649]).

Zero target-pose leakage, zero tuning on Test.
Saves raw per-episode JSONs and paired Exact McNemar + Wilcoxon (10k bootstrap 95% CI).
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

from experiments.eval.benchmark_mppi_control import (
    _BaselineModelWrapper,
    _DeepGRUDecoderAdapter,
    _DeepGRUPredictorAdapter,
    load_trajectory_metadata,
    run_episode,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.baselines import DeepGRUPredictor
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.world_model import SPWM
from spwm.utils.reproducibility import set_seed


SEEDS = (42, 101, 2024)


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


def _paired_wilcoxon_boot(a_vals: np.ndarray, b_vals: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> Dict[str, Any]:
    diff = a_vals - b_vals
    if int(np.sum(np.abs(diff) > 1e-12)) == 0:
        p_val = 1.0
    else:
        p_val = float(wilcoxon(a_vals, b_vals, alternative="two-sided", zero_method="wilcox").pvalue)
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


def _load_model(
    arch: str,
    ckpt_path: str,
    cfg_path: str,
    device: torch.device,
) -> Tuple[Any, LatentMPPIController, ExperimentConfig]:
    resolved_cfg_path = cfg_path if Path(cfg_path).is_file() else "configs/train_m1.yaml"
    cfg = ExperimentConfig.load(resolved_cfg_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    fk = DifferentiableForwardKinematics().to(device)

    if arch == "spwm":
        m = SPWM.from_config(cfg).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        ctrl = LatentMPPIController(m.m1, m.physical_decoder, cfg.mppi, fk, device=device)
        return m, ctrl, cfg
    elif arch == "ann_rate":
        raw = ANNWorldModel.from_config(cfg).to(device)
        raw.load_state_dict(sd, strict=True)
        raw.eval()
        wrapped = _BaselineModelWrapper(raw, "ann_rate", raw.m1, raw.physical_decoder)
        ctrl = LatentMPPIController(raw.m1, raw.physical_decoder, cfg.mppi, fk, device=device)
        return wrapped, ctrl, cfg
    elif arch == "deep_gru":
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
        mppi_pred = _DeepGRUPredictorAdapter(raw).to(device)
        mppi_dec = _DeepGRUDecoderAdapter(raw).to(device)
        wrapped = _BaselineModelWrapper(raw, "deep_gru", mppi_pred, mppi_dec)
        ctrl = LatentMPPIController(mppi_pred, mppi_dec, cfg.mppi, fk, device=device)
        return wrapped, ctrl, cfg
    else:
        raise ValueError(f"Unsupported arch: {arch}")


def _eval_split(
    model: Any,
    ctrl: LatentMPPIController,
    fk: DifferentiableForwardKinematics,
    ds: EventWorldDataset,
    meta_by_id: Dict[int, Tuple[float, str]],
    unity_env: UnityClosedLoopEnv,
    device: torch.device,
    seed: int,
    gate_mode: str,
    gate_w_max: float = 0.15,
    gate_trust_radius_rad: float = 0.25,
    gate_clip_norm: float = 0.50,
) -> Dict[str, Any]:
    set_seed(seed)
    episodes: List[Dict[str, Any]] = []
    for idx in range(len(ds)):
        item = ds[idx]
        tid = int(item["trajectory_id"])
        mass, shape = meta_by_id[tid]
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
            use_handover=(gate_mode != "open_loop"),
            use_lookahead=True,
            physics_in_loop=False,
            baseline_handover_mode=gate_mode,
            gate_w_max=gate_w_max,
            gate_trust_radius_rad=gate_trust_radius_rad,
            gate_clip_norm=gate_clip_norm,
            unity_env=unity_env,
        )
        episodes.append(asdict(ep))

    succ = [100.0 if e["grasp_success"] else 0.0 for e in episodes]
    min_e = [float(e["min_placement_error_cm"]) for e in episodes]
    term_e = [float(e["terminal_placement_error_cm"]) for e in episodes]
    rot_e = [float(e["grasp_rot_error_rad"]) for e in episodes]
    w_ep = [100.0 if any(float(x) > 0.0 for x in e["handover_weights_phi1"]) else 0.0 for e in episodes]
    tot_phi1 = sum(len(e["handover_weights_phi1"]) for e in episodes)
    trig_phi1 = sum(sum(1 for x in e["handover_weights_phi1"] if float(x) > 0.0) for e in episodes)
    return {
        "seed": seed,
        "gate_mode": gate_mode,
        "gate_w_max": gate_w_max,
        "gate_trust_radius_rad": gate_trust_radius_rad,
        "gate_clip_norm": gate_clip_norm,
        "grasp_success_rate_pct": float(np.mean(succ)),
        "min_err_cm": float(np.mean(min_e)),
        "term_err_cm": float(np.mean(term_e)),
        "final_rot_rad": float(np.mean(rot_e)),
        "episodes_with_w_gt_0_pct": float(np.mean(w_ep)),
        "phi1_steps_with_w_gt_0_pct": float(100.0 * trig_phi1 / max(1, tot_phi1)),
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Target-Agnostic Visual Gate Val Tuning + 3-Seed Test Eval")
    parser.add_argument("--val-selection", type=str, default="results/unity_pil/val_checkpoint_selection.json")
    parser.add_argument("--out-dir", type=str, default="results/unity_pil/phase1_target_agnostic_gate")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path("sim/ExportedTrajectories")

    val_sel = json.load(open(args.val_selection, "r", encoding="utf-8"))["selected_checkpoints"]

    val_ids = list(range(3200, 3225))
    test_ids = list(range(3600, 3650))
    val_ds = EventWorldDataset(val_ids, dataset_dir=dataset_dir, cache_data=True)
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    val_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in val_ids}
    test_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}
    fk = DifferentiableForwardKinematics().to(device)

    # Pre-load all models (3 architectures x 3 seeds)
    models: Dict[str, Dict[int, Tuple[Any, LatentMPPIController]]] = {a: {} for a in ("spwm", "ann_rate", "deep_gru")}
    for arch in ("spwm", "ann_rate", "deep_gru"):
        for s in SEEDS:
            info = val_sel[arch][str(s)]
            m, ctrl, _ = _load_model(arch, info["checkpoint_path"], info["config_path"], device)
            models[arch][s] = (m, ctrl)

    # Candidate grid (strictly on Val [3200, 3224], SPWM 3 seeds)
    val_candidates = [
        {"name": "open_loop_ref", "mode": "open_loop", "w_max": 0.0, "trust_rad": 0.0, "clip_norm": 0.0},
        # Candidate A: Innovation-Bounded Trust-Region Gate
        {"name": "candA_w010_r015", "mode": "trust_region", "w_max": 0.10, "trust_rad": 0.15, "clip_norm": 0.0},
        {"name": "candA_w015_r025", "mode": "trust_region", "w_max": 0.15, "trust_rad": 0.25, "clip_norm": 0.0},
        {"name": "candA_w025_r035", "mode": "trust_region", "w_max": 0.25, "trust_rad": 0.35, "clip_norm": 0.0},
        {"name": "candA_w035_r050", "mode": "trust_region", "w_max": 0.35, "trust_rad": 0.50, "clip_norm": 0.0},
        # Candidate B: Clipped Activity-Proportional EMA
        {"name": "candB_w008_c030", "mode": "clipped_ema", "w_max": 0.08, "trust_rad": 0.0, "clip_norm": 0.30},
        {"name": "candB_w015_c050", "mode": "clipped_ema", "w_max": 0.15, "trust_rad": 0.0, "clip_norm": 0.50},
        {"name": "candB_w025_c080", "mode": "clipped_ema", "w_max": 0.25, "trust_rad": 0.0, "clip_norm": 0.80},
        {"name": "candB_w035_c120", "mode": "clipped_ema", "w_max": 0.35, "trust_rad": 0.0, "clip_norm": 1.20},
    ]

    val_tuning_results: List[Dict[str, Any]] = []
    test_results: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}

    with UnityClosedLoopEnv(port=args.unity_port, launch_unity=(args.unity_port == 0), use_compute_shader=True) as unity_env:
        chronicle.log_info("=== Stage 1: Tuning Target-Agnostic Gates on Val [3200, 3224] (SPWM 3 seeds) ===")
        for cand in val_candidates:
            per_seed = []
            for s in SEEDS:
                m, ctrl = models["spwm"][s]
                res = _eval_split(
                    m, ctrl, fk, val_ds, val_meta, unity_env, device, s,
                    gate_mode=cand["mode"],
                    gate_w_max=cand["w_max"],
                    gate_trust_radius_rad=cand["trust_rad"],
                    gate_clip_norm=cand["clip_norm"],
                )
                per_seed.append(res)
            succs = [r["grasp_success_rate_pct"] for r in per_seed]
            terms = [r["term_err_cm"] for r in per_seed]
            mins = [r["min_err_cm"] for r in per_seed]
            w_steps = [r["phi1_steps_with_w_gt_0_pct"] for r in per_seed]
            entry = {
                **cand,
                "per_seed_val_succ": succs,
                "mean_val_succ": float(np.mean(succs)),
                "std_val_succ": float(np.std(succs, ddof=1)),
                "mean_val_term_cm": float(np.mean(terms)),
                "mean_val_min_cm": float(np.mean(mins)),
                "mean_phi1_w_gt_0_pct": float(np.mean(w_steps)),
            }
            val_tuning_results.append(entry)
            chronicle.log_info(
                f"  [Val] {cand['name']:18s} | Succ={entry['mean_val_succ']:5.1f}±{entry['std_val_succ']:4.1f}% "
                f"| Term={entry['mean_val_term_cm']:.2f}cm | Min={entry['mean_val_min_cm']:.2f}cm "
                f"| w>0={entry['mean_phi1_w_gt_0_pct']:.1f}%"
            )

        # Pick best non-OL target-agnostic gate strictly on Val
        gated_cands = [c for c in val_tuning_results if c["mode"] != "open_loop"]
        gated_cands.sort(key=lambda c: (-c["mean_val_succ"], c["mean_val_term_cm"], c["mean_val_min_cm"]))
        winner = gated_cands[0]
        chronicle.log_success(
            f"Val-selected Target-Agnostic Gate: {winner['name']} "
            f"(mode={winner['mode']}, w_max={winner['w_max']}, trust_rad={winner['trust_rad']}, clip_norm={winner['clip_norm']}, "
            f"Val={winner['mean_val_succ']:.1f}±{winner['std_val_succ']:.1f}%)"
        )

        # Stage 2: 3-Seed Nominal Test [3600, 3649] for SPWM, ANN-Rate, Deep GRU
        chronicle.log_info("=== Stage 2: 3-Seed Nominal Test [3600, 3649] (OL, Un-Gated, Target-Agnostic Gate) ===")
        regimes = [
            ("open_loop", "open_loop", 0.0, 0.0, 0.0),
            ("ungated", "ungated", 1.0, 0.0, 0.0),
            ("target_agnostic", winner["mode"], winner["w_max"], winner["trust_rad"], winner["clip_norm"]),
        ]
        for arch in ("spwm", "ann_rate", "deep_gru"):
            test_results[arch] = {}
            for r_key, g_mode, g_w, g_rad, g_clip in regimes:
                test_results[arch][r_key] = {}
                for s in SEEDS:
                    m, ctrl = models[arch][s]
                    res = _eval_split(
                        m, ctrl, fk, test_ds, test_meta, unity_env, device, s,
                        gate_mode=g_mode,
                        gate_w_max=g_w,
                        gate_trust_radius_rad=g_rad,
                        gate_clip_norm=g_clip,
                    )
                    test_results[arch][r_key][s] = res
                    # Save raw per-episode JSON
                    ep_path = out_dir / f"{arch}_{r_key}_seed{s}.json"
                    with open(ep_path, "w", encoding="utf-8") as f:
                        json.dump(res, f, indent=2)
                succs = [test_results[arch][r_key][s]["grasp_success_rate_pct"] for s in SEEDS]
                terms = [test_results[arch][r_key][s]["term_err_cm"] for s in SEEDS]
                mins = [test_results[arch][r_key][s]["min_err_cm"] for s in SEEDS]
                w_st = [test_results[arch][r_key][s]["phi1_steps_with_w_gt_0_pct"] for s in SEEDS]
                chronicle.log_info(
                    f"  [Test] {arch:8s} | {r_key:15s} | Succ={np.mean(succs):5.1f}±{np.std(succs, ddof=1):4.1f}% "
                    f"{[round(x, 1) for x in succs]} | Term={np.mean(terms):.2f}cm | Min={np.mean(mins):.2f}cm | w>0={np.mean(w_st):.1f}%"
                )

    # Stage 3: Paired statistical significance (N=150 pooled)
    rng = np.random.default_rng(42)

    def _pool(arch: str, r_key: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for s in SEEDS:
            out.extend(test_results[arch][r_key][s]["episodes"])
        return out

    paired_tests = {
        "spwm_ta_vs_ungated": _compare_paired(_pool("spwm", "target_agnostic"), _pool("spwm", "ungated"), rng),
        "spwm_ta_vs_ol": _compare_paired(_pool("spwm", "target_agnostic"), _pool("spwm", "open_loop"), rng),
        "ann_ta_vs_ungated": _compare_paired(_pool("ann_rate", "target_agnostic"), _pool("ann_rate", "ungated"), rng),
        "ann_ta_vs_ol": _compare_paired(_pool("ann_rate", "target_agnostic"), _pool("ann_rate", "open_loop"), rng),
        "gru_ta_vs_ungated": _compare_paired(_pool("deep_gru", "target_agnostic"), _pool("deep_gru", "ungated"), rng),
        "gru_ta_vs_ol": _compare_paired(_pool("deep_gru", "target_agnostic"), _pool("deep_gru", "open_loop"), rng),
        "spwm_ta_vs_ann_ta": _compare_paired(_pool("spwm", "target_agnostic"), _pool("ann_rate", "target_agnostic"), rng),
        "spwm_ta_vs_gru_ta": _compare_paired(_pool("spwm", "target_agnostic"), _pool("deep_gru", "target_agnostic"), rng),
        "spwm_ol_vs_ann_ol": _compare_paired(_pool("spwm", "open_loop"), _pool("ann_rate", "open_loop"), rng),
        "spwm_ol_vs_gru_ol": _compare_paired(_pool("spwm", "open_loop"), _pool("deep_gru", "open_loop"), rng),
    }

    summary = {
        "elapsed_sec": time.perf_counter() - t0,
        "val_tuning_results": val_tuning_results,
        "val_selected_gate": winner,
        "test_summary": {
            arch: {
                r_key: {
                    "per_seed_succ_pct": [test_results[arch][r_key][s]["grasp_success_rate_pct"] for s in SEEDS],
                    "mean_succ_pct": float(np.mean([test_results[arch][r_key][s]["grasp_success_rate_pct"] for s in SEEDS])),
                    "std_succ_pct": float(np.std([test_results[arch][r_key][s]["grasp_success_rate_pct"] for s in SEEDS], ddof=1)),
                    "mean_min_err_cm": float(np.mean([test_results[arch][r_key][s]["min_err_cm"] for s in SEEDS])),
                    "mean_term_err_cm": float(np.mean([test_results[arch][r_key][s]["term_err_cm"] for s in SEEDS])),
                    "mean_rot_rad": float(np.mean([test_results[arch][r_key][s]["final_rot_rad"] for s in SEEDS])),
                    "mean_ep_w_gt_0_pct": float(np.mean([test_results[arch][r_key][s]["episodes_with_w_gt_0_pct"] for s in SEEDS])),
                    "mean_phi1_w_gt_0_pct": float(np.mean([test_results[arch][r_key][s]["phi1_steps_with_w_gt_0_pct"] for s in SEEDS])),
                }
                for r_key in ("open_loop", "ungated", "target_agnostic")
            }
            for arch in ("spwm", "ann_rate", "deep_gru")
        },
        "paired_significance_tests": paired_tests,
    }
    summary_path = out_dir / "phase1_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    chronicle.log_success(f"Phase 1 complete in {summary['elapsed_sec']:.1f}s -> {summary_path}")


if __name__ == "__main__":
    main()
