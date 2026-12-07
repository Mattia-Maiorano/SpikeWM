"""Suite 5 (100-step [5, 104] articulated visual-gating diagnostic) on deep_gru_eq_s.

Evaluates results/baselines_equalized/seed_{42,101,2024}/deep_gru/model_best_s.pt
across nominal and payload_480kg (4.80 kg) in open_loop, trust_region, and ungated
modes (Test [3600, 3699], N=300 pooled per condition), saves under
results/unity_pil/equalized_suite5_100step/, and runs paired McNemar/Wilcoxon
against existing SPWM Suite 5 results.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import chronicle
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.eval.benchmark_mppi_control import (
    load_trajectory_metadata,
    run_episode,
    summarize_handover_telemetry,
)
from scripts.eval.run_phase3a_nominal_n300 import _load_model
from scripts.eval.run_task_a_long_horizon_100step import (
    MODES,
    REGIMES,
    SEEDS,
    _aggregate_condition,
    _compare_modes,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import resolve_effective_vel_threshold
from spwm.models.kinematics import DifferentiableForwardKinematics, compute_rot_error
from spwm.models.rollout import get_speckle_stats, reset_speckle_stats, set_speckle_filter_enabled
from spwm.utils.reproducibility import set_seed


EQ_CKPTS: Dict[int, Path] = {
    s: Path(f"results/baselines_equalized/seed_{s}/deep_gru/model_best_s.pt") for s in SEEDS
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite 5 100-step diagnostic on equalized DeepGRU.")
    parser.add_argument("--unity-port", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="results/unity_pil/equalized_suite5_100step")
    parser.add_argument("--spwm-dir", type=str, default="results/unity_pil/diag_long_horizon_100step")
    parser.add_argument("--num-episodes", type=int, default=100)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spwm_dir = Path(args.spwm_dir)
    device = torch.device(args.device)

    cfg = ExperimentConfig.load("configs/train_m1.yaml")
    dataset_dir = Path(cfg.data.dataset_dir) if cfg.data.dataset_dir is not None else Path("sim/ExportedTrajectories")
    test_ids = list(range(3600, 3600 + args.num_episodes))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    test_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}

    fk = DifferentiableForwardKinematics().to(device)
    set_speckle_filter_enabled(True)

    missing = []
    for regime_name, _ in REGIMES:
        for mode in MODES:
            for seed in SEEDS:
                p = out_dir / f"deep_gru_eq_s_{regime_name}_{mode}_seed{seed}.json"
                if not p.is_file():
                    missing.append((regime_name, mode, seed))

    unity_env: Optional[UnityClosedLoopEnv] = None
    if missing:
        unity_env = UnityClosedLoopEnv(
            port=args.unity_port,
            launch_unity=(args.unity_port == 0),
            use_compute_shader=True,
        )
        _ = unity_env.reset(trajectory_id=test_ids[0], warmup_steps=5, return_warmup_events=True)

    loaded_models: Dict[int, Any] = {}
    t0_all = time.perf_counter()

    try:
        for regime_name, payload_override in REGIMES:
            for mode in MODES:
                for seed in SEEDS:
                    out_path = out_dir / f"deep_gru_eq_s_{regime_name}_{mode}_seed{seed}.json"
                    if out_path.is_file():
                        chronicle.log_info(f"[SKIP] {out_path.name}")
                        continue

                    if seed not in loaded_models:
                        loaded_models[seed] = _load_model("deep_gru", EQ_CKPTS[seed], cfg, fk, device)
                    model, controller = loaded_models[seed]

                    reset_speckle_stats()
                    ep_records: List[Dict[str, Any]] = []
                    ep_raw_results: List[Any] = []
                    t0 = time.perf_counter()

                    for idx in range(len(test_ds)):
                        item = test_ds[idx]
                        traj_id = int(item["trajectory_id"])
                        mass, shape = test_meta[traj_id]
                        ep_seed = int(seed) * 100000 + int(traj_id)
                        set_seed(ep_seed)

                        q_gt = item["joint_positions"].to(device)
                        p_gt = item["joint_velocities"].to(device)
                        phase_flags = item["phase_flags"].to(device)
                        events = item["events"].unsqueeze(0).to(device)
                        actions = item["actions"].unsqueeze(0).to(device) if "actions" in item else None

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
                        ep_raw_results.append(ep_res)
                        ep_records.append(rec)

                    succ = float(np.mean([1.0 if r["grasp_success"] else 0.0 for r in ep_records]) * 100.0)
                    ee104 = float(np.mean([r["ee_err_104_cm"] for r in ep_records]))
                    rot104 = float(np.mean([r["final_rot_104_rad"] for r in ep_records]))
                    doc = {
                        "arch": "deep_gru_eq_s",
                        "regime": regime_name,
                        "mode": mode,
                        "seed": seed,
                        "checkpoint": str(EQ_CKPTS[seed]),
                        "window": [5, 104],
                        "elapsed_sec": float(time.perf_counter() - t0),
                        "speckle_stats": get_speckle_stats(),
                        "handover_telemetry": summarize_handover_telemetry(ep_raw_results),
                        "episodes": ep_records,
                    }
                    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
                    chronicle.log_info(
                        f"[Suite5 EQ] {regime_name:14s} | {mode:12s} | s{seed:4d} | "
                        f"Succ@104={succ:5.1f}% | EE@104={ee104:.2f}cm | Rot@104={rot104:.4f} ({doc['elapsed_sec']:.1f}s)"
                    )
    finally:
        if unity_env is not None:
            unity_env.close()

    # Aggregate & compare paired against SPWM Suite 5
    rng = np.random.default_rng(42)
    eq_conditions: Dict[str, Any] = {}
    spwm_conditions: Dict[str, Any] = {}
    paired_vs_spwm: Dict[str, Any] = {}

    for regime_name, _ in REGIMES:
        eq_conditions[regime_name] = {}
        spwm_conditions[regime_name] = {}
        paired_vs_spwm[regime_name] = {}
        for mode in MODES:
            eq_docs = [
                json.loads((out_dir / f"deep_gru_eq_s_{regime_name}_{mode}_seed{s}.json").read_text(encoding="utf-8"))
                for s in SEEDS
            ]
            spwm_docs = [
                json.loads((spwm_dir / f"spwm_sa_{regime_name}_{mode}_seed{s}.json").read_text(encoding="utf-8"))
                for s in SEEDS
            ]
            eq_conditions[regime_name][mode] = _aggregate_condition(eq_docs)
            spwm_conditions[regime_name][mode] = _aggregate_condition(spwm_docs)
            paired_vs_spwm[regime_name][mode] = _compare_modes(spwm_docs, eq_docs, rng)

    summary = {
        "protocol": "Suite 5 100-step [5, 104], Test [3600, 3699], N=300 pooled/condition",
        "elapsed_sec": float(time.perf_counter() - t0_all),
        "deep_gru_eq_s": eq_conditions,
        "spwm_sa": spwm_conditions,
        "paired_spwm_sa_vs_deep_gru_eq_s": paired_vs_spwm,
    }
    (out_dir / "equalized_suite5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    chronicle.log_success(f"Suite 5 equalized DeepGRU evaluation complete in {summary['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
