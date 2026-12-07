"""Evaluate equalized DeepGRU and ContinuousRSSM baselines in Unity PhysX 4 PIL.

Follows the exact Phase 3A nominal protocol on Test [3600, 3699] (N=100/seed, N=300 pooled)
and compares paired McNemar / Wilcoxon against SPWM (CW->SA) and the original baselines.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import chronicle
from experiments.eval.benchmark_mppi_control import (
    load_trajectory_metadata,
    run_episode,
)
from scripts.eval.run_phase3a_nominal_n300 import (
    SEEDS,
    _compare_paired,
    _compute_failure_breakdown,
    _load_model,
    _summarize_eps,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import reset_speckle_stats


EQUALIZED_CKPTS: Dict[str, Dict[int, Path]] = {
    "deep_gru_eq_s": {
        s: Path(f"results/baselines_equalized/seed_{s}/deep_gru/model_best_s.pt") for s in SEEDS
    },
    "deep_gru_eq_v": {
        s: Path(f"results/baselines_equalized/seed_{s}/deep_gru/model.pt") for s in SEEDS
    },
    "rssm_eq_s": {
        s: Path(f"results/baselines_equalized/seed_{s}/continuous_rssm/model_best_s.pt") for s in SEEDS
    },
}

ARCH_FAMILY: Dict[str, str] = {
    "deep_gru_eq_s": "deep_gru",
    "deep_gru_eq_v": "deep_gru",
    "rssm_eq_s": "rssm",
}


def _load_phase3a_eps(phase3a_dir: Path, arch_key: str, mode: str) -> List[Dict[str, Any]]:
    pooled: List[Dict[str, Any]] = []
    for seed in SEEDS:
        p = phase3a_dir / f"{arch_key}_{mode}_seed{seed}.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        pooled.extend(doc["episodes"])
    return pooled


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate equalized baselines in Unity PhysX 4 PIL.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="results/unity_pil/equalized_baselines_n300")
    parser.add_argument("--phase3a-dir", type=str, default="results/unity_pil/phase3a_nominal_n300")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phase3a_dir = Path(args.phase3a_dir)

    dataset_dir = Path("sim/ExportedTrajectories")
    cfg = ExperimentConfig.load("configs/train_m1.yaml")
    fk = DifferentiableForwardKinematics().to(device)

    test_ids = list(range(3600, 3700))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    test_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}

    modes = ("open_loop", "ungated", "trust_region")
    all_eps: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] = {
        k: {m: {} for m in modes} for k in EQUALIZED_CKPTS
    }

    reset_speckle_stats()

    with UnityClosedLoopEnv(
        port=args.unity_port,
        launch_unity=(args.unity_port == 0),
        use_compute_shader=True,
    ) as unity_env:
        unity_env.reset(3600, warmup_steps=35, return_warmup_events=False)

        for eq_key, ckpt_map in EQUALIZED_CKPTS.items():
            arch_family = ARCH_FAMILY[eq_key]
            for seed in SEEDS:
                ckpt_path = ckpt_map[seed]
                model, ctrl = _load_model(arch_family, ckpt_path, cfg, fk, device)

                for mode in modes:
                    out_file = out_dir / f"{eq_key}_{mode}_seed{seed}.json"
                    if out_file.exists():
                        doc = json.loads(out_file.read_text(encoding="utf-8"))
                        eps = doc["episodes"]
                        all_eps[eq_key][mode][seed] = eps
                        sm = _summarize_eps(eps)
                        chronicle.log_info(
                            f"  [Cache] {eq_key:14s} | {mode:12s} | s{seed:4d} | "
                            f"Succ={sm['success_pct']:5.1f}% | Latch={sm['latch_pct']:5.1f}% | "
                            f"Term={sm['term_err_cm']:.2f}cm | Rot={sm['rot_rad']:.4f}"
                        )
                        continue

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

                    all_eps[eq_key][mode][seed] = eps
                    out_file.write_text(
                        json.dumps(
                            {
                                "arch": eq_key,
                                "mode": mode,
                                "seed": seed,
                                "checkpoint": str(ckpt_path),
                                "episodes": eps,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    sm = _summarize_eps(eps)
                    chronicle.log_info(
                        f"  [Test]  {eq_key:14s} | {mode:12s} | s{seed:4d} | "
                        f"Succ={sm['success_pct']:5.1f}% | Latch={sm['latch_pct']:5.1f}% | "
                        f"Term={sm['term_err_cm']:.2f}cm | Rot={sm['rot_rad']:.4f}"
                    )

    pooled_summary: Dict[str, Any] = {}
    failure_breakdown: Dict[str, Any] = {}
    for eq_key in EQUALIZED_CKPTS:
        pooled_summary[eq_key] = {}
        failure_breakdown[eq_key] = {}
        for mode in modes:
            pooled = [ep for s in SEEDS for ep in all_eps[eq_key][mode][s]]
            pooled_summary[eq_key][mode] = _summarize_eps(pooled)
            failure_breakdown[eq_key][mode] = _compute_failure_breakdown(pooled, test_ds)

    rng = np.random.default_rng(42)
    paired_stats: Dict[str, Any] = {}
    spwm_tr = _load_phase3a_eps(phase3a_dir, "spwm_sa", "trust_region")
    dgru_orig_tr = _load_phase3a_eps(phase3a_dir, "deep_gru", "trust_region")
    rssm_orig_tr = _load_phase3a_eps(phase3a_dir, "rssm", "trust_region")

    for eq_key in EQUALIZED_CKPTS:
        eq_tr = [ep for s in SEEDS for ep in all_eps[eq_key]["trust_region"][s]]
        paired_stats[f"spwm_sa_tr_vs_{eq_key}_tr"] = _compare_paired(spwm_tr, eq_tr, rng)
        orig_ref = dgru_orig_tr if "deep_gru" in eq_key else rssm_orig_tr
        orig_name = "deep_gru_orig_tr" if "deep_gru" in eq_key else "rssm_orig_tr"
        paired_stats[f"{eq_key}_tr_vs_{orig_name}"] = _compare_paired(eq_tr, orig_ref, rng)

    summary_doc = {
        "protocol": "Unity PhysX 4 PIL, Test [3600, 3699] (N=100/seed, N=300 pooled), 1-to-1 equalized baselines",
        "elapsed_sec": float(time.perf_counter() - t0),
        "pooled_summary": pooled_summary,
        "failure_breakdown": failure_breakdown,
        "paired_stats": paired_stats,
    }
    (out_dir / "equalized_pil_summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    chronicle.log_success(f"Equalized PIL evaluation complete in {summary_doc['elapsed_sec']:.1f}s -> {out_dir / 'equalized_pil_summary.json'}")


if __name__ == "__main__":
    main()
