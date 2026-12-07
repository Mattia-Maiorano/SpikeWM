"""Evaluate equalized DeepGRU (model_best_s.pt) on Phase 3B OOD & Filter-OFF regimes.

Reuses SpikeWM (CW->SA) and original DeepGRU episodes from results/unity_pil/phase3b_tables_2_3_4_5/
and nominal episodes from results/unity_pil/equalized_baselines_n300/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import chronicle
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.eval.benchmark_mppi_control import load_trajectory_metadata
from scripts.eval.run_phase3b_tables_2_3_4_5 import (
    SEEDS,
    _compare_paired,
    _load_pil_model,
    _run_or_load_episodes,
    _summarize_eps,
)
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.models.kinematics import DifferentiableForwardKinematics


EQ_DEEP_GRU_CKPTS: Dict[int, Path] = {
    s: Path(f"results/baselines_equalized/seed_{s}/deep_gru/model_best_s.pt") for s in SEEDS
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate equalized DeepGRU on Phase 3B OOD regimes.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="results/unity_pil/equalized_phase3b_ood")
    parser.add_argument("--phase3b-dir", type=str, default="results/unity_pil/phase3b_tables_2_3_4_5")
    parser.add_argument("--eq-nom-dir", type=str, default="results/unity_pil/equalized_baselines_n300")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phase3b_dir = Path(args.phase3b_dir)
    eq_nom_dir = Path(args.eq_nom_dir)

    dataset_dir = Path("sim/ExportedTrajectories")
    cfg = ExperimentConfig.load("configs/train_m1.yaml")
    fk = DifferentiableForwardKinematics().to(device)

    test_ids = list(range(3600, 3700))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    test_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}

    ood_regimes = [
        ("noise_1pct", 1.0, None, 0.010),
        ("payload_4_80kg", 1.0, 4.80, 0.0),
        ("drift_0_80x", 0.80, None, 0.0),
        ("drift_1_20x", 1.20, None, 0.0),
    ]

    eq_eps: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] = {
        "deep_gru_eq_s_tr": {"nominal": {}},
        "deep_gru_eq_s_ol": {"nominal": {}},
    }
    for s in SEEDS:
        eq_eps["deep_gru_eq_s_tr"]["nominal"][s] = json.loads(
            (eq_nom_dir / f"deep_gru_eq_s_trust_region_seed{s}.json").read_text(encoding="utf-8")
        )["episodes"]
        eq_eps["deep_gru_eq_s_ol"]["nominal"][s] = json.loads(
            (eq_nom_dir / f"deep_gru_eq_s_open_loop_seed{s}.json").read_text(encoding="utf-8")
        )["episodes"]

    eq_filter_off_eps: Dict[int, List[Dict[str, Any]]] = {}

    with UnityClosedLoopEnv(
        port=args.unity_port,
        launch_unity=(args.unity_port == 0),
        use_compute_shader=True,
    ) as unity_env:
        unity_env.reset(3600, warmup_steps=35, return_warmup_events=False)

        for s in SEEDS:
            model, ctrl = _load_pil_model("deep_gru", EQ_DEEP_GRU_CKPTS[s], cfg, fk, device)

            for mode in ("trust_region", "open_loop"):
                row_key = f"deep_gru_eq_s_{'tr' if mode == 'trust_region' else 'ol'}"
                for r_name, fric, mass_ov, noise_p in ood_regimes:
                    if r_name not in eq_eps[row_key]:
                        eq_eps[row_key][r_name] = {}
                    save_p = out_dir / "table4_ood" / f"{row_key}_{r_name}_seed{s}.json"
                    eps, fstats = _run_or_load_episodes(
                        save_p,
                        model,
                        ctrl,
                        fk,
                        test_ds,
                        test_meta,
                        unity_env,
                        device,
                        s,
                        mode,
                        use_lookahead=True,
                        friction_scale=fric,
                        payload_mass_override=mass_ov,
                        event_noise_prob=noise_p,
                        filter_enabled=True,
                        meta_tag={
                            "table": "table4_eq",
                            "row": row_key,
                            "regime": r_name,
                            "checkpoint": str(EQ_DEEP_GRU_CKPTS[s]),
                        },
                    )
                    eq_eps[row_key][r_name][s] = eps
                    sm = _summarize_eps(eps)
                    chronicle.log_info(
                        f"  [Table IV EQ] {row_key:16s} | {r_name:14s} | s{s:4d} | "
                        f"Succ={sm['success_pct']:5.1f}% | Min={sm['min_err_cm']:.2f}cm | "
                        f"Term={sm['term_err_cm']:.2f}cm | Rot={sm['rot_rad']:.4f} | Filt={fstats['activation_rate_pct']:.2f}%"
                    )

            save_t5 = out_dir / "table5_filter_off" / f"deep_gru_eq_s_tr_noise_1pct_filter_off_seed{s}.json"
            eps_off, _ = _run_or_load_episodes(
                save_t5,
                model,
                ctrl,
                fk,
                test_ds,
                test_meta,
                unity_env,
                device,
                s,
                "trust_region",
                use_lookahead=True,
                friction_scale=1.0,
                payload_mass_override=None,
                event_noise_prob=0.010,
                filter_enabled=False,
                meta_tag={"table": "table5_eq", "arch": "deep_gru_eq_s", "mode": "trust_region", "filter": False},
            )
            eq_filter_off_eps[s] = eps_off
            sm_off = _summarize_eps(eps_off)
            chronicle.log_info(
                f"  [Table V EQ OFF] deep_gru_eq_s_tr | noise_1pct | s{s:4d} | "
                f"Succ={sm_off['success_pct']:5.1f}% | Min={sm_off['min_err_cm']:.2f}cm | Term={sm_off['term_err_cm']:.2f}cm"
            )

    # Aggregate & compare paired against SPWM (CW->SA) and original DeepGRU
    rng = np.random.default_rng(42)
    regime_names = ["nominal", "noise_1pct", "payload_4_80kg", "drift_0_80x", "drift_1_20x"]
    table4_summary: Dict[str, Any] = {}
    paired_vs_spwm: Dict[str, Any] = {}
    paired_vs_orig_dgru: Dict[str, Any] = {}

    for row_key in ("deep_gru_eq_s_tr", "deep_gru_eq_s_ol"):
        table4_summary[row_key] = {}
        for r_name in regime_names:
            pooled = [ep for s in SEEDS for ep in eq_eps[row_key][r_name][s]]
            table4_summary[row_key][r_name] = _summarize_eps(pooled)

    for r_name in regime_names:
        eq_tr = [ep for s in SEEDS for ep in eq_eps["deep_gru_eq_s_tr"][r_name][s]]
        if r_name == "nominal":
            spwm_tr = [
                ep
                for s in SEEDS
                for ep in json.loads(
                    (Path("results/unity_pil/phase3a_nominal_n300") / f"spwm_sa_trust_region_seed{s}.json").read_text()
                )["episodes"]
            ]
            dgru_orig_tr = [
                ep
                for s in SEEDS
                for ep in json.loads(
                    (Path("results/unity_pil/phase3a_nominal_n300") / f"deep_gru_trust_region_seed{s}.json").read_text()
                )["episodes"]
            ]
        else:
            spwm_tr = [
                ep
                for s in SEEDS
                for ep in json.loads(
                    (phase3b_dir / "table4_ood" / f"spwm_sa_tr_{r_name}_seed{s}.json").read_text()
                )["episodes"]
            ]
            dgru_orig_tr = [
                ep
                for s in SEEDS
                for ep in json.loads(
                    (phase3b_dir / "table4_ood" / f"deep_gru_tr_{r_name}_seed{s}.json").read_text()
                )["episodes"]
            ]
        paired_vs_spwm[r_name] = _compare_paired(spwm_tr, eq_tr, rng)
        paired_vs_orig_dgru[r_name] = _compare_paired(eq_tr, dgru_orig_tr, rng)

    pooled_off = [ep for s in SEEDS for ep in eq_filter_off_eps[s]]
    summary_doc = {
        "elapsed_sec": float(time.perf_counter() - t0),
        "table4_eq_summary": table4_summary,
        "table5_eq_filter_off": _summarize_eps(pooled_off),
        "paired_spwm_sa_tr_vs_deep_gru_eq_s_tr": paired_vs_spwm,
        "paired_deep_gru_eq_s_tr_vs_deep_gru_orig_tr": paired_vs_orig_dgru,
    }
    (out_dir / "equalized_ood_summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    chronicle.log_success(f"Equalized Phase 3B OOD evaluation complete in {summary_doc['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
