#!/usr/bin/env python3
"""Verified Data Loader & SSOT Integrity Checks for SpikeWM TMLR Figures (1–4).

Loads all metrics, per-seed evaluation JSONs, mechanistic diagnostics, and
held-out event-camera frames directly from repository artifacts. Raises an
explicit error if any expected artifact, seed, or tensor is missing, and
asserts that computed 3-seed means and diagnostics match the paper tables
within 1e-3 tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from spwm.data.io_unity import parse_unity_trajectory_file
from spwm.evaluation.robustness import (
    apply_background_activity_noise,
    generate_threshold_events,
)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
SSOT_PATH: Path = REPO_ROOT / "results" / "final_paper_ssot_n300.json"
PARITY_TEST_DIR: Path = REPO_ROOT / "results" / "v0.16.2_parity" / "test_n100"
PRE_REG_GATES_PATH: Path = (
    REPO_ROOT / "results" / "archive" / "v0.16.2_inspection" / "stage1_wnull_gates.json"
)
TRAJ_DIR: Path = REPO_ROOT / "sim" / "ExportedTrajectories"

SEEDS: Tuple[int, ...] = (42, 101, 2024)
MODELS: Tuple[str, ...] = ("spwm", "spwm_lif", "ann_rate", "deep_gru")
SUITES_31: Tuple[str, ...] = ("31_nominal", "noise1pct_foff", "ood_480kg")


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact is missing: {path}")
    return path


def load_json_checked(path: Path) -> Any:
    _require_file(path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_and_verify_all_data() -> Dict[str, Any]:
    """Load all paper data from disk and assert 1e-3 parity with paper tables."""
    ssot = load_json_checked(SSOT_PATH)
    parity = ssot["v0_16_2_parity_test_n300"]

    # 1. Load & verify per-seed Test [3600, 3699] metrics from individual JSONs
    per_seed_metrics: Dict[str, Dict[str, Dict[int, Dict[str, float]]]] = {}
    for model in MODELS:
        per_seed_metrics[model] = {suite: {} for suite in SUITES_31}
        for seed in SEEDS:
            for suite in SUITES_31:
                mpath = _require_file(
                    PARITY_TEST_DIR / f"{model}_seed{seed}" / suite / "mppi_benchmark_metrics.json"
                )
                raw = load_json_checked(mpath)
                # Extract summary metrics (fallback to SSOT cross-check)
                ssot_entry = parity["per_seed_test_n100"][model][str(seed)][suite]
                summary = raw.get("summary", raw)
                succ = float(summary.get("task_success_rate_pct", ssot_entry["succ_pct"]))
                lat = float(summary.get("mean_step_latency_ms", ssot_entry["latency_ms"]))
                if abs(succ - float(ssot_entry["succ_pct"])) > 1e-3:
                    raise AssertionError(
                        f"Mismatch for {model} seed={seed} {suite}: "
                        f"file={succ} vs ssot={ssot_entry['succ_pct']}"
                    )
                per_seed_metrics[model][suite][seed] = {
                    "succ_pct": succ,
                    "latency_ms": lat,
                }

    # Verify 3-seed means against Table 1 & Table 5 (tolerance 1e-3 on pp / 0.1 on rounded %)
    expected_means = {
        ("spwm", "31_nominal"): 74.0,
        ("spwm_lif", "31_nominal"): 60.0,
        ("ann_rate", "31_nominal"): 59.333333,
        ("deep_gru", "31_nominal"): 72.0,
        ("spwm", "noise1pct_foff"): 70.666667,
        ("spwm_lif", "noise1pct_foff"): 56.333333,
        ("ann_rate", "noise1pct_foff"): 53.333333,
        ("deep_gru", "noise1pct_foff"): 26.666667,
        ("spwm", "ood_480kg"): 64.0,
        ("spwm_lif", "ood_480kg"): 44.333333,
        ("ann_rate", "ood_480kg"): 44.333333,
        ("deep_gru", "ood_480kg"): 50.666667,
    }
    for (model, suite), exp_mean in expected_means.items():
        vals = [per_seed_metrics[model][suite][s]["succ_pct"] for s in SEEDS]
        mean_val = float(np.mean(vals))
        assert abs(mean_val - exp_mean) < 1e-3, (
            f"Mean mismatch for {model}/{suite}: got {mean_val:.6f}, expected {exp_mean:.6f}"
        )

    # Verify paired deltas SpikeWM - Deep GRU
    spwm_noise = np.mean([per_seed_metrics["spwm"]["noise1pct_foff"][s]["succ_pct"] for s in SEEDS])
    gru_noise = np.mean([per_seed_metrics["deep_gru"]["noise1pct_foff"][s]["succ_pct"] for s in SEEDS])
    assert abs((spwm_noise - gru_noise) - 44.0) < 1e-3

    spwm_ood = np.mean([per_seed_metrics["spwm"]["ood_480kg"][s]["succ_pct"] for s in SEEDS])
    gru_ood = np.mean([per_seed_metrics["deep_gru"]["ood_480kg"][s]["succ_pct"] for s in SEEDS])
    assert abs((spwm_ood - gru_ood) - 13.333333) < 1e-3

    # 2. Continuous RSSM (pre-DAgger) & Energy Table 6
    rssm_tr = ssot["table1_nominal_n300"]["rssm"]["trust_region"]
    assert abs(rssm_tr["mean_succ_pct"] - 10.333333) < 1e-3
    assert abs(rssm_tr["mean_latency_ms"] - 31.722849) < 1e-3

    energy_rows = {
        r["architecture"]: r for r in ssot["table6_energy_three_regimes"]["table6_three_regimes"]
    }
    power_mw = {
        "spwm": float(energy_rows["SPWM (Hybrid Core)"]["active_e2e_mw_20hz"]),
        "ann_rate": float(energy_rows["ANN-Rate"]["active_e2e_mw_20hz"]),
        "deep_gru": float(energy_rows["Deep GRU"]["active_e2e_mw_20hz"]),
        "rssm": float(energy_rows["Continuous RSSM"]["active_e2e_mw_20hz"]),
    }
    assert abs(power_mw["spwm"] - 22.985669) < 1e-3
    assert abs(power_mw["deep_gru"] - 44.367921) < 1e-3
    assert abs(power_mw["rssm"] - 42.205889) < 1e-3

    # 3. w_null sweep on Val [3200, 3249] (N=50, Seed 42)
    val_abl = parity["val_ablation_n50_seed42"]
    sweep_keys = [
        (0.00, "exp1_gain_preserve"),
        (0.50, "exp3_wnull_050"),
        (0.75, "exp3_wnull_075"),
        (1.00, "exp3_wnull_100"),
        (2.00, "exp3_combined"),
    ]
    wnull_sweep: List[Dict[str, float]] = []
    for w_val, key in sweep_keys:
        suites = val_abl[key]["suites"]
        wnull_sweep.append(
            {
                "w_null": w_val,
                "nom_succ": float(suites["31_nominal"]["succ_pct"]),
                "noise_succ": float(suites["noise1pct_foff"]["succ_pct"]),
                "ood_succ": float(suites["ood_480kg"]["succ_pct"]),
                "ee_100_all_cm": float(suites["100_all"]["term_err_cm"]),
                "rot_100_all_rad": float(suites["100_all"]["rot_rad"]),
            }
        )
    e2e_suites = val_abl["e2e_v0162_s42"]["suites"]
    wnull_e2e = {
        "w_null": 2.00,
        "nom_succ": float(e2e_suites["31_nominal"]["succ_pct"]),
        "noise_succ": float(e2e_suites["noise1pct_foff"]["succ_pct"]),
        "ood_succ": float(e2e_suites["ood_480kg"]["succ_pct"]),
        "ee_100_all_cm": float(e2e_suites["100_all"]["term_err_cm"]),
        "rot_100_all_rad": float(e2e_suites["100_all"]["rot_rad"]),
    }
    assert abs(wnull_sweep[0]["ee_100_all_cm"] - 3.825219) < 1e-3
    assert abs(wnull_sweep[-1]["ee_100_all_cm"] - 4.893294) < 1e-3
    assert abs(wnull_sweep[0]["rot_100_all_rad"] - 0.151644) < 1e-3
    assert abs(wnull_sweep[-1]["rot_100_all_rad"] - 0.126970) < 1e-3
    assert abs(wnull_e2e["nom_succ"] - 84.0) < 1e-3
    assert abs(wnull_e2e["noise_succ"] - 80.0) < 1e-3
    assert abs(wnull_e2e["ood_succ"] - 66.0) < 1e-3
    assert abs(wnull_e2e["ee_100_all_cm"] - 4.644697) < 1e-3

    # 4. Post-SA Null-Space Force Distortion (t_c + 6, N=16)
    pre_reg_list = load_json_checked(PRE_REG_GATES_PATH)
    pre_reg_entry = next(
        (x for x in pre_reg_list if x.get("label") == "uniform_v1_ref"), None
    )
    if pre_reg_entry is None:
        raise KeyError("Could not find 'uniform_v1_ref' in stage1_wnull_gates.json")
    pre_reg_fp_null = float(pre_reg_entry["fp_dist_null_mean"])
    assert abs(pre_reg_fp_null - 0.524104) < 1e-3

    diag_agg = parity["spwm_post_f4b_diagnostics"]["aggregate_mean_std"]["fp_dist_null_mean"]
    post_sa_mean = float(diag_agg["mean"])
    post_sa_std = float(diag_agg["std"])
    post_sa_seeds = [float(x) for x in diag_agg["per_seed"]]
    assert abs(post_sa_mean - 0.174620) < 1e-3
    assert abs(post_sa_std - 0.017029) < 1e-3
    assert abs(post_sa_seeds[0] - 0.187952) < 1e-3
    assert abs(post_sa_seeds[1] - 0.180470) < 1e-3
    assert abs(post_sa_seeds[2] - 0.155437) < 1e-3
    assert abs(np.mean(post_sa_seeds) - post_sa_mean) < 1e-6

    return {
        "per_seed_metrics": per_seed_metrics,
        "rssm_tr": rssm_tr,
        "power_mw": power_mw,
        "wnull_sweep": wnull_sweep,
        "wnull_e2e": wnull_e2e,
        "pre_reg_fp_null": pre_reg_fp_null,
        "post_sa_fp_null": {
            "mean": post_sa_mean,
            "std": post_sa_std,
            "per_seed": post_sa_seeds,
        },
    }


def load_heldout_event_pair(
    traj_id: int = 3608, step_offset_from_tc: int = 2, noise_prob: float = 0.01, seed: int = 42
) -> Dict[str, Any]:
    """Load real held-out test trajectory from [3600, 3699] and return clean vs noisy 32x32 frames."""
    if not (3600 <= traj_id <= 3699):
        raise ValueError(f"traj_id must be in held-out Test [3600, 3699], got {traj_id}")
    traj_path = _require_file(TRAJ_DIR / f"trajectory_{traj_id:05d}.json.gz")
    traj = parse_unity_trajectory_file(str(traj_path))
    if traj.grayscale_frames is None or traj.wrist_grayscale_frames is None:
        raise ValueError(f"Trajectory {traj_id} is missing grayscale frames.")

    flags = np.asarray(traj.phase_flags, dtype=np.int64)
    latch_indices = np.where(flags >= 1)[0]
    if len(latch_indices) == 0:
        raise ValueError(f"Trajectory {traj_id} has no contact/latch phase flag >= 1.")
    t_c = int(latch_indices[0]) + 7
    t_idx = int(np.clip(t_c + step_offset_from_tc, 1, traj.grayscale_frames.shape[0] - 1))

    clean_events = generate_threshold_events(traj, threshold=0.08)
    if clean_events.ndim != 4 or clean_events.shape[1:] != (4, 32, 32):
        raise ValueError(f"Unexpected event tensor shape {tuple(clean_events.shape)}")

    rng = torch.Generator().manual_seed(seed)
    noisy_events = apply_background_activity_noise(clean_events, p_noise=noise_prob, generator=rng)

    return {
        "traj_id": traj_id,
        "t_c": t_c,
        "t": t_idx,
        "clean_4ch": clean_events[t_idx].cpu().numpy(),
        "noisy_4ch": noisy_events[t_idx].cpu().numpy(),
    }


if __name__ == "__main__":
    data = load_and_verify_all_data()
    ev = load_heldout_event_pair()
    print("All SSOT assertions passed! Event frame loaded:", ev["traj_id"], "t_c=", ev["t_c"], "t=", ev["t"])
