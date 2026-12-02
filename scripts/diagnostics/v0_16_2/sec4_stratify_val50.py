"""Section 4 (Parts 1 & 2) + Terminal XYZ Audit on Val [3200, 3249] from existing official N=50 JSONs."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import create_dataloaders_from_config

OUT_DIR = Path(__file__).resolve().parent

METRICS_PATHS = {
    "uniform_v1": ROOT / "results/archive/suite5_diagnostics/official_val_n50/100all_v1_spwm_sa/mppi_benchmark_metrics.json",
    "deep_gru_eq_s": ROOT / "results/archive/suite5_diagnostics/official_val_n50/100all_deep_gru_eq_s/mppi_benchmark_metrics.json",
    "pil_dagger_v1": ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/eval_spwm_pil_dagger/100_all/mppi_benchmark_metrics.json",
    "pil_dagger_v3": ROOT / "results/archive/suite5_diagnostics/pil_dagger_v0.16.1_refused/eval_spwm_pil_dagger_v3/100_all/mppi_benchmark_metrics.json",
}


def mass_tier(m: float) -> str:
    if m < 1.2:
        return "Low"
    if m < 2.8:
        return "Mid"
    return "High"


def load_val_contact_steps() -> dict[int, int]:
    cfg = ExperimentConfig.load(ROOT / "configs/train_m1.yaml")
    dls = create_dataloaders_from_config(cfg, batch_size=1, cache_data=False, weighted_sampling=False)
    val_ds = dls["val"].dataset
    tc_map: dict[int, int] = {}
    for i in range(len(val_ds)):
        sample = val_ds[i]
        tid = int(sample["trajectory_id"])
        if 3200 <= tid <= 3249:
            pf = sample["phase_flags"]
            p1 = np.where(pf.numpy() == 1)[0]
            tc = int(p1[0]) + 7 if len(p1) > 0 else 30
            tc_map[tid] = tc
        if len(tc_map) >= 50:
            break
    return tc_map


def main() -> None:
    tc_map = load_val_contact_steps()
    print(f"Loaded contact steps for {len(tc_map)} Val trajectories (min t_c={min(tc_map.values())}, max t_c={max(tc_map.values())})")

    models_ep: dict[str, dict[int, dict]] = {}
    for name, path in METRICS_PATHS.items():
        with open(path) as f:
            d = json.load(f)
        models_ep[name] = {int(ep["trajectory_id"]): ep for ep in d["episodes"]}

    tids = sorted(models_ep["uniform_v1"].keys())
    assert len(tids) == 50

    summary: dict = {"models": {}, "stratification": {}, "correlations": {}, "per_episode": []}

    print("\n=== 1. Distribution & Terminal XYZ Error (cm) on Val [3200..3249] ===")
    for name in METRICS_PATHS:
        eps = [models_ep[name][t] for t in tids]
        ee = np.array([e["terminal_placement_error_cm"] for e in eps])
        xyz = np.array([(np.array(e["final_ee_pos"]) - np.array(e["target_pos"])) * 100.0 for e in eps])
        latched = np.array([bool(e.get("payload_attached", True)) for e in eps])
        flips = np.array([float(e.get("direction_flips", 0.0)) for e in eps])
        summary["models"][name] = {
            "ee_mean_cm": float(ee.mean()),
            "ee_median_cm": float(np.median(ee)),
            "ee_std_cm": float(ee.std()),
            "ee_min_cm": float(ee.min()),
            "ee_p25_cm": float(np.percentile(ee, 25)),
            "ee_p75_cm": float(np.percentile(ee, 75)),
            "ee_max_cm": float(ee.max()),
            "xyz_mean_cm": [float(x) for x in xyz.mean(axis=0)],
            "xyz_abs_mean_cm": [float(x) for x in np.abs(xyz).mean(axis=0)],
            "xyz_std_cm": [float(x) for x in xyz.std(axis=0)],
            "xy_norm_mean_cm": float(np.linalg.norm(xyz[:, :2], axis=1).mean()),
            "z_mean_cm": float(xyz[:, 2].mean()),
            "z_abs_mean_cm": float(np.abs(xyz[:, 2]).mean()),
            "latch_rate_pct": float(latched.mean() * 100.0),
            "flips_mean": float(flips.mean()),
        }
        m = summary["models"][name]
        print(
            f"{name:15s} | EE@104={m['ee_mean_cm']:.2f}±{m['ee_std_cm']:.2f} cm "
            f"(med={m['ee_median_cm']:.2f}, [{m['ee_min_cm']:.2f}, {m['ee_max_cm']:.2f}]) | "
            f"dXYZ=({m['xyz_mean_cm'][0]:+.2f}, {m['xyz_mean_cm'][1]:+.2f}, {m['xyz_mean_cm'][2]:+.2f}) cm | "
            f"|dXY|={m['xy_norm_mean_cm']:.2f}, |dZ|={m['z_abs_mean_cm']:.2f} | flips={m['flips_mean']:.1f}"
        )

    # Build per-episode table
    v1_ee = []
    gru_ee = []
    diff_ee = []
    tcs = []
    masses = []
    strata_v1 = defaultdict(list)
    strata_diff = defaultdict(list)
    mass_v1 = defaultdict(list)
    shape_v1 = defaultdict(list)
    elev_v1 = defaultdict(list)

    for tid in tids:
        e_v1 = models_ep["uniform_v1"][tid]
        e_gru = models_ep["deep_gru_eq_s"][tid]
        e_p1 = models_ep["pil_dagger_v1"][tid]
        tc = tc_map[tid]
        m_val = float(e_v1["payload_mass"])
        mt = mass_tier(m_val)
        sh = str(e_v1["payload_shape"])
        el = str(e_v1["elevation_plane"])
        st = f"{mt}_{sh}"

        ee1 = float(e_v1["terminal_placement_error_cm"])
        eeg = float(e_gru["terminal_placement_error_cm"])
        eep1 = float(e_p1["terminal_placement_error_cm"])
        d_ee = ee1 - eeg

        v1_ee.append(ee1)
        gru_ee.append(eeg)
        diff_ee.append(d_ee)
        tcs.append(tc)
        masses.append(m_val)

        strata_v1[st].append(ee1)
        strata_diff[st].append(d_ee)
        mass_v1[mt].append(ee1)
        shape_v1[sh].append(ee1)
        elev_v1[el].append(ee1)

        dxyz_v1 = (np.array(e_v1["final_ee_pos"]) - np.array(e_v1["target_pos"])) * 100.0
        summary["per_episode"].append({
            "trajectory_id": tid,
            "t_c": tc,
            "pre_contact_dur": tc - 5,
            "post_contact_dur": 104 - tc,
            "payload_mass": m_val,
            "mass_tier": mt,
            "payload_shape": sh,
            "stratum": st,
            "elevation_plane": el,
            "v1_ee104_cm": ee1,
            "gru_ee104_cm": eeg,
            "pil_v1_ee104_cm": eep1,
            "v1_minus_gru_cm": d_ee,
            "v1_dxyz_cm": [float(x) for x in dxyz_v1],
        })

    print("\n=== 2. Object Stratum Breakdown (uniform_v1 EE@104 and v1 - deep_gru_eq_s) ===")
    for st in sorted(strata_v1.keys()):
        arr = np.array(strata_v1[st])
        darr = np.array(strata_diff[st])
        summary["stratification"][st] = {
            "n": len(arr),
            "v1_mean_cm": float(arr.mean()),
            "v1_std_cm": float(arr.std()),
            "v1_minus_gru_mean_cm": float(darr.mean()),
        }
        print(f"  {st:24s} (n={len(arr):2d}) | v1={arr.mean():.2f}±{arr.std():.2f} cm | v1-gru={darr.mean():+.2f} cm")

    print("\n--- By Mass Tier ---")
    for mt in ["Low", "Mid", "High"]:
        arr = np.array(mass_v1[mt])
        print(f"  {mt:6s} (n={len(arr):2d}) | v1={arr.mean():.2f}±{arr.std():.2f} cm")

    print("\n--- By Shape ---")
    for sh in sorted(shape_v1.keys()):
        arr = np.array(shape_v1[sh])
        print(f"  {sh:18s} (n={len(arr):2d}) | v1={arr.mean():.2f}±{arr.std():.2f} cm")

    print("\n--- By Elevation Plane ---")
    for el in sorted(elev_v1.keys()):
        arr = np.array(elev_v1[el])
        print(f"  {el:10s} (n={len(arr):2d}) | v1={arr.mean():.2f}±{arr.std():.2f} cm")

    print("\n=== 3. Correlations ===")
    v1_ee = np.array(v1_ee)
    diff_ee = np.array(diff_ee)
    tcs = np.array(tcs, dtype=float)
    post_dur = 104.0 - tcs
    masses = np.array(masses)

    for label, x in [("t_c (approach dur)", tcs), ("104 - t_c (transport dur)", post_dur), ("payload_mass", masses)]:
        r_v1, p_v1 = stats.pearsonr(x, v1_ee)
        rho_v1, sp_v1 = stats.spearmanr(x, v1_ee)
        r_d, p_d = stats.pearsonr(x, diff_ee)
        rho_d, sp_d = stats.spearmanr(x, diff_ee)
        summary["correlations"][label] = {
            "v1_pearson_r": float(r_v1), "v1_pearson_p": float(p_v1),
            "v1_spearman_rho": float(rho_v1), "v1_spearman_p": float(sp_v1),
            "diff_pearson_r": float(r_d), "diff_pearson_p": float(p_d),
            "diff_spearman_rho": float(rho_d), "diff_spearman_p": float(sp_d),
        }
        print(
            f"  {label:26s} | v1: r={r_v1:+.3f} (p={p_v1:.3g}), rho={rho_v1:+.3f} (p={sp_v1:.3g}) | "
            f"v1-gru: r={r_d:+.3f} (p={p_d:.3g}), rho={rho_d:+.3f} (p={sp_d:.3g})"
        )

    out_path = OUT_DIR / "sec4_stratify_val50.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
