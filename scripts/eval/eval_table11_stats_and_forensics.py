"""Compute paired statistical significance tests, failure forensics, and complete tables for SpikeWM-v0.16.2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chronicle
import numpy as np
from scipy.stats import binomtest, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PARITY_DIR = REPO_ROOT / "results" / "v0.16.2_parity"
TEST_DIR = PARITY_DIR / "test_n100"
SSOT_PATH = REPO_ROOT / "results" / "final_paper_ssot_n300.json"

SEEDS = (42, 101, 2024)
SUITES = ("31_nominal", "noise1pct_foff", "ood_480kg", "100_all", "100_window")
ARCHS = (
    ("spwm", "SPWM (v0.16.2)"),
    ("spwm_lif", "SPWM-LIF (v0.16.2)"),
    ("ann_rate", "ANN-Rate (v0.16.2)"),
    ("deep_gru", "DeepGRU (eq_s, Train-only buffer)"),
)


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_episodes(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "per_episode" in data:
        return list(data["per_episode"])
    if "episodes" in data:
        return list(data["episodes"])
    if "per_episode_results" in data:
        return list(data["per_episode_results"])
    raise KeyError(f"No episode list found in JSON keys: {list(data.keys())}")


def _exact_mcnemar(a_bin: np.ndarray, b_bin: np.ndarray) -> Dict[str, Any]:
    if len(a_bin) != len(b_bin):
        raise ValueError(f"Mismatched lengths: {len(a_bin)} vs {len(b_bin)}")
    n = int(len(a_bin))
    n11 = int(np.sum((a_bin == 1) & (b_bin == 1)))
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    n00 = int(np.sum((a_bin == 0) & (b_bin == 0)))
    discordant = n10 + n01
    p_val = 1.0 if discordant == 0 else float(binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue)
    a_pct = 100.0 * float(np.mean(a_bin))
    b_pct = 100.0 * float(np.mean(b_bin))
    return {
        "n_total": n,
        "a_pct": a_pct,
        "b_pct": b_pct,
        "delta_pp": a_pct - b_pct,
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
    n_boot: int = 10_000,
) -> Dict[str, Any]:
    if len(a_vals) != len(b_vals):
        raise ValueError(f"Mismatched lengths: {len(a_vals)} vs {len(b_vals)}")
    diffs = a_vals - b_vals
    if np.allclose(diffs, 0.0):
        p_w = 1.0
    else:
        p_w = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "a_mean": float(np.mean(a_vals)),
        "b_mean": float(np.mean(b_vals)),
        "diff_mean": float(np.mean(diffs)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_wilcoxon": p_w,
    }


def _compare_paired(
    a_eps: List[Dict[str, Any]],
    b_eps: List[Dict[str, Any]],
    rng: np.random.Generator,
    include_latch: bool,
) -> Dict[str, Any]:
    if len(a_eps) != len(b_eps):
        raise ValueError(f"Episode count mismatch: {len(a_eps)} vs {len(b_eps)}")
    for ea, eb in zip(a_eps, b_eps):
        if int(ea["trajectory_id"]) != int(eb["trajectory_id"]):
            raise ValueError(f"Trajectory ID mismatch: {ea['trajectory_id']} vs {eb['trajectory_id']}")

    a_succ = np.array([1 if bool(e["grasp_success"]) else 0 for e in a_eps], dtype=np.int64)
    b_succ = np.array([1 if bool(e["grasp_success"]) else 0 for e in b_eps], dtype=np.int64)
    a_min = np.array([float(e["min_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_min = np.array([float(e["min_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_term = np.array([float(e["terminal_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_term = np.array([float(e["terminal_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_rot = np.array([float(e["final_rot_error_rad"]) for e in a_eps], dtype=np.float64)
    b_rot = np.array([float(e["final_rot_error_rad"]) for e in b_eps], dtype=np.float64)

    out: Dict[str, Any] = {
        "succ_mcnemar": _exact_mcnemar(a_succ, b_succ),
        "min_err_cm": _paired_wilcoxon_boot(a_min, b_min, rng),
        "term_err_cm": _paired_wilcoxon_boot(a_term, b_term, rng),
        "rot_rad": _paired_wilcoxon_boot(a_rot, b_rot, rng),
    }
    if include_latch:
        a_latch = np.array([1 if bool(e["payload_attached"]) else 0 for e in a_eps], dtype=np.int64)
        b_latch = np.array([1 if bool(e["payload_attached"]) else 0 for e in b_eps], dtype=np.int64)
        out["latch_mcnemar"] = _exact_mcnemar(a_latch, b_latch)
    return out


def _summarize_single_run(data: Dict[str, Any]) -> Dict[str, float]:
    om = data["overall_metrics"]
    if "per_episode" in data or "episodes" in data or "per_episode_results" in data:
        eps = _extract_episodes(data)
        succ = 100.0 * float(np.mean([1.0 if bool(e["grasp_success"]) else 0.0 for e in eps]))
        if "payload_attached" in eps[0]:
            latch = 100.0 * float(np.mean([1.0 if bool(e["payload_attached"]) else 0.0 for e in eps]))
        elif "prox_attach_rate_pct" in om:
            latch = float(om["prox_attach_rate_pct"])
        elif "payload_latch_rate_pct" in om:
            latch = float(om["payload_latch_rate_pct"])
        else:
            raise KeyError(f"No latch key found in overall_metrics: {list(om.keys())}")
        min_err = float(np.mean([float(e["min_placement_error_cm"]) for e in eps]))
        term_err = float(np.mean([float(e["terminal_placement_error_cm"]) for e in eps]))
        rot = float(np.mean([float(e["final_rot_error_rad"]) for e in eps]))
        flips = float(np.mean([float(e["direction_flips"]) for e in eps]))
        lat = float(np.mean([float(e["mean_latency_ms"]) for e in eps]))
        ddq = (
            float(np.mean([float(e["mean_joint_accel_rad_s2"]) for e in eps]))
            if "mean_joint_accel_rad_s2" in eps[0]
            else float("nan")
        )
        return {
            "succ_pct": succ,
            "latch_pct": latch,
            "min_err_cm": min_err,
            "term_err_cm": term_err,
            "rot_rad": rot,
            "flips": flips,
            "latency_ms": lat,
            "ddq": ddq,
        }

    # Summary-only Val OOD JSONs (ood_480kg_metrics.json)
    succ = float(om["grasp_success_rate_pct"]) if "grasp_success_rate_pct" in om else float(om["task_success_rate_pct"])
    latch = (
        float(om["prox_attach_rate_pct"])
        if "prox_attach_rate_pct" in om
        else (float(om["payload_latch_rate_pct"]) if "payload_latch_rate_pct" in om else None)
    )
    min_err = float(om["terminal_placement_accuracy_cm"]) if "terminal_placement_accuracy_cm" in om else float(om["mean_min_err_cm"])
    term_err = float(om["terminal_error_cm"]) if "terminal_error_cm" in om else float(om["mean_terminal_err_cm"])
    rot = float(om["mean_final_rot_error_rad"]) if "mean_final_rot_error_rad" in om else None
    flips = float(om["mean_direction_flips"]) if "mean_direction_flips" in om else None
    lat = (
        float(om["mppi_inference_latency_ms"])
        if "mppi_inference_latency_ms" in om
        else (float(om["mean_latency_ms"]) if "mean_latency_ms" in om else None)
    )
    return {
        "succ_pct": succ,
        "latch_pct": latch,
        "min_err_cm": min_err,
        "term_err_cm": term_err,
        "rot_rad": rot,
        "flips": flips,
        "latency_ms": lat,
        "ddq": None,
    }


def _compute_failure_forensics_n300(spwm_nom_eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact 4-criterion failure-mode breakdown on N=300 Test episodes."""
    total = len(spwm_nom_eps)
    passed = 0
    failed = 0
    no_latch = 0
    pos_ge_3cm = 0
    final_rot_ge_005rad = 0
    vel_fail = 0
    so3_only = 0

    for ep in spwm_nom_eps:
        if bool(ep["grasp_success"]):
            passed += 1
            continue
        failed += 1
        f_latch = not bool(ep["payload_attached"])
        steps = ep["step_errors_cm"]
        f_pos = any(float(x) >= 3.0 for x in steps[-3:])
        f_rot = float(ep["final_rot_error_rad"]) >= 0.05
        # Velocity failure is inferred directly when all other 3 criteria pass, or via terminal_angular_velocity >= 1.5
        f_vel = (not f_latch and not f_pos and not f_rot) or (float(ep["terminal_angular_velocity"]) >= 1.5)
        if f_latch:
            no_latch += 1
        if f_pos:
            pos_ge_3cm += 1
        if f_rot:
            final_rot_ge_005rad += 1
        if f_vel:
            vel_fail += 1
        if f_rot and not f_latch and not f_pos and not f_vel:
            so3_only += 1

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "no_latch": no_latch,
        "pos_ge_3cm": pos_ge_3cm,
        "final_rot_ge_005rad": final_rot_ge_005rad,
        "vel_fail": vel_fail,
        "so3_only": so3_only,
    }


def main() -> None:
    rng = np.random.default_rng(2026)

    # 1. Load all 60 held-out Test [3600, 3699] JSONs
    pooled_eps: Dict[str, Dict[str, List[Dict[str, Any]]]] = {a: {s: [] for s in SUITES} for a, _ in ARCHS}
    per_seed_table: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {
        a: {str(seed): {} for seed in SEEDS} for a, _ in ARCHS
    }
    for arch_key, _ in ARCHS:
        for seed in SEEDS:
            for suite in SUITES:
                jpath = TEST_DIR / f"{arch_key}_seed{seed}" / suite / "mppi_benchmark_metrics.json"
                data = _load_json(jpath)
                eps = _extract_episodes(data)
                if len(eps) != 100:
                    raise ValueError(f"Expected 100 episodes in {jpath}, got {len(eps)}")
                pooled_eps[arch_key][suite].extend(eps)
                per_seed_table[arch_key][str(seed)][suite] = _summarize_single_run(data)

    ssot = _load_json(SSOT_PATH)

    # 2. Load parity-clean ContinuousRSSM 31_nominal TR episodes (N=300 pooled) if present on disk
    rssm_pre_paths = [TEST_DIR / f"rssm_pre_dagger_seed{seed}" / "31_nominal" / "mppi_benchmark_metrics.json" for seed in SEEDS]
    rssm_eq_s_paths = [TEST_DIR / f"rssm_eq_s_seed{seed}" / "31_nominal" / "mppi_benchmark_metrics.json" for seed in SEEDS]
    rssm_pre_eps: List[Dict[str, Any]] = []
    rssm_eq_s_eps: List[Dict[str, Any]] = []
    if all(p.is_file() for p in rssm_pre_paths):
        for p in rssm_pre_paths:
            rssm_pre_eps.extend(_extract_episodes(_load_json(p)))
    if all(p.is_file() for p in rssm_eq_s_paths):
        for p in rssm_eq_s_paths:
            rssm_eq_s_eps.extend(_extract_episodes(_load_json(p)))

    # 3. Paired statistical significance tests across all 5 suites (N=300 pooled)
    paired_tests: Dict[str, Dict[str, Any]] = {}
    for suite in SUITES:
        include_latch = suite != "ood_480kg"
        paired_tests[suite] = {}
        for other_key in ("deep_gru", "spwm_lif", "ann_rate"):
            paired_tests[suite][f"spwm_vs_{other_key}"] = _compare_paired(
                pooled_eps["spwm"][suite],
                pooled_eps[other_key][suite],
                rng,
                include_latch=include_latch,
            )
    if rssm_pre_eps:
        paired_tests["31_nominal"]["spwm_vs_rssm_pre_dagger"] = _compare_paired(
            pooled_eps["spwm"]["31_nominal"], rssm_pre_eps, rng, include_latch=True
        )
    else:
        paired_tests["31_nominal"]["spwm_vs_rssm_pre_dagger"] = ssot["v0_16_2_parity_test_n300"]["paired_tests_n300"]["31_nominal"]["spwm_vs_rssm_pre_dagger"]
    if rssm_eq_s_eps:
        paired_tests["31_nominal"]["spwm_vs_rssm_eq_s"] = _compare_paired(
            pooled_eps["spwm"]["31_nominal"], rssm_eq_s_eps, rng, include_latch=True
        )
    else:
        paired_tests["31_nominal"]["spwm_vs_rssm_eq_s"] = ssot["v0_16_2_parity_test_n300"]["paired_tests_n300"]["31_nominal"]["spwm_vs_rssm_eq_s"]

    # 4. Exact N=300 failure-mode forensics for SPWM (v0.16.2) 31_nominal
    forensics_n300 = _compute_failure_forensics_n300(pooled_eps["spwm"]["31_nominal"])

    # 5. Preserve canonical Val [3200, 3249] (N=50, Seed 42) ablation table from SSOT
    val_ablation_table: Dict[str, Any] = ssot["v0_16_2_parity_test_n300"]["val_ablation_n50_seed42"]

    out = {
        "split": "Test [3600, 3699] (N=300 pooled: 3 seeds x 100 episodes)",
        "seeds": list(SEEDS),
        "paired_tests_n300": paired_tests,
        "spwm_v0162_failure_forensics_n300": forensics_n300,
        "per_seed_test_n100": per_seed_table,
        "val_ablation_n50_seed42": val_ablation_table,
    }
    out_path = PARITY_DIR / "v0162_paired_stats_and_forensics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    chronicle.log_file_saved(str(out_path))
    chronicle.log_section_header("SPWM (v0.16.2) N=300 Failure Forensics")
    for suite, counts in forensics_n300.items():
        chronicle.log_detail(suite, json.dumps(counts))
    chronicle.log_section_header("Paired Significance Summary (SPWM v0.16.2 vs Baselines, N=300)")
    for suite in SUITES:
        chronicle.log_subsection(suite)
        for comp_name, res in paired_tests[suite].items():
            sm = res["succ_mcnemar"]
            te = res["term_err_cm"]
            rt = res["rot_rad"]
            latch_str = ""
            if "latch_mcnemar" in res:
                lm = res["latch_mcnemar"]
                latch_str = f" | dLatch={lm['delta_pp']:+5.1f}pp (p={lm['p_mcnemar']:.2e})"
            chronicle.log_detail(
                comp_name,
                f"dSucc={sm['delta_pp']:+5.1f}pp (p={sm['p_mcnemar']:.2e})"
                f"{latch_str} | dTerm={te['diff_mean']:+6.2f}cm [{te['ci95_low']:+.2f},{te['ci95_high']:+.2f}] (p={te['p_wilcoxon']:.2e})"
                f" | dRot={rt['diff_mean']:+.4f} (p={rt['p_wilcoxon']:.2e})",
            )


if __name__ == "__main__":
    main()
