#!/usr/bin/env python3
"""
Phase 3.2: Paired Statistical Significance Tests Across Pooled Unity PhysX 4 PIL Episodes.

Computes across N=150 pooled test episodes (3 seeds x 50 identical episodes [3600, 3649]):
  - Exact two-sided McNemar's test (exact binomial on discordant pairs n01 vs n10) on paired
    binary grasp success (SPWM vs Deep GRU, SPWM vs ANN-Rate, SPWM vs Continuous RSSM,
    and SPWM Stage 4b vs SPWM Stage 4a).
  - Two-sided Wilcoxon signed-rank test (p-value) and 95% bootstrap confidence intervals
    (10,000 paired resamples) on paired minimum placement error, terminal error, and |Delta^2 q|.

Zero AST Fallbacks strictly enforced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chronicle
import numpy as np
from scipy.stats import binomtest, wilcoxon


SEEDS = (42, 101, 2024)


def _exact_mcnemar(a_succ: np.ndarray, b_succ: np.ndarray) -> Dict[str, Any]:
    if a_succ.shape != b_succ.shape:
        raise ValueError(f"Paired arrays must have identical shape, got {a_succ.shape} vs {b_succ.shape}")
    n11 = int(np.sum((a_succ == 1) & (b_succ == 1)))
    n10 = int(np.sum((a_succ == 1) & (b_succ == 0)))
    n01 = int(np.sum((a_succ == 0) & (b_succ == 1)))
    n00 = int(np.sum((a_succ == 0) & (b_succ == 0)))
    disc = n10 + n01
    if disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n10, n01), n=disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_total": int(a_succ.size),
        "a_success_pct": float(np.mean(a_succ) * 100.0),
        "b_success_pct": float(np.mean(b_succ) * 100.0),
        "delta_pp": float((np.mean(a_succ) - np.mean(b_succ)) * 100.0),
        "n11_both_pass": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_fail": n00,
        "discordant_pairs": disc,
        "exact_mcnemar_p_value": p_val,
    }


def _paired_continuous_test(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    if a_vals.shape != b_vals.shape:
        raise ValueError(f"Paired arrays must have identical shape, got {a_vals.shape} vs {b_vals.shape}")
    diff = a_vals - b_vals
    nonzero = np.abs(diff) > 1e-12
    if int(np.sum(nonzero)) == 0:
        w_stat, p_val = 0.0, 1.0
    else:
        res = wilcoxon(a_vals, b_vals, alternative="two-sided", zero_method="wilcox")
        w_stat = float(res.statistic)
        p_val = float(res.pvalue)

    n = diff.size
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = float(np.mean(diff[idx]))
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "a_mean": float(np.mean(a_vals)),
        "b_mean": float(np.mean(b_vals)),
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "median_diff_a_minus_b": float(np.median(diff)),
        "bootstrap_95ci_low": float(ci_low),
        "bootstrap_95ci_high": float(ci_high),
        "wilcoxon_statistic": w_stat,
        "wilcoxon_p_value": p_val,
    }


def _compare_episode_lists(
    a_eps: List[Dict[str, Any]],
    b_eps: List[Dict[str, Any]],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    if len(a_eps) != len(b_eps):
        raise ValueError(f"Mismatched pooled episode counts: {len(a_eps)} vs {len(b_eps)}")
    for ea, eb in zip(a_eps, b_eps):
        if int(ea["trajectory_id"]) != int(eb["trajectory_id"]):
            raise ValueError(
                f"Episode ID mismatch in paired test: {ea['trajectory_id']} vs {eb['trajectory_id']}"
            )

    a_succ = np.array([1 if e["grasp_success"] else 0 for e in a_eps], dtype=np.int64)
    b_succ = np.array([1 if e["grasp_success"] else 0 for e in b_eps], dtype=np.int64)
    a_min = np.array([float(e["min_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_min = np.array([float(e["min_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_term = np.array([float(e["terminal_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_term = np.array([float(e["terminal_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_ddq = np.array([float(e["mean_joint_accel_rad_s2"]) for e in a_eps], dtype=np.float64)
    b_ddq = np.array([float(e["mean_joint_accel_rad_s2"]) for e in b_eps], dtype=np.float64)

    return {
        "grasp_success_mcnemar": _exact_mcnemar(a_succ, b_succ),
        "min_placement_error_cm": _paired_continuous_test(a_min, b_min, rng),
        "terminal_error_cm": _paired_continuous_test(a_term, b_term, rng),
        "joint_accel_ddq": _paired_continuous_test(a_ddq, b_ddq, rng),
    }


def _load_pooled_mppi_episodes(root: Path, subdir_template: str) -> List[Dict[str, Any]]:
    pooled: List[Dict[str, Any]] = []
    for s in SEEDS:
        p = root / subdir_template.format(seed=s) / "mppi_benchmark_metrics.json"
        doc = json.load(open(p, "r", encoding="utf-8"))
        pooled.extend(doc["episodes"])
    return pooled


def _load_pooled_robustness_episodes(root: Path, subdir_template: str) -> Dict[str, List[Dict[str, Any]]]:
    pooled_by_cond: Dict[str, List[Dict[str, Any]]] = {}
    for s in SEEDS:
        p = root / "robustness" / subdir_template.format(seed=s) / "robustness_metrics.json"
        doc = json.load(open(p, "r", encoding="utf-8"))
        for cname, eps in doc["mppi_episodes"].items():
            if cname not in pooled_by_cond:
                pooled_by_cond[cname] = []
            pooled_by_cond[cname].extend(eps)
    return pooled_by_cond


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute paired McNemar and Wilcoxon tests on Unity-PIL results.")
    parser.add_argument("--unity-pil-root", type=str, default="results/unity_pil")
    parser.add_argument("--output-path", type=str, default="results/unity_pil/paired_significance_tests.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.unity_pil_root)
    rng = np.random.default_rng(args.seed)

    # 1. Table 2 paired comparisons (Nominal [3600, 3649], N=150)
    spwm_4b = _load_pooled_mppi_episodes(root, "ablations/stage4b_seed{seed}")
    spwm_ungated = _load_pooled_mppi_episodes(root, "ablations/spwm_ungated_seed{seed}")
    spwm_4a = _load_pooled_mppi_episodes(root, "ablations/stage4a_seed{seed}")
    ann_rg = _load_pooled_mppi_episodes(root, "baselines/ann_rate_residual_gated_seed{seed}")
    ann_pre_rg = _load_pooled_mppi_episodes(root, "baselines/ann_rate_pre_residual_gated_seed{seed}")
    ann_ol = _load_pooled_mppi_episodes(root, "baselines/ann_rate_open_loop_seed{seed}")
    rssm_rg = _load_pooled_mppi_episodes(root, "baselines/rssm_residual_gated_seed{seed}")
    gru_rg = _load_pooled_mppi_episodes(root, "baselines/deep_gru_residual_gated_seed{seed}")
    gru_ol = _load_pooled_mppi_episodes(root, "baselines/deep_gru_open_loop_seed{seed}")

    table2_tests = {
        "SPWM_vs_ANN_Rate": _compare_episode_lists(spwm_4b, ann_rg, rng),
        "SPWM_vs_ANN_Rate_Pre": _compare_episode_lists(spwm_4b, ann_pre_rg, rng),
        "SPWM_vs_ANN_Rate_Open_Loop": _compare_episode_lists(spwm_4b, ann_ol, rng),
        "SPWM_vs_Continuous_RSSM": _compare_episode_lists(spwm_4b, rssm_rg, rng),
        "SPWM_vs_Deep_GRU": _compare_episode_lists(spwm_4b, gru_rg, rng),
        "SPWM_vs_Deep_GRU_Open_Loop": _compare_episode_lists(spwm_4b, gru_ol, rng),
        "SPWM_Stage4b_vs_Stage4a": _compare_episode_lists(spwm_4b, spwm_4a, rng),
        "SPWM_vs_SPWM_UnGated": _compare_episode_lists(spwm_4b, spwm_ungated, rng),
    }

    # 2. Table 4 paired comparisons across all 5 conditions (N=150 each) & N=750 pooled
    rob_spwm_4b = _load_pooled_robustness_episodes(root, "spwm_stage4b_seed{seed}")
    rob_spwm_4a = _load_pooled_robustness_episodes(root, "spwm_stage4a_seed{seed}")
    rob_ann = _load_pooled_robustness_episodes(root, "ann_rate_seed{seed}")
    rob_ann_pre = _load_pooled_robustness_episodes(root, "ann_rate_pre_seed{seed}")
    rob_gru = _load_pooled_robustness_episodes(root, "deep_gru_seed{seed}")
    rob_gru_ol = _load_pooled_robustness_episodes(root, "deep_gru_open_loop_seed{seed}")

    table4_tests: Dict[str, Any] = {}
    all_4b: List[Dict[str, Any]] = []
    all_4a: List[Dict[str, Any]] = []
    all_ann: List[Dict[str, Any]] = []
    all_ann_pre: List[Dict[str, Any]] = []
    all_gru: List[Dict[str, Any]] = []
    all_gru_ol: List[Dict[str, Any]] = []

    for cond_name in rob_spwm_4b.keys():
        table4_tests[cond_name] = {
            "SPWM_vs_Deep_GRU": _compare_episode_lists(rob_spwm_4b[cond_name], rob_gru[cond_name], rng),
            "SPWM_vs_Deep_GRU_Open_Loop": _compare_episode_lists(rob_spwm_4b[cond_name], rob_gru_ol[cond_name], rng),
            "SPWM_vs_ANN_Rate": _compare_episode_lists(rob_spwm_4b[cond_name], rob_ann[cond_name], rng),
            "SPWM_vs_ANN_Rate_Pre": _compare_episode_lists(rob_spwm_4b[cond_name], rob_ann_pre[cond_name], rng),
            "SPWM_Stage4b_vs_Stage4a": _compare_episode_lists(rob_spwm_4b[cond_name], rob_spwm_4a[cond_name], rng),
        }
        all_4b.extend(rob_spwm_4b[cond_name])
        all_4a.extend(rob_spwm_4a[cond_name])
        all_ann.extend(rob_ann[cond_name])
        all_ann_pre.extend(rob_ann_pre[cond_name])
        all_gru.extend(rob_gru[cond_name])
        all_gru_ol.extend(rob_gru_ol[cond_name])

    table4_pooled_750_tests = {
        "SPWM_vs_Deep_GRU": _compare_episode_lists(all_4b, all_gru, rng),
        "SPWM_vs_Deep_GRU_Open_Loop": _compare_episode_lists(all_4b, all_gru_ol, rng),
        "SPWM_vs_ANN_Rate": _compare_episode_lists(all_4b, all_ann, rng),
        "SPWM_vs_ANN_Rate_Pre": _compare_episode_lists(all_4b, all_ann_pre, rng),
        "SPWM_Stage4b_vs_Stage4a": _compare_episode_lists(all_4b, all_4a, rng),
    }

    payload = {
        "evaluation_protocol": "unity_physx4_pil",
        "pooled_episodes_per_comparison": len(spwm_4b),
        "pooled_episodes_across_table4_conditions": len(all_4b),
        "seeds": list(SEEDS),
        "bootstrap_resamples": 10000,
        "table2_paired_tests": table2_tests,
        "table4_paired_tests": table4_tests,
        "table4_pooled_750_tests": table4_pooled_750_tests,
    }
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    chronicle.log_success(f"Paired statistical significance results saved to: {out_path}")


if __name__ == "__main__":
    main()
