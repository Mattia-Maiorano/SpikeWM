"""Sync results/final_paper_ssot_n300.json with all verified v0.16.2 3-seed parity results, stats, Table II, and forensics."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from spwm.training.contact_stabilization import ContactStabilizationConfig

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SSOT_PATH = REPO_ROOT / "results" / "final_paper_ssot_n300.json"
PARITY_DIR = REPO_ROOT / "results" / "v0.16.2_parity"
STATS_PATH = PARITY_DIR / "v0162_paired_stats_and_forensics.json"
T2_PATH = PARITY_DIR / "table2_open_loop_n400_v0162.json"
DIAG_PATH = PARITY_DIR / "spwm_v0162_post_f4b_diagnostics.json"
SEEDS = ("42", "101", "2024")


def _agg_t1_row(per_seed_suite: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    rows = [per_seed_suite[s] for s in SEEDS]
    succs = [float(r["succ_pct"]) for r in rows]
    return {
        "per_seed_succ_pct": succs,
        "mean_succ_pct": float(np.mean(succs)),
        "std_succ_pct": float(np.std(succs, ddof=0)),
        "mean_latch_pct": float(np.mean([float(r["latch_pct"]) for r in rows])),
        "mean_min_err_cm": float(np.mean([float(r["min_err_cm"]) for r in rows])),
        "mean_term_err_cm": float(np.mean([float(r["term_err_cm"]) for r in rows])),
        "mean_rot_rad": float(np.mean([float(r["rot_rad"]) for r in rows])),
        "mean_ddq": float(np.mean([float(r["ddq"]) for r in rows])),
        "mean_flips": float(np.mean([float(r["flips"]) for r in rows])),
        "mean_latency_ms": float(np.mean([float(r["latency_ms"]) for r in rows])),
    }


def main() -> None:
    ssot: Dict[str, Any] = json.load(open(SSOT_PATH, "r", encoding="utf-8"))
    stats: Dict[str, Any] = json.load(open(STATS_PATH, "r", encoding="utf-8"))
    t2: Dict[str, Any] = json.load(open(T2_PATH, "r", encoding="utf-8"))
    diag: Dict[str, Any] = json.load(open(DIAG_PATH, "r", encoding="utf-8"))

    # 1. Protocol & active v0.16.2 status
    cfg_v0162 = asdict(ContactStabilizationConfig.v0_16_2())
    ssot["protocol"]["cw_sa_status"] = "ACTIVE_V0_16_2_3SEED_PARITY_COMPLETE"
    ssot["protocol"]["cw_sa_stale_note"] = (
        "All 3-seed Test [3600, 3699] (N=300) parity evaluations for SPWM, SPWM-LIF, ANN-Rate (ContactStabilizationConfig.v0_16_2), "
        "and Train-only-buffer DeepGRU (eq_s) are complete and active. ContinuousRSSM (pre_dagger_60ep, 50ep Eq. S), "
        "Priv. Jac-IK+PD, Reactive BC, and ContinuousConvLSTM never used ClosedLoopBuffer and were evaluated with actions conditioning "
        "enforced (100% parity-clean)."
    )
    ssot["protocol"]["canonical_cw_sa_config"] = cfg_v0162
    ssot["cw_sa_status"] = "ACTIVE_V0_16_2_3SEED_PARITY_COMPLETE"

    # 2. Update Table I (table1_nominal_n300) and Table I paired tests to v0.16.2 active parity
    ps = stats["per_seed_test_n100"]
    old_t1 = ssot["table1_nominal_n300"]
    ssot["table1_nominal_n300"] = {
        "priv_jac_ik_pd": old_t1["priv_jac_ik_pd"],
        "reactive_bc": old_t1["reactive_bc"],
        "rssm": old_t1["rssm"],
        "rssm_eq_s": old_t1["rssm_eq_s"],
        "spwm_v0_16_2": {"trust_region": _agg_t1_row({s: ps["spwm"][s]["31_nominal"] for s in SEEDS})},
        "spwm_lif_v0_16_2": {"trust_region": _agg_t1_row({s: ps["spwm_lif"][s]["31_nominal"] for s in SEEDS})},
        "ann_rate_v0_16_2": {"trust_region": _agg_t1_row({s: ps["ann_rate"][s]["31_nominal"] for s in SEEDS})},
        "deep_gru_eq_s_train_only": {"trust_region": _agg_t1_row({s: ps["deep_gru"][s]["31_nominal"] for s in SEEDS})},
    }
    ssot["table1_paired_tests_n300"] = stats["paired_tests_n300"]["31_nominal"]

    # 3. Update Table II (table2_open_loop_n400) to v0.16.2
    ssot["table2_open_loop_n400"] = t2

    # 4. Update N=300 failure-mode forensics to SPWM v0.16.2
    ssot["fig2_spwm_sa_tr_failure_breakdown_n300"] = stats["spwm_v0162_failure_forensics_n300"]

    # 5. Update comprehensive v0_16_2_parity_test_n300 block
    ssot["v0_16_2_parity_test_n300"]["paired_tests_n300"] = stats["paired_tests_n300"]
    ssot["v0_16_2_parity_test_n300"]["spwm_v0162_failure_forensics_n300"] = stats["spwm_v0162_failure_forensics_n300"]
    ssot["v0_16_2_parity_test_n300"]["per_seed_test_n100"] = stats["per_seed_test_n100"]
    ssot["v0_16_2_parity_test_n300"]["val_ablation_n50_seed42"] = stats["val_ablation_n50_seed42"]
    ssot["v0_16_2_parity_test_n300"]["table2_open_loop_n400"] = t2
    ssot["v0_16_2_parity_test_n300"]["spwm_post_f4b_diagnostics"] = diag
    ssot["v0_16_2_parity_test_n300"]["config_v0_16_2"] = cfg_v0162
    ssot["v0_16_2_parity_test_n300"]["baseline_parity_audit"] = {
        "continuous_rssm_pre_dagger_60ep": {
            "used_closed_loop_buffer": False,
            "actions_passed_in_eval": True,
            "status": "PARITY_CLEAN_NO_RERUN_NEEDED",
        },
        "continuous_rssm_50ep_eq_s": {
            "used_closed_loop_buffer": False,
            "actions_passed_in_eval": True,
            "status": "PARITY_CLEAN_NO_RERUN_NEEDED",
        },
        "priv_jac_ik_pd": {"used_closed_loop_buffer": False, "status": "PARITY_CLEAN_NO_RERUN_NEEDED"},
        "reactive_bc": {"used_closed_loop_buffer": False, "status": "PARITY_CLEAN_NO_RERUN_NEEDED"},
        "continuous_convlstm": {"used_closed_loop_buffer": False, "status": "PARITY_CLEAN_NO_RERUN_NEEDED"},
        "deep_gru_eq_s": {
            "used_closed_loop_buffer": True,
            "split_hygiene": "Train [0, 3199] strictly enforced (re-trained & re-evaluated in v0.16.2)",
            "actions_passed_in_eval": True,
            "status": "RETRAINED_AND_EVALUATED_V0_16_2",
        },
        "ood_480kg_latch_note": (
            "scripts/eval/eval_ood_480kg_parity.py originally logged min_placement_error_cm < 5.0 as prox_attach_rate_pct "
            "(now fixed to bool(r.payload_attached)); grasp_success inside run_episode always enforced exact Unity payload_attached."
        ),
    }

    # Remove superseded v0.15.3 stale keys from top-level so zero stale numbers remain in SSOT
    for stale_key in (
        "table3_ablation_n300",
        "table4_ood_n1500",
        "table4_paired_tests_n1500",
        "table5_filter_ablation_n300",
        "table5_paired_vs_spwm_n300",
        "diag_long_horizon_100step",
        "diag_long_horizon_100step_tr_all100",
        "diag_long_horizon_100step_tr_all100_480kg",
    ):
        if stale_key in ssot:
            del ssot[stale_key]

    with open(SSOT_PATH, "w", encoding="utf-8") as f:
        json.dump(ssot, f, indent=2)
    print(f"Synced SSOT: {SSOT_PATH}")
    print(f"Top-level keys ({len(ssot)}): {list(ssot.keys())}")


if __name__ == "__main__":
    main()
