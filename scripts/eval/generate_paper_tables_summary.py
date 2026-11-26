#!/usr/bin/env python3
"""Generate results/unity_pil_aligned/PAPER_TABLES_SUMMARY.md from aligned JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent / "results/unity_pil_aligned"


def main() -> None:
    val = json.load(open(ROOT / "val_checkpoint_selection.json", "r", encoding="utf-8"))
    t1 = json.load(open(ROOT / "table1_open_loop_metrics.json", "r", encoding="utf-8"))
    t23 = json.load(open(ROOT / "table2_table3_summary.json", "r", encoding="utf-8"))
    t4 = json.load(open(ROOT / "table4_robustness_summary.json", "r", encoding="utf-8"))
    t5 = json.load(open(ROOT / "coincidence_filter_ablation/coincidence_filter_ablation_summary.json", "r", encoding="utf-8"))
    fg = json.load(open(ROOT / "forensics_and_fig2_fig4.json", "r", encoding="utf-8"))
    sig = json.load(open(ROOT / "paired_significance_tests.json", "r", encoding="utf-8"))

    lines = []
    lines.append("# Aligned Production Evaluation Suite — Paper Tables & Forensics Summary\n")
    lines.append(
        "Protocol: `t_contact = obs0.grasp_lock_step` (strict assert), `t == t_contact` `< 3.0 cm` "
        "proximity-gated latching + mandatory `payload_attached == True`, `[t_contact - 20, t_contact + 10]` "
        "loaded heft, `u_exec` parity, 3-branch RGH. All raw JSONs in `results/unity_pil_aligned/`.\n"
    )

    # 0. Val Selection
    lines.append("## Validation Selection (`[3200, 3224]`, N=25 per seed)\n")
    lines.append("| Architecture | Seed 42 | Seed 101 | Seed 2024 | Val Success (mean ± std) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for m, label in [
        ("spwm", "SPWM (CW→SA)"),
        ("ann_rate", "ANN-Rate (CW→SA)"),
        ("ann_rate_pre", "ANN-Rate (Pre-CW→SA)"),
        ("deep_gru", "Deep GRU"),
        ("rssm", "Continuous RSSM"),
    ]:
        sc = val["selected_checkpoints"][m]
        vs = val["val_summary"][m]
        lines.append(
            f"| {label} | {sc['42']['selected_tag']} ({sc['42']['val_success_rate_pct']:.1f}%) | "
            f"{sc['101']['selected_tag']} ({sc['101']['val_success_rate_pct']:.1f}%) | "
            f"{sc['2024']['selected_tag']} ({sc['2024']['val_success_rate_pct']:.1f}%) | "
            f"{vs['mean_pct']:.1f} ± {vs['std_pct']:.1f}% |"
        )
    lines.append("")

    # 1. Table I
    lines.append("## Table I — Open-Loop Rollout MSE (`[3600, 4000)`, N=400, t_start=4)\n")
    lines.append("| Model | Params (Active) | H=1 Pos MSE | H=10 Pos MSE | H=50 Pos MSE | H=100 Pos MSE | H=100 Vel MSE | Overall L2 (rad) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for name in ["SPWM", "ANN-Rate", "Continuous RSSM", "Deep GRU", "Continuous ConvLSTM"]:
        d = t1[name]
        p_tot = d["parameter_count"]
        p_act = d.get("active_inference_params", p_tot)
        pm = d["position_mse_per_horizon"]
        ps = d["position_mse_std_per_horizon"]
        vm = d["velocity_mse_per_horizon"]
        vs = d["velocity_mse_std_per_horizon"]
        lines.append(
            f"| {name} | {p_tot:,} ({p_act:,}) | {pm['1']:.5f} ± {ps['1']:.5f} | "
            f"{pm['10']:.5f} ± {ps['10']:.5f} | {pm['50']:.5f} ± {ps['50']:.5f} | "
            f"{pm['100']:.5f} ± {ps['100']:.5f} | {vm['100']:.5f} ± {vs['100']:.5f} | {d['overall_l2_mean']:.4f} |"
        )
    lines.append("")

    # 2. Table II
    lines.append("## Table II — 3-Seed Nominal Unity PIL (`[3600, 3649]`, N=150; 1-seed for PD & BC)\n")
    lines.append("| Method | Regime | Prox. Attach (%) | Success (%) | Min Err (cm) | Term Err (cm) | Final Rot (rad) | ||Δ²q|| | Flips | Latency (ms) | w>0 (ep% / step%) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    cl = t23["table2_classical_and_bc"]
    for key, label, reg in [
        ("fixed_gain_pd_pil", "Privileged Jacobian-IK + PD", "Classical"),
        ("reactive_bc_pil", "Reactive BC", "1-seed"),
    ]:
        c = cl[key]
        lines.append(
            f"| {label} | {reg} | {c['prox_attach_rate_pct']:.1f} | {c['grasp_success_rate_pct']:.1f} | "
            f"{c['terminal_placement_accuracy_cm']:.2f} | {c['terminal_error_cm']:.2f} | "
            f"— | {c['mean_joint_accel_rad_s2']:.5f} | "
            f"{c['mean_direction_flips']:.1f} | {c['mppi_inference_latency_ms']:.2f} | — |"
        )

    t2_rows = [
        ("rssm_open_loop", "Continuous RSSM", "OL"),
        ("rssm_ungated", "Continuous RSSM", "Un-gated"),
        ("rssm_residual_gated", "Continuous RSSM", "RGH"),
        ("deep_gru_open_loop", "Deep GRU", "OL"),
        ("deep_gru_ungated", "Deep GRU", "Un-gated"),
        ("deep_gru_residual_gated", "Deep GRU", "RGH"),
        ("ann_rate_open_loop", "ANN-Rate (CW→SA)", "OL"),
        ("ann_rate_residual_gated", "ANN-Rate (CW→SA)", "RGH"),
        ("ann_rate_pre_residual_gated", "ANN-Rate (Pre-CW→SA)", "RGH"),
        ("spwm_stage4a", "SPWM (CW→SA)", "OL"),
        ("spwm_stage4b", "SPWM (CW→SA)", "RGH"),
    ]
    for key, label, reg in t2_rows:
        d = t23["table2"][key]
        w_str = (
            "0.0 / 0.0"
            if reg == "OL"
            else f"{d['episodes_with_w_gt_0_mean_pct']:.1f} / {d['phi1_steps_with_w_gt_0_mean_pct']:.1f}"
        )
        lines.append(
            f"| {label} | {reg} | {d['prox_attach_mean_pct']:.1f} ± {d['prox_attach_std_pct']:.1f} | "
            f"{d['success_mean_pct']:.1f} ± {d['success_std_pct']:.1f} | "
            f"{d['min_err_mean_cm']:.2f} ± {d['min_err_std_cm']:.2f} | "
            f"{d['term_err_mean_cm']:.2f} ± {d['term_err_std_cm']:.2f} | "
            f"{d['final_rot_mean_rad']:.4f} ± {d['final_rot_std_rad']:.4f} | "
            f"{d['accel_mean']:.5f} | {d['flips_mean']:.1f} | {d['latency_mean_ms']:.2f} | {w_str} |"
        )
    lines.append("")

    # 3. Table III
    lines.append("## Table III — 3-Seed SPWM Ablation (N=150)\n")
    lines.append("| Stage | Prox. Attach (%) | Success (%) | Min Err (cm) | Term Err (cm) | Final Rot (rad) | ||Δ²q|| | Flips | w>0 (ep% / step%) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    t3_rows = [
        ("stage1", "1. Phase 1 Base (Unsmoothed)"),
        ("stage2", "2. + Smooth MPPI Controls"),
        ("stage3a", "3. + Aligned CW→SA Stabilization"),
        ("stage3b", "4. + N=25 Val Selection"),
        ("stage4a", "5. + 2-Stage SE(3) Lookahead (OL)"),
        ("stage4b", "6. + 3-Branch RGH (Full SPWM)"),
    ]
    for key, label in t3_rows:
        d = t23["table3"][key]
        w_str = f"{d['episodes_with_w_gt_0_mean_pct']:.1f} / {d['phi1_steps_with_w_gt_0_mean_pct']:.1f}"
        lines.append(
            f"| {label} | {d['prox_attach_mean_pct']:.1f} ± {d['prox_attach_std_pct']:.1f} | "
            f"{d['success_mean_pct']:.1f} ± {d['success_std_pct']:.1f} | "
            f"{d['min_err_mean_cm']:.2f} ± {d['min_err_std_cm']:.2f} | "
            f"{d['term_err_mean_cm']:.2f} ± {d['term_err_std_cm']:.2f} | "
            f"{d['final_rot_mean_rad']:.4f} | {d['accel_mean']:.5f} | {d['flips_mean']:.1f} | {w_str} |"
        )
    lines.append("")

    # 4. Table IV
    lines.append("## Table IV — 5-Condition Zero-Shot OOD (N=150/cond, N=750 pooled)\n")
    conds = [k for k in t4["spwm_stage4b"].keys() if k != "POOLED_750"]
    lines.append("| Model | " + " | ".join(conds) + " | Pooled (N=750) |")
    lines.append("| :--- | " + " | ".join([":---"] * (len(conds) + 1)) + " |")
    for key, label in [
        ("spwm_stage4b", "SPWM (RGH)"),
        ("spwm_stage4a", "SPWM (OL)"),
        ("ann_rate", "ANN-Rate (CW→SA, RGH)"),
        ("ann_rate_pre", "ANN-Rate (Pre-CW→SA, RGH)"),
        ("deep_gru", "Deep GRU (RGH)"),
        ("deep_gru_open_loop", "Deep GRU (OL)"),
    ]:
        cells = [f"{t4[key][c]['success_mean_pct']:.1f} ± {t4[key][c]['success_std_pct']:.1f}%" for c in conds]
        cells.append(f"{t4[key]['POOLED_750']['success_mean_pct']:.1f}%")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")

    # 5. Table V
    lines.append("## Table V — Coincidence-Filter Parity under 1.0% Sensory Noise (N=150)\n")
    lines.append("| Model | Unfiltered Succ (%) | Filtered Succ (%) | Filter Gain (pp) | McNemar p (Filt vs Unfilt) | McNemar p (vs SPWM RGH) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    spwm_1pct = t5["unfiltered_1pct_noise"]["spwm_stage4b"]
    lines.append(
        f"| SPWM (RGH, Native ALIF) | {spwm_1pct['success_mean_pct']:.1f} ± {spwm_1pct['success_std_pct']:.1f} | — | — | — | — |"
    )
    t5_map = [
        ("deep_gru_open_loop", "deep_gru_open_loop_filtered", "Deep_GRU_OpenLoop_Filt_vs_Unfilt", "SPWM_vs_Deep_GRU_OpenLoop_Filtered", "Deep GRU (OL)"),
        ("deep_gru_residual_gated", "deep_gru_residual_gated_filtered", "Deep_GRU_ResGated_Filt_vs_Unfilt", "SPWM_vs_Deep_GRU_ResGated_Filtered", "Deep GRU (RGH)"),
        ("ann_rate_stab_residual_gated", "ann_rate_stab_residual_gated_filtered", "ANN_Rate_Stab_Filt_vs_Unfilt", "SPWM_vs_ANN_Rate_Stab_Filtered", "ANN-Rate (Stab, RGH)"),
        ("ann_rate_pre_stab_residual_gated", "ann_rate_pre_stab_residual_gated_filtered", "ANN_Rate_PreStab_Filt_vs_Unfilt", "SPWM_vs_ANN_Rate_PreStab_Filtered", "ANN-Rate (Pre-Stab, RGH)"),
    ]
    for uk, fk, gk, sk, label in t5_map:
        u = t5["unfiltered_1pct_noise"][uk]
        f_ = t5["filtered_1pct_noise"][fk]
        g = t5["paired_tests_filter_gain"][gk]["grasp_success_mcnemar"]
        s_ = t5["paired_tests_spwm_vs_filtered"][sk]["grasp_success_mcnemar"]
        lines.append(
            f"| {label} | {u['success_mean_pct']:.1f} ± {u['success_std_pct']:.1f} | "
            f"{f_['success_mean_pct']:.1f} ± {f_['success_std_pct']:.1f} | "
            f"{g['delta_pp']:+.1f} | {g['exact_mcnemar_p_value']:.4g} | {s_['exact_mcnemar_p_value']:.4g} |"
        )
    lines.append("")

    # 6. Paired Significance Tests
    lines.append("## Paired Statistical Significance Tests (McNemar & Wilcoxon + 10k Bootstrap 95% CI)\n")
    lines.append("### Table II Nominal (N=150)")
    lines.append("| Comparison | ΔSucc (pp) | McNemar p | ΔMinErr (cm) [95% CI] | Wilcoxon p (Min) | ΔTermErr (cm) [95% CI] | Wilcoxon p (Term) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for k, v in sig["table2_paired_tests"].items():
        mc = v["grasp_success_mcnemar"]
        mn = v["min_placement_error_cm"]
        tm = v["terminal_error_cm"]
        lines.append(
            f"| {k} | {mc['delta_pp']:+.1f} ({mc['a_success_pct']:.1f} vs {mc['b_success_pct']:.1f}) | {mc['exact_mcnemar_p_value']:.4g} | "
            f"{mn['mean_diff_a_minus_b']:+.3f} [{mn['bootstrap_95ci_low']:+.3f}, {mn['bootstrap_95ci_high']:+.3f}] | {mn['wilcoxon_p_value']:.4g} | "
            f"{tm['mean_diff_a_minus_b']:+.3f} [{tm['bootstrap_95ci_low']:+.3f}, {tm['bootstrap_95ci_high']:+.3f}] | {tm['wilcoxon_p_value']:.4g} |"
        )

    lines.append("\n### Table IV Pooled OOD (N=750)")
    lines.append("| Comparison | ΔSucc (pp) | McNemar p | ΔMinErr (cm) [95% CI] | Wilcoxon p (Min) | ΔTermErr (cm) [95% CI] | Wilcoxon p (Term) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for k, v in sig["table4_pooled_750_tests"].items():
        mc = v["grasp_success_mcnemar"]
        mn = v["min_placement_error_cm"]
        tm = v["terminal_error_cm"]
        lines.append(
            f"| {k} | {mc['delta_pp']:+.1f} ({mc['a_success_pct']:.1f} vs {mc['b_success_pct']:.1f}) | {mc['exact_mcnemar_p_value']:.4g} | "
            f"{mn['mean_diff_a_minus_b']:+.3f} [{mn['bootstrap_95ci_low']:+.3f}, {mn['bootstrap_95ci_high']:+.3f}] | {mn['wilcoxon_p_value']:.4g} | "
            f"{tm['mean_diff_a_minus_b']:+.3f} [{tm['bootstrap_95ci_low']:+.3f}, {tm['bootstrap_95ci_high']:+.3f}] | {tm['wilcoxon_p_value']:.4g} |"
        )
    lines.append("")

    # 7. Fig 2 & Fig 4 Forensics
    f2a = fg["fig2_aligned"]
    f2p = fg["fig2_pre_cw_sa"]
    lines.append("## Fig. 2 Forensics (`SPWM RGH` Nominal, N=150)\n")
    lines.append("- **Failure-mode counts**: " + json.dumps(f2a["failure_modes"]))
    lines.append("- **Plane stratification (%)**: " + json.dumps(f2a["by_plane_success_pct"]))
    lines.append("- **Mass stratification (%)**: " + json.dumps(f2a["by_mass_success_pct"]))
    lines.append("- **Mean EE error `[t_contact - 3, t_contact + 7]` (Aligned CW→SA vs Pre-CW→SA)**:")
    lines.append("| Offset | " + " | ".join(f"{i:+d}" for i in range(-3, 8)) + " |")
    lines.append("| :--- | " + " | ".join([":---"] * 11) + " |")
    lines.append("| Aligned CW→SA (cm) | " + " | ".join(f"{f2a['ee_err_around_tc'][str(i)]:.2f}" for i in range(-3, 8)) + " |")
    lines.append("| Pre-CW→SA Ref (cm) | " + " | ".join(f"{f2p['ee_err_around_tc'][str(i)]:.2f}" for i in range(-3, 8)) + " |")
    lines.append("")

    f4 = fg["fig4_alif_lif_ann"]
    lines.append("## Fig. 4 Mechanistic Probe (Seed 42: ALIF vs LIF vs ANN-Rate)\n")
    lines.append("| Model | Zero-Delta Masking (%) | FD Noise Sens ||Δp||/||ΔE|| | Pre Dispersion ||z-z*|| | Post Dispersion ||z-z*|| | PIL Nominal (%) | PIL 1.0% Noise (%) | PIL 4.80 kg (%) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for k, label in [("spwm_alif", "SPWM (ALIF γ=0.18)"), ("spwm_lif", "SPWM-LIF (γ=0.0)"), ("ann_rate", "ANN-Rate")]:
        r = f4["representation"][k]
        p = f4["unity_pil_ood"][k]
        lines.append(
            f"| {label} | {r['memory_zero_delta_fraction_under_1pct_noise'] * 100.0:.2f} | {r['mean_fd_jacobian_dp_dE_fro']:.4f} | "
            f"{r['pre_attachment_z_dispersion_mean']:.4f} | {r['post_attachment_z_dispersion_mean']:.4f} | "
            f"{p['nominal']['grasp_success_rate_pct']:.1f} | {p['sensory_noise_1pct']['grasp_success_rate_pct']:.1f} | {p['payload_4_80kg']['grasp_success_rate_pct']:.1f} |"
        )

    out_md = ROOT / "PAPER_TABLES_SUMMARY.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
