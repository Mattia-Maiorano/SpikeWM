#!/usr/bin/env python3
"""Generate Figure 2: figures/fig2_forensics_n300.pdf (Loaded-Lift Settling & True 4-Criterion Failure Breakdown).

Data source: Exact Phase 3A N=300 Unity PhysX 4 JSONs under results/unity_pil/phase3a_nominal_n300/:
  - Panel (a): Mean EE error (cm) +/- 95% CI over [t_c - 3 .. t_c + 10] comparing
    SpikeWM (Uniform SA, TR) vs. SpikeWM-Rate (Uniform SA, TR) vs. Deep GRU (TR), with 3.0 cm threshold
    and exact terminal margin annotation.
  - Panel (b): True 4-criterion overlapping failure breakdown for SpikeWM (Uniform SA, TR)
    (111 / 300 failed episodes): Final SO(3) >= 0.05 rad (91, annotating 73 SO(3)-only),
    Pos >= 3.0 cm (21), No Latch (20), Term. Vel. (5).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

_FIGURES_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _FIGURES_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _FIGURES_SCRIPT_DIR)

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (
    FIGURES_DIR,
    PALETTE,
    REPO_ROOT,
    apply_ieee_ral_style,
    save_publication_figure,
    style_axis,
)


SEEDS = (42, 101, 2024)


def _load_curves_around_tc(phase3a_dir: Path, prefix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned [t_c - 3 .. t_c + 10] (14 steps) from 31-step episodes [t_c - 20 .. t_c + 10]."""
    rows: List[List[float]] = []
    for s in SEEDS:
        doc = json.load(open(phase3a_dir / f"{prefix}_seed{s}.json", "r", encoding="utf-8"))
        for ep in doc["episodes"]:
            errs = ep["step_errors_cm"]
            if len(errs) >= 14:
                # Last 14 steps correspond exactly to [t_c - 3 .. t_c + 10] since episode ends at t_c + 10
                rows.append([float(x) for x in errs[-14:]])
    arr = np.asarray(rows, dtype=np.float64)
    mean = arr.mean(axis=0)
    ci95 = 1.96 * arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
    return np.arange(-3, 11, dtype=float), mean, ci95


def build_fig2_n300(out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    apply_ieee_ral_style()
    p3a = REPO_ROOT / "results/unity_pil/phase3a_nominal_n300"
    summary = json.load(open(p3a / "phase3a_summary.json", "r", encoding="utf-8"))
    fb = summary["spwm_sa_tr_failure_breakdown_n300"]

    tau, spwm_m, spwm_ci = _load_curves_around_tc(p3a, "spwm_sa_trust_region")
    _, ann_m, ann_ci = _load_curves_around_tc(p3a, "ann_rate_sa_trust_region")
    _, gru_m, gru_ci = _load_curves_around_tc(p3a, "deep_gru_trust_region")

    fig = plt.figure(figsize=(3.48, 1.98))
    gs = gridspec.GridSpec(
        1, 2,
        width_ratios=[1.26, 1.0],
        wspace=0.64,
        left=0.125, right=0.975, top=0.75, bottom=0.20,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    c_spwm = PALETTE["spwm_rgh"]       # #0072B2
    c_ann = PALETTE["ann_rate"]        # #5C6B7E
    c_gru = "#009E73"                  # Bluish Green (Okabe-Ito)
    c_callout = PALETTE["callout_red"] # #D55E00
    c_amber = PALETTE["spwm_lif"]      # #E69F00
    c_dark = PALETTE["ink_dark"]       # #111827

    # Panel (a): Loaded-Lift Settling EE Error [t_c - 3 .. t_c + 10]
    style_axis(ax_a, grid_axis="y")
    ax_a.axhline(3.0, color="#9CA3AF", linestyle=":", linewidth=0.9, zorder=1)
    ax_a.text(10.1, 3.05, "3.0 cm", ha="right", va="bottom", fontsize=6.8, color=PALETTE["ink_muted"], zorder=2)
    ax_a.axvline(0.0, color="#6B7280", linestyle="--", linewidth=0.8, zorder=1)
    ax_a.text(0.25, 3.35, "Latch $t_c$", ha="left", va="top", fontsize=6.6, color=PALETTE["ink_muted"], zorder=2)

    for m_vals, ci_vals, col, ls, mk, lbl in [
        (gru_m, gru_ci, c_gru, "-.", "^", "Deep GRU"),
        (ann_m, ann_ci, c_ann, "--", "s", "ANN-Rate"),
        (spwm_m, spwm_ci, c_spwm, "-", "o", "SpikeWM (SA)"),
    ]:
        ax_a.fill_between(tau, m_vals - ci_vals, m_vals + ci_vals, color=col, alpha=0.14, linewidth=0.0, zorder=2)
        ax_a.plot(tau, m_vals, color=col, linestyle=ls, linewidth=1.35, marker=mk, markersize=2.4, markevery=2, label=lbl, zorder=4)

    # Annotate terminal margin at tau = +10
    margin_cm = ann_m[-1] - spwm_m[-1]
    ax_a.annotate(
        f"$-${margin_cm:.2f} cm",
        xy=(10.0, spwm_m[-1]),
        xytext=(5.8, 0.72),
        fontsize=6.8, fontweight="bold", color=c_spwm,
        arrowprops=dict(arrowstyle="->", color=c_spwm, lw=0.8, shrinkA=1, shrinkB=2),
        zorder=5,
    )

    ax_a.set_xlim(-3.4, 10.6)
    ax_a.set_ylim(0.4, 3.45)
    ax_a.set_xticks([-3, 0, 5, 10])
    ax_a.set_yticks([1.0, 2.0, 3.0])
    ax_a.set_xlabel("Step Offset ($t - t_c$)", labelpad=2.0)
    ax_a.set_ylabel("EE Error (cm)", labelpad=2.0)
    ax_a.set_title("(a) Loaded-Lift Settling", pad=7.0)

    # Panel (b): True 4-Criterion Failure Breakdown (111 / 300 failed)
    style_axis(ax_b, grid_axis="x")
    labels = ["Final SO(3)\n≥ 0.05 rad", "Pos. ≥ 3 cm", "No Latch", "Term. Vel."]
    counts = [int(fb["final_rot_ge_005rad"]), int(fb["pos_ge_3cm"]), int(fb["no_latch"]), int(fb["vel_fail"])]
    colors = [c_callout, c_amber, "#64748B", "#94A3B8"]
    y_pos = np.arange(len(labels))[::-1]

    bars = ax_b.barh(y_pos, counts, height=0.58, color=colors, edgecolor=c_dark, linewidth=0.45, zorder=3)
    for idx, (bar, cnt) in enumerate(zip(bars, counts)):
        txt = f"{cnt} ({int(fb['so3_only'])} only)" if idx == 0 else f"{cnt}"
        ax_b.text(
            cnt + 2.0, bar.get_y() + bar.get_height() / 2.0,
            txt, va="center", ha="left", fontsize=6.6,
            fontweight="bold" if idx == 0 else "normal",
            color=c_callout if idx == 0 else c_dark,
            zorder=5,
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, fontsize=6.6)
    ax_b.set_xlim(0, 145)
    ax_b.set_xticks([0, 50, 100])
    ax_b.set_xlabel("Failed Eps. ($N=300$)", labelpad=2.0)
    ax_b.set_title(f"(b) Misses ({fb['failed']}/{fb['total']})", pad=7.0)

    handles, leg_labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles[::-1], leg_labels[::-1],
        loc="upper center", bbox_to_anchor=(0.35, 0.995),
        ncol=3, frameon=False, fontsize=6.8, handlelength=1.1, handletextpad=0.3, columnspacing=0.6,
    )

    return save_publication_figure(
        fig, "fig2_forensics_n300", out_dir=out_dir,
        column_mode="single", pad_inches=0.02, use_tight_bbox=True,
    )


if __name__ == "__main__":
    pdf_p, png_p, (w, h) = build_fig2_n300()
    print(f"[Fig 2 N=300] Saved {pdf_p} ({w:.3f} in x {h:.3f} in) and {png_p}")
