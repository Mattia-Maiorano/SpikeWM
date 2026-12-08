#!/usr/bin/env python3
"""Generate Figure 4: Two-Panel w_null Sweep on Val [3200, 3249] (6.5 x 2.5 in)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import chronicle
import matplotlib
matplotlib.use("Agg")
import chronicle
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import chronicle
import matplotlib.pyplot as plt
import numpy as np

_FIG_DIR = str(Path(__file__).resolve().parent)
if _FIG_DIR not in sys.path:
    sys.path.insert(0, _FIG_DIR)

from data_loader import load_and_verify_all_data
from plot_style import (
    FIGURES_DIR,
    PALETTE,
    apply_publication_style,
    save_publication_figure,
    style_axis,
)


def build_fig4_nullspace(
    out_dir: Path = FIGURES_DIR,
    data: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build Figure 4: 31-Step Val Success (a) & 100-All Position vs Rotation Trade-Off (b)."""
    apply_publication_style()
    if data is None:
        data = load_and_verify_all_data()

    sweep = data["wnull_sweep"]
    e2e = data["wnull_e2e"]

    fig = plt.figure(figsize=(6.42, 2.50))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.0], wspace=0.32)

    # True linear x-positions for w_null, plus a dedicated E2E column on the right
    x_vals = np.array([r["w_null"] for r in sweep], dtype=float)
    x_e2e = 2.32
    x_divider = 2.16
    x_ticks = [0.0, 0.5, 0.75, 1.0, 2.0, x_e2e]
    x_labels = ["0.0", "0.5", "0.75", "1.0", "2.0", "E2E\n(2.0)"]

    # ------------------------------------------------------------------
    # Panel (a): 31-Step Validation Success (%)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    style_axis(ax_a, grid_axis="y")

    nom_vals = [r["nom_succ"] for r in sweep]
    noise_vals = [r["noise_succ"] for r in sweep]
    ood_vals = [r["ood_succ"] for r in sweep]

    l_nom, = ax_a.plot(
        x_vals,
        nom_vals,
        color=PALETTE["spwm"],
        linestyle="-",
        marker="o",
        markersize=4.5,
        label="Nominal",
        zorder=4,
    )
    l_noise, = ax_a.plot(
        x_vals,
        noise_vals,
        color=PALETTE["rssm"],
        linestyle="-.",
        marker="D",
        markersize=4.0,
        label="1.0% Noise (Filter OFF)",
        zorder=4,
    )
    l_ood, = ax_a.plot(
        x_vals,
        ood_vals,
        color=PALETTE["ood_teal"],
        linestyle="--",
        marker="s",
        markersize=4.0,
        label="4.80 kg OOD",
        zorder=4,
    )

    ax_a.axvline(x_divider, color="#9CA3AF", linestyle=":", linewidth=0.95, zorder=2)

    # Deployed E2E CW->SA star markers at w_null = 2.00 in dedicated column
    ax_a.scatter(
        [x_e2e],
        [e2e["nom_succ"]],
        marker="*",
        s=85,
        facecolor=PALETTE["spwm"],
        edgecolor="#111827",
        linewidth=0.6,
        zorder=6,
    )
    ax_a.scatter(
        [x_e2e],
        [e2e["noise_succ"]],
        marker="*",
        s=85,
        facecolor=PALETTE["rssm"],
        edgecolor="#111827",
        linewidth=0.6,
        zorder=6,
    )
    ax_a.scatter(
        [x_e2e],
        [e2e["ood_succ"]],
        marker="*",
        s=85,
        facecolor=PALETTE["ood_teal"],
        edgecolor="#111827",
        linewidth=0.6,
        zorder=6,
    )
    s_e2e_legend = Line2D(
        [0],
        [0],
        marker="*",
        color="none",
        markerfacecolor="#FFFFFF",
        markeredgecolor="#111827",
        markeredgewidth=0.75,
        markersize=7.5,
        label=r"E2E CW$\to$SA ($w_{\mathrm{null}}=2.0$)",
    )

    ax_a.set_xticks(x_ticks)
    ax_a.set_xticklabels(x_labels, fontsize=7.6)
    ax_a.set_xlim(-0.12, 2.52)
    ax_a.set_ylim(50, 96)
    ax_a.set_yticks([50, 60, 70, 80, 90])
    ax_a.set_xlabel(r"Null-Space Weight $w_{\mathrm{null}}$", fontsize=8.6)
    ax_a.set_ylabel("31-Step Val Success (%)", fontsize=8.6)

    ax_a.legend(
        handles=[l_nom, l_noise, l_ood, s_e2e_legend],
        loc="lower right",
        bbox_to_anchor=(0.84, 0.02),
        ncol=1,
        fontsize=6.7,
        handlelength=1.4,
        labelspacing=0.25,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E5E7EB",
        framealpha=0.92,
    )

    ax_a.text(
        -0.16,
        1.04,
        "(a)",
        transform=ax_a.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["ink_dark"],
    )

    # ------------------------------------------------------------------
    # Panel (b): 100-Step (100-All) Position vs. Orientation Trade-Off
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    style_axis(ax_b, grid_axis="y", despine_right=False)

    ee_vals = [r["ee_100_all_cm"] for r in sweep]
    rot_vals = [r["rot_100_all_rad"] for r in sweep]

    l_ee, = ax_b.plot(
        x_vals,
        ee_vals,
        color=PALETTE["deep_gru"],
        linestyle="-",
        marker="^",
        markersize=4.5,
        label="100-All Term. EE Error (cm)",
        zorder=4,
    )
    ax_b.scatter(
        [x_e2e],
        [e2e["ee_100_all_cm"]],
        marker="*",
        s=85,
        facecolor=PALETTE["deep_gru"],
        edgecolor="#111827",
        linewidth=0.6,
        zorder=6,
    )

    ax_b.axvline(x_divider, color="#9CA3AF", linestyle=":", linewidth=0.95, zorder=2)

    ax_b.set_xticks(x_ticks)
    ax_b.set_xticklabels(x_labels, fontsize=7.6)
    ax_b.set_xlim(-0.12, 2.52)
    ax_b.set_ylim(3.2, 7.3)
    ax_b.set_xlabel(r"Null-Space Weight $w_{\mathrm{null}}$", fontsize=8.6)
    ax_b.set_ylabel("100-All Term. EE Error (cm)", fontsize=8.6, color=PALETTE["deep_gru"])
    ax_b.tick_params(axis="y", labelcolor=PALETTE["deep_gru"])

    # Right Y-axis: 100-All Final Rot (rad)
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color(PALETTE["spwm"])
    ax_b2.spines["right"].set_linewidth(0.70)

    l_rot, = ax_b2.plot(
        x_vals,
        rot_vals,
        color=PALETTE["spwm"],
        linestyle="--",
        marker="o",
        markersize=4.2,
        label="100-All Final Rot (rad)",
        zorder=4,
    )
    ax_b2.scatter(
        [x_e2e],
        [e2e["rot_100_all_rad"]],
        marker="*",
        s=85,
        facecolor=PALETTE["spwm"],
        edgecolor="#111827",
        linewidth=0.6,
        zorder=6,
    )
    ax_b2.set_ylabel("100-All Final Rot (rad)", fontsize=8.6, color=PALETTE["spwm"])
    ax_b2.tick_params(axis="y", labelcolor=PALETTE["spwm"], labelsize=8.0)
    ax_b2.set_ylim(0.112, 0.172)

    s_ee_legend = Line2D(
        [0],
        [0],
        marker="*",
        color="none",
        markerfacecolor="#FFFFFF",
        markeredgecolor="#111827",
        markeredgewidth=0.75,
        markersize=7.5,
        label=r"E2E CW$\to$SA ($w_{\mathrm{null}}=2.0$)",
    )

    ax_b.legend(
        handles=[l_ee, l_rot, s_ee_legend],
        loc="upper right",
        bbox_to_anchor=(1.01, 1.01),
        ncol=1,
        fontsize=6.7,
        handlelength=1.4,
        labelspacing=0.25,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E5E7EB",
        framealpha=0.92,
    )

    ax_b.text(
        -0.18,
        1.04,
        "(b)",
        transform=ax_b.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["ink_dark"],
    )

    return save_publication_figure(fig, "fig4_nullspace", out_dir=out_dir)


if __name__ == "__main__":
    pdf_p, png_p, dims = build_fig4_nullspace()
    chronicle.log_file_saved(f"{pdf_p} ({dims[0]:.2f} x {dims[1]:.2f} in) and {png_p}")
