#!/usr/bin/env python3
"""Generate Figure 3: Closed-Loop Robustness & Compute Pareto Trade-Off (6.5 x 2.8 in)."""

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

from data_loader import SEEDS, load_and_verify_all_data
from plot_style import (
    FIGURES_DIR,
    PALETTE,
    apply_publication_style,
    save_publication_figure,
    style_axis,
)


def _draw_bracket(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y_base: float,
    h_tick: float,
    label: str,
    color: str = "#111827",
) -> None:
    ax.plot(
        [x0, x0, x1, x1],
        [y_base - h_tick, y_base, y_base, y_base - h_tick],
        color=color,
        linewidth=0.85,
        zorder=5,
    )
    ax.text(
        0.5 * (x0 + x1),
        y_base + 1.5,
        label,
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=color,
        zorder=6,
    )


def build_fig3_robustness_pareto(
    out_dir: Path = FIGURES_DIR,
    data: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build Figure 3: 31-Step Task Success (a) & Compute-Performance Pareto (b)."""
    apply_publication_style()
    if data is None:
        data = load_and_verify_all_data()

    per_seed = data["per_seed_metrics"]
    rssm_tr = data["rssm_tr"]
    power_mw = data["power_mw"]

    fig = plt.figure(figsize=(6.42, 2.80))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.25)

    # ------------------------------------------------------------------
    # Panel (a): 31-Step Task Success Across Regimes (N=300 pooled, 3 seeds)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    style_axis(ax_a, grid_axis="y")

    suites = [
        ("31_nominal", "Nominal"),
        ("noise1pct_foff", "1.0% Noise\n(Filter OFF)"),
        ("ood_480kg", "4.80 kg\nOOD"),
    ]
    model_specs = [
        ("spwm", "SpikeWM", PALETTE["spwm"]),
        ("spwm_lif", "SpikeWM-LIF", PALETTE["spwm_lif"]),
        ("ann_rate", "SpikeWM-Rate", PALETTE["spwm_rate"]),
        ("deep_gru", "Deep GRU", PALETTE["deep_gru"]),
    ]
    seed_markers = {42: "o", 101: "s", 2024: "^"}
    seed_jitters = {42: -0.022, 101: 0.0, 2024: 0.022}

    x_groups = np.arange(len(suites), dtype=float)
    bar_w = 0.19
    offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, len(model_specs))

    for m_idx, (m_key, m_label, m_col) in enumerate(model_specs):
        means = []
        for s_key, _ in suites:
            vals = [per_seed[m_key][s_key][s]["succ_pct"] for s in SEEDS]
            means.append(float(np.mean(vals)))

        xs = x_groups + offsets[m_idx]
        ax_a.bar(
            xs,
            means,
            width=bar_w * 0.90,
            color=m_col,
            alpha=0.82,
            edgecolor="#1F2937",
            linewidth=0.55,
            label=m_label,
            zorder=3,
        )

        # Individual seed markers
        for g_idx, (s_key, _) in enumerate(suites):
            for seed in SEEDS:
                val = per_seed[m_key][s_key][seed]["succ_pct"]
                ax_a.scatter(
                    xs[g_idx] + seed_jitters[seed],
                    val,
                    marker=seed_markers[seed],
                    s=16,
                    facecolor="#FFFFFF",
                    edgecolor="#111827",
                    linewidth=0.75,
                    zorder=5,
                )

    # Headline paired difference brackets: SpikeWM (idx 0) vs Deep GRU (idx 3)
    # 1.0% Noise (group 1)
    _draw_bracket(
        ax_a,
        x0=x_groups[1] + offsets[0],
        x1=x_groups[1] + offsets[3],
        y_base=93.5,
        h_tick=3.0,
        label="+44.0 pp",
        color=PALETTE["spwm"],
    )
    # 4.80 kg OOD (group 2)
    _draw_bracket(
        ax_a,
        x0=x_groups[2] + offsets[0],
        x1=x_groups[2] + offsets[3],
        y_base=84.5,
        h_tick=3.0,
        label="+13.3 pp",
        color=PALETTE["spwm"],
    )

    ax_a.set_xticks(x_groups)
    ax_a.set_xticklabels([s[1] for s in suites], fontsize=8.0)
    ax_a.set_ylabel("31-Step Task Success (%)", fontsize=8.6)
    ax_a.set_ylim(0, 122)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])

    # Combined legend: models (top) + seeds (compact)
    seed_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor="#111827", markersize=4.0, label="Seed 42"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#FFFFFF", markeredgecolor="#111827", markersize=4.0, label="Seed 101"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#FFFFFF", markeredgecolor="#111827", markersize=4.2, label="Seed 2024"),
    ]
    leg1 = ax_a.legend(
        loc="upper right",
        bbox_to_anchor=(1.02, 1.02),
        ncol=2,
        fontsize=6.5,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=0.50,
        frameon=False,
    )
    ax_a.add_artist(leg1)
    ax_a.legend(
        handles=seed_handles,
        loc="upper left",
        bbox_to_anchor=(-0.02, 1.02),
        ncol=1,
        fontsize=6.4,
        handletextpad=0.20,
        labelspacing=0.18,
        frameon=False,
    )

    ax_a.text(
        -0.14,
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
    # Panel (b): Compute-Performance Pareto Frontier
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    style_axis(ax_b, grid_axis="both")

    # 50 ms real-time budget line
    ax_b.axvline(50.0, color=PALETTE["neutral"], linestyle="--", linewidth=1.0, zorder=2)
    ax_b.text(
        49.0,
        99.5,
        "20 Hz budget\n(50 ms)",
        ha="right",
        va="top",
        fontsize=7.2,
        color=PALETTE["neutral"],
        fontweight="bold",
    )

    pareto_models = [
        ("spwm", "SpikeWM", PALETTE["spwm"], f"SpikeWM\n({power_mw['spwm']:.1f} mW)", (1.7, 1.5), "left"),
        ("spwm_lif", "SpikeWM-LIF", PALETTE["spwm_lif"], f"SpikeWM-LIF\n({power_mw['spwm']:.1f} mW)", (1.7, 2.5), "left"),
        ("ann_rate", "SpikeWM-Rate", PALETTE["spwm_rate"], f"SpikeWM-Rate\n({power_mw['ann_rate']:.1f} mW)", (1.7, -12.8), "left"),
        ("deep_gru", "Deep GRU", PALETTE["deep_gru"], f"Deep GRU\n({power_mw['deep_gru']:.1f} mW)", (-0.6, 8.2), "center"),
    ]

    for m_key, _, m_col, label_txt, (dx, dy), ha_align in pareto_models:
        lat = float(np.mean([per_seed[m_key]["31_nominal"][s]["latency_ms"] for s in SEEDS]))
        nom = float(np.mean([per_seed[m_key]["31_nominal"][s]["succ_pct"] for s in SEEDS]))
        noise = float(np.mean([per_seed[m_key]["noise1pct_foff"][s]["succ_pct"] for s in SEEDS]))

        # Slight horizontal offset for ann_rate so its markers and arrow do not
        # overlap with spwm_lif (lat ~22.4 vs 23.1 ms, nom ~59.3 vs 60.0%).
        x_pos = lat - 0.35 if m_key == "ann_rate" else lat
        x_nom = x_pos
        x_noise = x_pos

        # Vertical dashed arrow from Nominal -> 1.0% Noise when separated vertically
        if abs(nom - noise) >= 3.0:
            ax_b.annotate(
                "",
                xy=(x_noise, noise),
                xytext=(x_nom, nom),
                arrowprops=dict(
                    arrowstyle="-|>",
                    mutation_scale=8.0,
                    color=m_col,
                    lw=1.0,
                    ls="--",
                    shrinkA=3.5,
                    shrinkB=3.5,
                ),
                zorder=3,
            )
        ax_b.scatter(
            x_nom,
            nom,
            marker="o",
            s=36,
            facecolor=m_col,
            edgecolor="#111827",
            linewidth=0.7,
            zorder=5,
        )
        ax_b.scatter(
            x_noise,
            noise,
            marker="D",
            s=25,
            facecolor="#FFFFFF",
            edgecolor=m_col,
            linewidth=0.95,
            zorder=5,
        )
        ax_b.text(
            lat + dx,
            nom + dy,
            label_txt,
            fontsize=6.8,
            linespacing=1.08,
            fontweight="bold" if m_key == "spwm" else "normal",
            color=m_col if m_key in ("spwm", "deep_gru") else PALETTE["ink_dark"],
            ha=ha_align,
            va="center",
            zorder=6,
        )

    # Continuous RSSM (pre-DAgger) — Nominal only
    rssm_lat = float(rssm_tr["mean_latency_ms"])
    rssm_nom = float(rssm_tr["mean_succ_pct"])
    ax_b.scatter(
        rssm_lat,
        rssm_nom,
        marker="o",
        s=36,
        facecolor=PALETTE["rssm"],
        edgecolor="#111827",
        linewidth=0.7,
        zorder=5,
    )
    ax_b.text(
        rssm_lat + 1.5,
        rssm_nom + 2.0,
        f"Cont. RSSM\n({power_mw['rssm']:.1f} mW)",
        fontsize=7.0,
        color=PALETTE["ink_dark"],
        ha="left",
        va="center",
        zorder=6,
    )

    ax_b.set_xlim(18, 53)
    ax_b.set_ylim(0, 102)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("CPU Latency (ms/step)", fontsize=8.6)
    ax_b.set_ylabel("31-Step Task Success (%)", fontsize=8.6)

    # Marker legend
    marker_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#374151", markeredgecolor="#111827", markersize=4.8, label="Nominal"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#FFFFFF", markeredgecolor="#374151", markersize=4.5, label="1.0% Noise"),
    ]
    ax_b.legend(
        handles=marker_handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 1.02),
        ncol=1,
        fontsize=7.0,
        handletextpad=0.3,
        labelspacing=0.25,
        frameon=False,
    )

    ax_b.text(
        -0.16,
        1.04,
        "(b)",
        transform=ax_b.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["ink_dark"],
    )

    return save_publication_figure(fig, "fig3_robustness_pareto", out_dir=out_dir)


if __name__ == "__main__":
    pdf_p, png_p, dims = build_fig3_robustness_pareto()
    chronicle.log_file_saved(f"{pdf_p} ({dims[0]:.2f} x {dims[1]:.2f} in) and {png_p}")
