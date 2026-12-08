#!/usr/bin/env python3
"""Generate Figure 2: Dual Event Streams & Episode Gating Protocol (6.5 x 2.7 in)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import chronicle
import matplotlib
matplotlib.use("Agg")
import chronicle
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Patch
import chronicle
import matplotlib.pyplot as plt
import numpy as np

_FIG_DIR = str(Path(__file__).resolve().parent)
if _FIG_DIR not in sys.path:
    sys.path.insert(0, _FIG_DIR)

from data_loader import load_heldout_event_pair
from plot_style import (
    FIGURES_DIR,
    PALETTE,
    apply_publication_style,
    save_publication_figure,
    style_axis,
)


def _hex_to_rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _events_to_rgb(on_ch: np.ndarray, off_ch: np.ndarray) -> np.ndarray:
    """Render 32x32 ON/OFF channels: ON=#0072B2, OFF=#D55E00, zero=#FFFFFF."""
    rgb = np.ones((on_ch.shape[0], on_ch.shape[1], 3), dtype=np.float32)
    on_mask = on_ch > 0.0
    off_mask = off_ch > 0.0
    blue = _hex_to_rgb(PALETTE["spwm"])
    verm = _hex_to_rgb(PALETTE["deep_gru"])
    rgb[off_mask] = verm
    rgb[on_mask] = blue
    both_mask = on_mask & off_mask
    if np.any(both_mask):
        rgb[both_mask] = 0.5 * (blue + verm)
    return rgb


def build_fig2_event_protocol(
    out_dir: Path = FIGURES_DIR,
    event_data: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build Figure 2: Dual Event Streams (a) & Episode Gating Protocol (b)."""
    apply_publication_style()
    if event_data is None:
        event_data = load_heldout_event_pair(traj_id=3608, step_offset_from_tc=2, noise_prob=0.01, seed=42)

    clean_4ch = event_data["clean_4ch"]
    noisy_4ch = event_data["noisy_4ch"]
    traj_id = event_data["traj_id"]
    t_step = event_data["t"]
    t_c = event_data["t_c"]

    fig = plt.figure(figsize=(6.42, 2.70))
    outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[0.42, 0.58], wspace=0.45
    )

    # ------------------------------------------------------------------
    # Panel (a): 2x2 Event-Camera Grid (Clean vs 1.0% Noise, Global vs Wrist)
    # ------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[0], hspace=0.14, wspace=0.14
    )

    tiles = [
        (0, 0, _events_to_rgb(clean_4ch[0], clean_4ch[1]), "Clean Nominal", "Global Cam\n($E_t^{\\mathrm{global}}$)"),
        (0, 1, _events_to_rgb(noisy_4ch[0], noisy_4ch[1]), "1.0% Noise\n(Filter OFF)", None),
        (1, 0, _events_to_rgb(clean_4ch[2], clean_4ch[3]), None, "Wrist Cam\n($E_t^{\\mathrm{wrist}}$)"),
        (1, 1, _events_to_rgb(noisy_4ch[2], noisy_4ch[3]), None, None),
    ]

    axes_a = []
    for r, c, img, col_title, row_label in tiles:
        ax_tile = fig.add_subplot(gs_a[r, c])
        ax_tile.imshow(img, interpolation="nearest", aspect="equal")
        ax_tile.set_xticks([])
        ax_tile.set_yticks([])
        for sp in ax_tile.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.75)
            sp.set_color("#1F2937")
        if col_title:
            ax_tile.set_title(col_title, fontsize=7.6, fontweight="bold", pad=5)
        if row_label:
            ax_tile.set_ylabel(row_label, fontsize=7.5, fontweight="bold", labelpad=3)
        axes_a.append(ax_tile)

    # Compact ON/OFF legend cleanly below bottom row, and traj/step note below that
    legend_handles = [
        Patch(facecolor=PALETTE["spwm"], edgecolor="#1F2937", linewidth=0.5, label="ON ($+$)"),
        Patch(facecolor=PALETTE["deep_gru"], edgecolor="#1F2937", linewidth=0.5, label="OFF ($-$)"),
        Patch(facecolor="#FFFFFF", edgecolor="#1F2937", linewidth=0.5, label="Zero"),
    ]
    axes_a[2].legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(-0.05, -0.06),
        ncol=3,
        fontsize=6.8,
        handlelength=0.9,
        handletextpad=0.30,
        columnspacing=0.60,
        frameon=False,
    )
    axes_a[2].text(
        0.0,
        -0.36,
        f"Test traj {traj_id}, step $t={t_step}$ ($t_c={t_c}$)",
        transform=axes_a[2].transAxes,
        fontsize=7.0,
        color=PALETTE["ink_muted"],
        ha="left",
        va="top",
    )

    # ------------------------------------------------------------------
    # Panel (b): Closed-Loop Horizon & Trust-Region Gating Timeline
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[1])
    style_axis(ax_b, grid_axis="x", despine_top=False, despine_right=True)
    ax_b.set_xlim(0, 104)
    ax_b.set_ylim(0.0, 4.45)
    ax_b.set_yticks([0.75, 1.85, 2.95, 3.88])
    ax_b.set_yticklabels(
        [
            "100-All\n" + r"($\phi_t \equiv 1$)",
            "100-Win\n" + r"($\phi_t = 1$ win.)",
            "31-Step PIL\n(1.55 s)",
            "Phases &\nContact $t_c$",
        ],
        fontsize=7.3,
    )
    ax_b.set_xlabel("Control Step $t$ (at 20 Hz)", fontsize=8.4)
    ax_b.set_xticks([0, 20, 40, 60, 80, 104])

    ax_top = ax_b.twiny()
    ax_top.set_xlim(0.0, 104.0 / 20.0)
    ax_top.set_xticks([0.0, 1.0, 2.0, 3.0, 4.0, 5.2])
    ax_top.set_xlabel("Elapsed Time (s)", fontsize=8.1, labelpad=4)
    ax_top.tick_params(axis="x", labelsize=7.4)
    ax_top.spines["right"].set_visible(False)

    t_start = 4
    w_lo, w_hi = t_c - 7, t_c + 6
    t_31_end = t_c + 10

    ax_b.axvline(t_c, color=PALETTE["deep_gru"], linestyle="--", linewidth=1.0, zorder=2)
    ax_b.text(
        t_c + 1.5,
        4.35,
        r"Latch $t_c$",
        fontsize=7.4,
        fontweight="bold",
        color=PALETTE["deep_gru"],
        va="top",
        ha="left",
    )

    ax_b.axvspan(w_lo, w_hi, color=PALETTE["ood_teal"], alpha=0.12, zorder=1)

    def _bar(y_center: float, x0: float, x1: float, h: float, fc: str, ec: str, text: str = "", text_color: str = "#FFFFFF", fs: float = 6.8) -> None:
        rect = FancyBboxPatch(
            (x0, y_center - h / 2),
            x1 - x0,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.75,
            zorder=3,
        )
        ax_b.add_patch(rect)
        if text:
            ax_b.text(
                0.5 * (x0 + x1),
                y_center,
                text,
                ha="center",
                va="center",
                fontsize=fs,
                fontweight="bold",
                color=text_color,
                zorder=4,
            )

    # Row 4: Phases
    _bar(3.88, 0, t_start, 0.40, "#374151", "#111827", "")
    ax_b.text(0.5, 4.14, "Burn-in", fontsize=6.3, ha="left", va="bottom", color=PALETTE["ink_dark"])
    _bar(3.88, t_start, t_c, 0.40, "#DBEAFE", PALETTE["spwm"], "Approach", text_color=PALETTE["spwm"], fs=6.8)
    _bar(3.88, t_c, 104, 0.40, "#F3F4F6", PALETTE["neutral"], "Post-Latch Transport", text_color=PALETTE["ink_dark"], fs=6.8)

    # Row 3: 31-step (1.55 s) Lift
    _bar(2.95, t_31_end - 31, t_31_end, 0.40, PALETTE["spwm"], "#005587", "31-step (1.55 s)", fs=6.6)
    ax_b.text(t_31_end + 1.8, 2.95, r"ends $t_c{+}10$", fontsize=6.8, va="center", ha="left", color=PALETTE["spwm"])

    # Row 2: 100-Win
    _bar(1.85, 5, 104, 0.34, "#E5E7EB", "#9CA3AF", "")
    _bar(1.85, w_lo, w_hi, 0.40, PALETTE["ood_teal"], "#006B4E", r"$\phi_t{=}1$", fs=6.6)
    ax_b.text(71, 1.85, "Background stepping ($w_t=0$)", fontsize=6.6, va="center", ha="center", color=PALETTE["ink_muted"])
    ax_b.text(
        0.5 * (w_lo + w_hi),
        1.42,
        r"$[t_c{-}7,\, t_c{+}6]$ (14 steps)",
        fontsize=6.4,
        ha="center",
        va="top",
        color=PALETTE["ood_teal"],
        fontweight="bold",
    )

    # Row 1: 100_all
    _bar(0.75, 5, 104, 0.40, PALETTE["ood_teal"], "#006B4E", r"100-step (5.0 s) Continuous TR Gating ($\phi_t \equiv 1$)", fs=6.8)

    # Align (a) and (b) panel labels to the exact same top baseline
    fig.canvas.draw()
    pos_a = axes_a[0].get_position()
    pos_b = ax_b.get_position()
    y_top_label = pos_b.y1 + 0.085
    fig.text(
        pos_a.x0 - 0.055,
        y_top_label,
        "(a)",
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["ink_dark"],
    )
    fig.text(
        pos_b.x0 - 0.075,
        y_top_label,
        "(b)",
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["ink_dark"],
    )

    return save_publication_figure(fig, "fig2_event_protocol", out_dir=out_dir)


if __name__ == "__main__":
    pdf_p, png_p, dims = build_fig2_event_protocol()
    chronicle.log_file_saved(f"{pdf_p} ({dims[0]:.2f} x {dims[1]:.2f} in) and {png_p}")
