#!/usr/bin/env python3
"""Generate Figure 1: Decoupled SpikeWM Architecture & Runtime Loop (6.5 x 2.5 in)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Tuple

import chronicle
import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import chronicle
import matplotlib.pyplot as plt

_FIG_DIR = str(Path(__file__).resolve().parent)
if _FIG_DIR not in sys.path:
    sys.path.insert(0, _FIG_DIR)

from plot_style import (
    FIGURES_DIR,
    PALETTE,
    apply_publication_style,
    save_publication_figure,
)


def _draw_zone(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    facecolor: str,
    edgecolor: str,
    label_fs: float = 7.8,
) -> None:
    zone = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.015",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.95,
        zorder=1,
    )
    ax.add_patch(zone)
    ax.text(
        x + 0.012,
        y + h - 0.020,
        label,
        ha="left",
        va="top",
        fontsize=label_fs,
        fontweight="bold",
        color=edgecolor,
        zorder=2,
    )


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#0072B2",
    lw: float = 0.85,
    title_fs: float = 7.6,
    body_fs: float = 6.7,
    zorder: int = 3,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.005,rounding_size=0.013",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)
    cx = x + 0.5 * w
    if body:
        ax.text(
            cx,
            y + 0.68 * h,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=PALETTE["ink_dark"],
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + 0.28 * h,
            body,
            ha="center",
            va="center",
            fontsize=body_fs,
            color=PALETTE["ink_muted"],
            linespacing=1.18,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            y + 0.50 * h,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=PALETTE["ink_dark"],
            zorder=zorder + 1,
        )


def _draw_arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = "#1F2937",
    lw: float = 1.05,
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=8.5,
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_ortho_arrow(
    ax: plt.Axes,
    points: list[Tuple[float, float]],
    color: str = "#1F2937",
    lw: float = 1.05,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    """Draw a multi-segment orthogonal polyline ending with an arrowhead."""
    if len(points) >= 3:
        xs = [p[0] for p in points[:-1]]
        ys = [p[1] for p in points[:-1]]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=lw,
            linestyle=ls,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )
    _draw_arrow(ax, points[-2], points[-1], color=color, lw=lw, ls=ls, zorder=zorder)


def build_fig1_architecture(
    out_dir: Path = FIGURES_DIR,
) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build Figure 1: Clean High-Whitespace SpikeWM Architecture Block Diagram."""
    apply_publication_style()
    fig = plt.figure(figsize=(6.42, 2.68))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    frozen_fill = "#EDF6FC"
    frozen_edge = PALETTE["spwm"]

    # ------------------------------------------------------------------
    # Zone 1: Perception Branch (Top Band)
    # ------------------------------------------------------------------
    _draw_zone(
        ax,
        x=0.010,
        y=0.580,
        w=0.980,
        h=0.395,
        label="1. Perception Branch (20 Hz, Frozen after Phase 0; 159.0k active params)",
        facecolor="#F4F9FD",
        edgecolor=frozen_edge,
        label_fs=7.9,
    )

    _draw_box(
        ax,
        x=0.024,
        y=0.618,
        w=0.138,
        h=0.255,
        title=r"Event Frames $E_t$",
        body="Global + Wrist\n" + r"($4\times 32\times 32$)",
        facecolor="#FFFFFF",
        edgecolor=frozen_edge,
    )
    _draw_box(
        ax,
        x=0.200,
        y=0.618,
        w=0.184,
        h=0.255,
        title="Dual-Stream CNN",
        body=r"+ SpatialSoftmax" + "\n" + r"$\to$ sensory $x_t$",
        facecolor=frozen_fill,
        edgecolor=frozen_edge,
    )
    _draw_box(
        ax,
        x=0.422,
        y=0.618,
        w=0.126,
        h=0.255,
        title="Pred. Error",
        body=r"$\varepsilon_t = x_t - W_{\mathrm{sens}} z_{t-1}$",
        facecolor="#FFFFFF",
        edgecolor=frozen_edge,
        body_fs=6.4,
    )
    _draw_box(
        ax,
        x=0.586,
        y=0.618,
        w=0.214,
        h=0.255,
        title="Dual-Timescale ALIF",
        body="Fast / slow pools\n+ Stasis Gate",
        facecolor=frozen_fill,
        edgecolor=frozen_edge,
    )
    _draw_box(
        ax,
        x=0.838,
        y=0.618,
        w=0.138,
        h=0.255,
        title="Observed State",
        body=r"$z_{\mathrm{obs}} = [q_{\mathrm{obs}}, p_{\mathrm{obs}}]$",
        facecolor="#E1F0FA",
        edgecolor=frozen_edge,
    )

    _draw_arrow(ax, (0.168, 0.745), (0.194, 0.745), color=frozen_edge)
    _draw_arrow(ax, (0.390, 0.745), (0.416, 0.745), color=frozen_edge)
    _draw_arrow(ax, (0.554, 0.745), (0.580, 0.745), color=frozen_edge)
    _draw_arrow(ax, (0.806, 0.745), (0.832, 0.745), color=frozen_edge)

    # ------------------------------------------------------------------
    # Zone 2: Planning Branch (Bottom-Left)
    # ------------------------------------------------------------------
    _draw_zone(
        ax,
        x=0.010,
        y=0.088,
        w=0.568,
        h=0.402,
        label="2. Planning Branch (Batched CPU MPPI: 768 rollouts/step)",
        facecolor="#FFF8F2",
        edgecolor=PALETTE["deep_gru"],
        label_fs=7.6,
    )

    _draw_box(
        ax,
        x=0.024,
        y=0.125,
        w=0.162,
        h=0.272,
        title=r"Surrogate $\mathcal{M}_1$",
        body="Dissipative (158.9k)\n" + r"Inputs: $(z_t, u_t)$",
        facecolor="#FFFFFF",
        edgecolor=PALETTE["deep_gru"],
        title_fs=7.3,
        body_fs=6.5,
    )
    # Kinematic Decoder styled with frozen Zone-1 fill/border!
    _draw_box(
        ax,
        x=0.224,
        y=0.125,
        w=0.160,
        h=0.272,
        title="Kinematic Decoder",
        body=r"$(D_q, D_v)$; frozen" + "\n(Phase-0 stack)",
        facecolor=frozen_fill,
        edgecolor=frozen_edge,
        title_fs=7.2,
        body_fs=6.5,
    )
    _draw_box(
        ax,
        x=0.422,
        y=0.125,
        w=0.142,
        h=0.272,
        title=r"$SE(3)$ MPPI Cost",
        body=r"Selects $u_{\mathrm{exec}}$" + "\n" + r"$\to z_{\mathrm{pred}}$",
        facecolor="#FEF2E8",
        edgecolor=PALETTE["deep_gru"],
        title_fs=7.2,
        body_fs=6.5,
    )

    _draw_arrow(ax, (0.192, 0.261), (0.218, 0.261), color=PALETTE["deep_gru"])
    _draw_arrow(ax, (0.390, 0.261), (0.416, 0.261), color=PALETTE["deep_gru"])

    # ------------------------------------------------------------------
    # Zone 3: Trust-Region Visual Gating (Bottom-Right)
    # ------------------------------------------------------------------
    _draw_zone(
        ax,
        x=0.642,
        y=0.088,
        w=0.348,
        h=0.402,
        label="3. Trust-Region Visual Gating",
        facecolor="#F2F9F6",
        edgecolor=PALETTE["ood_teal"],
        label_fs=7.6,
    )

    _draw_box(
        ax,
        x=0.656,
        y=0.125,
        w=0.320,
        h=0.272,
        title=r"Innovation Gate ($\delta_{q,t} < \tau_{\mathrm{tr}}$)",
        body=r"$z_{t+1} = (1 - w_t) z_{\mathrm{pred}} + w_t z_{\mathrm{obs}}$"
        + "\n"
        + r"($w_t = 0$ outside active gate)",
        facecolor="#E8F6F0",
        edgecolor=PALETTE["ood_teal"],
        title_fs=7.3,
        body_fs=6.6,
    )

    # Inter-zone routing arrows
    # z_obs from Zone 1 -> Zone 3
    _draw_arrow(ax, (0.907, 0.612), (0.907, 0.403), color=frozen_edge, lw=1.15)
    ax.text(
        0.916,
        0.535,
        r"$z_{\mathrm{obs}}$",
        fontsize=7.5,
        fontweight="bold",
        color=frozen_edge,
        ha="left",
        va="center",
    )

    # z_pred from Zone 2 -> Zone 3 (in wide whitespace gap 0.584..0.636)
    _draw_arrow(ax, (0.570, 0.261), (0.650, 0.261), color=PALETTE["deep_gru"], lw=1.15)
    ax.text(
        0.610,
        0.285,
        r"$z_{\mathrm{pred}}$",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["deep_gru"],
        ha="center",
        va="bottom",
    )

    # Orthogonal u_exec control-loop arrow: SE(3) MPPI Cost -> Robot / Env. -> Event Frames
    _draw_ortho_arrow(
        ax,
        [(0.462, 0.403), (0.462, 0.535), (0.093, 0.535), (0.093, 0.612)],
        color=PALETTE["ink_dark"],
        lw=1.05,
        ls="-",
        zorder=4,
    )
    ax.text(
        0.277,
        0.535,
        r"$u_{\mathrm{exec}} \to$ Robot / Env.",
        fontsize=6.7,
        fontweight="bold",
        color=PALETTE["ink_dark"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#D1D5DB", lw=0.6),
        zorder=6,
    )

    # Orthogonal Pred. Error feedback arrow: Innovation Gate -> Pred. Error
    _draw_ortho_arrow(
        ax,
        [(0.872, 0.403), (0.872, 0.535), (0.485, 0.535), (0.485, 0.612)],
        color=PALETTE["ood_teal"],
        lw=1.05,
        ls="--",
        zorder=4,
    )

    # Orthogonal Sync feedback arrow cleanly below Zone 2
    _draw_ortho_arrow(
        ax,
        [(0.700, 0.119), (0.700, 0.040), (0.105, 0.040), (0.105, 0.119)],
        color=PALETTE["ood_teal"],
        lw=1.1,
        ls="--",
        zorder=4,
    )
    ax.text(
        0.402,
        0.040,
        r"Sync $z_{t+1} \to z_t$ (planner) & $z_{t-1}$ (estimator)",
        fontsize=6.7,
        fontweight="bold",
        color=PALETTE["ood_teal"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.95),
        zorder=6,
    )

    # Compact legend for blue frozen fill (bottom-right whitespace below Zone 3)
    swatch = FancyBboxPatch(
        (0.752, 0.025),
        0.024,
        0.030,
        boxstyle="round,pad=0.002,rounding_size=0.005",
        facecolor=frozen_fill,
        edgecolor=frozen_edge,
        linewidth=0.85,
        zorder=5,
    )
    ax.add_patch(swatch)
    ax.text(
        0.784,
        0.040,
        "Blue fill = Phase-0 frozen",
        fontsize=6.8,
        color=PALETTE["ink_dark"],
        ha="left",
        va="center",
        zorder=5,
    )

    return save_publication_figure(fig, "fig1_architecture", out_dir=out_dir)


if __name__ == "__main__":
    pdf_p, png_p, dims = build_fig1_architecture()
    chronicle.log_file_saved(f"{pdf_p} ({dims[0]:.2f} x {dims[1]:.2f} in) and {png_p}")
