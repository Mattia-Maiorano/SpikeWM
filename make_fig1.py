#!/usr/bin/env python3
"""Generate Figure 1: fig1_overview.pdf (Decoupled SPWM System Overview).

Specifications:
- Target dimensions: 3.50 in x 1.55 in.
- Horizontal left-to-right block diagram divided visually into two distinct
  shaded swimlanes (dashed rounded containers) emphasizing architectural decoupling:
  * Left Input Block: Unity PhysX 4 (20 Hz) + Dual 3D Event Cams (4x32x32)
    feeding Density-Gated Coincidence Filter (p_g > 0.005).
  * Top Swimlane - Frozen Perception (1x/step, 167k params, Blue tint):
    Global+Wrist CNN + Spatial Softmax -> Dual-Timescale ALIF (256 units,
    12.15% rate) + Anti-Evanescence Stasis Gate -> outputs z_obs = [q_t, p_t].
    Includes lock/snowflake badge indicating Frozen Phase 0.
  * Bottom Swimlane - Batched Imagination (7,680 rollouts/step, 159k params,
    Amber tint): Compact Dissipative Surrogate M_1(z_t, u_t) (CW->SA Stabilized)
    <-> 2-Stage SE(3) MPPI (H=10, K=256, N_iter=3, 23.5 ms CPU).
  * Right Convergence Block: Residual-Gated Handover (RGH) blending
    z_{t+1} = (1-w_t)z_pred + w_t z_obs -> Zero-Lag Kinematic Decoder ->
    Outer Servo Lead (q_cmd) looping back to Unity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

from plot_style import (
    FIGURES_DIR,
    PALETTE,
    apply_ieee_ral_style,
    save_publication_figure,
)


def _draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 0.75,
    linestyle: str = "-",
    pad: float = 0.004,
    rounding_size: float = 0.012,
    zorder: int = 2,
) -> FancyBboxPatch:
    """Draw a rounded rectangle strictly bounded within (x, y, w, h)."""
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={rounding_size}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    *,
    color: str = "#1F2937",
    lw: float = 0.75,
    style: str = "-|>,head_length=2.4,head_width=1.4",
    zorder: int = 5,
) -> FancyArrowPatch:
    """Draw a straight crisp arrow between p0 and p1."""
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        linewidth=lw,
        color=color,
        mutation_scale=1.0,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def build_fig1(out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build and export Figure 1 (Decoupled SPWM System Overview)."""
    apply_ieee_ral_style()

    # Canvas sized so tight export with 0.02 in pad yields strictly ~3.50 in x 1.54 in
    fig = plt.figure(figsize=(3.44, 1.50))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    c_blue = PALETTE["spwm_rgh"]       # #0072B2
    c_amber = PALETTE["gru_ol"]        # #E69F00
    c_rust = PALETTE["gru_rgh"]        # #D55E00
    c_slate = PALETTE["baseline_ref"]  # #666666
    c_dark = PALETTE["ink_dark"]       # #1F2937

    # -------------------------------------------------------------------------
    # 1. Left Input Column: Unity PhysX 4 + Coincidence Filter
    # -------------------------------------------------------------------------
    _draw_rounded_box(
        ax,
        0.012,
        0.560,
        0.200,
        0.415,
        facecolor="#F3F4F6",
        edgecolor="#4B5563",
        linewidth=0.80,
    )
    ax.text(
        0.112,
        0.882,
        "Unity PhysX 4 (20 Hz)",
        ha="center",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=c_dark,
        zorder=4,
    )
    ax.text(
        0.112,
        0.710,
        "Dual 3D Event Cams\n($4\\!\\times\\!32\\!\\times\\!32$ log-diff)\n+ Arm State $\\mathbf{q}_{\\mathrm{phys}}$",
        ha="center",
        va="center",
        fontsize=4.65,
        color="#374151",
        linespacing=1.18,
        zorder=4,
    )

    # Bottom-left: Density-Gated Coincidence Filter
    _draw_rounded_box(
        ax,
        0.012,
        0.135,
        0.200,
        0.340,
        facecolor="#EBF5FB",
        edgecolor=c_blue,
        linewidth=0.80,
    )
    ax.text(
        0.112,
        0.382,
        "Coincidence Filter",
        ha="center",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=c_blue,
        zorder=4,
    )
    ax.text(
        0.112,
        0.242,
        "Density-Gated Mask\n($p_g > 0.005$, $3\\!\\times\\!3$/$5\\!\\times\\!5$)",
        ha="center",
        va="center",
        fontsize=4.6,
        color=c_dark,
        linespacing=1.18,
        zorder=4,
    )

    # Arrow from Unity to Coincidence Filter
    _draw_arrow(ax, (0.112, 0.560), (0.112, 0.475), color=c_dark, lw=0.75)
    ax.text(
        0.122,
        0.518,
        "$\\mathbf{E}_t$",
        ha="left",
        va="center",
        fontsize=5.0,
        fontweight="bold",
        color=c_dark,
        zorder=5,
    )

    # -------------------------------------------------------------------------
    # 2. Top Swimlane: Frozen Perception (1x/step, 167k params, Blue tint)
    # -------------------------------------------------------------------------
    _draw_rounded_box(
        ax,
        0.234,
        0.560,
        0.514,
        0.415,
        facecolor="#EBF5FB",
        edgecolor=c_blue,
        linewidth=0.85,
        linestyle="--",
        rounding_size=0.016,
        zorder=1,
    )
    # Swimlane header (left-aligned, compact so it never touches the badge)
    ax.text(
        0.246,
        0.928,
        "Frozen Perception (1$\\times$/step, 167k)",
        ha="left",
        va="center",
        fontsize=4.65,
        fontweight="bold",
        color=c_blue,
        zorder=4,
    )
    # Lock / Snowflake badge for Frozen Phase 0 (right-aligned)
    _draw_rounded_box(
        ax,
        0.638,
        0.893,
        0.102,
        0.066,
        facecolor="#D4E6F1",
        edgecolor=c_blue,
        linewidth=0.60,
        pad=0.002,
        rounding_size=0.007,
        zorder=3,
    )
    ax.text(
        0.689,
        0.926,
        "Frozen Ph.0",
        ha="center",
        va="center",
        fontsize=4.4,
        fontweight="bold",
        color="#004C78",
        zorder=4,
    )

    # Inner Box 1 (Top Swimlane): Global+Wrist CNN + Spatial Softmax
    _draw_rounded_box(
        ax,
        0.246,
        0.582,
        0.230,
        0.288,
        facecolor="#FFFFFF",
        edgecolor=c_blue,
        linewidth=0.70,
        zorder=3,
    )
    ax.text(
        0.361,
        0.726,
        "Global+Wrist CNN\n+ Spatial Softmax\n($\\mathbf{k}_t\\!\\in\\!\\mathbb{R}^{32}, \\mathbf{x}_t\\!\\in\\!\\mathbb{R}^{128}$)",
        ha="center",
        va="center",
        fontsize=4.65,
        color=c_dark,
        linespacing=1.18,
        zorder=4,
    )

    # Inner Box 2 (Top Swimlane): Dual-Timescale ALIF + Stasis Gate
    _draw_rounded_box(
        ax,
        0.496,
        0.582,
        0.240,
        0.288,
        facecolor="#FFFFFF",
        edgecolor=c_blue,
        linewidth=0.70,
        zorder=3,
    )
    ax.text(
        0.616,
        0.726,
        "Dual-Timescale ALIF\n(256 units, 12.15% rate)\n+ Stasis Gate ($K_{\\mathrm{gate}}$)",
        ha="center",
        va="center",
        fontsize=4.65,
        color=c_dark,
        linespacing=1.18,
        zorder=4,
    )

    # Arrow from Coincidence Filter into Top Swimlane CNN
    ax.plot(
        [0.212, 0.223, 0.223],
        [0.305, 0.305, 0.726],
        color=c_blue,
        linewidth=0.75,
        zorder=4,
    )
    _draw_arrow(ax, (0.223, 0.726), (0.246, 0.726), color=c_blue, lw=0.75)

    # Arrow between CNN and ALIF
    _draw_arrow(ax, (0.476, 0.726), (0.496, 0.726), color=c_blue, lw=0.75)

    # -------------------------------------------------------------------------
    # 3. Bottom Swimlane: Batched Imagination (7,680 rollouts/step, 159k params)
    # -------------------------------------------------------------------------
    _draw_rounded_box(
        ax,
        0.234,
        0.120,
        0.514,
        0.390,
        facecolor="#FEF6E7",
        edgecolor=c_amber,
        linewidth=0.85,
        linestyle="--",
        rounding_size=0.016,
        zorder=1,
    )
    ax.text(
        0.246,
        0.468,
        "Batched Imagination (7,680 rollouts/step, 159k)",
        ha="left",
        va="center",
        fontsize=4.85,
        fontweight="bold",
        color="#B45309",
        zorder=4,
    )

    # Inner Box 1 (Bottom Swimlane): Compact Dissipative Surrogate M1
    _draw_rounded_box(
        ax,
        0.246,
        0.142,
        0.230,
        0.285,
        facecolor="#FFFFFF",
        edgecolor=c_amber,
        linewidth=0.70,
        zorder=3,
    )
    ax.text(
        0.361,
        0.284,
        "Dissipative Surrogate\n$\\mathcal{M}_1(\\mathbf{z}_t, \\mathbf{u}_t)$\n(CW$\\to$SA Stabilized)",
        ha="center",
        va="center",
        fontsize=4.65,
        color=c_dark,
        linespacing=1.18,
        zorder=4,
    )

    # Inner Box 2 (Bottom Swimlane): 2-Stage SE(3) MPPI
    _draw_rounded_box(
        ax,
        0.496,
        0.142,
        0.240,
        0.285,
        facecolor="#FFFFFF",
        edgecolor=c_rust,
        linewidth=0.70,
        zorder=3,
    )
    ax.text(
        0.616,
        0.284,
        "2-Stage $\\mathrm{SE}(3)$ MPPI\n($H\\!=\\!10, K\\!=\\!256, N_{\\mathrm{iter}}\\!=\\!3$)\n23.5 ms CPU | $\\mathbf{u}_{\\mathrm{exec}}$",
        ha="center",
        va="center",
        fontsize=4.65,
        color=c_dark,
        linespacing=1.18,
        zorder=4,
    )

    # Bidirectional arrows between M1 and MPPI
    _draw_arrow(ax, (0.476, 0.318), (0.496, 0.318), color="#B45309", lw=0.75)
    _draw_arrow(ax, (0.496, 0.250), (0.476, 0.250), color=c_rust, lw=0.75)

    # -------------------------------------------------------------------------
    # 4. Right Convergence Column: RGH Handover -> Decoder & Outer Servo Lead
    # -------------------------------------------------------------------------
    # Top-right: Residual-Gated Handover (RGH / HO2)
    _draw_rounded_box(
        ax,
        0.784,
        0.560,
        0.206,
        0.415,
        facecolor="#F0F9FF",
        edgecolor=c_blue,
        linewidth=0.85,
        zorder=3,
    )
    ax.text(
        0.887,
        0.882,
        "Residual-Gated\nHandover (RGH)",
        ha="center",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=c_blue,
        linespacing=1.12,
        zorder=4,
    )
    ax.text(
        0.887,
        0.700,
        "$\\mathbf{z}_{t+1} = (1\\!-\\!w_t)\\mathbf{z}_{\\mathrm{pred}}$\n$+\\; w_t\\mathbf{z}_{\\mathrm{obs}}$\n($\\mathbf{z} = [\\mathbf{q}_t, \\mathbf{p}_t]$)",
        ha="center",
        va="center",
        fontsize=4.65,
        color=c_dark,
        linespacing=1.18,
        zorder=4,
    )

    # Bottom-right: Zero-Lag Kinematic Decoder + Outer Servo Lead
    _draw_rounded_box(
        ax,
        0.784,
        0.135,
        0.206,
        0.340,
        facecolor="#F3F4F6",
        edgecolor="#374151",
        linewidth=0.80,
        zorder=3,
    )
    ax.text(
        0.887,
        0.390,
        "Zero-Lag Decoder\n& Outer Servo Lead",
        ha="center",
        va="center",
        fontsize=4.85,
        fontweight="bold",
        color=c_dark,
        linespacing=1.12,
        zorder=4,
    )
    ax.text(
        0.887,
        0.235,
        "$\\hat{\\mathbf{q}}^*_t, \\hat{\\mathbf{p}}^*_t \\to \\mathbf{q}_{\\mathrm{cmd}}$\n($k_{p,\\mathrm{outer}} = 4.0$)",
        ha="center",
        va="center",
        fontsize=4.65,
        color="#374151",
        linespacing=1.18,
        zorder=4,
    )

    # -------------------------------------------------------------------------
    # 5. Convergence & Loop-Closure Arrows
    # -------------------------------------------------------------------------
    # ALIF -> RGH (z_obs)
    _draw_arrow(ax, (0.736, 0.726), (0.784, 0.726), color=c_blue, lw=0.75)
    ax.text(
        0.761,
        0.755,
        "$\\mathbf{z}_{\\mathrm{obs}}$",
        ha="center",
        va="bottom",
        fontsize=4.7,
        fontweight="bold",
        color=c_blue,
        zorder=5,
    )

    # M1 / MPPI -> RGH (z_pred)
    ax.plot(
        [0.736, 0.764, 0.764],
        [0.284, 0.284, 0.635],
        color="#B45309",
        linewidth=0.75,
        zorder=4,
    )
    _draw_arrow(ax, (0.764, 0.635), (0.784, 0.635), color="#B45309", lw=0.75)
    ax.text(
        0.758,
        0.535,
        "$\\mathbf{z}_{\\mathrm{pred}}$",
        ha="right",
        va="center",
        fontsize=4.7,
        fontweight="bold",
        color="#B45309",
        zorder=5,
    )

    # RGH -> Zero-Lag Decoder (z_{t+1})
    _draw_arrow(ax, (0.887, 0.560), (0.887, 0.475), color=c_blue, lw=0.75)
    ax.text(
        0.896,
        0.518,
        "$\\mathbf{z}_{t+1}$",
        ha="left",
        va="center",
        fontsize=4.8,
        fontweight="bold",
        color=c_blue,
        zorder=5,
    )

    # Synchronized step_grounded / curr_z label between swimlanes
    ax.text(
        0.475,
        0.535,
        "Synchronized $\\mathbf{z}_t = [\\mathbf{q}_t, \\mathbf{p}_t]$ ($\\mathtt{step\\_grounded}$)",
        ha="center",
        va="center",
        fontsize=4.6,
        fontstyle="italic",
        color=c_slate,
        zorder=5,
    )

    # Bottom Return Loop: Outer Servo Lead (q_cmd) -> Unity PhysX 4 (20 Hz)
    ax.plot(
        [0.887, 0.887, 0.004, 0.004],
        [0.135, 0.042, 0.042, 0.765],
        color=c_dark,
        linewidth=0.75,
        zorder=4,
    )
    _draw_arrow(ax, (0.004, 0.765), (0.012, 0.765), color=c_dark, lw=0.75)
    ax.text(
        0.455,
        0.070,
        "Closed-Loop Action $\\mathbf{q}_{\\mathrm{cmd}} = \\mathbf{q}_{\\mathrm{des}} + 4.0(\\mathbf{q}_{\\mathrm{des}} - \\mathbf{q}_{\\mathrm{phys},t})$",
        ha="center",
        va="center",
        fontsize=4.8,
        fontweight="bold",
        color=c_dark,
        zorder=5,
    )

    return save_publication_figure(
        fig,
        "fig1_overview",
        out_dir=out_dir,
        pad_inches=0.02,
        use_tight_bbox=True,
    )


if __name__ == "__main__":
    pdf_p, png_p, (w, h) = build_fig1()
    print(f"[Fig 1] Saved {pdf_p} ({w:.3f} in x {h:.3f} in) and {png_p}")
