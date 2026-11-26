#!/usr/bin/env python3
"""Generate Figure 1: fig1_overview.pdf (SPWM Architecture & Closed-Loop Overview).

Specifications (IEEE RA-L Full-Width figure*):
- Target dimensions: <= 7.16 in wide x ~2.25 in tall.
- Typography: >= 7.0 pt body/annotations, 8.0 pt section titles (Type 42 vector).
- Three-column horizontal architecture matching v0.15.0 ground truth:
  * Left block: Synchronous Unity PhysX 4 Featherstone (20 Hz / 100 Hz sub-steps)
    with dual live 3D log-event cameras (4x32x32) and < 3.0 cm proximity-gated
    palm latch at t_contact -> 10-step loaded lift.
  * Center block (Blue, Frozen Phase 0, runs ONCE/step): Density-gated coincidence
    filter (theta_dens = 0.005) -> Dual-stream CNN + Spatial Softmax -> 256-neuron
    Dual-Timescale ALIF (beta_adapt in {0.90, 0.985}, gamma=0.18, 12.15% rate)
    + anti-evanescence stasis gate (synchronized with u_exec) -> z_obs = [q_t, p_t].
  * Right block (Amber, Batched Continuous Control, 22.4 ms/step CPU):
    3-branch improvement-gated RGH (w_t in {0.85, 0.50, w_res, 0.0}) blending
    z_obs with z_pred after synchronizing prior z_prev <- z_t with u_exec;
    Compact dissipative surrogate M1 (158,944 params, CW->SA) inside 2-Stage SE(3)
    MPPI (K=256, H=10, N_iter=3; 7,680 rollouts/step) -> u_exec -> q_cmd outer
    proportional servo lead using proprioception q_phys,t back to Unity PhysX 4.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Tuple

_FIGURES_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _FIGURES_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _FIGURES_SCRIPT_DIR)

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

from plot_style import (
    FIGURES_DIR,
    PALETTE,
    REPO_ROOT,
    apply_ieee_ral_style,
    save_publication_figure,
)


def _load_fig1_metrics(repo_root: Path = REPO_ROOT) -> Tuple[float]:
    """Read v0.15.0 SPWM (RGH) CPU latency dynamically from table2_table3_summary.json."""
    t2_path = repo_root / "results/unity_pil/table2_table3_summary.json"
    if not t2_path.exists():
        raise FileNotFoundError(f"Missing Table II/III summary JSON: {t2_path}")
    t2_doc = json.loads(t2_path.read_text(encoding="utf-8"))
    latency_ms = float(t2_doc["table2"]["spwm_stage4b"]["latency_mean_ms"])
    return (latency_ms,)


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str,
    edgecolor: str,
    lw: float = 0.85,
    ls: str = "-",
    pad: float = 0.003,
    rounding: float = 0.012,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    *,
    color: str = "#111827",
    lw: float = 1.0,
    ls: str = "-",
    style: str = "-|>,head_length=3.5,head_width=2.0",
    zorder: int = 5,
) -> FancyArrowPatch:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        linewidth=lw,
        linestyle=ls,
        color=color,
        mutation_scale=1.0,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def build_fig1(out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build and export Figure 1 (SPWM Architecture & Closed-Loop Overview)."""
    apply_ieee_ral_style()
    (latency_ms,) = _load_fig1_metrics()

    # Sized so tight export with pad_inches=0.02 yields <= 7.16 in x ~2.26 in
    fig = plt.figure(figsize=(7.10, 2.24))
    ax = fig.add_axes([0.002, 0.002, 0.996, 0.996])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    c_blue = PALETTE["spwm_rgh"]       # #0072B2
    c_teal = PALETTE["spwm_teal"]      # #008B8B
    c_amber = PALETTE["spwm_lif"]      # #E69F00
    c_red = PALETTE["callout_red"]     # #D55E00
    c_slate = PALETTE["baseline_ref"]  # #5C6B7E
    c_dark = PALETTE["ink_dark"]       # #111827

    # =========================================================================
    # 1. LEFT BLOCK: Synchronous Unity PhysX 4 Featherstone (x: 0.005 .. 0.240)
    # =========================================================================
    _box(
        ax, 0.005, 0.165, 0.235, 0.815,
        facecolor="#F8FAFC", edgecolor=c_slate, lw=1.0, ls="-", rounding=0.015, zorder=1
    )
    ax.text(
        0.1225, 0.935,
        "Unity PhysX 4 Featherstone",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=c_dark, zorder=4
    )
    ax.text(
        0.1225, 0.868,
        "20 Hz Control / 100 Hz Sub-Steps",
        ha="center", va="center", fontsize=7.0, color=PALETTE["ink_muted"], zorder=4
    )

    # Sub-box 1a: Dual 3D Log-Event Cameras (no proprioception inside camera stream)
    _box(
        ax, 0.017, 0.560, 0.211, 0.270,
        facecolor="#FFFFFF", edgecolor="#94A3B8", lw=0.8, rounding=0.010, zorder=3
    )
    ax.text(
        0.1225, 0.775,
        "Dual 3D Event Cams (4$\\times$32$\\times$32)",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=c_dark, zorder=4
    )
    ax.text(
        0.1225, 0.650,
        "Eye-to-hand static global\n+ egocentric wrist camera",
        ha="center", va="center", fontsize=7.0, color="#334155", linespacing=1.25, zorder=4
    )

    # Sub-box 1b: Physical Contact Protocol
    _box(
        ax, 0.017, 0.190, 0.211, 0.315,
        facecolor="#FFFFFF", edgecolor="#94A3B8", lw=0.8, rounding=0.010, zorder=3
    )
    ax.text(
        0.1225, 0.445,
        "Physical Contact Protocol",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=c_dark, zorder=4
    )
    ax.text(
        0.1225, 0.300,
        "$<3.0$ cm proximity-gated\npalm latch at $t_{\\mathrm{contact}}$\n$\\to$ 10-step loaded lift",
        ha="center", va="center", fontsize=7.0, color="#334155", linespacing=1.22, zorder=4
    )

    # =========================================================================
    # 2. CENTER BLOCK: Sparse Event Perception (x: 0.264 .. 0.600)
    # =========================================================================
    _box(
        ax, 0.264, 0.165, 0.336, 0.815,
        facecolor="#EFF6FF", edgecolor=c_blue, lw=1.1, ls="--", rounding=0.015, zorder=1
    )
    ax.text(
        0.274, 0.935,
        "Sparse Event Perception",
        ha="left", va="center", fontsize=7.8, fontweight="bold", color=c_blue, zorder=4
    )
    _box(
        ax, 0.480, 0.898, 0.112, 0.068,
        facecolor="#DBEAFE", edgecolor=c_blue, lw=0.7, pad=0.002, rounding=0.008, zorder=3
    )
    ax.text(
        0.536, 0.932,
        "Frozen (1$\\times$/step)",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color="#004C78", zorder=4
    )

    # Sub-box 2a: Coincidence Filter + Dual CNN + Spatial Softmax (increased gap below)
    _box(
        ax, 0.276, 0.585, 0.312, 0.275,
        facecolor="#FFFFFF", edgecolor=c_blue, lw=0.85, rounding=0.010, zorder=3
    )
    ax.text(
        0.432, 0.808,
        "Coincidence Filter & Dual-Stream CNN",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=c_dark, zorder=4
    )
    ax.text(
        0.432, 0.680,
        "Density-gated ($\\theta_{\\mathrm{dens}} = 0.005$)\n$\\to$ Dual-stream CNN + Spatial Softmax",
        ha="center", va="center", fontsize=7.0, color="#334155", linespacing=1.25, zorder=4
    )

    # Sub-box 2b: Dual-Timescale ALIF + Stasis Gate
    _box(
        ax, 0.276, 0.190, 0.312, 0.320,
        facecolor="#FFFFFF", edgecolor=c_blue, lw=0.85, rounding=0.010, zorder=3
    )
    ax.text(
        0.432, 0.455,
        "Dual-Timescale ALIF + Stasis Gate",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=c_blue, zorder=4
    )
    ax.text(
        0.432, 0.310,
        "256 neurons (2$\\times$128 pools, $\\gamma = 0.18$)\n$\\beta_{\\mathrm{adapt}} \\in \\{0.90, 0.985\\}$, $12.15\\%$ rate\n$\\to$ $\\mathbf{z}_{\\mathrm{obs}} = [\\mathbf{q}_t \\in \\mathbb{R}^{32},\\, \\mathbf{p}_t \\in \\mathbb{R}^{96}]$",
        ha="center", va="center", fontsize=7.0, color=c_dark, linespacing=1.24, zorder=4
    )

    # Arrow CNN -> ALIF
    _arrow(ax, (0.432, 0.585), (0.432, 0.510), color=c_blue, lw=1.0)

    # Arrow Unity Cams -> Coincidence Filter / CNN
    _arrow(ax, (0.240, 0.720), (0.276, 0.720), color=c_blue, lw=1.1)
    ax.text(
        0.258, 0.755,
        "$\\mathbf{E}_t$",
        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_blue, zorder=6,
        bbox=dict(fc="white", ec="none", pad=1.0)
    )

    # =========================================================================
    # 3. RIGHT BLOCK: Continuous Imagination & Control (x: 0.634 .. 0.995)
    # =========================================================================
    _box(
        ax, 0.634, 0.165, 0.361, 0.815,
        facecolor="#FFFBEB", edgecolor=c_amber, lw=1.1, ls="--", rounding=0.015, zorder=1
    )
    ax.text(
        0.644, 0.935,
        "Imagination & Control",
        ha="left", va="center", fontsize=7.8, fontweight="bold", color="#B45309", zorder=4
    )
    _box(
        ax, 0.865, 0.898, 0.120, 0.068,
        facecolor="#FEF3C7", edgecolor=c_amber, lw=0.7, pad=0.002, rounding=0.008, zorder=3
    )
    ax.text(
        0.925, 0.932,
        f"{latency_ms:.1f} ms/step CPU",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color="#92400E", zorder=4
    )

    # Sub-box 3a: 3-Branch Improvement-Gated RGH (spacious vertical gap below)
    _box(
        ax, 0.646, 0.585, 0.337, 0.275,
        facecolor="#FFFFFF", edgecolor=c_teal, lw=0.85, rounding=0.010, zorder=3
    )
    ax.text(
        0.8145, 0.808,
        "3-Branch Improvement-Gated RGH",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=c_teal, zorder=4
    )
    ax.text(
        0.8145, 0.680,
        "$w_t \\in \\{0.85,\\, 0.50,\\, w_{\\mathrm{res}},\\, 0.0\\}$ blends\n$\\mathbf{z}_{\\mathrm{obs}}, \\mathbf{z}_{\\mathrm{pred}}$ after $\\mathbf{z}_{\\mathrm{prev}} \\leftarrow \\mathbf{z}_t$ with $\\mathbf{u}_{\\mathrm{exec}}$",
        ha="center", va="center", fontsize=7.0, color=c_dark, linespacing=1.25, zorder=4
    )

    # Sub-box 3b: Dissipative Surrogate M1 + 2-Stage SE(3) MPPI
    _box(
        ax, 0.646, 0.190, 0.337, 0.320,
        facecolor="#FFFFFF", edgecolor=c_red, lw=0.85, rounding=0.010, zorder=3
    )
    ax.text(
        0.8145, 0.455,
        "Surrogate $\\mathcal{M}_1$ & 2-Stage $\\mathrm{SE}(3)$ MPPI",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=c_red, zorder=4
    )
    ax.text(
        0.8145, 0.310,
        "$\\mathcal{M}_1$ (158,944 params, $\\mathrm{CW}\\!\\to\\!\\mathrm{SA}$)\n$K\\!=\\!256, H\\!=\\!10, N_{\\mathrm{iter}}\\!=\\!3$ (7,680 rollouts)\n$\\to \\mathbf{u}_{\\mathrm{exec}}$ + outer proportional servo lead",
        ha="center", va="center", fontsize=7.0, color=c_dark, linespacing=1.24, zorder=4
    )

    # Arrow ALIF (z_obs) -> RGH with clean white-pill label clear of frames
    ax.plot(
        [0.588, 0.617, 0.617],
        [0.350, 0.350, 0.720],
        color=c_blue, linewidth=1.1, zorder=4
    )
    _arrow(ax, (0.617, 0.720), (0.646, 0.720), color=c_blue, lw=1.1)
    ax.text(
        0.617, 0.775,
        "$\\mathbf{z}_{\\mathrm{obs}}$",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=c_blue, zorder=6,
        bbox=dict(fc="white", ec="none", pad=1.0)
    )

    # Bidirectional sync between RGH and M1/MPPI in the wide gap (y: 0.510 .. 0.585)
    _arrow(ax, (0.760, 0.585), (0.760, 0.510), color=c_teal, lw=1.0)
    ax.text(
        0.744, 0.548,
        "$\\mathbf{z}_t$",
        ha="right", va="center", fontsize=7.0, fontweight="bold", color=c_teal, zorder=6
    )
    _arrow(ax, (0.869, 0.510), (0.869, 0.585), color="#B45309", lw=1.0)
    ax.text(
        0.885, 0.548,
        "$\\mathbf{z}_{\\mathrm{pred}}$",
        ha="left", va="center", fontsize=7.0, fontweight="bold", color="#B45309", zorder=6
    )

    # =========================================================================
    # 4. CLOSED-LOOP RETURN PATH + u_exec SYNC INTO ALIF
    # =========================================================================
    # Main u_exec -> q_cmd return line to Unity PhysX 4
    ax.plot(
        [0.8145, 0.8145, 0.1225, 0.1225],
        [0.190, 0.052, 0.052, 0.165],
        color=c_dark, linewidth=1.1, zorder=4
    )
    _arrow(ax, (0.1225, 0.115), (0.1225, 0.165), color=c_dark, lw=1.1)

    # Thin dashed u_exec sync arrow branching upward into bottom of ALIF
    _arrow(
        ax, (0.432, 0.052), (0.432, 0.190),
        color=c_blue, lw=0.9, ls="--",
        style="-|>,head_length=3.0,head_width=1.8", zorder=5
    )
    ax.text(
        0.442, 0.125,
        "$\\mathbf{u}_{\\mathrm{exec}}$",
        ha="left", va="center", fontsize=7.0, fontweight="bold", color=c_blue, zorder=6,
        bbox=dict(fc="white", ec="none", pad=0.8)
    )

    # Bottom return loop label with q_phys,t explicitly shown next to servo lead
    ax.text(
        0.590, 0.052,
        "$\\mathbf{u}_{\\mathrm{exec}} \\to \\mathbf{q}_{\\mathrm{cmd}} = \\mathbf{q}_{\\mathrm{des}} + 4(\\mathbf{q}_{\\mathrm{des}} - \\mathbf{q}_{\\mathrm{phys},t})$ (Outer Servo Lead to Unity PhysX 4)",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color=c_dark, zorder=6,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6)
    )

    return save_publication_figure(
        fig,
        "fig1_overview",
        out_dir=out_dir,
        column_mode="double",
        pad_inches=0.02,
        use_tight_bbox=True,
    )


if __name__ == "__main__":
    pdf_p, png_p, (w, h) = build_fig1()
    print(f"[Fig 1] Saved {pdf_p} ({w:.3f} in x {h:.3f} in) and {png_p}")
