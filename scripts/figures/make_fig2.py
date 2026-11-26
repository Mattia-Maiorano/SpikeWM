#!/usr/bin/env python3
"""Generate Figure 2: fig2_recoil.pdf (Loaded-Heft Settling & Failure Breakdown).

Specifications (IEEE RA-L Single-Column figure):
- Target dimensions: <= 3.50 in wide x ~1.82 in tall.
- Typography: >= 7.0 pt ticks/annotations/legend, 8.0 pt axis labels/titles.
- Data source: results/unity_pil/forensics_and_fig2_fig4.json (v0.15.0 SSOT, N=150).
  * Panel (a) - Loaded-Heft Settling ([-3 .. +10]):
    Plots complete NaN-free trajectories from fig2_aligned (SPWM CW->SA, RGH)
    and fig2_pre_cw_sa (ANN Pre-CW->SA, RGH, same 2-Stage SE(3) Lookahead
    protocol) across [t_c - 3 .. t_c + 10], annotating -1.03 cm terminal reduction.
  * Panel (b) - Nominal Failure-Mode Breakdown (57/150 failed episodes):
    Horizontal bar chart of the 4 criteria counts from fig2_aligned.failure_modes:
    Term. Vel. (29), Pos. >= 3 cm (12), No Latch (10), SO(3)-only (8).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Dict, Tuple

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


def extract_fig2_data(repo_root: Path = REPO_ROOT) -> Dict[str, object]:
    """Read v0.15.0 Figure 2 forensics dynamically from forensics_and_fig2_fig4.json."""
    ssot_path = repo_root / "results/unity_pil/forensics_and_fig2_fig4.json"
    if not ssot_path.exists():
        raise FileNotFoundError(f"Missing SSOT forensics JSON: {ssot_path}")

    doc = json.loads(ssot_path.read_text(encoding="utf-8"))
    aligned = doc["fig2_aligned"]
    pre = doc["fig2_pre_cw_sa"]

    aligned_map: Dict[str, float] = aligned["ee_err_around_tc"]
    pre_map: Dict[str, float] = pre["ee_err_around_tc"]

    offsets = sorted(int(k) for k in aligned_map.keys())
    aligned_vals = [float(aligned_map[str(off)]) for off in offsets]
    pre_vals = [float(pre_map[str(off)]) for off in offsets]

    if any(math.isnan(v) for v in aligned_vals) or any(math.isnan(v) for v in pre_vals):
        raise ValueError("NaN detected in fig2 ee_err_around_tc; expected complete curves.")

    fm = aligned["failure_modes"]
    return {
        "offsets": np.array(offsets, dtype=float),
        "aligned_vals": np.array(aligned_vals, dtype=float),
        "pre_vals": np.array(pre_vals, dtype=float),
        "failure_modes": {
            "total": int(fm["total"]),
            "failed": int(fm["failed"]),
            "vel_fail": int(fm["vel_fail"]),
            "pos_ge_3cm": int(fm["pos_ge_3cm"]),
            "missed_latch": int(fm["missed_latch"]),
            "so3_only": int(fm["so3_only"]),
        },
    }


def build_fig2(out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build and export Figure 2 (Loaded-Heft Settling & Failure Breakdown)."""
    apply_ieee_ral_style()
    data = extract_fig2_data()

    fig = plt.figure(figsize=(3.44, 1.92))
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.28, 1.0],
        wspace=0.64,
        left=0.13,
        right=0.97,
        top=0.75,
        bottom=0.21,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    c_spwm = PALETTE["spwm_rgh"]       # #0072B2 (Strong Blue)
    c_ann = PALETTE["ann_rate"]        # #5C6B7E (Slate Gray)
    c_callout = PALETTE["callout_red"] # #D55E00 (Vermilion)
    c_amber = PALETTE["spwm_lif"]      # #E69F00 (Amber)
    c_dark = PALETTE["ink_dark"]       # #111827

    # -------------------------------------------------------------------------
    # Panel (a): Loaded-Heft Settling ([-3 .. +10])
    # -------------------------------------------------------------------------
    style_axis(ax_a, grid_axis="y")
    tau: np.ndarray = data["offsets"]               # type: ignore[assignment]
    aligned_vals: np.ndarray = data["aligned_vals"]  # type: ignore[assignment]
    pre_vals: np.ndarray = data["pre_vals"]         # type: ignore[assignment]

    # 3.0 cm latch/settling threshold reference with label cleanly above dotted line
    ax_a.axhline(3.0, color="#9CA3AF", linestyle=":", linewidth=0.9, zorder=1)
    ax_a.text(
        10.2, 3.04, "3.0 cm thresh.",
        ha="right", va="bottom", fontsize=7.0, color=PALETTE["ink_muted"], zorder=2
    )

    # Vertical contact line at tau = 0
    ax_a.axvline(0.0, color="#4B5563", linestyle="--", linewidth=0.8, zorder=2)
    ax_a.text(
        0.35, 1.08, "$t_c$",
        ha="left", va="bottom", fontsize=7.0, fontstyle="italic", color="#374151", zorder=3
    )

    # ANN (Pre-CW->SA) in Slate Gray
    ax_a.plot(
        tau, pre_vals,
        color=c_ann, linestyle="--", linewidth=1.2,
        marker="s", markersize=2.5,
        label="ANN (Pre-CW$\\to$SA)", zorder=3
    )

    # SPWM (CW->SA, RGH) in Strong Blue
    ax_a.plot(
        tau, aligned_vals,
        color=c_spwm, linestyle="-", linewidth=1.4,
        marker="o", markersize=2.7,
        label="SPWM (CW$\\to$SA)", zorder=4
    )

    # Annotate terminal error reduction at tau = +10 (-1.03 cm)
    idx_10 = int(np.where(tau == 10)[0][0])
    y_pre_10 = float(pre_vals[idx_10])
    y_spwm_10 = float(aligned_vals[idx_10])
    delta_10 = y_spwm_10 - y_pre_10
    ax_a.annotate(
        "",
        xy=(10.0, y_spwm_10 + 0.05),
        xytext=(10.0, y_pre_10 - 0.05),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=7.0, color=c_callout, lw=1.0),
        zorder=5,
    )
    ax_a.text(
        9.4, 1.86,
        f"{delta_10:.2f} cm",
        ha="right", va="center", fontsize=7.0, fontweight="bold", color=c_callout, zorder=5
    )

    ax_a.set_xlim(-3.5, 10.7)
    ax_a.set_ylim(1.0, 3.25)
    ax_a.set_xticks([-3, 0, 5, 10])
    ax_a.set_xticklabels(["$-3$", "$0$", "$+5$", "$+10$"])
    ax_a.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax_a.set_xlabel("Step $\\tau = t - t_c$", labelpad=2.5)
    ax_a.set_ylabel("Mean EE Err (cm)", labelpad=2.5)
    ax_a.set_title("(a) Loaded-Heft Settling", pad=6.0)

    # Clean 2-entry legend centered cleanly above title (zero curve/title overlap)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, 1.18),
        ncol=2,
        frameon=False,
        fontsize=7.0,
        handlelength=1.1,
        handletextpad=0.3,
        columnspacing=0.6,
    )

    # -------------------------------------------------------------------------
    # Panel (b): Nominal Failure-Mode Breakdown (57/150 failed episodes)
    # -------------------------------------------------------------------------
    style_axis(ax_b, grid_axis="x")
    fm: Dict[str, int] = data["failure_modes"]  # type: ignore[assignment]

    labels = ["SO(3)-only", "No Latch", r"Pos. $\geq$ 3 cm", "Term. Vel."]
    counts = [fm["so3_only"], fm["missed_latch"], fm["pos_ge_3cm"], fm["vel_fail"]]
    colors = [c_ann, c_amber, c_callout, c_spwm]
    y_pos = np.arange(len(labels))

    bars = ax_b.barh(
        y_pos, counts,
        height=0.58,
        color=colors,
        edgecolor=c_dark,
        linewidth=0.5,
        zorder=3,
    )

    for bar, cnt in zip(bars, counts):
        ax_b.text(
            cnt + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt}",
            ha="left", va="center",
            fontsize=7.0, fontweight="bold", color=c_dark, zorder=4
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels)
    ax_b.set_xlim(0.0, 36.0)
    ax_b.set_xticks([0, 10, 20, 30])
    ax_b.set_xlabel(f"Count (/{fm['total']}; {fm['failed']} fail)", labelpad=2.5)
    ax_b.set_title("(b) Failure Modes", pad=6.0)

    return save_publication_figure(
        fig,
        "fig2_recoil",
        out_dir=out_dir,
        column_mode="single",
        pad_inches=0.02,
        use_tight_bbox=True,
    )


if __name__ == "__main__":
    pdf_p, png_p, (w, h) = build_fig2()
    print(f"[Fig 2] Saved {pdf_p} ({w:.3f} in x {h:.3f} in) and {png_p}")
