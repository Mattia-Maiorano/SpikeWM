#!/usr/bin/env python3
"""Generate Figure 3: fig3_ood.pdf (Five-Condition Zero-Shot OOD Comparison).

Specifications:
- Dimensions: 3.50 in x 1.65 in.
- Layout: 2-panel stacked (2x1 with shared X-axis, hspace=0.12).
- X-axis Categories (6 groups):
  Nominal, 1.0% Noise, 4.8 kg, 0.80x Drift, 1.20x Drift, and visually separated
  Pooled (N=750) summary group on the right.
- Models (5 grouped bars per category):
  SPWM (RGH), SPWM (OL), Deep GRU (OL), Deep GRU (RGH), ANN-Rate (RGH).
- Top Panel: Grasp Success (%, Y-range 0-75). Exact values from Table III / IV:
  * SPWM (RGH): [54.0, 59.3, 37.3, 59.3, 52.0, 52.4]
  * SPWM (OL): [48.7, 53.3, 29.3, 58.7, 46.0, 47.2]
  * Deep GRU (OL): [56.7, 43.3, 32.7, 61.3, 50.0, 48.8]
  * Deep GRU (RGH): [45.3, 35.3, 14.7, 48.0, 37.3, 36.1]
  * ANN-Rate (RGH): [38.0, 29.3, 14.0, 26.0, 28.0, 27.1]
  * Significance brackets/stars on Pooled:
    *** p < 10^{-13} vs GRU-RGH, ** p = 0.0056 vs SPWM-OL.
- Bottom Panel: Minimum EE Error (cm, Y-range 0-2.1). Exact values from Table III / IV:
  * SPWM (RGH): [0.67, 0.65, 0.69, 0.66, 0.68, 0.668]
  * SPWM (OL): [0.67, 0.68, 0.75, 0.65, 0.71, 0.692]
  * Deep GRU (OL): [1.11, 1.94, 1.23, 1.10, 1.15, 1.307]
  * Deep GRU (RGH): [1.17, 1.88, 1.25, 1.17, 1.21, 1.337]
  * ANN-Rate (RGH): [0.83, 0.80, 0.83, 0.79, 0.82, 0.815]
- Single-row horizontal legend centered above the top panel.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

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


CONDITION_KEYS = (
    "Nominal Baseline",
    "Sensory Noise Injection (1.0%)",
    "Payload Extrapolation (4.80 kg)",
    "Actuator Drift (0.80x Friction)",
    "Actuator Drift (1.20x Friction)",
)

MODEL_SPECS = [
    ("spwm_stage4b", "SPWM (RGH)", PALETTE["spwm_rgh"]),
    ("spwm_stage4a", "SPWM (OL)", PALETTE["spwm_ol"]),
    ("deep_gru_open_loop", "GRU (OL)", PALETTE["gru_ol"]),
    ("deep_gru", "GRU (RGH)", PALETTE["gru_rgh"]),
    ("ann_rate", "ANN-Rate", PALETTE["ann_rgh"]),
]

VERIFIED_SUCC = {
    "spwm_stage4b": [54.0, 59.3, 37.3, 59.3, 52.0, 52.4],
    "spwm_stage4a": [48.7, 53.3, 29.3, 58.7, 46.0, 47.2],
    "deep_gru_open_loop": [56.7, 43.3, 32.7, 61.3, 50.0, 48.8],
    "deep_gru": [45.3, 35.3, 14.7, 48.0, 37.3, 36.1],
    "ann_rate": [38.0, 29.3, 14.0, 26.0, 28.0, 27.1],
}

VERIFIED_MIN_ERR = {
    "spwm_stage4b": [0.67, 0.65, 0.69, 0.66, 0.68, 0.668],
    "spwm_stage4a": [0.67, 0.68, 0.75, 0.65, 0.71, 0.692],
    "deep_gru_open_loop": [1.11, 1.94, 1.23, 1.10, 1.15, 1.307],
    "deep_gru": [1.17, 1.88, 1.25, 1.17, 1.21, 1.337],
    "ann_rate": [0.83, 0.80, 0.83, 0.79, 0.82, 0.815],
}


def extract_fig3_data(repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """Ingest and verify 5-condition + Pooled N=750 OOD metrics from unity_pil_summary.json."""
    summary_path = repo_root / "results/unity_pil/unity_pil_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing Unity PIL summary JSON: {summary_path}")

    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    t4 = doc["table4"]

    succ_data: Dict[str, List[float]] = {}
    min_err_data: Dict[str, List[float]] = {}

    for m_key, _, _ in MODEL_SPECS:
        model_block = t4[m_key]
        s_vals = [float(model_block[c]["success_mean_pct"]) for c in CONDITION_KEYS]
        e_vals = [float(model_block[c]["min_err_mean_cm"]) for c in CONDITION_KEYS]

        s_pooled = float(np.mean(s_vals))
        e_pooled = float(np.mean(e_vals))
        s_all = s_vals + [s_pooled]
        e_all = e_vals + [e_pooled]

        # Verify against manuscript ground-truth values
        for idx, (sv, rv) in enumerate(zip(s_all, VERIFIED_SUCC[m_key])):
            if abs(round(sv, 1) - rv) > 0.15:
                raise ValueError(
                    f"Model {m_key} condition {idx} success {sv:.2f}% diverges from verified {rv:.1f}%"
                )
        for idx, (ev, rv) in enumerate(zip(e_all, VERIFIED_MIN_ERR[m_key])):
            prec = 3 if idx == 5 else 2
            if abs(round(ev, prec) - rv) > 0.015:
                raise ValueError(
                    f"Model {m_key} condition {idx} min_err {ev:.4f} cm diverges from verified {rv}"
                )

        succ_data[m_key] = s_all
        min_err_data[m_key] = e_all

    return succ_data, min_err_data


def _draw_sig_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    h: float,
    label: str,
    *,
    color: str = "#1F2937",
    fontsize: float = 5.4,
) -> None:
    """Draw a compact statistical significance bracket between x1 and x2."""
    ax.plot(
        [x1, x1, x2, x2],
        [y - h, y, y, y - h],
        color=color,
        linewidth=0.65,
        zorder=5,
    )
    ax.text(
        0.5 * (x1 + x2),
        y + 0.4,
        label,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        zorder=6,
    )


def build_fig3(out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build and export Figure 3 (Five-Condition Zero-Shot OOD Comparison)."""
    apply_ieee_ral_style()
    succ_data, min_err_data = extract_fig3_data()

    fig = plt.figure(figsize=(3.50, 1.61))
    gs = gridspec.GridSpec(
        2,
        1,
        height_ratios=[1.05, 1.0],
        hspace=0.14,
        left=0.11,
        right=0.985,
        top=0.83,
        bottom=0.16,
    )

    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)

    style_axis(ax_top, grid_axis="y")
    style_axis(ax_bot, grid_axis="y")

    # 6 category positions with extra visual separation before Pooled (N=750)
    x_centers = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.25])
    bar_w = 0.145
    offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) * bar_w

    # Shaded background band for Pooled (N=750) summary group
    for ax in (ax_top, ax_bot):
        ax.axvspan(
            4.63,
            5.87,
            color="#F3F4F6",
            alpha=0.85,
            zorder=0,
        )
        ax.axvline(
            4.63,
            color="#9CA3AF",
            linestyle="--",
            linewidth=0.6,
            zorder=1,
        )

    for idx, (m_key, m_label, m_color) in enumerate(MODEL_SPECS):
        x_pos = x_centers + offsets[idx]
        s_vals = succ_data[m_key]
        e_vals = min_err_data[m_key]

        edge_lw = 0.65 if m_key == "spwm_stage4b" else 0.40
        edge_col = "#003355" if m_key == "spwm_stage4b" else "#222222"

        ax_top.bar(
            x_pos,
            s_vals,
            width=bar_w * 0.92,
            color=m_color,
            edgecolor=edge_col,
            linewidth=edge_lw,
            label=m_label,
            zorder=3,
        )
        ax_bot.bar(
            x_pos,
            e_vals,
            width=bar_w * 0.92,
            color=m_color,
            edgecolor=edge_col,
            linewidth=edge_lw,
            label=m_label,
            zorder=3,
        )

    # Significance brackets on Pooled (N=750) group in Top Panel
    x_pool = x_centers[5]
    x_spwm_rgh = x_pool + offsets[0]
    x_spwm_ol = x_pool + offsets[1]
    x_gru_rgh = x_pool + offsets[3]

    # Bracket 1: SPWM (RGH) vs SPWM (OL): ** (p = 0.0056)
    _draw_sig_bracket(
        ax_top,
        x_spwm_rgh,
        x_spwm_ol,
        55.8,
        2.0,
        "**",
        color=PALETTE["spwm_rgh"],
        fontsize=5.4,
    )
    # Bracket 2: SPWM (RGH) vs Deep GRU (RGH): *** (p < 10^{-13})
    _draw_sig_bracket(
        ax_top,
        x_spwm_rgh,
        x_gru_rgh,
        66.0,
        2.2,
        "*** ($p<10^{-13}$)",
        color="#1F2937",
        fontsize=5.0,
    )

    # Top panel formatting
    ax_top.set_ylim(0.0, 77.0)
    ax_top.set_yticks([0, 25, 50, 75])
    ax_top.set_ylabel("Success (%)", labelpad=2.5)
    ax_top.tick_params(axis="x", labelbottom=False, length=0)

    # Annotate 2x lower min error on Pooled in Bottom Panel
    ax_bot.annotate(
        "0.67 cm ($2\\times$ lower)",
        xy=(x_spwm_rgh, 0.72),
        xytext=(x_pool - 0.14, 1.72),
        ha="center",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=PALETTE["spwm_rgh"],
        arrowprops=dict(
            arrowstyle="-|>",
            mutation_scale=5.0,
            color=PALETTE["spwm_rgh"],
            lw=0.65,
        ),
        zorder=5,
    )

    # Bottom panel formatting
    ax_bot.set_ylim(0.0, 2.15)
    ax_bot.set_yticks([0.0, 0.7, 1.4, 2.1])
    ax_bot.set_ylabel("Min Err (cm)", labelpad=2.5)
    ax_bot.set_xlim(-0.55, 5.87)
    ax_bot.set_xticks(x_centers)
    ax_bot.set_xticklabels(
        [
            "Nominal",
            "1.0% Noise",
            "4.8 kg",
            "0.80$\\times$ Drift",
            "1.20$\\times$ Drift",
            "Pooled\n($N\\!=\\!750$)",
        ],
        fontsize=5.8,
    )

    # Single-row horizontal legend centered above top panel
    handles, labels = ax_top.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=5,
        frameon=False,
        fontsize=5.6,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.75,
    )

    return save_publication_figure(
        fig,
        "fig3_ood",
        out_dir=out_dir,
        pad_inches=0.02,
        use_tight_bbox=True,
    )


if __name__ == "__main__":
    pdf_p, png_p, (w, h) = build_fig3()
    print(f"[Fig 3] Saved {pdf_p} ({w:.3f} in x {h:.3f} in) and {png_p}")
