#!/usr/bin/env python3
"""Generate Figure 4: fig4_mechanistic.pdf (ALIF vs. LIF vs. ANN-Rate Mechanistic Probes).

Specifications (IEEE RA-L Single-Column figure):
- Target dimensions: ~3.48 in wide (<= 3.50 in) x ~1.88 in tall.
- Layout: 2-panel horizontal grid (1x2) comparing ALIF (gamma=0.18), LIF (gamma=0.00),
  and ANN-Rate (CW->SA) on Seed 42 [3600, 3649] from forensics_and_fig2_fig4.json:
  * Panel (a) - Impact Dispersion (Pre-t_c -> Post-t_c) with a compact 2-line badge
    at top whitespace summarizing 1.0%-noise zero-delta masking and mean firing rates,
    plus non-overlapping delta/endpoint annotations along the slopes.
  * Panel (b) - Seed 42 PIL Success (%) across Nom., 1% Noise, and 4.80 kg,
    highlighting the +16 pp ALIF vs. LIF margin at 4.80 kg.
- Typography: >= 7.0 pt ticks/annotations/legend, 8.0 pt axis labels/titles.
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


def _fmt_signed(val: float, suffix: str = "%") -> str:
    """Format a signed scalar with explicit '+' or math-mode '-' prefix."""
    if val >= 0.0:
        return f"$+${val:.1f}{suffix}"
    return f"$-${abs(val):.1f}{suffix}"


def extract_fig4_data(repo_root: Path = REPO_ROOT) -> Dict[str, object]:
    """Read 3-seed (42, 101, 2024) mechanistic probes from alif_vs_ann_mechanism*.json."""
    seed_paths = [
        repo_root / "results/diagnostics/alif_vs_ann_mechanism.json",
        repo_root / "results/diagnostics/alif_vs_ann_mechanism_seed101.json",
        repo_root / "results/diagnostics/alif_vs_ann_mechanism_seed2024.json",
    ]
    docs = []
    for p in seed_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing mechanism JSON: {p}")
        docs.append(json.loads(p.read_text(encoding="utf-8")))

    model_map = {
        "spwm_alif": "spwm_alif_gamma_0.18",
        "spwm_lif": "spwm_lif_gamma_0.00",
        "ann_rate": "ann_rate_continuous",
    }
    disp_pre: Dict[str, float] = {}
    disp_post: Dict[str, float] = {}
    mask_pct: Dict[str, float] = {}
    act_rate: Dict[str, float] = {}
    regimes = ("nominal", "sensory_noise_1pct", "payload_4_80kg")
    pil_succ: Dict[str, List[float]] = {}
    pil_succ_std: Dict[str, List[float]] = {}

    for m_short, m_key in model_map.items():
        disp_pre[m_short] = float(np.mean([d["representation_noise_and_momentum_analysis"][m_key]["pre_attachment_z_dispersion_mean"] for d in docs]))
        disp_post[m_short] = float(np.mean([d["representation_noise_and_momentum_analysis"][m_key]["post_attachment_z_dispersion_mean"] for d in docs]))
        mask_pct[m_short] = float(np.mean([100.0 * d["representation_noise_and_momentum_analysis"][m_key]["memory_zero_delta_fraction_under_1pct_noise"] for d in docs]))
        act_rate[m_short] = float(np.mean([d["representation_noise_and_momentum_analysis"][m_key]["mean_memory_activation"] for d in docs]))
        pil_succ[m_short] = [
            float(np.mean([d["unity_pil_closed_loop_ablation"][m_key][r]["grasp_success_rate_pct"] for d in docs]))
            for r in regimes
        ]
        pil_succ_std[m_short] = [
            float(np.std([d["unity_pil_closed_loop_ablation"][m_key][r]["grasp_success_rate_pct"] for d in docs], ddof=1))
            for r in regimes
        ]

    return {
        "disp_pre": disp_pre,
        "disp_post": disp_post,
        "mask_pct": mask_pct,
        "act_rate": act_rate,
        "pil_succ": pil_succ,
        "pil_succ_std": pil_succ_std,
    }


def build_fig3(out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build and export Figure 3 (ALIF vs. LIF vs. ANN-Rate Mechanistic Probes)."""
    apply_ieee_ral_style()
    data = extract_fig4_data()

    # Full single-column width (~3.48 in after tight bbox + 0.02 in pad)
    fig = plt.figure(figsize=(3.46, 1.88))
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.12, 1.12],
        wspace=0.38,
        left=0.125,
        right=0.988,
        top=0.73,
        bottom=0.21,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    c_alif = PALETTE["spwm_rgh"]    # #0072B2 (Strong Blue)
    c_lif = PALETTE["spwm_lif"]     # #E69F00 (Amber / Gold)
    c_ann = PALETTE["ann_rate"]     # #5C6B7E (Slate Gray)
    c_dark = PALETTE["ink_dark"]    # #111827

    model_specs = [
        ("spwm_alif", "ALIF ($\\gamma\\!=\\!0.18$)", c_alif, "o", "-"),
        ("spwm_lif", "LIF ($\\gamma\\!=\\!0.00$)", c_lif, "s", "--"),
        ("ann_rate", "ANN-Rate", c_ann, "^", ":"),
    ]

    # -------------------------------------------------------------------------
    # Panel (a): Impact Dispersion + Clean Top Summary Badge
    # -------------------------------------------------------------------------
    style_axis(ax_a, grid_axis="y")
    disp_pre: Dict[str, float] = data["disp_pre"]    # type: ignore[assignment]
    disp_post: Dict[str, float] = data["disp_post"]  # type: ignore[assignment]
    mask_pct: Dict[str, float] = data["mask_pct"]    # type: ignore[assignment]
    act_rate: Dict[str, float] = data["act_rate"]    # type: ignore[assignment]

    x_a = np.array([0.0, 1.0])
    for m_key, m_lbl, m_col, marker, ls in model_specs:
        y0, y1 = disp_pre[m_key], disp_post[m_key]
        ax_a.plot(
            x_a, [y0, y1],
            color=m_col, linestyle=ls, linewidth=1.45,
            marker=marker, markersize=3.8, label=m_lbl, zorder=4
        )

    # Compact 2-line badge pinned in open top whitespace well above +23.7% label
    ax_a.text(
        0.50, 1.81,
        (
            f"1%Mask: {mask_pct['spwm_alif']:.1f}/{mask_pct['spwm_lif']:.1f}/{mask_pct['ann_rate']:.1f}%\n"
            f"Rate: {act_rate['spwm_alif']:.2f}/{act_rate['spwm_lif']:.2f}/{act_rate['ann_rate']:.2f}"
        ),
        ha="center", va="top", fontsize=7.0, color=PALETTE["ink_muted"],
        linespacing=1.15, zorder=5,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.55)
    )

    # Clean, collision-free delta labels along the slope lines
    lif_pct = 100.0 * (disp_post["spwm_lif"] - disp_pre["spwm_lif"]) / disp_pre["spwm_lif"]
    alif_pct = 100.0 * (disp_post["spwm_alif"] - disp_pre["spwm_alif"]) / disp_pre["spwm_alif"]
    ann_pct = 100.0 * (disp_post["ann_rate"] - disp_pre["ann_rate"]) / disp_pre["ann_rate"]

    ax_a.text(
        0.50, 1.15,
        f"{_fmt_signed(lif_pct)} ({disp_pre['spwm_lif']:.2f}$\\to${disp_post['spwm_lif']:.2f})",
        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#B45309", zorder=5
    )
    ax_a.text(
        0.50, 0.54,
        f"{_fmt_signed(alif_pct)} ({disp_pre['spwm_alif']:.2f}$\\to${disp_post['spwm_alif']:.2f})",
        ha="center", va="top", fontsize=7.0, fontweight="bold", color=c_alif, zorder=5
    )
    ax_a.text(
        0.50, 0.22,
        f"{_fmt_signed(ann_pct)} ({disp_pre['ann_rate']:.2f}$\\to${disp_post['ann_rate']:.2f})",
        ha="center", va="top", fontsize=7.0, color=c_ann, zorder=5
    )

    ax_a.set_xlim(-0.26, 1.26)
    ax_a.set_ylim(0.0, 1.88)
    ax_a.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax_a.set_xticks([0.0, 1.0])
    ax_a.set_xticklabels(["Pre-$t_c$", "Post-$t_c$"])
    ax_a.set_ylabel("Latent Disp.", labelpad=2.0)
    ax_a.set_title("(a) Impact Dispersion", pad=8.0)

    # -------------------------------------------------------------------------
    # Panel (b): 3-Seed PIL Success (%)
    # -------------------------------------------------------------------------
    style_axis(ax_b, grid_axis="y")
    pil_succ: Dict[str, List[float]] = data["pil_succ"]  # type: ignore[assignment]
    pil_succ_std: Dict[str, List[float]] = data["pil_succ_std"]  # type: ignore[assignment]

    x_b = np.array([0.0, 1.0, 2.0])
    bar_w = 0.25
    bar_offsets = [-bar_w, 0.0, bar_w]

    for idx, (m_key, m_lbl, m_col, _, _) in enumerate(model_specs):
        vals = pil_succ[m_key]
        errs = pil_succ_std[m_key]
        ax_b.bar(
            x_b + bar_offsets[idx], vals,
            yerr=errs,
            error_kw=dict(elinewidth=0.7, capsize=1.5, ecolor=c_dark, zorder=4),
            width=bar_w * 0.92,
            color=m_col,
            edgecolor=c_dark,
            linewidth=0.45,
            label=m_lbl,
            zorder=3,
        )

    # Highlight +9.3 pp ALIF vs LIF margin at 1% Noise
    alif_n1 = pil_succ["spwm_alif"][1]
    lif_n1 = pil_succ["spwm_lif"][1]
    margin_pp = alif_n1 - lif_n1
    x_alif_n1 = x_b[1] + bar_offsets[0]
    x_lif_n1 = x_b[1] + bar_offsets[1]
    y_top = max(alif_n1 + pil_succ_std["spwm_alif"][1], lif_n1 + pil_succ_std["spwm_lif"][1]) + 2.0
    ax_b.plot(
        [x_alif_n1, x_alif_n1, x_lif_n1, x_lif_n1],
        [alif_n1 + pil_succ_std["spwm_alif"][1] + 1.0, y_top + 2.0, y_top + 2.0, lif_n1 + pil_succ_std["spwm_lif"][1] + 1.0],
        color=c_alif, linewidth=0.85, zorder=5
    )
    ax_b.text(
        0.5 * (x_alif_n1 + x_lif_n1), y_top + 3.0,
        _fmt_signed(margin_pp, suffix=" pp"),
        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_alif, zorder=5
    )

    ax_b.set_xlim(-0.50, 2.50)
    ax_b.set_ylim(0.0, 82.0)
    ax_b.set_yticks([0, 25, 50, 75])
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(["Nom.", "1%\nNoise", "4.80\nkg"])
    ax_b.set_ylabel("PIL Success (%)", labelpad=2.0)
    ax_b.set_title("(b) 3-Seed PIL Success", pad=8.0)

    # Shared single-row horizontal legend across the top of the figure
    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=0.65,
    )

    return save_publication_figure(
        fig,
        "fig3_mechanistic",
        out_dir=out_dir,
        column_mode="single",
        pad_inches=0.02,
        use_tight_bbox=True,
    )


if __name__ == "__main__":
    pdf_p, png_p, (w, h) = build_fig3()
    print(f"[Fig 3] Saved {pdf_p} ({w:.3f} in x {h:.3f} in) and {png_p}")
