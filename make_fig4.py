#!/usr/bin/env python3
"""Generate Figure 4: fig4_mechanistic.pdf (ALIF vs. LIF vs. ANN-Rate Mechanistic Probes).

Specifications:
- Dimensions: 3.50 in x 1.50 in.
- Layout: 3-panel horizontal grid (1x3, wspace=0.42) comparing
  ALIF (gamma=0.18), LIF (gamma=0.00), and ANN-Rate (Seed 42):
  * Panel (a) - 1.0% Noise Zero-Delta Masking (%):
    Vertical bar chart: ALIF 99.84%, LIF 99.82%, ANN-Rate 1.61%.
    Annotate exact percentages directly above bars.
  * Panel (b) - Post-Impact Latent Dispersion:
    Paired slope/dumbbell plot from Pre-Contact to Post-Contact:
    - ALIF: 0.701 -> 0.587 (downward teal arrow, labeled Contraction).
    - LIF: 0.921 -> 1.139 (upward green arrow, labeled Expansion).
    - Annotate firing rates (12.3% vs. 21.2%) cleanly.
  * Panel (c) - OOD Grasp Retention (%):
    Grouped bars for 1.0% Noise and 4.80 kg comparing ALIF (64.0%, 42.0%)
    vs. LIF (58.0%, 36.0%), highlighting the +6.0 pp advantage on both regimes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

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


def extract_fig4_data(repo_root: Path = REPO_ROOT) -> Dict[str, object]:
    """Ingest and verify Seed 42 mechanistic probes from alif_vs_ann_mechanism.json."""
    mech_path = repo_root / "results/diagnostics/alif_vs_ann_mechanism.json"
    if not mech_path.exists():
        raise FileNotFoundError(f"Missing mechanistic probe log: {mech_path}")

    doc = json.loads(mech_path.read_text(encoding="utf-8"))
    rep = doc["representation_noise_and_momentum_analysis"]
    pil = doc["unity_pil_closed_loop_ablation"]

    alif_rep = rep["spwm_alif_gamma_0.18"]
    lif_rep = rep["spwm_lif_gamma_0.00"]
    ann_rep = rep["ann_rate_continuous"]

    alif_pil = pil["spwm_alif_gamma_0.18"]
    lif_pil = pil["spwm_lif_gamma_0.00"]

    masking_pct = {
        "ALIF": 100.0 * float(alif_rep["memory_zero_delta_fraction_under_1pct_noise"]),
        "LIF": 100.0 * float(lif_rep["memory_zero_delta_fraction_under_1pct_noise"]),
        "ANN": 100.0 * float(ann_rep["memory_zero_delta_fraction_under_1pct_noise"]),
    }
    if abs(round(masking_pct["ALIF"], 2) - 99.84) > 0.02:
        raise ValueError(f"ALIF masking {masking_pct['ALIF']:.3f}% != 99.84%")
    if abs(round(masking_pct["LIF"], 2) - 99.82) > 0.02:
        raise ValueError(f"LIF masking {masking_pct['LIF']:.3f}% != 99.82%")
    if abs(round(masking_pct["ANN"], 2) - 1.61) > 0.02:
        raise ValueError(f"ANN masking {masking_pct['ANN']:.3f}% != 1.61%")

    dispersion = {
        "ALIF_pre": float(alif_rep["pre_attachment_z_dispersion_mean"]),
        "ALIF_post": float(alif_rep["post_attachment_z_dispersion_mean"]),
        "ALIF_rate": 100.0 * float(alif_rep["mean_memory_activation"]),
        "LIF_pre": float(lif_rep["pre_attachment_z_dispersion_mean"]),
        "LIF_post": float(lif_rep["post_attachment_z_dispersion_mean"]),
        "LIF_rate": 100.0 * float(lif_rep["mean_memory_activation"]),
    }
    if abs(round(dispersion["ALIF_pre"], 3) - 0.701) > 0.002:
        raise ValueError("ALIF pre-dispersion mismatch")
    if abs(round(dispersion["ALIF_post"], 3) - 0.587) > 0.002:
        raise ValueError("ALIF post-dispersion mismatch")
    if abs(round(dispersion["LIF_pre"], 3) - 0.921) > 0.002:
        raise ValueError("LIF pre-dispersion mismatch")
    if abs(round(dispersion["LIF_post"], 3) - 1.139) > 0.002:
        raise ValueError("LIF post-dispersion mismatch")

    ood_retention = {
        "ALIF_noise": float(alif_pil["sensory_noise_1pct"]["grasp_success_rate_pct"]),
        "LIF_noise": float(lif_pil["sensory_noise_1pct"]["grasp_success_rate_pct"]),
        "ALIF_mass": float(alif_pil["payload_4_80kg"]["grasp_success_rate_pct"]),
        "LIF_mass": float(lif_pil["payload_4_80kg"]["grasp_success_rate_pct"]),
    }
    if abs(ood_retention["ALIF_noise"] - 64.0) > 0.1 or abs(ood_retention["LIF_noise"] - 58.0) > 0.1:
        raise ValueError("Noise OOD grasp retention mismatch")
    if abs(ood_retention["ALIF_mass"] - 42.0) > 0.1 or abs(ood_retention["LIF_mass"] - 36.0) > 0.1:
        raise ValueError("4.80kg OOD grasp retention mismatch")

    return {
        "masking_pct": masking_pct,
        "dispersion": dispersion,
        "ood_retention": ood_retention,
    }


def build_fig4(out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build and export Figure 4 (ALIF vs. LIF vs. ANN-Rate Mechanistic Probes)."""
    apply_ieee_ral_style()
    data = extract_fig4_data()

    fig = plt.figure(figsize=(3.38, 1.66))
    gs = gridspec.GridSpec(
        1,
        3,
        width_ratios=[1.0, 1.15, 1.12],
        wspace=0.45,
        left=0.10,
        right=0.985,
        top=0.84,
        bottom=0.17,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    c_alif = PALETTE["spwm_rgh"]       # #0072B2 (Teal / Blue)
    c_lif = PALETTE["lif_unadapted"]   # #009E73 (Olive / Green)
    c_ann = PALETTE["ann_rgh"]         # #CC79A7 (Muted Purple)

    # -------------------------------------------------------------------------
    # Panel (a): 1.0% Noise Zero-Delta Masking (%)
    # -------------------------------------------------------------------------
    style_axis(ax_a, grid_axis="y")
    mask_d: Dict[str, float] = data["masking_pct"]  # type: ignore[assignment]
    x_a = np.array([0.0, 1.05, 2.10])
    vals_a = [mask_d["ALIF"], mask_d["LIF"], mask_d["ANN"]]
    cols_a = [c_alif, c_lif, c_ann]

    bars_a = ax_a.bar(
        x_a,
        vals_a,
        width=0.58,
        color=cols_a,
        edgecolor="#1F2937",
        linewidth=0.5,
        zorder=3,
    )
    # Stagger labels cleanly so 99.84% and 99.82% have generous whitespace
    y_label_offsets = [10.0, 2.0, 2.5]
    for bar, val, dy in zip(bars_a, vals_a, y_label_offsets):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + dy,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=4.75,
            fontweight="bold",
            color="#1F2937",
            zorder=4,
        )

    ax_a.set_xlim(-0.55, 2.65)
    ax_a.set_ylim(0.0, 122.0)
    ax_a.set_yticks([0, 50, 100])
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(["ALIF", "LIF", "ANN"], fontsize=5.6)
    ax_a.set_ylabel("Zero-$\\Delta$ Mask (%)", labelpad=1.5)
    ax_a.set_title("(a) Noise Masking", pad=8.0, fontsize=6.4)

    # -------------------------------------------------------------------------
    # Panel (b): Post-Impact Latent Dispersion (Pre-Contact -> Post-Contact)
    # -------------------------------------------------------------------------
    style_axis(ax_b, grid_axis="y")
    disp: Dict[str, float] = data["dispersion"]  # type: ignore[assignment]
    x_b = np.array([0.0, 1.0])

    # LIF dumbbell markers + upward directional arrow
    ax_b.plot(
        x_b,
        [disp["LIF_pre"], disp["LIF_post"]],
        color=c_lif,
        linestyle="--",
        linewidth=1.0,
        marker="s",
        markersize=3.2,
        zorder=3,
    )
    ax_b.annotate(
        "",
        xy=(0.94, disp["LIF_post"] - 0.015),
        xytext=(0.06, disp["LIF_pre"] + 0.015),
        arrowprops=dict(
            arrowstyle="-|>",
            mutation_scale=6.0,
            color=c_lif,
            lw=1.0,
        ),
        zorder=4,
    )

    # ALIF dumbbell markers + downward directional arrow
    ax_b.plot(
        x_b,
        [disp["ALIF_pre"], disp["ALIF_post"]],
        color=c_alif,
        linestyle="-",
        linewidth=1.15,
        marker="o",
        markersize=3.4,
        zorder=4,
    )
    ax_b.annotate(
        "",
        xy=(0.94, disp["ALIF_post"] + 0.012),
        xytext=(0.06, disp["ALIF_pre"] - 0.012),
        arrowprops=dict(
            arrowstyle="-|>",
            mutation_scale=6.0,
            color=c_alif,
            lw=1.1,
        ),
        zorder=5,
    )

    # Exact endpoint & trajectory annotations
    ax_b.text(
        -0.08,
        disp["LIF_pre"],
        "0.921",
        ha="right",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=c_lif,
    )
    ax_b.text(
        1.08,
        disp["LIF_post"],
        "1.139",
        ha="left",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=c_lif,
    )
    ax_b.text(
        0.48,
        1.15,
        "Expansion\n(LIF 21.2%)",
        ha="center",
        va="bottom",
        fontsize=4.8,
        fontweight="bold",
        color=c_lif,
        linespacing=1.05,
    )

    ax_b.text(
        -0.08,
        disp["ALIF_pre"],
        "0.701",
        ha="right",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=c_alif,
    )
    ax_b.text(
        1.08,
        disp["ALIF_post"],
        "0.587",
        ha="left",
        va="center",
        fontsize=4.9,
        fontweight="bold",
        color=c_alif,
    )
    ax_b.text(
        0.50,
        0.49,
        "Contraction\n(ALIF 12.3%)",
        ha="center",
        va="top",
        fontsize=4.8,
        fontweight="bold",
        color=c_alif,
        linespacing=1.05,
    )

    ax_b.set_xlim(-0.52, 1.52)
    ax_b.set_ylim(0.25, 1.38)
    ax_b.set_yticks([0.4, 0.8, 1.2])
    ax_b.set_xticks([0.0, 1.0])
    ax_b.set_xticklabels(["Pre-$t_c$", "Post-$t_c$"], fontsize=5.6)
    ax_b.set_ylabel("Latent Disp. ($\\sigma_z$)", labelpad=1.5)
    ax_b.set_title("(b) Impact Dispersion", pad=8.0, fontsize=6.4)

    # -------------------------------------------------------------------------
    # Panel (c): OOD Grasp Retention (%) (ALIF vs. LIF)
    # -------------------------------------------------------------------------
    style_axis(ax_c, grid_axis="y")
    ret: Dict[str, float] = data["ood_retention"]  # type: ignore[assignment]
    x_c = np.array([0.0, 1.0])
    w_c = 0.30

    alif_vals = [ret["ALIF_noise"], ret["ALIF_mass"]]
    lif_vals = [ret["LIF_noise"], ret["LIF_mass"]]

    b_alif = ax_c.bar(
        x_c - w_c / 2.0,
        alif_vals,
        width=w_c * 0.92,
        color=c_alif,
        edgecolor="#003355",
        linewidth=0.55,
        label="ALIF",
        zorder=3,
    )
    b_lif = ax_c.bar(
        x_c + w_c / 2.0,
        lif_vals,
        width=w_c * 0.92,
        color=c_lif,
        edgecolor="#1F2937",
        linewidth=0.45,
        label="LIF",
        zorder=3,
    )

    for bar, val in zip(b_alif, alif_vals):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.2,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=4.9,
            fontweight="bold",
            color=c_alif,
        )
    for bar, val in zip(b_lif, lif_vals):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.2,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=4.9,
            fontweight="bold",
            color=c_lif,
        )

    # Highlight +6.0 pp advantage cleanly above each pair without touching the legend
    ax_c.text(
        0.0,
        74.0,
        "+6.0 pp",
        ha="center",
        va="bottom",
        fontsize=4.8,
        fontweight="bold",
        color=c_alif,
        bbox=dict(
            boxstyle="round,pad=0.10",
            facecolor="#EBF5FB",
            edgecolor=c_alif,
            linewidth=0.45,
        ),
    )
    ax_c.text(
        1.0,
        52.0,
        "+6.0 pp",
        ha="center",
        va="bottom",
        fontsize=4.8,
        fontweight="bold",
        color=c_alif,
        bbox=dict(
            boxstyle="round,pad=0.10",
            facecolor="#EBF5FB",
            edgecolor=c_alif,
            linewidth=0.45,
        ),
    )

    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_ylim(0.0, 92.0)
    ax_c.set_yticks([0, 25, 50, 75])
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["1% Noise", "4.80 kg"], fontsize=5.6)
    ax_c.set_ylabel("OOD Success (%)", labelpad=1.5)
    ax_c.set_title("(c) OOD Retention", pad=8.0, fontsize=6.4)

    ax_c.legend(
        loc="upper right",
        bbox_to_anchor=(1.04, 1.01),
        ncol=1,
        frameon=False,
        fontsize=4.9,
        handlelength=0.8,
        handletextpad=0.25,
        labelspacing=0.18,
    )

    return save_publication_figure(
        fig,
        "fig4_mechanistic",
        out_dir=out_dir,
        pad_inches=0.02,
        use_tight_bbox=True,
    )


if __name__ == "__main__":
    pdf_p, png_p, (w, h) = build_fig4()
    print(f"[Fig 4] Saved {pdf_p} ({w:.3f} in x {h:.3f} in) and {png_p}")
