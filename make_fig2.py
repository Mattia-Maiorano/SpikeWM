#!/usr/bin/env python3
"""Generate Figure 2: fig2_recoil.pdf (Contact-Window Recoil Elimination & Forensics).

Specifications:
- Dimensions: 3.50 in x 1.55 in.
- Layout: 2-panel horizontal grid (gridspec, width ratio 1.35 : 1.0, wspace=0.35).
- Panel (a) - Contact-Window EE Error ([t_c-3, t_c+7]):
  * X-axis: Relative step tau = t - t_c from -3 to +7 (integer ticks).
    Vertical dashed line at tau = 0 labeled t_c (Contact).
  * Y-axis: Mean EE Position Error (cm), range [1.2, 2.8].
  * SPWM (RGH) solid #0072B2 curve with markers:
    [1.44, 1.59, 1.86, 2.22, 1.88, 1.84, 1.76, 1.72, 1.71, 1.73, 1.80] cm
    plus +/- SEM shading extracted directly from raw per-episode evaluation JSON logs.
  * Pre-CW->SA Reference (dashed #666666) highlighting the 2.58 cm recoil spike at t_c+1
    with a clean callout arrow: Recoil eliminated (-0.70 cm).
- Panel (b) - N=150 Stratified Success & Failure Modes:
  * Compact horizontal bar chart grouped into two mini-sections separated by a thin divider:
    - Workspace Plane: High (70.0%), Mid (74.1%), Low (37.9%).
    - Payload Mass: Light (62.7%), Med (60.8%), Heavy (47.9%).
  * Inset / footer annotation inside panel:
    0% reach fail | 35/64 fails: SO(3) wrist only.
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
from spwm.data.datasets import EventWorldDataset


SEEDS = (42, 101, 2024)
OFFSETS = list(range(-3, 8))

# Ground-truth manuscript target values (Phase 3 verification anchors)
VERIFIED_SPWM_RGH_CM = [1.44, 1.59, 1.86, 2.22, 1.88, 1.84, 1.76, 1.72, 1.71, 1.73, 1.80]
VERIFIED_PRE_CW_SA_CM = [1.97, 1.92, 1.98, 2.22, 2.58, 2.35, 2.19, 2.10, 2.05, 2.01, 1.99]
VERIFIED_STRATA = {
    "High": 70.0,
    "Mid": 74.1,
    "Low": 37.9,
    "Light": 62.7,
    "Med": 60.8,
    "Heavy": 47.9,
}


def _load_contact_indices(dataset_dir: Path, episode_ids: List[int]) -> Dict[int, int]:
    """Extract idx_tc (step index of contact relative to t_start) from EventWorldDataset."""
    ds = EventWorldDataset(episode_ids, dataset_dir=dataset_dir)
    idx_map: Dict[int, int] = {}
    for idx, tid in enumerate(episode_ids):
        sample = ds[idx]
        phase_flags = sample["phase_flags"]
        p1_indices = (phase_flags == 1).nonzero()
        t_c = int(p1_indices[0].item()) if len(p1_indices) > 0 else 50
        t_start = max(5, t_c - 20)
        idx_map[tid] = t_c - t_start
    return idx_map


def extract_fig2_data(repo_root: Path = REPO_ROOT) -> Dict[str, object]:
    """Ingest and verify per-episode evaluation logs for Figure 2."""
    dataset_dir = repo_root / "sim/ExportedTrajectories"
    test_ids = list(range(3600, 3650))
    idx_tc_map = _load_contact_indices(dataset_dir, test_ids)

    episodes: List[Dict[str, object]] = []
    for seed in SEEDS:
        log_path = repo_root / f"results/unity_pil/ablations/stage4b_seed{seed}/mppi_benchmark_metrics.json"
        if not log_path.exists():
            raise FileNotFoundError(f"Missing Stage 4b PIL evaluation log: {log_path}")
        doc = json.loads(log_path.read_text(encoding="utf-8"))
        episodes.extend(doc["episodes"])

    if len(episodes) != 150:
        raise RuntimeError(f"Expected N=150 pooled nominal episodes, found {len(episodes)}")

    err_by_offset: Dict[int, List[float]] = {off: [] for off in OFFSETS}
    by_plane: Dict[str, List[bool]] = {"High": [], "Mid": [], "Low": []}
    by_mass: Dict[str, List[bool]] = {"Light": [], "Med": [], "Heavy": []}

    for ep in episodes:
        tid = int(ep["trajectory_id"])
        idx_tc = idx_tc_map[tid]
        step_errs = [float(x) for x in ep["step_errors_cm"]]
        for off in OFFSETS:
            pos = idx_tc + off
            if 0 <= pos < len(step_errs):
                err_by_offset[off].append(step_errs[pos])

        plane = str(ep["elevation_plane"])
        mass = float(ep["payload_mass"])
        mass_bin = "Light" if mass < 2.30 else ("Med" if mass < 3.40 else "Heavy")
        is_succ = bool(ep["grasp_success"])
        by_plane[plane].append(is_succ)
        by_mass[mass_bin].append(is_succ)

    spwm_means = [float(np.mean(err_by_offset[off])) for off in OFFSETS]
    spwm_sems = [
        float(np.std(err_by_offset[off], ddof=1) / np.sqrt(len(err_by_offset[off])))
        for off in OFFSETS
    ]

    # Cross-check against manuscript ground-truth values
    for i, (m_val, ref_val) in enumerate(zip(spwm_means, VERIFIED_SPWM_RGH_CM)):
        if abs(round(m_val, 2) - ref_val) > 0.015:
            raise ValueError(
                f"Step offset tau={OFFSETS[i]}: extracted mean {m_val:.3f} cm "
                f"diverges from verified manuscript value {ref_val:.2f} cm"
            )

    # Load pre-CW->SA reference trace from forensic decomposition JSON
    forensic_path = repo_root / "results/unity_pil/forensic_unity_pil_decomposition.json"
    if not forensic_path.exists():
        raise FileNotFoundError(f"Missing forensic decomposition log: {forensic_path}")
    forensic_doc = json.loads(forensic_path.read_text(encoding="utf-8"))
    pre_prof = (
        forensic_doc["test_table2_n150_decomposition"]["SPWM_Stage4b"]["pooled_n150"][
            "step_error_profile_around_tc"
        ]
    )
    pre_means = [
        float(pre_prof[f"t_c{off:+d}" if off != 0 else "t_c"]["mean_cm"])
        for off in OFFSETS
    ]

    strata_pct = {
        "High": 100.0 * float(np.mean(by_plane["High"])),
        "Mid": 100.0 * float(np.mean(by_plane["Mid"])),
        "Low": 100.0 * float(np.mean(by_plane["Low"])),
        "Light": 100.0 * float(np.mean(by_mass["Light"])),
        "Med": 100.0 * float(np.mean(by_mass["Med"])),
        "Heavy": 100.0 * float(np.mean(by_mass["Heavy"])),
    }
    for k, ref_pct in VERIFIED_STRATA.items():
        if abs(round(strata_pct[k], 1) - ref_pct) > 0.15:
            raise ValueError(
                f"Stratum {k}: extracted {strata_pct[k]:.2f}% diverges from verified {ref_pct:.1f}%"
            )

    return {
        "offsets": np.array(OFFSETS, dtype=float),
        "spwm_means": np.array(spwm_means, dtype=float),
        "spwm_sems": np.array(spwm_sems, dtype=float),
        "pre_means": np.array(pre_means, dtype=float),
        "strata_pct": strata_pct,
    }


def build_fig2(out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    """Build and export Figure 2 (Contact-Window Recoil Elimination & Forensics)."""
    apply_ieee_ral_style()
    data = extract_fig2_data()

    fig = plt.figure(figsize=(3.34, 1.50))
    gs = gridspec.GridSpec(
        1,
        2,
        width_ratios=[1.35, 1.0],
        wspace=0.35,
        left=0.11,
        right=0.98,
        top=0.83,
        bottom=0.22,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    c_spwm = PALETTE["spwm_rgh"]       # #0072B2
    c_sky = PALETTE["spwm_ol"]         # #56B4E9
    c_ref = PALETTE["baseline_ref"]    # #666666
    c_rust = PALETTE["gru_rgh"]        # #D55E00
    c_amber = PALETTE["gru_ol"]        # #E69F00

    # -------------------------------------------------------------------------
    # Panel (a): Contact-Window EE Error ([t_c-3, t_c+7])
    # -------------------------------------------------------------------------
    style_axis(ax_a, grid_axis="y")
    tau = data["offsets"]
    spwm_m = data["spwm_means"]
    spwm_s = data["spwm_sems"]
    pre_m = data["pre_means"]

    # Vertical contact line at tau = 0
    ax_a.axvline(
        0.0,
        color="#4B5563",
        linestyle=":",
        linewidth=0.75,
        zorder=2,
    )
    ax_a.text(
        -0.18,
        2.71,
        "$t_c$ (Contact)",
        ha="right",
        va="top",
        fontsize=5.6,
        fontstyle="italic",
        color="#374151",
    )

    # Pre-CW->SA reference trace
    ax_a.plot(
        tau,
        pre_m,
        color=c_ref,
        linestyle="--",
        linewidth=1.05,
        marker="s",
        markersize=2.5,
        label="Pre-CW$\\to$SA Ref.",
        zorder=3,
    )

    # SPWM (RGH) curve + SEM shading
    ax_a.fill_between(
        tau,
        spwm_m - spwm_s,
        spwm_m + spwm_s,
        color=c_spwm,
        alpha=0.18,
        linewidth=0.0,
        zorder=3,
    )
    ax_a.plot(
        tau,
        spwm_m,
        color=c_spwm,
        linestyle="-",
        linewidth=1.25,
        marker="o",
        markersize=2.9,
        label="SPWM (RGH)",
        zorder=4,
    )

    # Highlight recoil elimination at tau = +1 (2.58 cm -> 1.88 cm, -0.70 cm)
    ax_a.annotate(
        "",
        xy=(1.0, 1.91),
        xytext=(1.0, 2.55),
        arrowprops=dict(
            arrowstyle="-|>",
            mutation_scale=6.0,
            color=c_rust,
            lw=0.85,
        ),
        zorder=5,
    )
    ax_a.annotate(
        "Recoil eliminated\n($-0.70$ cm at $t_c\\!+\\!1$)",
        xy=(1.15, 2.50),
        xytext=(1.95, 2.55),
        ha="left",
        va="center",
        fontsize=5.2,
        fontweight="bold",
        color=c_rust,
        linespacing=1.08,
        arrowprops=dict(
            arrowstyle="-",
            color=c_rust,
            lw=0.55,
            shrinkA=0,
            shrinkB=2,
        ),
        zorder=5,
    )

    ax_a.set_xlim(-3.3, 7.3)
    ax_a.set_ylim(1.2, 2.8)
    ax_a.set_xticks(range(-3, 8, 2))
    ax_a.set_xticklabels(["$-3$", "$-1$", "$+1$", "$+3$", "$+5$", "$+7$"])
    ax_a.set_yticks([1.2, 1.6, 2.0, 2.4, 2.8])
    ax_a.set_xlabel("Relative Step $\\tau = t - t_c$", labelpad=2.0)
    ax_a.set_ylabel("Mean EE Error (cm)", labelpad=2.0)
    ax_a.set_title("(a) Contact-Window EE Error", pad=11.0, fontsize=7.2)

    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 0.99),
        ncol=2,
        frameon=False,
        fontsize=5.6,
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.8,
    )

    # -------------------------------------------------------------------------
    # Panel (b): N=150 Stratified Success & Failure Modes
    # -------------------------------------------------------------------------
    style_axis(ax_b, grid_axis="x")
    strata_pct: Dict[str, float] = data["strata_pct"]  # type: ignore[assignment]

    # Top mini-section: Workspace Plane (High, Mid, Low)
    # Bottom mini-section: Payload Mass (Light, Med, Heavy)
    # Gap between sections for clean visual divider
    y_positions = np.array([5.4, 4.5, 3.6, 2.2, 1.3, 0.4])
    labels = ["High", "Mid", "Low", "Light", "Med", "Heavy"]
    values = [strata_pct[k] for k in labels]
    bar_colors = [
        c_spwm,
        c_spwm,
        c_sky,
        "#0088CC",
        "#0088CC",
        c_amber,
    ]

    bars = ax_b.barh(
        y_positions,
        values,
        height=0.64,
        color=bar_colors,
        edgecolor="#1F2937",
        linewidth=0.45,
        zorder=3,
    )

    for bar, val in zip(bars, values):
        ax_b.text(
            val + 2.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            ha="left",
            va="center",
            fontsize=5.6,
            fontweight="bold",
            color="#1F2937",
            zorder=4,
        )

    # Thin divider between Workspace Plane and Payload Mass sections
    ax_b.axhline(2.90, color="#6B7280", linestyle="--", linewidth=0.55, zorder=2)
    ax_b.text(
        103.0,
        3.60,
        "Plane",
        ha="right",
        va="center",
        fontsize=5.2,
        fontstyle="italic",
        fontweight="bold",
        color="#4B5563",
    )
    ax_b.text(
        103.0,
        0.40,
        "Mass",
        ha="right",
        va="center",
        fontsize=5.2,
        fontstyle="italic",
        fontweight="bold",
        color="#4B5563",
    )

    ax_b.set_yticks(y_positions)
    ax_b.set_yticklabels(labels, fontsize=5.9)
    ax_b.set_xlim(0.0, 105.0)
    ax_b.set_ylim(-0.95, 6.05)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Grasp Success (%)", labelpad=2.0)
    ax_b.set_title("(b) $N\\!=\\!150$ Stratification", pad=11.0, fontsize=7.2)

    # Footer badge inside Panel (b)
    ax_b.text(
        52.5,
        -0.48,
        "0% reach fail | 35/64: $\\mathrm{SO}(3)$ wrist only",
        ha="center",
        va="center",
        fontsize=5.15,
        fontweight="bold",
        color="#1F2937",
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="#F3F4F6",
            edgecolor="#9CA3AF",
            linewidth=0.5,
        ),
        zorder=5,
    )

    return save_publication_figure(
        fig,
        "fig2_recoil",
        out_dir=out_dir,
        pad_inches=0.02,
        use_tight_bbox=True,
    )


if __name__ == "__main__":
    pdf_p, png_p, (w, h) = build_fig2()
    print(f"[Fig 2] Saved {pdf_p} ({w:.3f} in x {h:.3f} in) and {png_p}")
