#!/usr/bin/env python3
"""
Tasks B.2, B.3, and B.4 (Phase 5A — Option C):
  - B.2: Evaluate trained-from-scratch 3-seed SpikeWM-LIF (gamma=0.0, Uniform SA, TR)
         on Test [3600, 3699] (N=300) across Nominal, 1.0% Noise, and 4.80 kg Payload.
         Reuses Phase 3A/3B N=300 JSONs for SpikeWM ALIF (gamma=0.18) and ANN-Rate.
  - B.3: 3-seed offline mechanistic probes (1% noise masking, mean firing rate,
         pre-to-post-contact latent dispersion, FD Jacobian) + paired Exact McNemar
         and Wilcoxon tests (ALIF vs. Trained LIF, ALIF vs. ANN-Rate).
  - B.4: Regenerate figures/fig3_mechanistic_n300.pdf (.png) and update
         results/final_paper_ssot_n300.json with fig3_alif_lif_ann_probe_n300
         and diag_long_horizon_100step.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, wilcoxon
import torch

from experiments.eval.benchmark_mppi_control import load_trajectory_metadata, run_episode
from scripts.diagnostics.analyze_alif_vs_ann_mechanism import _measure_representation_noise_and_dispersion
from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import get_speckle_stats, reset_speckle_stats, set_speckle_filter_enabled
from spwm.models.world_model import SPWM

_FIG_DIR = str(Path(__file__).resolve().parents[1] / "figures")
if _FIG_DIR not in sys.path:
    sys.path.insert(0, _FIG_DIR)
from plot_style import FIGURES_DIR, PALETTE, apply_ieee_ral_style, save_publication_figure, style_axis

SEEDS = (42, 101, 2024)
PHASE3A_DIR = Path("results/unity_pil/phase3a_nominal_n300")
PHASE3B_OOD_DIR = Path("results/unity_pil/phase3b_tables_2_3_4_5/table4_ood")

ALIF_CKPTS = {s: Path(f"results/v0.16.2_parity/spwm_seed{s}/checkpoint_phase_4.pt") for s in SEEDS}
LIF_CKPTS = {s: Path(f"results/v0.16.2_parity/spwm_lif_seed{s}/checkpoint_phase_4.pt") for s in SEEDS}
ANN_CKPTS = {s: Path(f"results/v0.16.2_parity/ann_rate_seed{s}/checkpoint_phase_4.pt") for s in SEEDS}

REGIME_SPECS = [
    ("nominal", None, 0.0),
    ("noise_1pct", None, 0.010),
    ("payload_4_80kg", 4.80, 0.0),
]


def _exact_mcnemar(a_succ: np.ndarray, b_succ: np.ndarray) -> Dict[str, Any]:
    n11 = int(np.sum((a_succ == 1) & (b_succ == 1)))
    n10 = int(np.sum((a_succ == 1) & (b_succ == 0)))
    n01 = int(np.sum((a_succ == 0) & (b_succ == 1)))
    n00 = int(np.sum((a_succ == 0) & (b_succ == 0)))
    disc = n10 + n01
    p_val = 1.0 if disc == 0 else float(binomtest(min(n10, n01), n=disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_total": int(a_succ.size),
        "a_success_pct": float(np.mean(a_succ) * 100.0),
        "b_success_pct": float(np.mean(b_succ) * 100.0),
        "delta_pp": float((np.mean(a_succ) - np.mean(b_succ)) * 100.0),
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "p_mcnemar": p_val,
    }


def _paired_wilcoxon_boot(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    diff = a_vals - b_vals
    p_val = (
        1.0
        if int(np.sum(np.abs(diff) > 1e-12)) == 0
        else float(wilcoxon(a_vals, b_vals, alternative="two-sided", zero_method="wilcox").pvalue)
    )
    n = diff.size
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "a_mean": float(np.mean(a_vals)),
        "b_mean": float(np.mean(b_vals)),
        "diff_mean": float(np.mean(diff)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_wilcoxon": p_val,
    }


def _compare_paired(a_eps: List[Dict[str, Any]], b_eps: List[Dict[str, Any]], rng: np.random.Generator) -> Dict[str, Any]:
    a_succ = np.array([1 if e["grasp_success"] else 0 for e in a_eps], dtype=np.int64)
    b_succ = np.array([1 if e["grasp_success"] else 0 for e in b_eps], dtype=np.int64)
    a_min = np.array([float(e["min_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_min = np.array([float(e["min_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_term = np.array([float(e["terminal_placement_error_cm"]) for e in a_eps], dtype=np.float64)
    b_term = np.array([float(e["terminal_placement_error_cm"]) for e in b_eps], dtype=np.float64)
    a_rot = np.array([float(e["final_rot_error_rad"]) for e in a_eps], dtype=np.float64)
    b_rot = np.array([float(e["final_rot_error_rad"]) for e in b_eps], dtype=np.float64)
    return {
        "mcnemar": _exact_mcnemar(a_succ, b_succ),
        "min_err_cm": _paired_wilcoxon_boot(a_min, b_min, rng),
        "term_err_cm": _paired_wilcoxon_boot(a_term, b_term, rng),
        "final_rot_rad": _paired_wilcoxon_boot(a_rot, b_rot, rng),
    }


def _summarize_3seed_eps(by_seed: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    seed_succ = [float(np.mean([100.0 if e["grasp_success"] else 0.0 for e in by_seed[s]])) for s in SEEDS]
    all_eps = [e for s in SEEDS for e in by_seed[s]]
    return {
        "n_episodes": len(all_eps),
        "per_seed_succ_pct": seed_succ,
        "mean_succ_pct": float(np.mean(seed_succ)),
        "std_succ_pct": float(np.std(seed_succ, ddof=1)),
        "mean_latch_pct": float(np.mean([100.0 if e["payload_attached"] else 0.0 for e in all_eps])),
        "mean_min_err_cm": float(np.mean([float(e["min_placement_error_cm"]) for e in all_eps])),
        "mean_term_err_cm": float(np.mean([float(e["terminal_placement_error_cm"]) for e in all_eps])),
        "mean_rot_rad": float(np.mean([float(e["final_rot_error_rad"]) for e in all_eps])),
    }


def _load_existing_eps(model_key: str, regime: str, seed: int) -> List[Dict[str, Any]]:
    if regime == "nominal":
        p = PHASE3A_DIR / f"{model_key}_trust_region_seed{seed}.json"
    else:
        p = PHASE3B_OOD_DIR / f"{model_key}_tr_{regime}_seed{seed}.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)["episodes"]


def _fmt_signed_unicode(val: float, suffix: str = "%") -> str:
    if val >= 0.0:
        return f"+{val:.1f}{suffix}"
    return f"\u2212{abs(val):.1f}{suffix}"


def build_fig3_n300(summary: Dict[str, Any], out_dir: Path = FIGURES_DIR) -> Tuple[Path, Path, Tuple[float, float]]:
    apply_ieee_ral_style()
    fig = plt.figure(figsize=(3.46, 1.92))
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

    c_alif = PALETTE["spwm_rgh"]
    c_lif = PALETTE["spwm_lif"]
    c_ann = PALETTE["ann_rate"]
    c_dark = PALETTE["ink_dark"]

    model_specs = [
        ("spwm_alif", "ALIF ($\\gamma\\!=\\!0.18$)", c_alif, "o", "-"),
        ("spwm_lif", "LIF ($\\gamma\\!=\\!0.00$, trained)", c_lif, "s", "--"),
        ("ann_rate", "ANN-Rate", c_ann, "^", ":"),
    ]

    # Panel (a): Impact Dispersion & Multi-Step 1% Noise EE Drift (3-seed offline probes)
    style_axis(ax_a, grid_axis="y")
    probes = summary["offline_mechanistic_probes_3seed"]
    disp_pre = {k: probes[k]["pre_attachment_z_dispersion_mean"] for k, *_ in model_specs}
    disp_post = {k: probes[k]["post_attachment_z_dispersion_mean"] for k, *_ in model_specs}
    ee_drift_on = {k: probes[k]["filter_on_traj_mean_ee_drift_cm"] for k, *_ in model_specs}
    act_rate = {k: probes[k]["mean_memory_activation"] for k, *_ in model_specs}

    x_a = np.array([0.0, 1.0])
    for m_key, m_lbl, m_col, marker, ls in model_specs:
        ax_a.plot(
            x_a,
            [disp_pre[m_key], disp_post[m_key]],
            color=m_col,
            linestyle=ls,
            linewidth=1.45,
            marker=marker,
            markersize=3.8,
            label=m_lbl,
            zorder=4,
        )

    y_max_line = max(max(disp_pre.values()), max(disp_post.values()))
    y_lim_top = max(1.88, y_max_line + 0.62)

    ax_a.text(
        0.50,
        y_lim_top * 0.965,
        (
            f"1% EE Drift: {ee_drift_on['spwm_alif']:.2f}/{ee_drift_on['spwm_lif']:.2f}/{ee_drift_on['ann_rate']:.2f} cm\n"
            f"Rate: {act_rate['spwm_alif']:.2f}/{act_rate['spwm_lif']:.2f}/{act_rate['ann_rate']:.2f}"
        ),
        ha="center",
        va="top",
        fontsize=6.5,
        color=PALETTE["ink_muted"],
        linespacing=1.15,
        zorder=5,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.55),
    )

    # Place clean, collision-free delta labels for LIF (top), ALIF (below blue), ANN-Rate (above x-axis)
    lif_pct = 100.0 * (disp_post["spwm_lif"] - disp_pre["spwm_lif"]) / max(1e-8, disp_pre["spwm_lif"])
    alif_pct = 100.0 * (disp_post["spwm_alif"] - disp_pre["spwm_alif"]) / max(1e-8, disp_pre["spwm_alif"])
    ann_pct = 100.0 * (disp_post["ann_rate"] - disp_pre["ann_rate"]) / max(1e-8, disp_pre["ann_rate"])

    ax_a.text(
        0.50,
        max(disp_pre["spwm_lif"], disp_post["spwm_lif"]) + 0.09,
        f"{_fmt_signed_unicode(lif_pct)} ({disp_pre['spwm_lif']:.2f}$\\to${disp_post['spwm_lif']:.2f})",
        ha="center",
        va="bottom",
        fontsize=6.6,
        fontweight="bold",
        color="#B45309",
        zorder=5,
    )
    ax_a.text(
        0.50,
        min(disp_pre["spwm_alif"], disp_post["spwm_alif"]) - 0.07,
        f"{_fmt_signed_unicode(alif_pct)} ({disp_pre['spwm_alif']:.2f}$\\to${disp_post['spwm_alif']:.2f})",
        ha="center",
        va="top",
        fontsize=6.6,
        fontweight="bold",
        color=c_alif,
        zorder=5,
    )
    ax_a.text(
        0.50,
        0.03,
        f"{_fmt_signed_unicode(ann_pct)} ({disp_pre['ann_rate']:.2f}$\\to${disp_post['ann_rate']:.2f})",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=c_ann,
        zorder=5,
    )

    ax_a.set_xlim(-0.26, 1.26)
    ax_a.set_ylim(0.0, y_lim_top)
    ax_a.set_xticks([0.0, 1.0])
    ax_a.set_xticklabels(["Pre-$t_c$", "Post-$t_c$"])
    ax_a.set_ylabel("Latent Disp.", labelpad=2.0)
    ax_a.set_title("(a) Impact Dispersion", pad=8.0)

    # Panel (b): 3-Seed PIL Success (%, N=300/regime, TR primary mode)
    style_axis(ax_b, grid_axis="y")
    pil = summary["unity_pil_n300"]
    regimes = ["nominal", "noise_1pct", "payload_4_80kg"]
    x_b = np.array([0.0, 1.0, 2.0])
    bar_w = 0.25
    bar_offsets = [-bar_w, 0.0, bar_w]

    max_bar_top = 0.0
    for idx, (m_key, m_lbl, m_col, _, _) in enumerate(model_specs):
        vals = [pil[r][m_key]["mean_succ_pct"] for r in regimes]
        errs = [pil[r][m_key]["std_succ_pct"] for r in regimes]
        for v, e in zip(vals, errs):
            max_bar_top = max(max_bar_top, v + e)
        ax_b.bar(
            x_b + bar_offsets[idx],
            vals,
            yerr=errs,
            error_kw=dict(elinewidth=0.7, capsize=1.5, ecolor=c_dark, zorder=4),
            width=bar_w * 0.92,
            color=m_col,
            edgecolor=c_dark,
            linewidth=0.45,
            label=m_lbl,
            zorder=3,
        )

    # Highlight largest ALIF vs LIF margin across the 3 regimes
    margins = [pil[r]["spwm_alif"]["mean_succ_pct"] - pil[r]["spwm_lif"]["mean_succ_pct"] for r in regimes]
    best_r = int(np.argmax(margins))
    r_key = regimes[best_r]
    alif_v = pil[r_key]["spwm_alif"]["mean_succ_pct"]
    alif_s = pil[r_key]["spwm_alif"]["std_succ_pct"]
    lif_v = pil[r_key]["spwm_lif"]["mean_succ_pct"]
    lif_s = pil[r_key]["spwm_lif"]["std_succ_pct"]
    x_alif = x_b[best_r] + bar_offsets[0]
    x_lif = x_b[best_r] + bar_offsets[1]
    y_top = max(alif_v + alif_s, lif_v + lif_s) + 2.5
    ax_b.plot(
        [x_alif, x_alif, x_lif, x_lif],
        [alif_v + alif_s + 1.0, y_top + 2.0, y_top + 2.0, lif_v + lif_s + 1.0],
        color=c_alif,
        linewidth=0.85,
        zorder=5,
    )
    ax_b.text(
        0.5 * (x_alif + x_lif),
        y_top + 3.0,
        _fmt_signed_unicode(margins[best_r], suffix=" pp"),
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color=c_alif,
        zorder=5,
    )

    ax_b.set_xlim(-0.50, 2.50)
    ax_b.set_ylim(0.0, max(88.0, y_top + 14.0))
    ax_b.set_yticks([0, 25, 50, 75])
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(["Nom.", "1%\nNoise", "4.80\nkg"])
    ax_b.set_ylabel("PIL Success (%)", labelpad=2.0)
    ax_b.set_title("(b) 3-Seed PIL Success", pad=8.0)

    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=3,
        frameon=False,
        fontsize=6.9,
        handlelength=1.0,
        columnspacing=0.85,
    )

    pdf_p, png_p, dims = save_publication_figure(fig, "fig3_mechanistic_n300", out_dir=out_dir)
    plt.close(fig)
    return pdf_p, png_p, dims


def main() -> None:
    parser = argparse.ArgumentParser(description="Tasks B.2, B.3, B.4: Evaluate trained LIF, probes, Fig 3, SSOT.")
    parser.add_argument("--unity-port", type=int, default=5555)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="results/unity_pil/phase5a_lif_trained_n300")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dataset_dir = Path("sim/ExportedTrajectories")

    alif_cfg = ExperimentConfig.load("configs/train_m1.yaml")
    lif_cfg = ExperimentConfig.load("configs/train_m1_lif.yaml")
    assert float(lif_cfg.neuron.gamma) == 0.0

    test_ids = list(range(3600, 3700))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    test_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}
    fk = DifferentiableForwardKinematics().to(device)

    # ------------------------------------------------------------------
    # Task B.2: Unity PhysX 4 PIL for Trained SPWM-LIF (3 seeds x 3 regimes)
    # ------------------------------------------------------------------
    missing_lif = [
        (r, s)
        for r, _, _ in REGIME_SPECS
        for s in SEEDS
        if not (out_dir / f"spwm_lif_trained_tr_{r}_seed{s}.json").is_file()
    ]

    unity_env: Optional[UnityClosedLoopEnv] = None
    if missing_lif:
        unity_env = UnityClosedLoopEnv(port=args.unity_port, launch_unity=False, use_compute_shader=True)
        unity_env.reset(3600, warmup_steps=35, return_warmup_events=False)

    lif_models: Dict[int, SPWM] = {}
    lif_eps_by_regime: Dict[str, Dict[int, List[Dict[str, Any]]]] = {r: {} for r, _, _ in REGIME_SPECS}

    try:
        for r_name, mass_ov, noise_p in REGIME_SPECS:
            for seed in SEEDS:
                save_p = out_dir / f"spwm_lif_trained_tr_{r_name}_seed{seed}.json"
                if save_p.is_file():
                    with open(save_p, "r", encoding="utf-8") as f:
                        lif_eps_by_regime[r_name][seed] = json.load(f)["episodes"]
                    print(f"[SKIP] {save_p.name}", flush=True)
                    continue

                if seed not in lif_models:
                    ckpt = torch.load(LIF_CKPTS[seed], map_location=device, weights_only=False)
                    sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
                    m = SPWM.from_config(lif_cfg).to(device)
                    m.load_state_dict(sd, strict=True)
                    m.eval()
                    for c in m.dynamics.memory.cells:
                        assert float(c.gamma) == 0.0
                    lif_models[seed] = m
                model = lif_models[seed]
                ctrl = LatentMPPIController(model.m1, model.physical_decoder, lif_cfg.mppi, fk, device=device)

                set_speckle_filter_enabled(True)
                reset_speckle_stats()
                t0 = time.perf_counter()
                eps: List[Dict[str, Any]] = []
                for idx in range(len(test_ds)):
                    item = test_ds[idx]
                    tid = int(item["trajectory_id"])
                    mass, shape = test_meta[tid]
                    eff_mass = float(mass_ov) if mass_ov is not None else mass
                    ep_seed = int(seed) * 100000 + int(tid)
                    ep = run_episode(
                        model=model,
                        controller=ctrl,
                        fk=fk,
                        events=item["events"].unsqueeze(0).to(device),
                        q_gt=item["joint_positions"].to(device),
                        phase_flags=item["phase_flags"].to(device),
                        traj_id=tid,
                        payload_mass=eff_mass,
                        payload_shape=shape,
                        device=device,
                        actions=item["actions"].unsqueeze(0).to(device),
                        p_gt=item["joint_velocities"].to(device),
                        use_handover=True,
                        use_lookahead=True,
                        physics_in_loop=False,
                        baseline_handover_mode="trust_region",
                        gate_w_max=0.10,
                        gate_trust_radius_rad=0.15,
                        payload_mass_override=mass_ov,
                        event_noise_prob=noise_p,
                        event_noise_seed=seed,
                        episode_seed=ep_seed,
                        unity_env=unity_env,
                    )
                    eps.append(asdict(ep))

                elapsed = time.perf_counter() - t0
                succ_pct = float(np.mean([100.0 if e["grasp_success"] else 0.0 for e in eps]))
                doc = {
                    "model": "spwm_lif_trained_sa",
                    "gamma": 0.0,
                    "regime": r_name,
                    "seed": seed,
                    "checkpoint": str(LIF_CKPTS[seed]),
                    "elapsed_s": elapsed,
                    "filter_stats": get_speckle_stats(),
                    "episodes": eps,
                }
                with open(save_p, "w", encoding="utf-8") as f:
                    json.dump(doc, f, indent=2)
                lif_eps_by_regime[r_name][seed] = eps
                print(
                    f"[DONE] {save_p.name} | Succ={succ_pct:.1f}% | "
                    f"Term={np.mean([e['terminal_placement_error_cm'] for e in eps]):.2f}cm | "
                    f"Rot={np.mean([e['final_rot_error_rad'] for e in eps]):.4f}rad | {elapsed:.1f}s",
                    flush=True,
                )
    finally:
        if unity_env is not None:
            unity_env.close()

    # ------------------------------------------------------------------
    # Task B.3: 3-Seed Offline Mechanistic Probes + Paired Stats (N=300)
    # ------------------------------------------------------------------
    set_speckle_filter_enabled(True)
    per_seed_probes: Dict[str, Dict[str, Any]] = {"spwm_alif": {}, "spwm_lif": {}, "ann_rate": {}}
    for seed in SEEDS:
        # ALIF
        m_alif = SPWM.from_config(alif_cfg).to(device)
        sd_a = torch.load(ALIF_CKPTS[seed], map_location=device, weights_only=False)
        m_alif.load_state_dict(sd_a["model_state"] if "model_state" in sd_a else sd_a, strict=True)
        m_alif.eval()
        per_seed_probes["spwm_alif"][str(seed)] = _measure_representation_noise_and_dispersion(m_alif, test_ds, seed, device)

        # Trained LIF
        m_lif = SPWM.from_config(lif_cfg).to(device)
        sd_l = torch.load(LIF_CKPTS[seed], map_location=device, weights_only=False)
        m_lif.load_state_dict(sd_l["model_state"] if "model_state" in sd_l else sd_l, strict=True)
        m_lif.eval()
        for c in m_lif.dynamics.memory.cells:
            assert float(c.gamma) == 0.0
        per_seed_probes["spwm_lif"][str(seed)] = _measure_representation_noise_and_dispersion(m_lif, test_ds, seed, device)

        # ANN-Rate
        m_ann = ANNWorldModel.from_config(alif_cfg).to(device)
        sd_n = torch.load(ANN_CKPTS[seed], map_location=device, weights_only=False)
        m_ann.load_state_dict(sd_n["model_state"] if "model_state" in sd_n else sd_n, strict=True)
        m_ann.eval()
        per_seed_probes["ann_rate"][str(seed)] = _measure_representation_noise_and_dispersion(m_ann, test_ds, seed, device)

    agg_probes: Dict[str, Dict[str, Any]] = {}
    probe_keys = [
        "traj_mean_joint_drift_rad",
        "traj_mean_ee_drift_cm",
        "mean_memory_activation",
        "pre_attachment_z_dispersion_mean",
        "post_attachment_z_dispersion_mean",
        "mean_fd_jacobian_dp_dE_fro",
    ]
    for m_key in ("spwm_alif", "spwm_lif", "ann_rate"):
        agg_probes[m_key] = {}
        for pk in probe_keys:
            vals = [per_seed_probes[m_key][str(s)][pk] for s in SEEDS]
            agg_probes[m_key][pk] = float(np.mean(vals))
            agg_probes[m_key][f"{pk}_std"] = float(np.std(vals, ddof=1))

    # Aggregate PIL & paired tests
    rng = np.random.default_rng(2026)
    unity_pil_n300: Dict[str, Any] = {}
    paired_tests: Dict[str, Any] = {}
    for r_name, _, _ in REGIME_SPECS:
        alif_by_seed = {s: _load_existing_eps("spwm_sa", r_name, s) for s in SEEDS}
        ann_by_seed = {s: _load_existing_eps("ann_rate_sa", r_name, s) for s in SEEDS}
        lif_by_seed = lif_eps_by_regime[r_name]

        unity_pil_n300[r_name] = {
            "spwm_alif": _summarize_3seed_eps(alif_by_seed),
            "spwm_lif": _summarize_3seed_eps(lif_by_seed),
            "ann_rate": _summarize_3seed_eps(ann_by_seed),
        }
        alif_all = [e for s in SEEDS for e in alif_by_seed[s]]
        lif_all = [e for s in SEEDS for e in lif_by_seed[s]]
        ann_all = [e for s in SEEDS for e in ann_by_seed[s]]
        paired_tests[r_name] = {
            "alif_vs_lif_trained": _compare_paired(alif_all, lif_all, rng),
            "alif_vs_ann_rate": _compare_paired(alif_all, ann_all, rng),
        }

    prov_path = Path("results/cw_sa_uniform/spwm_lif_trained_provenance.json")
    lif_prov = json.load(open(prov_path, "r", encoding="utf-8")) if prov_path.is_file() else {}

    summary = {
        "protocol": {
            "lif_training": "Trained from scratch (Phase 0 -> Phase 1 -> Uniform CW->SA, gamma=0.0)",
            "mode": "trust_region (w_max=0.10, tau=0.15 rad)",
            "universal_coincidence_filter": True,
            "seeds": list(SEEDS),
            "n_per_regime": 300,
        },
        "lif_training_provenance": lif_prov,
        "offline_mechanistic_probes_3seed": agg_probes,
        "offline_mechanistic_probes_per_seed": per_seed_probes,
        "unity_pil_n300": unity_pil_n300,
        "paired_tests_n300": paired_tests,
    }
    summary_path = out_dir / "phase5a_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Phase 5A summary to {summary_path}", flush=True)

    # ------------------------------------------------------------------
    # Task B.4: Regenerate Figure 3 & Update Final Paper SSOT
    # ------------------------------------------------------------------
    pdf_p, png_p, dims = build_fig3_n300(summary, out_dir=FIGURES_DIR)
    print(f"Saved Figure 3 to {pdf_p} & {png_p} ({dims[0]:.3f} x {dims[1]:.3f} in)", flush=True)

    ssot_path = Path("results/final_paper_ssot_n300.json")
    ssot = json.load(open(ssot_path, "r", encoding="utf-8"))
    ssot["fig3_alif_lif_ann_probe_n300"] = summary
    task_a_path = Path("results/unity_pil/diag_long_horizon_100step/task_a_summary.json")
    if task_a_path.is_file():
        ssot["diag_long_horizon_100step"] = json.load(open(task_a_path, "r", encoding="utf-8"))
    with open(ssot_path, "w", encoding="utf-8") as f:
        json.dump(ssot, f, indent=2)
    print(f"Updated {ssot_path} with fig3_alif_lif_ann_probe_n300 and diag_long_horizon_100step.", flush=True)


if __name__ == "__main__":
    main()
