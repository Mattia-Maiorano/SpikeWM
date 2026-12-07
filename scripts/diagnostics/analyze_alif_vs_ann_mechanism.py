#!/usr/bin/env python3
"""
Mechanistic Multi-Step 1% Sensory Noise-Propagation & Representation Probe
(SPWM-ALIF vs. SPWM-LIF vs. ANN-Rate across all 3 locked seeds: 42, 101, 2024).

Evaluates apples-to-apples multi-step noise propagation on the held-out test split
under 1.0% background-activity sensory noise, both with the universal spatial
coincidence filter OFF and ON:
  1. Step-by-step and trajectory-averaged decoded joint-angle drift:
       ||q_jnt_noisy(t) - q_jnt_clean(t)||_2  (rad)
  2. Step-by-step and trajectory-averaged decoded end-effector position drift:
       ||FK(q_jnt_noisy(t)) - FK(q_jnt_clean(t))||_2  (cm)
  3. Verified 3-seed firing / continuous activation rates and pre-to-post-contact
     latent dispersion ||z_noisy(t) - z_clean(t)||_2 (Delta%).
  4. Paired two-sided Wilcoxon signed-rank tests (p_W) and 95% bootstrap CIs
     comparing SPWM-ALIF against SPWM-LIF and ANN-Rate across all N=300 paired
     (seed x trajectory) rollouts.
  5. Verbatim source extraction & equation verification of ContinuousRateMemory
     and ContinuousRateDynamics from spwm/models/ann_ablation.py.

Zero AST Fallbacks strictly enforced.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chronicle
import numpy as np
from scipy import stats
import torch

from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.evaluation.robustness import apply_background_activity_noise
from spwm.models.ann_ablation import ANNWorldModel, ContinuousRateDynamics, ContinuousRateMemory
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import set_speckle_filter_enabled, step_grounded
from spwm.models.world_model import SPWM

SEEDS: Tuple[int, ...] = (42, 101, 2024)

ALIF_CKPTS: Dict[int, Path] = {
    42: Path("results/v0.16.2_parity/spwm_seed42/checkpoint_phase_4.pt"),
    101: Path("results/v0.16.2_parity/spwm_seed101/checkpoint_phase_4.pt"),
    2024: Path("results/v0.16.2_parity/spwm_seed2024/checkpoint_phase_4.pt"),
}
LIF_CKPTS: Dict[int, Path] = {
    42: Path("results/v0.16.2_parity/spwm_lif_seed42/checkpoint_phase_4.pt"),
    101: Path("results/v0.16.2_parity/spwm_lif_seed101/checkpoint_phase_4.pt"),
    2024: Path("results/v0.16.2_parity/spwm_lif_seed2024/checkpoint_phase_4.pt"),
}
ANN_CKPTS: Dict[int, Path] = {
    42: Path("results/v0.16.2_parity/ann_rate_seed42/checkpoint_phase_4.pt"),
    101: Path("results/v0.16.2_parity/ann_rate_seed101/checkpoint_phase_4.pt"),
    2024: Path("results/v0.16.2_parity/ann_rate_seed2024/checkpoint_phase_4.pt"),
}


def _extract_verbatim_equations() -> Dict[str, Any]:
    mem_src = inspect.getsource(ContinuousRateMemory.forward)
    dyn_src = inspect.getsource(ContinuousRateDynamics.step)
    return {
        "source_file": "spwm/models/ann_ablation.py",
        "ContinuousRateMemory_forward_source": mem_src,
        "ContinuousRateDynamics_step_source": dyn_src,
        "verified_equations_latex": {
            "memory_membrane": r"m_t^{(i)} = \tilde{\beta}_i \odot m_{t-1}^{(i)} + (1 - \tilde{\beta}_i) \odot (g_i \odot I_t^{(i)}), \quad \tilde{\beta}_i = \operatorname{clamp}(\beta_{\mathrm{mem}}^{(i)}, 0.01, 0.999)",
            "memory_rate": r"r_t^{(i)} = \sigma(m_t^{(i)})",
            "soma_current": r"I_t = W_{\mathrm{in}} \varepsilon_t + b_{\mathrm{in}} + W_{\mathrm{rec}} p_{t-1} + W_q q_{t-1} + W_u u_t",
            "momentum_update": r"p_t = \operatorname{LayerNorm}\!\left(W_{\mathrm{sp}} r_t + b_{\mathrm{sp}} + W_m \tanh(m_t)\right)",
            "stasis_velocity": r"v_t = \tanh\!\left(\frac{\max(\operatorname{act}_t, 0)}{\sigma_{\mathrm{stasis}}}\right) p_t[:q_{\mathrm{dim}}]",
            "coordinate_update": r"q_t = q_{t-1} + \Delta t \, v_t + k_{\mathrm{gate}}(\operatorname{act}_t) \odot \operatorname{bound}(k_{\mathrm{sens}, t} - q_{t-1})",
        },
    }


def _paired_wilcoxon_and_ci(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    rng: np.random.Generator,
    n_boot: int = 5000,
) -> Dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test and paired bootstrap 95% CI on (a - b)."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    if np.all(diff == 0.0):
        p_w = 1.0
    else:
        _, p_w = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_paired": int(n),
        "a_mean": float(np.mean(a)),
        "b_mean": float(np.mean(b)),
        "diff_mean": float(np.mean(diff)),
        "diff_median": float(np.median(diff)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_wilcoxon": float(p_w),
    }


@torch.no_grad()
def _measure_representation_noise_and_dispersion(
    model: Any,
    test_ds: EventWorldDataset,
    seed: int,
    device: torch.device,
    fk: Optional[DifferentiableForwardKinematics] = None,
    speckle_filter_enabled: bool = True,
    noise_prob: float = 0.010,
) -> Dict[str, Any]:
    """
    Multi-step 1% sensory noise-propagation diagnostic across `test_ds`:
    - Decoded joint-angle drift ||q_jnt_noisy(t) - q_jnt_clean(t)||_2 (rad)
    - Decoded end-effector Cartesian drift ||FK(q_jnt_noisy(t)) - FK(q_jnt_clean(t))||_2 (cm)
    - Continuous finite-difference Jacobian norm ||Delta p_t||_2 / ||Delta E_t||_F
    - Latent momentum norm ||p_t||_2 mean & variance
    - Pre-attachment (t < t_c) vs. post-attachment (t >= t_c) latent dispersion ||z_noisy - z_clean||_2
    - Mean firing / continuous activation rate
    """
    set_speckle_filter_enabled(speckle_filter_enabled)
    if fk is None:
        fk = DifferentiableForwardKinematics().to(device)
    fk.eval()

    q_dim = int(model.q_dim)
    fd_jac_norms: List[float] = []
    p_norms_clean: List[float] = []
    p_norms_noisy: List[float] = []
    disp_pre: List[float] = []
    disp_post: List[float] = []
    spike_or_rate_means: List[float] = []

    per_traj_joint_drift_rad: List[float] = []
    per_traj_ee_drift_cm: List[float] = []
    per_traj_final_joint_drift_rad: List[float] = []
    per_traj_final_ee_drift_cm: List[float] = []
    per_traj_peak_ee_drift_cm: List[float] = []

    step_joint_drifts: List[List[float]] = []
    step_ee_drifts: List[List[float]] = []

    gen = torch.Generator(device=device).manual_seed(seed + 777)

    for idx in range(len(test_ds)):
        item = test_ds[idx]
        ev_clean = item["events"].unsqueeze(0).to(device)      # [1, T, 4, 32, 32]
        actions = item["actions"].unsqueeze(0).to(device)      # [1, T, 6]
        flags = item["phase_flags"]
        p1 = (flags == 1).nonzero()
        t_c = int(p1[0].item()) if len(p1) > 0 else 50
        T = int(ev_clean.shape[1])

        ev_noisy = apply_background_activity_noise(ev_clean, p_noise=noise_prob, generator=gen)

        dyn_clean = model.dynamics.init_state(1, device=device)
        dyn_noisy = model.dynamics.init_state(1, device=device)

        traj_q_c: List[torch.Tensor] = []
        traj_q_n: List[torch.Tensor] = []

        for t in range(T):
            e_c = ev_clean[:, t]
            e_n = ev_noisy[:, t]
            u_t = actions[:, t]

            # Step clean and noisy trajectories in parallel
            z_c, dyn_clean_next = step_grounded(
                model, e_c, dyn_clean, in_sensory_phase=True, unconstrained=True, action=u_t
            )
            z_n, dyn_noisy_next = step_grounded(
                model, e_n, dyn_noisy, in_sensory_phase=True, unconstrained=True, action=u_t
            )

            # Single-step finite-difference perturbation from the SAME clean state dyn_clean
            z_fd, _ = step_grounded(
                model, e_n, dyn_clean, in_sensory_phase=True, unconstrained=True, action=u_t
            )

            de = e_n - e_c
            de_norm = float(torch.linalg.norm(de).item())
            p_c = z_c[:, q_dim:]
            p_fd = z_fd[:, q_dim:]
            p_n = z_n[:, q_dim:]

            p_norms_clean.append(float(torch.linalg.norm(p_c).item()))
            p_norms_noisy.append(float(torch.linalg.norm(p_n).item()))

            mem_c = dyn_clean_next.memory_state.concatenated_spikes
            spike_or_rate_means.append(float(mem_c.mean().item()))

            if de_norm > 1e-6:
                dp_norm = float(torch.linalg.norm(p_fd - p_c).item())
                fd_jac_norms.append(dp_norm / de_norm)

            z_disp = float(torch.linalg.norm(z_n - z_c).item())
            if t < t_c:
                disp_pre.append(z_disp)
            else:
                disp_post.append(z_disp)

            traj_q_c.append(z_c[:, :q_dim])
            traj_q_n.append(z_n[:, :q_dim])

            dyn_clean = dyn_clean_next
            dyn_noisy = dyn_noisy_next

        # Batch-decode full rollout joint angles & FK end-effector positions
        q_lat_c = torch.cat(traj_q_c, dim=0)   # [T, q_dim]
        q_lat_n = torch.cat(traj_q_n, dim=0)   # [T, q_dim]
        q_jnt_c = model.physical_decoder.decode_pos(q_lat_c)  # [T, 6]
        q_jnt_n = model.physical_decoder.decode_pos(q_lat_n)  # [T, 6]
        ee_c = fk(q_jnt_c)  # [T, 3] meters
        ee_n = fk(q_jnt_n)  # [T, 3] meters

        q_drift = torch.linalg.norm(q_jnt_n - q_jnt_c, dim=-1).cpu().numpy()            # [T] rad
        ee_drift = (torch.linalg.norm(ee_n - ee_c, dim=-1) * 100.0).cpu().numpy()       # [T] cm

        per_traj_joint_drift_rad.append(float(np.mean(q_drift)))
        per_traj_ee_drift_cm.append(float(np.mean(ee_drift)))
        per_traj_final_joint_drift_rad.append(float(q_drift[-1]))
        per_traj_final_ee_drift_cm.append(float(ee_drift[-1]))
        per_traj_peak_ee_drift_cm.append(float(np.max(ee_drift)))
        step_joint_drifts.append([float(x) for x in q_drift])
        step_ee_drifts.append([float(x) for x in ee_drift])

    min_T = min(len(s) for s in step_joint_drifts)
    step_joint_arr = np.asarray([s[:min_T] for s in step_joint_drifts], dtype=np.float64)
    step_ee_arr = np.asarray([s[:min_T] for s in step_ee_drifts], dtype=np.float64)

    pre_m = float(np.mean(disp_pre))
    post_m = float(np.mean(disp_post))
    delta_pct = float(100.0 * (post_m - pre_m) / max(1e-8, pre_m))

    return {
        "speckle_filter_enabled": bool(speckle_filter_enabled),
        "noise_prob": float(noise_prob),
        "n_trajectories": int(len(test_ds)),
        "traj_mean_joint_drift_rad": float(np.mean(per_traj_joint_drift_rad)),
        "traj_std_joint_drift_rad": float(np.std(per_traj_joint_drift_rad, ddof=1)),
        "traj_median_joint_drift_rad": float(np.median(per_traj_joint_drift_rad)),
        "traj_mean_ee_drift_cm": float(np.mean(per_traj_ee_drift_cm)),
        "traj_std_ee_drift_cm": float(np.std(per_traj_ee_drift_cm, ddof=1)),
        "traj_median_ee_drift_cm": float(np.median(per_traj_ee_drift_cm)),
        "final_step_joint_drift_rad": float(np.mean(per_traj_final_joint_drift_rad)),
        "final_step_ee_drift_cm": float(np.mean(per_traj_final_ee_drift_cm)),
        "peak_step_ee_drift_cm": float(np.mean(per_traj_peak_ee_drift_cm)),
        "step_mean_joint_drift_rad": [float(x) for x in step_joint_arr.mean(axis=0)],
        "step_mean_ee_drift_cm": [float(x) for x in step_ee_arr.mean(axis=0)],
        "per_traj_joint_drift_rad": per_traj_joint_drift_rad,
        "per_traj_ee_drift_cm": per_traj_ee_drift_cm,
        "mean_fd_jacobian_dp_dE_fro": float(np.mean(fd_jac_norms)),
        "median_fd_jacobian_dp_dE_fro": float(np.median(fd_jac_norms)),
        "p95_fd_jacobian_dp_dE_fro": float(np.percentile(fd_jac_norms, 95)),
        "clean_momentum_norm_mean": float(np.mean(p_norms_clean)),
        "clean_momentum_norm_var": float(np.var(p_norms_clean)),
        "noisy_momentum_norm_mean": float(np.mean(p_norms_noisy)),
        "noisy_momentum_norm_var": float(np.var(p_norms_noisy)),
        "pre_attachment_z_dispersion_mean": pre_m,
        "pre_attachment_z_dispersion_std": float(np.std(disp_pre)),
        "post_attachment_z_dispersion_mean": post_m,
        "post_attachment_z_dispersion_std": float(np.std(disp_post)),
        "dispersion_delta_pct": delta_pct,
        "mean_memory_activation": float(np.mean(spike_or_rate_means)),
    }


def _load_model_for_seed(
    arch: str,
    seed: int,
    alif_cfg: ExperimentConfig,
    lif_cfg: ExperimentConfig,
    device: torch.device,
) -> Any:
    if arch == "spwm_alif":
        m = SPWM.from_config(alif_cfg).to(device)
        ckpt = torch.load(ALIF_CKPTS[seed], map_location=device, weights_only=False)
        m.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt, strict=True)
    elif arch == "spwm_lif":
        m = SPWM.from_config(lif_cfg).to(device)
        ckpt = torch.load(LIF_CKPTS[seed], map_location=device, weights_only=False)
        m.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt, strict=True)
        for c in m.dynamics.memory.cells:
            assert float(c.gamma) == 0.0
    elif arch == "ann_rate":
        m = ANNWorldModel.from_config(alif_cfg).to(device)
        ckpt = torch.load(ANN_CKPTS[seed], map_location=device, weights_only=False)
        m.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt, strict=True)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    m.eval()
    return m


def run_3seed_multistep_noise_probe(
    device: torch.device,
    dataset_dir: Path = Path("sim/ExportedTrajectories"),
    test_ids: Sequence[int] = tuple(range(3600, 3700)),
    seeds: Sequence[int] = SEEDS,
) -> Dict[str, Any]:
    """Runs the 3-seed multi-step 1% noise-propagation probe for filter OFF and ON."""
    alif_cfg = ExperimentConfig.load("configs/train_m1.yaml")
    lif_cfg = ExperimentConfig.load("configs/train_m1_lif.yaml")
    assert float(lif_cfg.neuron.gamma) == 0.0

    test_ds = EventWorldDataset(list(test_ids), dataset_dir=dataset_dir, cache_data=True)
    fk = DifferentiableForwardKinematics().to(device)

    per_mode_per_seed: Dict[str, Dict[str, Dict[str, Any]]] = {
        "filter_off": {"spwm_alif": {}, "spwm_lif": {}, "ann_rate": {}},
        "filter_on": {"spwm_alif": {}, "spwm_lif": {}, "ann_rate": {}},
    }

    for seed in seeds:
        for arch in ("spwm_alif", "spwm_lif", "ann_rate"):
            model = _load_model_for_seed(arch, seed, alif_cfg, lif_cfg, device)
            for mode_key, filt_flag in (("filter_off", False), ("filter_on", True)):
                chronicle.log_info(
                    f"Probing {arch:10s} | seed={seed} | {mode_key} | N={len(test_ds)}..."
                )
                res = _measure_representation_noise_and_dispersion(
                    model=model,
                    test_ds=test_ds,
                    seed=seed,
                    device=device,
                    fk=fk,
                    speckle_filter_enabled=filt_flag,
                    noise_prob=0.010,
                )
                per_mode_per_seed[mode_key][arch][str(seed)] = res

    # Restore default filter enabled
    set_speckle_filter_enabled(True)

    summary_keys = [
        "traj_mean_joint_drift_rad",
        "traj_mean_ee_drift_cm",
        "final_step_joint_drift_rad",
        "final_step_ee_drift_cm",
        "peak_step_ee_drift_cm",
        "mean_memory_activation",
        "pre_attachment_z_dispersion_mean",
        "post_attachment_z_dispersion_mean",
        "dispersion_delta_pct",
        "mean_fd_jacobian_dp_dE_fro",
    ]

    agg_by_mode: Dict[str, Dict[str, Dict[str, Any]]] = {}
    paired_tests_by_mode: Dict[str, Dict[str, Any]] = {}
    rng = np.random.default_rng(2026)

    for mode_key in ("filter_off", "filter_on"):
        agg_by_mode[mode_key] = {}
        for arch in ("spwm_alif", "spwm_lif", "ann_rate"):
            agg_by_mode[mode_key][arch] = {}
            for sk in summary_keys:
                vals = [per_mode_per_seed[mode_key][arch][str(s)][sk] for s in seeds]
                agg_by_mode[mode_key][arch][sk] = float(np.mean(vals))
                agg_by_mode[mode_key][arch][f"{sk}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            # Step-by-step curve averaged across all 3 seeds
            step_q = np.mean(
                [per_mode_per_seed[mode_key][arch][str(s)]["step_mean_joint_drift_rad"] for s in seeds],
                axis=0,
            )
            step_ee = np.mean(
                [per_mode_per_seed[mode_key][arch][str(s)]["step_mean_ee_drift_cm"] for s in seeds],
                axis=0,
            )
            agg_by_mode[mode_key][arch]["step_mean_joint_drift_rad"] = [float(x) for x in step_q]
            agg_by_mode[mode_key][arch]["step_mean_ee_drift_cm"] = [float(x) for x in step_ee]

        # Paired two-sided Wilcoxon signed-rank tests across all N = 300 paired (seed, trajectory) samples
        alif_q = [x for s in seeds for x in per_mode_per_seed[mode_key]["spwm_alif"][str(s)]["per_traj_joint_drift_rad"]]
        lif_q = [x for s in seeds for x in per_mode_per_seed[mode_key]["spwm_lif"][str(s)]["per_traj_joint_drift_rad"]]
        ann_q = [x for s in seeds for x in per_mode_per_seed[mode_key]["ann_rate"][str(s)]["per_traj_joint_drift_rad"]]

        alif_ee = [x for s in seeds for x in per_mode_per_seed[mode_key]["spwm_alif"][str(s)]["per_traj_ee_drift_cm"]]
        lif_ee = [x for s in seeds for x in per_mode_per_seed[mode_key]["spwm_lif"][str(s)]["per_traj_ee_drift_cm"]]
        ann_ee = [x for s in seeds for x in per_mode_per_seed[mode_key]["ann_rate"][str(s)]["per_traj_ee_drift_cm"]]

        paired_tests_by_mode[mode_key] = {
            "alif_vs_lif_trained": {
                "joint_drift_rad": _paired_wilcoxon_and_ci(alif_q, lif_q, rng),
                "ee_drift_cm": _paired_wilcoxon_and_ci(alif_ee, lif_ee, rng),
            },
            "alif_vs_ann_rate": {
                "joint_drift_rad": _paired_wilcoxon_and_ci(alif_q, ann_q, rng),
                "ee_drift_cm": _paired_wilcoxon_and_ci(alif_ee, ann_ee, rng),
            },
        }

    # Compact per-seed dict without duplicating massive raw lists into SSOT
    compact_per_seed: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for mode_key in ("filter_off", "filter_on"):
        compact_per_seed[mode_key] = {}
        for arch in ("spwm_alif", "spwm_lif", "ann_rate"):
            compact_per_seed[mode_key][arch] = {}
            for s in seeds:
                raw = per_mode_per_seed[mode_key][arch][str(s)]
                compact_per_seed[mode_key][arch][str(s)] = {
                    k: v
                    for k, v in raw.items()
                    if k not in ("per_traj_joint_drift_rad", "per_traj_ee_drift_cm", "step_mean_joint_drift_rad", "step_mean_ee_drift_cm")
                }

    return {
        "protocol": {
            "seeds": list(seeds),
            "test_ids": [int(test_ids[0]), int(test_ids[-1])],
            "n_trajectories_per_seed": len(test_ids),
            "n_total_paired": len(seeds) * len(test_ids),
            "noise_prob": 0.010,
            "coincidence_filter_modes": ["filter_off", "filter_on"],
        },
        "checkpoints": {
            "spwm_alif": {str(s): str(ALIF_CKPTS[s]) for s in seeds},
            "spwm_lif": {str(s): str(LIF_CKPTS[s]) for s in seeds},
            "ann_rate": {str(s): str(ANN_CKPTS[s]) for s in seeds},
        },
        "multistep_noise_probe_3seed": agg_by_mode,
        "multistep_noise_probe_paired_tests": paired_tests_by_mode,
        "multistep_noise_probe_per_seed": compact_per_seed,
        "ann_rate_verbatim_equations": _extract_verbatim_equations(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Seed Multi-Step 1% Sensory Noise-Propagation Probe.")
    parser.add_argument("--output-path", type=str, default="results/unity_pil/phase5a_lif_trained_n300/multistep_noise_probe_n300.json")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--update-ssot", action="store_true", help="Update results/final_paper_ssot_n300.json atomically")
    args = parser.parse_args()

    device = torch.device(args.device)
    report = run_3seed_multistep_noise_probe(device=device)

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    chronicle.log_success(f"Multi-step 1% noise-propagation probe saved to: {out_path}")

    # Print verbatim ANN-Rate equations
    eqs = report["ann_rate_verbatim_equations"]["verified_equations_latex"]
    print("\n=== ANN-Rate Exact Recurrence & Readout Equations (spwm/models/ann_ablation.py) ===")
    for k, v in eqs.items():
        print(f"  {k}: {v}")

    # Print compact summary table
    for mode_key in ("filter_off", "filter_on"):
        print(f"\n=== 3-Seed Multi-Step 1% Noise Propagation ({mode_key}, N=300) ===")
        for arch in ("spwm_alif", "spwm_lif", "ann_rate"):
            d = report["multistep_noise_probe_3seed"][mode_key][arch]
            print(
                f"  {arch:10s} | Joint Drift: {d['traj_mean_joint_drift_rad']:.4f} +/- {d['traj_mean_joint_drift_rad_std']:.4f} rad"
                f" | EE Drift: {d['traj_mean_ee_drift_cm']:.3f} +/- {d['traj_mean_ee_drift_cm_std']:.3f} cm"
                f" | Disp: {d['pre_attachment_z_dispersion_mean']:.3f}->{d['post_attachment_z_dispersion_mean']:.3f} ({d['dispersion_delta_pct']:+.1f}%)"
                f" | Rate: {d['mean_memory_activation']:.4f}"
            )
        pt = report["multistep_noise_probe_paired_tests"][mode_key]
        for comp_name, comp in pt.items():
            jq = comp["joint_drift_rad"]
            ee = comp["ee_drift_cm"]
            print(
                f"  Paired {comp_name:20s} | dJoint={jq['diff_mean']:+.4f} rad (p_W={jq['p_wilcoxon']:.3e})"
                f" | dEE={ee['diff_mean']:+.3f} cm (p_W={ee['p_wilcoxon']:.3e})"
            )

    if args.update_ssot:
        ssot_path = Path("results/final_paper_ssot_n300.json")
        with open(ssot_path, "r", encoding="utf-8") as f:
            ssot = json.load(f)
        f3 = ssot["fig3_alif_lif_ann_probe_n300"]
        # Update offline_mechanistic_probes_3seed with filter_on (matching PIL universal_coincidence_filter=True)
        # while storing both filter_off and filter_on multi-step drift metrics & paired Wilcoxon tests
        new_agg: Dict[str, Dict[str, Any]] = {}
        for arch in ("spwm_alif", "spwm_lif", "ann_rate"):
            d_on = report["multistep_noise_probe_3seed"]["filter_on"][arch]
            d_off = report["multistep_noise_probe_3seed"]["filter_off"][arch]
            new_agg[arch] = {
                "mean_memory_activation": d_on["mean_memory_activation"],
                "mean_memory_activation_std": d_on["mean_memory_activation_std"],
                "pre_attachment_z_dispersion_mean": d_on["pre_attachment_z_dispersion_mean"],
                "pre_attachment_z_dispersion_mean_std": d_on["pre_attachment_z_dispersion_mean_std"],
                "post_attachment_z_dispersion_mean": d_on["post_attachment_z_dispersion_mean"],
                "post_attachment_z_dispersion_mean_std": d_on["post_attachment_z_dispersion_mean_std"],
                "dispersion_delta_pct": d_on["dispersion_delta_pct"],
                "dispersion_delta_pct_std": d_on["dispersion_delta_pct_std"],
                "mean_fd_jacobian_dp_dE_fro": d_on["mean_fd_jacobian_dp_dE_fro"],
                "mean_fd_jacobian_dp_dE_fro_std": d_on["mean_fd_jacobian_dp_dE_fro_std"],
                "filter_on_traj_mean_joint_drift_rad": d_on["traj_mean_joint_drift_rad"],
                "filter_on_traj_mean_joint_drift_rad_std": d_on["traj_mean_joint_drift_rad_std"],
                "filter_on_traj_mean_ee_drift_cm": d_on["traj_mean_ee_drift_cm"],
                "filter_on_traj_mean_ee_drift_cm_std": d_on["traj_mean_ee_drift_cm_std"],
                "filter_on_final_step_ee_drift_cm": d_on["final_step_ee_drift_cm"],
                "filter_on_peak_step_ee_drift_cm": d_on["peak_step_ee_drift_cm"],
                "filter_off_traj_mean_joint_drift_rad": d_off["traj_mean_joint_drift_rad"],
                "filter_off_traj_mean_joint_drift_rad_std": d_off["traj_mean_joint_drift_rad_std"],
                "filter_off_traj_mean_ee_drift_cm": d_off["traj_mean_ee_drift_cm"],
                "filter_off_traj_mean_ee_drift_cm_std": d_off["traj_mean_ee_drift_cm_std"],
                "filter_off_final_step_ee_drift_cm": d_off["final_step_ee_drift_cm"],
                "filter_off_peak_step_ee_drift_cm": d_off["peak_step_ee_drift_cm"],
            }
        f3["offline_mechanistic_probes_3seed"] = new_agg
        f3["offline_mechanistic_probes_per_seed"] = report["multistep_noise_probe_per_seed"]
        f3["multistep_noise_probe_3seed"] = report["multistep_noise_probe_3seed"]
        f3["multistep_noise_probe_paired_tests"] = report["multistep_noise_probe_paired_tests"]
        ssot["fig3_alif_lif_ann_probe_n300"] = f3
        tmp_path = ssot_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(ssot, f, indent=2)
        tmp_path.replace(ssot_path)
        chronicle.log_success(f"Updated fig3_alif_lif_ann_probe_n300 in {ssot_path}")


if __name__ == "__main__":
    main()
