#!/usr/bin/env python3
"""
Phase 3B: Complete Unified Tables II, III, IV, and V on Locked Phase 3A Checkpoints,
Guardrail 2 Deterministic Seeding, and Test [3600, 3699] (N=300/condition; N=400 for Table II).

Resume-safe: skips any per-seed episode JSON already saved under out_dir.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chronicle
import numpy as np
from scipy.stats import binomtest, wilcoxon
import torch
from torch.utils.data import DataLoader

from experiments.eval.benchmark_mppi_control import (
    _BaselineModelWrapper,
    _DeepGRUDecoderAdapter,
    _DeepGRUPredictorAdapter,
    load_trajectory_metadata,
    run_episode,
)
from scripts.eval.eval_table1_ssot import _aggregate_multiseed_rollout, evaluate_model_rollout
from spwm.contracts.config import ExperimentConfig, MPPIConfig
from spwm.data.datasets import EventWorldDataset
from spwm.data.unity_env import UnityClosedLoopEnv
from spwm.evaluation.mppi import LatentMPPIController
from spwm.models.ann_ablation import ANNWorldModel
from spwm.models.baselines import ContinuousConvLSTM, ContinuousRSSM, DeepGRUPredictor
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.rollout import get_speckle_stats, reset_speckle_stats, set_speckle_filter_enabled
from spwm.models.world_model import SPWM


SEEDS = (42, 101, 2024)

CKPTS = {
    "spwm_p1": {
        42: Path("results/cw_sa_uniform/provenance/spwm_seed42_phase1_handoff.pt"),
        101: Path("results/cw_sa_uniform/provenance/spwm_seed101_phase1_handoff.pt"),
        2024: Path("results/cw_sa_uniform/provenance/spwm_seed2024_phase1_handoff.pt"),
    },
    "spwm_cw": {
        42: Path("results/v0.16.2_parity/spwm_seed42/checkpoint_phase_3.pt"),
        101: Path("results/v0.16.2_parity/spwm_seed101/checkpoint_phase_3.pt"),
        2024: Path("results/v0.16.2_parity/spwm_seed2024/checkpoint_phase_3.pt"),
    },
    "spwm_sa": {
        42: Path("results/v0.16.2_parity/spwm_seed42/checkpoint_phase_4.pt"),
        101: Path("results/v0.16.2_parity/spwm_seed101/checkpoint_phase_4.pt"),
        2024: Path("results/v0.16.2_parity/spwm_seed2024/checkpoint_phase_4.pt"),
    },
    "ann_rate_sa": {
        42: Path("results/v0.16.2_parity/ann_rate_seed42/checkpoint_phase_4.pt"),
        101: Path("results/v0.16.2_parity/ann_rate_seed101/checkpoint_phase_4.pt"),
        2024: Path("results/v0.16.2_parity/ann_rate_seed2024/checkpoint_phase_4.pt"),
    },
    "deep_gru": {
        42: Path("results/baselines/seed_42/deep_gru/model.pt"),
        101: Path("results/baselines/seed_101/deep_gru/model.pt"),
        2024: Path("results/baselines/seed_2024/deep_gru/model.pt"),
    },
    "rssm": {
        42: Path("results/baselines/seed_42/continuous_rssm/model_pre_dagger_60ep.pt"),
        101: Path("results/baselines/seed_101/continuous_rssm/model_pre_dagger_60ep.pt"),
        2024: Path("results/baselines/seed_2024/continuous_rssm/model_pre_dagger_60ep.pt"),
    },
    "convlstm": {
        42: Path("results/baselines/seed_42/continuous_convlstm/model.pt"),
    },
}

PHASE3A_DIR = Path("results/unity_pil/phase3a_nominal_n300")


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
        "n11": n11, "n10": n10, "n01": n01, "n00": n00,
        "p_mcnemar": p_val,
    }


def _paired_wilcoxon_boot(a_vals: np.ndarray, b_vals: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> Dict[str, Any]:
    diff = a_vals - b_vals
    p_val = 1.0 if int(np.sum(np.abs(diff) > 1e-12)) == 0 else float(wilcoxon(a_vals, b_vals, alternative="two-sided", zero_method="wilcox").pvalue)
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
    return {
        "mcnemar": _exact_mcnemar(a_succ, b_succ),
        "min_err_cm": _paired_wilcoxon_boot(a_min, b_min, rng),
        "term_err_cm": _paired_wilcoxon_boot(a_term, b_term, rng),
    }


def _summarize_eps(eps: List[Dict[str, Any]]) -> Dict[str, float]:
    return {
        "success_pct": float(np.mean([100.0 if e["grasp_success"] else 0.0 for e in eps])),
        "latch_pct": float(np.mean([100.0 if e["payload_attached"] else 0.0 for e in eps])),
        "min_err_cm": float(np.mean([float(e["min_placement_error_cm"]) for e in eps])),
        "term_err_cm": float(np.mean([float(e["terminal_placement_error_cm"]) for e in eps])),
        "rot_rad": float(np.mean([float(e["final_rot_error_rad"]) for e in eps])),
        "ddq": float(np.mean([float(e["mean_joint_accel_rad_s2"]) for e in eps])),
        "flips": float(np.mean([float(e["direction_flips"]) for e in eps])),
    }


def _agg_3seed(seed_eps: Dict[int, List[Dict[str, Any]]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    per_seed = [_summarize_eps(seed_eps[s]) for s in SEEDS]
    pooled: List[Dict[str, Any]] = []
    for s in SEEDS:
        pooled.extend(seed_eps[s])
    return {
        "per_seed_succ_pct": [x["success_pct"] for x in per_seed],
        "mean_succ_pct": float(np.mean([x["success_pct"] for x in per_seed])),
        "std_succ_pct": float(np.std([x["success_pct"] for x in per_seed], ddof=1)),
        "mean_latch_pct": float(np.mean([x["latch_pct"] for x in per_seed])),
        "mean_min_err_cm": float(np.mean([x["min_err_cm"] for x in per_seed])),
        "mean_term_err_cm": float(np.mean([x["term_err_cm"] for x in per_seed])),
        "mean_rot_rad": float(np.mean([x["rot_rad"] for x in per_seed])),
        "mean_ddq": float(np.mean([x["ddq"] for x in per_seed])),
        "mean_flips": float(np.mean([x["flips"] for x in per_seed])),
    }, pooled


def _load_pil_model(
    arch_key: str,
    ckpt_path: Path,
    cfg: ExperimentConfig,
    fk: DifferentiableForwardKinematics,
    device: torch.device,
    mppi_cfg: Optional[MPPIConfig] = None,
) -> Tuple[Any, LatentMPPIController]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    use_mppi = mppi_cfg if mppi_cfg is not None else cfg.mppi

    if arch_key in ("spwm_p1", "spwm_cw", "spwm_sa"):
        m = SPWM.from_config(cfg).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        return m, LatentMPPIController(m.m1, m.physical_decoder, use_mppi, fk, device=device)
    if arch_key == "ann_rate_sa":
        raw = ANNWorldModel.from_config(cfg).to(device)
        raw.load_state_dict(sd, strict=True)
        raw.eval()
        w = _BaselineModelWrapper(raw, "ann_rate", raw.m1, raw.physical_decoder)
        return w, LatentMPPIController(raw.m1, raw.physical_decoder, use_mppi, fk, device=device)
    if arch_key == "deep_gru":
        raw = DeepGRUPredictor(
            in_channels=cfg.model.in_channels,
            height=cfg.environment.height,
            width=cfg.environment.width,
            encoder_dim=cfg.model.encoder_dim,
            hidden_dim=164,
            action_dim=cfg.environment.action_dim,
            joint_count=cfg.environment.joint_count,
        ).to(device)
        raw.load_state_dict(sd, strict=True)
        raw.eval()
        mp, md = _DeepGRUPredictorAdapter(raw).to(device), _DeepGRUDecoderAdapter(raw).to(device)
        w = _BaselineModelWrapper(raw, "deep_gru", mp, md)
        return w, LatentMPPIController(mp, md, use_mppi, fk, device=device)
    raise ValueError(f"Unsupported arch_key: {arch_key}")


def _run_or_load_episodes(
    save_path: Path,
    model: Any,
    ctrl: LatentMPPIController,
    fk: DifferentiableForwardKinematics,
    test_ds: EventWorldDataset,
    test_meta: Dict[int, Tuple[float, str]],
    unity_env: UnityClosedLoopEnv,
    device: torch.device,
    seed: int,
    mode: str,
    use_lookahead: bool = True,
    friction_scale: float = 1.0,
    payload_mass_override: Optional[float] = None,
    event_noise_prob: float = 0.0,
    filter_enabled: bool = True,
    meta_tag: Dict[str, Any] = {},
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    if save_path.is_file():
        doc = json.load(open(save_path, "r", encoding="utf-8"))
        return doc["episodes"], doc.get("filter_stats", {"total_frames": 0, "triggered_frames": 0, "activation_rate_pct": 0.0})

    set_speckle_filter_enabled(filter_enabled)
    reset_speckle_stats()
    eps: List[Dict[str, Any]] = []
    for idx in range(len(test_ds)):
        item = test_ds[idx]
        tid = int(item["trajectory_id"])
        mass, shape = test_meta[tid]
        eff_mass = float(payload_mass_override) if payload_mass_override is not None else mass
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
            use_handover=(mode != "open_loop"),
            use_lookahead=use_lookahead,
            physics_in_loop=False,
            physics_damping_scale=friction_scale,
            baseline_handover_mode=mode,
            gate_w_max=0.10,
            gate_trust_radius_rad=0.15,
            payload_mass_override=payload_mass_override,
            event_noise_prob=event_noise_prob,
            event_noise_seed=seed,
            episode_seed=ep_seed,
            unity_env=unity_env,
        )
        eps.append(asdict(ep))

    fstats = get_speckle_stats()
    set_speckle_filter_enabled(True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump({**meta_tag, "seed": seed, "filter_enabled": filter_enabled, "filter_stats": fstats, "episodes": eps}, f, indent=2)
    return eps, fstats


def compute_table2_open_loop(cfg: ExperimentConfig, dataset_dir: Path, device: torch.device, out_dir: Path) -> Dict[str, Any]:
    """Task 4: Open-Loop Rollout MSE on Test [3600, 4000) (N=400, t_start=4)."""
    t2_path = out_dir / "table2_open_loop_n400.json"
    if t2_path.is_file():
        chronicle.log_info(f"Reusing existing Table II open-loop JSON: {t2_path}")
        return json.load(open(t2_path, "r", encoding="utf-8"))

    chronicle.log_info("=== Task 4: Computing Table II Open-Loop Rollout MSE on Test [3600, 4000) (N=400) ===")
    test400_ds = EventWorldDataset(list(range(3600, 4000)), dataset_dir=dataset_dir, cache_data=True)
    loader = DataLoader(test400_ds, batch_size=32, shuffle=False, num_workers=0)
    horizons = [1, 10, 50, 100]
    set_speckle_filter_enabled(True)

    results: Dict[str, Any] = {}
    specs = [
        ("SPWM", "spwm_sa", SEEDS),
        ("ANN-Rate", "ann_rate_sa", SEEDS),
        ("Continuous RSSM", "rssm", SEEDS),
        ("Deep GRU", "deep_gru", SEEDS),
        ("Continuous ConvLSTM", "convlstm", (42,)),
    ]
    for label, key, seeds in specs:
        seed_res: Dict[int, Dict[str, Any]] = {}
        for s in seeds:
            ckpt = torch.load(CKPTS[key][s], map_location=device, weights_only=False)
            sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            if key == "spwm_sa":
                m: torch.nn.Module = SPWM.from_config(cfg).to(device)
            elif key == "ann_rate_sa":
                m = ANNWorldModel.from_config(cfg).to(device)
            elif key == "rssm":
                m = ContinuousRSSM(
                    in_channels=cfg.model.in_channels, height=cfg.environment.height, width=cfg.environment.width,
                    encoder_dim=cfg.model.encoder_dim, deterministic_dim=256, stochastic_dim=32,
                    action_dim=cfg.environment.action_dim, joint_count=cfg.environment.joint_count,
                ).to(device)
            elif key == "deep_gru":
                m = DeepGRUPredictor(
                    in_channels=cfg.model.in_channels, height=cfg.environment.height, width=cfg.environment.width,
                    encoder_dim=cfg.model.encoder_dim, hidden_dim=164,
                    action_dim=cfg.environment.action_dim, joint_count=cfg.environment.joint_count,
                ).to(device)
            elif key == "convlstm":
                m = ContinuousConvLSTM(
                    in_channels=cfg.model.in_channels, height=cfg.environment.height, width=cfg.environment.width,
                    hidden_channels=56, action_dim=cfg.environment.action_dim, joint_count=cfg.environment.joint_count,
                ).to(device)
            else:
                raise ValueError(key)
            m.load_state_dict(sd, strict=True)
            m.eval()
            ev = evaluate_model_rollout(m, loader, device=device, horizons=horizons, t_start=4, max_h=100)
            ev["parameter_count"] = int(sum(p.numel() for p in m.parameters()))
            if key in ("spwm_sa", "ann_rate_sa"):
                inactive = sum(p.numel() for n, p in m.named_parameters() if n.endswith("W_vel.weight"))
                ev["active_inference_params"] = int(ev["parameter_count"] - inactive)
            seed_res[s] = ev
        agg = _aggregate_multiseed_rollout(seed_res, horizons)
        results[label] = agg
        chronicle.log_info(
            f"  [Table II] {label:20s} | H1={agg['position_mse_per_horizon']['1']:.5f} | "
            f"H10={agg['position_mse_per_horizon']['10']:.5f} | H100={agg['position_mse_per_horizon']['100']:.5f} | "
            f"VelH100={agg['velocity_mse_per_horizon']['100']:.5f} | L2={agg['overall_l2_mean']:.4f}±{agg['overall_l2_seed_std']:.4f}"
        )

    with open(t2_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3B: Unified Tables II, III, IV, V on Test [3600, 3699]")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--unity-port", type=int, default=5555)
    parser.add_argument("--out-dir", type=str, default="results/unity_pil/phase3b_tables_2_3_4_5")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path("sim/ExportedTrajectories")
    cfg = ExperimentConfig.load("configs/train_m1.yaml")
    fk = DifferentiableForwardKinematics().to(device)

    # Task 4: Table II Open-Loop Rollout MSE (Offline PyTorch, fast)
    table2 = compute_table2_open_loop(cfg, dataset_dir, device, out_dir)

    test_ids = list(range(3600, 3700))
    test_ds = EventWorldDataset(test_ids, dataset_dir=dataset_dir, cache_data=True)
    test_meta = {tid: load_trajectory_metadata(dataset_dir, tid) for tid in test_ids}

    unsmooth_mppi = replace(cfg.mppi, max_action_delta=None, w_joint_accel=0.0, w_jerk=0.0, w_joint_limit=0.0)

    table3_eps: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    table4_eps: Dict[str, Dict[str, Dict[int, List[Dict[str, Any]]]]] = {}
    table4_fstats: Dict[str, Dict[str, Dict[int, Dict[str, float]]]] = {}
    table5_off_eps: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}

    with UnityClosedLoopEnv(port=args.unity_port, launch_unity=(args.unity_port == 0), use_compute_shader=True) as unity_env:
        unity_env.reset(3600, warmup_steps=35, return_warmup_events=False)

        # ------------------------------------------------------------------
        # Task 3: Table III — 6-Stage SPWM Ablation (Test [3600, 3699], N=300)
        # ------------------------------------------------------------------
        chronicle.log_info("=== Task 3: Table III 6-Stage SPWM Ablation (Test [3600, 3699], N=300) ===")
        ablation_stages = [
            ("stage1_phase1", "spwm_p1", unsmooth_mppi, False, "open_loop"),
            ("stage2_smooth", "spwm_p1", cfg.mppi, False, "open_loop"),
            ("stage3_uniform_cw", "spwm_cw", cfg.mppi, False, "open_loop"),
            ("stage4_uniform_sa", "spwm_sa", cfg.mppi, False, "open_loop"),
        ]
        for st_name, ck_key, m_cfg, use_la, mode in ablation_stages:
            table3_eps[st_name] = {}
            for s in SEEDS:
                save_p = out_dir / "table3_ablation" / f"{st_name}_seed{s}.json"
                if save_p.is_file():
                    eps, _ = _run_or_load_episodes(save_p, None, None, fk, test_ds, test_meta, unity_env, device, s, mode)  # type: ignore[arg-type]
                else:
                    m, ctrl = _load_pil_model(ck_key, CKPTS[ck_key][s], cfg, fk, device, mppi_cfg=m_cfg)
                    eps, _ = _run_or_load_episodes(
                        save_p, m, ctrl, fk, test_ds, test_meta, unity_env, device, s, mode,
                        use_lookahead=use_la, filter_enabled=True,
                        meta_tag={"table": "table3", "stage": st_name, "checkpoint": str(CKPTS[ck_key][s])},
                    )
                table3_eps[st_name][s] = eps
                sm = _summarize_eps(eps)
                chronicle.log_info(
                    f"  [Table III] {st_name:18s} s{s:4d} | Succ={sm['success_pct']:5.1f}% | Latch={sm['latch_pct']:5.1f}% | "
                    f"Min={sm['min_err_cm']:.2f}cm | Term={sm['term_err_cm']:.2f}cm | Rot={sm['rot_rad']:.4f}"
                )

        # Reuse Stage 5 (+Lookahead OL) and Stage 6 (+Trust-Region) directly from Phase 3A
        table3_eps["stage5_lookahead_ol"] = {
            s: json.load(open(PHASE3A_DIR / f"spwm_sa_open_loop_seed{s}.json", "r", encoding="utf-8"))["episodes"]
            for s in SEEDS
        }
        table3_eps["stage6_trust_region"] = {
            s: json.load(open(PHASE3A_DIR / f"spwm_sa_trust_region_seed{s}.json", "r", encoding="utf-8"))["episodes"]
            for s in SEEDS
        }

        # ------------------------------------------------------------------
        # Task 1: Table IV — 5-Regime Zero-Shot OOD Suite (N=300/regime, N=1500)
        # ------------------------------------------------------------------
        chronicle.log_info("=== Task 1: Table IV 5-Regime Zero-Shot OOD Suite (Test [3600, 3699], N=300/regime) ===")
        ood_models = [
            ("spwm_sa_tr", "spwm_sa", "trust_region"),
            ("spwm_sa_ol", "spwm_sa", "open_loop"),
            ("ann_rate_sa_tr", "ann_rate_sa", "trust_region"),
            ("ann_rate_sa_ol", "ann_rate_sa", "open_loop"),
            ("deep_gru_tr", "deep_gru", "trust_region"),
            ("deep_gru_ol", "deep_gru", "open_loop"),
        ]
        ood_regimes = [
            ("noise_1pct", 1.0, None, 0.010),
            ("payload_4_80kg", 1.0, 4.80, 0.0),
            ("drift_0_80x", 0.80, None, 0.0),
            ("drift_1_20x", 1.20, None, 0.0),
        ]

        # Pre-populate Nominal directly from Phase 3A
        for row_key, arch_key, mode in ood_models:
            table4_eps[row_key] = {"nominal": {}}
            table4_fstats[row_key] = {}
            for s in SEEDS:
                table4_eps[row_key]["nominal"][s] = json.load(
                    open(PHASE3A_DIR / f"{arch_key}_{mode}_seed{s}.json", "r", encoding="utf-8")
                )["episodes"]

        # Load each (arch, seed) once and run both modes across all 4 OOD regimes (+ Task 2 Filter-OFF for trust_region)
        for arch_key in ("spwm_sa", "ann_rate_sa", "deep_gru"):
            table5_off_eps[arch_key] = {}
            for s in SEEDS:
                m_loaded: Optional[Tuple[Any, LatentMPPIController]] = None

                def _get_m() -> Tuple[Any, LatentMPPIController]:
                    nonlocal m_loaded
                    if m_loaded is None:
                        m_loaded = _load_pil_model(arch_key, CKPTS[arch_key][s], cfg, fk, device)
                    return m_loaded

                for mode in ("trust_region", "open_loop"):
                    row_key = f"{arch_key}_{'tr' if mode == 'trust_region' else 'ol'}"
                    for r_name, fric, mass_ov, noise_p in ood_regimes:
                        if r_name not in table4_eps[row_key]:
                            table4_eps[row_key][r_name] = {}
                            table4_fstats[row_key][r_name] = {}
                        save_p = out_dir / "table4_ood" / f"{row_key}_{r_name}_seed{s}.json"
                        if save_p.is_file():
                            eps, fstats = _run_or_load_episodes(save_p, None, None, fk, test_ds, test_meta, unity_env, device, s, mode)  # type: ignore[arg-type]
                        else:
                            m, ctrl = _get_m()
                            eps, fstats = _run_or_load_episodes(
                                save_p, m, ctrl, fk, test_ds, test_meta, unity_env, device, s, mode,
                                use_lookahead=True, friction_scale=fric, payload_mass_override=mass_ov,
                                event_noise_prob=noise_p, filter_enabled=True,
                                meta_tag={"table": "table4", "row": row_key, "regime": r_name, "checkpoint": str(CKPTS[arch_key][s])},
                            )
                        table4_eps[row_key][r_name][s] = eps
                        table4_fstats[row_key][r_name][s] = fstats
                        sm = _summarize_eps(eps)
                        chronicle.log_info(
                            f"  [Table IV] {row_key:14s} | {r_name:14s} | s{s:4d} | "
                            f"Succ={sm['success_pct']:5.1f}% | Min={sm['min_err_cm']:.2f}cm | Term={sm['term_err_cm']:.2f}cm | "
                            f"Rot={sm['rot_rad']:.4f} | Filt={fstats['activation_rate_pct']:.2f}%"
                        )

                # Task 2: Table V — Filter OFF under 1.0% Sensory Noise in Primary Mode (trust_region)
                save_t5 = out_dir / "table5_filter_off" / f"{arch_key}_tr_noise_1pct_filter_off_seed{s}.json"
                if save_t5.is_file():
                    eps_off, _ = _run_or_load_episodes(save_t5, None, None, fk, test_ds, test_meta, unity_env, device, s, "trust_region")  # type: ignore[arg-type]
                else:
                    m, ctrl = _get_m()
                    eps_off, _ = _run_or_load_episodes(
                        save_t5, m, ctrl, fk, test_ds, test_meta, unity_env, device, s, "trust_region",
                        use_lookahead=True, friction_scale=1.0, payload_mass_override=None,
                        event_noise_prob=0.010, filter_enabled=False,
                        meta_tag={"table": "table5", "arch": arch_key, "mode": "trust_region", "filter": False},
                    )
                table5_off_eps[arch_key][s] = eps_off
                sm_off = _summarize_eps(eps_off)
                chronicle.log_info(
                    f"  [Table V OFF] {arch_key:12s} | noise_1pct | s{s:4d} | "
                    f"Succ={sm_off['success_pct']:5.1f}% | Min={sm_off['min_err_cm']:.2f}cm | Term={sm_off['term_err_cm']:.2f}cm"
                )

    # ------------------------------------------------------------------
    # Aggregation & Paired Significance Tests
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)

    # Table III summary
    table3_summary = {st: _agg_3seed(se)[0] for st, se in table3_eps.items()}

    # Table IV summary (per-regime N=300 + pooled N=1500)
    all_regimes = ("nominal", "noise_1pct", "payload_4_80kg", "drift_0_80x", "drift_1_20x")
    table4_summary: Dict[str, Any] = {}
    table4_pooled_1500: Dict[str, List[Dict[str, Any]]] = {}
    for row_key, _, _ in ood_models:
        table4_summary[row_key] = {}
        p1500: List[Dict[str, Any]] = []
        for r_name in all_regimes:
            agg_r, p300 = _agg_3seed(table4_eps[row_key][r_name])
            if r_name != "nominal":
                tot_f = sum(table4_fstats[row_key][r_name][s]["total_frames"] for s in SEEDS)
                trig_f = sum(table4_fstats[row_key][r_name][s]["triggered_frames"] for s in SEEDS)
                agg_r["filter_activation_pct"] = float(100.0 * trig_f / max(1, tot_f))
            table4_summary[row_key][r_name] = agg_r
            p1500.extend(p300)
        table4_pooled_1500[row_key] = p1500
        table4_summary[row_key]["pooled_n1500"] = _summarize_eps(p1500)

    table4_paired_n1500 = {
        f"spwm_sa_tr_vs_{other}": _compare_paired(table4_pooled_1500["spwm_sa_tr"], table4_pooled_1500[other], rng)
        for other in ("spwm_sa_ol", "ann_rate_sa_tr", "ann_rate_sa_ol", "deep_gru_tr", "deep_gru_ol")
    }

    # Table V summary (1.0% Noise Filter OFF vs Filter ON, N=300)
    table5_summary: Dict[str, Any] = {}
    pooled_t5_off: Dict[str, List[Dict[str, Any]]] = {}
    pooled_t5_on: Dict[str, List[Dict[str, Any]]] = {}
    for arch_key in ("spwm_sa", "ann_rate_sa", "deep_gru"):
        agg_off, p_off = _agg_3seed(table5_off_eps[arch_key])
        agg_on, p_on = _agg_3seed(table4_eps[f"{arch_key}_tr"]["noise_1pct"])
        pooled_t5_off[arch_key] = p_off
        pooled_t5_on[arch_key] = p_on
        table5_summary[arch_key] = {
            "filter_off": agg_off,
            "filter_on": agg_on,
            "on_vs_off_paired": _compare_paired(p_on, p_off, rng),
        }

    table5_paired_vs_spwm = {
        "off_spwm_vs_ann": _compare_paired(pooled_t5_off["spwm_sa"], pooled_t5_off["ann_rate_sa"], rng),
        "off_spwm_vs_gru": _compare_paired(pooled_t5_off["spwm_sa"], pooled_t5_off["deep_gru"], rng),
        "on_spwm_vs_ann": _compare_paired(pooled_t5_on["spwm_sa"], pooled_t5_on["ann_rate_sa"], rng),
        "on_spwm_vs_gru": _compare_paired(pooled_t5_on["spwm_sa"], pooled_t5_on["deep_gru"], rng),
    }

    full_summary = {
        "elapsed_sec": time.perf_counter() - t0,
        "table2_open_loop_n400": table2,
        "table3_ablation_n300": table3_summary,
        "table4_ood_n1500": table4_summary,
        "table4_paired_n1500": table4_paired_n1500,
        "table5_filter_ablation_n300": table5_summary,
        "table5_paired_vs_spwm": table5_paired_vs_spwm,
    }
    out_summary = out_dir / "phase3b_summary.json"
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    chronicle.log_success(f"Phase 3B complete in {full_summary['elapsed_sec']:.1f}s -> {out_summary}")


if __name__ == "__main__":
    main()
