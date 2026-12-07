#!/usr/bin/env python3
"""
Task B.1 (Phase 5A — Option C): Genuine Trained-From-Scratch 3-Seed SPWM-LIF (gamma = 0.0).

Exact pipeline parity with SPWM ALIF (gamma = 0.18):
  1. Phase 0 Representation (configs/train_representation_lif.yaml, gamma = 0.0, 160 ep max)
  2. Phase 1 Nominal M1     (configs/train_m1_lif.yaml, gamma = 0.0, frozen Phase 0)
  3. Uniform CW -> SA       (ContactStabilizationConfig.uniform(), 50 CW + 30 SA ep, pure Stage-2 SA EMA)

Asserts:
  - Every LIF neuron cell has gamma == 0.0.
  - max_phase0_diff == 0.0 between Phase 0, Phase 1, and Stage-2 SA checkpoints.

Resume-safe: skips any completed stage whose checkpoint already exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List

import chronicle
import torch

from spwm.contracts.config import ExperimentConfig
from spwm.data.datasets import EventWorldDataset
from spwm.models.kinematics import DifferentiableForwardKinematics
from spwm.models.world_model import SPWM
from spwm.training.contact_stabilization import (
    ContactStabilizationConfig,
    compute_stabilization_selection_score,
    pack_trajectory_dataset,
    run_contact_stabilization,
)
from spwm.utils.reproducibility import set_seed

SEEDS = (42, 101, 2024)
PHASE0_PREFIXES = ("encoder.", "dynamics.", "physical_decoder.")


def _load_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt


def _max_phase0_diff(ckpt_a: Path, ckpt_b: Path) -> float:
    sa = _load_state_dict(ckpt_a)
    sb = _load_state_dict(ckpt_b)
    max_diff = 0.0
    for k in sa:
        if k.startswith(PHASE0_PREFIXES):
            diff = float((sa[k].float() - sb[k].float()).abs().max().item())
            if diff > max_diff:
                max_diff = diff
    return max_diff


def _assert_gamma_zero(model: SPWM) -> None:
    cells = model.dynamics.memory.cells
    assert len(cells) > 0, "Expected spiking memory cells in SPWM."
    for idx, cell in enumerate(cells):
        g = float(cell.gamma)
        assert g == 0.0, f"Cell {idx} has gamma={g} != 0.0!"


def main() -> None:
    parser = argparse.ArgumentParser(description="Task B.1: Train 3-seed SPWM-LIF (gamma=0.0) from scratch.")
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--ckpt-root", type=str, default="results/cw_sa_uniform")
    args = parser.parse_args()

    ckpt_root = Path(args.ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    rep_cfg_path = Path("configs/train_representation_lif.yaml")
    m1_cfg_path = Path("configs/train_m1_lif.yaml")
    m1_cfg = ExperimentConfig.load(m1_cfg_path)
    assert float(m1_cfg.neuron.gamma) == 0.0, f"Expected gamma=0.0 in {m1_cfg_path}"
    assert int(m1_cfg.training.target_end_phase) == 1, (
        f"Expected target_end_phase=1 in {m1_cfg_path}, got {m1_cfg.training.target_end_phase}"
    )

    train_dev = torch.device(args.device)
    dataset_dir = Path("sim/ExportedTrajectories")
    stab_cfg = ContactStabilizationConfig.uniform()

    # Lazy-load packed datasets only if at least one seed needs CW->SA
    train_data = None
    val_data = None

    prov_path = ckpt_root / "spwm_lif_trained_provenance.json"
    existing_seeds: Dict[str, Any] = {}
    if prov_path.is_file():
        with open(prov_path, "r", encoding="utf-8") as f:
            existing_prov = json.load(f)
        if isinstance(existing_prov, dict) and isinstance(existing_prov.get("seeds"), dict):
            existing_seeds = dict(existing_prov["seeds"])

    provenance: Dict[str, Any] = {
        "architecture": "SPWM-LIF (gamma=0.0, trained from scratch)",
        "rep_config": str(rep_cfg_path),
        "m1_config": str(m1_cfg_path),
        "device": str(train_dev),
        "seeds": existing_seeds,
    }

    t0_all = time.perf_counter()

    for seed in args.seeds:
        seed_dir = ckpt_root / f"spwm_lif_trained_seed{seed}"
        phase0_dir = seed_dir / "phase0_rep"
        phase1_dir = seed_dir / "phase1_m1"
        seed_dir.mkdir(parents=True, exist_ok=True)

        rep_model_pt = phase0_dir / "model.pt"
        p1_handoff_pt = seed_dir / "checkpoint_phase_1.pt"
        sa_ckpt_pt = seed_dir / "checkpoint_phase_4.pt"

        # ------------------------------------------------------------------
        # Stage 1: Phase 0 Representation (gamma = 0.0)
        # ------------------------------------------------------------------
        if not rep_model_pt.is_file():
            chronicle.log_info(f"=== [SPWM-LIF Seed {seed}] Phase 0 Representation (gamma=0.0) ===")
            cmd = [
                sys.executable,
                "experiments/training/train.py",
                "--config",
                str(rep_cfg_path),
                "--mode",
                "train_representation",
                "--seed",
                str(seed),
                "--device",
                str(train_dev),
                "--output-dir",
                str(phase0_dir),
            ]
            res = subprocess.run(cmd, check=False)
            if res.returncode != 0 or not rep_model_pt.is_file():
                raise RuntimeError(f"Phase 0 LIF training failed for seed {seed} (rc={res.returncode})")
        else:
            chronicle.log_info(f"[SKIP] Phase 0 exists: {rep_model_pt}")

        rep_ckpt = torch.load(rep_model_pt, map_location="cpu", weights_only=False)
        rep_epoch = rep_ckpt.get("epoch")
        rep_best_epoch = rep_ckpt.get("best_epoch")

        # ------------------------------------------------------------------
        # Stage 2: Phase 1 Nominal M1 (gamma = 0.0, frozen Phase 0)
        # Terminates cleanly via explicit `target_end_phase: 1` in configs/train_m1_lif.yaml
        # strictly after the Phase 1 -> Phase 2 curriculum transition saves checkpoint_phase_1.pt.
        # ------------------------------------------------------------------
        p1_src = phase1_dir / "checkpoint_phase_1.pt"
        if not p1_handoff_pt.is_file():
            needs_p1_train = True
            if p1_src.is_file():
                existing_p1 = torch.load(p1_src, map_location="cpu", weights_only=False)
                cstate = existing_p1.get("curriculum_state") if isinstance(existing_p1, dict) else None
                if isinstance(cstate, dict) and int(cstate.get("current_curriculum_phase", 1)) >= 2:
                    needs_p1_train = False
                    chronicle.log_info(
                        f"[SKIP] Converged Phase 1 transition checkpoint already exists: {p1_src} "
                        f"(epoch={existing_p1.get('epoch')}, curriculum_phase={cstate.get('current_curriculum_phase')})"
                    )
                else:
                    chronicle.log_info(
                        f"[SPWM-LIF Seed {seed}] Existing {p1_src.name} is an interim Phase-1 snapshot "
                        f"(epoch={existing_p1.get('epoch')}, curriculum_state={cstate}); "
                        "resuming train_m1 until natural Phase 1 -> Phase 2 transition."
                    )

            if needs_p1_train:
                chronicle.log_info(f"=== [SPWM-LIF Seed {seed}] Phase 1 Nominal M1 (gamma=0.0, target_end_phase=1) ===")
                cmd = [
                    sys.executable,
                    "experiments/training/train.py",
                    "--config",
                    str(m1_cfg_path),
                    "--mode",
                    "train_m1",
                    "--seed",
                    str(seed),
                    "--device",
                    str(train_dev),
                    "--representation-checkpoint",
                    str(rep_model_pt),
                    "--output-dir",
                    str(phase1_dir),
                ]
                res = subprocess.run(cmd, check=False)
                if res.returncode != 0 or not p1_src.is_file():
                    raise RuntimeError(f"Phase 1 LIF training failed for seed {seed} (rc={res.returncode})")

            final_p1 = torch.load(p1_src, map_location="cpu", weights_only=False)
            final_cstate = final_p1["curriculum_state"]
            assert int(final_cstate["current_curriculum_phase"]) >= 2, (
                f"Expected converged Phase 1 -> Phase 2 transition in {p1_src}, got {final_cstate}"
            )
            shutil.copy2(p1_src, p1_handoff_pt)
        else:
            chronicle.log_info(f"[SKIP] Phase 1 handoff exists: {p1_handoff_pt}")

        p0_to_p1_diff = _max_phase0_diff(rep_model_pt, p1_handoff_pt)
        assert p0_to_p1_diff == 0.0, f"Phase 0 weights drifted in Phase 1 for seed {seed}: {p0_to_p1_diff}"
        p1_ckpt = torch.load(p1_handoff_pt, map_location="cpu", weights_only=False)
        p1_epoch = p1_ckpt.get("epoch")
        p1_best_epoch = p1_ckpt.get("best_epoch")

        # ------------------------------------------------------------------
        # Stage 3: Uniform CW -> SA (50 CW + 30 SA, pure Stage-2 SA EMA)
        # ------------------------------------------------------------------
        cw_val_score = None
        sa_val_score = None
        if not sa_ckpt_pt.is_file():
            if train_data is None or val_data is None:
                chronicle.log_info("Packing Train [0, 3199] and Val [3200, 3399] for Uniform CW->SA...")
                train_ds = EventWorldDataset(list(range(0, 3200)), dataset_dir=dataset_dir, cache_data=True, strict_dataset=True)
                val_ds = EventWorldDataset(list(range(3200, 3400)), dataset_dir=dataset_dir, cache_data=True, strict_dataset=True)
                fk_cpu = DifferentiableForwardKinematics()
                train_data = pack_trajectory_dataset(train_ds, fk=fk_cpu)
                val_data = pack_trajectory_dataset(val_ds, fk=fk_cpu)

            set_seed(seed)
            model = SPWM.from_config(m1_cfg).to(train_dev)
            _assert_gamma_zero(model)
            chronicle.log_info(f"=== [SPWM-LIF Seed {seed}] Uniform CW->SA (50+30 ep) on {train_dev} ===")
            res_stab = run_contact_stabilization(
                model=model,
                cfg=m1_cfg,
                train_data=train_data,
                val_data=val_data,
                device=train_dev,
                stab_cfg=stab_cfg,
                phase1_ckpt_path=p1_handoff_pt,
                output_dir=seed_dir,
                seed=seed,
                verbose=True,
            )
            cw_val_score = compute_stabilization_selection_score(res_stab["c6b"]["best_ckpt"]["offline_val"], uniform_general=True)
            sa_val_score = compute_stabilization_selection_score(res_stab["f4b"]["best_ckpt"]["offline_val"], uniform_general=True)
        else:
            chronicle.log_info(f"[SKIP] Stage-2 SA exists: {sa_ckpt_pt}")

        p0_to_sa_diff = _max_phase0_diff(rep_model_pt, sa_ckpt_pt)
        assert p0_to_sa_diff == 0.0, f"Phase 0 weights drifted in Stage-2 SA for seed {seed}: {p0_to_sa_diff}"

        sa_ckpt = torch.load(sa_ckpt_pt, map_location="cpu", weights_only=False)
        provenance["seeds"][str(seed)] = {
            "phase0_checkpoint": str(rep_model_pt),
            "phase0_epoch": rep_epoch,
            "phase0_best_epoch": rep_best_epoch,
            "phase1_checkpoint": str(p1_handoff_pt),
            "phase1_epoch": p1_epoch,
            "phase1_best_epoch": p1_best_epoch,
            "stage2_sa_checkpoint": str(sa_ckpt_pt),
            "stage2_sa_epoch": sa_ckpt.get("epoch"),
            "cw_val_score": cw_val_score,
            "sa_val_score": sa_val_score,
            "max_phase0_diff_p1": p0_to_p1_diff,
            "max_phase0_diff_sa": p0_to_sa_diff,
            "gamma_locked": 0.0,
        }

    provenance["total_elapsed_s"] = float(time.perf_counter() - t0_all)
    prov_path = ckpt_root / "spwm_lif_trained_provenance.json"
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    chronicle.log_success(f"Task B.1 complete! Provenance saved to {prov_path}")


if __name__ == "__main__":
    main()
