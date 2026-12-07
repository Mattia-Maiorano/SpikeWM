# SpikeWM: Decoupling Event-Based Perception from Phase-Space MPC

## Overview

**SpikeWM (`v1.0.0`)** is a decoupled spiking world model for closed-loop 3D articulated reaching, latching, and lifting (`6-DoF` robotic arm, dual-camera `32×32` event streams, and rigid payload latching) evaluated inside synchronous **Unity `6000.5.7f1` PhysX 4** closed-loop physics-in-the-loop (`--unity-pil`) simulation.

All published metrics reconcile 1-to-1 against [`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json). `ContactStabilizationConfig.v0_16_2()` promotes self-referenced pre-F4b Jacobian gain preservation (`stream_a_w_floor = 0.4`, `f4b_gain_anchor_ratio = 0.95`, `f4b_w_gain_floor = 8.0`) + $\text{Null}(D_q)$ gauge-invariance regularization (`w_null = 2.0`), with `ClosedLoopBuffer` split hygiene strictly restricted to `Train [0, 3199]` (`ContactStabilizationConfig.uniform()` remains preserved for `v0.16.0` reproducibility).

---

## Installation & Environment Setup

Requires **Python >= 3.11** (see [`pyproject.toml`](pyproject.toml)).

### Standard Editable Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### Pinned Environment Installation (TMLR Reproducibility)

For exact dependency versions verified against the reference environment, install [`requirements-lock.txt`](requirements-lock.txt) before installing the `spwm` package in editable mode without re-resolving dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

---

## Unity Simulator Requirements & Standalone Execution

This repository separates pure-Python verification from Unity `6000.5.7f1` simulation workflows under strict **zero-fallback** contracts:

### 1. Standalone Python (No Unity Installation Required)
The following components execute completely offline in Python using tracked codebase modules, unit fixtures, and logged JSON artifacts:
- **Static AST Anti-Fallback Check:** `python scripts/scan_fallbacks.py spwm/ experiments/ scripts/`
- **Offline Unit & Contract Test Suite:** `pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q` (123 tests covering model contracts, ALIF/LIF dynamics, kinematics, MPPI scoring, data leakage checks, and configuration hygiene).
- **SSOT & Statistical Forensics Aggregation:** Reading and verifying tracked metrics under [`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json) and `results/v0.16.2_parity/test_n100/`.

### 2. Workflows Requiring Unity `6000.5.7f1` (`sim/` & `UNITY_BIN`)
The Unity project source (`sim/Assets/`, `sim/Packages/`, `sim/ProjectSettings/`) is tracked in this repository, whereas compiled editor caches (`sim/Library/`, `~2.8 GB`) and exported trajectory datasets (`sim/ExportedTrajectories/`, `4,000` `.json.gz` episodes, `T = 105` steps) are gitignored and generated locally.

- **Exported Trajectory Dataset Required (`sim/ExportedTrajectories/`):**
  - Training (`train`, `train-m1`, `cw-sa`, `baselines`), open-loop rollout evaluation (`compute_v0162_table2_open_loop.py`), and event-frame rendering in `scripts/figures/build_all_figs.py` require `sim/ExportedTrajectories/`.
  - **Fail-Fast Behavior:** `EventWorldDataset(..., strict_dataset=True)` raises `FileNotFoundError` immediately if `sim/ExportedTrajectories/` or any requested episode is missing; synthetic fallback is explicitly disabled.
- **Live Unity Executable Required (`UNITY_BIN`):**
  - Generating trajectories (`./scripts/run_pipeline.sh sim-data`), closed-loop physics-in-the-loop (`--unity-pil`) benchmarks (`eval-ssot`, `run_stage4_test_eval.sh`), `tests/test_unity_bridge_parity.py`, and supplementary video rendering (`video`, `video-mppi`) connect to **Unity `6000.5.7f1`** in headless batchmode.
  - **Fail-Fast Behavior:** `UnityClosedLoopEnv` ([`spwm/data/unity_env.py`](spwm/data/unity_env.py)) resolves the Unity binary in the following order and raises `FileNotFoundError` / `RuntimeError` if unavailable (zero silent fallback to analytical kinematics):
    1. Explicit argument (`unity_exe=...` / `--unity-bin ...`)
    2. `UNITY_BIN` environment variable
    3. `Unity` executable on `PATH`
    4. OS-conditional default path:
       - macOS: `/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity`
       - Linux: `~/Unity/Hub/Editor/6000.5.7f1/Editor/Unity`
       - Windows: `C:/Program Files/Unity/Hub/Editor/6000.5.7f1/Editor/Unity.exe`

```bash
export UNITY_BIN="/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity"
./scripts/run_pipeline.sh sim-data
```

---

## Repository Structure & Canonical Artifacts

- `configs/` — Canonical Phase 0 (`train_representation.yaml`, `train_representation_lif.yaml`) and Phase 1 (`train_m1.yaml`, `train_m1_lif.yaml`) configurations.
- `spwm/` — Core library (`contracts/`, `models/`, `data/`, `training/`, `evaluation/`, `utils/`) enforcing 4-layer zero-fallback contracts and deterministic seeding (`spwm/utils/reproducibility.py`).
- `experiments/` — Training, Uniform `CW → SA` contact stabilization, closed-loop MPPI control, and three-regime energy profiling runners.
- `scripts/` — Pipeline orchestration (`scripts/run_pipeline.sh`, `scripts/run_baselines.sh`), evaluation (`scripts/eval/`), training (`scripts/train/`), AST anti-fallback scanner (`scripts/scan_fallbacks.py`), and figure builders (`scripts/figures/`).
- `figures/` — Output directory for canonical TMLR publication figures generated locally (gitignored; built via `PYTHONPATH=. python scripts/figures/build_all_figs.py` or `./scripts/run_pipeline.sh figures` from `results/` and `sim/ExportedTrajectories/`):
  - `figures/fig1_architecture.{pdf,png}` (Decoupled SpikeWM architecture & runtime loop)
  - `figures/fig2_event_protocol.{pdf,png}` (Dual event streams & closed-loop gating protocol)
  - `figures/fig3_robustness_pareto.{pdf,png}` (Robustness across regimes & compute Pareto frontier)
  - `figures/fig4_nullspace.{pdf,png}` (Null-space regularization $w_{\mathrm{null}}$ sweep)
- `results/` — Canonical SSOT and raw per-episode logs (note: binary `.pt` checkpoints are gitignored and generated locally during training):
  - [`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json) — **Sole canonical SSOT** covering the active `v0.16.2` 3-seed `Test [3600, 3699]` parity suite (`v0_16_2_parity_test_n300`), `Val [3200, 3249]` benchmarks, and historical tables.
  - `results/v0.16.2_parity/` — Full 3-seed (`42, 101, 2024`) × 4-architecture (`SpikeWM`, `SpikeWM-LIF`, `SpikeWM-Rate`/`ANN-Rate`, `DeepGRU`) `v0.16.2` parity configs, training metadata, evaluation scripts, and held-out `Test [3600, 3699]` raw per-episode JSONs (`test_n100/`).
  - `results/archive/v0.16.2_inspection/` — Diagnostic archive from the `v0.16.0 → v0.16.2` investigation (scripts promoted to `scripts/diagnostics/v0_16_2/` and `scripts/eval/eval_ood_480kg_parity.py`).
  - `results/cw_sa_uniform_v0.16.0/` & `results/cw_sa_uniform/` — Prior `v0.16.0` and historical Uniform `CW → SA` metrics and provenance.
  - [`results/archive/suite5_diagnostics/README.md`](results/archive/suite5_diagnostics/README.md) — Archived Suite 5 exploratory diagnostics.
  - `results/energy_profiling/phase4_table6_summary.json` — Verified three-regime 20 Hz energy profiling summary.
- `tests/` — Offline contract/unit tests and live Unity bridge parity test (`test_unity_bridge_parity.py`).
- `sim/` — Unity `6000.5.7f1` project (`Assets/`, `Packages/`, `ProjectSettings/`).

---

## Reproducing Experiments & Verification

### 1. Static Anti-Fallback Check & Offline Test Suite

```bash
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q

# Live Unity 6000.5.7f1 bridge parity test (requires Unity / UNITY_BIN)
.venv/bin/pytest tests/test_unity_bridge_parity.py -v -s
```

### 2. Full Training & Contact Stabilization Pipeline

All multi-seed experiments use deterministic seeds **`42, 101, 2024`** (`spwm/utils/reproducibility.py:set_seed`) and canonical configs under `configs/`:

```bash
# End-to-end training via the pipeline runner (CPU, Apple Silicon MPS, or CUDA)
./scripts/run_pipeline.sh sim-data
./scripts/run_pipeline.sh train --epochs 160
./scripts/run_pipeline.sh cw-sa --device cpu
./scripts/run_pipeline.sh baselines
```

*Compute notes:* Closed-loop Unity `--unity-pil` rendering uses Metal/GPU `RenderTexture` + `EventCameraLogDiff.compute` in Unity batchmode (`UNITY_BIN`), while PyTorch training/evaluation supports `cpu`, `mps`, and `cuda` (`--device`). Pre-trained checkpoints are not tracked in git due to size; running the training pipeline above regenerates them under `results/`.

### 3. Reproducing Tables I–VI & Figures 1–4

```bash
# Start shared Unity PhysX 4 bridge on port 55556 (required for PIL suites)
"$UNITY_BIN" -batchmode -projectPath sim \
  -executeMethod SPWM.Editor.GhostVisualizerSceneBuilder.StartClosedLoopBridge \
  -bridgePort 55556 -logFile /tmp/unity_bridge_55556.log &

# Full v0.16.2 3-Seed Parity Evaluation (Test [3600, 3699], N=300: 31-step nominal, 1% noise, 4.80 kg OOD, 100-step All/Win)
bash results/v0.16.2_parity/run_stage4_test_eval.sh 55556

# Paired Significance Tests, Failure Analysis & Open-Loop Table (Test [3600, 3999], N=400)
PYTHONPATH=. .venv/bin/python scripts/eval/compute_v0162_stats_and_forensics.py
PYTHONPATH=. .venv/bin/python scripts/eval/compute_v0162_table2_open_loop.py

# Three-Regime 20 Hz Energy Accounting (uW standby vs. mW active E2E)
PYTHONPATH=. .venv/bin/python experiments/eval/profile_energy_sops.py --three-regime --update-ssot

# Rebuild Canonical Publication Figures 1–4
PYTHONPATH=. .venv/bin/python scripts/figures/build_all_figs.py
```

---

## Canonical Documentation

All architectural contracts, training protocols, and verified empirical results are maintained in three non-redundant documents under `docs/`:

1. [`docs/system_and_architecture.md`](docs/system_and_architecture.md) — System topology, 4-layer zero-fallback contracts, Unity `6000.5.7f1` physics, neural equations, parameter census, and standalone hyperparameter/protocol reference table.
2. [`docs/training_curriculum_and_mppi.md`](docs/training_curriculum_and_mppi.md) — Phase 0, Phase 1, Uniform `CW → SA` stabilization, trained-from-scratch `SpikeWM-LIF`, target-agnostic trust-region visual gating, MPPI control, and baseline parity.
3. [`docs/benchmarks_evidence_and_replication.md`](docs/benchmarks_evidence_and_replication.md) — Complete 1-to-1 SSOT mirror of Tables I–VI, paired significance tests, `N = 300` failure forensics, `SpikeWM-LIF` mechanistic probes, and the 100-step visual-gating diagnostic.

---

## Citation

If you use SpikeWM in your research, please cite the software archive (replace `DOI_PLACEHOLDER` with the minted Zenodo DOI after publishing the GitHub Release):

```bibtex
@software{maiorano2026spikewm,
  author       = {Maiorano, Mattia},
  title        = {{SpikeWM: Decoupling Event-Based Perception from Phase-Space MPC}},
  version      = {1.0.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {DOI_PLACEHOLDER},
  url          = {https://doi.org/DOI_PLACEHOLDER}
}
```

---

## License

This project is licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for full terms.
