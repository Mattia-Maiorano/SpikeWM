# SpikeWM: Decoupling Event-Based Perception from Phase-Space MPC

**SpikeWM (`v0.16.2`)** is a decoupled spiking world model for closed-loop 3D articulated reaching, latching, and lifting (`6-DoF` robotic arm, dual-camera `32×32` event streams, and rigid payload latching) evaluated inside synchronous **Unity `6000.5.7f1` PhysX 4** closed-loop physics-in-the-loop (`--unity-pil`) simulation.

All published metrics reconcile 1-to-1 against [`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json). `ContactStabilizationConfig.v0_16_2()` promotes self-referenced pre-F4b Jacobian gain preservation (`stream_a_w_floor = 0.4`, `f4b_gain_anchor_ratio = 0.95`, `f4b_w_gain_floor = 8.0`) + $\text{Null}(D_q)$ gauge-invariance regularization (`w_null = 2.0`), with `ClosedLoopBuffer` split hygiene strictly restricted to `Train [0, 3199]` (`ContactStabilizationConfig.uniform()` remains preserved for `v0.16.0` reproducibility).

---

## 1. Environment Setup

Requires **Python >= 3.11** (see [`pyproject.toml`](pyproject.toml)).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

---

## 2. Unity `6000.5.7f1` Simulation Setup (`UNITY_BIN`)

Closed-loop physics-in-the-loop (`--unity-pil`) benchmarks connect to **Unity `6000.5.7f1`** (`sim/` project) in headless batchmode. The Python bridge ([`spwm/data/unity_env.py`](spwm/data/unity_env.py)) resolves the Unity executable via:
1. Explicit argument (`unity_exe=...` / `--unity-bin ...`)
2. `UNITY_BIN` environment variable
3. `Unity` executable on `PATH`
4. OS-conditional default path (macOS `/Applications/Unity/Hub/Editor/6000.5.7f1/...`, Linux `~/Unity/Hub/Editor/6000.5.7f1/Editor/Unity`, Windows `C:/Program Files/Unity/Hub/Editor/6000.5.7f1/Editor/Unity.exe`)

```bash
export UNITY_BIN="/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity"
```

### Generating Simulation Trajectories (`sim/ExportedTrajectories/`)

`sim/ExportedTrajectories/` is gitignored (`4,000` `.json.gz` episodes, `T = 105` steps). Regenerate via Unity headless batchmode:

```bash
./scripts/run_pipeline.sh sim-data
```

---

## 3. Repository Structure & Canonical Artifacts

- `configs/` — Canonical Phase 0 (`train_representation.yaml`, `train_representation_lif.yaml`) and Phase 1 (`train_m1.yaml`, `train_m1_lif.yaml`) configurations.
- `spwm/` — Core library (`contracts/`, `models/`, `data/`, `training/`, `evaluation/`, `utils/`) enforcing 4-layer zero-fallback contracts.
- `experiments/` — Training, Uniform `CW → SA` contact stabilization, closed-loop MPPI control, and three-regime energy profiling runners.
- `scripts/` — Canonical evaluation (`scripts/eval/`), training (`scripts/train/`), AST anti-fallback scanner (`scripts/scan_fallbacks.py`), and figure builders (`scripts/figures/`).
- `figures/` — Canonical TMLR publication figures built by `scripts/figures/build_all_figs.py`:
  - [`figures/fig1_architecture.pdf`](figures/fig1_architecture.pdf) (`6.500 × 2.760 in`, Decoupled SpikeWM architecture & runtime loop)
  - [`figures/fig2_event_protocol.pdf`](figures/fig2_event_protocol.pdf) (`5.544 × 2.891 in`, Dual event streams & closed-loop gating protocol)
  - [`figures/fig3_robustness_pareto.pdf`](figures/fig3_robustness_pareto.pdf) (`5.485 × 2.877 in`, Robustness across regimes & compute Pareto frontier)
  - [`figures/fig4_nullspace.pdf`](figures/fig4_nullspace.pdf) (`5.886 × 2.795 in`, Null-space regularization $w_{\mathrm{null}}$ sweep)
- `results/` — Canonical SSOT and raw per-episode logs:
  - [`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json) — **Sole canonical SSOT** covering the active `v0.16.2` 3-seed `Test [3600, 3699]` parity suite (`v0_16_2_parity_test_n300`), `Val [3200, 3249]` benchmarks, and historical tables.
  - `results/v0.16.2_parity/` — Full 3-seed (`42, 101, 2024`) × 4-architecture (`SpikeWM`, `SpikeWM-LIF`, `SpikeWM-Rate`/`ANN-Rate`, `DeepGRU`) `v0.16.2` parity checkpoints (`spwm_seed*`, `spwm_lif_seed*`, `ann_rate_seed*`, `deep_gru_seed*`) and 60 held-out `Test [3600, 3699]` raw per-episode JSONs (`test_n100/`).
  - `results/archive/v0.16.2_inspection/` — Released diagnostic archive from the `v0.16.0 → v0.16.2` investigation (scripts promoted to `scripts/diagnostics/v0_16_2/` and `scripts/eval/eval_ood_480kg_parity.py`).
  - `results/cw_sa_uniform_v0.16.0/` — Prior `v0.16.0` phase-space anchored Uniform `CW → SA` checkpoints (`spwm_seed42/`).
  - `results/cw_sa_uniform/` — Superseded prior 3-seed Uniform `CW → SA` checkpoints (`STALE`) and untouched Phase-1 handoff provenance.
  - [`results/archive/suite5_diagnostics/README.md`](results/archive/suite5_diagnostics/README.md) — Archived Suite 5 exploratory diagnostics, official `Val [3200, 3249]` `N = 50` JSONs, and 5-trajectory phantom-momentum probes.
  - `results/baselines_equalized/` — 1-to-1 50-epoch `CW + S` equalized `DeepGRU` and `ContinuousRSSM` checkpoints (`model.pt`, `model_best_s.pt`).
  - `results/unity_pil/` — Raw per-episode JSONs (`phase3a_nominal_n300/`, `phase3b_tables_2_3_4_5/`, `phase5a_lif_trained_n300/`, `diag_long_horizon_100step/`, `equalized_baselines_n300/`, `equalized_phase3b_ood/`, `equalized_suite5_100step/`).
  - `results/energy_profiling/phase4_table6_summary.json` — Verified three-regime 20 Hz energy profiling summary.
  - `supplementary_videos/` — Re-rendered Unity PhysX 4 supplementary videos (`video1_nominal_31step.mp4`–`video5_so3_failure_analysis.mp4` and [`VIDEO_README.md`](supplementary_videos/VIDEO_README.md)) built by [`scripts/generate_supp_videos.py`](scripts/generate_supp_videos.py).
- `tests/` — Offline contract/unit tests and live Unity bridge parity test.
- `sim/` — Unity `6000.5.7f1` project (`Assets/`, `Packages/`, `ProjectSettings/`).

---

## 4. Reproducibility Quickstart

### Static Anti-Fallback Check & Test Suite

```bash
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q

# Live Unity 6000.5.7f1 bridge parity test (requires Unity / UNITY_BIN)
.venv/bin/pytest tests/test_unity_bridge_parity.py -v -s
```

### Reproducing Tables I–VI & Figures 1–4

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

## 5. Canonical Documentation

All architectural contracts, training protocols, and verified empirical results are maintained in three non-redundant documents under `docs/`:

1. [`docs/system_and_architecture.md`](docs/system_and_architecture.md) — System topology, 4-layer zero-fallback contracts, Unity `6000.5.7f1` physics, neural equations, parameter census, and standalone hyperparameter/protocol reference table.
2. [`docs/training_curriculum_and_mppi.md`](docs/training_curriculum_and_mppi.md) — Phase 0, Phase 1, Uniform `CW → SA` stabilization, trained-from-scratch `SpikeWM-LIF`, target-agnostic trust-region visual gating, MPPI control, and baseline parity.
3. [`docs/benchmarks_evidence_and_replication.md`](docs/benchmarks_evidence_and_replication.md) — Complete 1-to-1 SSOT mirror of Tables I–VI, paired significance tests, `N = 300` failure forensics, `SpikeWM-LIF` mechanistic probes, and the 100-step visual-gating diagnostic.
