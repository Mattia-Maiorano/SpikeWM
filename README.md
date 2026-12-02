# SPWM: Spiking Predictive World Model for 3D Articulated Manipulation

**SPWM (`v0.16.2`)** is a neuromorphic spiking predictive world model for closed-loop 3D articulated reaching, latching, and lifting (`6-DoF` robotic arm, dual-camera `32×32` event streams, and rigid payload latching) evaluated inside synchronous **Unity `6000.5.7f1` PhysX 4** closed-loop physics-in-the-loop (`--unity-pil`) simulation.

All published metrics reconcile 1-to-1 against [`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json) and the full 3-seed `v0.16.2` parity report [`RESULTS_v0.16.2_PARITY.md`](RESULTS_v0.16.2_PARITY.md). `ContactStabilizationConfig.v0_16_2()` promotes self-referenced pre-F4b Jacobian gain preservation (`stream_a_w_floor = 0.4`, `f4b_gain_anchor_ratio = 0.95`, `f4b_w_gain_floor = 8.0`) + $\text{Null}(D_q)$ gauge-invariance regularization (`w_null = 2.0`), with `ClosedLoopBuffer` split hygiene strictly restricted to `Train [0, 3199]` (`ContactStabilizationConfig.uniform()` remains preserved for `v0.16.0` reproducibility).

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
- `figures/` — Canonical TMLR publication figures:
  - [`figures/fig1_architecture.pdf`](figures/fig1_architecture.pdf) (`7.018 × 2.269 in`, Page-1 two-column teaser)
  - [`figures/fig2_forensics_n300.pdf`](figures/fig2_forensics_n300.pdf) (`3.419 × 1.880 in`, Loaded-lift settling & `N = 300` failure forensics)
  - [`figures/fig3_mechanistic_n300.pdf`](figures/fig3_mechanistic_n300.pdf) (`3.380 × 1.774 in`, ALIF vs. trained LIF vs. ANN-Rate mechanistic probes)
- `results/` — Canonical SSOT and raw per-episode logs:
  - [`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json) — **Sole canonical SSOT** covering the active `v0.16.2` 3-seed `Test [3600, 3699]` parity suite (`v0_16_2_parity_test_n300`), `Val [3200, 3249]` benchmarks, and historical tables.
  - [`RESULTS_v0.16.2_PARITY.md`](RESULTS_v0.16.2_PARITY.md) & `results/v0.16.2_parity/` — Full 3-seed (`42, 101, 2024`) × 4-architecture (`SPWM`, `SPWM-LIF`, `ANN-Rate`, `DeepGRU`) `v0.16.2` parity checkpoints, 60 held-out `Test [3600, 3699]` JSONs, and post-F4b mechanistic diagnostics (`spwm_v0162_post_f4b_diagnostics.json`).
  - `results/archive/v0.16.2_inspection/` — Released diagnostic archive from the `v0.16.0 → v0.16.2` investigation (scripts promoted to `scripts/diagnostics/v0_16_2/` and `scripts/eval/eval_ood_480kg_parity.py`).
  - `results/cw_sa_uniform_v0.16.0/` — Prior `v0.16.0` phase-space anchored Uniform `CW → SA` checkpoints (`spwm_seed42/`).
  - `results/cw_sa_uniform/` — Superseded prior 3-seed Uniform `CW → SA` checkpoints (`STALE`) and untouched Phase-1 handoff provenance.
  - [`results/archive/suite5_diagnostics/README.md`](results/archive/suite5_diagnostics/README.md) — Archived Suite 5 exploratory diagnostics, official `Val [3200, 3249]` `N = 50` JSONs, and 5-trajectory phantom-momentum probes.
  - `results/baselines_equalized/` — 1-to-1 50-epoch `CW + S` equalized `DeepGRU` and `ContinuousRSSM` checkpoints (`model.pt`, `model_best_s.pt`).
  - `results/unity_pil/` — Raw per-episode JSONs (`phase3a_nominal_n300/`, `phase3b_tables_2_3_4_5/`, `phase5a_lif_trained_n300/`, `diag_long_horizon_100step/`, `equalized_baselines_n300/`, `equalized_phase3b_ood/`, `equalized_suite5_100step/`).
  - `results/energy_profiling/phase4_table6_summary.json` — Verified three-regime 20 Hz energy profiling summary.
  - `results/videos/` — Re-rendered Unity PhysX 4 supplementary video ([`spwm_ral_supplementary.mp4`](results/videos/spwm_ral_supplementary.mp4), [`qa_contact_sheet.png`](results/videos/qa_contact_sheet.png), [`video_provenance.json`](results/videos/video_provenance.json)) built by [`scripts/video/compose_ral_video.py`](scripts/video/compose_ral_video.py).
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

### Reproducing Tables I–VI & Figures 1–3

```bash
# Start shared Unity PhysX 4 bridge on port 5555 (required for PIL suites)
"$UNITY_BIN" -batchmode -projectPath sim \
  -executeMethod SPWM.Editor.GhostVisualizerSceneBuilder.StartClosedLoopBridge \
  -bridgePort 5555 -logFile /tmp/unity_bridge_5555.log &

# Table I (Nominal Test [3600, 3699], N=300) & Tables II-V (OOD N=1,500 + Filter Ablation)
PYTHONPATH=. .venv/bin/python scripts/eval/run_phase3b_tables_2_3_4_5.py --unity-port 5555 --device cpu

# Table VI (Honest Three-Regime 20 Hz Energy Accounting, uW standby vs. mW active E2E)
PYTHONPATH=. .venv/bin/python experiments/eval/profile_energy_sops.py --three-regime

# Figure 3 (Trained-From-Scratch 3-Seed SPWM-LIF + Mechanistic Probes + SSOT Sync)
PYTHONPATH=. .venv/bin/python scripts/eval/run_task_b_eval_and_fig3.py --unity-port 5555 --device cpu

# 100-Step Full-Horizon Articulated Visual-Gating Diagnostic ([5, 104], N=300)
PYTHONPATH=. .venv/bin/python scripts/eval/run_task_a_long_horizon_100step.py --unity-port 5555 --device cpu
PYTHONPATH=. .venv/bin/python scripts/eval/run_task_a_followup_phi_all.py --unity-port 5555 --device cpu

# Rebuild Canonical Publication Figures 1 & 2 (Fig. 3 is built by run_task_b_eval_and_fig3.py)
PYTHONPATH=. .venv/bin/python scripts/figures/make_fig1_architecture.py
PYTHONPATH=. .venv/bin/python scripts/figures/make_fig2_n300.py
```

---

## 5. Canonical Documentation

All architectural contracts, training protocols, and verified empirical results are maintained in three non-redundant documents under `docs/`:

1. [`docs/system_and_architecture.md`](docs/system_and_architecture.md) — System topology, 4-layer zero-fallback contracts, Unity `6000.5.7f1` physics, neural equations, parameter census, and standalone hyperparameter/protocol reference table.
2. [`docs/training_curriculum_and_mppi.md`](docs/training_curriculum_and_mppi.md) — Phase 0, Phase 1, Uniform `CW → SA` stabilization, trained-from-scratch `SPWM-LIF`, target-agnostic trust-region visual gating, MPPI control, and baseline parity.
3. [`docs/benchmarks_evidence_and_replication.md`](docs/benchmarks_evidence_and_replication.md) — Complete 1-to-1 SSOT mirror of Tables I–VI, paired significance tests, `N = 300` failure forensics, `SPWM-LIF` mechanistic probes, and the 100-step visual-gating diagnostic.
