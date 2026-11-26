# SPWM: Spiking Predictive World Model for 3D Articulated Manipulation

**SPWM (`v0.15.3`)** is a neuromorphic spiking predictive world model for closed-loop 3D articulated manipulation (`6-DoF` robotic arm, dual-camera `32x32` event streams, and magnetic payload handover) evaluated inside synchronous **Unity `6000.5.7f1` PhysX 4** closed-loop physics-in-the-loop (`--unity-pil`) simulation.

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

Closed-loop physics-in-the-loop (`--unity-pil`) benchmarks and video rendering connect to **Unity `6000.5.7f1`** (`sim/` project) in headless batchmode.

The Python bridge ([`spwm/data/unity_env.py`](spwm/data/unity_env.py)) and video renderer ([`scripts/video/render_simulation_video.py`](scripts/video/render_simulation_video.py)) resolve the Unity executable in the following order:
1. Explicit argument (`unity_exe=...` / `--unity-bin ...`)
2. `UNITY_BIN` environment variable
3. `Unity` executable on `PATH`
4. OS-conditional default path (macOS `/Applications/Unity/Hub/Editor/6000.5.7f1/...`, Linux `~/Unity/Hub/Editor/6000.5.7f1/Editor/Unity`, Windows `C:/Program Files/Unity/Hub/Editor/6000.5.7f1/Editor/Unity.exe`)

Set `UNITY_BIN` if Unity is installed in a custom location, or if a `Unity` CLI wrapper (e.g. `~/.unity/bin/Unity`) is on `PATH` ahead of the Unity Editor binary (the CLI wrapper rejects `-batchmode` with exit code `2`):

```bash
export UNITY_BIN="/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity"
```

### Generating Simulation Trajectories (`sim/ExportedTrajectories/`)

`sim/ExportedTrajectories/` is gitignored due to size (`4,000` `.json.gz` episodes). Regenerate the dataset via Unity headless batchmode using [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh) (invoking `SPWM.Editor.GhostVisualizerSceneBuilder.HeadlessBatchExport`):

```bash
./scripts/run_pipeline.sh sim-data
```

---

## 3. Repository, Dataset & Checkpoint Structure

- `configs/` — Canonical Phase 0 (`train_representation.yaml`) and Phase 1 (`train_m1.yaml`) configurations.
- `spwm/` — Core library (`contracts/`, `models/`, `data/`, `training/`, `evaluation/`, `utils/`) enforcing 4-layer zero-fallback contracts.
- `experiments/` — Training, stabilization (`train_m1_contact_stabilization.py`), MPPI control, robustness, and energy profiling runners.
- `scripts/` — SSOT evaluation, Unity-PIL orchestration, AST anti-fallback scanner (`scan_fallbacks.py`), figure builders (`figures/`), and diagnostics.
- `tests/` — Offline contract/unit tests and live Unity bridge parity tests.
- `sim/` — Unity `6000.5.7f1` project (`Assets/`, `Packages/`, `ProjectSettings/`, `ExportedTrajectories/`).
- `results/` — Lightweight SSOT summaries, paired significance tests, and **raw per-episode evaluation logs** included directly in [`results/unity_pil/`](results/unity_pil/):
  - `results/unity_pil/` — Single-source-of-truth (`SSOT`) summaries, paired significance tests, and per-episode raw JSONs.
  - `results/diagnostics/` — Mechanistic `ALIF` vs `ANN-Rate` diagnostics (`alif_vs_ann_mechanism*.json`).
  - `results/energy_profiling/` — SOPs and Loihi-2 standby core energy profiling outputs.

### Pretrained Checkpoints & Simulation Dataset (`v1.0.0-artifacts`)

Heavy binary model checkpoints (`.pt`, ~577 MB total) and the full `4,000`-episode simulation dataset (`sim/ExportedTrajectories/`, 1.9 GB) are excluded from Git and hosted in the **`v1.0.0-artifacts`** GitHub Release:
- `spwm_cw_sa_aligned_checkpoints.tar.gz` — Aligned `CW->SA` (`v0.15.0`) checkpoints for `SPWM`, `ANN-Rate`, and `SPWM-LIF` (`results/cw_sa_aligned/`).
- `baselines_and_ablation_checkpoints.tar.gz` — Multi-seed, ANN-ablation, and baseline checkpoints (`results/ann_ablation/`, `results/multiseed/`, `results/multiseed_rssm/`, `results/baselines/`).
- `exported_trajectories_4000.tar.gz` — Pre-generated `4,000` `.json.gz` episodes for `sim/ExportedTrajectories/` (optional; regenerable locally via `./scripts/run_pipeline.sh sim-data`).
- `ral_supplementary_video.mp4` — Supplementary comparison video.

Raw per-episode evaluation logs for Tables I–V and Figures 1–3 are included directly in [`results/unity_pil/`](results/unity_pil/) in this repository.

---

## 4. Reproducing Verification, Tables & Figures

### Static Anti-Fallback Check & Test Suite

```bash
.venv/bin/python scripts/scan_fallbacks.py spwm/ experiments/ scripts/
.venv/bin/pytest tests/ --ignore=tests/test_unity_bridge_parity.py -q

# Live Unity 6000.5.7f1 bridge parity test (requires Unity installed / UNITY_BIN)
.venv/bin/pytest tests/test_unity_bridge_parity.py -v -s
```

### Benchmark Tables & Paper Figures

```bash
# Table 1: Multi-horizon open-loop rollout (N=400, H=100)
.venv/bin/python scripts/eval/eval_table1_ssot.py

# Tables 2–4: Closed-loop Unity PhysX 4 PIL benchmarks (requires Unity / UNITY_BIN)
.venv/bin/python scripts/eval/run_unity_pil_benchmarks.py

# Generate all publication figures
.venv/bin/python scripts/figures/build_all_figs.py
```

---

## 5. Canonical Documentation

All architectural contracts, training details, and verified empirical results are maintained in the three canonical documents under `docs/`:

1. [`docs/system_and_architecture.md`](docs/system_and_architecture.md) — System topology, 4-layer zero-fallback contracts, Unity `6000.5.7f1` physics, neural equations, and parameter census.
2. [`docs/training_curriculum_and_mppi.md`](docs/training_curriculum_and_mppi.md) — Phase 0 & `C6b -> F4b` two-stage stabilization curriculum, losses, MPPI cost, and training CLIs.
3. [`docs/benchmarks_evidence_and_replication.md`](docs/benchmarks_evidence_and_replication.md) — Verified numerical metrics, statistical significance tables, ALIF mechanism isolation, energy envelope, and replication commands.
