# SpikeWM: Decoupling Event-Based Perception from Phase-Space MPC

**SpikeWM (`v1.0.0`)** is a decoupled spiking world model for closed-loop 3D articulated reaching, latching, and lifting (`6-DoF` robotic arm, dual-camera `32×32` event streams, and rigid payload latching) evaluated in synchronous **Unity `6000.5.7f1` PhysX 4** closed-loop physics-in-the-loop (`--unity-pil`) simulation.

All published metrics reconcile 1-to-1 against [`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json). `ContactStabilizationConfig.v0_16_2()` promotes self-referenced pre-F4b Jacobian gain preservation (`stream_a_w_floor = 0.4`, `f4b_gain_anchor_ratio = 0.95`, `f4b_w_gain_floor = 8.0`) + $\text{Null}(D_q)$ gauge-invariance regularization (`w_null = 2.0`), with `ClosedLoopBuffer` split hygiene strictly restricted to `Train [0, 3199]` (`ContactStabilizationConfig.uniform()` remains preserved for `v0.16.0` reproducibility).

---

## 1. Installation & Environment Setup

Requires **Python >= 3.11** (see [`pyproject.toml`](pyproject.toml)).

### Standard Editable Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### Pinned Environment Installation (TMLR Reproducibility)

For exact dependency versions verified against the reference environment, install [`requirements-lock.txt`](requirements-lock.txt) before installing the package in editable mode:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

---

## 2. Linear Execution Roadmap (Full Paper Reproduction)

Every table, figure, and demo video in the paper is reproduced through a single unified entrypoint: [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh). Every stage is resume-safe, uses deterministic seeds **`42, 101, 2024`**, and auto-detects `cuda`, `mps`, or `cpu` (override with `--device`).

| Stage | Command | Unity Needed? | Paper Artifacts Reproduced |
| :--- | :--- | :---: | :--- |
| **1. Verify** | `./scripts/run_pipeline.sh verify` | No | Static AST anti-fallback scan (`scripts/scan_fallbacks.py`) + offline unit, pipeline & SSOT contract tests (`136` tests). |
| **2. Data** | `./scripts/run_pipeline.sh sim-data` | **Yes** | Exports `4,000` PhysX 4 episodes (`T = 105`) to `sim/ExportedTrajectories/` via headless Unity `6000.5.7f1`. |
| **3. Training** | `./scripts/run_pipeline.sh train` | No *(uses Step 2)* | Runs `train-stage1` (Phase 0 + Phase 1 for `SpikeWM`, `SpikeWM-LIF`, `SpikeWM-Rate` + baselines `Deep GRU`, `Cont. RSSM`, `ConvLSTM`) followed by `train-stage2` (`v0.16.2` CW→SA + `Deep GRU` `eq_s` + `Cont. RSSM` `CW-FT`) across seeds `42, 101, 2024`. |
| **4. Evaluation (PIL)** | `./scripts/run_pipeline.sh eval-pil --include-baselines` | **Yes** | **Tables 2, 4, 5:** Held-out `Test [3600, 3699]` closed-loop suites (`31_nominal`, `noise1pct_foff`, `ood_480kg`, `100_all`, `100_window`) + `Cont. RSSM` (`Pre-DAgger` & `CW-FT`), `Reactive BC`, and `Priv. Jac-IK + PD`. |
| **5. Evaluation (Offline)** | `./scripts/run_pipeline.sh eval-offline` | No *(uses Step 2+3)* | **Tables 3, 6, 8, 11 & Failure Analysis:** Open-loop rollout MSE (`Test [3600, 3999]`, `N = 400`), paired McNemar/Wilcoxon tests, three-regime 20 Hz energy accounting, and post-SA Jacobian/null-space diagnostics. |
| **6. Ablations** | `./scripts/run_pipeline.sh eval-ablations` | **Yes** | **Tables 7 & 8:** Seed-42 `Val [3200, 3249]` (`N = 50`) $w_{\mathrm{null}} \in \{0.0, 0.5, 0.75, 1.0, 2.0\}$ & gain-anchoring sweep + 3-seed post-SA mechanistic diagnostics. |
| **7. Figures** | `./scripts/run_pipeline.sh figures` | No *(uses Step 2)* | **Figures 1–4:** Canonical TMLR vector PDFs & 300-DPI PNGs (`figures/fig1_architecture` – `fig4_nullspace`). |
| **8. Videos** | `./scripts/run_pipeline.sh video` | **Yes** | **Demo Videos 1–4:** Four 1080p side-by-side live Unity PhysX 4 supplementary videos (`supplementary_videos/`). |

### Quickstart Commands

```bash
# 1. Offline verification (runs immediately on a fresh clone, no Unity required)
./scripts/run_pipeline.sh verify

# 2. Export 4,000 Unity PhysX 4 episodes (requires Unity 6000.5.7f1)
export UNITY_BIN="/Applications/Unity/Hub/Editor/6000.5.7f1/Unity.app/Contents/MacOS/Unity"
./scripts/run_pipeline.sh sim-data

# 3. Full 3-seed training (Phase 0 -> Phase 1 -> v0.16.2 CW->SA + baselines)
./scripts/run_pipeline.sh train --include-baselines --device cpu   # or --device cuda / --device mps

# 4. Start the Unity PhysX 4 TCP bridge, then run held-out Test [3600, 3699] PIL suites
"$UNITY_BIN" -batchmode -projectPath sim \
  -executeMethod SPWM.Editor.GhostVisualizerSceneBuilder.StartClosedLoopBridge \
  -bridgePort 55556 -logFile /tmp/unity_bridge_55556.log &
./scripts/run_pipeline.sh eval-pil --include-baselines --unity-port 55556

# 5–8. Offline metrics, Table 7/8 ablations, Figures 1–4, and Demo Videos 1–4
./scripts/run_pipeline.sh eval-offline
./scripts/run_pipeline.sh eval-ablations --unity-port 55556
./scripts/run_pipeline.sh figures
./scripts/run_pipeline.sh video
```

> [!TIP]
> You can scope `train` or `eval-pil` to a subset of seeds or architectures (e.g., `./scripts/run_pipeline.sh train --seeds "42" --archs "spwm"`), or run `./scripts/run_pipeline.sh all` for the core linear pipeline. Run `pytest tests/test_unity_bridge_parity.py -v -s` to verify live Unity bridge parity.

---

## 3. Unity Simulator & Zero-Fallback Contracts

This repository enforces strict **zero-fallback** contracts:
- **Dataset (`sim/ExportedTrajectories/`):** `EventWorldDataset(..., strict_dataset=True)` raises `FileNotFoundError` immediately if trajectories are missing (synthetic fallback is disabled).
- **Live Unity Binary (`UNITY_BIN`):** `UnityClosedLoopEnv` ([`spwm/data/unity_env.py`](spwm/data/unity_env.py)) resolves Unity `6000.5.7f1` in order: explicit CLI argument → `UNITY_BIN` → `Unity` on `PATH` → OS default path, raising `FileNotFoundError` / `RuntimeError` if unavailable.
- **Checkpoints & Media:** Binary `.pt` checkpoints, Unity `sim/Library/` caches, exported trajectories, and generated PDFs/MP4s are gitignored and generated locally by the pipeline above.

---

## 4. Repository Structure (Logical Separation)

- **Core Library ([`spwm/`](spwm/README.md))** — 4-layer zero-fallback Python package (`contracts/`, `models/`, `data/`, `training/`, `evaluation/`, `utils/`) implementing SpikeWM, SpikeWM-LIF, SpikeWM-Rate, baselines, and batched CPU MPPI. *(Legacy package import path `spwm` retained for compatibility.)*
- **Configs ([`configs/`](configs/README.md))** — Canonical Phase 0 (`train_representation.yaml`, `train_representation_lif.yaml`) and Phase 1 (`train_m1.yaml`, `train_m1_lif.yaml`) YAML configs.
- **Training ([`experiments/training/`](experiments/README.md))** — `train.py` (Phase 0/1 SpikeWM & SpikeWM-LIF), `train_ann_ablation.py` (SpikeWM-Rate), `train_baselines.py` (Deep GRU, Cont. RSSM, ConvLSTM), `train_m1_contact_stabilization.py` (Stage-1 CW → Stage-2 SA).
- **Evaluation — Tables & Metrics ([`experiments/eval/`](experiments/README.md) & [`scripts/eval/`](scripts/eval/README.md))** — `benchmark_mppi_control.py` (Tables 2, 4 noise, 5), `benchmark_classical_and_bc.py` (Table 2 Oracle & BC), `eval_table4_ood_480kg.py` (Table 4 4.80 kg OOD), `eval_table3_open_loop.py` (Table 3), `eval_table11_stats_and_forensics.py` (Table 11 & failure analysis), `profile_energy_sops.py` (Table 6), and `eval_table7_table8_ablations.py` (Tables 7 & 8).
- **Figures & Videos ([`scripts/figures/`](scripts/figures/README.md) & [`scripts/video/`](scripts/video/README.md))** — Canonical TMLR Figures 1–4 builder (`build_all_figs.py`) and self-contained 4-video Unity PIL demo renderer (`generate_demo_videos.py`).
- **Pipeline & Hygiene ([`scripts/`](scripts/README.md))** — Single linear orchestration script (`scripts/run_pipeline.sh`) and AST zero-fallback verifier (`scripts/scan_fallbacks.py`).
- **Verified Metrics ([`results/`](results/README.md))** — Sole canonical SSOT ([`results/final_paper_ssot_n300.json`](results/final_paper_ssot_n300.json)), three-regime energy summary ([`results/energy_profiling/phase4_table6_summary.json`](results/energy_profiling/phase4_table6_summary.json)), and held-out `Test [3600, 3699]` per-episode JSONs (`results/v0.16.2_parity/test_n100/`).
- **Simulator ([`sim/`](sim/README.md))** — Unity `6000.5.7f1` PhysX 4 simulator project (`Assets/`, `Packages/`, `ProjectSettings/`).
- **Tests ([`tests/`](tests/README.md))** — Offline contract/unit/pipeline tests (`136` tests) and live Unity bridge parity test (`test_unity_bridge_parity.py`).
- **Documentation ([`docs/`](docs/README.md))** — Three non-redundant reference documents:
  1. [`docs/system_and_architecture.md`](docs/system_and_architecture.md) — System topology, 4-layer contracts, Unity physics, neural equations, and parameter census.
  2. [`docs/training_curriculum_and_mppi.md`](docs/training_curriculum_and_mppi.md) — Phase 0/1 curriculum, `v0.16.2` CW→SA stabilization, `SpikeWM-LIF`, visual gating, and MPPI control.
  3. [`docs/benchmarks_evidence_and_replication.md`](docs/benchmarks_evidence_and_replication.md) — 1-to-1 SSOT mirror of Tables I–VI, paired significance tests, `N = 300` failure forensics, and post-F4b mechanistic verification.

---

## 5. Citation & License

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

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE) for full terms.
