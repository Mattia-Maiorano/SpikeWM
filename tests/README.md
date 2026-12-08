# `tests/` — Unit, Architecture & SSOT Contract Test Suite

Automated verification suite guarding model contracts, layer boundaries, split isolation, zero-fallback hygiene, and 1-to-1 SSOT parity.

## Test Suites

- **Offline Unit & Contract Suite (no Unity required):**
  - `test_pipeline_and_repo_structure.py` — Enforces the standalone v1.0.0 repository layout, `scripts/run_pipeline.sh` syntax/commands/script paths, clean imports of all canonical entrypoints, all subfolder READMEs and zero broken links, pruning of legacy scripts, and `pyproject.toml`/`CITATION.cff` version alignment.
  - `test_ssot_and_hygiene_contracts.py` — Reconciles `results/final_paper_ssot_n300.json`, verifies ALIF/LIF config parity, exact `326,092` / `317,900` parameter split, Table 6 energy units, zero broken doc links, and zero stale pre-audit tokens.
  - `test_anti_fallback.py` & `test_architecture_contracts.py` — Enforces AST zero-fallback rules and 4-layer dependency boundaries.
  - `test_alif.py`, `test_ann_ablation.py`, `test_models_contracts.py`, `test_kinematics.py`, `test_event_camera.py`, `test_unified_rollout.py` — Core neural, kinematic, event-camera, and rollout contracts.
  - `test_training_phases.py`, `test_closed_loop_buffer.py`, `test_two_tiered_validation.py`, `test_leakage.py`, `test_config_usage.py` — Training curriculum, split-isolation, and config hygiene.
  - `test_mppi.py`, `test_evaluation.py`, `test_pil_integrity.py` — MPPI controller, scoring rubric, and PIL integrity contracts.
- **Live Unity Bridge Parity Test (requires Unity `6000.5.7f1`):**
  - `test_unity_bridge_parity.py` — Verifies exact `0.00 rad` joint replay parity and live 3D `EventCameraLogDiff.compute` event parity against `configs/train_m1.yaml` and `results/v0.16.2_parity/spwm_seed42/checkpoint_phase_4.pt`.

## Running Tests

```bash
# Offline suite + AST anti-fallback scan (runs on a fresh clone without Unity)
./scripts/run_pipeline.sh verify

# Live Unity bridge parity test (requires UNITY_BIN)
pytest tests/test_unity_bridge_parity.py -v -s
```
