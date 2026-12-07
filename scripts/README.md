# `scripts/` — Unified Pipeline, Paper Tables, Figures & Videos

Orchestration and paper-artifact reproduction scripts organized by purpose.

## Top-Level Scripts

| Script | Purpose |
| :--- | :--- |
| [`run_pipeline.sh`](run_pipeline.sh) | Single linear, resume-safe, device-agnostic (`cuda` / `mps` / `cpu`) CLI reproducing the entire paper: `verify` → `sim-data` → `train` (`train-stage1` → `train-stage2`) → `eval-pil` → `eval-offline` → `eval-ablations` → `figures` → `video`. |
| [`scan_fallbacks.py`](scan_fallbacks.py) | Static AST verifier enforcing zero-fallback hygiene (bans 3-arg `getattr`, `strict=False`, silent `except`, and silent `dict.get` config fallbacks) across `spwm/`, `experiments/`, and `scripts/`. |

## Subfolders

- **[`scripts/eval/`](eval/README.md)** — Paper table evaluation, paired significance tests, failure forensics, and mechanistic ablations (Tables 3, 4, 7, 8, 11).
- **[`scripts/figures/`](figures/README.md)** — Publication figure builders for canonical TMLR Figures 1–4.
- **[`scripts/video/`](video/README.md)** — Standalone live Unity PhysX 4 supplementary demo video generator (Videos 1–4).
