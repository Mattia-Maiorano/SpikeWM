# `results/` — Canonical Verified Metrics & Single Source of Truth (SSOT)

Tracked JSON artifacts backing every table, statistical test, and figure in the paper. Large binary checkpoints (`.pt`), packed dataset caches (`.cache/`), and generated figures/videos are gitignored and reproduced locally via [`scripts/run_pipeline.sh`](../scripts/run_pipeline.sh).

## Tracked Contents

| Path | Description |
| :--- | :--- |
| [`final_paper_ssot_n300.json`](final_paper_ssot_n300.json) | **Sole canonical SSOT** reconciling all headline numbers across Tables 2–11, Figures 1–4, paired significance tests, failure forensics, energy accounting, and video provenance. Verified by [`tests/test_ssot_and_hygiene_contracts.py`](../tests/test_ssot_and_hygiene_contracts.py). |
| [`energy_profiling/phase4_table6_summary.json`](energy_profiling/phase4_table6_summary.json) | 3-seed per-layer three-regime 20 Hz SOPs/FLOPs energy accounting (Table 6). |
| `v0.16.2_parity/` | Complete 3-seed (`42, 101, 2024`) held-out `Test [3600, 3699]` evaluation JSONs (`test_n100/<arch>_seed<S>/<suite>/mppi_benchmark_metrics.json` across `31_nominal`, `noise1pct_foff`, `ood_480kg`, `100_all`, `100_window`), open-loop rollout summary (`table2_open_loop_n400_v0162.json`), and per-seed training configs/metadata (`config.yaml`, `contact_stabilization_metrics.json`). |
