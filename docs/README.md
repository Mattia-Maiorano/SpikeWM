# `docs/` — Technical Reference Documentation (`SpikeWM v1.0.0`)

Three concise, non-redundant technical reference documents kept in strict programmatic sync with [`results/final_paper_ssot_n300.json`](../results/final_paper_ssot_n300.json) via [`tests/test_ssot_and_hygiene_contracts.py`](../tests/test_ssot_and_hygiene_contracts.py).

| Document | Scope |
| :--- | :--- |
| [01 — `system_and_architecture.md`](system_and_architecture.md) | 4-layer package topology, zero-fallback policy, Unity `6000.5.7f1` PhysX 4 rig & drives, dataset splits, neural forward equations, exact parameter census, and standalone hyperparameter table. |
| [02 — `training_curriculum_and_mppi.md`](training_curriculum_and_mppi.md) | Phase 0 representation & Phase 1 nominal $M_1$ training, Stage-2 `v0.16.2` CW→SA stabilization ($\mathcal{L}_{\text{null}}$ + gain anchoring), `SpikeWM-LIF` provenance, target-agnostic `trust_region` visual gating, Latent MPPI, and exact 4-criterion success rubric. |
| [03 — `benchmarks_evidence_and_replication.md`](benchmarks_evidence_and_replication.md) | 1-to-1 SSOT mirror of Tables I–VI, paired McNemar/Wilcoxon significance tests ($N = 300$), failure-mode forensics, post-SA mechanistic verification, and baseline split-hygiene audit. |
