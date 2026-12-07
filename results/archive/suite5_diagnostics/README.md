# Suite 5 (`H=100`) & Contact Stabilization Diagnostics Archive

Archive of all exploratory pilot scripts, superseded variants (`v2`–`v8`, `pre_lifcal_v1_sa`, MPPI chatter sweeps), official `Val [3200, 3249]` (`N=50`, seed 42) benchmarks, and 5-trajectory phantom-momentum physics probes.

## Canonical Integrated Artifacts
- **Stabilization configuration (`v0.16.0` archive path):** `ContactStabilizationConfig.uniform()` in `spwm/training/contact_stabilization.py` (invoked during `v0.16.0` by `experiments/training/train_m1_contact_stabilization.py`, `scripts/eval/run_phase2_uniform_cw_sa.py`, and `scripts/train/run_task_b_train_spwm_lif.py`; later superseded for `v1.0.0` / `v0.16.2` by `ContactStabilizationConfig.v0_16_2()` via `--preset v0.16.2`).
- **Evaluation safety guard & CLI flags:** `assert actions is not None` in `run_episode` plus `--force-phi-all-steps`, `--t-start-override`, `--t-end-override`, `--event-noise-prob`, and `--disable-speckle-filter` in `experiments/eval/benchmark_mppi_control.py`.
- **Promoted verified `v0.16.0` checkpoint (seed 42):** `results/cw_sa_uniform_v0.16.0/spwm_seed42/checkpoint_phase_4.pt` (baseline `old_spwm_sa` remains untouched in `results/cw_sa_uniform/spwm_seed42/`).

## Key Archived JSON Summaries (`Val [3200, 3249]`, Seed 42)
- **`phantom_momentum_study/final_consolidated_summary.json`**: Master consolidated JSON containing all official `benchmark_mppi_control.py` `N=50` metrics (`31_nominal`, `31_noise1pct_foff`, `100_window`, `100_all`) and 5-trajectory phantom-momentum probes (`[3200..3204]`) for `old_spwm_sa`, `v1_spwm_sa`, `pre_lifcal_v1_sa`, and `deep_gru_eq_s`.
- **`official_val_n50/`**: Per-episode official `benchmark_mppi_control.py` outputs (`mppi_benchmark_metrics.json`, tables, plots) on `Val [3200, 3249]` (`N=50`, `trust_region`, `--unity-pil`):
  - `31-step nominal`: `old_spwm_sa` (`56.0%`), `v1_spwm_sa` (`68.0%`), `v8_v1_lifcal` (`60.0%`), `deep_gru_eq_s` (`80.0%`)
  - `31-step 1.0% noise (Filter OFF)`: `noise1pct_foff_old_spwm_sa` (`54.0%`), `noise1pct_foff_v1_spwm_sa` (`68.0%`), `noise1pct_foff_deep_gru_eq_s` (`44.0%`)
  - `100-step continuous TR (force_phi_all_steps=True)`: `100all_old_spwm_sa` (`9.94 cm`), `100all_v1_spwm_sa` (`6.91 cm`), `100all_v8_v1_lifcal` (`9.11 cm`), `100all_deep_gru_eq_s` (`2.42 cm`)
  - `100-step windowed TR`: `100win_old_spwm_sa` (`21.47 cm`), `100win_v1_spwm_sa` (`6.50 cm`), `100win_v8_v1_lifcal` (`7.50 cm`), `100win_deep_gru_eq_s` (`2.80 cm`)
- **`phantom_momentum_study/stage1_probe_results.json`** & **`phantom_momentum_study/stage3_eval/stage3_probe_pre_lifcal_v1_sa.json`**: 5-trajectory (`[3200..3204]`) post-contact latent/velocity decoupling (`t_c+6`, `t_c+12`, `t_c+25`) and counterfactual `J_model(U_gt)` vs. direct/routed `J_phys(U_gt)` at `t_c+12`.
- **`pilot_ablations/`**: Superseded exploratory runs (`tr_chatter_study/`, `c6b_parity_s42/`, `c6b_latent_anchor_s42/`, `cw_ablations_s42/`, `cw_dagger_*`, `new_spwm_sa_study/` containing `v2`–`v8`).
- **`pil_dagger_v0.16.1_refused/` (`STATUS: REFUSED`)**: Refused `v0.16.1` Unity-PIL batch-DAgger branch (`pil_dagger_v1`/`v2`/`v3`, `deep_gru_eq_s_pil`) plus early-rollout/oracle-reset probes (`Val [3200, 3249]`). `uniform_v1` (`SPWM-v0.16.0`) remains the active working baseline (open for further investigation; `Test [3600, 3699]` untouched).
