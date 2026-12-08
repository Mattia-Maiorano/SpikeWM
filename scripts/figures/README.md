# `scripts/figures/` — Publication Figure Suite (Figures 1–4)

Rebuilds all four publication-grade vector PDFs and 300-DPI PNGs in `figures/` (gitignored) directly from [`results/final_paper_ssot_n300.json`](../../results/final_paper_ssot_n300.json), held-out per-episode JSONs, and exported Unity trajectories, with automated TrueType font embedding checks (zero Type 3 fonts).

## Files

| File | Output / Purpose |
| :--- | :--- |
| [`build_all_figs.py`](build_all_figs.py) | Single entrypoint building Figures 1–4 and running SSOT consistency & font-embedding QA. |
| [`data_loader.py`](data_loader.py) | Loads and cross-checks `final_paper_ssot_n300.json` against per-seed `results/v0.16.2_parity/test_n100/` JSONs (tolerance `1e-3`). |
| [`plot_style.py`](plot_style.py) | Shared publication typography, Okabe–Ito colorblind-safe palette, and TrueType PDF export settings. |
| [`make_fig1_architecture.py`](make_fig1_architecture.py) | **Figure 1 (`fig1_architecture.pdf`)** — Decoupled SpikeWM architecture & dual-timescale ALIF schematic. |
| [`make_fig2_event_protocol.py`](make_fig2_event_protocol.py) | **Figure 2 (`fig2_event_protocol.pdf`)** — Dual-camera event perception, coincidence filtering, and task protocol. |
| [`make_fig3_robustness_pareto.py`](make_fig3_robustness_pareto.py) | **Figure 3 (`fig3_robustness_pareto.pdf`)** — 3-seed robustness under 1.0% noise / 4.80 kg OOD and 20 Hz energy Pareto frontier. |
| [`make_fig4_nullspace.py`](make_fig4_nullspace.py) | **Figure 4 (`fig4_nullspace.pdf`)** — $\mathrm{Null}(D_q)$ gauge-invariance sweep ($w_{\mathrm{null}}$) and post-SA force-distortion mechanism. |

## Usage

```bash
./scripts/run_pipeline.sh figures
# or directly:
python scripts/figures/build_all_figs.py
```
