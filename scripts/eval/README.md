# `scripts/eval/` — Paper Table Evaluation & Statistical Analysis

Self-contained evaluation scripts mapped 1-to-1 to the paper's tables and mechanistic diagnostics.

| Script | Paper Table(s) | Unity Needed? | Description |
| :--- | :---: | :---: | :--- |
| [`eval_table3_open_loop.py`](eval_table3_open_loop.py) | **Table 3** | No | Multi-horizon open-loop rollout MSE ($H \in \{1, 10, 50, 100\}$) on held-out `Test [3600, 3999]` ($N = 400$) across 3 seeds (`42, 101, 2024`). |
| [`eval_table4_ood_480kg.py`](eval_table4_ood_480kg.py) | **Table 4** | **Yes** | Zero-shot `4.80 kg` out-of-distribution payload mass PIL evaluation on `Test [3600, 3699]`. |
| [`eval_table7_table8_ablations.py`](eval_table7_table8_ablations.py) | **Tables 7 & 8** | Table 7: **Yes**<br>Table 8: No | Reproduces Table 7 (Seed-42 `Val [3200, 3249]` $N = 50$ $w_{\mathrm{null}} \in \{0.0, 0.5, 0.75, 1.0, 2.0\}$ & gain-anchoring sweep) and Table 8 (3-seed post-SA autograd Jacobian & $\mathrm{Null}(D_q)$ force distortion at $t_c + 6$, $N = 16$). |
| [`eval_table11_stats_and_forensics.py`](eval_table11_stats_and_forensics.py) | **Table 11** & Failure Analysis | No | Exact two-sided McNemar tests, paired Wilcoxon signed-rank tests, 10,000-resample 95% bootstrap CIs across all 5 PIL suites ($N = 300$), and `SpikeWM` nominal failure-mode forensics. |

All scripts are invoked automatically via `./scripts/run_pipeline.sh eval-pil`, `eval-offline`, and `eval-ablations`.
