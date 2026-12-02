"""Generate consolidated RESULTS_v0.16.2_PARITY.md from Stage 1, Stage 2, and Stage 4 JSONs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PARITY = ROOT / "results/v0.16.2_parity"
INSP = ROOT / "results/v0.16.2_inspection"


def _extract_metrics(json_path: Path) -> Dict[str, float]:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    m = d["overall_metrics"]
    eps = d.get("episodes", d.get("per_episode_results", []))
    if eps and "final_rot_error_rad" in eps[0]:
        rot = float(np.nanmean([e.get("final_rot_error_rad", np.nan) for e in eps]))
    else:
        rot = float(m.get("final_rot_error_rad", np.nan))
    return {
        "succ": float(m["grasp_success_rate_pct"]),
        "latch": float(m.get("prox_attach_rate_pct", np.nan)),
        "min_cm": float(m["terminal_placement_accuracy_cm"]),
        "term_cm": float(m["terminal_error_cm"]),
        "rot_rad": rot,
        "flips": float(m["mean_direction_flips"]),
        "lat_ms": float(m.get("mppi_inference_latency_ms", np.nan)),
    }


def _fmt_ms(vals: List[float], fmt: str = ".2f") -> str:
    arr = np.array([v for v in vals if not np.isnan(v)], dtype=float)
    if arr.size == 0:
        return "—"
    return f"{arr.mean():{fmt}} ± {arr.std(ddof=0):{fmt}}"


def main() -> None:
    lines: List[str] = []
    lines.append("# SPWM-v0.16.2 Parity Evaluation Report (`Test [3600, 3699]`, 3 Seeds × 4 Architectures)")
    lines.append("")
    lines.append("**Recipe (`ContactStabilizationConfig.v0_16_2`):**")
    lines.append("- Self-referenced pre-F4b Jacobian anchor at `t_c + 6` (`anchor_ratio = 0.95`, `f4b_w_gain_floor = 8.0`, `stream_a_w_floor = 0.40`, `f4b_stream_a_w_start = 0.40`).")
    lines.append("- $\\text{Null}(D_q)$ gauge-invariance regularizer $\\mathcal{L}_{\\text{null}}$ (`w_null = 2.0`, `eps ~ Uniform(1.5, 2.5)`, `n_samples = 32`) applied across `C6b -> F4b`.")
    lines.append("- Split hygiene: `ClosedLoopBuffer` in `train.py` and `train_baselines.py` samples strictly from `Train [0, 3199]`; validation selection strictly on `Val [3200, 3599]`; held-out `Test [3600, 3699]` evaluated once in Stage 4.")
    lines.append("")

    # Stage 1 Table
    lines.append("## Stage 1 — `w_null` Sweep on `Val [3200, 3249]` (`N=50`, Seed 42)")
    lines.append("")
    lines.append("| Variant | `31_nom` Succ (`Term`, `Flips`) | `1.0% Noise FOFF` Succ (`Term`) | `4.80 kg OOD` Succ (`Term`) | `100_all` `EE@104` (`Rot`, `Flips`) | `100_window` `EE@104` (`Succ`, `Flips`) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    s1_rows = [
        ("`w_null = 0.50`", INSP / "eval_exp3_wnull_050"),
        ("`w_null = 0.75`", INSP / "eval_exp3_wnull_075"),
        ("`w_null = 1.00`", INSP / "eval_exp3_wnull_100"),
        ("**`w_null = 2.00` (Winner)**", INSP / "eval_exp3_combined"),
    ]
    for lbl, base in s1_rows:
        m31 = _extract_metrics(base / "31_nominal/mppi_benchmark_metrics.json")
        mn = _extract_metrics(base / "noise1pct_foff/mppi_benchmark_metrics.json")
        ood_p = base / "ood_480kg/ood_480kg_metrics.json"
        if not ood_p.is_file():
            ood_p = base / "ood_480kg/mppi_benchmark_metrics.json"
        mo = _extract_metrics(ood_p)
        m100a = _extract_metrics(base / "100_all/mppi_benchmark_metrics.json")
        m100w = _extract_metrics(base / "100_window/mppi_benchmark_metrics.json")
        lines.append(
            f"| {lbl} | {m31['succ']:.1f}% ({m31['term_cm']:.2f} cm, {m31['flips']:.1f}) | "
            f"{mn['succ']:.1f}% ({mn['term_cm']:.2f} cm) | {mo['succ']:.1f}% ({mo['term_cm']:.2f} cm) | "
            f"{m100a['term_cm']:.2f} cm ({m100a['rot_rad']:.4f}, {m100a['flips']:.1f}) | "
            f"{m100w['term_cm']:.2f} cm ({m100w['succ']:.1f}%, {m100w['flips']:.1f}) |"
        )
    lines.append("")

    # Stage 2 Table
    lines.append("## Stage 2 — End-to-End `SPWM` Seed 42 (`50 ep C6b -> 30 ep F4b`) Val `[3200, 3249]` Verification")
    lines.append("")
    lines.append("| Suite (`Val [3200, 3249]`, `N=50`) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    s2_base = PARITY / "val_check_spwm_seed42"
    for suite in ["31_nominal", "noise1pct_foff", "ood_480kg", "100_all", "100_window"]:
        m = _extract_metrics(s2_base / suite / "mppi_benchmark_metrics.json")
        lines.append(
            f"| `{suite}` | {m['succ']:.1f}% | {m['latch']:.1f}% | {m['min_cm']:.2f} | "
            f"{m['term_cm']:.2f} | {m['rot_rad']:.4f} | {m['flips']:.1f} | {m['lat_ms']:.1f} |"
        )
    lines.append("")

    # Stage 4 Held-Out Test Table
    lines.append("## Stage 4 — Held-Out `Test [3600, 3699]` (`N=100`, Mean ± Std across Seeds `42, 101, 2024`)")
    lines.append("")
    archs = [
        ("SPWM (`v0.16.2`)", "spwm"),
        ("SPWM-LIF (`v0.16.2`)", "spwm_lif"),
        ("ANN-Rate (`v0.16.2`)", "ann_rate"),
        ("DeepGRU (`eq_s`, Train-only buffer)", "deep_gru"),
    ]
    suites = [
        ("31-step Nominal", "31_nominal"),
        ("1.0% Noise (Filter OFF)", "noise1pct_foff"),
        ("31-step 4.80 kg OOD", "ood_480kg"),
        ("100-step (`100_all`)", "100_all"),
        ("100-step (`100_window`)", "100_window"),
    ]
    seeds = [42, 101, 2024]

    for suite_title, suite_key in suites:
        lines.append(f"### {suite_title}")
        lines.append("")
        lines.append("| Architecture (3 seeds) | Succ (%) | Latch (%) | MinErr (cm) | TermErr / EE@104 (cm) | Rot (rad) | Flips | Latency (ms) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arch_title, arch_key in archs:
            ms = []
            for s in seeds:
                p = PARITY / "test_n100" / f"{arch_key}_seed{s}" / suite_key / "mppi_benchmark_metrics.json"
                if p.is_file():
                    ms.append(_extract_metrics(p))
            if not ms:
                lines.append(f"| {arch_title} | — | — | — | — | — | — | — |")
                continue
            lines.append(
                f"| {arch_title} | {_fmt_ms([x['succ'] for x in ms], '.1f')} | "
                f"{_fmt_ms([x['latch'] for x in ms], '.1f')} | "
                f"{_fmt_ms([x['min_cm'] for x in ms], '.2f')} | "
                f"{_fmt_ms([x['term_cm'] for x in ms], '.2f')} | "
                f"{_fmt_ms([x['rot_rad'] for x in ms], '.4f')} | "
                f"{_fmt_ms([x['flips'] for x in ms], '.1f')} | "
                f"{_fmt_ms([x['lat_ms'] for x in ms], '.1f')} |"
            )
        lines.append("")

    # Checkpoint & Raw JSON Index
    lines.append("## Checkpoint & Raw Artifact Index")
    lines.append("")
    for arch_title, arch_key in archs:
        for s in seeds:
            ckpt = (
                PARITY / f"deep_gru_seed{s}/deep_gru/model_best_s.pt"
                if arch_key == "deep_gru"
                else PARITY / f"{arch_key}_seed{s}/checkpoint_phase_4.pt"
            )
            test_dir = PARITY / "test_n100" / f"{arch_key}_seed{s}"
            lines.append(f"- **{arch_title} Seed {s}:** `{ckpt.relative_to(ROOT)}` | Test JSONs: `{test_dir.relative_to(ROOT)}/`")
    lines.append("")

    content = "\n".join(lines)
    (ROOT / "RESULTS_v0.16.2_PARITY.md").write_text(content, encoding="utf-8")
    (PARITY / "RESULTS_v0.16.2_PARITY.md").write_text(content, encoding="utf-8")
    print(f"Wrote {ROOT / 'RESULTS_v0.16.2_PARITY.md'} and {PARITY / 'RESULTS_v0.16.2_PARITY.md'}", flush=True)


if __name__ == "__main__":
    main()
