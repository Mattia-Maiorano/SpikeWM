#!/usr/bin/env python3
"""Build a compact, zero-truncation, trap-free PAPER_CONTEXT.md from SSOT docs and metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "PAPER_CONTEXT.md"

# Put Architecture, Training, Environment, and Config YAMLs FIRST so that Section 3 (Method)
# and Section 4 (Experimental Setup) are guaranteed to sit at the top of any context window.
SECTION_1_DOCS_AND_CONFIGS: list[tuple[str, str]] = [
    (
        "docs_verified/README.md",
        "Verified master overview, grounded PIL benchmarks, 3-seed validation, and documentation index",
    ),
    (
        "docs_verified/01_SYSTEM_AND_ARCHITECTURE.md",
        "Verified system, Unity 6 (6000.5.7f1) PhysX 4 environment, Python 100 Hz PIL ArticulatedArmPhysicsStepper ODE, neural equations, parameter census, and negative ablations",
    ),
    (
        "docs_verified/02_TRAINING_CURRICULUM_AND_MPPI.md",
        "Verified Phase 0 & Phase 1 loss formulations, 2-phase/4-latch curriculum, FK residual handover gate equation, Latent MPPI cost formulation, and equalized baseline training regimes",
    ),
    (
        "docs_verified/03_BENCHMARKS_EVIDENCE_AND_REPLICATION.md",
        "Verified SSOT Tables 1–5, residual-gated baseline fairness, 3-seed 6-row ablation, neuromorphic standby vs. E2E energy framing, forensic decomposition, and replication commands",
    ),
    (
        "results/spwm_v0_12_4_train_m1/config.yaml",
        "Exact hyperparameters used for the v0.12.4 Phase 1 (train_m1) run",
    ),
    (
        "results/spwm_v0_12_4_train_representation/config.yaml",
        "Exact hyperparameters used for the v0.12.4 Phase 0 (train_representation) run",
    ),
]

# Section 2 holds the deduplicated, array-pruned 3-seed SSOT benchmark data and LaTeX tables.
SECTION_2_BENCHMARK_FILES: list[tuple[str, str]] = [
    (
        "results/corl_final_benchmark_summary.md",
        "Final grounded 3-seed, 50-episode PIL, 6-row disentangled ablation, equalized baselines, 3-model robustness, and energy summary + publication-ready LaTeX tables (Tables 1–5)",
    ),
    (
        "results/multiseed/multiseed_metrics.json",
        "Master 3-seed (42, 101, 2024) SSOT aggregate & per-seed metrics: open-loop horizons, 50-ep PIL (open-loop, ungated, residual-gated), 6-row disentangled ablation, 3-model PIL robustness (SPWM N=25 Val-Sel, ANN-Rate, Deep GRU), baseline training budgets, and 3-seed Loihi-2/Orin energy summary",
    ),
    (
        "results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json",
        "Table 1 N=400 open-loop horizon metrics (H in {1, 5, 10, 25, 50, 100}) across SPWM, ANN-Rate, Continuous RSSM, Equalized Deep GRU (3 seeds each), and Continuous ConvLSTM (Seed 42) [100-step raw curve arrays pruned]",
    ),
    (
        "results/diagnostics/forensic_rssm_gru_failure.json",
        "Forensic 150-episode failure-mode decomposition (3 seeds x 50 episodes) of Continuous RSSM, equalized Deep GRU, ANN-Rate, and SPWM (N=25 Val-Sel) across Un-Gated Online (w_t=1.0) and Residual-Gated Online PIL regimes",
    ),
    (
        "results/diagnostics/spwm_seed_variance_audit.json",
        "3-seed SPWM internal module convergence audit on full N=400 test split (||W_u||_2 spectral/Frobenius norms, gate_scale distribution, 12.15 +- 0.19% ALIF spike rate, <= 2.34% silent, 0.0% hyperactive fractions, and PIL handover trigger rates) [histogram arrays pruned]",
    ),
    (
        "results/baselines/classical_and_bc_pil/classical_bc_pil_metrics.json",
        "50-episode PIL benchmarks for Privileged State-Oracle Jacobian-IK + PD (96.0%) and Reactive BC (0.0%)",
    ),
    (
        "results/robustness_benchmark/robustness_metrics.json",
        "7-condition N=400 open-loop sensor perturbation suite (threshold shift, background activity noise, refractory dropout) and Seed 42 (Latch Phase 4) 50-episode PIL robustness breakdown by elevation and mass tier",
    ),
    (
        "results/ssot_eval_metrics.json",
        "Open-loop vs. unconditional phasic handover summary scalars (0.1115 vs 0.1482 rad), 15-checkpoint N=25 validation selection matrix ([3200, 3224]), validation handover threshold sweep (tau in {0.026, 0.020, 0.015} m), and 3-seed standby vs. E2E energy breakdown [100-step curve arrays and duplicate tables pruned]",
    ),
]

# Keys holding long raw per-step arrays or redundant per-trial training logs that bloat context windows.
PRUNED_ARRAY_KEYS: set[str] = {
    "curve_l2_mean",
    "curve_l2_q25",
    "curve_l2_q75",
    "open_curve_mean",
    "open_curve_q25",
    "open_curve_q75",
    "handover_curve_mean",
    "handover_curve_q25",
    "handover_curve_q75",
    "histogram_counts",
    "histogram_bin_edges",
    "step_errors_cm",
    "step_error_profile_around_tc",
    "episodes",
    "evaluations_history",
}


class _TupleSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader supporting !!python/tuple tags."""


def _construct_python_tuple(loader: yaml.SafeLoader, node: yaml.SequenceNode) -> list[Any]:
    return loader.construct_sequence(node)


_TupleSafeLoader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_python_tuple)


def _prune_data(rel_path: str, data: Any) -> Any:
    """Prune raw 100-step curve arrays, per-episode trial dumps, and cross-file duplicate subtrees."""
    if rel_path == "results/ssot_eval_metrics.json" and isinstance(data, dict):
        # Keep unique top-level scalars + key horizons from open_curve_mean/handover_curve_mean
        open_c = data["open_curve_mean"]
        hand_c = data["handover_curve_mean"]
        cfv = data["corl_final_verification"]
        pruned_ssot: dict[str, Any] = {
            "n_test": data["n_test"],
            "horizon": data["horizon"],
            "mean_spike_rate_seed42": data["mean_spike_rate"],
            "open_overall_l2_mean_rad": data["open_overall_mean"],
            "open_h100_l2_mean_rad": data["open_h100_mean"],
            "unconditional_phasic_handover_overall_l2_mean_rad": data["handover_overall_mean"],
            "open_vs_unconditional_handover_l2_rad_at_horizons": {
                f"h={h}": {
                    "open_loop_l2_rad": round(float(open_c[h - 1]), 5),
                    "unconditional_handover_l2_rad": round(float(hand_c[h - 1]), 5),
                }
                for h in (1, 5, 10, 25, 50, 80, 100)
            },
            "val25_checkpoint_selection": cfv["val25_checkpoint_selection"],
            "val_handover_threshold_sweep": cfv["val_handover_threshold_sweep"],
            "energy_summary": cfv["energy_summary"],
        }
        return pruned_ssot

    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for k, v in data.items():
            if k in PRUNED_ARRAY_KEYS:
                continue
            out[k] = _prune_data(rel_path, v)
        return out
    if isinstance(data, list):
        return [_prune_data(rel_path, x) for x in data]
    return data


def _is_primitive(val: Any) -> bool:
    return val is None or isinstance(val, (str, int, float, bool))


def _is_primitive_list(val: Any) -> bool:
    return isinstance(val, list) and all(_is_primitive(x) for x in val)


def _format_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, str):
        cleaned = val.replace("\r\n", "\n").replace("\n", "\\n").replace("|", "\\|")
        return cleaned
    raise TypeError(f"Expected scalar value, got {type(val).__name__}")


def _format_inline(val: Any) -> str:
    if _is_primitive(val):
        return _format_scalar(val)
    if isinstance(val, list):
        return "[" + ",".join(_format_inline(x) for x in val) + "]"
    if isinstance(val, dict):
        items = [f"{k}:{_format_inline(v)}" for k, v in val.items()]
        return "{" + ",".join(items) + "}"
    raise TypeError(f"Unsupported type for inline formatting: {type(val).__name__}")


def _is_flat_dict(val: Any) -> bool:
    if not isinstance(val, dict) or not val:
        return False
    return all(_is_primitive(v) or _is_primitive_list(v) and len(v) <= 8 for v in val.values())


def _homogeneous_dict_keys(items: list[Any]) -> list[str] | None:
    if not items or not all(isinstance(x, dict) for x in items):
        return None
    keys: list[str] = []
    seen: set[str] = set()
    for item in items:
        for k in item:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def _can_render_as_table(items: list[Any]) -> list[str] | None:
    keys = _homogeneous_dict_keys(items)
    if keys is None or len(items) < 2:
        return None
    for item in items:
        for k in keys:
            if k in item:
                v = item[k]
                if isinstance(v, dict) and not _is_flat_dict(v):
                    return None
                if isinstance(v, list) and not _is_primitive_list(v):
                    return None
    return keys


def _render_table(keys: list[str], rows: list[dict[str, Any]], indent: str = "") -> list[str]:
    lines = [
        indent + "|" + "|".join(keys) + "|",
        indent + "|" + "|".join("---" for _ in keys) + "|",
    ]
    for row in rows:
        cells = [_format_inline(row[k]) if k in row else "" for k in keys]
        lines.append(indent + "|" + "|".join(cells) + "|")
    return lines


def _render_structured(data: Any, indent_level: int = 0) -> list[str]:
    indent = "  " * indent_level
    lines: list[str] = []

    if isinstance(data, dict):
        for k, v in data.items():
            if _is_primitive(v):
                lines.append(f"{indent}{k}: {_format_scalar(v)}")
            elif _is_primitive_list(v):
                lines.append(f"{indent}{k}: {_format_inline(v)}")
            elif isinstance(v, dict):
                if _is_flat_dict(v) and len(_format_inline(v)) <= 160:
                    lines.append(f"{indent}{k}: {_format_inline(v)}")
                else:
                    lines.append(f"{indent}{k}:")
                    lines.extend(_render_structured(v, indent_level + 1))
            elif isinstance(v, list):
                table_keys = _can_render_as_table(v)
                if table_keys is not None:
                    lines.append(f"{indent}{k} ({len(v)} rows):")
                    lines.extend(_render_table(table_keys, v, indent=indent + "  "))
                else:
                    lines.append(f"{indent}{k} ({len(v)} items):")
                    for idx, item in enumerate(v):
                        if _is_primitive(item) or _is_primitive_list(item):
                            lines.append(f"{indent}  - {_format_inline(item)}")
                        else:
                            lines.append(f"{indent}  - [{idx}]")
                            lines.extend(_render_structured(item, indent_level + 2))
            else:
                raise TypeError(f"Unsupported value type for key {k}: {type(v).__name__}")
        return lines

    if isinstance(data, list):
        table_keys = _can_render_as_table(data)
        if table_keys is not None:
            lines.extend(_render_table(table_keys, data, indent=indent))
            return lines
        for idx, item in enumerate(data):
            if _is_primitive(item) or _is_primitive_list(item):
                lines.append(f"{indent}- {_format_inline(item)}")
            else:
                lines.append(f"{indent}- [{idx}]")
                lines.extend(_render_structured(item, indent_level + 1))
        return lines

    lines.append(f"{indent}{_format_scalar(data)}")
    return lines


def _compact_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip() + "\n"


def _render_file_block(rel_path: str, desc: str) -> tuple[str, int, int]:
    full_path = REPO_ROOT / rel_path
    if not full_path.exists():
        raise FileNotFoundError(f"Required source file missing: {full_path}")

    raw_text = full_path.read_text(encoding="utf-8")
    raw_bytes = len(raw_text.encode("utf-8"))

    header = f"### `{rel_path}`\n> {desc}\n\n"
    suffix = full_path.suffix.lower()

    if suffix == ".md":
        body = _compact_markdown(raw_text)
        rendered = header + body
    elif suffix == ".json":
        data = _prune_data(rel_path, json.loads(raw_text))
        body = "\n".join(_render_structured(data)) + "\n"
        rendered = header + "```yaml\n" + body + "```\n"
    elif suffix in (".yaml", ".yml"):
        data = yaml.load(raw_text, Loader=_TupleSafeLoader)
        body = "\n".join(_render_structured(data)) + "\n"
        rendered = header + "```yaml\n" + body + "```\n"
    else:
        raise ValueError(f"Unsupported file extension {suffix} for {rel_path}")

    return rendered, raw_bytes, len(rendered.encode("utf-8"))


def build_paper_context() -> None:
    parts: list[str] = [
        "# PAPER_CONTEXT — SPWM-v0.12.4 Complete Architecture, Training, Config & SSOT Benchmark Context\n",
        "> Compact, zero-truncation compilation of all verified architecture/training/world documentation, configuration YAMLs, and 3-seed SSOT benchmark JSONs/LaTeX tables.\n",
        "> Ordered with **Section 1 (Architecture, Training, World Physics & Config YAMLs)** first and **Section 2 (Deduplicated 3-Seed SSOT Benchmarks & LaTeX Tables)** second so the entire document fits comfortably inside a single context window.\n\n",
        "## 0. Authoritative Guardrails for Paper Writing (Read First)\n\n",
        "1. **Lead Strictly with 3-Seed `mean ± std` (`Seeds 42, 101, 2024`):**\n",
        "   - **Headline Closed-Loop PIL Grasp Success (`50` unseen test episodes `[3600, 3649]`, $t \\ge t_c$):** SPWM ($N=25$ validation-selected checkpoints from `[3200, 3224]`): **`60.7 ± 2.3%`** (`58.0% / 62.0% / 62.0%`), min error **`0.88 ± 0.11 cm`**, terminal error **`2.01 ± 0.12 cm`**, 2-thread CPU latency **`26.6 ms/step`**. (Original $N=6$ Tier-2 selection is **`58.0 ± 27.1%`**, reported only to contrast small-sample validation variance).\n",
        "   - **3-Seed ALIF Energy & Sparsity SSOT (`N=400` test split `[3600, 3999]`):** Firing rate **`12.15 ± 0.19%`** (`12.27% / 12.26% / 11.93%`), **`8,150 ± 129 SOPs/step`**, Loihi-2 standby core energy **`12.22 ± 0.19 nJ/step`** (**`0.244 ± 0.004 mW`** @ `20 Hz`, **`4.94 ± 0.08×`** vs. Orin GPU core `60.36 nJ/step`), full E2E closed-loop step energy **`1.0979 mJ/step`** (`21.96 mW`, matching `ANN-Rate`). Do **not** use single-seed Seed-42 energy (`12.34 nJ`, `4.89×`) or single-batch training-loop Tier-2 validation numbers (`100%` on $N=6$, `16.89%` spike rate) as headline test metrics.\n",
        "2. **CPU Wall-Clock Latency vs. GPU Rollout MACs (Do Not Conflate):**\n",
        "   - All PIL latencies in Table 2 (`26.6 ms/step` for SPWM vs. `57.7 ms/step` for Equalized Deep GRU and `46.5 ms/step` for Continuous RSSM) are **2-thread CPU wall-clock measurements**, whereas Table 5 models **Jetson Orin GPU** energy (`1.219 GMACs` vs. `1.942 GMACs` and `2.358 GMACs` across $7,680$ batched MPPI rollouts/step). Frame SPWM's advantage over Deep GRU strictly as a **`2.17×` 2-thread CPU wall-clock planning speedup** and a **`1.59×` reduction in batched MPPI rollout MACs / E2E energy**.\n",
        "3. **Strict Best-Per-Metric Table Bolding:**\n",
        "   - In Table 2 and Table 4, Equalized Deep GRU (Residual-Gated) achieves the highest in-distribution nominal (`76.7 ± 5.0%`) and `1.0%` sensory-noise (`74.7 ± 3.1%`) grasp success and lowest terminal error (`1.90 cm` / `1.85 cm`), while SPWM achieves the lowest minimum placement error (`0.88 cm` / `0.92 cm`) and **dominates all three zero-shot physical OOD shifts** (`44.7 ± 13.3%` vs. `23.3 ± 12.9%` at `4.80 kg` payload; `52.7 ± 13.3%` vs. `26.7 ± 23.9%` at `0.80×` friction; `48.0 ± 19.3%` vs. `30.0 ± 15.1%` at `1.20×` friction — where Deep GRU collapses by `-60.9%` to `-69.6%` relative). Bold only the true best value in every column/row.\n",
        "4. **Keep Manuscript Prose Clean of Internal File/Env Artifacts:**\n",
        "   - In manuscript prose and LaTeX captions, refer to curriculum checkpoints by their algorithmic names (**Tier-2 Val-Best (EMA)**, **Latch Phase 1 (Warmup)**, **Latch Phase 2 (Sensory Fade-Out)**, **Latch Phase 3 (AR(1) Noise Ramp)**, **Latch Phase 4 (DAgger Fine-Tuning)**) and refer to CPU timing as **2-thread CPU wall-clock latency** rather than raw `.pt` filenames or shell environment variables.\n\n",
        "---\n\n",
        "## 1. Architecture, Training Curriculum, World Physics & Configuration YAMLs\n\n",
    ]

    total_raw_bytes = 0
    for rel_path, desc in SECTION_1_DOCS_AND_CONFIGS:
        block, raw_b, out_b = _render_file_block(rel_path, desc)
        total_raw_bytes += raw_b
        parts.append(block + "\n")
        print(f"  [Sec 1] {rel_path}: {raw_b:,} B -> {out_b:,} B ({100.0 * out_b / raw_b:.1f}%)")

    parts.append("## 2. Deduplicated 3-Seed SSOT Benchmarks & Publication-Ready LaTeX Tables\n\n")
    for rel_path, desc in SECTION_2_BENCHMARK_FILES:
        block, raw_b, out_b = _render_file_block(rel_path, desc)
        total_raw_bytes += raw_b
        parts.append(block + "\n")
        print(f"  [Sec 2] {rel_path}: {raw_b:,} B -> {out_b:,} B ({100.0 * out_b / raw_b:.1f}%)")

    output_text = "".join(parts)
    OUTPUT_PATH.write_text(output_text, encoding="utf-8")
    total_out_bytes = len(output_text.encode("utf-8"))
    print(
        f"\nWrote {OUTPUT_PATH} ({total_out_bytes:,} B vs {total_raw_bytes:,} B raw; "
        f"{100.0 * (1.0 - total_out_bytes / total_raw_bytes):.1f}% reduction)"
    )


if __name__ == "__main__":
    build_paper_context()
