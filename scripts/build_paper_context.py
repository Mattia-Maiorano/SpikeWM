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
        "docs/system_and_architecture.md",
        "Verified system, Unity 6 (6000.5.7f1) PhysX 4 environment, neural + _suppress_sparse_speckle equations, parameter census, and negative ablations",
    ),
    (
        "docs/training_curriculum_and_mppi.md",
        "Verified Phase 0, C6b->F4b contact stabilization & OOD symplectic alignment, synchronized step_grounded + HO2 handover, Latent MPPI cost, and equalized baselines",
    ),
    (
        "docs/benchmarks_evidence_and_replication.md",
        "Verified v0.14.0 SSOT Tables 1-5, N=25 validation selection, N=750 pooled OOD & paired statistics, ALIF vs ANN-Rate mechanism, forensic decomposition, and replication runbook",
    ),
    (
        "results/spwm_v0_12_4_train_m1/config.yaml",
        "Exact hyperparameters used for the Phase 1 (train_m1) base warmup run",
    ),
    (
        "results/spwm_v0_12_4_train_representation/config.yaml",
        "Exact hyperparameters used for the Phase 0 (train_representation) run",
    ),
]

# Section 2 holds the deduplicated, array-pruned 3-seed v0.14.0 Unity PhysX 4 & SSOT benchmark data.
SECTION_2_BENCHMARK_FILES: list[tuple[str, str]] = [
    (
        "results/unity_pil/unity_pil_summary.json",
        "Authoritative v0.14.0 3-seed Unity PhysX 4 PIL Tables 2, 3, and 4 + Oracle/BC benchmarks ([3600, 3649])",
    ),
    (
        "results/unity_pil/val_checkpoint_selection.json",
        "Equalized N=25 Unity PhysX 4 validation-split ([3200, 3224]) selection across all 42 candidate checkpoints",
    ),
    (
        "results/unity_pil/paired_significance_tests.json",
        "Pooled N=150 Exact McNemar & 10,000-bootstrap Wilcoxon tests across Table 2 and all 5 Table 4 conditions",
    ),
    (
        "results/spwm_v0_12_4_train_m1/comparative_metrics_v0_12_4.json",
        "Table 1 N=400 open-loop horizon metrics (H in {1, 5, 10, 25, 50, 100}) across SPWM, ANN-Rate, Continuous RSSM, Equalized Deep GRU (3 seeds each), and Continuous ConvLSTM (Seed 42) [100-step curve arrays pruned]",
    ),
    (
        "results/spwm_v0_12_4_train_m1/contact_stabilization_metrics.json",
        "Seed 42 C6b->F4b contact stabilization parity (max_phase0_weight_diff=0.0, ALIF firing rate, offline val metrics)",
    ),
    (
        "results/multiseed/seed_101_m1/contact_stabilization_metrics.json",
        "Seed 101 C6b->F4b contact stabilization parity and offline validation metrics",
    ),
    (
        "results/multiseed/seed_2024_m1/contact_stabilization_metrics.json",
        "Seed 2024 C6b->F4b contact stabilization parity and offline validation metrics",
    ),
    (
        "results/ann_ablation/seed_42_m1/contact_stabilization_metrics.json",
        "ANN-Rate Seed 42 C6b->F4b contact stabilization parity (max_phase0_weight_diff=0.0, mean rate, offline val metrics)",
    ),
    (
        "results/ann_ablation/seed_101_m1/contact_stabilization_metrics.json",
        "ANN-Rate Seed 101 C6b->F4b contact stabilization parity and offline validation metrics",
    ),
    (
        "results/ann_ablation/seed_2024_m1/contact_stabilization_metrics.json",
        "ANN-Rate Seed 2024 C6b->F4b contact stabilization parity and offline validation metrics",
    ),
    (
        "results/diagnostics/alif_vs_ann_mechanism.json",
        "v0.14.0 Seed 42 ALIF (gamma=0.18) vs LIF (gamma=0.0) vs ANN-Rate offline noise masking & Unity PIL closed-loop ablation",
    ),
    (
        "results/ann_ablation/tuning_audit_seed42/audit_summary.json",
        "Seed 42 3x3 ANN-Rate hyperparameter sensitivity audit vs canonical 160+240 schedule",
    ),
    (
        "results/unity_pil/training_budget_parity.json",
        "3-seed training epochs, gradient steps, wall-clock hours, and parameter count parity across architectures",
    ),
    (
        "results/ssot_eval_metrics.json",
        "3-seed ALIF standby core vs end-to-end closed-loop energy summary [unity_physx4_pil duplicates & curve arrays pruned]",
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
    "phase0_val_loss_curve",
    "phase1_to_4_val_loss_curve",
    "val_loss_curve",
    "ContinuousRateMemory_forward_source",
    "ContinuousRateDynamics_step_source",
    "test_episode_ids",
    "validation_episode_ids",
}


class _TupleSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader supporting !!python/tuple tags."""


def _construct_python_tuple(loader: yaml.SafeLoader, node: yaml.SequenceNode) -> list[Any]:
    return loader.construct_sequence(node)


_TupleSafeLoader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_python_tuple)


def _prune_data(rel_path: str, data: Any) -> Any:
    """Prune raw 100-step curve arrays, per-episode trial dumps, and cross-file duplicate subtrees."""
    if rel_path == "results/ssot_eval_metrics.json" and isinstance(data, dict):
        cfv = data["corl_final_verification"]
        pruned_ssot: dict[str, Any] = {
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
        "# PAPER_CONTEXT — SPWM-v0.14.1 Complete Architecture, Unity PhysX 4 PIL & SSOT Benchmark Context\n",
        "> Compact, zero-truncation compilation of all verified v0.14.1 architecture/training/world documentation, configuration YAMLs, and 3-seed SSOT benchmark JSONs.\n",
        "> Ordered with **Section 1 (Architecture, C6b->F4b Training, World Physics & Config YAMLs)** first and **Section 2 (Deduplicated 3-Seed v0.14.1 SSOT Benchmarks)** second so the entire document fits cleanly inside a single context window.\n\n",
        "## 0. Authoritative Guardrails for Paper Writing (Read First)\n\n",
        "1. **Lead Strictly with Synchronous Unity `6000.5.7f1` PhysX 4 PIL (`--unity-pil`, Seeds `42, 101, 2024`, `v0.14.1` Equalized `N=25` Validation Selection `[3200, 3224]` & Full `C6b->F4b` M1 Parity):**\n",
        "   - **Validation Selection (`[3200, 3224]`, 42 candidate checkpoints):** SPWM (`C6b->F4b`) achieves **`77.3 ± 2.3%`** (`model` `76.0%`, `checkpoint_phase_4` `80.0%`, `model` `76.0%`) with `0.00e+00` frozen Phase 0 drift, vs `Deep GRU 45.3 ± 10.1%`, `ANN-Rate (C6b->F4b) 44.0 ± 4.0%` (`checkpoint_phase_4` `44.0%`, `checkpoint_phase_4` `48.0%`, `checkpoint_phase_3` `40.0%`), and `Continuous RSSM 20.0 ± 4.0%`.\n",
        "   - **Headline Closed-Loop Unity-PIL Nominal (`50` unseen test episodes `[3600, 3649]`, $t \\ge t_c$, 3D `EventCameraLogDiff.compute`):** **`SPWM Stage 4b (HO2 Residual-Gated)`** (`57.3 ± 6.1%`, `0.64 ± 0.07 cm` min error, `1.80 ± 0.45 cm` terminal error, `23.5 ms/step`, `83.3%` episodes / `40.0%` $\\phi_t=1$ steps with live `w_t > 0`) vs. `SPWM Stage 4a` ($w_t \\equiv 0$, `51.3 ± 7.0%`, `0.69 cm` min `Wilcoxon p=0.0277`, `2.03 cm` term `p=2.53e-04`), `Deep GRU (Residual-Gated)` (`44.0 ± 8.7%`, `+13.3 pp`, McNemar `p=0.0105`, Min `p=1.08e-14`, Term `p=0.0144`, `40.6 ms/step`), `Deep GRU (Open-Loop, w_t=0)` (`56.7 ± 10.3%`, `+0.7 pp`, McNemar `p=1.0`, Min `0.64 vs 1.10 cm` Wilcoxon `p=7.93e-12`, Term `1.80 vs 1.94 cm` `p=0.7662`), `ANN-Rate (C6b->F4b, Res.-Gated)` (`24.7 ± 10.1%`, `+32.7 pp`, McNemar `p=1.38e-09`, Min `0.64 vs 0.79 cm` `p=8.57e-05`, Term `1.80 vs 2.36 cm` `p=4.31e-06`; pre-`C6b->F4b` DAgger `ANN-Rate` `42.0 ± 10.4%`, `1.13 cm` min, `2.34 cm` term), `Continuous RSSM (Res.-Gated)` (`9.3 ± 9.2%`, `+48.0 pp`, `p=2.76e-18`), Privileged Oracle (`44.0%`), and Reactive BC (`0.0%`).\n",
        "   - **Zero-Shot Unity-PIL Robustness (`N=750` Pooled Table 4 + `N=150` per Condition):** Across all 5 conditions (`Nominal`, `1.0% Noise`, `4.80 kg Payload`, `0.80x Friction`, `1.20x Friction`), **`SPWM Stage 4b` (`52.40%`)** outperforms `Deep GRU (Open-Loop, w_t=0)` (`48.80%`, `+3.60 pp`, `132/105`, Exact McNemar `p=0.0910`, Min `0.668 vs 1.307 cm` Wilcoxon `p=1.75e-62`, Term `1.790 vs 2.076 cm` `p=0.00112`), `Deep GRU (Residual-Gated)` (`36.13%`, `+16.27 pp`, Exact McNemar `p=8.34e-14`, Min `p=3.58e-68`, Term `p=4.99e-13`), `ANN-Rate (C6b->F4b, Res.-Gated)` (`27.07%`, `+25.33 pp`, `p=2.40e-29`, Min `0.668 vs 0.816 cm` `p=1.33e-16`, Term `1.790 vs 2.491 cm` `p=6.01e-33`), and `SPWM Stage 4a` (`47.20%`, `+5.20 pp`, `p=0.00557`). Under `1.0%` sensory noise (`_suppress_sparse_speckle`), `SPWM Stage 4b` achieves **`59.3 ± 8.1%`** vs `Deep GRU (Open-Loop) 43.3%` (`+16.0 pp`, `p=0.00369`), `Deep GRU (Res.-Gated) 35.3%` (`+24.0 pp`, `p=1.01e-05`), and `ANN-Rate (C6b->F4b) 29.3%` (`+30.0 pp`, `p=2.42e-07`).\n",
        "   - **Table 1 Open-Loop SSOT (`N=400`, `[3600, 3999]`, `t_start=4`) & 3-Seed ALIF Energy:** `SPWM` achieves `0.00616 ± 0.00048` `H=10` Vel MSE (`3.0×` lower than `Deep GRU` `0.01852`), **`0.00523 ± 0.00029`** `H=100` Vel MSE (`16.7×` lower than `Deep GRU` `0.08716` and lower than `ANN-Rate (C6b->F4b)` `0.00577 ± 0.00036`), and **`0.06038 ± 0.00301`** overall L2 (vs `ANN-Rate (C6b->F4b)` `0.06087 ± 0.00192`). Firing rate **`12.15 ± 0.19%`** (`12.27% / 12.26% / 11.93%`), **`8,150 ± 129 SOPs/step`**, Loihi-2 standby core **`12.22 ± 0.19 nJ/step`** (**`0.244 ± 0.004 mW`** @ `20 Hz`, **`4.94 ± 0.08×`** vs Orin `60.36 nJ`), `1.219 GMACs`, full E2E **`1.0979 mJ/step`** (`21.96 mW`).\n",
        "2. **Strict Best-Per-Metric Table Bolding & Parity Candor:**\n",
        "   - Always report both `Deep GRU (Residual-Gated)` and `Deep GRU (Open-Loop, w_t=0)` transparently across Table 2 and Table 4, and report both `ANN-Rate (C6b->F4b)` and pre-stabilization `ANN-Rate`. Bold only the true best mean value in each column.\n\n",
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
