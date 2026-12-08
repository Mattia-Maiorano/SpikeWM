"""Repository structure, unified pipeline, entrypoint, and documentation contract tests.

Enforces the standalone v1.0.0 repository layout so that every paper table,
figure, demo video, pipeline command, and subfolder README stays in strict sync.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import re
import subprocess
import tomllib

import pytest

from spwm.contracts.version import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_READMES = (
    "README.md",
    "configs/README.md",
    "docs/README.md",
    "experiments/README.md",
    "results/README.md",
    "scripts/README.md",
    "scripts/eval/README.md",
    "scripts/figures/README.md",
    "scripts/video/README.md",
    "sim/README.md",
    "spwm/README.md",
    "tests/README.md",
)

ALL_TRACKED_DOCS = REQUIRED_READMES + (
    "docs/system_and_architecture.md",
    "docs/training_curriculum_and_mppi.md",
    "docs/benchmarks_evidence_and_replication.md",
)

CANONICAL_ENTRYPOINTS = (
    "experiments/training/train.py",
    "experiments/training/train_ann_ablation.py",
    "experiments/training/train_baselines.py",
    "experiments/training/train_m1_contact_stabilization.py",
    "experiments/eval/benchmark_mppi_control.py",
    "experiments/eval/benchmark_classical_and_bc.py",
    "experiments/eval/profile_energy_sops.py",
    "scripts/eval/eval_table3_open_loop.py",
    "scripts/eval/eval_table4_ood_480kg.py",
    "scripts/eval/eval_table7_table8_ablations.py",
    "scripts/eval/eval_table11_stats_and_forensics.py",
    "scripts/figures/build_all_figs.py",
    "scripts/video/generate_demo_videos.py",
    "scripts/scan_fallbacks.py",
)

PRUNED_LEGACY_SCRIPTS = (
    "scripts/run_baselines.sh",
    "scripts/sanity_check_data.py",
    "scripts/generate_supp_videos.py",
    "scripts/eval/eval_table1_ssot.py",
    "scripts/eval/compute_v0162_table2_open_loop.py",
    "scripts/eval/compute_v0162_stats_and_forensics.py",
    "scripts/eval/eval_ood_480kg_parity.py",
    "scripts/figures/make_fig2_n300.py",
    "experiments/export/export_mppi_trajectory.py",
    "experiments/eval/ablation.py",
    "experiments/eval/evaluate.py",
    "experiments/eval/benchmark_robustness_stress_test.py",
    "experiments/training/train_multiseed.py",
)


def test_all_subfolder_readmes_exist_and_have_zero_broken_links() -> None:
    """Every key folder must carry a README.md and all 15 docs must have zero broken relative links."""
    missing = [rel for rel in REQUIRED_READMES if not (REPO_ROOT / rel).is_file()]
    assert not missing, f"Missing required README(s): {missing}"

    broken: list[str] = []
    for rel in ALL_TRACKED_DOCS:
        mf = REPO_ROOT / rel
        text = mf.read_text(encoding="utf-8")
        for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            href = m.group(1)
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean = href.split("#")[0]
            target = (mf.parent / clean).resolve()
            if not target.exists():
                broken.append(f"{rel} -> {href}")
    assert not broken, "Broken relative markdown links:\n" + "\n".join(broken)


def test_unified_pipeline_script_syntax_commands_and_referenced_scripts() -> None:
    """scripts/run_pipeline.sh must pass bash -n, be executable, and reference only existing Python scripts."""
    pipeline = REPO_ROOT / "scripts" / "run_pipeline.sh"
    assert pipeline.is_file(), "Missing scripts/run_pipeline.sh"
    assert os.access(pipeline, os.X_OK), "scripts/run_pipeline.sh must be executable (+x)"

    syntax = subprocess.run(["bash", "-n", str(pipeline)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, f"bash -n failed:\n{syntax.stderr}"

    text = pipeline.read_text(encoding="utf-8")
    for cmd in (
        "verify",
        "sim-data",
        "train-stage1",
        "train-stage2",
        "train",
        "eval-pil",
        "eval-offline",
        "eval-ablations",
        "figures",
        "video",
        "all",
    ):
        assert cmd in text, f"Expected pipeline command '{cmd}' missing from scripts/run_pipeline.sh"

    referenced = sorted(set(re.findall(r"(?:experiments|scripts)/[A-Za-z0-9_./-]+\.py", text)))
    assert referenced, "No Python entrypoints found in scripts/run_pipeline.sh"
    missing_refs = [rel for rel in referenced if not (REPO_ROOT / rel).is_file()]
    assert not missing_refs, f"scripts/run_pipeline.sh references missing script(s): {missing_refs}"


@pytest.mark.parametrize("rel_path", CANONICAL_ENTRYPOINTS)
def test_canonical_entrypoint_exists_and_imports_cleanly(rel_path: str) -> None:
    """Every canonical training, evaluation, figure, video, and hygiene script must exist and import cleanly."""
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"Missing canonical entrypoint: {rel_path}"
    mod_name = rel_path[:-3].replace("/", ".")
    mod = importlib.import_module(mod_name)
    assert mod is not None


def test_pruned_legacy_scripts_stay_deleted() -> None:
    """Superseded pre-refactor scripts must remain deleted so the repository stays clean."""
    present = [rel for rel in PRUNED_LEGACY_SCRIPTS if (REPO_ROOT / rel).exists()]
    assert not present, f"Pruned legacy script(s) reappeared: {present}"


def test_packaging_cli_and_version_alignment() -> None:
    """pyproject.toml must expose spikewm-train (no dead spwm-* CLIs) and align with CITATION.cff on v1.0.0."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts == {"spikewm-train": "experiments.training.train:main"}

    citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'version: "{__version__}"' in citation_text
    assert __version__ == "1.0.0"


def test_all_script_and_experiment_cross_references_exist() -> None:
    """Every scripts/*.py or experiments/*.py path referenced in code must exist on disk."""
    missing: list[str] = []
    for root in (REPO_ROOT / "scripts", REPO_ROOT / "experiments"):
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in {".py", ".sh"}:
                continue
            text = path.read_text(encoding="utf-8")
            for ref in sorted(set(re.findall(r"(?:experiments|scripts)/[A-Za-z0-9_./-]+\.py", text))):
                if not (REPO_ROOT / ref).is_file():
                    missing.append(f"{path.relative_to(REPO_ROOT)} -> {ref}")
    assert not missing, "Broken script cross-references detected:\n" + "\n".join(missing)


def test_all_scripts_and_experiments_use_chronicle_not_print() -> None:
    """All runnable Python scripts under scripts/ and experiments/ must log via chronicle, not raw print()."""
    violations: list[str] = []
    for root in (REPO_ROOT / "scripts", REPO_ROOT / "experiments"):
        for path in sorted(root.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if re.search(r"(?<![A-Za-z0-9_.])print\s*\(", line) and not line.lstrip().startswith("#"):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not violations, "Raw print() calls found in scripts/ or experiments/ (use chronicle):\n" + "\n".join(violations)
