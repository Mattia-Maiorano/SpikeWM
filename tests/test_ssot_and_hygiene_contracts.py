"""
Wide Anti-Stale-Value, SSOT Reconciliation, and Repository Hygiene Contract Suite.

Guards against regressions to any pre-audit behavior, stale number, wrong unit,
hidden default, rubric-leaking visual gate, venue leak, or absolute path.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List

import pytest
import yaml

from spwm.contracts.config import ExperimentConfig
from spwm.models.world_model import SPWM
from spwm.training.contact_stabilization import ContactStabilizationConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
SSOT_PATH = REPO_ROOT / "results" / "final_paper_ssot_n300.json"
LIF_PROVENANCE_PATH = REPO_ROOT / "results" / "cw_sa_uniform" / "spwm_lif_trained_provenance.json"

CANONICAL_MD_FILES = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "system_and_architecture.md",
    REPO_ROOT / "docs" / "training_curriculum_and_mppi.md",
    REPO_ROOT / "docs" / "benchmarks_evidence_and_replication.md",
]


def _load_ssot() -> Dict[str, Any]:
    assert SSOT_PATH.is_file(), f"Sole canonical SSOT missing: {SSOT_PATH}"
    with open(SSOT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_raw_yaml(path: Path) -> Dict[str, Any]:
    class _TupleLoader(yaml.SafeLoader):
        pass

    _TupleLoader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda loader, node: tuple(loader.construct_sequence(node)),
    )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=_TupleLoader)


# ---------------------------------------------------------------------------
# 1. Documentation, Double-Blind Venue Hygiene, Absolute Paths, and Links
# ---------------------------------------------------------------------------


def test_repo_zero_venue_references_and_user_absolute_paths() -> None:
    """Repository docs, scripts, configs, and library must never leak venue names or user-specific absolute paths."""
    scan_roots = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs",
        REPO_ROOT / "scripts",
        REPO_ROOT / "experiments",
        REPO_ROOT / "spwm",
        REPO_ROOT / "configs",
    ]
    targets: List[Path] = []
    for root in scan_roots:
        if root.is_file():
            targets.append(root)
        elif root.is_dir():
            targets.extend(
                sorted(
                    p
                    for p in root.rglob("*")
                    if p.is_file() and p.suffix in {".md", ".py", ".sh", ".yaml", ".yml"}
                )
            )

    banned_venue = re.compile(
        r"\bTMLR\b|Transactions on Machine Learning|IEEE\s*RA-L|\bRA-L\b|PaperCept",
        re.IGNORECASE,
    )
    banned_paths = re.compile(r"/Users/|/home/|file://|[A-Z]:\\\\")
    violations: List[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if banned_venue.search(line):
                violations.append(f"[venue] {path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
            if banned_paths.search(line):
                violations.append(f"[abs-path] {path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not violations, "Venue or user-specific absolute path leaks found:\n" + "\n".join(violations)


def test_docs_zero_broken_markdown_links() -> None:
    """Every relative markdown link in README.md and docs/ must resolve to an existing file."""
    broken: List[str] = []
    for mf in CANONICAL_MD_FILES:
        text = mf.read_text(encoding="utf-8")
        for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            href = m.group(1)
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            clean = href.split("#")[0]
            target = (mf.parent / clean).resolve()
            if not target.exists():
                broken.append(f"{mf.relative_to(REPO_ROOT)} -> {href}")
    assert not broken, "Broken markdown links detected:\n" + "\n".join(broken)


def test_docs_zero_stale_pre_audit_tokens() -> None:
    """Canonical markdown docs must contain zero pre-audit RGH, old N=150, mW-standby, or watcher traces."""
    banned_patterns = [
        # Removed rubric-leaking RGH & thresholds
        r"\bRGH\b",
        r"Residual-Gated",
        r"residual_handover",
        r"target_final_mat",
        r"\b0\.026\b",
        r"\b0\.049\b",
        # Old pre-audit / pre-resumed-LIF numbers
        r"72\.7\s+±\s+(?!10\.2)",
        r"\b61\.0\b",
        r"58\.7\s*±\s*20\.8",
        r"39\.0\s*±\s*19\.7",
        r"\+7\.3\s*pp",
        r"0\.0230",
        r"19\.3\s*±",
        # Old 1000x standby energy unit bugs (mW instead of uW) and old CNN power-gating claim
        r"16\.09\s*mW",
        r"15\.89\s*mW",
        r"16\.13\s*mW",
        r"0\.24\s*mW",
        r"0\.244\s*mW",
        r"1\.207\s*mW",
        r"5\.39\s*mW",
        r"42\.5\s*mW",
        r"49,400",
        r"53\.2%",
        # Deleted legacy artifacts & paths
        r"fig1_overview",
        r"fig2_recoil",
        r"fig3_mechanistic\.",
        r"ssot_eval_metrics",
        r"PAPER_TABLES_SUMMARY",
        r"energy_profiling_table",
        r"cw_sa_aligned",
        # Removed premature Epoch-25 LIF watcher traces
        r"\bwatcher\b",
        r"\bpremature\b",
        r"store_conclusion_metrics",
        r"ep\s*25\s*\(best\s*25\)",
        # Old asymmetric CW->SA joint weights
        r"\(1,\s*1,\s*1,\s*1,\s*5,\s*1\)",
    ]
    combined = re.compile("|".join(banned_patterns))
    violations: List[str] = []
    for mf in CANONICAL_MD_FILES:
        text = mf.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = combined.search(line)
            if m:
                violations.append(f"{mf.relative_to(REPO_ROOT)}:{lineno} matched '{m.group(0)}': {line.strip()}")
    assert not violations, "Stale pre-audit tokens found in docs:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 2. Repository & Artifact Hygiene Contracts
# ---------------------------------------------------------------------------


def test_no_stale_pre_audit_results_figures_or_legacy_scripts_exist() -> None:
    """Deleted pre-audit result files, legacy figures, and superseded scripts must stay deleted."""
    forbidden_paths = [
        REPO_ROOT / "results" / "cw_sa_aligned",
        REPO_ROOT / "results" / "ssot_eval_metrics.json",
        REPO_ROOT / "results" / "diagnostics",
        REPO_ROOT / "results" / "energy_profiling" / "energy_profiling_metrics.json",
        REPO_ROOT / "results" / "energy_profiling" / "energy_breakdown_comparison.png",
        REPO_ROOT / "results" / "energy_profiling" / "energy_profiling_table.md",
        REPO_ROOT / "results" / "unity_pil" / "PAPER_TABLES_SUMMARY.md",
        REPO_ROOT / "results" / "unity_pil" / "table1_open_loop_metrics.json",
        REPO_ROOT / "results" / "unity_pil" / "table2_table3_summary.json",
        REPO_ROOT / "results" / "unity_pil" / "table4_robustness_summary.json",
        REPO_ROOT / "results" / "unity_pil" / "forensics_and_fig2_fig4.json",
        REPO_ROOT / "results" / "unity_pil" / "paired_significance_tests.json",
        REPO_ROOT / "results" / "unity_pil" / "val_checkpoint_selection.json",
        REPO_ROOT / "results" / "unity_pil" / "ablations",
        REPO_ROOT / "results" / "unity_pil" / "baselines",
        REPO_ROOT / "results" / "unity_pil" / "classical_and_bc",
        REPO_ROOT / "results" / "unity_pil" / "robustness",
        REPO_ROOT / "results" / "unity_pil" / "val_selection",
        REPO_ROOT / "results" / "unity_pil" / "coincidence_filter_ablation",
        REPO_ROOT / "figures" / "fig1_overview.pdf",
        REPO_ROOT / "figures" / "fig2_recoil.pdf",
        REPO_ROOT / "figures" / "fig3_mechanistic.pdf",
        REPO_ROOT / "scripts" / "figures" / "make_fig1.py",
        REPO_ROOT / "scripts" / "figures" / "make_fig2.py",
        REPO_ROOT / "scripts" / "figures" / "make_fig3.py",
        REPO_ROOT / "scripts" / "eval" / "run_aligned_eval_suite.py",
        REPO_ROOT / "scripts" / "eval" / "generate_paper_tables_summary.py",
        REPO_ROOT / "scripts" / "eval" / "run_unity_pil_benchmarks.py",
    ]
    present = [str(p.relative_to(REPO_ROOT)) for p in forbidden_paths if p.exists()]
    assert not present, "Forbidden stale legacy paths exist:\n" + "\n".join(present)


def test_canonical_figures_exist_and_embed_truetype_only() -> None:
    """Canonical figure-generation scripts must exist; any locally built PDFs must embed TrueType only."""
    figure_scripts = (
        REPO_ROOT / "scripts" / "figures" / "build_all_figs.py",
        REPO_ROOT / "scripts" / "figures" / "make_fig1_architecture.py",
        REPO_ROOT / "scripts" / "figures" / "make_fig2_event_protocol.py",
        REPO_ROOT / "scripts" / "figures" / "make_fig3_robustness_pareto.py",
        REPO_ROOT / "scripts" / "figures" / "make_fig4_nullspace.py",
    )
    for script_p in figure_scripts:
        assert script_p.is_file(), f"Missing canonical figure builder script: {script_p}"

    canonical_stems = (
        "fig1_architecture",
        "fig2_event_protocol",
        "fig3_robustness_pareto",
        "fig4_nullspace",
    )
    existing_pdfs = [
        REPO_ROOT / "figures" / f"{stem}.pdf"
        for stem in canonical_stems
        if (REPO_ROOT / "figures" / f"{stem}.pdf").is_file()
    ]
    if not existing_pdfs:
        # Generated figures are gitignored and built on demand via scripts/figures/build_all_figs.py.
        return

    for pdf_p in existing_pdfs:
        assert pdf_p.stat().st_size > 10_000, f"Tiny canonical PDF: {pdf_p}"
        raw = pdf_p.read_bytes()
        assert re.search(rb"/Subtype\s*/Type3\b", raw) is None, f"Type 3 font found in {pdf_p.name}"
        png_p = pdf_p.with_suffix(".png")
        if png_p.is_file():
            assert png_p.stat().st_size > 10_000, f"Tiny canonical PNG: {png_p}"


def test_provenance_handoffs_exist_and_zero_cw_sa_aligned_source_refs() -> None:
    """Zero stale cw_sa_aligned, results/unity_pil, or apply_ieee_ral_style refs; verify local handoffs if present."""
    prov_dir = REPO_ROOT / "results" / "cw_sa_uniform" / "provenance"
    if prov_dir.is_dir():
        for model in ("spwm", "ann_rate"):
            for seed in (42, 101, 2024):
                ckpt = prov_dir / f"{model}_seed{seed}_phase1_handoff.pt"
                if ckpt.is_file():
                    assert ckpt.stat().st_size > 1_000_000, f"Truncated Phase-1 handoff: {ckpt}"

    scan_roots = [
        REPO_ROOT / "spwm",
        REPO_ROOT / "experiments",
        REPO_ROOT / "scripts",
        REPO_ROOT / "docs",
        REPO_ROOT / "configs",
        REPO_ROOT / "README.md",
    ]
    banned_source_tokens = ("cw_sa_aligned", "results/unity_pil", "apply_ieee_ral_style")
    hits: List[str] = []
    for root in scan_roots:
        files = [root] if root.is_file() else [
            p for p in root.rglob("*")
            if p.is_file() and p.suffix in (".py", ".sh", ".md", ".yaml", ".yml") and "__pycache__" not in p.parts
        ]
        for fpath in files:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            for tok in banned_source_tokens:
                if tok in text:
                    hits.append(f"{fpath.relative_to(REPO_ROOT)} ({tok})")
    assert not hits, "Stale legacy references found in source/docs:\n" + "\n".join(hits)


# ---------------------------------------------------------------------------
# 3. Config Parity & Uniform Contact Stabilization Contracts
# ---------------------------------------------------------------------------


def test_alif_and_lif_m1_configs_strict_structural_parity() -> None:
    """configs/train_m1.yaml and configs/train_m1_lif.yaml must differ ONLY in name, gamma, and rep_ckpt."""
    alif_raw = _load_raw_yaml(REPO_ROOT / "configs" / "train_m1.yaml")
    lif_raw = _load_raw_yaml(REPO_ROOT / "configs" / "train_m1_lif.yaml")

    assert alif_raw["neuron"]["gamma"] == pytest.approx(0.18)
    assert lif_raw["neuron"]["gamma"] == pytest.approx(0.0)
    assert alif_raw["training"]["target_end_phase"] == 1
    assert lif_raw["training"]["target_end_phase"] == 1

    # Normalize the 3 intentionally differing fields and require exact dict equality
    alif_norm = json.loads(json.dumps(alif_raw))
    lif_norm = json.loads(json.dumps(lif_raw))
    for d in (alif_norm, lif_norm):
        d["project"].pop("name")
        d["neuron"].pop("gamma")
        d["training"].pop("representation_checkpoint")
    assert alif_norm == lif_norm, "Structural or curriculum asymmetry detected between train_m1.yaml and train_m1_lif.yaml!"


def test_alif_and_lif_rep_configs_strict_structural_parity() -> None:
    """configs/train_representation.yaml and configs/train_representation_lif.yaml must differ ONLY in name and gamma."""
    alif_raw = _load_raw_yaml(REPO_ROOT / "configs" / "train_representation.yaml")
    lif_raw = _load_raw_yaml(REPO_ROOT / "configs" / "train_representation_lif.yaml")

    assert alif_raw["neuron"]["gamma"] == pytest.approx(0.18)
    assert lif_raw["neuron"]["gamma"] == pytest.approx(0.0)
    assert alif_raw["training"]["target_end_phase"] == 0
    assert lif_raw["training"]["target_end_phase"] == 0

    alif_norm = json.loads(json.dumps(alif_raw))
    lif_norm = json.loads(json.dumps(lif_raw))
    for d in (alif_norm, lif_norm):
        d["project"].pop("name")
        d["neuron"].pop("gamma")
    assert alif_norm == lif_norm, "Structural asymmetry detected between train_representation*.yaml configs!"


def test_uniform_contact_stabilization_zero_asymmetric_weights() -> None:
    """ContactStabilizationConfig.uniform() must enforce strictly uniform (1,1,1,1,1,1) joint weights."""
    cfg = ContactStabilizationConfig.uniform()
    assert cfg.uniform_general is True
    assert tuple(cfg.joint_vel_weights) == (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    assert tuple(cfg.f4b_drift_joint_weights) == (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Live Code Behavioral Anti-Regression Contracts
# ---------------------------------------------------------------------------


def test_no_rubric_leaking_rgh_in_live_control_code() -> None:
    """benchmark_mppi_control.py and mppi_scorer.py must have zero RGH / rubric-mirroring gating code."""
    for rel in ("experiments/eval/benchmark_mppi_control.py", "spwm/evaluation/mppi_scorer.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "_compute_residual_handover_weight" not in text, f"Legacy RGH helper found in {rel}"
        assert "residual_gated" not in text, f"Legacy 'residual_gated' mode found in {rel}"
        assert "0.026" not in text and "0.049" not in text, f"Rubric-mirroring threshold found in {rel}"

    bench_text = (REPO_ROOT / "experiments" / "eval" / "benchmark_mppi_control.py").read_text(encoding="utf-8")
    assert "_apply_target_agnostic_visual_gate" in bench_text
    assert "final_rot_error_rad" in bench_text
    assert "set_seed(" in bench_text


def test_universal_coincidence_filter_not_restricted_to_spiking_models() -> None:
    """_suppress_sparse_speckle in spwm/models/rollout.py must run universally across all models."""
    rollout_text = (REPO_ROOT / "spwm" / "models" / "rollout.py").read_text(encoding="utf-8")
    assert "_suppress_sparse_speckle" in rollout_text
    assert "isinstance(model.dynamics, SpikingLatentDynamics)" not in rollout_text, (
        "Coincidence filter must NOT be gated to SpikingLatentDynamics only!"
    )


def test_spwm_exact_parameter_count_matches_ssot() -> None:
    """Instantiated SPWM parameter split must match final_paper_ssot_n300.json exactly."""
    ssot = _load_ssot()
    pb = ssot["spwm_parameter_breakdown"]
    cfg = ExperimentConfig.load(REPO_ROOT / "configs" / "train_m1.yaml")
    model = SPWM.from_config(cfg)

    total = sum(p.numel() for p in model.parameters())
    w_vel_params = model.dynamics.W_vel.weight.numel()
    inactive = w_vel_params
    active = total - inactive

    assert total == 326_092 == pb["total_params"]
    assert active == 317_900 == pb["active_inference_params"]
    assert inactive == 8_192 == pb["inactive_params"]
    assert w_vel_params == 8_192 == pb["inactive_legacy_W_vel_weight"]


# ---------------------------------------------------------------------------
# 5. SSOT Mathematical Reconciliation & Doc-to-SSOT Parity Contracts
# ---------------------------------------------------------------------------


def test_ssot_cross_table_reconciliation_n300_and_n1500() -> None:
    """Table I, v0_16_2_parity_test_n300, and paired tests in final_paper_ssot_n300.json must reconcile identically."""
    ssot = _load_ssot()
    t1 = ssot["table1_nominal_n300"]
    v162 = ssot["v0_16_2_parity_test_n300"]
    nom_paired = ssot["table1_paired_tests_n300"]

    assert t1["spwm_v0_16_2"]["trust_region"]["mean_succ_pct"] == pytest.approx(74.0, abs=1e-6)
    assert t1["spwm_lif_v0_16_2"]["trust_region"]["mean_succ_pct"] == pytest.approx(60.0, abs=1e-6)
    assert t1["ann_rate_v0_16_2"]["trust_region"]["mean_succ_pct"] == pytest.approx(59.333333333333336, abs=1e-6)
    assert t1["deep_gru_eq_s_train_only"]["trust_region"]["mean_succ_pct"] == pytest.approx(72.0, abs=1e-6)
    assert nom_paired["spwm_vs_spwm_lif"]["succ_mcnemar"]["delta_pp"] == pytest.approx(14.0, abs=1e-6)
    assert nom_paired["spwm_vs_ann_rate"]["succ_mcnemar"]["delta_pp"] == pytest.approx(14.666666666666664, abs=1e-6)
    assert nom_paired["spwm_vs_deep_gru"]["succ_mcnemar"]["delta_pp"] == pytest.approx(2.0, abs=1e-6)
    assert v162["paired_tests_n300"]["31_nominal"] == nom_paired
    assert v162["paired_tests_n300"]["noise1pct_foff"]["spwm_vs_deep_gru"]["succ_mcnemar"]["delta_pp"] == pytest.approx(44.0, abs=1e-6)
    assert v162["paired_tests_n300"]["ood_480kg"]["spwm_vs_deep_gru"]["succ_mcnemar"]["delta_pp"] == pytest.approx(13.333333333333334, abs=1e-6)


def test_ssot_table6_three_regime_energy_unit_sanity() -> None:
    """Table VI standby powers must satisfy nJ/step * 20 Hz / 1000 == uW (never 1000x mW bug)."""
    ssot = _load_ssot()
    t6 = ssot["table6_energy_three_regimes"]
    ec = t6["energy_constants"]
    hz = float(ec["control_hz"])

    assert hz == pytest.approx(20.0)
    assert ec["encoder_macs"] == 882_688
    assert ec["encoder_energy_nj"] == pytest.approx(882_688 * 0.9 / 1000.0, rel=1e-6)
    assert ec["encoder_power_20hz_mw"] == pytest.approx(ec["encoder_energy_nj"] * hz / 1e6, rel=1e-6)

    firing = t6["spwm_3seed_firing"]
    assert len(firing["per_seed_spike_rate"]) == 3
    assert 10.0 < firing["mean_spike_rate_pct"] < 15.0

    rows = t6["table6_three_regimes"]
    assert len(rows) == 5
    for row in rows:
        # Core-idle standby: nJ * 20 Hz = nW -> / 1e3 = uW, / 1e6 = mW
        assert row["core_idle_standby_uw_20hz"] == pytest.approx(row["core_idle_standby_nj"] * hz / 1e3, rel=1e-6)
        assert row["core_idle_standby_mw_20hz"] == pytest.approx(row["core_idle_standby_uw_20hz"] / 1e3, rel=1e-6)
        # Full un-gated standby = core-idle + frontend encoder (ConvLSTM uses its own conv_stem)
        expected_frontend_nj = (
            1_179_648 * 0.9 / 1000.0
            if row["architecture"] == "Continuous ConvLSTM"
            else ec["encoder_energy_nj"]
        )
        assert row["full_ungated_standby_nj"] == pytest.approx(
            row["core_idle_standby_nj"] + expected_frontend_nj, rel=1e-5
        )
        assert row["full_ungated_standby_uw_20hz"] == pytest.approx(row["full_ungated_standby_nj"] * hz / 1e3, rel=1e-6)
        # Active E2E: mJ * 20 Hz = mW
        assert row["active_e2e_mw_20hz"] == pytest.approx(row["active_e2e_mj"] * hz, rel=1e-6)


def test_ssot_lif_trained_provenance_and_fig3_parity() -> None:
    """All 3 SPWM-LIF seeds must show natural Phase-1 convergence (never ep 25) and match v0.16.2 parity SSOT."""
    ssot = _load_ssot()
    fig3 = ssot["fig3_alif_lif_ann_probe_n300"]
    v162_suites = ssot["v0_16_2_parity_test_n300"]["suites"]
    prov = fig3["lif_training_provenance"]
    if LIF_PROVENANCE_PATH.is_file():
        with open(LIF_PROVENANCE_PATH, "r", encoding="utf-8") as f:
            local_prov = json.load(f)
        assert prov["seeds"] == local_prov["seeds"]

    for seed_str in ("42", "101", "2024"):
        s = prov["seeds"][seed_str]
        assert s["gamma_locked"] == 0.0
        assert s["max_phase0_diff_p1"] == 0.0
        assert s["max_phase0_diff_sa"] == 0.0
        assert int(s["phase1_epoch"]) >= 70, (
            f"SPWM-LIF seed {seed_str} stopped prematurely at ep {s['phase1_epoch']} (expected >= 70)!"
        )

    pil = fig3["unity_pil_n300"]
    for fig3_suite, v162_suite in (
        ("nominal", "31_nominal"),
        ("noise_1pct", "noise1pct_foff"),
        ("payload_4_80kg", "ood_480kg"),
    ):
        for fig3_arch, v162_arch in (
            ("spwm_alif", "spwm"),
            ("spwm_lif", "spwm_lif"),
            ("ann_rate", "ann_rate"),
        ):
            assert pil[fig3_suite][fig3_arch]["mean_succ_pct"] == pytest.approx(
                v162_suites[v162_suite][v162_arch]["mean_std"]["succ_pct"]["mean"],
                abs=1e-6,
            )

    assert pil["nominal"]["spwm_alif"]["mean_succ_pct"] == pytest.approx(74.0, abs=1e-6)
    assert pil["nominal"]["spwm_lif"]["mean_succ_pct"] == pytest.approx(60.0, abs=1e-6)
    assert pil["nominal"]["ann_rate"]["mean_succ_pct"] == pytest.approx(59.333333333333336, abs=1e-6)
    assert pil["noise_1pct"]["spwm_alif"]["mean_succ_pct"] == pytest.approx(70.66666666666667, abs=1e-6)
    assert pil["noise_1pct"]["spwm_lif"]["mean_succ_pct"] == pytest.approx(56.333333333333336, abs=1e-6)
    assert pil["noise_1pct"]["ann_rate"]["mean_succ_pct"] == pytest.approx(53.333333333333336, abs=1e-6)
    assert pil["payload_4_80kg"]["spwm_alif"]["mean_succ_pct"] == pytest.approx(64.0, abs=1e-6)
    assert pil["payload_4_80kg"]["spwm_lif"]["mean_succ_pct"] == pytest.approx(44.333333333333336, abs=1e-6)
    assert pil["payload_4_80kg"]["ann_rate"]["mean_succ_pct"] == pytest.approx(44.333333333333336, abs=1e-6)


def test_ssot_failure_forensics_and_100step_diagnostic_consistency() -> None:
    """Verify v0.16.2 N=300 failure breakdown sums cleanly and 100-step SPWM beats ANN-Rate & SPWM-LIF."""
    ssot = _load_ssot()
    f2 = ssot["fig2_spwm_sa_tr_failure_breakdown_n300"]
    assert f2["total"] == 300
    assert f2["passed"] + f2["failed"] == 300
    assert f2["passed"] == 222 and f2["failed"] == 78
    assert f2["so3_only"] == 46
    assert f2["so3_only"] <= f2["final_rot_ge_005rad"] <= f2["failed"]

    p100 = ssot["v0_16_2_parity_test_n300"]["paired_tests_n300"]
    assert p100["100_all"]["spwm_vs_ann_rate"]["term_err_cm"]["diff_mean"] < -4.0
    assert p100["100_window"]["spwm_vs_spwm_lif"]["term_err_cm"]["diff_mean"] < -4.0


def test_docs_mirror_exact_ssot_headline_numbers() -> None:
    """Key headline v0.16.2 SSOT numbers must appear verbatim in docs/ so docs never drift from JSON."""
    bench_md = (REPO_ROOT / "docs" / "benchmarks_evidence_and_replication.md").read_text(encoding="utf-8")
    sys_md = (REPO_ROOT / "docs" / "system_and_architecture.md").read_text(encoding="utf-8")

    for token in (
        "74.0 ± 16.5",
        "60.0 ± 16.6",
        "59.3 ± 23.5",
        "72.0 ± 12.1",
        "70.7 ± 22.3",
        "64.0 ± 19.9",
        "0.1746 ± 0.0170",
        "17.92",
        "2.034",
        "22.99",
        "3.73 ± 1.44",
    ):
        assert token in bench_md, f"Expected v0.16.2 SSOT token '{token}' missing from benchmarks_evidence_and_replication.md"

    assert "[STALE" not in bench_md, "Stale table tag still present in benchmarks_evidence_and_replication.md"

    for token in ("326,092", "317,900", "8,192", "v1.0.0", "v0.16.2"):
        assert token in sys_md, f"Expected SPWM token '{token}' missing from system_and_architecture.md"


def test_ssot_all_11_audit_completeness_blocks_present() -> None:
    """Verify every completeness block and v0.16.2 parity audit block is persisted in final_paper_ssot_n300.json."""
    ssot = _load_ssot()
    assert "rssm_dagger_val_divergence" in ssot
    assert set(ssot["table4_filter_trigger_rates_per_regime"].keys()) == {
        "nominal", "noise_1pct", "payload_4_80kg", "drift_0_80x", "drift_1_20x"
    }
    assert ssot["table6_energy_three_regimes"]["energy_constants"]["active_episode_steps_gt_0001_pct"] == pytest.approx(98.88)
    assert "phase2_offline_ap_diagnosis" in ssot
    for s in ("42", "101", "2024"):
        assert "phase1_resume_provenance" in ssot["fig3_alif_lif_ann_probe_n300"]["lif_training_provenance"]["seeds"][s]
    v162 = ssot["v0_16_2_parity_test_n300"]
    assert "paired_tests_n300" in v162
    assert "spwm_v0162_failure_forensics_n300" in v162
    assert "baseline_parity_audit" in v162
    assert v162["baseline_parity_audit"]["continuous_rssm_pre_dagger_60ep"]["used_closed_loop_buffer"] is False
    assert v162["baseline_parity_audit"]["continuous_rssm_50ep_eq_s"]["used_closed_loop_buffer"] is False
    vprov = ssot["supplementary_video_provenance"]
    assert vprov["universal_coincidence_filter"] is True
    assert all(seg["force_phi_all_steps"] is True for seg in vprov["segment_5_full100"])


def test_canonical_v1_sole_path_and_zero_pilot_leaks() -> None:
    """Enforce canonical v0.16.2 & uniform CW->SA contracts, active status, and zero pilot leaks."""
    cfg_default = ContactStabilizationConfig()
    cfg_uniform = ContactStabilizationConfig.uniform()
    cfg_v0162 = ContactStabilizationConfig.v0_16_2()
    assert cfg_default == cfg_uniform
    assert cfg_v0162.stream_a_w_floor == pytest.approx(0.4)
    assert cfg_v0162.f4b_gain_anchor_ratio == pytest.approx(0.95)
    assert cfg_v0162.f4b_w_gain_floor == pytest.approx(8.0)
    assert cfg_v0162.w_null == pytest.approx(2.0)
    assert cfg_v0162.enable_dagger_cl is False
    assert cfg_v0162.uniform_general is True
    assert not hasattr(ContactStabilizationConfig, "uniform_v1")
    assert not hasattr(cfg_default, "post_contact_b_frac")

    ssot = _load_ssot()
    assert ssot["protocol"]["cw_sa_status"] == "ACTIVE_V0_16_2_3SEED_PARITY_COMPLETE"
    assert ssot["cw_sa_status"] == "ACTIVE_V0_16_2_3SEED_PARITY_COMPLETE"
    val_ssot = ssot["canonical_v1_val_n50"]
    assert val_ssot["31_nominal"]["v1_spwm_sa"]["succ"] == pytest.approx(68.0)
    assert val_ssot["31_noise1pct_foff"]["v1_spwm_sa"]["succ"] == pytest.approx(68.0)
    assert val_ssot["100_all"]["v1_spwm_sa"]["ee_all_mean"] == pytest.approx(6.91, abs=0.02)

    banned_tokens = ("cw_sa_uniform_pilot", "ContactStabilizationConfig.uniform_v1", "post_contact_b_frac")
    for path in CANONICAL_MD_FILES + [
        REPO_ROOT / "spwm" / "training" / "contact_stabilization.py",
        REPO_ROOT / "experiments" / "training" / "train_m1_contact_stabilization.py",
        REPO_ROOT / "experiments" / "eval" / "benchmark_mppi_control.py",
    ]:
        text = path.read_text(encoding="utf-8")
        for tok in banned_tokens:
            assert tok not in text, f"Stale pilot token '{tok}' leaked into {path.relative_to(REPO_ROOT)}"


