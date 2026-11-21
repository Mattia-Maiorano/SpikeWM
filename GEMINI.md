Repository Directives

1. Zero-Fallback & Zero-Mock Policy

Enforce a strict fail-fast standard. Never mask missing contracts, dependencies, or hardware with silent defaults or synthetic substitutes.

⚬ Direct Access Only: Use direct attribute/key access (obj.attr, cfg["key"]) and strict typed schemas. Never use 3-argument getattr(obj, "attr", default), ternary hasattr fallbacks, or dict.get("key", default) to bypass missing fields.
⚬ Strict State Loading: Load serialized weights/states with strict=True. Never use strict=False.
⚬ No Silent Exception or Import Swallowing: Never use except Exception: pass, try ... except ImportError: pkg = None, or dummy stub classes. Let missing dependencies fail with uncaught ImportError; re-raise caught exceptions with diagnostic context.
⚬ No Synthetic Inputs or Mocks: Never generate procedural sensor streams, fake hardware responses, or synthetic fallback data. Fail immediately with an explicit RuntimeError or FileNotFoundError when required resources are unavailable.

2. Canonical Documentation (3-File Limit)

Maintain repository documentation strictly within three files under docs/:

1. docs/system_and_architecture.md
   System topology, active modules, entry points, interfaces, and strict data/config contracts.
2. docs/<task_specific_info>.md (rename to match the repository's core workflow)
3. docs/benchmarks_evidence_and_replication.md
   Verified numerical metrics, comparison tables, experimental outcomes, and exact commands/scripts required to reproduce them.

Conditional Update Rule

⚬ When: At the conclusion of a completed run, evaluation, or code modification.
⚬ Condition: Update these files only if needed—specifically when architecture, contracts, workflows, or benchmark outcomes changed. Maintain strict 1:1 parity between active code and documentation.

3. Git Versioning Standard

Track all progression through Git commits and tags using semantic versioning (vMAJOR.MINOR.PATCH). Every completed feature, fix, refactor, or validated run must be versioned (for doc update a small push named "documentation sync" is allowed).

⚬ MAJOR (vX.0.0): Breaking architectural changes or incompatible data/config contracts.
⚬ MINOR (v1.X.0): New features, modules, algorithmic additions, or benchmarked milestones.
⚬ PATCH (v1.2.X): Bug fixes, code refactors, parameter tuning, and documentation updates.

Commit & Tag Format

v<MAJOR>.<MINOR>.<PATCH>: <what was done and why>, <path/to/evidence_files>

⚬ <path/to/evidence_files> must point directly to the raw output files holding the verification results (e.g., metric logs, evaluation outputs, test reports, or checkpoints).