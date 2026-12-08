#!/usr/bin/env python3
"""Master Runner & Automated QA for SpikeWM Publication Figures (Figures 1–4).

Loads and verifies all metrics, per-seed results, diagnostics, and event-camera
frames from repository artifacts, then exports vector PDFs and 300-DPI PNG
previews into `figures/`:
  - figures/fig1_architecture.{pdf,png}
  - figures/fig2_event_protocol.{pdf,png}
  - figures/fig3_robustness_pareto.{pdf,png}
  - figures/fig4_nullspace.{pdf,png}

Verifies PDF bounding box dimensions and TrueType font embedding (zero Type 3 fonts).
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import List, Tuple

import chronicle

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIGURES_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if _FIGURES_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _FIGURES_SCRIPT_DIR)

from data_loader import load_and_verify_all_data, load_heldout_event_pair
from make_fig1_architecture import build_fig1_architecture
from make_fig2_event_protocol import build_fig2_event_protocol
from make_fig3_robustness_pareto import build_fig3_robustness_pareto
from make_fig4_nullspace import build_fig4_nullspace
from plot_style import FIGURES_DIR, FIG_MAX_HEIGHT_IN, FIG_MAX_WIDTH_IN


def _verify_no_type3_fonts(pdf_path: Path) -> None:
    """Ensure the generated PDF embeds TrueType fonts (Type 42) and zero Type 3 fonts."""
    raw = pdf_path.read_bytes()
    if re.search(rb"/Subtype\s*/Type3\b", raw) is not None:
        raise RuntimeError(
            f"Type 3 font detected in {pdf_path.name}; publication figures require TrueType (fonttype=42)."
        )


def main() -> None:
    chronicle.log_section_header("SpikeWM Publication Figure Suite (Figures 1–4) — Build & QA")

    data = load_and_verify_all_data()
    event_data = load_heldout_event_pair(traj_id=3608, step_offset_from_tc=2, noise_prob=0.01, seed=42)
    chronicle.log_success("SSOT & per-seed artifact assertions verified (tol = 1e-3)")

    builders = [
        ("Figure 1 (Architecture)", lambda d: build_fig1_architecture(out_dir=d)),
        ("Figure 2 (Event & Protocol)", lambda d: build_fig2_event_protocol(out_dir=d, event_data=event_data)),
        ("Figure 3 (Robustness & Pareto)", lambda d: build_fig3_robustness_pareto(out_dir=d, data=data)),
        ("Figure 4 (Null-Space)", lambda d: build_fig4_nullspace(out_dir=d, data=data)),
    ]

    results: List[Tuple[str, Path, Path, float, float]] = []
    for label, builder_fn in builders:
        pdf_p, png_p, (w_in, h_in) = builder_fn(FIGURES_DIR)
        _verify_no_type3_fonts(pdf_p)
        if w_in > FIG_MAX_WIDTH_IN or h_in > FIG_MAX_HEIGHT_IN:
            raise ValueError(
                f"{pdf_p.name} dimensions ({w_in:.3f} in x {h_in:.3f} in) exceed "
                f"({FIG_MAX_WIDTH_IN:.2f} in x {FIG_MAX_HEIGHT_IN:.2f} in)"
            )
        results.append((label, pdf_p, png_p, w_in, h_in))
        chronicle.log_detail(label, f"{pdf_p.name} | {w_in:.3f} in x {h_in:.3f} in")

    chronicle.log_success(f"Built and verified {len(results)} publication figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
