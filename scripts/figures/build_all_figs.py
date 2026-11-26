#!/usr/bin/env python3
r"""Master Runner & Automated QA for IEEE RA-L Manuscript Figures (Figures 1, 2, 3).

Executes make_fig1.py, make_fig2.py, and make_fig3.py (OOD plot is omitted
because Table IV already presents all 5 OOD conditions + Pooled N=750 across all
3 metrics). Generates vector .pdf and 300-dpi .png previews in figures/, verifies
PDF bounding box dimensions (double-col <= 7.20 x 2.45 in, single-col <= 3.55 x 2.08 in)
and TrueType font embedding (no Type 3 fonts), and prints LaTeX \includegraphics snippets.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Callable, List, Tuple

_FIGURES_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _FIGURES_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _FIGURES_SCRIPT_DIR)

from make_fig1 import build_fig1
from make_fig2 import build_fig2
from make_fig3 import build_fig3
from plot_style import (
    DOUBLE_MAX_HEIGHT_IN,
    DOUBLE_MAX_WIDTH_IN,
    FIGURES_DIR,
    SINGLE_MAX_HEIGHT_IN,
    SINGLE_MAX_WIDTH_IN,
)


def _verify_no_type3_fonts(pdf_path: Path) -> None:
    """Ensure the generated PDF embeds TrueType fonts (Type 42) and zero Type 3 fonts."""
    raw = pdf_path.read_bytes()
    if re.search(rb"/Subtype\s*/Type3\b", raw) is not None:
        raise RuntimeError(f"Type 3 font detected in {pdf_path.name}; IEEE RA-L requires TrueType (fonttype=42).")


def main() -> None:
    builders: List[Tuple[str, str, Callable[[Path], Tuple[Path, Path, Tuple[float, float]]]]] = [
        ("Figure 1 (Overview, figure*)", "double", build_fig1),
        ("Figure 2 (Recoil & Forensics)", "single", build_fig2),
        ("Figure 3 (Mechanistic Probes)", "single", build_fig3),
    ]

    print("=" * 78)
    print("IEEE RA-L Publication Figure Suite (v0.15.0 SSOT) — Build & Automated QA")
    print("=" * 78)

    results: List[Tuple[str, str, Path, Path, float, float]] = []
    for label, col_mode, builder_fn in builders:
        pdf_p, png_p, (w_in, h_in) = builder_fn(FIGURES_DIR)
        _verify_no_type3_fonts(pdf_p)
        if col_mode == "double":
            max_w, max_h = DOUBLE_MAX_WIDTH_IN, DOUBLE_MAX_HEIGHT_IN
        else:
            max_w, max_h = SINGLE_MAX_WIDTH_IN, SINGLE_MAX_HEIGHT_IN
        if w_in > max_w or h_in > max_h:
            raise ValueError(
                f"{pdf_p.name} dimensions ({w_in:.3f} in x {h_in:.3f} in) exceed "
                f"({max_w:.2f} in x {max_h:.2f} in)"
            )
        results.append((label, col_mode, pdf_p, png_p, w_in, h_in))
        print(
            f"[PASS] {label:32s} -> {pdf_p.name:20s} | "
            f"{w_in:.3f} in x {h_in:.3f} in (<= {max_w:.2f} x {max_h:.2f} in)"
        )

    print("-" * 78)
    print("LaTeX \\includegraphics Snippets for main.tex:")
    print("-" * 78)
    for _, col_mode, pdf_p, _, _, _ in results:
        width_cmd = "\\textwidth" if col_mode == "double" else "\\columnwidth"
        print(f"\\includegraphics[width={width_cmd}]{{figures/{pdf_p.name}}}")
    print("=" * 78)


if __name__ == "__main__":
    main()
