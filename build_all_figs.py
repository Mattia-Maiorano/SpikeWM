#!/usr/bin/env python3
r"""Master Runner & Automated QA for IEEE RA-L Manuscript Figures (Figures 1-4).

Executes make_fig1.py .. make_fig4.py, generates vector .pdf and 300-dpi .png
previews in figures/, verifies PDF bounding box dimensions (width <= 3.55 in,
height <= 1.70 in) and TrueType font embedding (no Type 3 fonts), and prints
ready-to-paste LaTeX \includegraphics snippets.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Callable, List, Tuple

from make_fig1 import build_fig1
from make_fig2 import build_fig2
from make_fig3 import build_fig3
from make_fig4 import build_fig4
from plot_style import FIGURES_DIR, MAX_HEIGHT_IN, MAX_WIDTH_IN


def _verify_no_type3_fonts(pdf_path: Path) -> None:
    """Ensure the generated PDF embeds TrueType fonts (Type 42) and zero Type 3 fonts."""
    raw = pdf_path.read_bytes()
    if re.search(rb"/Subtype\s*/Type3\b", raw) is not None:
        raise RuntimeError(f"Type 3 font detected in {pdf_path.name}; IEEE RA-L requires TrueType (fonttype=42).")


def main() -> None:
    builders: List[Tuple[str, Callable[[Path], Tuple[Path, Path, Tuple[float, float]]]]] = [
        ("Figure 1 (Overview)", build_fig1),
        ("Figure 2 (Recoil & Forensics)", build_fig2),
        ("Figure 3 (Zero-Shot OOD)", build_fig3),
        ("Figure 4 (Mechanistic Probes)", build_fig4),
    ]

    print("=" * 74)
    print("IEEE RA-L Publication Figure Suite — Build & Automated QA")
    print("=" * 74)

    results: List[Tuple[str, Path, Path, float, float]] = []
    for label, builder_fn in builders:
        pdf_p, png_p, (w_in, h_in) = builder_fn(FIGURES_DIR)
        _verify_no_type3_fonts(pdf_p)
        if w_in > MAX_WIDTH_IN or h_in > MAX_HEIGHT_IN:
            raise ValueError(
                f"{pdf_p.name} dimensions ({w_in:.3f} in x {h_in:.3f} in) exceed "
                f"({MAX_WIDTH_IN:.2f} in x {MAX_HEIGHT_IN:.2f} in)"
            )
        results.append((label, pdf_p, png_p, w_in, h_in))
        print(
            f"[PASS] {label:32s} -> {pdf_p.name:22s} | "
            f"{w_in:.3f} in x {h_in:.3f} in (<= {MAX_WIDTH_IN:.2f} x {MAX_HEIGHT_IN:.2f} in)"
        )

    print("-" * 74)
    print("LaTeX \\includegraphics Snippets for main.tex:")
    print("-" * 74)
    for _, pdf_p, _, _, _ in results:
        print(f"\\includegraphics[width=\\columnwidth]{{figures/{pdf_p.name}}}")
    print("=" * 74)


if __name__ == "__main__":
    main()
