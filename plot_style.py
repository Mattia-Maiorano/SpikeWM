#!/usr/bin/env python3
"""Global IEEE RA-L Visual & Typographic Standard for SPWM Figures.

Enforces:
- Single-column width (3.50 in / 88.9 mm) and compact height (1.50-1.65 in).
- Vector PDF export with TrueType font embedding (pdf.fonttype = 42).
- Typography: Noto Sans (fallback DejaVu Sans / Arial), mathtext symbols,
  panel titles 7.5 pt bold, axis labels 7.0 pt, ticks/annotations 6.0-6.5 pt,
  frameless legends 6.0 pt.
- Colorblind-safe Okabe-Ito scientific palette across all figures.
- Minimalist aesthetics: top/right spines removed, 0.6 pt axes, subtle
  horizontal dashed gridlines (alpha=0.25, linewidth=0.4).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Tuple

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt


REPO_ROOT: Path = Path(__file__).resolve().parent
FIGURES_DIR: Path = REPO_ROOT / "figures"

# IEEE RA-L Two-Column Single-Column Width & Compact Heights (inches)
IEEE_COL_WIDTH_IN: float = 3.50
MAX_WIDTH_IN: float = 3.55
MAX_HEIGHT_IN: float = 1.70

# Colorblind-Safe Scientific Palette (Okabe-Ito aligned)
PALETTE = {
    "spwm_rgh": "#0072B2",      # Deep Teal / Blue (SPWM RGH, Full Model)
    "spwm_ol": "#56B4E9",       # Sky Blue (SPWM OL, w_t = 0)
    "gru_ol": "#E69F00",        # Warm Amber / Orange (Deep GRU OL)
    "gru_rgh": "#D55E00",       # Vermilion / Rust (Deep GRU RGH)
    "ann_rgh": "#CC79A7",       # Muted Purple (ANN-Rate CW->SA, RGH)
    "lif_unadapted": "#009E73", # Olive / Green (Unadapted LIF, gamma=0.0)
    "baseline_ref": "#666666",  # Slate Gray (Pre-Stabilization / Baseline Reference)
    "ink_dark": "#1F2937",      # Crisp dark slate for primary text
    "ink_muted": "#4B5563",     # Muted dark gray for secondary text
    "grid_gray": "#9CA3AF",     # Subtle gridline color
}


def apply_ieee_ral_style() -> None:
    """Configure Matplotlib rcParams for IEEE RA-L single-column vector figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans", "DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.titlesize": 7.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.0,
            "axes.labelweight": "normal",
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#111111",
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "legend.fontsize": 6.0,
            "legend.frameon": False,
            "figure.titlesize": 7.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
        }
    )


def style_axis(
    ax: Axes,
    *,
    grid_axis: str = "y",
    despine_top: bool = True,
    despine_right: bool = True,
    despine_left: bool = False,
    despine_bottom: bool = False,
) -> None:
    """Apply minimalist IEEE RA-L spine and grid styling to an Axes object."""
    if despine_top:
        ax.spines["top"].set_visible(False)
    if despine_right:
        ax.spines["right"].set_visible(False)
    if despine_left:
        ax.spines["left"].set_visible(False)
    if despine_bottom:
        ax.spines["bottom"].set_visible(False)

    for spine_name in ("left", "bottom", "top", "right"):
        if ax.spines[spine_name].get_visible():
            ax.spines[spine_name].set_linewidth(0.6)
            ax.spines[spine_name].set_color("#222222")

    if grid_axis in ("y", "x", "both"):
        ax.grid(
            True,
            axis=grid_axis,
            linestyle="--",
            linewidth=0.4,
            alpha=0.25,
            color="#666666",
            zorder=0,
        )
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def inspect_pdf_bbox_inches(pdf_path: Path) -> Tuple[float, float]:
    """Read /MediaBox from a generated vector PDF and return (width_in, height_in)."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Generated PDF does not exist: {pdf_path}")
    raw_bytes = pdf_path.read_bytes()
    match = re.search(
        rb"/MediaBox\s*\[\s*([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)\s+([0-9.-]+)\s*\]",
        raw_bytes,
    )
    if match is None:
        raise RuntimeError(f"Could not locate /MediaBox in PDF: {pdf_path}")
    x0, y0, x1, y1 = (float(g) for g in match.groups())
    width_in = (x1 - x0) / 72.0
    height_in = (y1 - y0) / 72.0
    return width_in, height_in


def save_publication_figure(
    fig: Figure,
    stem: str,
    out_dir: Path = FIGURES_DIR,
    *,
    pad_inches: float = 0.02,
    use_tight_bbox: bool = True,
) -> Tuple[Path, Path, Tuple[float, float]]:
    """Export figure to vector .pdf and 300-dpi .png preview, verifying IEEE dimensions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"

    bbox_arg = "tight" if use_tight_bbox else None
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches=bbox_arg,
        pad_inches=pad_inches,
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches=bbox_arg,
        pad_inches=pad_inches,
    )
    plt.close(fig)

    w_in, h_in = inspect_pdf_bbox_inches(pdf_path)
    if w_in > MAX_WIDTH_IN or h_in > MAX_HEIGHT_IN:
        raise ValueError(
            f"PDF {pdf_path.name} bounding box ({w_in:.3f} in x {h_in:.3f} in) "
            f"exceeds IEEE RA-L single-column limit ({MAX_WIDTH_IN:.2f} in x {MAX_HEIGHT_IN:.2f} in)."
        )
    return pdf_path, png_path, (w_in, h_in)
