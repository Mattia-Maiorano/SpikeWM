#!/usr/bin/env python3
"""Global IEEE RA-L Visual & Typographic Standard for SPWM Figures.

Enforces:
- Exact IEEE two-column widths:
  * Single-column (`figure`): 3.50 in wide, compact height 1.75-2.05 in.
  * Full-width (`figure*`): 7.16 in wide, compact height 2.10-2.40 in.
- Vector PDF export with TrueType font embedding (pdf.fonttype = 42, ps.fonttype = 42).
- Typography: Sans-serif (Helvetica / Arial / DejaVu Sans), minimum 7.0 pt for
  tick labels, legends, and annotations, and 8.0 pt for axis labels and titles.
- Colorblind-safe scientific palette across all figures.
- Minimalist aesthetics: top/right spines removed, 0.65 pt axes, subtle
  dashed gridlines (alpha=0.25, linewidth=0.45).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Literal, Tuple

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt


REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
FIGURES_DIR: Path = REPO_ROOT / "figures"

# IEEE RA-L Two-Column Widths & Compact Height Limits (inches)
IEEE_SINGLE_WIDTH_IN: float = 3.50
IEEE_DOUBLE_WIDTH_IN: float = 7.16

SINGLE_MAX_WIDTH_IN: float = 3.50
SINGLE_MAX_HEIGHT_IN: float = 2.08
DOUBLE_MAX_WIDTH_IN: float = 7.16
DOUBLE_MAX_HEIGHT_IN: float = 2.45

# Colorblind-Safe Scientific Palette (consistent across all figures)
PALETTE = {
    "spwm_rgh": "#0072B2",      # Strong Blue (SPWM / ALIF, Full Model)
    "spwm_teal": "#008B8B",     # Deep Teal accent
    "spwm_lif": "#E69F00",      # Amber / Gold (SPWM-LIF, gamma=0.00)
    "ann_rate": "#5C6B7E",      # Slate Gray (ANN-Rate, both Pre-CW->SA and CW->SA)
    "callout_red": "#D55E00",   # Vermilion (Highlight / Callout delta arrows)
    "baseline_ref": "#5C6B7E",  # Slate Gray (Reference / ANN-Rate)
    "ink_dark": "#111827",      # Crisp dark ink for primary text
    "ink_muted": "#4B5563",     # Muted dark gray for secondary text
    "grid_gray": "#9CA3AF",     # Subtle gridline color
}


def apply_ieee_ral_style() -> None:
    """Configure Matplotlib rcParams for IEEE RA-L publication vector figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "axes.labelweight": "normal",
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#111827",
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "legend.fontsize": 7.0,
            "legend.frameon": False,
            "figure.titlesize": 8.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "lines.linewidth": 1.3,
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
            ax.spines[spine_name].set_linewidth(0.65)
            ax.spines[spine_name].set_color("#222222")

    if grid_axis in ("y", "x", "both"):
        ax.grid(
            True,
            axis=grid_axis,
            linestyle="--",
            linewidth=0.45,
            alpha=0.25,
            color="#6B7280",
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
    column_mode: Literal["single", "double"] = "single",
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
    if column_mode == "single":
        max_w, max_h = SINGLE_MAX_WIDTH_IN, SINGLE_MAX_HEIGHT_IN
    elif column_mode == "double":
        max_w, max_h = DOUBLE_MAX_WIDTH_IN, DOUBLE_MAX_HEIGHT_IN
    else:
        raise ValueError(f"Unknown column_mode: {column_mode}")

    if w_in > max_w or h_in > max_h:
        raise ValueError(
            f"PDF {pdf_path.name} ({column_mode}-col) bounding box "
            f"({w_in:.3f} in x {h_in:.3f} in) exceeds IEEE RA-L limit ({max_w:.2f} in x {max_h:.2f} in)."
        )
    return pdf_path, png_path, (w_in, h_in)
