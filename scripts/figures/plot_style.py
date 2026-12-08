#!/usr/bin/env python3
"""Global Single-Column Visual & Typographic Standard for SpikeWM Figures.

Enforces:
- Full text width: 6.50 in (16.5 cm), compact height 2.40–3.40 in for [t] placement.
- Vector PDF export with TrueType font embedding (pdf.fonttype = 42, ps.fonttype = 42).
- Typography: LaTeX serif styling (STIXGeneral / DejaVu Serif, stix mathtext),
  8.5–9.5 pt axis labels and annotations, 8 pt ticks/legends, bold panel tags.
- Okabe-Ito colorblind-safe palette consistent across all figures.
- Despined top/right axes, light dashed horizontal grids (alpha=0.25),
  and tight export (bbox_inches='tight', pad_inches=0.04).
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

# Single-Column Publication Dimensions (inches)
FIG_TEXT_WIDTH_IN: float = 6.50
FIG_MAX_WIDTH_IN: float = 6.55
FIG_MIN_HEIGHT_IN: float = 2.20
FIG_MAX_HEIGHT_IN: float = 3.45

# Colorblind-Safe Okabe-Ito Palette (consistent across all figures)
PALETTE = {
    "spwm": "#0072B2",         # Deep blue
    "deep_gru": "#D55E00",     # Vermilion
    "spwm_lif": "#56B4E9",     # Sky blue
    "spwm_rate": "#CC79A7",    # Muted purple (SpikeWM-Rate)
    "rssm": "#E69F00",         # Amber
    "neutral": "#666666",      # Slate gray (Neutral / Pre-Reg baseline)
    "ood_teal": "#009E73",     # Bluish green / teal (4.80 kg OOD dashed curve)
    "ink_dark": "#111827",     # Primary dark ink
    "ink_muted": "#4B5563",    # Muted dark gray
    "grid_gray": "#9CA3AF",    # Subtle gridline color
}


def apply_publication_style() -> None:
    """Configure Matplotlib rcParams for publication vector figures."""
    mpl.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "axes.labelweight": "normal",
            "axes.linewidth": 0.70,
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#111827",
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "legend.fontsize": 8.0,
            "legend.frameon": False,
            "figure.titlesize": 9.2,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.2,
        }
    )


def style_axis(
    ax: Axes,
    *,
    grid_axis: Literal["y", "x", "both", "none"] = "y",
    despine_top: bool = True,
    despine_right: bool = True,
    despine_left: bool = False,
    despine_bottom: bool = False,
) -> None:
    """Apply publication spine and subtle dashed grid styling to an Axes object."""
    ax.spines["top"].set_visible(not despine_top)
    ax.spines["right"].set_visible(not despine_right)
    ax.spines["left"].set_visible(not despine_left)
    ax.spines["bottom"].set_visible(not despine_bottom)

    for spine_name in ("left", "bottom", "top", "right"):
        if ax.spines[spine_name].get_visible():
            ax.spines[spine_name].set_linewidth(0.70)
            ax.spines[spine_name].set_color("#222222")

    if grid_axis in ("y", "x", "both"):
        ax.grid(
            True,
            axis=grid_axis,
            linestyle="--",
            linewidth=0.50,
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
    return (x1 - x0) / 72.0, (y1 - y0) / 72.0


def save_publication_figure(
    fig: Figure,
    stem: str,
    out_dir: Path = FIGURES_DIR,
    *,
    pad_inches: float = 0.04,
    use_tight_bbox: bool = True,
) -> Tuple[Path, Path, Tuple[float, float]]:
    """Export figure to vector .pdf and 300-dpi .png preview, verifying publication dimensions."""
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
    if w_in > FIG_MAX_WIDTH_IN or h_in > FIG_MAX_HEIGHT_IN:
        raise ValueError(
            f"PDF {pdf_path.name} bounding box ({w_in:.3f} in x {h_in:.3f} in) "
            f"exceeds publication limit ({FIG_MAX_WIDTH_IN:.2f} in x {FIG_MAX_HEIGHT_IN:.2f} in)."
        )
    return pdf_path, png_path, (w_in, h_in)
