"""Shared publication typography, pure-black axes, locked-width saver, and declarative figure specs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple
import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox
import numpy as np


CANONICAL_TEXTWIDTH_IN: float = 6.50  # letterpaper 8.5 in - 2 * 1.0 in margins
TARGET_RENDERED_PT: float = 8.50
SOURCE_FONT_PT: float = 15.0


def canonical_width_in(tex_width_frac: float = 1.0) -> float:
    """Return exact Matplotlib figure width (inches) so SOURCE_FONT_PT renders at TARGET_RENDERED_PT."""
    return CANONICAL_TEXTWIDTH_IN * float(tex_width_frac) * (SOURCE_FONT_PT / TARGET_RENDERED_PT)


MILESTONE_PALETTE: Tuple[str, ...] = (
    "#2b5c8f",  # steel blue
    "#009e73",  # saturated teal
    "#e09f24",  # muted amber
    "#b42318",  # crimson
)


@dataclass(frozen=True)
class MilestoneMarker:
    """Visual marker tying a curve milestone to a snapshot column."""

    label: str
    index: int
    color: str


@dataclass(frozen=True)
class FieldRowSpec:
    """Declarative specification for one row of spatial field snapshots."""

    label: str
    cmap: str
    symmetric: bool = False
    vmin: Optional[float] = None
    vmax: Optional[float] = None
    extractor: Optional[Callable[[dict, int], np.ndarray]] = None


@dataclass(frozen=True)
class OverviewSpec:
    """Declarative specification for a 3-act domain, response, and field figure."""

    domain_extent: Tuple[float, float, float, float]
    domain_length_label: str
    precrack_segment: Tuple[Tuple[float, float], Tuple[float, float]]
    precrack_label: str
    top_bc_label: str
    bottom_bc_label: str
    response_xlabel: str
    response_ylabel: str
    milestones: Sequence[MilestoneMarker]
    field_rows: Sequence[FieldRowSpec]


def apply_publication_style(font_size: float = SOURCE_FONT_PT) -> None:
    """Configure uniform-size, normal-weight, pure-black Computer Modern Roman Matplotlib styling."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Latin Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size,
        "legend.title_fontsize": font_size,
        "font.weight": "normal",
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.labelcolor": "#000000",
        "ytick.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.0,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _strip_png_alpha(png_path: Path) -> None:
    """Save PNG as opaque 8-bit RGB without alpha channel for fast pdfLaTeX stream copy."""
    try:
        from PIL import Image
    except ImportError:
        return
    with Image.open(png_path) as img:
        if img.mode != "RGB":
            img.convert("RGB").save(png_path, format="PNG", optimize=True)


def save_locked_width(
    fig: Figure,
    output_pdf: str | Path,
    output_png: Optional[str | Path] = None,
    *,
    tex_width_frac: float = 1.0,
    pad_y: float = 0.08,
    dpi: int = 300,
) -> None:
    """Save figure with exact locked horizontal width canonical_width_in(tex_width_frac), tight-cropping vertically only."""
    w_locked = canonical_width_in(tex_width_frac)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    y0 = max(0.0, float(tight.y0) - pad_y)
    y1 = float(tight.y1) + pad_y
    if tight.x0 < -0.05 or tight.x1 > w_locked + 0.05:
        raise ValueError(
            f"Figure content x=[{tight.x0:.3f}, {tight.x1:.3f}] in overflows locked width [0, {w_locked:.3f}] in; "
            "adjust subplots_adjust margins instead of changing canvas width."
        )
    bbox = Bbox.from_extents(0.0, y0, w_locked, y1)

    out_pdf = Path(output_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches=bbox, pad_inches=0.0)
    if output_png is not None:
        out_png = Path(output_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=dpi, bbox_inches=bbox, pad_inches=0.0)
        _strip_png_alpha(out_png)


def style_boxed_axes(ax: Axes) -> None:
    """Ensure all four axis spines are visible in pure black."""
    for side in ("top", "bottom", "left", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#000000")
        ax.spines[side].set_linewidth(1.0)
