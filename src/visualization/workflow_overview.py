"""Workflow overview schematic (history + sparse step-k conditioning -> model -> full state)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.ndimage import zoom

from ..surrogate.schema import StateSpec, default_fracture_state_spec
from .style import FieldRowSpec, apply_publication_style, canonical_width_in, save_locked_width, style_boxed_axes


@dataclass(frozen=True)
class WorkflowRenderSpec:
    """Visual configuration for the 4-column surrogate workflow figure."""

    history_title: str = r"History $\mathcal{T}$ ($k{-}10\ldots k{-}1$)"
    input_title: str = r"Step $k$ (input)"
    output_title: str = r"Output $\hat{X}_k$ (step $k$)"
    model_label: str = "CNN2D\nConvGRU"
    withheld_label: str = "Withheld\n" + r"($\phi_k$ masked)"
    coarse_tag: str = r"$32{\times}32$"
    model_facecolor: str = "#f3e8ff"
    withheld_facecolor: str = "#f4f4f5"
    figsize: tuple[float, float] = (canonical_width_in(1.0), canonical_width_in(1.0) * 0.5)
    font_size: int = 15


def _bilinear_downsample_upsample(field: np.ndarray, coarse_n: int) -> np.ndarray:
    """Downsample a 2D field to (coarse_n, coarse_n) and bilinearly upsample back."""
    h, w = field.shape
    coarse = zoom(field, (coarse_n / h, coarse_n / w), order=1)
    return zoom(coarse, (h / coarse_n, w / coarse_n), order=1)


def load_workflow_frames(
    npz_path: str | Path,
    *,
    history_indices: Sequence[int] = (155, 160, 164),
    target_index: int = 165,
    coarse_n: int = 32,
    state_spec: StateSpec | None = None,
) -> dict[str, object]:
    """Load real simulation frames for history stack, coarse step-k input, and target."""
    spec = state_spec or default_fracture_state_spec()
    scalar_raw, vector_raw = spec.load_trajectory(npz_path)
    scalar_name = spec.scalar_field_name
    vec_specs = spec.vector_specs()

    def _frame_at(idx: int) -> dict[str, np.ndarray]:
        frame = {scalar_name: scalar_raw[idx] * spec.scalar_spec().unit_scale}
        for c_idx, vspec in enumerate(vec_specs):
            frame[vspec.name] = vector_raw[idx, c_idx] * vspec.unit_scale
        return frame

    hist_frames = [_frame_at(idx) for idx in history_indices]
    target = _frame_at(target_index)
    coarse_input = {
        vspec.name: _bilinear_downsample_upsample(target[vspec.name], coarse_n)
        for vspec in vec_specs
    }
    return {
        "history": hist_frames,
        "coarse_input": coarse_input,
        "target": target,
    }


def _make_norm(values: np.ndarray, spec: FieldRowSpec):
    """Build a consistent linear or zero-centered diverging normalization."""
    if spec.symmetric:
        vmax = max(float(np.max(np.abs(values))), 1e-4)
        return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    vmin = 0.0 if spec.vmin is None else spec.vmin
    vmax = float(np.max(values)) if spec.vmax is None else spec.vmax
    if vmax <= vmin:
        vmax = vmin + 1e-4
    return plt.Normalize(vmin=vmin, vmax=vmax)


def _draw_orthogonal_polyline(
    ax_bg: Axes,
    points: Sequence[tuple[float, float]],
    *,
    arrow_end: bool = False,
    lw: float = 1.4,
) -> None:
    """Draw a crisp pure-black orthogonal connector, optionally ending with an arrow."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    if arrow_end and len(points) >= 2:
        if len(points) > 2:
            ax_bg.plot(xs[:-1], ys[:-1], color="#000000", lw=lw, solid_capstyle="butt", zorder=5)
        arrow = FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color="#000000",
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
        ax_bg.add_patch(arrow)
    else:
        ax_bg.plot(xs, ys, color="#000000", lw=lw, solid_capstyle="butt", zorder=5)


def _overlay_coarse_grid(ax: Axes, shape: tuple[int, int], grid_lines: int = 16) -> None:
    """Overlay a subtle uniform grid on coarse-input panels to convey sparse sampling."""
    h, w = shape
    for pos in np.linspace(0, w, grid_lines + 1)[1:-1]:
        ax.axvline(pos, color="#333333", lw=0.35, alpha=0.25, zorder=4)
    for pos in np.linspace(0, h, grid_lines + 1)[1:-1]:
        ax.axhline(pos, color="#333333", lw=0.35, alpha=0.25, zorder=4)


def render_workflow_overview(
    frames: dict[str, object],
    *,
    field_specs: Sequence[FieldRowSpec],
    output_pdf: str | Path,
    output_png: str | Path | None = None,
    render_spec: WorkflowRenderSpec | None = None,
) -> None:
    """Render the 4-column measurement-conditioned workflow schematic."""
    cfg = render_spec or WorkflowRenderSpec()
    apply_publication_style(font_size=cfg.font_size)

    fig = plt.figure(figsize=cfg.figsize, facecolor="white")
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.set_xticks([])
    ax_bg.set_yticks([])

    row_keys = ("phi", "ux", "uy")
    row_ys = (0.64, 0.34, 0.04)
    w_panel = 0.12
    h_panel = 0.24

    history_frames: list[dict[str, np.ndarray]] = frames["history"]  # type: ignore[assignment]
    coarse_input: dict[str, np.ndarray] = frames["coarse_input"]  # type: ignore[assignment]
    target: dict[str, np.ndarray] = frames["target"]  # type: ignore[assignment]

    norms = {}
    for key, spec in zip(row_keys, field_specs):
        stacked = np.stack([f[key] for f in history_frames] + [target[key]], axis=0)
        norms[key] = _make_norm(stacked, spec)

    # Column headers
    ax_bg.text(0.146, 0.945, cfg.history_title, ha="center", va="center", color="#000000")
    ax_bg.text(0.365, 0.945, cfg.input_title, ha="center", va="center", color="#000000")
    ax_bg.text(0.788, 0.945, cfg.output_title, ha="center", va="center", color="#000000")

    # Column 1: Staggered history stack + row labels
    for r_idx, (key, spec, y0) in enumerate(zip(row_keys, field_specs, row_ys)):
        ax_bg.text(0.046, y0 + h_panel * 0.5, spec.label, ha="right", va="center", color="#000000")
        for f_idx, frame in enumerate(history_frames):
            x_f = 0.060 + f_idx * 0.024
            y_f = y0 + f_idx * 0.015
            ax = fig.add_axes([x_f, y_f, w_panel, h_panel], zorder=2 + f_idx)
            ax.imshow(frame[key], cmap=spec.cmap, norm=norms[key], origin="lower", aspect="equal")
            style_boxed_axes(ax)
            ax.set_xticks([])
            ax.set_yticks([])

    # Collector bracket for History T
    _draw_orthogonal_polyline(ax_bg, [(0.233, 0.775), (0.243, 0.775)])
    _draw_orthogonal_polyline(ax_bg, [(0.233, 0.475), (0.243, 0.475)])
    _draw_orthogonal_polyline(ax_bg, [(0.233, 0.175), (0.243, 0.175)])
    _draw_orthogonal_polyline(ax_bg, [(0.243, 0.175), (0.243, 0.775)])

    # Column 2: Step k partial input (phi withheld, ux/uy coarse 32x32 -> 256x256)
    x_in = 0.305
    withheld_box = Rectangle(
        (x_in, row_ys[0]),
        w_panel,
        h_panel,
        facecolor=cfg.withheld_facecolor,
        edgecolor="#000000",
        linestyle="--",
        linewidth=1.3,
        zorder=3,
    )
    ax_bg.add_patch(withheld_box)
    ax_bg.text(
        x_in + w_panel * 0.5,
        row_ys[0] + h_panel * 0.5,
        cfg.withheld_label,
        ha="center",
        va="center",
        color="#000000",
        zorder=4,
    )

    for key, spec, y0 in zip(row_keys[1:], field_specs[1:], row_ys[1:]):
        ax = fig.add_axes([x_in, y0, w_panel, h_panel], zorder=3)
        arr = coarse_input[key]
        ax.imshow(arr, cmap=spec.cmap, norm=norms[key], origin="lower", aspect="equal")
        _overlay_coarse_grid(ax, arr.shape, grid_lines=16)
        ax.text(
            0.06,
            0.93,
            cfg.coarse_tag,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color="#000000",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#000000", lw=0.7, alpha=0.88),
            zorder=6,
        )
        style_boxed_axes(ax)
        ax.set_xticks([])
        ax.set_yticks([])

    # Collector bracket for coarse displacements (ux, uy)
    _draw_orthogonal_polyline(ax_bg, [(0.430, 0.46), (0.442, 0.46)])
    _draw_orthogonal_polyline(ax_bg, [(0.430, 0.16), (0.442, 0.16)])
    _draw_orthogonal_polyline(ax_bg, [(0.442, 0.16), (0.442, 0.46)])

    # Column 3: CNN2D--ConvGRU surrogate block + non-crossing orthogonal arrows
    model_x, model_y, model_w, model_h = 0.502, 0.330, 0.175, 0.260
    model_box = FancyBboxPatch(
        (model_x, model_y),
        model_w,
        model_h,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor=cfg.model_facecolor,
        edgecolor="#000000",
        linewidth=1.3,
        zorder=4,
    )
    ax_bg.add_patch(model_box)
    ax_bg.text(
        model_x + model_w * 0.5,
        model_y + model_h * 0.5,
        cfg.model_label,
        ha="center",
        va="center",
        color="#000000",
        zorder=5,
    )

    # Route History T cleanly through the open y=0.61 corridor above Row 1
    _draw_orthogonal_polyline(
        ax_bg,
        [(0.243, 0.475), (0.270, 0.475), (0.270, 0.610), (0.473, 0.610), (0.473, 0.510), (model_x, 0.510)],
        arrow_end=True,
    )
    # Route coarse (ux, uy) into lower port of model
    _draw_orthogonal_polyline(
        ax_bg,
        [(0.442, 0.310), (0.473, 0.310), (0.473, 0.410), (model_x, 0.410)],
        arrow_end=True,
    )

    # Output splitter from model to Column 4
    out_bar_x = 0.703
    _draw_orthogonal_polyline(ax_bg, [(model_x + model_w, 0.460), (out_bar_x, 0.460)])
    _draw_orthogonal_polyline(ax_bg, [(out_bar_x, 0.160), (out_bar_x, 0.760)])
    for y_c in (0.760, 0.460, 0.160):
        _draw_orthogonal_polyline(ax_bg, [(out_bar_x, y_c), (0.725, y_c)], arrow_end=True)

    # Column 4: Reconstructed state X_hat_k + vertical colorbars
    x_out = 0.728
    out_labels = (r"$\hat{\phi}_k$", r"$\hat{u}_{x,k}$ [mm]", r"$\hat{u}_{y,k}$ [mm]")
    for key, spec, y0, cb_label in zip(row_keys, field_specs, row_ys, out_labels):
        ax = fig.add_axes([x_out, y0, w_panel, h_panel], zorder=3)
        im = ax.imshow(target[key], cmap=spec.cmap, norm=norms[key], origin="lower", aspect="equal")
        style_boxed_axes(ax)
        ax.set_xticks([])
        ax.set_yticks([])

        cax = fig.add_axes([0.858, y0, 0.014, h_panel])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_edgecolor("#000000")
        cb.outline.set_linewidth(0.8)
        cb.ax.tick_params(colors="#000000", labelsize=cfg.font_size, length=3, width=0.8)
        if spec.symmetric:
            vmax = float(norms[key].vmax)
            vlim = round(vmax, 2) if vmax >= 0.02 else round(vmax, 3)
            cb.set_ticks([-vlim, 0.0, vlim])
        elif key == "phi":
            cb.set_ticks([0.0, 0.5, 1.0])
        else:
            vmax = float(norms[key].vmax)
            vtop = round(vmax, 2) if vmax >= 0.02 else round(vmax, 3)
            cb.set_ticks([0.0, vtop])
        cb.set_label(cb_label, color="#000000", labelpad=10 if key == "phi" else 5)

    save_locked_width(fig, output_pdf, output_png, tex_width_frac=1.0)
    plt.close(fig)
