"""Unified 3-act overview figure: BVP schematic + response curve + field snapshots."""

import os
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from scipy.interpolate import griddata

from .style import (
    MILESTONE_PALETTE,
    FieldRowSpec,
    MilestoneMarker,
    OverviewSpec,
    apply_publication_style,
    canonical_width_in,
    save_locked_width,
    style_boxed_axes,
)


def _read_vtu_scalar_grid(vtu_path: str, grid_n: int = 256, extent=(-0.5, 0.5, -0.5, 0.5)) -> np.ndarray:
    """Interpolate a scalar VTU field onto a uniform Cartesian grid."""
    import pyvista as pv

    mesh = pv.read(vtu_path)
    pts = np.asarray(mesh.points)[:, :2]
    arr_name = mesh.point_data.keys()[0]
    vals = np.asarray(mesh.point_data[arr_name], dtype=float).ravel()
    gx = np.linspace(extent[0], extent[1], grid_n)
    gy = np.linspace(extent[2], extent[3], grid_n)
    xx, yy = np.meshgrid(gx, gy)
    grid = griddata(pts, vals, (xx, yy), method="linear")
    if np.isnan(grid).any():
        nearest = griddata(pts, vals, (xx, yy), method="nearest")
        grid = np.where(np.isnan(grid), nearest, grid)
    return grid


def _read_vtu_vector_grids(
    vtu_path: str, grid_n: int = 256, extent=(-0.5, 0.5, -0.5, 0.5), scale: float = 1.0e3
) -> List[np.ndarray]:
    """Interpolate a 2D vector VTU field onto uniform Cartesian grids."""
    import pyvista as pv

    mesh = pv.read(vtu_path)
    pts = np.asarray(mesh.points)[:, :2]
    arr_name = mesh.point_data.keys()[0]
    vals = np.asarray(mesh.point_data[arr_name], dtype=float) * scale
    gx = np.linspace(extent[0], extent[1], grid_n)
    gy = np.linspace(extent[2], extent[3], grid_n)
    xx, yy = np.meshgrid(gx, gy)
    out = []
    for comp in range(2):
        grid = griddata(pts, vals[:, comp], (xx, yy), method="linear")
        if np.isnan(grid).any():
            nearest = griddata(pts, vals[:, comp], (xx, yy), method="nearest")
            grid = np.where(np.isnan(grid), nearest, grid)
        out.append(grid)
    return out


def load_slit_benchmark_arrays(data_dir: str, grid_n: int = 256) -> Dict[str, object]:
    """Load response curve and milestone VTU fields from a slit-crack directory."""
    curve = np.loadtxt(os.path.join(data_dir, "ForcevsDisp.txt"))
    u_mm = curve[:, 0] * 1.0e3
    f_n = curve[:, 1]
    n_steps = len(u_mm)
    idx_map = {
        "t0": 0,
        "t1": n_steps // 2,
        "t2": int(np.argmax(f_n)),
        "t3": n_steps - 1,
    }
    vtu_dir = os.path.join(data_dir, "vtu")
    snapshots: Dict[int, Dict[str, np.ndarray]] = {}
    for idx in sorted(set(idx_map.values())):
        phi = _read_vtu_scalar_grid(os.path.join(vtu_dir, f"phi{idx:06d}.vtu"), grid_n=grid_n)
        ux, uy = _read_vtu_vector_grids(
            os.path.join(vtu_dir, f"displacement{idx:06d}.vtu"), grid_n=grid_n, scale=1.0e3
        )
        snapshots[idx] = {"phi": phi, "ux": ux, "uy": uy}
    return {
        "u_mm": u_mm,
        "f_n": f_n,
        "idx_map": idx_map,
        "snapshots": snapshots,
    }


def _draw_bvp_schematic(ax: plt.Axes, spec: OverviewSpec) -> None:
    """Draw a pure-vector 2D boundary-value schematic with zero clutter."""
    xmin, xmax, ymin, ymax = spec.domain_extent
    w = xmax - xmin
    h = ymax - ymin

    # Domain square
    rect = Rectangle((xmin, ymin), w, h, facecolor="#ffffff", edgecolor="#000000", linewidth=1.3, zorder=2)
    ax.add_patch(rect)

    # Pre-crack slit
    (x0, y0), (x1, y1) = spec.precrack_segment
    ax.plot([x0, x1], [y0, y1], color="#000000", linewidth=3.2, solid_capstyle="butt", zorder=4)
    ax.text(0.5 * (x0 + x1), y0 + 0.055 * h, spec.precrack_label, ha="center", va="bottom", fontsize=15, color="#000000", zorder=5)
    ax.text(0.5 * (x0 + x1) + 0.04 * w, y0 - 0.055 * h, r"$a_0 = 0.5\,\mathrm{m}$", ha="center", va="top", fontsize=15, color="#000000", zorder=5)

    # Top tensile arrows
    arrow_xs = np.linspace(xmin + 0.1 * w, xmax - 0.1 * w, 7)
    for ax_x in arrow_xs:
        ax.annotate(
            "",
            xy=(ax_x, ymax + 0.17 * h),
            xytext=(ax_x, ymax + 0.015 * h),
            arrowprops=dict(arrowstyle="-|>", color="#b42318", lw=1.5, mutation_scale=12),
            zorder=4,
        )
    ax.text(0.5 * (xmin + xmax), ymax + 0.21 * h, spec.top_bc_label, ha="center", va="bottom", fontsize=15, color="#000000")

    # Bottom clamped triangles + ground line
    tri_xs = np.linspace(xmin + 0.1 * w, xmax - 0.1 * w, 7)
    tri_h = 0.065 * h
    tri_w = 0.045 * w
    for tx in tri_xs:
        tri = Polygon(
            [(tx, ymin), (tx - tri_w, ymin - tri_h), (tx + tri_w, ymin - tri_h)],
            closed=True,
            facecolor="#ffffff",
            edgecolor="#000000",
            linewidth=1.1,
            zorder=3,
        )
        ax.add_patch(tri)
    ax.plot([xmin - 0.04 * w, xmax + 0.04 * w], [ymin - tri_h, ymin - tri_h], color="#000000", linewidth=1.3, zorder=3)
    ax.text(0.5 * (xmin + xmax), ymin - tri_h - 0.04 * h, spec.bottom_bc_label, ha="center", va="top", fontsize=15, color="#000000")

    # Domain dimension bar on left
    dim_x = xmin - 0.10 * w
    ax.annotate("", xy=(dim_x, ymax), xytext=(dim_x, ymin), arrowprops=dict(arrowstyle="<->", color="#000000", lw=1.0))
    ax.text(dim_x - 0.04 * w, 0.5 * (ymin + ymax), spec.domain_length_label, rotation=90, ha="right", va="center", fontsize=15, color="#000000")

    # Compact (x, y) coordinate triad in bottom-right interior corner
    ox, oy = xmax - 0.27 * w, ymin + 0.10 * h
    ax.annotate("", xy=(ox + 0.13 * w, oy), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.0, mutation_scale=9))
    ax.annotate("", xy=(ox, oy + 0.13 * h), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.0, mutation_scale=9))
    ax.text(ox + 0.15 * w, oy, r"$x$", ha="left", va="center", fontsize=15, color="#000000")
    ax.text(ox, oy + 0.15 * h, r"$y$", ha="center", va="bottom", fontsize=15, color="#000000")

    ax.set_xlim(xmin - 0.24 * w, xmax + 0.08 * w)
    ax.set_ylim(ymin - 0.22 * h, ymax + 0.34 * h)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def render_domain_overview(
    data: Dict[str, object],
    spec: OverviewSpec,
    output_pdf: str,
    output_png: Optional[str] = None,
) -> None:
    """Render the unified 3-act overview figure (setup, response curve, field matrix)."""
    apply_publication_style(font_size=15)

    w_in = canonical_width_in(0.82)
    fig = plt.figure(figsize=(w_in, 9.6))
    fig.subplots_adjust(left=0.10, right=0.88, top=0.95, bottom=0.05)

    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.92], hspace=0.28)
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[0.40, 0.60], wspace=0.25)

    # (a) BVP schematic
    ax_a = fig.add_subplot(gs_top[0, 0])
    _draw_bvp_schematic(ax_a, spec)
    ax_a.text(-0.14, 1.04, "(a)", transform=ax_a.transAxes, fontsize=15, ha="left", va="bottom", color="#000000")

    # (b) Macroscopic F-u curve
    ax_b = fig.add_subplot(gs_top[0, 1])
    u_mm = np.asarray(data["u_mm"])
    f_n = np.asarray(data["f_n"])
    ax_b.plot(u_mm, f_n, color="#000000", linewidth=2.0, zorder=2)

    for m in spec.milestones:
        ux_pt = float(u_mm[m.index])
        fy_pt = float(f_n[m.index])
        ax_b.plot(
            ux_pt,
            fy_pt,
            marker="o",
            markersize=9.5,
            markerfacecolor=m.color,
            markeredgecolor="#000000",
            markeredgewidth=1.1,
            zorder=4,
        )
        dx, dy = (0.0, -20.0) if m.label != "$t_2$" else (-14.0, -20.0)
        if m.label == "$t_3$":
            dx, dy = (-4.0, 14.0)
        ax_b.annotate(
            m.label,
            xy=(ux_pt, fy_pt),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=15,
            color="#000000",
        )

    ax_b.set_xlabel(spec.response_xlabel, labelpad=4)
    ax_b.set_ylabel(spec.response_ylabel, labelpad=4)
    ax_b.set_ylim(-40, float(np.max(f_n)) * 1.10)
    ax_b.grid(True, linestyle="-", linewidth=0.5, alpha=0.30, color="#888888")
    style_boxed_axes(ax_b)
    ax_b.text(-0.14, 1.04, "(b)", transform=ax_b.transAxes, fontsize=15, ha="left", va="bottom", color="#000000")

    # (c) 3 x N_milestones field evolution matrix
    n_rows = len(spec.field_rows)
    n_cols = len(spec.milestones)
    gs_bot = gs[1].subgridspec(
        n_rows,
        n_cols + 1,
        width_ratios=[1.0] * n_cols + [0.07],
        wspace=0.06,
        hspace=0.09,
    )

    snapshots = data["snapshots"]
    for r, row_spec in enumerate(spec.field_rows):
        arrays = [row_spec.extractor(snapshots, m.index) for m in spec.milestones]
        if row_spec.symmetric:
            lim = max(float(np.max(np.abs(a))) for a in arrays) or 1.0
            vmin = -lim if row_spec.vmin is None else row_spec.vmin
            vmax = lim if row_spec.vmax is None else row_spec.vmax
        else:
            vmin = min(float(np.min(a)) for a in arrays) if row_spec.vmin is None else row_spec.vmin
            vmax = max(float(np.max(a)) for a in arrays) if row_spec.vmax is None else row_spec.vmax

        im_last = None
        for c, (m, arr) in enumerate(zip(spec.milestones, arrays)):
            ax = fig.add_subplot(gs_bot[r, c])
            im_last = ax.imshow(
                arr,
                cmap=row_spec.cmap,
                vmin=vmin,
                vmax=vmax,
                origin="lower",
                aspect="equal",
                interpolation="bilinear",
                extent=spec.domain_extent,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            style_boxed_axes(ax)
            if r == 0:
                ax.plot(
                    0.36,
                    1.10,
                    marker="o",
                    markersize=8.5,
                    markerfacecolor=m.color,
                    markeredgecolor="#000000",
                    markeredgewidth=1.0,
                    transform=ax.transAxes,
                    clip_on=False,
                )
                ax.text(
                    0.46,
                    1.10,
                    m.label,
                    transform=ax.transAxes,
                    ha="left",
                    va="center",
                    fontsize=15,
                    color="#000000",
                    clip_on=False,
                )
            if c == 0:
                ax.set_ylabel(row_spec.label, fontsize=15, labelpad=6, color="#000000")
            if r == 0 and c == 0:
                ax.text(-0.28, 1.12, "(c)", transform=ax.transAxes, fontsize=15, ha="left", va="bottom", color="#000000")

        host = fig.add_subplot(gs_bot[r, n_cols])
        host.axis("off")
        cax = host.inset_axes([0.15, 0.08, 0.85, 0.84])
        if r == 2:
            ticks = [0.0, 0.2, 0.4, 0.6, 0.8]
        else:
            ticks = np.linspace(vmin, vmax, 5)
        cbar = fig.colorbar(im_last, cax=cax, ticks=ticks)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        cbar.ax.tick_params(labelsize=15, colors="#000000")
        cbar.outline.set_edgecolor("#000000")
        cbar.outline.set_linewidth(0.9)

    save_locked_width(fig, output_pdf, output_png, tex_width_frac=0.82)
    plt.close(fig)
