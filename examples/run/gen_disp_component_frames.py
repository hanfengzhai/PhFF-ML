#!/usr/bin/env python3
"""Generate u_x and u_y contour frames for every step in a random-crack config.

Reads ``step_data.npz`` (displacement shape T×2×H×W, metres) and writes:
  frames_ux/frame_{:05d}.png
  frames_uy/frame_{:05d}.png

Uses a symmetric seismic colormap with a fixed scale per component (all steps)
and labels in mm for schematic use.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()
from fracture_gen.generator import RandomCrackGenerator  # noqa: E402
from src.plot_style import (  # noqa: E402
    CBAR_SHRINK,
    DISPLACEMENT_UX_CBAR_LABEL,
    DISPLACEMENT_UY_CBAR_LABEL,
    GRID_CONTOUR_FIGSIZE,
    M_TO_MM,
    ensure_plot_style,
    grid_contour_extent,
    save_grid_contour_figure,
    style_grid_contour_axes,
)


def _sym_limits(arr):
    m = float(np.max(np.abs(arr)))
    return (-m, m) if m > 0 else (-1.0, 1.0)


def _save_frame(grid_mm, path, vmin, vmax, cbar_label, dpi, transparent):
    ensure_plot_style()
    grid_mm = RandomCrackGenerator.prepare_scalar_field_for_plot(
        grid_mm / M_TO_MM, hole_sentinel=0.0) * M_TO_MM
    fig, ax = plt.subplots(figsize=GRID_CONTOUR_FIGSIZE)
    extent = grid_contour_extent(grid_mm.shape)
    im = ax.imshow(
        grid_mm, cmap="seismic", vmin=vmin, vmax=vmax, origin="lower",
        aspect="equal", interpolation="bilinear", extent=extent)
    cbar = fig.colorbar(im, ax=ax, shrink=CBAR_SHRINK, pad=0.05)
    cbar.set_label(cbar_label, fontsize=15)
    cbar.ax.tick_params(labelsize=15)
    style_grid_contour_axes(ax, grid_mm.shape)
    fig.tight_layout()
    save_grid_contour_figure(fig, path, dpi=dpi, transparent=transparent)


def main():
    p = argparse.ArgumentParser(description="Export u_x/u_y frames from step_data.npz.")
    p.add_argument(
        "--config_dir",
        type=str,
        required=True,
        help="Path to config_XXX (must contain step_data.npz).")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument(
        "--opaque", action="store_true",
        help="Use white background instead of transparent PNG.")
    args = p.parse_args()

    config_dir = os.path.abspath(args.config_dir)
    npz_path = os.path.join(config_dir, "step_data.npz")
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(npz_path)

    with np.load(npz_path) as z:
        disp = np.asarray(z["displacement"], dtype=np.float32)
    if disp.ndim != 4 or disp.shape[1] != 2:
        raise ValueError(f"Expected displacement (T,2,H,W), got {disp.shape}")

    ux = np.nan_to_num(disp[:, 0], nan=0.0)
    uy = np.nan_to_num(disp[:, 1], nan=0.0)
    T = ux.shape[0]
    ux_lo, ux_hi = _sym_limits(ux)
    uy_lo, uy_hi = _sym_limits(uy)
    ux_lo_mm, ux_hi_mm = ux_lo * M_TO_MM, ux_hi * M_TO_MM
    uy_lo_mm, uy_hi_mm = uy_lo * M_TO_MM, uy_hi * M_TO_MM

    out_ux = os.path.join(config_dir, "frames_ux")
    out_uy = os.path.join(config_dir, "frames_uy")
    os.makedirs(out_ux, exist_ok=True)
    os.makedirs(out_uy, exist_ok=True)

    print(f"Config: {config_dir}")
    print(f"Steps: {T}, ux in [{ux_lo_mm:.4g}, {ux_hi_mm:.4g}] mm, "
          f"uy in [{uy_lo_mm:.4g}, {uy_hi_mm:.4g}] mm")

    for t in tqdm(range(T), desc="u_x / u_y frames"):
        _save_frame(
            ux[t] * M_TO_MM,
            os.path.join(out_ux, f"frame_{t:05d}.png"),
            ux_lo_mm, ux_hi_mm, DISPLACEMENT_UX_CBAR_LABEL, args.dpi, not args.opaque)
        _save_frame(
            uy[t] * M_TO_MM,
            os.path.join(out_uy, f"frame_{t:05d}.png"),
            uy_lo_mm, uy_hi_mm, DISPLACEMENT_UY_CBAR_LABEL, args.dpi, not args.opaque)

    print(f"Wrote {T} frames to {out_ux}")
    print(f"Wrote {T} frames to {out_uy}")


if __name__ == "__main__":
    main()
