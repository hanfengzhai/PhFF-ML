"""Shared phase-field grid plotting and frame video helpers."""
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from .plot_style import (
    CBAR_SHRINK,
    GRID_CONTOUR_FIGSIZE,
    grid_contour_extent,
    save_grid_contour_figure,
    style_grid_contour_axes,
)

from . import plot_style  # noqa: F401


class PhasePlotIO:
    @staticmethod
    def natural_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

    @staticmethod
    def plot_phase_field_grid(
        grid_data, output_path, title="Phase Field", vmin=0.0, vmax=1.0,
        cmap="seismic", dpi=200, clean_plot=True):
        data = np.asarray(grid_data, dtype=np.float64)
        if clean_plot:
            from fracture_gen.generator import RandomCrackGenerator
            data = RandomCrackGenerator.prepare_scalar_field_for_plot(data).astype(np.float64)
        fig, ax = plt.subplots(figsize=GRID_CONTOUR_FIGSIZE)
        extent = grid_contour_extent(data.shape)
        im = ax.imshow(
            data, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower",
            aspect="equal", interpolation="bilinear", extent=extent)
        cbar = plt.colorbar(im, ax=ax, shrink=CBAR_SHRINK, pad=0.05)
        cbar.set_label(r"Phase field $\phi$", fontsize=15)
        cbar.ax.tick_params(labelsize=15)
        style_grid_contour_axes(ax, data.shape)
        plt.tight_layout()
        save_grid_contour_figure(fig, output_path, dpi=dpi, transparent=True)

    @staticmethod
    def create_video_from_frames(frames_dir, output_path, fps=10, imageio_mod=None):
        imageio = imageio_mod
        if imageio is None:
            try:
                import imageio as imageio
            except ImportError:
                imageio = None
        if imageio is None:
            tqdm.write("Warning: imageio not available, skipping video creation")
            return False
        png_files = sorted(
            glob.glob(os.path.join(frames_dir, "frame_*.png")),
            key=PhasePlotIO.natural_key)
        if not png_files:
            tqdm.write("Warning: No PNG frames found in {}".format(frames_dir))
            return False
        tqdm.write("Creating video from {} frames...".format(len(png_files)))
        try:
            with imageio.get_writer(output_path, fps=fps) as writer:
                for png_file in tqdm(png_files, desc="Writing video", leave=False):
                    image = imageio.imread(png_file)
                    writer.append_data(image)
            video_size = os.path.getsize(output_path) / (1024 * 1024)
            tqdm.write("Created video: {} ({:.2f} MB)".format(output_path, video_size))
            return True
        except Exception as e:
            tqdm.write("Warning: Failed to create video: {}".format(e))
            import traceback
            traceback.print_exc()
            return False
