"""Shared phase-field grid plotting and frame video helpers."""
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from . import plot_style  # noqa: F401


class PhasePlotIO:
    @staticmethod
    def natural_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

    @staticmethod
    def plot_phase_field_grid(
        grid_data, output_path, title="Phase Field", vmin=0.0, vmax=1.0,
        cmap="seismic", dpi=200):
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(
            grid_data, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower",
            aspect="equal", interpolation="bilinear")
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.05)
        cbar.set_label(r"Phase field $\phi$", fontsize=15)
        cbar.ax.tick_params(labelsize=15)
        ax.set_xlabel(r"$x$", fontsize=15)
        ax.set_ylabel(r"$y$", fontsize=15)
        ax.set_title(title, fontsize=15, pad=15)
        ax.grid(True, alpha=0.15, linestyle="--", linewidth=0.25)
        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close()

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
