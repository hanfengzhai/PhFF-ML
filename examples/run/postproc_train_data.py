"""Post-process phase_evolution npz/pth: truncate, replot frames, videos.

Phase-field frame IO/plots: see ``fracture_gen.phase_plots`` (``PhasePlotIO``).
"""
import argparse
import glob
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()

try:
    import torch
except ImportError:
    torch = None

from fracture_gen.phase_plots import PhasePlotIO


class PostProcessor(PhasePlotIO):
    @staticmethod
    def replot_frames_from_pth(config_dir, pth_path, frames_dir="frames", dpi=200,
                               last_n_frames=100, create_video=True, fps=10):
        if torch is None:
            tqdm.write("Warning: PyTorch not available, skipping PTH frame generation")
            return []
        if not os.path.exists(pth_path):
            tqdm.write("Warning: PTH file not found: {}".format(pth_path))
            return []
        try:
            phase_data = torch.load(pth_path, map_location="cpu")
            if isinstance(phase_data, torch.Tensor):
                data_array = phase_data
            elif isinstance(phase_data, dict) and "phase_field" in phase_data:
                data_array = phase_data["phase_field"]
            else:
                tqdm.write("Warning: Unexpected PTH format in {}".format(pth_path))
                return []
            if data_array.ndim != 3:
                tqdm.write("Warning: Expected 3D tensor (time, H, W), got shape {}".format(
                    data_array.shape))
                return []
            num_frames, height, width = data_array.shape
            pth_size = os.path.getsize(pth_path) / (1024 * 1024)
            tqdm.write("PTH dimensions: {} (time={}, height={}, width={}, {:.2f} MB)".format(
                data_array.shape, num_frames, height, width, pth_size))
            frames_output_dir = os.path.join(config_dir, frames_dir)
            os.makedirs(frames_output_dir, exist_ok=True)
            start_idx = max(0, num_frames - last_n_frames)
            frames_to_plot = data_array[start_idx:].cpu().numpy()
            num_plot_frames = len(frames_to_plot)
            tqdm.write("Plotting last {} frames from PTH (indices {} to {})...".format(
                num_plot_frames, start_idx, num_frames - 1))
            for local_idx, frame_data in enumerate(
                    tqdm(frames_to_plot, desc="Plotting frames", leave=False)):
                global_idx = start_idx + local_idx
                frame_path = os.path.join(frames_output_dir, "frame_{:05d}.png".format(global_idx))
                PostProcessor.plot_phase_field_grid(
                    frame_data, frame_path,
                    title="Phase Field Evolution (Step {})".format(global_idx),
                    cmap="seismic", dpi=dpi)
            tqdm.write("Plotted {} frame plots in {}".format(num_plot_frames, frames_output_dir))
            if create_video:
                video_path = os.path.join(config_dir, "phase_evolution.mp4")
                PostProcessor.create_video_from_frames(frames_output_dir, video_path, fps=fps)
            return list(range(start_idx, num_frames))
        except Exception as e:
            tqdm.write("Warning: Failed to plot frames from {}: {}".format(pth_path, e))
            import traceback
            traceback.print_exc()
            return []

    @staticmethod
    def replot_frames_from_npz(config_dir, npz_path, frames_dir="frames", dpi=200,
                               last_n_frames=100, create_video=True, fps=10):
        if not os.path.exists(npz_path):
            tqdm.write("Warning: NPZ file not found: {}".format(npz_path))
            return []
        try:
            with np.load(npz_path) as data:
                if "phase_field" not in data:
                    tqdm.write("Warning: 'phase_field' key not found in {}".format(npz_path))
                    return []
                phase_data = data["phase_field"]
            num_frames, height, width = phase_data.shape
            npz_size = os.path.getsize(npz_path) / (1024 * 1024)
            tqdm.write("NPZ dimensions: {} (time={}, height={}, width={}, {:.2f} MB)".format(
                phase_data.shape, num_frames, height, width, npz_size))
            frames_output_dir = os.path.join(config_dir, frames_dir)
            os.makedirs(frames_output_dir, exist_ok=True)
            start_idx = max(0, num_frames - last_n_frames)
            frames_to_plot = phase_data[start_idx:]
            num_plot_frames = len(frames_to_plot)
            tqdm.write("Replotting last {} frames from NPZ (indices {} to {})...".format(
                num_plot_frames, start_idx, num_frames - 1))
            for local_idx, frame_data in enumerate(
                    tqdm(frames_to_plot, desc="Plotting frames", leave=False)):
                global_idx = start_idx + local_idx
                frame_path = os.path.join(frames_output_dir, "frame_{:05d}.png".format(global_idx))
                PostProcessor.plot_phase_field_grid(
                    frame_data, frame_path,
                    title="Phase Field Evolution (Step {})".format(global_idx),
                    cmap="seismic", dpi=dpi)
            tqdm.write("Replotted {} frame plots in {}".format(num_plot_frames, frames_output_dir))
            if create_video:
                video_path = os.path.join(config_dir, "phase_evolution.mp4")
                PostProcessor.create_video_from_frames(frames_output_dir, video_path, fps=fps)
            return list(range(start_idx, num_frames))
        except Exception as e:
            tqdm.write("Warning: Failed to replot frames from {}: {}".format(npz_path, e))
            import traceback
            traceback.print_exc()
            return []

    @staticmethod
    def truncate_pth_to_last_n_steps(pth_path, n_steps=100):
        if torch is None:
            tqdm.write("Warning: PyTorch not available, skipping PTH truncation")
            return False
        if not os.path.exists(pth_path):
            tqdm.write("Warning: PTH file not found: {}".format(pth_path))
            return False
        try:
            torch_data = torch.load(pth_path, map_location="cpu")
            if isinstance(torch_data, torch.Tensor):
                data_array = torch_data
            elif isinstance(torch_data, dict) and "phase_field" in torch_data:
                data_array = torch_data["phase_field"]
            else:
                tqdm.write("Warning: Unexpected PTH format in {}".format(pth_path))
                return False
            if data_array.ndim != 3:
                tqdm.write("Warning: Expected 3D tensor (time, H, W), got shape {}".format(
                    data_array.shape))
                return False
            time_steps, height, width = data_array.shape
            pth_size = os.path.getsize(pth_path) / (1024 * 1024)
            tqdm.write("PTH dimensions: {} (time={}, height={}, width={}, {:.2f} MB)".format(
                data_array.shape, time_steps, height, width, pth_size))
            if time_steps <= n_steps:
                tqdm.write("Skipping {}: already has {} <= {} steps".format(
                    pth_path, time_steps, n_steps))
                return True
            truncated_data = data_array[-n_steps:]
            assert truncated_data.shape == (n_steps, height, width), (
                "Truncated shape mismatch: {} != ({}, {}, {})".format(
                    truncated_data.shape, n_steps, height, width))
            torch.save(truncated_data, pth_path)
            pth_size_after = os.path.getsize(pth_path) / (1024 * 1024)
            tqdm.write("PTH dimensions after truncation: {} ({:.2f} MB)".format(
                truncated_data.shape, pth_size_after))
            tqdm.write("Truncated PTH: {} ({} -> {} steps)".format(
                pth_path, time_steps, n_steps))
            return True
        except Exception as e:
            tqdm.write("Warning: Failed to truncate PTH file {}: {}".format(pth_path, e))
            import traceback
            traceback.print_exc()
            return False

    @staticmethod
    def generate_pth_from_npz(npz_path, pth_path, n_steps=100):
        if torch is None:
            tqdm.write("Warning: PyTorch not available, skipping PTH generation from NPZ")
            return False
        if not os.path.exists(npz_path):
            tqdm.write("Warning: NPZ file not found: {}".format(npz_path))
            return False
        if os.path.exists(pth_path):
            tqdm.write("Warning: PTH file already exists: {}, skipping generation".format(pth_path))
            return False
        try:
            with np.load(npz_path) as data:
                if "phase_field" not in data:
                    tqdm.write("Warning: 'phase_field' key not found in {}".format(npz_path))
                    return False
                phase_data = data["phase_field"]
            if phase_data.ndim != 3:
                tqdm.write("Warning: Expected 3D array (time, H, W), got shape {}".format(
                    phase_data.shape))
                return False
            time_steps, height, width = phase_data.shape
            npz_size = os.path.getsize(npz_path) / (1024 * 1024)
            tqdm.write("NPZ dimensions: {} ({:.2f} MB)".format(phase_data.shape, npz_size))
            start_idx = max(0, time_steps - n_steps)
            truncated_data = phase_data[start_idx:]
            num_truncated = len(truncated_data)
            if num_truncated != n_steps:
                tqdm.write("Warning: NPZ has only {} steps, using last {} (requested {})".format(
                    time_steps, num_truncated, n_steps))
            torch_tensor = torch.from_numpy(truncated_data).float()
            torch.save(torch_tensor, pth_path)
            pth_size = os.path.getsize(pth_path) / (1024 * 1024)
            tqdm.write("Generated PTH from NPZ: {} ({:.2f} MB)".format(pth_path, pth_size))
            return True
        except Exception as e:
            tqdm.write("Warning: Failed to generate PTH from NPZ {}: {}".format(npz_path, e))
            import traceback
            traceback.print_exc()
            return False

    @staticmethod
    def delete_frames_dir(config_dir, frames_dir="frames"):
        frames_path = os.path.join(config_dir, frames_dir)
        if os.path.isdir(frames_path):
            try:
                import shutil
                shutil.rmtree(frames_path)
                tqdm.write("Deleted frames directory: {}".format(frames_path))
                return True
            except Exception as e:
                tqdm.write("Warning: Failed to delete frames directory {}: {}".format(
                    frames_path, e))
                return False
        return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Post-process training data: PTH truncation and phase videos")
    parser.add_argument("--data_dir", type=str, default="ResultsDir_random_cracks",
                        help="Root directory containing config_* subdirectories")
    parser.add_argument("--last_n_steps", type=int, default=100,
                        help="Number of last timesteps for PTH files and videos (default: 100)")
    parser.add_argument("--dpi", type=int, default=200, help="DPI for frame plots (default: 200)")
    parser.add_argument("--fps", type=int, default=10, help="FPS for video creation (default: 10)")
    args = parser.parse_args()

    data_dir = args.data_dir
    if not os.path.isdir(data_dir):
        tqdm.write("Error: Data directory not found: {}".format(data_dir))
        raise SystemExit(1)

    config_dirs = sorted(glob.glob(os.path.join(data_dir, "config_*")), key=PostProcessor.natural_key)
    if not config_dirs:
        tqdm.write("Warning: No config_* directories found in {}".format(data_dir))
        raise SystemExit(1)

    tqdm.write("Data directory: {}".format(data_dir))
    tqdm.write("Number of configurations: {}".format(len(config_dirs)))
    tqdm.write("Last N steps: {}".format(args.last_n_steps))
    tqdm.write("Video FPS: {}".format(args.fps))

    pth_processed = pth_generated = pth_truncated = videos_created = 0

    for config_dir in tqdm(config_dirs, desc="Processing configurations"):
        pth_path = os.path.join(config_dir, "phase_evolution.pth")
        npz_path = os.path.join(config_dir, "phase_evolution.npz")
        video_path = os.path.join(config_dir, "phase_evolution.mp4")

        if os.path.isfile(pth_path):
            if PostProcessor.truncate_pth_to_last_n_steps(pth_path, n_steps=args.last_n_steps):
                pth_processed += 1
                pth_truncated += 1
            PostProcessor.delete_frames_dir(config_dir, frames_dir="frames")
            frames = PostProcessor.replot_frames_from_pth(
                config_dir, pth_path, frames_dir="frames", dpi=args.dpi,
                last_n_frames=args.last_n_steps, create_video=True, fps=args.fps)
            if frames and os.path.isfile(video_path):
                videos_created += 1
        elif os.path.isfile(npz_path):
            if PostProcessor.generate_pth_from_npz(npz_path, pth_path, n_steps=args.last_n_steps):
                pth_processed += 1
                pth_generated += 1
            PostProcessor.delete_frames_dir(config_dir, frames_dir="frames")
            frames = PostProcessor.replot_frames_from_pth(
                config_dir, pth_path, frames_dir="frames", dpi=args.dpi,
                last_n_frames=args.last_n_steps, create_video=True, fps=args.fps)
            if frames and os.path.isfile(video_path):
                videos_created += 1

    tqdm.write("\nTotal configurations processed: {}".format(len(config_dirs)))
    tqdm.write("PTH files processed: {}".format(pth_processed))
    tqdm.write("PTH files generated from NPZ: {}".format(pth_generated))
    tqdm.write("PTH files truncated: {}".format(pth_truncated))
    tqdm.write("Videos created: {}".format(videos_created))
