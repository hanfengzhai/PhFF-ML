import numpy as np, os, glob, argparse, re
from tqdm import tqdm
import matplotlib.pyplot as plt

try:
    import torch
except ImportError:
    torch = None

try:
    import imageio
except ImportError:
    imageio = None

global plotting_params
plotting_params = {"font.family": "serif", "font.serif": ["Libertinus Serif"],
                   "mathtext.fontset": "cm", "xtick.labelsize": 15, "ytick.labelsize": 15,
                   "axes.labelsize": 15, "legend.fontsize": 15}
plt.rcParams.update(plotting_params)


class PostProcessor:
    @staticmethod
    def natural_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]

    @staticmethod
    def plot_phase_field_grid(grid_data, output_path, title='Phase Field', vmin=0.0, vmax=1.0, cmap='seismic', dpi=200):
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(grid_data, cmap=cmap, vmin=vmin, vmax=vmax, origin='lower', aspect='equal', interpolation='bilinear')
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.05)
        cbar.set_label(r'Phase field $\phi$', fontsize=15)
        cbar.ax.tick_params(labelsize=15)
        ax.set_xlabel(r'$x$', fontsize=15)
        ax.set_ylabel(r'$y$', fontsize=15)
        ax.set_title(title, fontsize=15, pad=15)
        ax.grid(True, alpha=0.15, linestyle='--', linewidth=0.25)
        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()

    @staticmethod
    def create_video_from_frames(frames_dir, output_path, fps=10):
        if imageio is None:
            tqdm.write(f"Warning: imageio not available, skipping video creation")
            return False
        png_files = sorted(glob.glob(os.path.join(frames_dir, 'frame_*.png')), key=PostProcessor.natural_key)
        if not png_files:
            tqdm.write(f"Warning: No PNG frames found in {frames_dir}")
            return False
        tqdm.write(f"Creating video from {len(png_files)} frames...")
        try:
            with imageio.get_writer(output_path, fps=fps) as writer:
                for png_file in tqdm(png_files, desc="Writing video", leave=False):
                    image = imageio.imread(png_file)
                    writer.append_data(image)
            video_size = os.path.getsize(output_path) / (1024 * 1024)
            tqdm.write(f"Created video: {output_path} ({video_size:.2f} MB)")
            return True
        except Exception as e:
            tqdm.write(f"Warning: Failed to create video: {e}")
            import traceback
            traceback.print_exc()
            return False

    @staticmethod
    def replot_frames_from_pth(config_dir, pth_path, frames_dir='frames', dpi=200, last_n_frames=100, create_video=True, fps=10):
        if torch is None:
            tqdm.write(f"Warning: PyTorch not available, skipping PTH frame generation")
            return []
        if not os.path.exists(pth_path):
            tqdm.write(f"Warning: PTH file not found: {pth_path}")
            return []
        try:
            phase_data = torch.load(pth_path, map_location='cpu')
            if isinstance(phase_data, torch.Tensor):
                data_array = phase_data
            elif isinstance(phase_data, dict) and 'phase_field' in phase_data:
                data_array = phase_data['phase_field']
            else:
                tqdm.write(f"Warning: Unexpected PTH format in {pth_path}")
                return []
            if data_array.ndim != 3:
                tqdm.write(f"Warning: Expected 3D tensor (time, H, W), got shape {data_array.shape}")
                return []
            num_frames, height, width = data_array.shape
            pth_size = os.path.getsize(pth_path) / (1024 * 1024)
            tqdm.write(f"PTH dimensions: {data_array.shape} (time={num_frames}, height={height}, width={width}, {pth_size:.2f} MB)")
            frames_output_dir = os.path.join(config_dir, frames_dir)
            os.makedirs(frames_output_dir, exist_ok=True)
            start_idx = max(0, num_frames - last_n_frames)
            frames_to_plot = data_array[start_idx:].cpu().numpy()
            num_plot_frames = len(frames_to_plot)
            tqdm.write(f"Plotting last {num_plot_frames} frames from PTH (indices {start_idx} to {num_frames-1})...")
            for local_idx, frame_data in enumerate(tqdm(frames_to_plot, desc="Plotting frames", leave=False)):
                global_idx = start_idx + local_idx
                frame_path = os.path.join(frames_output_dir, f'frame_{global_idx:05d}.png')
                PostProcessor.plot_phase_field_grid(frame_data, frame_path, title=f'Phase Field Evolution (Step {global_idx})', cmap='seismic', dpi=dpi)
            tqdm.write(f"Plotted {num_plot_frames} frame plots in {frames_output_dir}")
            if create_video:
                video_path = os.path.join(config_dir, 'phase_evolution.mp4')
                PostProcessor.create_video_from_frames(frames_output_dir, video_path, fps=fps)
            return list(range(start_idx, num_frames))
        except Exception as e:
            tqdm.write(f"Warning: Failed to plot frames from {pth_path}: {e}")
            import traceback
            traceback.print_exc()
            return []

    @staticmethod
    def replot_frames_from_npz(config_dir, npz_path, frames_dir='frames', dpi=200, last_n_frames=100, create_video=True, fps=10):
        if not os.path.exists(npz_path):
            tqdm.write(f"Warning: NPZ file not found: {npz_path}")
            return []
        try:
            data = np.load(npz_path)
            if 'phase_field' not in data:
                tqdm.write(f"Warning: 'phase_field' key not found in {npz_path}")
                return []
            phase_data = data['phase_field']
            num_frames, height, width = phase_data.shape
            npz_size = os.path.getsize(npz_path) / (1024 * 1024)
            tqdm.write(f"NPZ dimensions: {phase_data.shape} (time={num_frames}, height={height}, width={width}, {npz_size:.2f} MB)")
            frames_output_dir = os.path.join(config_dir, frames_dir)
            os.makedirs(frames_output_dir, exist_ok=True)
            start_idx = max(0, num_frames - last_n_frames)
            frames_to_plot = phase_data[start_idx:]
            num_plot_frames = len(frames_to_plot)
            tqdm.write(f"Replotting last {num_plot_frames} frames from NPZ (indices {start_idx} to {num_frames-1})...")
            for local_idx, frame_data in enumerate(tqdm(frames_to_plot, desc="Plotting frames", leave=False)):
                global_idx = start_idx + local_idx
                frame_path = os.path.join(frames_output_dir, f'frame_{global_idx:05d}.png')
                PostProcessor.plot_phase_field_grid(frame_data, frame_path, title=f'Phase Field Evolution (Step {global_idx})', cmap='seismic', dpi=dpi)
            tqdm.write(f"Replotted {num_plot_frames} frame plots in {frames_output_dir}")
            if create_video:
                video_path = os.path.join(config_dir, 'phase_evolution.mp4')
                PostProcessor.create_video_from_frames(frames_output_dir, video_path, fps=fps)
            return list(range(start_idx, num_frames))
        except Exception as e:
            tqdm.write(f"Warning: Failed to replot frames from {npz_path}: {e}")
            import traceback
            traceback.print_exc()
            return []

    @staticmethod
    def truncate_pth_to_last_n_steps(pth_path, n_steps=100):
        if torch is None:
            tqdm.write(f"Warning: PyTorch not available, skipping PTH truncation")
            return False
        if not os.path.exists(pth_path):
            tqdm.write(f"Warning: PTH file not found: {pth_path}")
            return False
        try:
            torch_data = torch.load(pth_path, map_location='cpu')
            if isinstance(torch_data, torch.Tensor):
                data_array = torch_data
            elif isinstance(torch_data, dict) and 'phase_field' in torch_data:
                data_array = torch_data['phase_field']
            else:
                tqdm.write(f"Warning: Unexpected PTH format in {pth_path}")
                return False
            if data_array.ndim != 3:
                tqdm.write(f"Warning: Expected 3D tensor (time, H, W), got shape {data_array.shape}")
                return False
            time_steps, height, width = data_array.shape
            pth_size = os.path.getsize(pth_path) / (1024 * 1024)
            tqdm.write(f"PTH dimensions: {data_array.shape} (time={time_steps}, height={height}, width={width}, {pth_size:.2f} MB)")
            if time_steps <= n_steps:
                tqdm.write(f"Skipping {pth_path}: already has {time_steps} <= {n_steps} steps")
                return True
            truncated_data = data_array[-n_steps:]
            assert truncated_data.shape == (n_steps, height, width), f"Truncated shape mismatch: {truncated_data.shape} != ({n_steps}, {height}, {width})"
            torch.save(truncated_data, pth_path)
            pth_size_after = os.path.getsize(pth_path) / (1024 * 1024)
            tqdm.write(f"PTH dimensions after truncation: {truncated_data.shape} (time={n_steps}, height={height}, width={width}, {pth_size_after:.2f} MB)")
            tqdm.write(f"Truncated PTH: {pth_path} ({time_steps} -> {n_steps} steps)")
            return True
        except Exception as e:
            tqdm.write(f"Warning: Failed to truncate PTH file {pth_path}: {e}")
            import traceback
            traceback.print_exc()
            return False

    @staticmethod
    def generate_pth_from_npz(npz_path, pth_path, n_steps=100):
        if torch is None:
            tqdm.write(f"Warning: PyTorch not available, skipping PTH generation from NPZ")
            return False
        if not os.path.exists(npz_path):
            tqdm.write(f"Warning: NPZ file not found: {npz_path}")
            return False
        if os.path.exists(pth_path):
            tqdm.write(f"Warning: PTH file already exists: {pth_path}, skipping generation")
            return False
        try:
            data = np.load(npz_path)
            if 'phase_field' not in data:
                tqdm.write(f"Warning: 'phase_field' key not found in {npz_path}")
                return False
            phase_data = data['phase_field']
            if phase_data.ndim != 3:
                tqdm.write(f"Warning: Expected 3D array (time, H, W), got shape {phase_data.shape}")
                return False
            time_steps, height, width = phase_data.shape
            npz_size = os.path.getsize(npz_path) / (1024 * 1024)
            tqdm.write(f"NPZ dimensions: {phase_data.shape} (time={time_steps}, height={height}, width={width}, {npz_size:.2f} MB)")
            start_idx = max(0, time_steps - n_steps)
            truncated_data = phase_data[start_idx:]
            num_truncated = len(truncated_data)
            if num_truncated != n_steps:
                tqdm.write(f"Warning: NPZ has only {time_steps} steps, truncating to last {num_truncated} steps (requested {n_steps})")
            torch_tensor = torch.from_numpy(truncated_data).float()
            torch.save(torch_tensor, pth_path)
            pth_size = os.path.getsize(pth_path) / (1024 * 1024)
            tqdm.write(f"Generated PTH from NPZ: {pth_path}")
            tqdm.write(f"PTH dimensions: {truncated_data.shape} (time={num_truncated}, height={height}, width={width}, {pth_size:.2f} MB)")
            return True
        except Exception as e:
            tqdm.write(f"Warning: Failed to generate PTH from NPZ {npz_path}: {e}")
            import traceback
            traceback.print_exc()
            return False

    @staticmethod
    def delete_frames_dir(config_dir, frames_dir='frames'):
        frames_path = os.path.join(config_dir, frames_dir)
        if os.path.exists(frames_path) and os.path.isdir(frames_path):
            try:
                import shutil
                shutil.rmtree(frames_path)
                tqdm.write(f"Deleted frames directory: {frames_path}")
                return True
            except Exception as e:
                tqdm.write(f"Warning: Failed to delete frames directory {frames_path}: {e}")
                return False
        return True

    @classmethod
    def process_config_dir(cls, config_dir, last_n_steps=100, dpi=200, replot_frames=True, truncate_pth=True, create_video=True, fps=10, clean_frames=True):
        config_name = os.path.basename(config_dir)
        npz_path = os.path.join(config_dir, 'phase_evolution.npz')
        pth_path = os.path.join(config_dir, 'phase_evolution.pth')
        results = {'config': config_name, 'npz_found': False, 'pth_found': False, 'npz_replotted': False, 'pth_truncated': False, 'pth_generated': False, 'video_created': False}
        if replot_frames:
            if clean_frames:
                cls.delete_frames_dir(config_dir, frames_dir='frames')
            if os.path.exists(npz_path):
                results['npz_found'] = True
                frames = cls.replot_frames_from_npz(config_dir, npz_path, frames_dir='frames', dpi=dpi, last_n_frames=last_n_steps, create_video=create_video, fps=fps)
                if frames:
                    results['npz_replotted'] = True
                    if create_video and os.path.exists(os.path.join(config_dir, 'phase_evolution.mp4')):
                        results['video_created'] = True
        if os.path.exists(pth_path):
            results['pth_found'] = True
            if truncate_pth:
                if cls.truncate_pth_to_last_n_steps(pth_path, n_steps=last_n_steps):
                    results['pth_truncated'] = True
        elif os.path.exists(npz_path):
            if cls.generate_pth_from_npz(npz_path, pth_path, n_steps=last_n_steps):
                results['pth_generated'] = True
                results['pth_found'] = True
        return results

    @staticmethod
    def verify_dimensions(config_dirs, last_n_steps, num_samples=5):
        sample_configs = config_dirs[:min(num_samples, len(config_dirs))]
        for config_dir in sample_configs:
            config_name = os.path.basename(config_dir)
            npz_path = os.path.join(config_dir, 'phase_evolution.npz')
            pth_path = os.path.join(config_dir, 'phase_evolution.pth')
            tqdm.write(f"\n{config_name}:")
            if os.path.exists(npz_path):
                try:
                    data = np.load(npz_path)
                    if 'phase_field' in data:
                        phase_data = data['phase_field']
                        npz_size = os.path.getsize(npz_path) / (1024 * 1024)
                        tqdm.write(f"NPZ: shape={phase_data.shape}, dtype={phase_data.dtype}, size={npz_size:.2f} MB")
                    else:
                        tqdm.write(f"NPZ: 'phase_field' key not found")
                except Exception as e:
                    tqdm.write(f"NPZ: Error reading - {e}")
            else:
                tqdm.write(f"NPZ: File not found")
            if os.path.exists(pth_path) and torch is not None:
                try:
                    data = torch.load(pth_path, map_location='cpu')
                    if isinstance(data, torch.Tensor):
                        pth_size = os.path.getsize(pth_path) / (1024 * 1024)
                        tqdm.write(f"PTH: shape={tuple(data.shape)}, dtype={data.dtype}, size={pth_size:.2f} MB")
                        if data.shape == (last_n_steps, 256, 256):
                            tqdm.write(f"PTH shape matches expected ({last_n_steps}, 256, 256)")
                        else:
                            tqdm.write(f"PTH shape mismatch: expected ({last_n_steps}, 256, 256)")
                    else:
                        tqdm.write(f"PTH: Unexpected format (not a tensor)")
                except Exception as e:
                    tqdm.write(f"PTH: Error reading - {e}")
            elif not torch:
                tqdm.write(f"PTH: PyTorch not available")
            else:
                tqdm.write(f"PTH: File not found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Post-process training data: convert to PTH (last 100 steps) and generate videos')
    parser.add_argument('--data_dir', type=str, default='ResultsDir_random_cracks', help='Root directory containing config_* subdirectories')
    parser.add_argument('--last_n_steps', type=int, default=100, help='Number of last timesteps for PTH files and videos (default: 100)')
    parser.add_argument('--dpi', type=int, default=200, help='DPI for frame plots (default: 200)')
    parser.add_argument('--fps', type=int, default=10, help='FPS for video creation (default: 10)')
    args = parser.parse_args()

    data_dir = args.data_dir
    if not os.path.exists(data_dir):
        tqdm.write(f"Error: Data directory not found: {data_dir}")
        exit(1)

    config_pattern = os.path.join(data_dir, 'config_*')
    config_dirs = sorted(glob.glob(config_pattern), key=PostProcessor.natural_key)

    if not config_dirs:
        tqdm.write(f"Warning: No config_* directories found in {data_dir}")
        exit(1)

    tqdm.write(f"Data directory: {data_dir}")
    tqdm.write(f"Number of configurations: {len(config_dirs)}")
    tqdm.write(f"Last N steps: {args.last_n_steps}")
    tqdm.write(f"Video FPS: {args.fps}")

    pth_processed = 0
    pth_generated = 0
    pth_truncated = 0
    videos_created = 0

    for config_dir in tqdm(config_dirs, desc="Processing configurations"):
        config_name = os.path.basename(config_dir)
        npz_path = os.path.join(config_dir, 'phase_evolution.npz')
        pth_path = os.path.join(config_dir, 'phase_evolution.pth')
        frames_dir = os.path.join(config_dir, 'frames')
        video_path = os.path.join(config_dir, 'phase_evolution.mp4')

        if os.path.exists(pth_path):
            if PostProcessor.truncate_pth_to_last_n_steps(pth_path, n_steps=args.last_n_steps):
                pth_processed += 1
                pth_truncated += 1
            PostProcessor.delete_frames_dir(config_dir, frames_dir='frames')
            frames = PostProcessor.replot_frames_from_pth(config_dir, pth_path, frames_dir='frames', dpi=args.dpi, last_n_frames=args.last_n_steps, create_video=True, fps=args.fps)
            if frames and os.path.exists(video_path):
                videos_created += 1
        elif os.path.exists(npz_path):
            if PostProcessor.generate_pth_from_npz(npz_path, pth_path, n_steps=args.last_n_steps):
                pth_processed += 1
                pth_generated += 1
            PostProcessor.delete_frames_dir(config_dir, frames_dir='frames')
            frames = PostProcessor.replot_frames_from_pth(config_dir, pth_path, frames_dir='frames', dpi=args.dpi, last_n_frames=args.last_n_steps, create_video=True, fps=args.fps)
            if frames and os.path.exists(video_path):
                videos_created += 1

    tqdm.write(f"\nTotal configurations processed: {len(config_dirs)}")
    tqdm.write(f"PTH files processed: {pth_processed}")
    tqdm.write(f"PTH files generated from NPZ: {pth_generated}")
    tqdm.write(f"PTH files truncated: {pth_truncated}")
    tqdm.write(f"Videos created: {videos_created}")
