'''
Generate predictions for ALL timesteps and create video comparing FEM vs CNN
Usage:
    python3 launch_data_sim.py \
        --model-path results_phase_evolution/best_model.pth \
        --sim sim_001 \
        --fps 10 \
        --keep-frames  # Optional: keep PNG files after video creation
'''
import os, sys, argparse, numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics import r2_score
from tqdm import tqdm
import subprocess
# Add src to path for plotting params
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)
# Import model classes from training script
sys.path.insert(0, os.path.dirname(__file__))
from 2_phase_time_evo.train_phase_field_evolution import PhaseFieldGRUModel, FFTPreprocessor, BoundaryEncoder

class FullSimulationGenerator:
    """Generate predictions for all timesteps and create video."""
    def __init__(self, model_path, phase_dir, boundary_dir, seq_len=10, use_fft=True, device='cuda'):
        self.model_path = model_path
        self.phase_dir = phase_dir
        self.boundary_dir = boundary_dir
        self.seq_len = seq_len
        self.device = device
        # Load model
        print(f"Loading model from: {model_path}")
        self.model = PhaseFieldGRUModel(image_size=128, C_hid=64, use_fft=use_fft)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model = self.model.to(device)
        self.model.eval()
        print("Model loaded successfully!")

    def run_full_simulation(self, sim_name, output_dir, start_step=0, end_step=None, use_cache=True):
        """Run simulation for specified timestep range with caching."""
        sim_phase_dir = os.path.join(self.phase_dir, sim_name)
        sim_boundary_dir = os.path.join(self.boundary_dir, sim_name)
        if not os.path.exists(sim_phase_dir) or not os.path.exists(sim_boundary_dir):
            raise FileNotFoundError(f"Simulation data not found for {sim_name}")
        
        # Get all timestep files to determine total available
        phase_files = sorted([f for f in os.listdir(sim_phase_dir) if f.endswith('.npy')])
        total_timesteps = len(phase_files)
        
        # Determine actual range needed (need to load from 0 to end_step + seq_len for predictions)
        if end_step is None:
            end_step = total_timesteps
        # We need to predict up to end_step, but predictions start at seq_len
        # So we need data from 0 to end_step + seq_len - 1
        max_needed = min(end_step + self.seq_len, total_timesteps)
        actual_end_step = min(end_step, total_timesteps - self.seq_len)
        
        # Cache file path
        cache_dir = os.path.join(output_dir, 'cache')
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, f'{sim_name}_predictions.npz')
        
        # Try to load from cache
        # Note: predictions array index 0 corresponds to timestep seq_len
        # So if start_step = 50, we need index (50 - seq_len) in predictions array
        if use_cache and os.path.exists(cache_file):
            try:
                cache_data = np.load(cache_file)
                cached_pred_seq = cache_data['pred_seq']
                cached_target_seq = cache_data['target_seq']
                cached_boundary_seq = cache_data['boundary_seq']
                cached_total = len(cached_pred_seq)
                
                # Check if cache covers our needs (predictions start at timestep seq_len)
                needed_end_idx = actual_end_step - self.seq_len
                needed_start_idx = max(0, start_step - self.seq_len)
                
                if cached_total >= needed_end_idx:
                    print(f"Loading predictions from cache: {cache_file}")
                    print(f"Cache contains {cached_total} timesteps, need indices {needed_start_idx} to {needed_end_idx-1}")
                    # Extract only the needed range
                    target_seq = cached_target_seq[needed_start_idx:needed_end_idx]
                    pred_seq = cached_pred_seq[needed_start_idx:needed_end_idx]
                    boundary_seq = cached_boundary_seq[needed_start_idx:needed_end_idx]
                    actual_start = self.seq_len + needed_start_idx
                    actual_end = self.seq_len + needed_end_idx
                    print(f"Loaded {len(pred_seq)} timesteps from cache (range {actual_start} to {actual_end-1})")
                    return target_seq, pred_seq, boundary_seq
                else:
                    print(f"Cache incomplete: has {cached_total}, need {needed_end_idx}. Regenerating...")
            except Exception as e:
                print(f"Error loading cache: {e}. Regenerating...")
        
        # Load only needed data
        print(f"Loading data for timesteps 0 to {max_needed-1} (need up to {actual_end_step} predictions)...")
        long_phase = []
        long_boundary = []
        for i in tqdm(range(max_needed), desc='Loading data'):
            phase = np.load(os.path.join(sim_phase_dir, phase_files[i]))
            boundary = np.load(os.path.join(sim_boundary_dir, phase_files[i]))
            long_phase.append(phase)
            long_boundary.append(boundary)
        long_phase = np.array(long_phase)  # (T, 1, H, W)
        long_boundary = np.array(long_boundary)  # (T, 4, 2)
        
        # Run autoregressive prediction only for needed range
        print(f"Running autoregressive prediction for timesteps {self.seq_len} to {actual_end_step-1}...")
        pred_sequence = []
        with torch.no_grad():
            for t in tqdm(range(self.seq_len, actual_end_step), desc='Predicting'):
                # Use last seq_len steps to predict next
                phase_input = torch.FloatTensor(long_phase[t-self.seq_len:t]).unsqueeze(0).to(self.device)
                boundary_input = torch.FloatTensor(long_boundary[t-self.seq_len:t]).unsqueeze(0).to(self.device)
                pred, _ = self.model(phase_input, boundary_input)
                # Take the last prediction
                pred_sequence.append(pred[0, -1].cpu().numpy())
        
        # Prepare sequences (skip first seq_len timesteps used as input)
        target_seq = long_phase[self.seq_len:actual_end_step]  # (T, 1, H, W)
        pred_seq = np.array(pred_sequence)  # (T, 1, H, W)
        boundary_seq = long_boundary[self.seq_len:actual_end_step]  # (T, 4, 2)
        
        # Save to cache (save full predictions from seq_len onwards)
        if use_cache:
            print(f"Saving predictions to cache: {cache_file}")
            np.savez_compressed(cache_file, 
                             pred_seq=pred_seq,
                             target_seq=target_seq,
                             boundary_seq=boundary_seq)
        
        # Extract only the requested range
        # Note: predictions array index 0 corresponds to timestep seq_len
        # So if start_step = 50 and seq_len = 10, we need index (50-10) = 40
        start_idx = max(0, start_step - self.seq_len)
        target_seq = target_seq[start_idx:]
        pred_seq = pred_seq[start_idx:]
        boundary_seq = boundary_seq[start_idx:]
        
        actual_start = self.seq_len + start_idx
        print(f"Simulation complete: {len(pred_seq)} timesteps predicted (range {actual_start} to {actual_start+len(pred_seq)-1})")
        return target_seq, pred_seq, boundary_seq

    def generate_all_frames(self, target_seq, pred_seq, output_dir, sim_name, video_path=None, regenerate=False, start_step=0, end_step=None):
        """Generate all frames for phase field video."""
        os.makedirs(output_dir, exist_ok=True)
        if video_path and os.path.exists(video_path) and not regenerate:
            print(f"Phase field video already exists: {video_path}")
            print("   Skipping frame generation. Use --regenerate to force recreation")
            return
        if end_step is None:
            end_step = len(pred_seq)
        end_step = min(end_step, len(pred_seq))
        start_step = max(0, start_step)
        if start_step >= end_step:
            raise ValueError(f"Invalid timestep range: start_step ({start_step}) >= end_step ({end_step})")
        print(f"Generating phase field frames for timesteps {start_step} to {end_step-1} (total: {end_step-start_step} frames)...")
        frames_generated = 0
        for t in tqdm(range(start_step, end_step), desc='Generating frames'):
            
            # Create side-by-side comparison
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            r2_phase = r2_score(target_seq[t, 0].flatten(), pred_seq[t, 0].flatten())
            # FEM (ground truth)
            ax_fem = axes[0]
            im_fem = ax_fem.imshow(target_seq[t, 0], cmap='seismic', vmin=0, vmax=1)
            ax_fem.axis('off')
            ax_fem.set_title('Phase-field FEM', fontsize=15, pad=20,
                             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                     edgecolor='gray', linewidth=2))
            cbar_fem = plt.colorbar(im_fem, ax=ax_fem, shrink=0.8, pad=0.05)
            cbar_fem.ax.tick_params(labelsize=15)
            # CNN prediction
            ax_cnn = axes[1]
            im_cnn = ax_cnn.imshow(pred_seq[t, 0], cmap='seismic', vmin=0, vmax=1)
            ax_cnn.axis('off')
            ax_cnn.set_title('CNN-GRU', fontsize=15, pad=20,
                             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                     edgecolor='gray', linewidth=2))
            cbar_cnn = plt.colorbar(im_cnn, ax=ax_cnn, shrink=0.8, pad=0.05)
            cbar_cnn.ax.tick_params(labelsize=15)
            # Add timestep and R² info
            fig.suptitle(fr'$t={t}$ | {sim_name} | $R^2={r2_phase:.4f}$', 
                         fontsize=15, y=0.96)
            plt.tight_layout()
            # Save frame with zero-padded index for proper sorting (use relative index for video)
            frame_idx = t - start_step
            output_path = os.path.join(output_dir, f'frame_{frame_idx:05d}.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            frames_generated += 1
        print(f"Generated {frames_generated} phase field frames in {output_dir}")

    def generate_boundary_frames(self, boundary_seq, output_dir, sim_name, video_path=None, regenerate=False, start_step=0, end_step=None):
        """Generate all frames for boundary displacement video."""
        os.makedirs(output_dir, exist_ok=True)
        if video_path and os.path.exists(video_path) and not regenerate:
            print(f"Boundary video already exists: {video_path}")
            print("   Skipping frame generation. Use --regenerate to force recreation")
            return
        if end_step is None:
            end_step = len(boundary_seq)
        end_step = min(end_step, len(boundary_seq))
        start_step = max(0, start_step)
        if start_step >= end_step:
            raise ValueError(f"Invalid timestep range: start_step ({start_step}) >= end_step ({end_step})")
        num_frames = end_step - start_step
        print(f"Generating boundary displacement frames for timesteps {start_step} to {end_step-1} (total: {num_frames} frames)...")
        # Calculate global min/max for y-range (all boundaries, all timesteps in range)
        all_u_x = boundary_seq[start_step:end_step, :, 0].flatten()  # All u_x values
        all_u_y = boundary_seq[start_step:end_step, :, 1].flatten()  # All u_y values
        global_min = min(all_u_x.min(), all_u_y.min())
        global_max = max(all_u_x.max(), all_u_y.max())
        # Add small padding to y-range
        y_range = global_max - global_min
        y_padding = y_range * 0.1 if y_range > 0 else 0.01
        y_min = global_min - y_padding
        y_max = global_max + y_padding
        print(f"Global displacement range: [{global_min:.6f}, {global_max:.6f}] (y-axis: [{y_min:.6f}, {y_max:.6f}])")
        boundary_labels = ['Top', 'Bottom', 'Left', 'Right']
        for t in tqdm(range(start_step, end_step), desc='Generating boundary frames'):
            fig, axes = plt.subplots(2, 2, figsize=(7.5, 7.5), sharey=True, sharex=True)
            fig.suptitle(f'Boundary Displacements at $t={t}$: {sim_name}', fontsize=15, y=0.995)
            # Plot each boundary (top, bottom, left, right)
            for i, (boundary_name, ax) in enumerate(zip(boundary_labels, axes.flat)):
                boundary_data = boundary_seq[t, i]  # (u_x, u_y)
                u_x_val = boundary_data[0]
                u_y_val = boundary_data[1]
                x_line = np.linspace(0, 100, 100)
                u_x_line = np.full_like(x_line, u_x_val)
                u_y_line = np.full_like(x_line, u_y_val)
                # Plot lines with global y-range
                ax.plot(x_line, u_x_line, 'b-', linewidth=2, label=r'$u_x$', alpha=0.7)
                ax.plot(x_line, u_y_line, 'r-', linewidth=2, label=r'$u_y$', alpha=0.7)
                ax.set_ylim(y_min, y_max)  # Use global y-range
                # Customize plot
                if i == 0: ax.set_ylabel('Displacement', fontsize=15)
                if i == 2:
                    ax.set_xlabel('Position along boundary', fontsize=15)
                    ax.set_ylabel('Displacement', fontsize=15)
                if i == 3: ax.set_xlabel('Position along boundary', fontsize=15)
                ax.set_title(f'{boundary_name} Boundary', fontsize=15, pad=10)
                ax.tick_params(labelsize=15)
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.set_axisbelow(True)
                ax.legend(loc='best', fontsize=15)
                ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
            plt.tight_layout()
            frame_idx = t - start_step
            output_path = os.path.join(output_dir, f'boundary_frame_{frame_idx:05d}.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
        print(f"Generated {num_frames} boundary frames in {output_dir}")

    def generate_3d_boundary_surfaces(self, boundary_seq, output_dir, sim_name):
        """Generate 3D surface plots for boundary displacement evolution."""
        os.makedirs(output_dir, exist_ok=True)
        print(f"Generating 3D surface plots for boundary evolution...")
        boundary_labels = ['Top', 'Bottom', 'Left', 'Right']
        T = len(boundary_seq)
        x_line = np.linspace(0, 100, 100)
        time_axis = np.arange(T)
        X, T_mesh = np.meshgrid(x_line, time_axis)
        # Create separate figure for each boundary with 2 subplots
        for i, boundary_name in enumerate(tqdm(boundary_labels, desc='Generating 3D surfaces')):
            fig = plt.figure(figsize=(12, 5))
            # Extract u_x and u_y for this boundary over all time
            u_x_vals = boundary_seq[:, i, 0]  # (T,)
            u_y_vals = boundary_seq[:, i, 1]  # (T,)
            # Create mesh for surface plots
            U_x_mesh = np.broadcast_to(u_x_vals[:, np.newaxis], (T, 100))
            U_y_mesh = np.broadcast_to(u_y_vals[:, np.newaxis], (T, 100))
            # Subplot 1: u_x
            ax1 = fig.add_subplot(1, 2, 1, projection='3d')
            surf_x = ax1.plot_surface(T_mesh, X, U_x_mesh, cmap='seismic', alpha=0.75, linewidth=0.5, antialiased=True)
            ax1.set_xlabel('Time', fontsize=15, labelpad=10)
            ax1.set_ylabel('Position', fontsize=15, labelpad=10)
            # ax1.set_zlabel('Displacement', fontsize=15, labelpad=10)
            ax1.set_title(r'$u_x$ Evolution', fontsize=15, pad=10)
            ax1.set_box_aspect((1.5, 1, 1))
            cbar_x = fig.colorbar(surf_x, ax=ax1, shrink=0.6, aspect=25, label=r'$u_x$', pad=0.1, format='%.1e')
            cbar_x.ax.tick_params(labelsize=15)
            cbar_x.set_label(r'$u_x$', fontsize=15)
            # Subplot 2: u_y
            ax2 = fig.add_subplot(1, 2, 2, projection='3d')
            surf_y = ax2.plot_surface(T_mesh, X, U_y_mesh, cmap='seismic', alpha=0.75, linewidth=0.5, antialiased=True)
            ax2.set_xlabel('Time', fontsize=15, labelpad=10)
            ax2.set_ylabel('Position', fontsize=15, labelpad=10)
            # ax2.set_zlabel('Displacement', fontsize=15, labelpad=10)
            ax2.set_title(r'$u_y$ Evolution', fontsize=15, pad=10)
            ax2.set_box_aspect((1.5, 1, 1))
            cbar_y = fig.colorbar(surf_y, ax=ax2, shrink=0.6, aspect=25, label=r'$u_y$', pad=0.1, format='%.1e')
            cbar_y.ax.tick_params(labelsize=15)
            cbar_y.set_label(r'$u_y$', fontsize=15)
            # Overall title
            fig.suptitle(f'{boundary_name} Boundary Displacement Evolution: {sim_name}', fontsize=15, y=0.99)
            plt.tight_layout()
            output_path = os.path.join(output_dir, f'{sim_name}_boundary_{boundary_name.lower()}_3d.png')
            plt.savefig(output_path, dpi=200, bbox_inches='tight')
            plt.close()
        print(f"Generated 4 boundary 3D surface plots in {output_dir}")

    def create_video(self, frames_dir, output_video, fps=10, regenerate=False, frame_pattern='frame_*.png'):
        """Create video from frames using ffmpeg."""
        # Check if video already exists
        if os.path.exists(output_video) and not regenerate:
            print(f"Video already exists: {output_video}")
            print("   Use --regenerate to force recreation")
            return True
        # Check if ffmpeg is available
        try:
            subprocess.run(['ffmpeg', '-version'], 
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("Error: ffmpeg not found. Please install ffmpeg to create videos.")
            print("   Install: sudo apt-get install ffmpeg (Linux) or brew install ffmpeg (Mac)")
            return False
        print(f"Creating video: {output_video} at {fps} FPS...")
        # Use ffmpeg to create video
        cmd = [
            'ffmpeg', '-y',  # Overwrite output file
            '-framerate', str(fps),
            '-pattern_type', 'glob',
            '-i', os.path.join(frames_dir, frame_pattern),
            '-vf', 'scale=1200:-2',  # Resize for better quality
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            output_video]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            print(f"Video created successfully: {output_video}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error creating video: {e}")
            return False

    def cleanup_frames(self, frames_dir):
        """Delete all frame PNG files to save space."""
        print(f"Cleaning up frame files in {frames_dir}...")
        phase_frames = sorted(Path(frames_dir).glob('frame_*.png'))
        boundary_frames = sorted(Path(frames_dir).glob('boundary_frame_*.png'))
        for frame_file in tqdm(phase_frames + boundary_frames, desc='Deleting frames'):
            frame_file.unlink()
        total_deleted = len(phase_frames) + len(boundary_frames)
        print(f"Deleted {total_deleted} frame files")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate predictions for all timesteps and create video')
    parser.add_argument('--model-path', type=str, required=True, help='Path to pretrained model (.pth file)')
    parser.add_argument('--phase-dir', type=str, default='dataset_phase_images', help='Directory with phase field images')
    parser.add_argument('--boundary-dir', type=str, default='dataset_boundary_conditions', help='Directory with boundary conditions')
    parser.add_argument('--sim', type=str, required=True, help='Simulation name to evaluate (e.g., sim_001)')
    parser.add_argument('--seq-len', type=int, default=10, help='Sequence length used during training (default: 10)')
    parser.add_argument('--no-fft', action='store_true', help='Disable FFT preprocessing')
    parser.add_argument('--output-dir', type=str, default='video_results', help='Output directory for frames and video')
    parser.add_argument('--fps', type=int, default=10, help='Video frames per second (default: 10)')
    parser.add_argument('--keep-frames', action='store_true', help='Keep frame PNG files after creating video')
    parser.add_argument('--regenerate', action='store_true', help='Force regeneration even if video exists')
    parser.add_argument('--start-step', type=int, default=0, help='Starting timestep for video generation (default: 0)')
    parser.add_argument('--end-step', type=int, default=None, help='Ending timestep for video generation (exclusive, default: all timesteps)')
    parser.add_argument('--no-cache', action='store_true', help='Disable caching of predictions')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    timestep_range = f"{args.start_step} to {args.end_step if args.end_step else 'end'}"
    print("="*70, "Full Simulation Video Generation", "="*70, f"Model: {args.model_path}", f"Simulation: {args.sim}",
          f"Output directory: {args.output_dir}", f"Video FPS: {args.fps}", f"FFT preprocessing: {not args.no_fft}",
          f"Device: {args.device}", f"Keep frames: {args.keep_frames}", f"Regenerate: {args.regenerate}",
          f"Timestep range: {timestep_range}", "="*70, sep='\n')
    print("")
    frames_dir, video_dir, plots_dir = os.path.join(args.output_dir, 'frames', args.sim), os.path.join(args.output_dir, 'videos'), os.path.join(args.output_dir, 'plots', args.sim)
    os.makedirs(frames_dir, exist_ok=True), os.makedirs(video_dir, exist_ok=True), os.makedirs(plots_dir, exist_ok=True)
    generator = FullSimulationGenerator(args.model_path, args.phase_dir, args.boundary_dir, args.seq_len, not args.no_fft, args.device)
    target_seq, pred_seq, boundary_seq = generator.run_full_simulation(args.sim, frames_dir, args.start_step, args.end_step, not args.no_cache)
    output_video = os.path.join(video_dir, f'{args.sim}_comparison.mp4')
    generator.generate_all_frames(target_seq, pred_seq, frames_dir, args.sim, output_video, args.regenerate, 
                                  args.start_step, args.end_step)
    # Count actual frames generated to limit boundary frames
    frame_files = sorted(Path(frames_dir).glob('frame_*.png'))
    num_phase_frames = len(frame_files)
    success = generator.create_video(frames_dir, output_video, args.fps, args.regenerate, 'frame_*.png')
    boundary_video = os.path.join(video_dir, f'{args.sim}_boundary.mp4')
    generator.generate_boundary_frames(boundary_seq, frames_dir, args.sim, boundary_video, args.regenerate, 
                                       args.start_step, args.end_step)
    success_boundary = generator.create_video(frames_dir, boundary_video, args.fps, args.regenerate, 'boundary_frame_*.png')
    generator.generate_3d_boundary_surfaces(boundary_seq, plots_dir, args.sim)
    if (success and success_boundary) and not args.keep_frames: generator.cleanup_frames(frames_dir)
    print("\n", "="*70, "Video Generation Complete!", "="*70, sep='')
    if success: print(f"Phase field video: {output_video}")
    if success_boundary: print(f"Boundary displacement video: {boundary_video}")
    print(f"3D surface plots: {plots_dir}", f"Total timesteps processed: {len(pred_seq)}", end='')
    if args.keep_frames and success: print(f"\nFrames preserved in: {frames_dir}")
    print("\n", "="*70)