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
from train_phase_field_evolution import PhaseFieldGRUModel, FFTPreprocessor, BoundaryEncoder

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
        print("✓ Model loaded successfully!")

    def run_full_simulation(self, sim_name, output_dir):
        """Run simulation for all available timesteps."""
        sim_phase_dir = os.path.join(self.phase_dir, sim_name)
        sim_boundary_dir = os.path.join(self.boundary_dir, sim_name)
        if not os.path.exists(sim_phase_dir) or not os.path.exists(sim_boundary_dir):
            raise FileNotFoundError(f"Simulation data not found for {sim_name}")
        # Get all timestep files
        phase_files = sorted([f for f in os.listdir(sim_phase_dir) if f.endswith('.npy')])
        total_timesteps = len(phase_files)
        print(f"Running full simulation for {sim_name} over {total_timesteps} timesteps...")
        # Load all data
        long_phase = []
        long_boundary = []
        for i in tqdm(range(total_timesteps), desc='Loading data'):
            phase = np.load(os.path.join(sim_phase_dir, phase_files[i]))
            boundary = np.load(os.path.join(sim_boundary_dir, phase_files[i]))
            long_phase.append(phase)
            long_boundary.append(boundary)
        long_phase = np.array(long_phase)  # (T, 1, H, W)
        long_boundary = np.array(long_boundary)  # (T, 4, 2)
        # Run autoregressive prediction
        print("Running autoregressive prediction...")
        pred_sequence = []
        with torch.no_grad():
            for t in tqdm(range(len(long_phase) - self.seq_len), desc='Predicting'):
                # Use last seq_len steps to predict next
                phase_input = torch.FloatTensor(long_phase[t:t+self.seq_len]).unsqueeze(0).to(self.device)
                boundary_input = torch.FloatTensor(long_boundary[t:t+self.seq_len]).unsqueeze(0).to(self.device)
                pred, _ = self.model(phase_input, boundary_input)
                # Take the last prediction
                pred_sequence.append(pred[0, -1].cpu().numpy())
        # Skip first seq_len timesteps (used as input)
        target_seq = long_phase[self.seq_len:]  # (T, 1, H, W)
        pred_seq = np.array(pred_sequence)  # (T, 1, H, W)
        boundary_seq = long_boundary[self.seq_len:]  # (T, 4, 2)
        print(f"✓ Simulation complete: {len(pred_seq)} timesteps predicted")
        return target_seq, pred_seq, boundary_seq

    def generate_all_frames(self, target_seq, pred_seq, output_dir, sim_name, video_path=None, regenerate=False):
        """Generate all frames for phase field video."""
        os.makedirs(output_dir, exist_ok=True)
        if video_path and os.path.exists(video_path) and not regenerate:
            print(f"⏭️  Phase field video already exists: {video_path}")
            print("   Skipping frame generation. Use --regenerate to force recreation")
            return
        print(f"Generating phase field frames for all {len(pred_seq)} timesteps...")
        for t in tqdm(range(len(pred_seq)), desc='Generating frames'):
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
            # Save frame with zero-padded index for proper sorting
            output_path = os.path.join(output_dir, f'frame_{t:05d}.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
        print(f"✓ Generated {len(pred_seq)} phase field frames in {output_dir}")

    def generate_boundary_frames(self, boundary_seq, output_dir, sim_name, video_path=None, regenerate=False):
        """Generate all frames for boundary displacement video."""
        os.makedirs(output_dir, exist_ok=True)
        if video_path and os.path.exists(video_path) and not regenerate:
            print(f"⏭️  Boundary video already exists: {video_path}")
            print("   Skipping frame generation. Use --regenerate to force recreation")
            return
        print(f"Generating boundary displacement frames for all {len(boundary_seq)} timesteps...")
        # Calculate global min/max for y-range (all boundaries, all timesteps)
        all_u_x = boundary_seq[:, :, 0].flatten()  # All u_x values
        all_u_y = boundary_seq[:, :, 1].flatten()  # All u_y values
        global_min = min(all_u_x.min(), all_u_y.min())
        global_max = max(all_u_x.max(), all_u_y.max())
        # Add small padding to y-range
        y_range = global_max - global_min
        y_padding = y_range * 0.1 if y_range > 0 else 0.01
        y_min = global_min - y_padding
        y_max = global_max + y_padding
        print(f"Global displacement range: [{global_min:.6f}, {global_max:.6f}] (y-axis: [{y_min:.6f}, {y_max:.6f}])")
        boundary_labels = ['Top', 'Bottom', 'Left', 'Right']
        for t in tqdm(range(len(boundary_seq)), desc='Generating boundary frames'):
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
            output_path = os.path.join(output_dir, f'boundary_frame_{t:05d}.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
        print(f"✓ Generated {len(boundary_seq)} boundary frames in {output_dir}")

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
        print(f"✓ Generated 4 boundary 3D surface plots in {output_dir}")

    def create_video(self, frames_dir, output_video, fps=10, regenerate=False, frame_pattern='frame_*.png'):
        """Create video from frames using ffmpeg."""
        # Check if video already exists
        if os.path.exists(output_video) and not regenerate:
            print(f"⏭️  Video already exists: {output_video}")
            print("   Use --regenerate to force recreation")
            return True
        # Check if ffmpeg is available
        try:
            subprocess.run(['ffmpeg', '-version'], 
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("❌ Error: ffmpeg not found. Please install ffmpeg to create videos.")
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
            print(f"✓ Video created successfully: {output_video}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Error creating video: {e}")
            return False

    def cleanup_frames(self, frames_dir):
        """Delete all frame PNG files to save space."""
        print(f"Cleaning up frame files in {frames_dir}...")
        phase_frames = sorted(Path(frames_dir).glob('frame_*.png'))
        boundary_frames = sorted(Path(frames_dir).glob('boundary_frame_*.png'))
        for frame_file in tqdm(phase_frames + boundary_frames, desc='Deleting frames'):
            frame_file.unlink()
        total_deleted = len(phase_frames) + len(boundary_frames)
        print(f"✓ Deleted {total_deleted} frame files")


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
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    print("="*70, "Full Simulation Video Generation", "="*70, f"Model: {args.model_path}", f"Simulation: {args.sim}",
          f"Output directory: {args.output_dir}", f"Video FPS: {args.fps}", f"FFT preprocessing: {not args.no_fft}",
          f"Device: {args.device}", f"Keep frames: {args.keep_frames}", f"Regenerate: {args.regenerate}", "="*70, sep='\n')
    print("")
    frames_dir, video_dir, plots_dir = os.path.join(args.output_dir, 'frames', args.sim), os.path.join(args.output_dir, 'videos'), os.path.join(args.output_dir, 'plots', args.sim)
    os.makedirs(frames_dir, exist_ok=True), os.makedirs(video_dir, exist_ok=True), os.makedirs(plots_dir, exist_ok=True)
    generator = FullSimulationGenerator(args.model_path, args.phase_dir, args.boundary_dir, args.seq_len, not args.no_fft, args.device)
    target_seq, pred_seq, boundary_seq = generator.run_full_simulation(args.sim, frames_dir)
    output_video = os.path.join(video_dir, f'{args.sim}_comparison.mp4')
    generator.generate_all_frames(target_seq, pred_seq, frames_dir, args.sim, output_video, args.regenerate)
    success = generator.create_video(frames_dir, output_video, args.fps, args.regenerate, 'frame_*.png')
    boundary_video = os.path.join(video_dir, f'{args.sim}_boundary.mp4')
    generator.generate_boundary_frames(boundary_seq, frames_dir, args.sim, boundary_video, args.regenerate)
    success_boundary = generator.create_video(frames_dir, boundary_video, args.fps, args.regenerate, 'boundary_frame_*.png')
    generator.generate_3d_boundary_surfaces(boundary_seq, plots_dir, args.sim)
    if (success and success_boundary) and not args.keep_frames: generator.cleanup_frames(frames_dir)
    print("\n", "="*70, "Video Generation Complete!", "="*70, sep='')
    if success: print(f"✓ Phase field video: {output_video}")
    if success_boundary: print(f"✓ Boundary displacement video: {boundary_video}")
    print(f"✓ 3D surface plots: {plots_dir}", f"✓ Total timesteps processed: {len(pred_seq)}", end='')
    if args.keep_frames and success: print(f"\n✓ Frames preserved in: {frames_dir}")
    print("\n", "="*70)