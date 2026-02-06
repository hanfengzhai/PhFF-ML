'''
Enhanced evaluation script for phase field evolution model.
Generates videos with 3 subplots (prediction, ground truth, error),
contour comparison figures, and parity plots.
'''
import os, sys, argparse, numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.metrics import r2_score, mean_squared_error
from tqdm import tqdm
import subprocess

# Add src to path for plotting params
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
try:
    from src.data_processing import plotting_params
    plt.rcParams.update(plotting_params)
except ImportError:
    pass

# Import ConvGRU model
sys.path.insert(0, os.path.dirname(__file__))
from phasefield_convgru import PhaseFieldConvGRUModel


def list_train_test_sims(train_sims_file, test_sims_file):
    """List available training and testing simulation IDs."""
    train_sims = []
    test_sims = []
    
    if os.path.exists(train_sims_file):
        with open(train_sims_file, 'r') as f:
            train_sims = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    
    if os.path.exists(test_sims_file):
        with open(test_sims_file, 'r') as f:
            test_sims = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
    
    return train_sims, test_sims


class EnhancedModelEvaluator:
    """Enhanced evaluator with video generation, contour plots, and parity plots.
    Uses ConvGRU model to predict next phase field directly."""
    def __init__(self, model_path, seq_len=10, use_fft=False, device='cuda', 
                 image_size=256, C_hid=64, boundary_ch=64, n_down=3,
                 pth_data_root=None, phase_dir=None, boundary_dir=None):
        self.model_path = model_path
        self.pth_data_root = pth_data_root
        self.phase_dir = phase_dir
        self.boundary_dir = boundary_dir
        self.seq_len = seq_len
        self.device = device
        self.image_size = image_size

        # Load model
        print(f"Loading model from: {model_path}")
        self.model = PhaseFieldConvGRUModel(
            image_size=image_size, C_hid=C_hid, boundary_feat_channels=boundary_ch,
            n_down=n_down, num_layers=1, use_fft=use_fft
        )
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        self.model = self.model.to(device)
        self.model.eval()
        print("✓ Model loaded successfully!")
        
        # Verify model can make a prediction
        print("  Verifying model forward pass...")
        with torch.no_grad():
            test_phi = torch.zeros(1, seq_len, 1, image_size, image_size, device=device)
            test_boundary = torch.zeros(1, seq_len, 4, 2, device=device)
            test_output, _ = self.model(test_phi, test_boundary)
            print(f"  ✓ Model forward pass successful (output shape: {test_output.shape})")

    def run_simulation_pth(self, config_name, max_steps=90):
        """Run simulation using PTH data."""
        pth_path = os.path.join(self.pth_data_root, config_name, 'phase_evolution.pth')
        if not os.path.exists(pth_path):
            raise FileNotFoundError(f"PTH file not found: {pth_path}")
        
        print(f"Loading PTH data from: {pth_path}")
        phase_data = torch.load(pth_path, map_location='cpu')
        if isinstance(phase_data, torch.Tensor):
            original_phases = phase_data.numpy()
        else:
            raise ValueError(f"Unexpected PTH format: {type(phase_data)}")
        
        num_steps, height, width = original_phases.shape
        print(f"PTH data shape: ({num_steps}, {height}, {width})")
        
        if height != self.image_size or width != self.image_size:
            print(f"  Resizing from {height}x{width} to {self.image_size}x{self.image_size}")
            phase_tensor = torch.from_numpy(original_phases).unsqueeze(1)
            phase_tensor = F.interpolate(phase_tensor, size=(self.image_size, self.image_size), mode='bilinear', align_corners=False)
            original_phases = phase_tensor.squeeze(1).numpy()
        
        max_steps = min(max_steps, num_steps - self.seq_len)
        print(f"Running simulation for {config_name} over {max_steps} prediction steps...")
        
        displacement_ratio = 0.005
        long_boundary = np.zeros((num_steps, 4, 2), dtype=np.float32)
        for t in range(num_steps):
            displacement = displacement_ratio * t / 100.0
            long_boundary[t, 0, 1] = displacement
            long_boundary[t, 1, 1] = -displacement
        
        return self._run_autoregressive_prediction(original_phases, long_boundary, max_steps)

    def run_simulation(self, sim_name, max_steps=200):
        """Run simulation using NPY data (legacy mode)."""
        sim_phase_dir = os.path.join(self.phase_dir, sim_name)
        sim_boundary_dir = os.path.join(self.boundary_dir, sim_name)
        if not os.path.exists(sim_phase_dir) or not os.path.exists(sim_boundary_dir):
            raise FileNotFoundError(f"Simulation data not found for {sim_name}")
        phase_files = sorted([f for f in os.listdir(sim_phase_dir) if f.endswith('.npy')])
        max_files = min(200, len(phase_files))
        if max_steps > 200:
            print(f"Warning: max_steps={max_steps} exceeds limit of 200. Using 200 timesteps.")
        print(f"Running simulation for {sim_name} over {max_files} timesteps (first 200 only)...")
        
        original_phases = []
        long_boundary = []
        for i in tqdm(range(max_files), desc='Loading data'):
            phase = np.load(os.path.join(sim_phase_dir, phase_files[i]))
            if phase.ndim == 3:
                phase = phase[0]
            original_phases.append(phase)
            boundary = np.load(os.path.join(sim_boundary_dir, phase_files[i]))
            long_boundary.append(boundary)
        original_phases = np.array(original_phases)
        long_boundary = np.array(long_boundary)
        
        return self._run_autoregressive_prediction(original_phases, long_boundary, max_steps)

    def _run_autoregressive_prediction(self, original_phases, long_boundary, max_steps):
        """Run autoregressive prediction on phase field data."""
        target_seq = original_phases[self.seq_len:, np.newaxis, :, :].copy()
        working_phases = original_phases.copy()[:, np.newaxis, :, :]
        
        print("Running autoregressive prediction (ConvGRU)...")
        pred_phase_sequence = []
        
        num_predictions = min(len(working_phases) - self.seq_len, max_steps)
        print(f"  Will make {num_predictions} predictions (timesteps {self.seq_len} to {self.seq_len + num_predictions - 1})")
        
        with torch.no_grad():
            for t in tqdm(range(num_predictions), desc='Predicting'):
                # Use last seq_len steps to predict next phase field
                # At first iteration, this uses ground truth. Later iterations use mix of GT and predictions.
                phase_input = torch.FloatTensor(working_phases[t:t+self.seq_len]).unsqueeze(0).to(self.device)  # (1, seq_len, 1, H, W)
                boundary_input = torch.FloatTensor(long_boundary[t:t+self.seq_len]).unsqueeze(0).to(self.device)  # (1, seq_len, 4, 2)
                
                # Forward pass: get predicted next phase field (already in [0,1] range)
                phi_next_tensor, _ = self.model(phase_input, boundary_input)
                # phi_next_tensor: (1, 1, H, W), already in [0,1] due to delta-phi + clamp
                
                phi_next = phi_next_tensor[0, 0].cpu().numpy()  # (H, W)
                
                # Verify prediction is valid
                if np.any(np.isnan(phi_next)) or np.any(np.isinf(phi_next)):
                    print(f"  WARNING: Invalid prediction at timestep {t + self.seq_len} (NaN or Inf)")
                    # Replace with previous timestep or zero
                    if t > 0:
                        phi_next = pred_phase_sequence[-1][0]
                    else:
                        phi_next = working_phases[t + self.seq_len - 1, 0].copy()
                
                # Clamp to valid range [0, 1] (should already be in range, but ensure)
                phi_next = np.clip(phi_next, 0.0, 1.0)
                
                # Store prediction for timestep t + seq_len
                pred_phase_sequence.append(phi_next[np.newaxis, :, :])  # (1, H, W)
                
                # Update working sequence for autoregressive prediction (use prediction, not ground truth!)
                if t + self.seq_len < len(working_phases):
                    working_phases[t + self.seq_len, 0] = phi_next
        
        # pred_phase_sequence[i] corresponds to prediction for timestep seq_len + i
        pred_seq = np.array(pred_phase_sequence)  # (T, 1, H, W) - predicted phase
        boundary_seq = long_boundary[self.seq_len:self.seq_len + num_predictions]  # (T, 4, 2)
        target_seq = target_seq[:num_predictions]  # Truncate to match predictions
        
        # Verify shapes match
        assert len(pred_seq) == len(target_seq), f"Mismatch: {len(pred_seq)} predictions vs {len(target_seq)} targets"
        
        # Compute comprehensive statistics
        max_diff = np.abs(pred_seq - target_seq).max()
        mean_diff = np.abs(pred_seq - target_seq).mean()
        mse = np.mean((pred_seq - target_seq) ** 2)
        rmse = np.sqrt(mse)
        
        # Compute R² score
        pred_flat = pred_seq.flatten()
        target_flat = target_seq.flatten()
        ss_res = np.sum((target_flat - pred_flat) ** 2)
        ss_tot = np.sum((target_flat - np.mean(target_flat)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-10))
        
        print(f"✓ Simulation complete: {len(pred_seq)} timesteps predicted")
        print(f"  Prediction range: [{pred_seq.min():.4f}, {pred_seq.max():.4f}]")
        print(f"  Target range: [{target_seq.min():.4f}, {target_seq.max():.4f}]")
        print(f"  Max absolute difference: {max_diff:.6f}")
        print(f"  Mean absolute difference: {mean_diff:.6f}")
        print(f"  MSE: {mse:.6e}")
        print(f"  RMSE: {rmse:.6f}")
        print(f"  R² score: {r2:.6f}")
        
        if max_diff < 1e-6:
            print("  WARNING: Predictions are identical to targets! This suggests a bug.")
        elif r2 > 0.9999:
            print("  WARNING: R² score is extremely high (>0.9999). This may indicate data leakage.")
        
        return target_seq, pred_seq, boundary_seq

    def generate_video_with_errors(self, target_seq, pred_seq, output_dir, sim_name, 
                                   fps=10, regenerate=False):
        """Generate video with 3 subplots: prediction, ground truth, and absolute errors."""
        os.makedirs(output_dir, exist_ok=True)
        frames_dir = os.path.join(output_dir, 'frames')
        os.makedirs(frames_dir, exist_ok=True)
        video_path = os.path.join(output_dir, f'{sim_name}_comparison_with_errors.mp4')
        
        if os.path.exists(video_path) and not regenerate:
            print(f"Video already exists: {video_path}")
            print("   Use --regenerate to force recreation")
            return video_path
        
        print(f"Generating video frames with 3 subplots (prediction, ground truth, errors)...")
        T = len(pred_seq)
        
        for t in tqdm(range(T), desc='Generating frames'):
            # Calculate error
            error = np.abs(target_seq[t, 0] - pred_seq[t, 0])
            r2 = r2_score(target_seq[t, 0].flatten(), pred_seq[t, 0].flatten())
            mse = mean_squared_error(target_seq[t, 0].flatten(), pred_seq[t, 0].flatten())
            
            # Create 3 subplots
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            # Subplot 1: Ground Truth
            ax_gt = axes[0]
            im_gt = ax_gt.imshow(target_seq[t, 0], cmap='seismic', vmin=0, vmax=1)
            ax_gt.axis('off')
            ax_gt.set_title('Ground Truth', fontsize=16, pad=15,
                           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                   edgecolor='gray', linewidth=2))
            plt.colorbar(im_gt, ax=ax_gt, shrink=0.8, pad=0.05)
            
            # Subplot 2: Prediction
            ax_pred = axes[1]
            im_pred = ax_pred.imshow(pred_seq[t, 0], cmap='seismic', vmin=0, vmax=1)
            ax_pred.axis('off')
            ax_pred.set_title('Prediction (CNN-GRU)', fontsize=16, pad=15,
                            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                    edgecolor='gray', linewidth=2))
            plt.colorbar(im_pred, ax=ax_pred, shrink=0.8, pad=0.05)
            
            # Subplot 3: Absolute Error
            ax_err = axes[2]
            im_err = ax_err.imshow(error, cmap='hot', vmin=0, vmax=error.max() if error.max() > 0 else 1)
            ax_err.axis('off')
            ax_err.set_title(fr'Absolute Error\n($R^2={r2:.4f}$, $MSE={mse:.2e}$)', fontsize=16, pad=15,
                           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                   edgecolor='gray', linewidth=2))
            plt.colorbar(im_err, ax=ax_err, shrink=0.8, pad=0.05)
            
            # Overall title
            fig.suptitle(fr'Phase Field Evolution at $t={t}$: {sim_name}', 
                        fontsize=18, y=0.98)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            # Save frame
            frame_path = os.path.join(frames_dir, f'frame_{t:05d}.png')
            plt.savefig(frame_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        # Create video using ffmpeg
        print(f"Creating video from {T} frames...")
        success = self.create_video(frames_dir, video_path, fps, regenerate)
        if success:
            print(f"✓ Video saved: {video_path}")
            return video_path
        else:
            print("✗ Video creation failed")
            return None

    def plot_contour_comparison(self, target_seq, pred_seq, output_dir, timesteps, sim_name):
        """Generate contour comparison plots with error contours."""
        os.makedirs(output_dir, exist_ok=True)
        print(f"Generating contour comparison plots for timesteps: {timesteps}")
        
        for t in tqdm(timesteps, desc='Plotting contours'):
            if t >= len(pred_seq):
                print(f"Warning: Timestep {t} exceeds sequence length ({len(pred_seq)}). Skipping.")
                continue
            
            # Calculate error
            error = np.abs(target_seq[t, 0] - pred_seq[t, 0])
            r2 = r2_score(target_seq[t, 0].flatten(), pred_seq[t, 0].flatten())
            mse = mean_squared_error(target_seq[t, 0].flatten(), pred_seq[t, 0].flatten())
            
            # Create figure with 3 subplots
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            # Get coordinates for contour plots
            H, W = target_seq[t, 0].shape
            x = np.linspace(0, 1, W)
            y = np.linspace(0, 1, H)
            X, Y = np.meshgrid(x, y)
            
            # Subplot 1: Ground Truth contours
            ax_gt = axes[0]
            contour_levels = np.linspace(0, 1, 11)
            cs_gt = ax_gt.contour(X, Y, target_seq[t, 0], levels=contour_levels, cmap='seismic')
            ax_gt.clabel(cs_gt, inline=True, fontsize=8)
            ax_gt.set_title('Ground Truth', fontsize=16, pad=15,
                           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                   edgecolor='gray', linewidth=2))
            ax_gt.set_xlabel('x', fontsize=14)
            ax_gt.set_ylabel('y', fontsize=14)
            ax_gt.set_aspect('equal')
            ax_gt.grid(True, alpha=0.3)
            
            # Subplot 2: Prediction contours
            ax_pred = axes[1]
            cs_pred = ax_pred.contour(X, Y, pred_seq[t, 0], levels=contour_levels, cmap='seismic')
            ax_pred.clabel(cs_pred, inline=True, fontsize=8)
            ax_pred.set_title('Prediction (CNN-GRU)', fontsize=16, pad=15,
                            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                    edgecolor='gray', linewidth=2))
            ax_pred.set_xlabel('x', fontsize=14)
            ax_pred.set_ylabel('y', fontsize=14)
            ax_pred.set_aspect('equal')
            ax_pred.grid(True, alpha=0.3)
            
            # Subplot 3: Error contours
            ax_err = axes[2]
            error_levels = np.linspace(0, error.max() if error.max() > 0 else 0.1, 11)
            cs_err = ax_err.contour(X, Y, error, levels=error_levels, cmap='hot')
            ax_err.clabel(cs_err, inline=True, fontsize=8)
            ax_err.set_title(fr'Absolute Error\n($R^2={r2:.4f}$, $MSE={mse:.2e}$)', fontsize=16, pad=15,
                           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                   edgecolor='gray', linewidth=2))
            ax_err.set_xlabel('x', fontsize=14)
            ax_err.set_ylabel('y', fontsize=14)
            ax_err.set_aspect('equal')
            ax_err.grid(True, alpha=0.3)
            
            # Overall title
            fig.suptitle(fr'Phase Field Contours at $t={t}$: {sim_name}', 
                        fontsize=18, y=0.98)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            
            # Save
            output_path = os.path.join(output_dir, f'{sim_name}_contour_step{t}.png')
            plt.savefig(output_path, dpi=250, bbox_inches='tight')
            plt.close()
        
        print(f"---> saved {len([t for t in timesteps if t < len(pred_seq)])} contour plots to {output_dir}")

    def plot_parity(self, target_seq, pred_seq, output_dir, sim_name):
        """Generate parity plot for all predictions."""
        os.makedirs(output_dir, exist_ok=True)
        print("Generating parity plot...")
        
        pred_flat = pred_seq.flatten()
        target_flat = target_seq.flatten()
        r2 = r2_score(target_flat, pred_flat)
        mse = mean_squared_error(target_flat, pred_flat)
        
        plt.figure(figsize=(7, 7))
        # Use hexbin for better visualization of density
        plt.hexbin(target_flat, pred_flat, gridsize=50, cmap='seismic', 
                   mincnt=1, norm=LogNorm())
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2.5, label='Perfect Prediction', alpha=0.8)
        plt.xlabel(r"Ground Truth $\phi$", fontsize=16)
        plt.ylabel(r'Predicted $\phi$', fontsize=16)
        plt.title(fr'Phase Field Parity Plot: {sim_name}\n($R^2={r2:.4f}$, $MSE={mse:.2e}$)', 
                 fontsize=16)
        cbar = plt.colorbar(label='Count', shrink=0.6)
        cbar.set_label('Count', fontsize=14)
        cbar.ax.tick_params(labelsize=12)
        plt.legend(fontsize=14, loc='lower right')
        plt.tick_params(labelsize=14)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.gca().set_aspect('equal')
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'{sim_name}_parity_plot.png')
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"---> saved parity plot to {output_path} ($R^2 = {r2:.4f}$, $MSE = {mse:.2e}$)")

    def create_video(self, frames_dir, output_video, fps=10, regenerate=False):
        """Create video from frames using ffmpeg."""
        if os.path.exists(output_video) and not regenerate:
            return True
        
        try:
            subprocess.run(['ffmpeg', '-version'], 
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("Error: ffmpeg not found. Please install ffmpeg to create videos.")
            print("   Install: sudo apt-get install ffmpeg (Linux) or brew install ffmpeg (Mac)")
            return False
        
        # Get absolute paths
        frames_dir_abs = os.path.abspath(frames_dir)
        output_video_abs = os.path.abspath(output_video)
        
        # Check if frames exist
        frame_files = sorted(Path(frames_dir).glob('frame_*.png'))
        if not frame_files:
            print(f"Error: No frame files found in {frames_dir}")
            return False
        
        print(f"Creating video: {output_video} at {fps} FPS from {len(frame_files)} frames...")
        try:
            # Change to frames directory for more reliable glob pattern handling
            original_dir = os.getcwd()
            try:
                os.chdir(frames_dir_abs)
                subprocess.run([
                    'ffmpeg', '-y',  # Overwrite output file
                    '-framerate', str(fps),
                    '-pattern_type', 'glob',
                    '-i', 'frame_*.png',
                    '-vf', 'scale=iw:-2,pad=iw+mod(iw\\,2):ih:0:0:black',  # Make height even, then pad width to be even
                    '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p',
                    '-crf', '23',
                    output_video_abs
                ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                return True
            finally:
                os.chdir(original_dir)
        except subprocess.CalledProcessError as e:
            print(f"Error creating video: {e}")
            if e.stderr:
                print(f"ffmpeg stderr: {e.stderr.decode('utf-8', errors='ignore')}")
            return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Enhanced evaluation for phase field evolution model')
    parser.add_argument('--model-path', type=str, required=True, 
                       help='Path to pretrained model (.pth file)')
    parser.add_argument('--pth-data-root', type=str, default=None,
                       help='PTH data root directory (e.g., ResultsDir_random_cracks). If set, uses PTH mode.')
    parser.add_argument('--config', type=str, default=None,
                       help='Config name for PTH mode (e.g., config_001)')
    parser.add_argument('--phase-dir', type=str, default='dataset_phase_images', 
                       help='Directory with phase field images (NPY mode)')
    parser.add_argument('--boundary-dir', type=str, default='dataset_boundary_conditions', 
                       help='Directory with boundary conditions (NPY mode)')
    parser.add_argument('--sim', type=str, default=None, 
                       help='Simulation name for NPY mode (e.g., sim_001)')
    parser.add_argument('--timesteps', nargs='+', type=int, 
                       default=[0, 15, 30, 50, 80], 
                       help='Timesteps to plot for contour figures (default: 0 15 30 50 80)')
    parser.add_argument('--max-steps', type=int, default=200, 
                       help='Maximum timesteps to simulate (default: 200)')
    parser.add_argument('--seq-len', type=int, default=10, 
                       help='Sequence length used during training (default: 10)')
    parser.add_argument('--use-fft', action='store_true', 
                       help='Enable FFT preprocessing')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', 
                       help='Output directory for plots and videos')
    parser.add_argument('--fps', type=int, default=10, 
                       help='Video frames per second (default: 10)')
    parser.add_argument('--regenerate', action='store_true', 
                       help='Force regeneration of existing files')
    parser.add_argument('--device', type=str, 
                       default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--list-sims', action='store_true', 
                       help='List available training and testing simulation IDs and exit')
    parser.add_argument('--train-sims-file', type=str, 
                       default='2_phase_time_evo/train_sims.txt',
                       help='Path to training simulations file')
    parser.add_argument('--test-sims-file', type=str, 
                       default='2_phase_time_evo/test_sims.txt',
                       help='Path to testing simulations file')
    parser.add_argument('--image-size', type=int, default=128,
                       help='Image size (default: 128)')
    parser.add_argument('--C-hid', type=int, default=64,
                       help='Hidden channels (default: 64)')
    parser.add_argument('--boundary-ch', type=int, default=64,
                       help='Boundary feature channels (default: 64)')
    parser.add_argument('--n-down', type=int, default=3,
                       help='Number of downsampling layers (default: 3)')
    args = parser.parse_args()

    # If --list-sims, show available sims and exit
    if args.list_sims:
        train_sims, test_sims = list_train_test_sims(args.train_sims_file, args.test_sims_file)
        print("="*70)
        print("Available Simulation IDs")
        print("="*70)
        print(f"\nTraining Simulations ({len(train_sims)}):")
        for i, sim in enumerate(train_sims, 1):
            print(f"  {i:3d}. {sim}")
        print(f"\nTesting Simulations ({len(test_sims)}):")
        for i, sim in enumerate(test_sims, 1):
            print(f"  {i:3d}. {sim}")
        print("="*70)
        sys.exit(0)

    # Determine mode (PTH or NPY)
    use_pth_mode = args.pth_data_root is not None and args.config is not None
    
    if use_pth_mode:
        sim_name = args.config
        print("="*70)
        print("Enhanced Phase Field Evolution Model Evaluation (PTH Mode)")
        print("="*70)
        print(f"Model: {args.model_path}")
        print(f"PTH Data Root: {args.pth_data_root}")
        print(f"Config: {args.config}")
    else:
        if args.sim is None:
            print("ERROR: Must provide --sim (NPY mode) or both --pth-data-root and --config (PTH mode)")
            sys.exit(1)
        sim_name = args.sim
        print("="*70)
        print("Enhanced Phase Field Evolution Model Evaluation (NPY Mode)")
        print("="*70)
        print(f"Model: {args.model_path}")
        print(f"Simulation: {args.sim}")
    
    print(f"Timesteps for contour plots: {args.timesteps}")
    print(f"Max steps: {args.max_steps}")
    print(f"Image size: {args.image_size}")
    print(f"FFT preprocessing: {args.use_fft}")
    print(f"Device: {args.device}")
    print(f"Video FPS: {args.fps}")
    print("="*70)
    print("")

    # Create evaluator
    evaluator = EnhancedModelEvaluator(
        model_path=args.model_path, 
        seq_len=args.seq_len,
        use_fft=args.use_fft, 
        device=args.device,
        image_size=args.image_size,
        C_hid=args.C_hid,
        boundary_ch=args.boundary_ch,
        n_down=args.n_down,
        pth_data_root=args.pth_data_root,
        phase_dir=args.phase_dir,
        boundary_dir=args.boundary_dir
    )
    
    # Run simulation
    if use_pth_mode:
        target_seq, pred_seq, boundary_seq = evaluator.run_simulation_pth(
            config_name=args.config, max_steps=args.max_steps
        )
    else:
        target_seq, pred_seq, boundary_seq = evaluator.run_simulation(
            sim_name=args.sim, max_steps=args.max_steps
        )
    
    # Generate video with 3 subplots
    print("\n[1/3] Generating video with comparison and errors...")
    video_path = evaluator.generate_video_with_errors(
        target_seq=target_seq, 
        pred_seq=pred_seq,
        output_dir=args.output_dir, 
        sim_name=sim_name,
        fps=args.fps,
        regenerate=args.regenerate
    )
    
    # Generate contour comparison plots
    print("\n[2/3] Generating contour comparison plots...")
    evaluator.plot_contour_comparison(
        target_seq=target_seq, 
        pred_seq=pred_seq,
        output_dir=args.output_dir, 
        timesteps=args.timesteps, 
        sim_name=sim_name
    )
    
    # Generate parity plot
    print("\n[3/3] Generating parity plot...")
    evaluator.plot_parity(
        target_seq=target_seq, 
        pred_seq=pred_seq,
        output_dir=args.output_dir, 
        sim_name=sim_name
    )
    
    print("")
    print("="*70)
    print("Evaluation complete!")
    print("="*70)
    print(f"Results saved to: {args.output_dir}/")
    if video_path:
        print(f"Video: {video_path}")
    print(f"Contour plots: {args.output_dir}/{sim_name}_contour_step*.png")
    print(f"Parity plot: {args.output_dir}/{sim_name}_parity_plot.png")
    print("="*70)

