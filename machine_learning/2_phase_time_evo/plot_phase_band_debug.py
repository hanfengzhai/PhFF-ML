"""
Plotting-only script for inspecting phase field band masks and predictions.
Visualizes target phi, predicted phi (if model provided), and band mask overlays.
"""
import os, sys, argparse, numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tqdm import tqdm

# Add src to path for plotting params
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
try:
    from src.data_processing import plotting_params
    plt.rcParams.update(plotting_params)
except ImportError:
    pass

# Import model
from phasefield_convgru import PhaseFieldConvGRUModel


def load_sample(phase_dir, boundary_dir, sim_name, start_idx, seq_len):
    """Load a single sample from dataset."""
    phase_sim_dir = os.path.join(phase_dir, sim_name)
    boundary_sim_dir = os.path.join(boundary_dir, sim_name)
    
    phase_files = sorted([f for f in os.listdir(phase_sim_dir) if f.endswith('.npy')])
    
    if start_idx + seq_len >= len(phase_files):
        raise ValueError(f"start_idx {start_idx} + seq_len {seq_len} >= {len(phase_files)} files")
    
    # Load input sequence
    phase_seq = []
    boundary_seq = []
    for i in range(seq_len):
        fname = phase_files[start_idx + i]
        phase_path = os.path.join(phase_sim_dir, fname)
        phase = np.load(phase_path)
        if phase.ndim == 3:
            phase = phase[0]
        phase_seq.append(phase)
        
        boundary_path = os.path.join(boundary_sim_dir, fname)
        boundary = np.load(boundary_path)
        boundary_seq.append(boundary)
    
    # Load target
    target_fname = phase_files[start_idx + seq_len]
    target_path = os.path.join(phase_sim_dir, target_fname)
    target_phi = np.load(target_path)
    if target_phi.ndim == 3:
        target_phi = target_phi[0]
    
    phase_seq = np.array(phase_seq)  # (T, H, W)
    boundary_seq = np.array(boundary_seq)  # (T, 4, 2)
    
    return phase_seq, boundary_seq, target_phi


def predict_sample(model, phase_seq, boundary_seq, device):
    """Run model prediction on a sample."""
    # Convert to tensors
    phase_tensor = torch.FloatTensor(phase_seq).unsqueeze(1).unsqueeze(0).to(device)  # (1, T, 1, H, W)
    boundary_tensor = torch.FloatTensor(boundary_seq).unsqueeze(0).to(device)  # (1, T, 4, 2)
    
    model.eval()
    with torch.no_grad():
        pred_logits, _ = model(phase_tensor, boundary_tensor)
        pred_phi = torch.sigmoid(pred_logits).squeeze().cpu().numpy()  # (H, W)
    
    return pred_phi


def plot_sample(phase_seq, boundary_seq, target_phi, pred_phi=None, 
                band_low=0.4, band_high=0.6, output_path=None):
    """Plot a single sample with band mask overlay."""
    H, W = target_phi.shape
    
    # Compute band masks
    target_band = (target_phi >= band_low) & (target_phi <= band_high)
    if pred_phi is not None:
        pred_band = (pred_phi >= band_low) & (pred_phi <= band_high)
    
    # Create figure
    n_cols = 3 if pred_phi is not None else 2
    fig, axes = plt.subplots(2, n_cols, figsize=(6*n_cols, 12))
    
    # Row 1: Phase fields
    # Target
    ax = axes[0, 0]
    im = ax.imshow(target_phi, cmap='seismic', vmin=0, vmax=1)
    ax.set_title('Target φ', fontsize=14)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Predicted (if available)
    if pred_phi is not None:
        ax = axes[0, 1]
        im = ax.imshow(pred_phi, cmap='seismic', vmin=0, vmax=1)
        ax.set_title('Predicted φ', fontsize=14)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)
        
        # Error
        ax = axes[0, 2]
        error = np.abs(pred_phi - target_phi)
        im = ax.imshow(error, cmap='hot', vmin=0, vmax=0.1)
        ax.set_title('Absolute Error', fontsize=14)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)
    else:
        axes[0, 1].axis('off')
        if n_cols > 2:
            axes[0, 2].axis('off')
    
    # Row 2: Band masks with overlay
    # Target with band overlay
    ax = axes[1, 0]
    im = ax.imshow(target_phi, cmap='gray', vmin=0, vmax=1, alpha=0.7)
    # Overlay band mask
    band_overlay = np.zeros((H, W, 4))
    band_overlay[:, :, 1] = target_band.astype(float) * 0.5  # Green overlay
    ax.imshow(band_overlay)
    ax.set_title(f'Target φ + Band Mask\n[{band_low}, {band_high}]', fontsize=14)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Predicted with band overlay (if available)
    if pred_phi is not None:
        ax = axes[1, 1]
        im = ax.imshow(pred_phi, cmap='gray', vmin=0, vmax=1, alpha=0.7)
        band_overlay = np.zeros((H, W, 4))
        band_overlay[:, :, 1] = pred_band.astype(float) * 0.5
        ax.imshow(band_overlay)
        ax.set_title(f'Predicted φ + Band Mask', fontsize=14)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)
        
        # Band mask comparison
        ax = axes[1, 2]
        comparison = np.zeros((H, W, 3))
        comparison[:, :, 0] = target_band.astype(float)  # Red: target only
        comparison[:, :, 1] = pred_band.astype(float)  # Green: pred only
        comparison[:, :, 2] = (target_band & pred_band).astype(float)  # Blue: intersection
        ax.imshow(comparison)
        ax.set_title('Band Mask Comparison\n(Red: target, Green: pred, Blue: overlap)', fontsize=12)
        ax.axis('off')
    else:
        axes[1, 1].axis('off')
        if n_cols > 2:
            axes[1, 2].axis('off')
    
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
    else:
        plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot phase field band masks for debugging')
    parser.add_argument('--phase-dir', type=str, default='dataset_phase_images',
                        help='Directory with phase field images')
    parser.add_argument('--boundary-dir', type=str, default='dataset_boundary_conditions',
                        help='Directory with boundary conditions')
    parser.add_argument('--sim', type=str, required=True,
                        help='Simulation name')
    parser.add_argument('--start-idx', type=int, default=0,
                        help='Starting index for sequence')
    parser.add_argument('--seq-len', type=int, default=10,
                        help='Sequence length')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to trained model (optional)')
    parser.add_argument('--band-low', type=float, default=0.4,
                        help='Lower bound for band mask')
    parser.add_argument('--band-high', type=float, default=0.6,
                        help='Upper bound for band mask')
    parser.add_argument('--num-samples', type=int, default=3,
                        help='Number of samples to plot (if start-idx not specified, will use first num_samples)')
    parser.add_argument('--output-dir', type=str, default='band_debug_plots',
                        help='Output directory for plots')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--C-hid', type=int, default=64)
    parser.add_argument('--boundary-ch', type=int, default=64)
    parser.add_argument('--n-down', type=int, default=3)
    parser.add_argument('--use-fft', action='store_true', help='Enable FFT preprocessing')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model if provided
    model = None
    if args.model_path:
        print(f"Loading model from: {args.model_path}")
        model = PhaseFieldConvGRUModel(
            image_size=args.image_size,
            C_hid=args.C_hid,
            boundary_feat_channels=args.boundary_ch,
            n_down=args.n_down,
            num_layers=1,
            use_fft=args.use_fft
        )
        model.load_state_dict(torch.load(args.model_path, map_location=args.device, weights_only=False))
        model = model.to(args.device)
        model.eval()
        print("✓ Model loaded")
    
    # Get available files to determine valid start indices
    phase_sim_dir = os.path.join(args.phase_dir, args.sim)
    if not os.path.exists(phase_sim_dir):
        print(f"ERROR: Phase directory not found: {phase_sim_dir}")
        sys.exit(1)
    
    phase_files = sorted([f for f in os.listdir(phase_sim_dir) if f.endswith('.npy')])
    max_start_idx = len(phase_files) - args.seq_len - 1
    
    if args.start_idx >= 0:
        # Use specific start index
        start_indices = [args.start_idx]
    else:
        # Use first num_samples valid sequences
        start_indices = list(range(min(args.num_samples, max_start_idx + 1)))
    
    print(f"Plotting {len(start_indices)} samples from {args.sim}")
    print(f"Band: [{args.band_low}, {args.band_high}]")
    print("="*60)
    
    for i, start_idx in enumerate(start_indices):
        if start_idx > max_start_idx:
            print(f"Warning: start_idx {start_idx} exceeds max {max_start_idx}, skipping")
            continue
        
        try:
            # Load sample
            phase_seq, boundary_seq, target_phi = load_sample(
                args.phase_dir, args.boundary_dir, args.sim, start_idx, args.seq_len
            )
            
            # Predict if model available
            pred_phi = None
            if model is not None:
                pred_phi = predict_sample(model, phase_seq, boundary_seq, args.device)
            
            # Plot
            output_path = os.path.join(args.output_dir, 
                                      f'{args.sim}_start{start_idx}_band_debug.png')
            plot_sample(phase_seq, boundary_seq, target_phi, pred_phi,
                       band_low=args.band_low, band_high=args.band_high,
                       output_path=output_path)
        
        except Exception as e:
            print(f"Error processing start_idx {start_idx}: {e}")
            continue
    
    print("="*60)
    print(f"Plots saved to: {args.output_dir}/")
    print("="*60)


if __name__ == '__main__':
    main()

