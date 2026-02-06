"""Super-resolution inference: infer phase field φ from sparse measurements."""
import os, sys, argparse, numpy as np, torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.append('../')
sys.path.append('../../')
# Import from current directory (1_gen_cond_diff) - can't use standard import due to numeric prefix
import importlib.util
_current_dir = os.path.dirname(__file__)
_data_utils_spec = importlib.util.spec_from_file_location("data_utils", os.path.join(_current_dir, "data_utils.py"))
data_utils = importlib.util.module_from_spec(_data_utils_spec)
_data_utils_spec.loader.exec_module(data_utils)
PhaseFieldBoundaryDataset = data_utils.PhaseFieldBoundaryDataset
mean_field_upsample_sparse_measurements = data_utils.mean_field_upsample_sparse_measurements

_conditional_superres_spec = importlib.util.spec_from_file_location("conditional_superres_diffusion", os.path.join(_current_dir, "conditional_superres_diffusion.py"))
conditional_superres_diffusion = importlib.util.module_from_spec(_conditional_superres_spec)
_conditional_superres_spec.loader.exec_module(conditional_superres_diffusion)
ConditionalSuperResDiffusion = conditional_superres_diffusion.ConditionalSuperResDiffusion
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

def generate_sparse_measurements(phi_true, num_measurements=100, seed=None, method='grid'):
    """Generate sparse measurements from true phase field using grid, voronoi, or random sampling."""
    if seed is not None:
        np.random.seed(seed)
    H, W = phi_true.shape

    if method == 'grid':
        # Uniform grid sampling
        grid_size = int(np.sqrt(num_measurements))
        y_coords = np.linspace(0, H-1, grid_size, dtype=int)
        x_coords = np.linspace(0, W-1, grid_size, dtype=int)
        X, Y = np.meshgrid(x_coords, y_coords)
        row_indices = Y.ravel()
        col_indices = X.ravel()

    elif method == 'voronoi':
        # Use scipy.spatial for Voronoi-based sampling
        try:
            from scipy.spatial import Voronoi, voronoi_plot_2d
        except ImportError:
            print("Warning: scipy not available, falling back to grid sampling")
            method = 'grid'
            grid_size = int(np.sqrt(num_measurements))
            y_coords = np.linspace(0, H-1, grid_size, dtype=int)
            x_coords = np.linspace(0, W-1, grid_size, dtype=int)
            X, Y = np.meshgrid(x_coords, y_coords)
            row_indices = Y.ravel()
            col_indices = X.ravel()
        else:
            # Generate initial random points with jitter
            num_pts = int(np.sqrt(num_measurements))
            y_coords = np.linspace(0, H-1, num_pts)
            x_coords = np.linspace(0, W-1, num_pts)
            X, Y = np.meshgrid(x_coords, y_coords)
            points = np.column_stack([Y.ravel(), X.ravel()])
            # Add jitter for better coverage
            jitter = np.random.normal(0, min(H,W) * 0.1, points.shape)
            points = np.clip(points + jitter, 0, max(H-1, W-1))
            # Find nearest integer pixel coordinates
            row_indices = np.round(points[:, 0]).astype(int)
            col_indices = np.round(points[:, 1]).astype(int)
            row_indices = np.clip(row_indices, 0, H-1)
            col_indices = np.clip(col_indices, 0, W-1)
            # Remove duplicates and limit to num_measurements
            unique_pairs = {}
            for r, c in zip(row_indices, col_indices):
                unique_pairs[(r, c)] = True
                if len(unique_pairs) >= num_measurements:
                    break
            row_indices = np.array([r for r, c in unique_pairs.keys()])
            col_indices = np.array([c for r, c in unique_pairs.keys()])

    else:  # method == 'random'
        # Random sampling
        flat_indices = np.random.choice(H * W, size=num_measurements, replace=False)
        row_indices = flat_indices // W
        col_indices = flat_indices % W
    # Extract values
    measured_values = phi_true[row_indices, col_indices]
    return (row_indices, col_indices), torch.tensor(measured_values, dtype=torch.float32)

def regenerate_inference_plots(args):
    """Regenerate all inference plots from saved data."""
    phi_file = os.path.join(args.output_dir, 'inferred_phi.npy')
    if not os.path.exists(phi_file):
        print(f"Warning: Cannot regenerate plots, inferred_phi.npy not found")
        return False
    # Load inferred phi
    inferred_np = np.load(phi_file, allow_pickle=True)
    # Load true phi if available
    true_phi = None
    sparse_indices = None
    sparse_values = None

    if args.test_sim and args.test_timestep is not None:
        dataset = PhaseFieldBoundaryDataset(
            phase_dir=args.phase_dir,
            boundary_dir=args.boundary_dir,
            sim_names=[args.test_sim],
            image_size=args.image_size)
        # Find the sample at the specified timestep
        for i, (sim_name, timestep, _) in enumerate(dataset.samples):
            if sim_name == args.test_sim and timestep == args.test_timestep:
                sample = dataset[i]
                true_phi = sample['phi'].numpy()[0]  # (H, W)
                break
        if true_phi is None:
            print(f"Warning: Could not find test sample, using first sample")
            sample = dataset[0]
            true_phi = sample['phi'].numpy()[0]
        
        # Regenerate sparse measurements
        sparse_indices, sparse_values = generate_sparse_measurements(
            true_phi, num_measurements=args.num_sparse_measurements, seed=42, method=args.sparse_method)
        sparse_values = sparse_values.numpy()

    # Regenerate all plots
    _generate_all_plots(args, inferred_np, true_phi, sparse_indices, sparse_values)
    return True

def _generate_all_plots(args, inferred_np, true_phi=None, sparse_indices=None, sparse_values=None):
    """Generate all inference plots."""
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Main comparison plot
    if true_phi is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        im0 = axes[0].imshow(true_phi, cmap='seismic', vmin=0, vmax=1)
        axes[0].set_title('True Phase Field', fontsize=15)
        axes[0].axis('off')
        cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
        cbar0.ax.tick_params(labelsize=15)
        im1 = axes[1].imshow(inferred_np, cmap='seismic', vmin=0, vmax=1)
        axes[1].set_title('Inferred Phase Field', fontsize=15)
        axes[1].axis('off')
        cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        cbar1.ax.tick_params(labelsize=15)
        
        # Compute metrics
        mse = np.mean((true_phi - inferred_np) ** 2)
        rmse = np.sqrt(mse)
        r2 = r2_score(true_phi.flatten(), inferred_np.flatten())
        mae = np.mean(np.abs(true_phi - inferred_np))
        print(f"Reconstruction MSE: {mse:.6f}")
        print(f"Reconstruction RMSE: {rmse:.6f}")
        print(f"Reconstruction MAE: {mae:.6f}")
        print(f"Reconstruction R²: {r2:.6f}")
    else:
        fig, ax = plt.subplots(figsize=(5, 5))
        im = ax.imshow(inferred_np, cmap='seismic', vmin=0, vmax=1)
        ax.set_title('Inferred Phase Field', fontsize=15)
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'inferred_phase_field.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved visualization: {args.output_dir}/inferred_phase_field.png")

    if true_phi is not None:
        # Parity plot
        r2 = r2_score(true_phi.flatten(), inferred_np.flatten())
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(true_phi.flatten(), inferred_np.flatten(), s=10, alpha=0.5, c='darkblue', label=fr"$R^2={r2:.4f}$")
        ax.plot([true_phi.min(), true_phi.max()], [true_phi.min(), true_phi.max()], 'r--', lw=2, label='Baseline')
        ax.set_xlabel('True Phase Field', fontsize=15)
        ax.set_ylabel('Inferred Phase Field', fontsize=15)
        ax.legend(fontsize=15); ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=15)
        plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'parity_plot.png'), dpi=200, bbox_inches='tight'); plt.close()
        print(f"✓ Saved parity plot: {args.output_dir}/parity_plot.png")
        
        # Sparse measurements visualization
        if sparse_indices is not None and sparse_values is not None:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            # Left: ground truth
            im1 = axes[0].imshow(true_phi, cmap='seismic', vmin=0, vmax=1)
            axes[0].set_title('True Phase Field', fontsize=15)
            axes[0].axis('off')
            cbar1 = plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
            cbar1.ax.tick_params(labelsize=15)
            # Right: sparse points colored by phi values
            H, W = true_phi.shape
            row_idx, col_idx = sparse_indices
            # Plot the ground truth as background
            im2 = axes[1].imshow(true_phi, cmap='gray', alpha=0.3, vmin=0, vmax=1)
            # Try to plot Voronoi grid if available
            try:
                from scipy.spatial import Voronoi, voronoi_plot_2d
                points = np.column_stack([row_idx, col_idx])
                vor = Voronoi(points)
                voronoi_plot_2d(vor, ax=axes[1], show_vertices=False, line_colors='blue', line_width=0.5, alpha=0.3)
            except ImportError:
                pass
            # Scatter sparse measurements
            scatter = axes[1].scatter(col_idx, row_idx, c=sparse_values, 
                                      cmap='seismic', s=30, vmin=0, vmax=1, edgecolors='black', linewidths=0.5, zorder=10)
            axes[1].set_title(f'Sparse Measurements ({len(sparse_values)} points)', fontsize=15)
            axes[1].axis('off')
            cbar2 = plt.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.04)
            cbar2.ax.tick_params(labelsize=15)
            plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'sparse_measurements.png'), dpi=200, bbox_inches='tight'); plt.close()
            print(f"✓ Saved sparse measurements visualization: {args.output_dir}/sparse_measurements.png")
        
        # FFT filtering comparison
        def low_pass_filter(field, cutoff=0.3):
            fft_vals = np.fft.fft2(field)
            fft_shift = np.fft.fftshift(fft_vals)
            rows, cols = field.shape
            crow, ccol = rows // 2, cols // 2
            mask = np.zeros((rows, cols))
            y, x = np.ogrid[:rows, :cols]
            mask_area = (y - crow)**2 + (x - ccol)**2 <= (cutoff * min(rows, cols))**2
            mask[mask_area] = 1
            fft_shift_filtered = fft_shift * mask
            fft_vals_filtered = np.fft.ifftshift(fft_shift_filtered)
            field_filtered = np.real(np.fft.ifft2(fft_vals_filtered))
            return field_filtered, mask
        inferred_filtered, mask = low_pass_filter(inferred_np)
        mse_filtered = np.mean((true_phi - inferred_filtered) ** 2)
        rmse_filtered = np.sqrt(mse_filtered)
        r2_filtered = r2_score(true_phi.flatten(), inferred_filtered.flatten())
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        im1 = axes[0].imshow(inferred_filtered, cmap='seismic', vmin=0, vmax=1)
        axes[0].set_title(f'Inferred (FFT filtered)\n(R²={r2_filtered:.4f})', fontsize=15)
        axes[0].axis('off')
        cbar1 = plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        cbar1.ax.tick_params(labelsize=15)
        im2 = axes[1].imshow(true_phi, cmap='seismic', vmin=0, vmax=1)
        axes[1].set_title(f'True Phase Field\n(Reference)', fontsize=15)
        axes[1].axis('off')
        cbar2 = plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        cbar2.ax.tick_params(labelsize=15)
        im3 = axes[2].imshow(np.abs(true_phi - inferred_filtered), cmap='seismic', vmin=0, vmax=1)
        axes[2].set_title('Absolute Error', fontsize=15)
        axes[2].axis('off')
        cbar3 = plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
        cbar3.ax.tick_params(labelsize=15)
        plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'fft_filtered_comparison.png'), dpi=200, bbox_inches='tight'); plt.close()
        print(f"✓ Saved FFT filtered comparison: {args.output_dir}/fft_filtered_comparison.png")
        print(f"  Filtered R²: {r2_filtered:.6f}, RMSE: {rmse_filtered:.6f}")

def load_superres_model(args, device):
    """Load trained super-resolution model."""
    print("Loading super-resolution model...")
    model = ConditionalSuperResDiffusion(
        image_size=args.image_size,
        base_channels=args.base_channels,
        num_timesteps=args.num_timesteps,
        beta_schedule=args.beta_schedule,
        use_aux_conditioning=args.use_aux_conditioning).to(device)
    
    checkpoint = torch.load(args.superres_model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        if 'betas' in checkpoint:
            model.betas = checkpoint['betas'].to(device)
    else:
        model.load_state_dict(checkpoint)
    
    # Move schedule tensors to device
    model.betas = model.betas.to(device)
    model.alphas = model.alphas.to(device)
    model.alphas_cumprod = model.alphas_cumprod.to(device)
    model.sqrt_alphas_cumprod = model.sqrt_alphas_cumprod.to(device)
    model.sqrt_one_minus_alphas_cumprod = model.sqrt_one_minus_alphas_cumprod.to(device)
    
    model.eval()
    print(f"✓ Loaded super-resolution model from {args.superres_model_path}")
    return model

def infer(args):
    if args.skip_inference:
        phi_file = os.path.join(args.output_dir, 'inferred_phi.npy')
        if os.path.exists(phi_file):
            print(f"⏭️  Skipping inference. Results exist: {phi_file}")
            print("Regenerating plots from saved results...")
            regenerate_inference_plots(args)
            return
        else:
            print(f"Warning: --skip-inference specified but inferred_phi.npy not found")
            print("Proceeding with inference...")
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    model = load_superres_model(args, device)

    # Load test data if available
    true_phi = None
    sparse_indices = None
    sparse_values = None
    porosity = None

    if args.test_sim and args.test_timestep is not None:
        print(f"Loading test data: {args.test_sim} at timestep {args.test_timestep}")
        dataset = PhaseFieldBoundaryDataset(
            phase_dir=args.phase_dir,
            boundary_dir=args.boundary_dir,
            sim_names=[args.test_sim],
            image_size=args.image_size)
        
        # Find the sample at the specified timestep
        test_sample = None
        for i, (sim_name, timestep, _) in enumerate(dataset.samples):
            if sim_name == args.test_sim and timestep == args.test_timestep:
                test_sample = dataset[i]
                break
        
        if test_sample is None:
            print(f"Warning: Could not find test sample. Using first sample.")
            test_sample = dataset[0]
        
        true_phi_np = test_sample['phi'].numpy()[0]  # (H, W)
        true_phi = true_phi_np
        porosity = float(true_phi_np.mean())
        
        # Generate sparse measurements from true phase field
        sparse_indices, sparse_values = generate_sparse_measurements(
            true_phi_np, num_measurements=args.num_sparse_measurements, seed=42, method=args.sparse_method)
        sparse_values_np = sparse_values.numpy()
        print(f"Generated {args.num_sparse_measurements} sparse measurements")
        print(f"True porosity: {porosity:.6f}")
    else:
        # Generate synthetic sparse measurements for testing
        print("Generating synthetic sparse measurements...")
        H, W = args.image_size, args.image_size
        sparse_indices, sparse_values = generate_sparse_measurements(
            np.random.rand(H, W), num_measurements=args.num_sparse_measurements, seed=42, method=args.sparse_method)
        sparse_values_np = sparse_values.numpy()
        porosity = None

    # Mean-field upsample sparse measurements to full resolution
    print("Upsampling sparse measurements using mean field approach...")
    row_indices, col_indices = sparse_indices
    low_res_map = mean_field_upsample_sparse_measurements(
        sparse_values_np, row_indices, col_indices, 
        output_shape=(args.image_size, args.image_size), method='bilinear')
    low_res_map_t = torch.FloatTensor(low_res_map).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, H, W)

    # Prepare auxiliary conditioning if needed
    aux_cond = None
    if args.use_aux_conditioning and porosity is not None:
        porosity_t = torch.FloatTensor([porosity]).to(device)  # (1,)
        aux_cond = porosity_t[:, None, None, None].expand(-1, 1, args.image_size, args.image_size)  # (1, 1, H, W)

    # Generate high-resolution phase field using super-resolution model
    print("Generating high-resolution phase field...")
    with torch.no_grad():
        inferred_phi = model.sample(low_res_map_t, device=device, aux_cond=aux_cond)  # (1, 1, H, W)
    
    inferred_np = inferred_phi[0, 0].cpu().numpy()
    os.makedirs(args.output_dir, exist_ok=True)
    np.save(os.path.join(args.output_dir, 'inferred_phi.npy'), inferred_np)
    print(f"✓ Saved inferred phase field: {args.output_dir}/inferred_phi.npy")

    # Generate all plots
    _generate_all_plots(args, inferred_np, true_phi, sparse_indices, sparse_values_np)
    print("Inference complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Super-resolution inference: infer phase field from sparse measurements')
    parser.add_argument('--superres-model-path', type=str, required=True, help='Path to trained super-resolution model')
    parser.add_argument('--phase-dir', type=str, default='../dataset_phase_images', help='Phase field directory')
    parser.add_argument('--boundary-dir', type=str, default='../dataset_boundary_conditions', help='Boundary conditions directory')
    parser.add_argument('--output-dir', type=str, default='results_inference', help='Output directory')
    parser.add_argument('--image-size', type=int, default=128, help='Image size')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channels for U-Net')
    parser.add_argument('--num-timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--beta-schedule', type=str, default='linear', choices=['linear', 'cosine'], help='Beta schedule')
    parser.add_argument('--use-aux-conditioning', action='store_true', help='Use porosity as auxiliary conditioning')
    parser.add_argument('--num-sparse-measurements', type=int, default=100, help='Number of sparse measurements to use')
    parser.add_argument('--sparse-method', type=str, default='grid', choices=['grid', 'voronoi', 'random'], help='Sampling method for sparse measurements (default: grid)')
    parser.add_argument('--test-sim', type=str, default=None, help='Test simulation name')
    parser.add_argument('--test-timestep', type=int, default=None, help='Test timestep')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-inference', action='store_true', help='Skip inference if results already exist')

    args = parser.parse_args()
    infer(args)
