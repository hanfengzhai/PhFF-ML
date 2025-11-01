"""Posterior sampling: infer phase field φ from boundary displacement history."""
import os, sys, argparse, numpy as np, torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
# sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', '../../'))
sys.path.append('../')
sys.path.append('../../')
from gen_cond_diffpy.data_utils import SequentialBoundaryDataset
from gen_cond_diffpy.forward_surrogate import ForwardSurrogate
from gen_cond_diffpy.diffusion_prior import DiffusionPrior
from gen_cond_diffpy.posterior_sampling import PosteriorSampler
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

def generate_sparse_measurements(phi_true, num_measurements=100, seed=None):
    """Generate random sparse measurements from true phase field."""
    if seed is not None:
        np.random.seed(seed)
    H, W = phi_true.shape
    # Sample random indices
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
    inferred_np = np.load(phi_file)
    # Load true phi if available
    true_phi = None
    sparse_indices = None
    sparse_values = None

    if args.test_sim and args.test_timestep is not None:
        from gen_cond_diffpy.data_utils import SequentialBoundaryDataset
        dataset = SequentialBoundaryDataset(
            phase_dir=args.phase_dir,
            boundary_dir=args.boundary_dir,
            sim_names=[args.test_sim],
            seq_len=args.seq_len,
            image_size=args.image_size)
        test_sample = None
        for i, (sim_name, start_idx) in enumerate(dataset.samples):
            if sim_name == args.test_sim and start_idx == args.test_timestep:
                test_sample = dataset[i]
                break
        if test_sample is None:
            test_sample = dataset[0]
        true_phi = test_sample['phi']  # Tensor
        true_np = true_phi.numpy()[0]  # Convert to numpy, remove first dim
        # Generate sparse measurements
        if args.sparse_weight > 0:
            sparse_indices, sparse_values = generate_sparse_measurements(
                true_np, num_measurements=args.num_sparse_measurements, seed=42)
        # Generate all plots
        _generate_all_plots(args, true_np, inferred_np, sparse_indices, sparse_values)
        return True
    else:
        # No ground truth available
        return False

def _generate_all_plots(args, true_np, inferred_np, sparse_indices=None, sparse_values=None):
    """Generate all inference plots."""
    # Comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(true_np, cmap='seismic', vmin=0, vmax=1)
    axes[0].set_title('True Phase Field', fontsize=14)
    axes[0].axis('off')
    axes[1].imshow(inferred_np, cmap='seismic', vmin=0, vmax=1)
    axes[1].set_title('Inferred Phase Field', fontsize=14)
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'inferred_phase_field.png'), dpi=200, bbox_inches='tight')
    plt.close()

    # Metrics and parity plot
    mse = np.mean((true_np - inferred_np) ** 2)
    rmse = np.sqrt(mse)
    r2 = r2_score(true_np.flatten(), inferred_np.flatten())
    mae = np.mean(np.abs(true_np - inferred_np))
    print(f"Reconstruction MSE: {mse:.6f}")
    print(f"Reconstruction RMSE: {rmse:.6f}")
    print(f"Reconstruction MAE: {mae:.6f}")
    print(f"Reconstruction R²: {r2:.6f}")

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(true_np.flatten(), inferred_np.flatten(), s=10, alpha=0.5, c='darkblue', label=fr"$R^2={r2:.4f}$")
    ax.plot([true_np.min(), true_np.max()], [true_np.min(), true_np.max()], 'r--', lw=2, label='Baseline')
    ax.set_xlabel('True Phase Field', fontsize=15)
    ax.set_ylabel('Inferred Phase Field', fontsize=15)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'parity_plot.png'), dpi=200, bbox_inches='tight'); plt.close()

    # Sparse measurements plot
    if args.sparse_weight > 0 and sparse_indices is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        im1 = axes[0].imshow(true_np, cmap='seismic', vmin=0, vmax=1)
        axes[0].set_title('True Phase Field', fontsize=15)
        axes[0].axis('off')
        plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        row_idx, col_idx = sparse_indices
        im2 = axes[1].imshow(true_np, cmap='gray', alpha=0.3, vmin=0, vmax=1)
        scatter = axes[1].scatter(col_idx, row_idx, c=sparse_values.numpy(), 
                                 cmap='seismic', s=30, vmin=0, vmax=1, edgecolors='black', linewidths=0.5)
        axes[1].set_title(f'Sparse Measurements ({len(sparse_values)} points)', fontsize=15)
        axes[1].axis('off')
        plt.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.04)
        plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'sparse_measurements.png'), dpi=200, bbox_inches='tight'); plt.close()
    print(f"✓ Regenerated all inference plots")

def load_models(args, device):
    """Load trained models."""
    print("Loading models...")
    # Load forward model
    forward_model = ForwardSurrogate(
        image_size=args.image_size,
        channels=args.forward_channels,
        modes=args.forward_modes,
        seq_len=args.seq_len).to(device)
    forward_checkpoint = torch.load(args.forward_model_path, map_location=device)
    if 'model_state_dict' in forward_checkpoint:
        forward_model.load_state_dict(forward_checkpoint['model_state_dict'])
    else:
        forward_model.load_state_dict(forward_checkpoint)
    forward_model.eval()
    print(f"✓ Loaded forward model from {args.forward_model_path}")
    # Load diffusion prior
    diffusion_model = DiffusionPrior(
        image_size=args.image_size,
        base_channels=args.diffusion_channels,
        num_timesteps=args.num_timesteps,
        beta_schedule=args.beta_schedule).to(device)
    diffusion_checkpoint = torch.load(args.diffusion_model_path, map_location=device)
    if 'model_state_dict' in diffusion_checkpoint:
        diffusion_model.load_state_dict(diffusion_checkpoint['model_state_dict'])
        if 'betas' in diffusion_checkpoint:
            diffusion_model.betas = diffusion_checkpoint['betas'].to(device)
    else:
        diffusion_model.load_state_dict(diffusion_checkpoint)
    # Move betas to device
    diffusion_model.betas = diffusion_model.betas.to(device)
    diffusion_model.alphas = diffusion_model.alphas.to(device)
    diffusion_model.alphas_cumprod = diffusion_model.alphas_cumprod.to(device)
    diffusion_model.alphas_cumprod_prev = diffusion_model.alphas_cumprod_prev.to(device)
    diffusion_model.sqrt_alphas_cumprod = diffusion_model.sqrt_alphas_cumprod.to(device)
    diffusion_model.sqrt_one_minus_alphas_cumprod = diffusion_model.sqrt_one_minus_alphas_cumprod.to(device)

    diffusion_model.eval()
    print(f"✓ Loaded diffusion prior from {args.diffusion_model_path}")
    return forward_model, diffusion_model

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
    forward_model, diffusion_model = load_models(args, device)

    # Estimate porosity and generate sparse measurements from true phase field if available
    true_porosity = None
    sparse_indices = None
    sparse_values = None

    if args.test_sim and args.test_timestep is not None:
        print(f"Loading test data: {args.test_sim} at timestep {args.test_timestep}")
        from gen_cond_diffpy.data_utils import SequentialBoundaryDataset
        dataset = SequentialBoundaryDataset(
            phase_dir=args.phase_dir,
            boundary_dir=args.boundary_dir,
            sim_names=[args.test_sim],
            seq_len=args.seq_len,
            image_size=args.image_size)
        test_sample = None
        for i, (sim_name, start_idx) in enumerate(dataset.samples):
            if sim_name == args.test_sim and start_idx == args.test_timestep:
                test_sample = dataset[i]
                break
        if test_sample is None:
            print(f"Warning: Could not find test sample. Using first sample.")
            test_sample = dataset[0]
        observed_boundary = test_sample['boundary_history'].unsqueeze(0).to(device)  # (1, seq_len, 4, 2)
        true_phi = test_sample['phi'].unsqueeze(0).to(device)  # (1, 1, H, W)
        true_porosity = float(true_phi.mean().item())
        # Generate sparse measurements from true phase field
        if args.sparse_weight > 0:
            true_phi_np = true_phi[0, 0].cpu().numpy()
            sparse_indices, sparse_values = generate_sparse_measurements(
                true_phi_np, num_measurements=args.num_sparse_measurements, seed=42)
            sparse_values = sparse_values.to(device)
            print(f"Generated {args.num_sparse_measurements} sparse measurements")
        print(f"Observed boundary shape: {observed_boundary.shape}")
        print(f"True porosity: {true_porosity:.6f}")
    else:
        # Generate synthetic boundary data for testing
        print("Generating synthetic boundary data...")
        observed_boundary = torch.randn(1, args.seq_len, 4, 2, device=device) * 0.01
        true_phi = None

    sampler = PosteriorSampler(
        diffusion_model=diffusion_model,
        forward_model=forward_model,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        porosity_weight=args.porosity_weight,
        smoothness_weight=args.smoothness_weight,
        true_porosity=true_porosity,
        sparse_weight=args.sparse_weight,
        sparse_indices=sparse_indices,
        sparse_values=sparse_values)
    print("Running posterior sampling...")
    inferred_phi, guidance_losses = sampler.sample(
        observed_boundary_history=observed_boundary,
        batch_size=1, device=device)
    print(f"✓ Sampling complete. Final guidance loss: {guidance_losses[-1]:.4e}")
    os.makedirs(args.output_dir, exist_ok=True)

    inferred_np = inferred_phi[0, 0].cpu().numpy()
    np.save(os.path.join(args.output_dir, 'inferred_phi.npy'), inferred_np)
    print(f"✓ Saved inferred phase field: {args.output_dir}/inferred_phi.npy")

    # Plot comparison with ground truth if available
    fig, axes = plt.subplots(1, 2 if true_phi is not None else 1, figsize=(10 if true_phi is not None else 5, 5))
    if true_phi is not None:
        true_np = true_phi[0, 0].cpu().numpy()
        axes[0].imshow(true_np, cmap='seismic', vmin=0, vmax=1)
        axes[0].set_title('True Phase Field', fontsize=14)
        axes[0].axis('off')
        axes[1].imshow(inferred_np, cmap='seismic', vmin=0, vmax=1)
        axes[1].set_title('Inferred Phase Field', fontsize=14)
        axes[1].axis('off')

        # Compute metrics
        mse = np.mean((true_np - inferred_np) ** 2)
        rmse = np.sqrt(mse)
        r2 = r2_score(true_np.flatten(), inferred_np.flatten())
        mae = np.mean(np.abs(true_np - inferred_np))
        print(f"Reconstruction MSE: {mse:.6f}")
        print(f"Reconstruction RMSE: {rmse:.6f}")
        print(f"Reconstruction MAE: {mae:.6f}")
        print(f"Reconstruction R²: {r2:.6f}")
    else:
        axes.imshow(inferred_np, cmap='seismic', vmin=0, vmax=1)
        axes.set_title('Inferred Phase Field', fontsize=14)
        axes.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'inferred_phase_field.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved visualization: {args.output_dir}/inferred_phase_field.png")

    # Plot parity plot with metrics if ground truth is available
    if true_phi is not None:
        true_np = true_phi[0, 0].cpu().numpy()
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.scatter(true_np.flatten(), inferred_np.flatten(), s=10, alpha=0.5, c='darkblue', label=fr"$R^2={r2:.4f}$")
        ax.plot([true_np.min(), true_np.max()], [true_np.min(), true_np.max()], 'r--', lw=2, label='Baseline')
        ax.set_xlabel('True Phase Field', fontsize=15)
        ax.set_ylabel('Inferred Phase Field', fontsize=15)
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'parity_plot.png'), dpi=200, bbox_inches='tight'); plt.close()
        print(f"✓ Saved parity plot: {args.output_dir}/parity_plot.png")
        # Plot sparse measurements visualization
        if args.sparse_weight > 0 and sparse_indices is not None:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            # Left: ground truth
            im1 = axes[0].imshow(true_np, cmap='seismic', vmin=0, vmax=1)
            axes[0].set_title('True Phase Field', fontsize=15)
            axes[0].axis('off')
            plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
            # Right: sparse points colored by phi values
            H, W = true_np.shape
            sparse_map = np.zeros((H, W))
            row_idx, col_idx = sparse_indices
            # Create grid for scatter plot
            y_coords = np.linspace(0, H-1, H)
            x_coords = np.linspace(0, W-1, W)
            X, Y = np.meshgrid(x_coords, y_coords)
            # Plot the ground truth as background
            im2 = axes[1].imshow(true_np, cmap='gray', alpha=0.3, vmin=0, vmax=1)
            # Scatter sparse measurements
            scatter = axes[1].scatter(col_idx, row_idx, c=sparse_values.cpu().numpy(), 
                                      cmap='seismic', s=30, vmin=0, vmax=1, edgecolors='black', linewidths=0.5)
            axes[1].set_title(f'Sparse Measurements ({len(sparse_values)} points)', fontsize=15)
            axes[1].axis('off')
            plt.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.04)
            plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'sparse_measurements.png'), dpi=200, bbox_inches='tight'); plt.close()
            print(f"✓ Saved sparse measurements visualization: {args.output_dir}/sparse_measurements.png")
    plt.figure(figsize=(7,5))
    plt.plot(guidance_losses, color='darkblue', lw=1.5)
    plt.yscale("log"); plt.xlabel("Sampling Step"); plt.ylabel(r"Loss $\mathcal{L}$")
    plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'guidance_loss_curve.png'), dpi=250,); plt.close()
    print(f"✓ Saved guidance loss curve: {args.output_dir}/guidance_loss_curve.png")
    print("Verifying forward prediction...")
    with torch.no_grad():
        pred_boundary = forward_model(inferred_phi)
        forward_error = torch.nn.functional.mse_loss(pred_boundary, observed_boundary)
        print(f"Forward prediction error: {forward_error.item():.6e}")
    print("Inference complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Posterior sampling: infer phase field from boundary history')
    parser.add_argument('--forward-model-path', type=str, required=True, help='Path to trained forward model')
    parser.add_argument('--diffusion-model-path', type=str, required=True, help='Path to trained diffusion prior')
    parser.add_argument('--phase-dir', type=str, default='../dataset_phase_images', help='Phase field directory')
    parser.add_argument('--boundary-dir', type=str, default='../dataset_boundary_conditions', help='Boundary conditions directory')
    parser.add_argument('--output-dir', type=str, default='results_inference', help='Output directory')
    parser.add_argument('--image-size', type=int, default=128, help='Image size')
    parser.add_argument('--seq-len', type=int, default=10, help='Sequence length')
    parser.add_argument('--forward-channels', type=int, default=32, help='Forward model channels')
    parser.add_argument('--forward-modes', type=int, default=16, help='Forward model FNO modes')
    parser.add_argument('--diffusion-channels', type=int, default=64, help='Diffusion model channels')
    parser.add_argument('--num-timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--beta-schedule', type=str, default='linear', choices=['linear', 'cosine'], help='Beta schedule')
    parser.add_argument('--guidance-scale', type=float, default=1.0, help='Guidance scale for DPS')
    parser.add_argument('--num-inference-steps', type=int, default=50, help='Number of inference steps')
    parser.add_argument('--porosity-weight', type=float, default=1.0, help='Weight for porosity constraint')
    parser.add_argument('--smoothness-weight', type=float, default=0.1, help='Weight for smoothness constraint (TV penalty)')
    parser.add_argument('--sparse-weight', type=float, default=5.0, help='Weight for sparse measurement constraint')
    parser.add_argument('--num-sparse-measurements', type=int, default=100, help='Number of sparse measurements to use')
    parser.add_argument('--test-sim', type=str, default=None, help='Test simulation name')
    parser.add_argument('--test-timestep', type=int, default=None, help='Test timestep')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-inference', action='store_true', help='Skip inference if results already exist')

    args = parser.parse_args()
    infer(args)