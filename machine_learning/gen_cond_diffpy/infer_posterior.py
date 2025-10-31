"""Posterior sampling: infer phase field φ from boundary displacement history."""
import os, sys, argparse
import numpy as np, torch
from tqdm import tqdm
import matplotlib.pyplot as plt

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
    device = torch.device(args.device)
    print(f"Using device: {device}")
    forward_model, diffusion_model = load_models(args, device)
    sampler = PosteriorSampler(
        diffusion_model=diffusion_model,
        forward_model=forward_model,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps)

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
        for i, (sim_name, start_idx, _) in enumerate(dataset.samples):
            if sim_name == args.test_sim and start_idx == args.test_timestep:
                test_sample = dataset[i]
                break

        if test_sample is None:
            print(f"Warning: Could not find test sample. Using first sample.")
            test_sample = dataset[0]

        observed_boundary = test_sample['boundary_history'].unsqueeze(0).to(device)  # (1, seq_len, 4, 2)
        true_phi = test_sample['phi'].unsqueeze(0).to(device)  # (1, 1, H, W)

        print(f"Observed boundary shape: {observed_boundary.shape}")
    else:
        # Generate synthetic boundary data for testing
        print("Generating synthetic boundary data...")
        observed_boundary = torch.randn(1, args.seq_len, 4, 2, device=device) * 0.01
        true_phi = None

    print("Running posterior sampling...")
    with torch.no_grad():
        inferred_phi, guidance_losses = sampler.sample(
            observed_boundary_history=observed_boundary,
            batch_size=1,
            device=device)

    print(f"✓ Sampling complete. Final guidance loss: {guidance_losses[-1]:.4e}")

    os.makedirs(args.output_dir, exist_ok=True)

    inferred_np = inferred_phi[0, 0].cpu().numpy()
    np.save(os.path.join(args.output_dir, 'inferred_phi.npy'), inferred_np)
    print(f"✓ Saved inferred phase field: {args.output_dir}/inferred_phi.npy")
    fig, axes = plt.subplots(1, 2 if true_phi is not None else 1, figsize=(10 if true_phi is not None else 5, 5))
    if true_phi is not None:
        axes[0].imshow(true_phi[0, 0].cpu().numpy(), cmap='seismic', vmin=0, vmax=1)
        axes[0].set_title('True Phase Field', fontsize=14)
        axes[0].axis('off')
        
        axes[1].imshow(inferred_np, cmap='seismic', vmin=0, vmax=1)
        axes[1].set_title('Inferred Phase Field', fontsize=14)
        axes[1].axis('off')

        mse = np.mean((true_phi[0, 0].cpu().numpy() - inferred_np) ** 2)
        print(f"Reconstruction MSE: {mse:.6f}")
    else:
        axes.imshow(inferred_np, cmap='seismic', vmin=0, vmax=1)
        axes.set_title('Inferred Phase Field', fontsize=14)
        axes.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'inferred_phase_field.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved visualization: {args.output_dir}/inferred_phase_field.png")

    plt.figure(figsize=(8, 6))
    plt.plot(guidance_losses)
    plt.xlabel('Sampling Step')
    plt.ylabel('Guidance Loss')
    plt.title('Data-Consistency Guidance Loss')
    plt.yscale('log')
    plt.savefig(os.path.join(args.output_dir, 'guidance_loss_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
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
    parser.add_argument('--test-sim', type=str, default=None, help='Test simulation name')
    parser.add_argument('--test-timestep', type=int, default=None, help='Test timestep')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()
    infer(args)