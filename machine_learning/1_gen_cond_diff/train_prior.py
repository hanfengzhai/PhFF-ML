"""Train unconditional diffusion prior for phase field φ."""
import os, sys, argparse
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
# sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', '../../'))
sys.path.append('../')
sys.path.append('../../')
# Import from current directory (1_gen_cond_diff) - can't use standard import due to numeric prefix
import importlib.util
_current_dir = os.path.dirname(__file__)
_data_utils_spec = importlib.util.spec_from_file_location("data_utils", os.path.join(_current_dir, "data_utils.py"))
data_utils = importlib.util.module_from_spec(_data_utils_spec)
_data_utils_spec.loader.exec_module(data_utils)
PhaseFieldBoundaryDataset = data_utils.PhaseFieldBoundaryDataset

_diffusion_prior_spec = importlib.util.spec_from_file_location("diffusion_prior", os.path.join(_current_dir, "diffusion_prior.py"))
diffusion_prior = importlib.util.module_from_spec(_diffusion_prior_spec)
_diffusion_prior_spec.loader.exec_module(diffusion_prior)
DiffusionPrior = diffusion_prior.DiffusionPrior
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

def train(args):
    device = torch.device(args.device)
    print(f"Using device: {device}")
    if args.skip_train:
        final_path = os.path.join(args.output_dir, 'diffusion_prior_final.pth')
        if os.path.exists(final_path):
            print(f"⏭️  Skipping training. Model exists: {final_path}")
            # Regenerate plots from saved losses
            loss_file = os.path.join(args.output_dir, 'train_losses.npy')
            if os.path.exists(loss_file):
                train_losses = np.load(loss_file, allow_pickle=True)
                plt.figure(figsize=(7,5))
                plt.plot(train_losses, color='darkblue', lw=1.5)
                plt.xlabel('Epoch', fontsize=15)
                plt.ylabel('Loss', fontsize=15)
                plt.title('Diffusion Prior Training Loss', fontsize=15)
                plt.savefig(os.path.join(args.output_dir, 'loss_curve.png'), dpi=150, bbox_inches='tight')
                plt.close()
                print(f"✓ Regenerated loss curve")
            return
        else:
            print(f"Warning: --skip-train specified but model not found: {final_path}")
            print("Proceeding with training...")
    # Create dataset
    print("Loading dataset...")
    dataset = PhaseFieldBoundaryDataset(
        phase_dir=args.phase_dir,
        boundary_dir=args.boundary_dir,
        sim_names=args.sim_names,
        image_size=args.image_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    print(f"Dataset size: {len(dataset)}")

    # Create model
    model = DiffusionPrior(
        image_size=args.image_size,
        base_channels=args.base_channels,
        num_timesteps=args.num_timesteps,
        beta_schedule=args.beta_schedule).to(device)
    model.betas = model.betas.to(device)
    model.alphas = model.alphas.to(device)
    model.alphas_cumprod = model.alphas_cumprod.to(device)
    model.alphas_cumprod_prev = model.alphas_cumprod_prev.to(device)
    model.sqrt_alphas_cumprod = model.sqrt_alphas_cumprod.to(device)
    model.sqrt_one_minus_alphas_cumprod = model.sqrt_one_minus_alphas_cumprod.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
    os.makedirs(args.output_dir, exist_ok=True)
    train_losses = []

    print("Starting training...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            phi = batch['phi'].to(device)
            optimizer.zero_grad()
            loss = model.compute_loss(phi)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(dataloader)
        train_losses.append(avg_loss)
        scheduler.step(avg_loss)

        print(f"Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.6f}, LR: {optimizer.param_groups[0]['lr']:.2e}")
        if (epoch + 1) % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f'diffusion_prior_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'betas': model.betas.cpu()}, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
            model.eval()
            with torch.no_grad():
                samples = model.sample(batch_size=4, device=device)
                fig, axes = plt.subplots(2, 2, figsize=(8, 8))
                for i, ax in enumerate(axes.flat):
                    if i < samples.shape[0]:
                        img = samples[i, 0].cpu().numpy()
                        ax.imshow(img, cmap='seismic', vmin=0, vmax=1)
                        ax.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(args.output_dir, f'samples_epoch_{epoch+1}.png'), dpi=150, bbox_inches='tight')
                plt.close()
    # Save final model
    final_path = os.path.join(args.output_dir, 'diffusion_prior_final.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'betas': model.betas.cpu()}, final_path)
    print(f"Saved final model: {final_path}")

    # Save loss curve
    np.save(os.path.join(args.output_dir, 'train_losses.npy'), train_losses)
    plt.figure(figsize=(7,5))
    plt.plot(train_losses, color='darkblue', lw=1.5)
    plt.xlabel('Epoch', fontsize=15)
    plt.ylabel('Loss', fontsize=15)
    plt.title('Diffusion Prior Training Loss', fontsize=15)
    plt.savefig(os.path.join(args.output_dir, 'loss_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Training complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train diffusion prior')
    parser.add_argument('--phase-dir', type=str, default='../dataset_phase_images', help='Phase field directory')
    parser.add_argument('--boundary-dir', type=str, default='../dataset_boundary_conditions', help='Boundary conditions directory')
    parser.add_argument('--sim-names', nargs='+', default=['sim_001', 'sim_002', 'sim_003'], help='Simulation names')
    parser.add_argument('--output-dir', type=str, default='results_diffusion_prior', help='Output directory')
    parser.add_argument('--image-size', type=int, default=128, help='Image size')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channels')
    parser.add_argument('--num-timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--beta-schedule', type=str, default='linear', choices=['linear', 'cosine'], help='Beta schedule')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--save-every', type=int, default=10, help='Save checkpoint every N epochs')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-train', action='store_true', help='Skip training if model already exists')

    args = parser.parse_args()
    train(args)