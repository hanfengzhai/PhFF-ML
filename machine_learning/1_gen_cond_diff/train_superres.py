"""Train conditional super-resolution diffusion model."""
import os, sys, argparse
import numpy as np, torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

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

_infer_posterior_spec = importlib.util.spec_from_file_location("infer_posterior", os.path.join(_current_dir, "infer_posterior.py"))
infer_posterior = importlib.util.module_from_spec(_infer_posterior_spec)
_infer_posterior_spec.loader.exec_module(infer_posterior)
generate_sparse_measurements = infer_posterior.generate_sparse_measurements
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)


def train(args):
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    if args.skip_train:
        final_path = os.path.join(args.output_dir, 'superres_model_final.pth')
        if os.path.exists(final_path):
            print(f"⏭️  Skipping training. Model exists: {final_path}")
            loss_file = os.path.join(args.output_dir, 'train_losses.npy')
            if os.path.exists(loss_file):
                train_losses = np.load(loss_file, allow_pickle=True)
                plt.figure(figsize=(7, 5))
                plt.plot(train_losses, color='darkblue', lw=1.5)
                plt.xlabel('Epoch', fontsize=15)
                plt.ylabel('Loss', fontsize=15)
                plt.title('Super-Resolution Diffusion Training Loss', fontsize=15)
                plt.savefig(os.path.join(args.output_dir, 'loss_curve.png'), dpi=150, bbox_inches='tight')
                plt.close()
                print(f"✓ Regenerated loss curve")
            return
    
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
    model = ConditionalSuperResDiffusion(
        image_size=args.image_size,
        base_channels=args.base_channels,
        num_timesteps=args.num_timesteps,
        beta_schedule=args.beta_schedule,
        use_aux_conditioning=args.use_aux_conditioning).to(device)
    model.betas = model.betas.to(device)
    model.alphas = model.alphas.to(device)
    model.alphas_cumprod = model.alphas_cumprod.to(device)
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
            phi = batch['phi'].to(device)  # (B, 1, H, W)
            
            # Generate sparse measurements for each sample in batch
            sparse_maps = []
            aux_conds = []
            
            for i in range(phi.shape[0]):
                phi_np = phi[i, 0].cpu().numpy()  # (H, W)
                # Sample sparse measurements
                (row_indices, col_indices), sparse_values = generate_sparse_measurements(
                    phi_np, num_measurements=args.num_sparse, seed=None, method=args.sparse_method)
                
                # Mean-field upsample to create low-res field (10x10 → 128x128)
                sparse_map = mean_field_upsample_sparse_measurements(
                    sparse_values.numpy(), row_indices, col_indices, 
                    output_shape=phi_np.shape, method='bilinear')
                sparse_map = torch.FloatTensor(sparse_map).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                sparse_maps.append(sparse_map)
                
                # Optional auxiliary conditioning (e.g., porosity)
                if args.use_aux_conditioning:
                    porosity = torch.FloatTensor([phi_np.mean()])  # (1,)
                    aux_conds.append(porosity)
            
            sparse_map_batch = torch.cat(sparse_maps, dim=0).to(device)  # (B, 1, H, W)
            if args.use_aux_conditioning:
                porosity_batch = torch.cat(aux_conds, dim=0).to(device)  # (B,)
                # Broadcast porosity to (B, 1, H, W) for concatenation with spatial features
                H, W = phi.shape[2], phi.shape[3]
                aux_cond_batch = porosity_batch[:, None, None, None].expand(-1, 1, H, W)  # (B, 1, H, W)
            else:
                aux_cond_batch = None
            
            # Compute loss
            optimizer.zero_grad()
            loss = model.compute_loss(phi, sparse_map_batch, aux_cond_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        train_losses.append(avg_loss)
        scheduler.step(avg_loss)
        
        print(f"Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.6f}, LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        if (epoch + 1) % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f'superres_model_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'betas': model.betas.cpu()}, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
            
            # Generate sample
            model.eval()
            with torch.no_grad():
                # Create a dummy sparse map for sampling (10x10 grid upsampled to 128x128)
                dummy_grid_size = 10
                dummy_sparse_grid = np.random.rand(dummy_grid_size, dummy_grid_size).astype(np.float32)
                dummy_sparse_grid_t = torch.from_numpy(dummy_sparse_grid).unsqueeze(0).unsqueeze(0).float()
                from torch.nn.functional import interpolate
                dummy_sparse = interpolate(dummy_sparse_grid_t, size=(args.image_size, args.image_size), 
                                          mode='bilinear', align_corners=False).to(device)
                if args.use_aux_conditioning:
                    dummy_porosity = torch.FloatTensor([0.2]).to(device)
                else:
                    dummy_porosity = None
                
                # Use sample method for full reverse diffusion process
                generated_sample = model.sample(dummy_sparse, device=device, aux_cond=dummy_porosity)
                
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                im0 = axes[0].imshow(dummy_sparse[0, 0].cpu().numpy(), cmap='seismic', vmin=0, vmax=1)
                axes[0].set_title('Low-Res Input (Mean Field)', fontsize=15)
                axes[0].axis('off')
                cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
                cbar0.ax.tick_params(labelsize=15)
                
                im1 = axes[1].imshow(generated_sample[0, 0].cpu().numpy(), cmap='seismic', vmin=0, vmax=1)
                axes[1].set_title('Generated Output', fontsize=15)
                axes[1].axis('off')
                cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
                cbar1.ax.tick_params(labelsize=15)
                
                axes[2].axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(args.output_dir, f'samples_epoch_{epoch+1}.png'), dpi=150, bbox_inches='tight')
                plt.close()
    
    # Save final model
    final_path = os.path.join(args.output_dir, 'superres_model_final.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'betas': model.betas.cpu()}, final_path)
    print(f"Saved final model: {final_path}")
    np.save(os.path.join(args.output_dir, 'train_losses.npy'), train_losses)
    
    # Plot loss curve
    plt.figure(figsize=(7, 5))
    plt.plot(train_losses, color='darkblue', lw=1.5)
    plt.xlabel('Epoch', fontsize=15)
    plt.ylabel('Loss', fontsize=15)
    plt.title('Super-Resolution Diffusion Training Loss', fontsize=15)
    plt.savefig(os.path.join(args.output_dir, 'loss_curve.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Training complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train conditional super-resolution diffusion')
    parser.add_argument('--phase-dir', type=str, required=True)
    parser.add_argument('--boundary-dir', type=str, required=True)
    parser.add_argument('--sim-names', nargs='+', required=True)
    parser.add_argument('--output-dir', type=str, default='results_superres')
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--base-channels', type=int, default=64)
    parser.add_argument('--num-timesteps', type=int, default=1000)
    parser.add_argument('--beta-schedule', type=str, default='linear', choices=['linear', 'cosine'])
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--num-sparse', type=int, default=100)
    parser.add_argument('--sparse-method', type=str, default='grid', choices=['grid', 'voronoi', 'random'])
    parser.add_argument('--use-aux-conditioning', action='store_true', help='Use porosity as auxiliary conditioning')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-train', action='store_true', help='Skip training if model exists')
    
    args = parser.parse_args()
    train(args)

