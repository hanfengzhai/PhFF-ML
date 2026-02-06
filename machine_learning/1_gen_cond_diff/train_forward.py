"""Train forward surrogate model: φ → boundary displacement history."""
import os, sys, argparse
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
# sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), '../', '../../'))
sys.path.append('../')
sys.path.append('../../')
# Import from current directory (1_gen_cond_diff) - can't use standard import due to numeric prefix
import importlib.util
_current_dir = os.path.dirname(__file__)
_data_utils_spec = importlib.util.spec_from_file_location("data_utils", os.path.join(_current_dir, "data_utils.py"))
data_utils = importlib.util.module_from_spec(_data_utils_spec)
_data_utils_spec.loader.exec_module(data_utils)
SequentialBoundaryDataset = data_utils.SequentialBoundaryDataset

_forward_surrogate_spec = importlib.util.spec_from_file_location("forward_surrogate", os.path.join(_current_dir, "forward_surrogate.py"))
forward_surrogate = importlib.util.module_from_spec(_forward_surrogate_spec)
_forward_surrogate_spec.loader.exec_module(forward_surrogate)
ForwardSurrogate = forward_surrogate.ForwardSurrogate
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

def train(args):
    device = torch.device(args.device)
    print(f"Using device: {device}")
    if args.skip_train:
        final_path = os.path.join(args.output_dir, 'forward_model_final.pth')
        if os.path.exists(final_path):
            print(f"⏭️  Skipping training. Model exists: {final_path}")
            # Regenerate plots from saved losses
            loss_file = os.path.join(args.output_dir, 'train_losses.npy')
            if os.path.exists(loss_file):
                train_losses = np.load(loss_file, allow_pickle=True)
                plt.figure(figsize=(7,5))
                plt.plot(train_losses, color='darkblue', lw=1.5)
                plt.yscale("log"); plt.xlabel("Epoch", fontsize=15); plt.ylabel(r"Loss $\mathcal{L}$", fontsize=15); plt.tick_params(labelsize=15)
                plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'loss_curve.png'), dpi=250,); plt.close()
                print(f"✓ Regenerated loss curve")
            return
        else:
            print(f"Warning: --skip-train specified but model not found: {final_path}")
            print("Proceeding with training...")
    # Create dataset
    print("Loading dataset...")
    dataset = SequentialBoundaryDataset(
        phase_dir=args.phase_dir,
        boundary_dir=args.boundary_dir,
        sim_names=args.sim_names,
        seq_len=args.seq_len,
        image_size=args.image_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    print(f"Dataset size: {len(dataset)}")
    # Create model
    model = ForwardSurrogate(
        image_size=args.image_size,
        channels=args.channels,
        modes=args.modes,
        seq_len=args.seq_len).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)

    # Training loop
    os.makedirs(args.output_dir, exist_ok=True)
    train_losses = []

    print("Starting training...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            phi = batch['phi'].to(device)
            boundary_history = batch['boundary_history'].to(device)

            optimizer.zero_grad()
            # Forward pass
            pred_boundary = model(phi)
            # Loss
            loss = nn.MSELoss()(pred_boundary, boundary_history)
            # Backward
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(dataloader)
        train_losses.append(avg_loss)
        scheduler.step(avg_loss)
        print(f"Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.6f}, LR: {optimizer.param_groups[0]['lr']:.2e}")

        if (epoch + 1) % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f'forward_model_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss}, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
    # Save final model
    final_path = os.path.join(args.output_dir, 'forward_model_final.pth')
    torch.save(model.state_dict(), final_path)
    print(f"Saved final model: {final_path}")

    # Save loss curve
    np.save(os.path.join(args.output_dir, 'train_losses.npy'), train_losses)
    plt.figure(figsize=(7,5))
    plt.plot(train_losses, color='darkblue', lw=1.5)
    plt.yscale("log"); plt.xlabel("Epoch"); plt.ylabel(r"Loss $\mathcal{L}$")
    plt.tight_layout(); plt.savefig(os.path.join(args.output_dir, 'loss_curve.png'), dpi=250,); plt.close()
    print("Training complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train forward surrogate model')
    parser.add_argument('--phase-dir', type=str, default='../dataset_phase_images', help='Phase field directory')
    parser.add_argument('--boundary-dir', type=str, default='../dataset_boundary_conditions', help='Boundary conditions directory')
    parser.add_argument('--sim-names', nargs='+', default=['sim_001', 'sim_002', 'sim_003'], help='Simulation names')
    parser.add_argument('--output-dir', type=str, default='results_forward', help='Output directory')
    parser.add_argument('--image-size', type=int, default=128, help='Image size')
    parser.add_argument('--seq-len', type=int, default=10, help='Sequence length')
    parser.add_argument('--channels', type=int, default=32, help='Number of channels')
    parser.add_argument('--modes', type=int, default=16, help='FNO modes')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--save-every', type=int, default=10, help='Save checkpoint every N epochs')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-train', action='store_true', help='Skip training if model already exists')

    args = parser.parse_args()
    train(args)