import os, sys, argparse, numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.metrics import r2_score
from tqdm import tqdm
# Add src to path for plotting params
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

class FFTPreprocessor:
    """Apply FFT and iFFT for spectral preprocessing."""
    @staticmethod
    def forward(x):
        """
        Apply FFT to spatial dimensions.
        x: (B, C, H, W) or (C, H, W)
        Returns: (B, C, H, W) or (C, H, W) - real-valued after iFFT
        """
        # FFT in 2D spatial dimensions
        x_fft = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        # iFFT back to spatial domain (this adds spectral regularization)
        x_recon = torch.fft.irfft2(x_fft, s=x.shape[-2:], dim=(-2, -1), norm='ortho')
        return x_recon

    @staticmethod
    def get_frequency_features(x):
        """
        Extract frequency domain features (magnitudes).
        Returns both spatial and frequency features.
        """
        x_fft = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        x_mag = torch.abs(x_fft)
        # Normalize magnitude
        x_mag = x_mag / (x_mag.max() + 1e-8)
        return x_mag


class BoundaryEncoder(nn.Module):
    """Encode boundary displacement conditions as spatial features."""
    
    def __init__(self, image_size=128):
        super().__init__()
        self.image_size = image_size
        # Learnable encoding
        self.encoder = nn.Sequential(
            nn.Linear(8, 32),  # 4 boundaries x 2 components = 8 inputs
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU())

    def forward(self, boundary_disp, batch_size):
        """
        boundary_disp: (B, 4, 2) - [top, bottom, left, right] x [u_x, u_y]
        Returns: (B, 64, H, W) - spatially tiled boundary features
        """
        B = boundary_disp.shape[0]
        # Flatten boundary data
        boundary_flat = boundary_disp.reshape(B, -1)  # (B, 8)
        # Encode
        features = self.encoder(boundary_flat)  # (B, 64)
        # Tile spatially
        features_spatial = features.view(B, 64, 1, 1).expand(
            B, 64, self.image_size, self.image_size)
        return features_spatial


class PhaseFieldGRUModel(nn.Module):
    """
    CNN-GRU model for phase field evolution with FFT preprocessing.
    Memory-efficient version with aggressive spatial downsampling.
    
    Input: phi(t) [1 channel] + boundary conditions [encoded to 64 channels]
    Output: phi(t+1) [1 channel]
    """
    def __init__(self, image_size=128, C_hid=64, use_fft=True):
        super().__init__()
        self.use_fft = use_fft
        self.image_size = image_size
        self.C_hid = C_hid
        # Boundary encoder (reduced to 32 channels)
        self.boundary_encoder = BoundaryEncoder(image_size)
        # Input: 1 (phi) + 64 (boundary encoding) = 65 channels
        C_in = 65
        # Aggressive spatial encoder with multiple pooling stages
        self.encoder = nn.Sequential(
            # Stage 1: 128x128 -> 64x64
            nn.Conv2d(C_in, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Stage 2: 64x64 -> 32x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Stage 3: 32x32 -> 16x16
            nn.Conv2d(64, C_hid, kernel_size=3, padding=1),
            nn.BatchNorm2d(C_hid),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Stage 4: 16x16 -> 8x8 (very compact)
            nn.Conv2d(C_hid, C_hid, kernel_size=3, padding=1),
            nn.BatchNorm2d(C_hid),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2))
        # Compact GRU for temporal processing (8x8 spatial)
        # input_size = C_hid * 8 * 8, hidden_size = 512
        self.gru = nn.GRU(
            input_size=C_hid * 8 * 8,      # 64 * 64 = 4096
            hidden_size=512,                # Compact hidden state
            num_layers=2,
            batch_first=True,
            dropout=0.1)
        # Project GRU output back to spatial
        self.gru_to_spatial = nn.Linear(512, C_hid * 8 * 8)
        # Decoder with aggressive upsampling
        self.decoder = nn.Sequential(
            # 8x8 -> 16x16
            nn.ConvTranspose2d(C_hid, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 16x16 -> 32x32
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 32x32 -> 64x64
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 64x64 -> 128x128
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            # Final refinement at full resolution
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),  # Phase field is in [0, 1]
        )
        self.fft_preprocessor = FFTPreprocessor()

    def forward(self, phi_seq, boundary_seq, hidden=None):
        """
        phi_seq: (B, T, 1, H, W) - phase field sequence
        boundary_seq: (B, T, 4, 2) - boundary displacement sequence
        hidden: GRU hidden state (optional)
        Returns:
            output: (B, T, 1, H, W) - predicted next phase field
            hidden: final GRU hidden state
        """
        B, T, _, H, W = phi_seq.shape
        outputs = []

        for t in range(T):
            phi_t = phi_seq[:, t]  # (B, 1, H, W)
            boundary_t = boundary_seq[:, t]  # (B, 4, 2)
            # FFT preprocessing
            if self.use_fft:
                phi_t = self.fft_preprocessor.forward(phi_t)
            # Encode boundary conditions
            boundary_feat = self.boundary_encoder(boundary_t, B)  # (B, 64, H, W)

            # Concatenate phase field and boundary features
            x = torch.cat([phi_t, boundary_feat], dim=1)  # (B, 65, H, W)
            # Spatial encoding with aggressive downsampling
            x = self.encoder(x)  # (B, C_hid, 8, 8)
            # Flatten for GRU
            x_flat = x.view(B, 1, -1)  # (B, 1, C_hid*8*8) = (B, 1, 4096)
            # Temporal processing with compact GRU
            x_temporal, hidden = self.gru(x_flat, hidden)  # (B, 1, 512)
            # Project back to spatial dimensions
            x_projected = self.gru_to_spatial(x_temporal.squeeze(1))  # (B, C_hid*8*8)
            # Reshape to spatial
            x_spatial = x_projected.view(B, self.C_hid, 8, 8)  # (B, C_hid, 8, 8)
            # Decode to phase field
            phi_next = self.decoder(x_spatial)  # (B, 1, H, W)
            outputs.append(phi_next)
        output = torch.stack(outputs, dim=1)  # (B, T, 1, H, W)
        return output, hidden


class PhaseFieldDataset(Dataset):
    """Dataset for phase field evolution with boundary conditions."""
    def __init__(self, phase_dir, boundary_dir, sim_names, seq_len=10):
        self.phase_dir = phase_dir
        self.boundary_dir = boundary_dir
        self.seq_len = seq_len
        self.sequences = []
        # Build sequences from all simulations
        print(f"Loading sequences from {len(sim_names)} simulations...")
        for sim_name in tqdm(sim_names, desc='Loading sims'):
            phase_sim_dir = os.path.join(phase_dir, sim_name)
            boundary_sim_dir = os.path.join(boundary_dir, sim_name)
            if not os.path.exists(phase_sim_dir) or not os.path.exists(boundary_sim_dir):
                print(f"Warning: Missing data for {sim_name}")
                continue
            phase_files = sorted([f for f in os.listdir(phase_sim_dir) if f.endswith('.npy')])
            # Create sequences with stride
            for i in range(len(phase_files) - seq_len - 1):
                self.sequences.append({
                    'sim': sim_name,
                    'start_idx': i,
                    'files': phase_files[i:i+seq_len+1]  # seq_len inputs + 1 target
                })
        print(f"✓ Created {len(self.sequences)} sequences from {len(sim_names)} simulations")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq_info = self.sequences[idx]
        sim_name = seq_info['sim']
        files = seq_info['files']
        phase_seq = []
        boundary_seq = []
        for fname in files[:-1]:  # Input sequence
            # Load phase field
            phase_path = os.path.join(self.phase_dir, sim_name, fname)
            phase = np.load(phase_path)  # (1, H, W)
            phase_seq.append(phase)
            # Load boundary
            boundary_path = os.path.join(self.boundary_dir, sim_name, fname)
            boundary = np.load(boundary_path)  # (4, 2)
            boundary_seq.append(boundary)
        # Target: next timestep phase fields
        target_seq = []
        for fname in files[1:]:  # Target sequence (shifted by 1)
            phase_path = os.path.join(self.phase_dir, sim_name, fname)
            phase = np.load(phase_path)
            target_seq.append(phase)
        phase_seq = torch.FloatTensor(np.array(phase_seq))  # (T, 1, H, W)
        boundary_seq = torch.FloatTensor(np.array(boundary_seq))  # (T, 4, 2)
        target_seq = torch.FloatTensor(np.array(target_seq))  # (T, 1, H, W)
        return phase_seq, boundary_seq, target_seq


class PhaseFieldTrainer:
    """Trainer for phase field evolution model."""
    def __init__(self, model, train_loader, test_loader, output_dir, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.output_dir = output_dir
        self.device = device
        os.makedirs(output_dir, exist_ok=True)

        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10)
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.test_losses = []

        # Load existing losses if available
        self.load_losses()

    def load_losses(self):
        """Load training losses from NPZ if available."""
        loss_path = os.path.join(self.output_dir, 'training_losses.npz')
        if os.path.exists(loss_path):
            data = np.load(loss_path)
            self.train_losses = data['train_losses'].tolist()
            self.test_losses = data['test_losses'].tolist()
            print(f"✓ Loaded training history from {loss_path}")
            print(f"  ({len(self.train_losses)} epochs)")
        else:
            print(f"No previous training history found at {loss_path}")

    def train_epoch(self):
        self.model.train()
        epoch_loss = 0.0
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        for phase_seq, boundary_seq, target_seq in pbar:
            phase_seq = phase_seq.to(self.device)
            boundary_seq = boundary_seq.to(self.device)
            target_seq = target_seq.to(self.device)

            self.optimizer.zero_grad()
            # Forward pass with teacher forcing
            pred_seq, _ = self.model(phase_seq, boundary_seq)
            # Compute loss
            loss = self.criterion(pred_seq, target_seq)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
        return epoch_loss / len(self.train_loader)

    def validate(self):
        self.model.eval()
        val_loss = 0.0
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc='Validating', leave=False)
            for phase_seq, boundary_seq, target_seq in pbar:
                phase_seq = phase_seq.to(self.device)
                boundary_seq = boundary_seq.to(self.device)
                target_seq = target_seq.to(self.device)
                pred_seq, _ = self.model(phase_seq, boundary_seq)
                loss = self.criterion(pred_seq, target_seq)
                val_loss += loss.item()
                pbar.set_postfix({'val_loss': f'{loss.item():.6f}'})
        return val_loss / len(self.test_loader)

    def train(self, epochs=100):
        print(f"Training for {epochs} epochs...")
        print(f"Device: {self.device}")
        print("-" * 60)
        pbar_epochs = tqdm(range(epochs), desc='Epochs', unit='epoch')
        for epoch in pbar_epochs:
            train_loss = self.train_epoch()
            test_loss = self.validate()
            self.train_losses.append(train_loss)
            self.test_losses.append(test_loss)
            self.scheduler.step(test_loss)
            pbar_epochs.set_postfix({
                'train_loss': f'{train_loss:.6f}',
                'test_loss': f'{test_loss:.6f}'
            })
            # Save best model
            if test_loss == min(self.test_losses):
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, 'best_model.pth'))
        print("\n" + "-" * 60)
        print("Training complete!")
        # Save losses to NPZ for future plotting
        loss_path = os.path.join(self.output_dir, 'training_losses.npz')
        np.savez(loss_path, train_losses=self.train_losses, test_losses=self.test_losses)
        print(f"✓ Training losses saved to {loss_path}")
        # Generate plots
        self.plot_losses()

    def plot_losses(self):
        """Plot training and test losses."""
        if not self.train_losses or not self.test_losses:
            print("Skipping loss curve (no training history available)")
            return
        plt.figure(figsize=(7, 5))
        plt.plot(self.train_losses, label='Train Loss', linewidth=2, color='darkblue')
        plt.plot(self.test_losses, label='Test Loss', linewidth=2, color='darkred')
        plt.xlabel('Epoch', fontsize=15); plt.ylabel(r'Loss $\mathcal{L}$', fontsize=15)
        plt.legend(fontsize=15)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'loss_curve.png'), dpi=150)
        plt.close()
        print(f"Loss curve saved to {self.output_dir}/loss_curve.png")

    def generate_predictions(self, num_samples=3, long_seq_len=100):
        """Generate autoregressive predictions over LONG sequences for better visualization."""
        self.model.eval()

        # For visualization, we want longer sequences (100 timesteps) to show changes over time
        # We'll run the model autoregressively in chunks
        print(f"Generating predictions over {long_seq_len} timesteps...")
        # Get test sequences - use the dataset directly to access longer sequences
        test_dataset = self.test_loader.dataset
        all_preds = []
        all_targets = []
        for sample_idx in tqdm(range(min(num_samples, len(test_dataset))), desc='Samples'):
            # Get one sequence from test set
            phase_seq, boundary_seq, target_seq = test_dataset[sample_idx]
            seq_len = phase_seq.shape[0]  # Original sequence length (e.g., 10)
            # For longer visualization, we need to run autoregressively
            # Load MORE timesteps from the same simulation
            seq_info = test_dataset.dataset.sequences[test_dataset.indices[sample_idx]]
            sim_name = seq_info['sim']
            start_idx = seq_info['start_idx']
            # Load up to long_seq_len timesteps
            phase_dir = test_dataset.dataset.phase_dir
            boundary_dir = test_dataset.dataset.boundary_dir
            phase_sim_dir = os.path.join(phase_dir, sim_name)
            boundary_sim_dir = os.path.join(boundary_dir, sim_name)
            all_files = sorted([f for f in os.listdir(phase_sim_dir) if f.endswith('.npy')])

            # Load long sequence
            max_files = min(start_idx + long_seq_len + 1, len(all_files))
            long_phase = []
            long_boundary = []
            for i in range(start_idx, max_files):
                phase = np.load(os.path.join(phase_sim_dir, all_files[i]))
                boundary = np.load(os.path.join(boundary_sim_dir, all_files[i]))
                long_phase.append(phase)
                long_boundary.append(boundary)
            long_phase = np.array(long_phase)  # (T, 1, H, W)
            long_boundary = np.array(long_boundary)  # (T, 4, 2)
            # Run autoregressive prediction
            pred_sequence = []
            with torch.no_grad():
                for t in range(len(long_phase) - seq_len):
                    # Use last seq_len steps to predict next
                    phase_input = torch.FloatTensor(long_phase[t:t+seq_len]).unsqueeze(0).to(self.device)
                    boundary_input = torch.FloatTensor(long_boundary[t:t+seq_len]).unsqueeze(0).to(self.device)
                    pred, _ = self.model(phase_input, boundary_input)
                    # Take the last prediction (t+seq_len)
                    pred_sequence.append(pred[0, -1].cpu().numpy())
            # Collect results (skip first seq_len as they're inputs)
            all_preds.append(np.array(pred_sequence))
            all_targets.append(long_phase[seq_len:])
        pred_seq = np.array(all_preds)  # (num_samples, T, 1, H, W)
        target_seq = np.array(all_targets)
        # Plot comparisons
        self._plot_sequences(pred_seq, target_seq, num_samples)
        self._plot_parity(pred_seq, target_seq)

    def _plot_sequences(self, pred_seq, target_seq, num_samples):
        """Plot phase field evolution sequences with CLEAR GT vs Pred distinction."""
        B, T, _, H, W = pred_seq.shape
        # Plot timesteps with MUCH larger spacing to show evolution clearly
        if T >= 100:
            # Very long sequence: show 0, 50, 100
            timesteps = [0, min(50, T-1), min(100, T-1)]
        elif T >= 50:
            # Long sequence: show 0, 25, 50
            timesteps = [0, min(25, T-1), min(50, T-1)]
        elif T >= 20:
            # Medium sequence: show every ~10 steps
            timesteps = [0, min(10, T-1), min(20, T-1)]
        else:
            # Short sequence: spread evenly
            timesteps = [0, max(1, T//2), T-1]
        print(f"Visualizing timesteps: {timesteps} (out of {T} total)")
        fig, axes = plt.subplots(num_samples*2, len(timesteps), figsize=(6, 3*num_samples))
        for i in range(num_samples):
            for j, t in enumerate(timesteps):
                ax_gt = axes[i*2, j] if num_samples > 1 else axes[0, j]
                im_gt = ax_gt.imshow(target_seq[i, t, 0], cmap='seismic', vmin=0, vmax=1)
                ax_gt.axis('off')
                from matplotlib.patches import Rectangle
                rect_gt = Rectangle((0, 0), 1, 1, transform=ax_gt.transAxes, alpha=0.15, zorder=-1)
                ax_gt.add_patch(rect_gt)
                ax_gt.text(0.5, 1.25, 'Phase-field FEM', transform=ax_gt.transAxes, ha='center', va='top',
                           bbox=dict(boxstyle='round,pad=0.25', facecolor='white', 
                                    edgecolor='black', linewidth=2, alpha=0.9))
                if j == 0: ax_gt.set_ylabel(f'Sample {i+1}', fontsize=15)
                if i == 0: ax_gt.set_title(fr'$t={t}$', fontsize=15, pad=25)
                cbar_gt = plt.colorbar(im_gt, ax=ax_gt, fraction=0.046)
                cbar_gt.ax.tick_params(labelsize=15)
                ax_pred = axes[i*2+1, j] if num_samples > 1 else axes[1, j]
                im_pred = ax_pred.imshow(pred_seq[i, t, 0], cmap='seismic', vmin=0, vmax=1)
                ax_pred.axis('off')
                # Add colored background patch for Pred
                rect_pred = Rectangle((0, 0), 1, 1, transform=ax_pred.transAxes, alpha=0.15, zorder=-1)
                ax_pred.add_patch(rect_pred)
                # Large clear text overlay
                ax_pred.text(0.5, 1.25, 'CNN-GRU', transform=ax_pred.transAxes, ha='center', va='top',
                            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                                     edgecolor='black', linewidth=2, alpha=0.9), fontsize=15)
                cbar_pred = plt.colorbar(im_pred, ax=ax_pred, fraction=0.046)
                cbar_pred.ax.tick_params(labelsize=15)
        plt.suptitle(r'Phase Field Evolution: $\phi(t)$ Comparison', fontsize=15, y=0.99)
        plt.subplots_adjust(top=0.98, hspace=0.3)
        plt.tight_layout()#rect=[0, 0, 1, 0.99])
        plt.savefig(os.path.join(self.output_dir, 'sequence_comparison.png'), dpi=250, bbox_inches='tight')
        plt.close()
        print(f"Sequence comparison saved to {self.output_dir}/sequence_comparison.png")

    def _plot_parity(self, pred_seq, target_seq):
        """Plot parity plot for all predictions."""
        pred_flat = pred_seq.flatten()
        target_flat = target_seq.flatten()
        r2 = r2_score(target_flat, pred_flat)

        plt.figure(figsize=(5.5, 5.5))
        # Use logarithmic normalization for depth perception
        plt.hexbin(target_flat, pred_flat, gridsize=50, cmap='seismic', 
                   mincnt=1, norm=LogNorm())
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Baseline')
        plt.xlabel(r"Ground Truth $\phi$", fontsize=15)
        plt.ylabel(r'Predicted $\phi$', fontsize=15)
        plt.title(fr'Phase Field Parity Plot ($R^2={r2:.3f}$)', fontsize=15)
        cbar = plt.colorbar(label='Count', shrink=0.5)
        cbar.set_label('Count', fontsize=15)
        cbar.ax.tick_params(labelsize=15)
        plt.legend(fontsize=15)
        plt.tick_params(labelsize=15)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.gca().set_aspect('equal')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'parity_plot.png'), dpi=150)
        plt.close()
        print(f"Parity plot saved (R² = {r2:.4f}) to {self.output_dir}/parity_plot.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train phase field evolution model')
    parser.add_argument('--phase-dir', type=str, default='dataset_phase_images',
                        help='Directory with phase field images')
    parser.add_argument('--boundary-dir', type=str, default='dataset_boundary_conditions',
                        help='Directory with boundary conditions')
    parser.add_argument('--sims', nargs='+', default=None,
                        help='All simulation names to use (if --train-sims and --test-sims not provided, will random split)')
    parser.add_argument('--train-sims', nargs='+', default=None,
                        help='Training simulation names (if provided with --test-sims, uses specific split)')
    parser.add_argument('--test-sims', nargs='+', default=None,
                        help='Test simulation names (if provided with --train-sims, uses specific split)')
    parser.add_argument('--seq-len', type=int, default=10,
                        help='Sequence length for GRU (5-15 recommended)')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output-dir', type=str, default='results_phase_evolution')
    parser.add_argument('--no-fft', action='store_true',
                        help='Disable FFT preprocessing')
    parser.add_argument('--skip-train', action='store_true',
                        help='Skip training and only evaluate pretrained model')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    # Determine train/test split method
    if args.train_sims is not None and args.test_sims is not None:
        # Use specific train/test split
        train_sims = args.train_sims
        test_sims = args.test_sims
        use_specific_split = True
    elif args.sims is not None:
        # Use all sims and random split
        all_sims = args.sims
        use_specific_split = False
    else:
        print("ERROR: Must provide either --sims or both --train-sims and --test-sims")
        sys.exit(1)
    
    print("="*60)
    print("Phase Field Evolution Training")
    print("="*60)
    print(f"Phase images: {args.phase_dir}")
    print(f"Boundary conditions: {args.boundary_dir}")
    if use_specific_split:
        print(f"Train simulations: {train_sims}")
        print(f"Test simulations: {test_sims}")
    else:
        print(f"All simulations: {all_sims}")
        print("(Will use random 80/20 split)")
    print(f"Sequence length: {args.seq_len}")
    print(f"FFT preprocessing: {not args.no_fft}")
    print(f"Device: {args.device}")
    print("="*60)
    
    # Create datasets
    if use_specific_split:
        # Create separate train and test datasets
        train_dataset = PhaseFieldDataset(args.phase_dir, args.boundary_dir, train_sims, seq_len=args.seq_len)
        test_dataset = PhaseFieldDataset(args.phase_dir, args.boundary_dir, test_sims, seq_len=args.seq_len)
        print(f"Train sequences: {len(train_dataset)}, Test sequences: {len(test_dataset)}")
    else:
        # Create single dataset and random split
        dataset = PhaseFieldDataset(args.phase_dir, args.boundary_dir, all_sims, seq_len=args.seq_len)
        train_size = int(0.8 * len(dataset))
        test_size = len(dataset) - train_size
        train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
        print(f"Train sequences: {train_size}, Test sequences: {test_size}")
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    # Create model (C_hid=64 for memory efficiency)
    model = PhaseFieldGRUModel(image_size=128, C_hid=64, use_fft=not args.no_fft)
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    print("="*60)
    # Check if we should skip training
    model_path = os.path.join(args.output_dir, 'best_model.pth')
    if args.skip_train:
        if not os.path.exists(model_path):
            print(f"ERROR: --skip-train specified but model not found at {model_path}")
            print(f"Please train the model first or check the output directory.")
            sys.exit(1)
        print("")
        print("="*60)
        print("EVALUATION MODE (--skip-train)")
        print("="*60)
        print(f"Loading pretrained model from: {model_path}")
        # Load model
        model.load_state_dict(torch.load(model_path, map_location=args.device))
        model = model.to(args.device)
        print("✓ Model loaded successfully!")
        print("")
        # Create trainer (for evaluation methods)
        trainer = PhaseFieldTrainer(model, train_loader, test_loader, args.output_dir, device=args.device)
        # Skip training, just run evaluation
        print("Generating evaluation plots...")
        trainer.plot_losses()  # Plot existing losses if available
        print("="*60)
        print("Evaluation complete!")
        print(f"Results saved to: {args.output_dir}/")
        print("="*60)
        print("\nNOTE: To run detailed simulations, use: evaluate_model.py")
    else:
        # Normal training mode
        trainer = PhaseFieldTrainer(model, train_loader, test_loader, args.output_dir, device=args.device)
        trainer.train(epochs=args.epochs)