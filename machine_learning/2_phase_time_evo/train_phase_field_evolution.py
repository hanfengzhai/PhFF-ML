import os, sys, argparse, numpy as np
import torch, torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

# Add src to path for plotting params
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
try:
    from src.data_processing import plotting_params
    plt.rcParams.update(plotting_params)
except ImportError:
    pass

# Import ConvGRU model
from phasefield_convgru import PhaseFieldConvGRUModel


# ============================================================================
# Front-weighted loss helper functions
# ============================================================================

def interface_weight(phi, alpha=10.0, mode="phi_band"):
    """
    Compute interface weights for phase field.
    phi: tensor [..., H, W] in [0,1]
    returns weights same shape
    mode:
      - "phi_band": weight peaks at phi=0.5 via phi*(1-phi)
      - "grad": weight peaks at large |∇phi| using finite differences
    """
    if mode == "phi_band":
        # peak at 0.5, ~0 at 0 or 1
        w = 1.0 + alpha * (phi * (1.0 - phi)) * 4.0   # scale so max ~ 1+alpha
        return w
    
    elif mode == "grad":
        # approximate |∇phi| via finite differences
        # phi shape: [..., H, W]
        dx = phi[..., :, 1:] - phi[..., :, :-1]
        dy = phi[..., 1:, :] - phi[..., :-1, :]
        # pad back to H,W
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        g = torch.sqrt(dx*dx + dy*dy + 1e-12)
        g_mean = g.mean(dim=(-2, -1), keepdim=True) + 1e-12
        w = 1.0 + alpha * g / g_mean
        return w
    
    else:
        raise ValueError(f"Unknown mode {mode}")


def weighted_mse(pred, target, w):
    """Compute weighted MSE loss."""
    return (w * (pred - target)**2).mean()


def region_mse(pred, target, lo, hi):
    """Compute MSE for region where target is between lo and hi."""
    m = (target >= lo) & (target <= hi)
    if m.any():
        return ((pred[m] - target[m])**2).mean()
    return torch.tensor(0.0, device=pred.device)


def region_mse_threshold(pred, target, cond):
    """Compute MSE for region satisfying condition."""
    m = cond
    if m.any():
        return ((pred[m] - target[m])**2).mean()
    return torch.tensor(0.0, device=pred.device)


class PhaseFieldDataset(Dataset):
    """Dataset for phase field evolution with boundary conditions.
    Returns next-step target (not shifted sequence)."""
    def __init__(self, phase_dir, boundary_dir, sim_names, seq_len=10, max_timesteps=200):
        self.phase_dir = phase_dir
        self.boundary_dir = boundary_dir
        self.seq_len = seq_len
        self.max_timesteps = max_timesteps
        self.sequences = []
        
        # Build sequences from all simulations
        print(f"Loading sequences from {len(sim_names)} simulations (max {max_timesteps} timesteps each)...")
        valid_sims = []
        skipped_sims = []
        
        for sim_name in tqdm(sim_names, desc='Loading sims'):
            phase_sim_dir = os.path.join(phase_dir, sim_name)
            boundary_sim_dir = os.path.join(boundary_dir, sim_name)
            if not os.path.exists(phase_sim_dir) or not os.path.exists(boundary_sim_dir):
                skipped_sims.append((sim_name, "missing directories"))
                continue
            
            phase_files = sorted([f for f in os.listdir(phase_sim_dir) if f.endswith('.npy')])
            boundary_files = sorted([f for f in os.listdir(boundary_sim_dir) if f.endswith('.npy')])
            
            # Limit to first max_timesteps
            phase_files = phase_files[:max_timesteps]
            boundary_files = boundary_files[:max_timesteps]
            
            if len(phase_files) != len(boundary_files):
                skipped_sims.append((sim_name, f"mismatched file counts"))
                continue
            
            if len(phase_files) > seq_len:
                valid_sims.append(sim_name)
                for i in range(len(phase_files) - seq_len):
                    self.sequences.append({
                        'sim': sim_name,
                        'start_idx': i,
                        'files': phase_files[i:i+seq_len+1]  # seq_len inputs + 1 target
                    })
            else:
                skipped_sims.append((sim_name, f"insufficient files ({len(phase_files)} <= {seq_len})"))
        
        print(f"✓ Created {len(self.sequences)} sequences from {len(valid_sims)} valid simulations")
        if skipped_sims:
            print(f"⚠ Skipped {len(skipped_sims)} simulations:")
            for sim_name, reason in skipped_sims[:10]:
                print(f"   - {sim_name}: {reason}")
            if len(skipped_sims) > 10:
                print(f"   ... and {len(skipped_sims) - 10} more")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq_info = self.sequences[idx]
        sim_name = seq_info['sim']
        files = seq_info['files']
        
        # Load input sequence
        phase_seq = []
        boundary_seq = []
        for fname in files[:-1]:  # Input sequence (seq_len files)
            phase_path = os.path.join(self.phase_dir, sim_name, fname)
            phase = np.load(phase_path)
            if phase.ndim == 3:
                phase = phase[0]  # (H, W)
            phase_seq.append(phase)
            
            boundary_path = os.path.join(self.boundary_dir, sim_name, fname)
            boundary = np.load(boundary_path)
            boundary_seq.append(boundary)
        
        # Load target: next step only
        target_fname = files[-1]
        target_path = os.path.join(self.phase_dir, sim_name, target_fname)
        target_phi = np.load(target_path)
        if target_phi.ndim == 3:
            target_phi = target_phi[0]  # (H, W)
        
        # Convert to tensors
        phase_seq = torch.FloatTensor(np.array(phase_seq))  # (T, H, W)
        phase_seq = phase_seq.unsqueeze(1)  # (T, 1, H, W)
        boundary_seq = torch.FloatTensor(np.array(boundary_seq))  # (T, 4, 2)
        target_phi = torch.FloatTensor(target_phi).unsqueeze(0)  # (1, H, W)
        
        return phase_seq, boundary_seq, target_phi


class PhaseFieldPTHDataset(Dataset):
    """Dataset for phase field evolution loaded from PTH files.
    Each PTH file contains (100, H, W) tensor with 100 time steps.
    Uses constant boundary conditions (displacement-controlled loading)."""
    def __init__(self, data_root, config_names, seq_len=10, image_size=256):
        self.data_root = data_root
        self.config_names = config_names
        self.seq_len = seq_len
        self.image_size = image_size
        self.sequences = []
        self.phase_data_cache = {}
        
        print(f"Loading sequences from {len(config_names)} PTH files...")
        valid_configs = []
        skipped_configs = []
        
        for config_name in tqdm(config_names, desc='Loading configs'):
            pth_path = os.path.join(data_root, config_name, 'phase_evolution.pth')
            if not os.path.exists(pth_path):
                skipped_configs.append((config_name, "PTH file not found"))
                continue
            
            try:
                phase_data = torch.load(pth_path, map_location='cpu')
                if isinstance(phase_data, torch.Tensor):
                    if phase_data.ndim != 3:
                        skipped_configs.append((config_name, f"expected 3D tensor, got {phase_data.ndim}D"))
                        continue
                    time_steps, height, width = phase_data.shape
                    if time_steps < seq_len + 1:
                        skipped_configs.append((config_name, f"insufficient timesteps ({time_steps} < {seq_len + 1})"))
                        continue
                    
                    
                    valid_configs.append(config_name)
                    for i in range(time_steps - seq_len):
                        self.sequences.append({
                            'config': config_name,
                            'start_idx': i,
                            'pth_path': pth_path
                        })
                else:
                    skipped_configs.append((config_name, "PTH file is not a tensor"))
            except Exception as e:
                skipped_configs.append((config_name, f"error loading PTH: {e}"))
        
        print(f"✓ Created {len(self.sequences)} sequences from {len(valid_configs)} valid configurations")
        if skipped_configs:
            print(f"⚠ Skipped {len(skipped_configs)} configurations:")
            for config_name, reason in skipped_configs[:10]:
                print(f"   - {config_name}: {reason}")
            if len(skipped_configs) > 10:
                print(f"   ... and {len(skipped_configs) - 10} more")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq_info = self.sequences[idx]
        config_name = seq_info['config']
        start_idx = seq_info['start_idx']
        pth_path = seq_info['pth_path']
        
        if config_name not in self.phase_data_cache:
            phase_data = torch.load(pth_path, map_location='cpu')
            if isinstance(phase_data, torch.Tensor) and phase_data.ndim == 3:
                _, height, width = phase_data.shape
                if height != self.image_size or width != self.image_size:
                    phase_data = F.interpolate(phase_data.unsqueeze(1), size=(self.image_size, self.image_size), mode='bilinear', align_corners=False).squeeze(1)
            self.phase_data_cache[config_name] = phase_data
        else:
            phase_data = self.phase_data_cache[config_name]
        
        phase_seq = phase_data[start_idx:start_idx+self.seq_len]  # (seq_len, H, W)
        target_phi = phase_data[start_idx+self.seq_len]  # (H, W)
        
        phase_seq = phase_seq.unsqueeze(1).float()  # (seq_len, 1, H, W)
        target_phi = target_phi.unsqueeze(0).float()  # (1, H, W)
        
        boundary_seq = torch.zeros(self.seq_len, 4, 2).float()
        displacement_ratio = 0.005
        for t in range(self.seq_len):
            time_step = start_idx + t
            displacement = displacement_ratio * time_step / 100.0
            boundary_seq[t, 0, 1] = displacement
            boundary_seq[t, 1, 1] = -displacement
        
        return phase_seq, boundary_seq, target_phi


class PhaseFieldTrainer:
    """Trainer for phase field evolution model with front-weighted loss and K-step rollout."""
    def __init__(self, model, train_loader, test_loader, output_dir, device='cuda', log_every=10,
                 alpha_front=10.0, front_mode='phi_band', rollout_K=3, teacher_forcing_prob=0.0):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.output_dir = output_dir
        self.device = device
        self.log_every = log_every
        self.alpha_front = alpha_front
        self.front_mode = front_mode
        self.rollout_K = rollout_K
        self.teacher_forcing_prob = teacher_forcing_prob
        os.makedirs(output_dir, exist_ok=True)

        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10)
        
        self.train_losses = []
        self.test_losses = []
        self.train_metrics = []  # Store diagnostic metrics

        # Load existing losses if available
        self.load_losses()

    def load_losses(self):
        """Load training history from NPZ if available."""
        loss_path = os.path.join(self.output_dir, 'training_losses.npz')
        if os.path.exists(loss_path):
            data = np.load(loss_path)
            self.train_losses = data['train_losses'].tolist() if 'train_losses' in data else []
            self.test_losses = data['test_losses'].tolist() if 'test_losses' in data else []
            print(f"✓ Loaded training history from {loss_path}")
            if self.train_losses:
                print(f"  ({len(self.train_losses)} epochs)")
        else:
            print(f"No previous training history found at {loss_path}")

    def train_epoch(self):
        self.model.train()
        epoch_loss = 0.0
        num_batches = 0
        epoch_metrics = {
            'mse_front': 0.0, 'mse_broken': 0.0, 'mse_intact': 0.0, 'fp_rate': 0.0
        }
        
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        for phase_seq, boundary_seq, target_phi in pbar:
            phase_seq = phase_seq.to(self.device)  # (B, T, 1, H, W)
            boundary_seq = boundary_seq.to(self.device)  # (B, T, 4, 2)
            target_phi = target_phi.to(self.device)  # (B, 1, H, W)

            self.optimizer.zero_grad()
            
            # K-step rollout training
            phi_hist = phase_seq.clone()  # (B, T, 1, H, W)
            total_loss = 0.0
            
            # For rollout, we need K target frames - use target_phi as first target
            # In practice, dataset should provide K targets, but for now use single target
            # and replicate for K steps (or use autoregressive targets)
            target_seq = target_phi.unsqueeze(1).expand(-1, self.rollout_K, -1, -1, -1)  # (B, K, 1, H, W)
            
            # Extend boundary_seq if needed (replicate last boundary for K steps)
            boundary_last = boundary_seq[:, -1:]  # (B, 1, 4, 2)
            boundary_rollout = boundary_last.expand(-1, self.rollout_K, -1, -1)  # (B, K, 4, 2)
            
            for k in range(self.rollout_K):
                # Get current boundary condition
                boundary_k = boundary_rollout[:, k]  # (B, 4, 2)
                boundary_k_seq = boundary_k.unsqueeze(1).expand(-1, phi_hist.shape[1], -1, -1)  # (B, T, 4, 2)
                
                # Forward pass: predict next phi
                pred_next, _ = self.model(phi_hist, boundary_k_seq)  # (B, 1, H, W)
                
                # Target for this step (use target_phi for all steps, or could use sequence)
                target_k = target_seq[:, k]  # (B, 1, H, W)
                
                # Compute front-weighted loss
                pred_squeezed = pred_next.squeeze(1)  # (B, H, W)
                target_squeezed = target_k.squeeze(1)  # (B, H, W)
                w = interface_weight(target_squeezed, alpha=self.alpha_front, mode=self.front_mode)
                step_loss = weighted_mse(pred_squeezed, target_squeezed, w)
                total_loss = total_loss + step_loss
                
                # Scheduled sampling (optional teacher forcing)
                if self.teacher_forcing_prob > 0:
                    use_teacher = (torch.rand(1, device=self.device).item() < self.teacher_forcing_prob)
                else:
                    use_teacher = False
                
                next_in = target_k if use_teacher else pred_next.detach()
                
                # Update history: keep last T frames
                phi_hist = torch.cat([phi_hist[:, 1:], next_in.unsqueeze(1)], dim=1)
            
            loss = total_loss / self.rollout_K
            
            # Compute diagnostic metrics on final prediction
            pred_final = pred_next.squeeze(1)  # (B, H, W)
            target_final = target_seq[:, -1].squeeze(1)  # (B, H, W)
            
            mse_front = region_mse(pred_final, target_final, 0.4, 0.6)
            mse_broken = region_mse_threshold(pred_final, target_final, target_final > 0.9)
            mse_intact = region_mse_threshold(pred_final, target_final, target_final < 0.1)
            fp_rate = ((pred_final > 0.5) & (target_final < 0.1)).float().mean()
            
            epoch_metrics['mse_front'] += mse_front.item()
            epoch_metrics['mse_broken'] += mse_broken.item()
            epoch_metrics['mse_intact'] += mse_intact.item()
            epoch_metrics['fp_rate'] += fp_rate.item()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
        
        # Average metrics
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        return epoch_loss / num_batches, epoch_metrics

    def validate(self):
        self.model.eval()
        val_loss = 0.0
        num_batches = 0
        val_metrics = {
            'mse_front': 0.0, 'mse_broken': 0.0, 'mse_intact': 0.0, 'fp_rate': 0.0
        }
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc='Validating', leave=False)
            for phase_seq, boundary_seq, target_phi in pbar:
                phase_seq = phase_seq.to(self.device)
                boundary_seq = boundary_seq.to(self.device)
                target_phi = target_phi.to(self.device)
                
                # Single-step prediction for validation
                pred_phi, _ = self.model(phase_seq, boundary_seq)  # (B, 1, H, W)
                
                # Front-weighted loss
                pred_squeezed = pred_phi.squeeze(1)  # (B, H, W)
                target_squeezed = target_phi.squeeze(1)  # (B, H, W)
                w = interface_weight(target_squeezed, alpha=self.alpha_front, mode=self.front_mode)
                loss = weighted_mse(pred_squeezed, target_squeezed, w)
                
                # Diagnostic metrics
                mse_front = region_mse(pred_squeezed, target_squeezed, 0.4, 0.6)
                mse_broken = region_mse_threshold(pred_squeezed, target_squeezed, target_squeezed > 0.9)
                mse_intact = region_mse_threshold(pred_squeezed, target_squeezed, target_squeezed < 0.1)
                fp_rate = ((pred_squeezed > 0.5) & (target_squeezed < 0.1)).float().mean()
                
                val_metrics['mse_front'] += mse_front.item()
                val_metrics['mse_broken'] += mse_broken.item()
                val_metrics['mse_intact'] += mse_intact.item()
                val_metrics['fp_rate'] += fp_rate.item()
                
                val_loss += loss.item()
                num_batches += 1
                pbar.set_postfix({'val_loss': f'{loss.item():.6f}'})
        
        # Average metrics
        for key in val_metrics:
            val_metrics[key] /= num_batches
        
        return val_loss / num_batches, val_metrics

    def train(self, epochs=100):
        print(f"Training for {epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Rollout K: {self.rollout_K}, Front mode: {self.front_mode}, Alpha: {self.alpha_front}")
        print("-" * 60)
        best_test_loss = float('inf')
        pbar_epochs = tqdm(range(epochs), desc='Epochs', unit='epoch')
        
        for epoch in pbar_epochs:
            train_loss, train_metrics = self.train_epoch()
            test_loss, test_metrics = self.validate()
            
            self.train_losses.append(train_loss)
            self.test_losses.append(test_loss)
            self.train_metrics.append(train_metrics)
            
            self.scheduler.step(test_loss)
            
            # Log metrics
            if (epoch + 1) % self.log_every == 0 or epoch == 0:
                print(f"\nEpoch {epoch+1}/{epochs}:")
                print(f"  Train Loss: {train_loss:.6f}, Test Loss: {test_loss:.6f}")
                print(f"  Train Metrics - Front MSE: {train_metrics['mse_front']:.6f}, "
                      f"Broken: {train_metrics['mse_broken']:.6f}, "
                      f"Intact: {train_metrics['mse_intact']:.6f}, "
                      f"FP Rate: {train_metrics['fp_rate']:.4f}")
                print(f"  Test Metrics - Front MSE: {test_metrics['mse_front']:.6f}, "
                      f"Broken: {test_metrics['mse_broken']:.6f}, "
                      f"Intact: {test_metrics['mse_intact']:.6f}, "
                      f"FP Rate: {test_metrics['fp_rate']:.4f}")
            
            pbar_epochs.set_postfix({
                'train_loss': f'{train_loss:.6f}',
                'test_loss': f'{test_loss:.6f}'
            })
            
            # Save best model
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, 'best_model.pth'))
        
        # Save last model
        torch.save(self.model.state_dict(), 
                  os.path.join(self.output_dir, 'last_model.pth'))
        
        print("\n" + "-" * 60)
        print("Training complete!")
        
        # Save losses
        loss_path = os.path.join(self.output_dir, 'training_losses.npz')
        np.savez(loss_path, 
                train_losses=self.train_losses, 
                test_losses=self.test_losses)
        print(f"✓ Training history saved to {loss_path}")
        
        # Save metrics as JSON
        metrics = {
            'final_train_loss': float(self.train_losses[-1]),
            'final_test_loss': float(self.test_losses[-1]),
            'best_test_loss': float(best_test_loss)
        }
        json_path = os.path.join(self.output_dir, 'metrics.json')
        with open(json_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"✓ Metrics saved to {json_path}")
        
        # Generate plots
        self.plot_losses()
        self.plot_parity()

    def plot_losses(self):
        """Plot training losses."""
        if not self.train_losses:
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss', linewidth=2)
        plt.plot(self.test_losses, label='Test Loss', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Front-Weighted MSE Loss')
        plt.title(f'Training Loss (Front-weighted, {self.front_mode}, α={self.alpha_front})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'loss_curve.png'), dpi=150)
        plt.close()
        print(f"Loss curve saved to {self.output_dir}/loss_curve.png")

    def plot_parity(self, max_samples=50):
        """Generate parity plot from test set predictions."""
        print("Generating parity plot from test set...")
        self.model.eval()
        
        all_preds = []
        all_targets = []
        sample_count = 0
        
        with torch.no_grad():
            for phase_seq, boundary_seq, target_phi in tqdm(self.test_loader, desc='Collecting predictions', leave=False):
                if sample_count >= max_samples:
                    break
                
                phase_seq = phase_seq.to(self.device)
                boundary_seq = boundary_seq.to(self.device)
                target_phi = target_phi.to(self.device)
                
                pred_phi, _ = self.model(phase_seq, boundary_seq)  # Already in [0,1] range
                
                all_preds.append(pred_phi.cpu().numpy())
                all_targets.append(target_phi.cpu().numpy())
                sample_count += phase_seq.shape[0]
        
        if not all_preds:
            print("No predictions collected for parity plot")
            return
        
        pred_flat = np.concatenate(all_preds).flatten()
        target_flat = np.concatenate(all_targets).flatten()
        
        # Compute metrics
        ss_res = np.sum((target_flat - pred_flat) ** 2)
        ss_tot = np.sum((target_flat - np.mean(target_flat)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-10))
        mse = np.mean((pred_flat - target_flat) ** 2)
        
        # Only consider phi > 0.5 for masked metrics
        mask = target_flat > self.phase_threshold
        if mask.sum() > 0:
            masked_mse = np.mean((pred_flat[mask] - target_flat[mask]) ** 2)
            masked_ss_res = np.sum((target_flat[mask] - pred_flat[mask]) ** 2)
            masked_ss_tot = np.sum((target_flat[mask] - np.mean(target_flat[mask])) ** 2)
            masked_r2 = 1 - (masked_ss_res / (masked_ss_tot + 1e-10))
        else:
            masked_mse = 0.0
            masked_r2 = 0.0
        
        from matplotlib.colors import LogNorm
        
        plt.figure(figsize=(8, 8))
        plt.hexbin(target_flat, pred_flat, gridsize=100, cmap='viridis', mincnt=1, norm=LogNorm())
        plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
        plt.axhline(y=0.5, color='gray', linestyle=':', alpha=0.7, label='Threshold (0.5)')
        plt.axvline(x=0.5, color='gray', linestyle=':', alpha=0.7)
        plt.xlabel(r'Ground Truth $\phi$', fontsize=14)
        plt.ylabel(r'Predicted $\phi$', fontsize=14)
        plt.title(f'Parity Plot (Test Set)\n$R^2$={r2:.4f}, MSE={mse:.2e}\nMasked (phi>0.5): $R^2$={masked_r2:.4f}, MSE={masked_mse:.2e}', fontsize=12)
        plt.colorbar(label='Count')
        plt.legend(loc='lower right', fontsize=11)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.gca().set_aspect('equal')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'parity_plot.png'), dpi=200)
        plt.close()
        
        print(f"Parity plot saved to {self.output_dir}/parity_plot.png")
        print(f"  Overall: R²={r2:.4f}, MSE={mse:.2e}")
        print(f"  Masked (phi>0.5): R²={masked_r2:.4f}, MSE={masked_mse:.2e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train phase field evolution model')
    parser.add_argument('--phase-dir', type=str, default='dataset_phase_images',
                        help='Directory with phase field images')
    parser.add_argument('--boundary-dir', type=str, default='dataset_boundary_conditions',
                        help='Directory with boundary conditions')
    parser.add_argument('--pth-data-root', type=str, default=None,
                        help='Root directory containing PTH files (e.g., ResultsDir_random_cracks). If set, uses PTH dataset mode.')
    parser.add_argument('--sims', nargs='+', default=None,
                        help='All simulation names')
    parser.add_argument('--train-sims', nargs='+', default=None,
                        help='Training simulation names')
    parser.add_argument('--test-sims', nargs='+', default=None,
                        help='Test simulation names')
    parser.add_argument('--seq-len', type=int, default=10,
                        help='Sequence length')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output-dir', type=str, default='results_phase_evolution')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--C-hid', type=int, default=64)
    parser.add_argument('--boundary-ch', type=int, default=64)
    parser.add_argument('--n-down', type=int, default=3)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--max-timesteps', type=int, default=200)
    parser.add_argument('--use-fft', action='store_true', help='Enable FFT preprocessing')
    parser.add_argument('--alpha-front', type=float, default=10.0,
                        help='Weighting factor for interface region (default: 10.0)')
    parser.add_argument('--front-mode', type=str, default='phi_band', choices=['phi_band', 'grad'],
                        help='Interface weighting mode: phi_band (phi*(1-phi)) or grad (gradient-based)')
    parser.add_argument('--rollout-K', type=int, default=3,
                        help='Number of rollout steps during training (default: 3)')
    parser.add_argument('--teacher-forcing-prob', type=float, default=0.0,
                        help='Probability of using teacher forcing during rollout (default: 0.0)')
    
    args = parser.parse_args()
    
    # Determine train/test split
    use_pth_mode = args.pth_data_root is not None
    
    if use_pth_mode:
        import glob
        config_pattern = os.path.join(args.pth_data_root, 'config_*')
        all_configs = sorted([os.path.basename(d) for d in glob.glob(config_pattern) if os.path.isdir(d)])
        if not all_configs:
            print(f"ERROR: No config_* directories found in {args.pth_data_root}")
            sys.exit(1)
        
        if args.train_sims is not None and args.test_sims is not None:
            train_configs = args.train_sims
            test_configs = args.test_sims
        else:
            np.random.seed(42)
            np.random.shuffle(all_configs)
            split_idx = int(len(all_configs) * 0.8)
            train_configs = all_configs[:split_idx]
            test_configs = all_configs[split_idx:]
        
        print("="*60)
        print("Phase Field Evolution Training (ConvGRU) - PTH Mode")
        print("="*60)
        print(f"PTH data root: {args.pth_data_root}")
        print(f"Train configurations: {len(train_configs)}")
        print(f"Test configurations: {len(test_configs)}")
        print(f"Sequence length: {args.seq_len}")
        print(f"Image size: {args.image_size}")
        print(f"Latent resolution: {args.image_size // (2 ** args.n_down)}x{args.image_size // (2 ** args.n_down)}")
        print(f"Loss: Front-weighted MSE ({args.front_mode}, α={args.alpha_front})")
        print(f"Rollout K: {args.rollout_K}, Teacher forcing: {args.teacher_forcing_prob}")
        print(f"Device: {args.device}")
        print("="*60)
        
        train_dataset = PhaseFieldPTHDataset(args.pth_data_root, train_configs, 
                                            seq_len=args.seq_len, image_size=args.image_size)
        if test_configs:
            test_dataset = PhaseFieldPTHDataset(args.pth_data_root, test_configs,
                                                seq_len=args.seq_len, image_size=args.image_size)
        else:
            test_dataset = train_dataset
    else:
        if args.train_sims is not None and args.test_sims is not None:
            train_sims = args.train_sims
            test_sims = args.test_sims
        elif args.sims is not None:
            all_sims = args.sims
            train_sims = all_sims
            test_sims = []
        else:
            print("ERROR: Must provide --sims or both --train-sims and --test-sims (or use --pth-data-root)")
            sys.exit(1)
        
        print("="*60)
        print("Phase Field Evolution Training (ConvGRU)")
        print("="*60)
        print(f"Phase images: {args.phase_dir}")
        print(f"Boundary conditions: {args.boundary_dir}")
        print(f"Train simulations: {len(train_sims)}")
        print(f"Test simulations: {len(test_sims)}")
        print(f"Sequence length: {args.seq_len}")
        print(f"Max timesteps per sim: {args.max_timesteps}")
        print(f"Image size: {args.image_size}")
        print(f"Latent resolution: {args.image_size // (2 ** args.n_down)}x{args.image_size // (2 ** args.n_down)}")
        print(f"Loss: Front-weighted MSE ({args.front_mode}, α={args.alpha_front})")
        print(f"Rollout K: {args.rollout_K}, Teacher forcing: {args.teacher_forcing_prob}")
        print(f"Device: {args.device}")
        print("="*60)
        
        train_dataset = PhaseFieldDataset(args.phase_dir, args.boundary_dir, train_sims, 
                                         seq_len=args.seq_len, max_timesteps=args.max_timesteps)
        if test_sims:
            test_dataset = PhaseFieldDataset(args.phase_dir, args.boundary_dir, test_sims,
                                            seq_len=args.seq_len, max_timesteps=args.max_timesteps)
        else:
            test_dataset = train_dataset
    
    print(f"Train sequences: {len(train_dataset)}")
    print(f"Test sequences: {len(test_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Create model
    model = PhaseFieldConvGRUModel(
        image_size=args.image_size,
        C_hid=args.C_hid,
        boundary_feat_channels=args.boundary_ch,
        n_down=args.n_down,
        num_layers=1,
        use_fft=args.use_fft
    )
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    print("="*60)
    
    # Create trainer
    trainer = PhaseFieldTrainer(
        model, train_loader, test_loader, args.output_dir, device=args.device,
        log_every=args.log_every,
        alpha_front=args.alpha_front,
        front_mode=args.front_mode,
        rollout_K=args.rollout_K,
        teacher_forcing_prob=args.teacher_forcing_prob
    )
    
    # Train
    trainer.train(epochs=args.epochs)
    
    print("="*60)
    print("Training complete!")
    print(f"Results saved to: {args.output_dir}/")
    print("="*60)
