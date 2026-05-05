import os, sys, glob, json
import torch, numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
mlnye_python_path = os.path.abspath(os.path.join(script_dir, '../../../python'))
if mlnye_python_path not in sys.path:
    sys.path.insert(0, mlnye_python_path)
from models.cnn2d_convgru import CNN2D_ConvGRU

class WeightedMaskedMSELoss(nn.Module):
    def __init__(self, mode='topk', thr=0.10, topk_frac=0.02, w_fg=100.0, w_bg=1.0, eps=1e-8):
        super().__init__()
        self.mode = mode
        self.thr = thr
        self.topk_frac = topk_frac
        self.w_fg = w_fg
        self.w_bg = w_bg
        self.eps = eps

    def forward(self, pred, target):
        B, C, H, W = target.shape
        mag = torch.abs(target)
        mag_scalar = mag.max(dim=1, keepdim=True).values
        if self.mode == 'threshold':
            mask = (mag_scalar > self.thr).float()
        elif self.mode == 'topk':
            mag_flat = mag_scalar.view(B, -1)
            k = max(1, int(mag_flat.shape[1] * self.topk_frac))
            _, topk_indices = torch.topk(mag_flat, k, dim=1)
            mask_flat = torch.zeros_like(mag_flat, device=target.device)
            mask_flat.scatter_(1, topk_indices, 1.0)
            mask = mask_flat.view(B, 1, H, W).float()
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        mask_broadcast = mask.expand(B, C, H, W)
        weights = self.w_fg * mask_broadcast + self.w_bg * (1.0 - mask_broadcast)
        squared_error = (pred - target) ** 2
        weighted_error = weights * squared_error
        loss = weighted_error.sum() / (weights.sum() + self.eps)
        return loss

    def compute_mask_stats(self, target):
        B, C, H, W = target.shape
        mag = torch.abs(target)
        mag_scalar = mag.max(dim=1, keepdim=True).values
        if self.mode == 'threshold':
            mask = (mag_scalar > self.thr).float()
        elif self.mode == 'topk':
            mag_flat = mag_scalar.view(B, -1)
            k = max(1, int(mag_flat.shape[1] * self.topk_frac))
            _, topk_indices = torch.topk(mag_flat, k, dim=1)
            mask_flat = torch.zeros_like(mag_flat, device=target.device)
            mask_flat.scatter_(1, topk_indices, 1.0)
            mask = mask_flat.view(B, 1, H, W).float()
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        fg_ratio = mask.mean().item()
        mask_bool = mask.squeeze(1).bool()
        mask_broadcast = mask_bool.unsqueeze(1).expand(B, C, H, W)
        target_fg = target[mask_broadcast]
        target_bg = target[~mask_broadcast]
        mean_abs_target_fg = torch.abs(target_fg).mean().item() if len(target_fg) > 0 else 0.0
        mean_abs_target_bg = torch.abs(target_bg).mean().item() if len(target_bg) > 0 else 0.0
        return fg_ratio, mean_abs_target_fg, mean_abs_target_bg

class NyeAlpha11Alpha12Dataset2D(Dataset):
    """
    Dataset for Nye tensor evolution prediction.
    
    Supports the new stacked NPZ format where each simulation is stored as:
        sim_XXX_nye_tensor.npz with keys ['nye_tensor', 'steps']
        nye_tensor shape: (n_steps, n_points, n_points, n_points, 3, 3)
    
    Can load from multiple data directories (e.g., single_loop, two_loops).
    """
    def __init__(self, data_dirs, seq_len=10, normalize=True, n_points=32, 
                 step_range=(0, 80), z_slice=16, 
                 min_val=None, max_val=None, manifest_path=None, use_stress=False,
                 stress_mean=None, stress_std=None, max_sims=None, random_seed=42,
                 include_sim_ids=None):
        """
        Args:
            data_dirs: str or list of str - directory/directories containing NPZ files
                       Can be a single path or list of paths (e.g., ['gendata/single_loop', 'gendata/two_loops'])
            seq_len: number of input timesteps
            normalize: whether to normalize data
            n_points: spatial resolution
            step_range: tuple (start, end) for step indices to use (e.g., (0, 80) for first 80 steps)
            z_slice: z-slice index to extract
            min_val, max_val: normalization range
            manifest_path: path to manifest.jsonl for stress info
            use_stress: whether to include stress conditioning
            stress_mean, stress_std: stress normalization parameters
            max_sims: maximum number of simulations to use (randomly selected if less than total)
            random_seed: seed for random selection of simulations
            include_sim_ids: optional set/list of sim_id strings (e.g. {'sim_000'}) to include only those sims
        """
        # Handle both single dir and list of dirs
        if isinstance(data_dirs, str):
            data_dirs = [data_dirs]
        self.data_dirs = data_dirs
        self.normalize = normalize
        self.n_points = n_points
        self.seq_len = seq_len
        self.z_slice = z_slice
        self.step_range = step_range
        self.min_val = min_val
        self.max_val = max_val
        self.use_stress = use_stress
        self.stress_mean = stress_mean
        self.stress_std = stress_std
        
        # Load manifest for stress information
        # Maps (sim_type, sim_id) -> σ13 stress scalar (the only non-zero component)
        self.sim_stress = {}
        if use_stress:
            if manifest_path is None:
                # Try to find manifest
                for d in data_dirs:
                    manifest_path = os.path.join(os.path.dirname(d), 'train_data', 'manifest.jsonl')
                    if os.path.exists(manifest_path):
                        break
            if manifest_path and os.path.exists(manifest_path):
                print(f"Loading stress information from manifest: {manifest_path}")
                with open(manifest_path, 'r') as f:
                    for line in f:
                        entry = json.loads(line.strip())
                        # Format: "train_data_loop/single_loop/sim_000"
                        dir_parts = entry['dir'].split('/')
                        sim_type = dir_parts[-2] if len(dir_parts) >= 2 else 'unknown'
                        sim_id = dir_parts[-1]  # e.g., "sim_000"
                        # Only store σ13 (index 4) - the only non-zero stress component
                        stress_13 = np.float32(entry['stress'][4])
                        self.sim_stress[(sim_type, sim_id)] = stress_13
                print(f"  Loaded σ13 stress for {len(self.sim_stress)} simulations")
            else:
                print(f"WARNING: Manifest not found, stress will be zeros")
        
        # Find all NPZ files across all data directories (lazy loading - don't load data yet)
        self.sim_info = []  # List of (npz_path, sim_type, sim_id, steps_array)
        for data_dir in data_dirs:
            sim_type = os.path.basename(data_dir)  # e.g., 'single_loop'
            npz_files = sorted(glob.glob(os.path.join(data_dir, '*_nye_tensor.npz')))
            print(f"Found {len(npz_files)} NPZ files in {data_dir}")
            
            for npz_path in npz_files:
                # Extract sim_id from filename: sim_XXX_nye_tensor.npz -> sim_XXX
                basename = os.path.basename(npz_path)
                sim_id = basename.replace('_nye_tensor.npz', '')
                
                # Only load steps array (small) for sequence building
                data = np.load(npz_path, mmap_mode='r')
                steps = np.array(data['steps'])  # Copy to avoid mmap issues
                
                self.sim_info.append((npz_path, sim_type, sim_id, steps))
        
        if len(self.sim_info) == 0:
            raise ValueError(f"No NPZ files found in {data_dirs}")
        
        # Optionally restrict to specific sim_ids (e.g. for evaluation)
        if include_sim_ids is not None:
            include_sim_ids = set(include_sim_ids)
            self.sim_info = [x for x in self.sim_info if x[2] in include_sim_ids]
            if len(self.sim_info) == 0:
                raise ValueError(f"No simulations left after filtering by include_sim_ids={include_sim_ids}")
            print(f"Filtered to {len(self.sim_info)} simulation(s) with sim_id in {sorted(include_sim_ids)}")
        
        # Randomly select max_sims simulations if specified
        if max_sims is not None and max_sims < len(self.sim_info):
            np.random.seed(random_seed)
            selected_indices = np.random.choice(len(self.sim_info), size=max_sims, replace=False)
            selected_indices = sorted(selected_indices)
            self.sim_info = [self.sim_info[i] for i in selected_indices]
            print(f"Randomly selected {max_sims} simulations (seed={random_seed})")
        
        # Build sequences from sim info (lazy - data loaded in __getitem__)
        self.sequences = []  # List of (sim_idx, input_step_indices, target_step_idx)
        
        for sim_idx, (npz_path, sim_type, sim_id, steps) in enumerate(self.sim_info):
            # Filter steps to those within the step_range
            valid_mask = (steps >= step_range[0]) & (steps < step_range[1])
            valid_indices = np.where(valid_mask)[0]
            
            if len(valid_indices) < seq_len + 1:
                continue  # Not enough steps for this simulation
            
            # Create sequences within valid steps
            for i in range(len(valid_indices) - seq_len):
                input_indices = valid_indices[i:i+seq_len]
                target_idx = valid_indices[i+seq_len]
                
                # Verify consecutive steps
                input_steps = steps[input_indices]
                target_step = steps[target_idx]
                
                if np.all(np.diff(input_steps) == 1) and target_step == input_steps[-1] + 1:
                    self.sequences.append((sim_idx, input_indices.tolist(), target_idx))
        
        print(f"Created {len(self.sequences)} sequences from {len(self.sim_info)} simulation(s) (steps {step_range[0]}-{step_range[1]-1})")
        
        if len(self.sequences) > 0:
            print("VERIFICATION: First 3 sequences (input steps -> target step):")
            for idx in range(min(3, len(self.sequences))):
                sim_idx, input_indices, target_idx = self.sequences[idx]
                _, sim_type, sim_id, steps = self.sim_info[sim_idx]
                input_steps = steps[input_indices]
                target_step = steps[target_idx]
                stress_info = ""
                if self.use_stress and (sim_type, sim_id) in self.sim_stress:
                    stress_info = f", σ13={self.sim_stress[(sim_type, sim_id)]/1e6:.2f}MPa"
                print(f"  Seq {idx}: {sim_type}/{sim_id} steps {input_steps[0]}-{input_steps[-1]} -> {target_step}{stress_info}")
            print("✓ VERIFIED: Model will predict step t+1 given input sequence [t-seq_len+1, ..., t]")
        
        if normalize and min_val is not None and max_val is not None:
            print(f"Normalization range: [{min_val:.6e}, {max_val:.6e}]")
        if use_stress:
            print(f"Stress conditioning enabled (σ13 only - the non-zero component)")
    
    def __len__(self): 
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sim_idx, input_indices, target_idx = self.sequences[idx]
        npz_path, sim_type, sim_id, steps = self.sim_info[sim_idx]
        
        # Lazy load: load data from file when needed
        data = np.load(npz_path)
        nye_tensor = data['nye_tensor']  # (n_steps, n_points, n_points, n_points, 3, 3)
        
        # Extract input sequence
        input_seq = []
        for i in input_indices:
            nye = nye_tensor[i]  # (n_points, n_points, n_points, 3, 3)
            alpha_11 = nye[:, :, self.z_slice, 0, 0]
            alpha_12 = nye[:, :, self.z_slice, 0, 1]
            input_seq.append(np.stack([alpha_11, alpha_12], axis=0))
        
        # Extract target
        nye_target = nye_tensor[target_idx]
        target_alpha_11 = nye_target[:, :, self.z_slice, 0, 0]
        target_alpha_12 = nye_target[:, :, self.z_slice, 0, 1]
        target = torch.from_numpy(np.stack([target_alpha_11, target_alpha_12], axis=0)).float()
        input_seq = torch.from_numpy(np.array(input_seq)).float()
        
        # Normalize
        if self.normalize:
            if self.min_val is not None and self.max_val is not None:
                rng = self.max_val - self.min_val + 1e-8
                input_seq = (input_seq - self.min_val) / rng
                target = (target - self.min_val) / rng
            else:
                mn, mx = input_seq.min(), input_seq.max()
                rng = mx - mn + 1e-8
                input_seq = (input_seq - mn) / rng
                target = (target - mn) / rng
        
        # Get σ13 stress scalar for this simulation
        if self.use_stress:
            key = (sim_type, sim_id)
            if key in self.sim_stress:
                stress_13 = self.sim_stress[key]
            else:
                stress_13 = np.float32(0.0)
            # Normalize stress
            if self.stress_mean is not None and self.stress_std is not None:
                stress_13 = (stress_13 - self.stress_mean) / (self.stress_std + 1e-8)
            # Return as (1,) tensor for model input
            stress = torch.tensor([stress_13], dtype=torch.float32)
            return input_seq, target, stress
        else:
            return input_seq, target

class Trainer:
    def __init__(self, train_data_dirs, output_dir, seq_len=10, n_points=32, n_epochs=100, batch_size=4,
                 learning_rate=1e-3, device='cuda', z_slice=16, step_range=(0, 80),
                 loss_mode='topk', loss_thr=0.10, loss_topk_frac=0.02, loss_w_fg=100.0, loss_w_bg=1.0,
                 use_stress=False, manifest_path=None, eval_data_dirs=None, max_sims=None):
        """
        Args:
            train_data_dirs: list of directories for training (e.g., ['gendata/single_loop', 'gendata/two_loops'])
            output_dir: output directory for models and plots
            eval_data_dirs: list of directories for evaluation (e.g., ['gendata/three_loops'])
                           If None, uses train_data_dirs for evaluation
            step_range: tuple (start, end) for steps to use (e.g., (0, 80) for first 80 steps)
            max_sims: maximum number of simulations to use for training (randomly selected if less than total)
        """
        if isinstance(train_data_dirs, str):
            train_data_dirs = [train_data_dirs]
        self.train_data_dirs = train_data_dirs
        self.eval_data_dirs = eval_data_dirs if eval_data_dirs else train_data_dirs
        if isinstance(self.eval_data_dirs, str):
            self.eval_data_dirs = [self.eval_data_dirs]
        self.output_dir = output_dir
        self.seq_len = seq_len
        self.n_points = n_points
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = device if torch.cuda.is_available() else 'cpu' if device == 'cuda' else device
        self.z_slice = z_slice
        self.step_range = step_range
        self.loss_mode = loss_mode
        self.loss_thr = loss_thr
        self.loss_topk_frac = loss_topk_frac
        self.loss_w_fg = loss_w_fg
        self.loss_w_bg = loss_w_bg
        self.use_stress = use_stress
        self.manifest_path = manifest_path
        self.max_sims = max_sims
        os.makedirs(os.path.join(output_dir, 'models'), exist_ok=True)
        self.plot_params = {"font.family": "serif", "font.serif": ["Libertinus Serif"],
                           "mathtext.fontset": "cm", "xtick.labelsize": 15, "ytick.labelsize": 15,
                           "axes.labelsize": 15, "legend.fontsize": 15}

    def _compute_normalization_range(self):
        """Compute normalization range from all training data."""
        print("Computing normalization range from training data...")
        all_values = []
        
        for data_dir in self.train_data_dirs:
            npz_files = sorted(glob.glob(os.path.join(data_dir, '*_nye_tensor.npz')))
            print(f"  Processing {len(npz_files)} files from {data_dir}")
            
            for f in tqdm(npz_files, desc=f"Loading {os.path.basename(data_dir)}"):
                data = np.load(f)
                nye_tensor = data['nye_tensor']  # (n_steps, n_points, n_points, n_points, 3, 3)
                steps = data['steps']
                
                # Filter to step_range
                valid_mask = (steps >= self.step_range[0]) & (steps < self.step_range[1])
                
                for i in np.where(valid_mask)[0]:
                    nye = nye_tensor[i]
                    alpha_11 = nye[:, :, self.z_slice, 0, 0].flatten()
                    alpha_12 = nye[:, :, self.z_slice, 0, 1].flatten()
                    all_values.append(np.concatenate([alpha_11, alpha_12]))
        
        if not all_values:
            raise ValueError("No valid training data found for normalization")
        
        all_values = np.concatenate(all_values)
        min_val, max_val = float(all_values.min()), float(all_values.max())
        print(f"Normalization range (α₁₁ & α₁₂): min={min_val:.6e}, max={max_val:.6e}")
        return min_val, max_val

    def _plot_loss(self, train_losses, save_path):
        plt.rcParams.update(self.plot_params)
        plt.figure(figsize=(7, 5))
        plt.plot(train_losses, label=r'Training Loss ($\alpha_{11}$ & $\alpha_{12}$)', linewidth=2)
        plt.xlabel('Epoch', fontsize=15)
        plt.ylabel('Loss (Weighted MSE)', fontsize=15)
        plt.legend(fontsize=15)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_parity(self, targets, predictions, save_path, criterion):
        plt.rcParams.update(self.plot_params)
        targets_np = targets.numpy() if isinstance(targets, torch.Tensor) else targets
        predictions_np = predictions.numpy() if isinstance(predictions, torch.Tensor) else predictions
        targets_11 = targets_np[:, 0, :, :].flatten()
        targets_12 = targets_np[:, 1, :, :].flatten()
        preds_11 = predictions_np[:, 0, :, :].flatten()
        preds_12 = predictions_np[:, 1, :, :].flatten()
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
        
        t_flat, p_flat = targets_11, preds_11
        mn, mx = min(t_flat.min(), p_flat.min()), max(t_flat.max(), p_flat.max())
        ss_res, ss_tot = np.sum((t_flat - p_flat) ** 2), np.sum((t_flat - np.mean(t_flat)) ** 2)
        r2_11, rmse_11 = 1 - (ss_res / ss_tot), np.sqrt(np.mean((t_flat - p_flat) ** 2))
        axes[0].scatter(t_flat, p_flat, color='darkblue', alpha=0.5, s=1, rasterized=True,
                       label=rf'$\alpha_{{11}}$ ($R^2 = {r2_11:.2f}$, $RMSE = {rmse_11:.2e}$)')
        axes[0].plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='Perfect Prediction')
        axes[0].set_xlabel(r'Actual $\alpha_{11}$', fontsize=15)
        axes[0].set_ylabel(r'Predicted $\alpha_{11}$', fontsize=15)
        axes[0].set_aspect('equal')
        axes[0].legend(fontsize=15)
        axes[0].grid(True, alpha=0.3)
        
        t_flat, p_flat = targets_12, preds_12
        mn, mx = min(t_flat.min(), p_flat.min()), max(t_flat.max(), p_flat.max())
        ss_res, ss_tot = np.sum((t_flat - p_flat) ** 2), np.sum((t_flat - np.mean(t_flat)) ** 2)
        r2_12, rmse_12 = 1 - (ss_res / ss_tot), np.sqrt(np.mean((t_flat - p_flat) ** 2))
        axes[1].scatter(t_flat, p_flat, color='darkgreen', alpha=0.5, s=1, rasterized=True,
                       label=rf'$\alpha_{{12}}$ ($R^2 = {r2_12:.2f}$, $RMSE = {rmse_12:.2e}$)')
        axes[1].plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='Perfect Prediction')
        axes[1].set_xlabel(r'Actual $\alpha_{12}$', fontsize=15)
        axes[1].set_ylabel(r'Predicted $\alpha_{12}$', fontsize=15)
        axes[1].set_aspect('equal')
        axes[1].legend(fontsize=15)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        targets_torch = torch.from_numpy(targets_np).float()
        predictions_torch = torch.from_numpy(predictions_np).float()
        fg_ratio, mean_abs_fg, mean_abs_bg = criterion.compute_mask_stats(targets_torch)
        B, C, H, W = targets_torch.shape
        mag = torch.abs(targets_torch)
        mag_scalar = mag.max(dim=1, keepdim=True).values
        if criterion.mode == 'threshold':
            mask = (mag_scalar > criterion.thr).float()
        elif criterion.mode == 'topk':
            mag_flat = mag_scalar.view(B, -1)
            k = max(1, int(mag_flat.shape[1] * criterion.topk_frac))
            _, topk_indices = torch.topk(mag_flat, k, dim=1)
            mask_flat = torch.zeros_like(mag_flat)
            mask_flat.scatter_(1, topk_indices, 1.0)
            mask = mask_flat.view(B, 1, H, W).float()
        mask_broadcast = mask.expand(B, C, H, W).bool()
        targets_11_masked = targets_torch[:, 0, :, :][mask_broadcast[:, 0, :, :]]
        preds_11_masked = predictions_torch[:, 0, :, :][mask_broadcast[:, 0, :, :]]
        targets_12_masked = targets_torch[:, 1, :, :][mask_broadcast[:, 1, :, :]]
        preds_12_masked = predictions_torch[:, 1, :, :][mask_broadcast[:, 1, :, :]]
        
        if len(targets_11_masked) > 0:
            rmse_11_masked = torch.sqrt(torch.mean((targets_11_masked - preds_11_masked) ** 2)).item()
            ss_res_11_masked = torch.sum((targets_11_masked - preds_11_masked) ** 2).item()
            ss_tot_11_masked = torch.sum((targets_11_masked - torch.mean(targets_11_masked)) ** 2).item()
            r2_11_masked = 1 - (ss_res_11_masked / (ss_tot_11_masked + 1e-8))
        else:
            rmse_11_masked, r2_11_masked = 0.0, 0.0
        
        if len(targets_12_masked) > 0:
            rmse_12_masked = torch.sqrt(torch.mean((targets_12_masked - preds_12_masked) ** 2)).item()
            ss_res_12_masked = torch.sum((targets_12_masked - preds_12_masked) ** 2).item()
            ss_tot_12_masked = torch.sum((targets_12_masked - torch.mean(targets_12_masked)) ** 2).item()
            r2_12_masked = 1 - (ss_res_12_masked / (ss_tot_12_masked + 1e-8))
        else:
            rmse_12_masked, r2_12_masked = 0.0, 0.0
        
        print(f"Parity plot saved:")
        print(f"  Global metrics - alpha_11: R² = {r2_11:.4f}, RMSE = {rmse_11:.4f}; alpha_12: R² = {r2_12:.4f}, RMSE = {rmse_12:.4f}")
        print(f"  Masked metrics (fg_ratio={fg_ratio:.4f}) - alpha_11: R² = {r2_11_masked:.4f}, RMSE = {rmse_11_masked:.4f}; alpha_12: R² = {r2_12_masked:.4f}, RMSE = {rmse_12_masked:.4f}")
        print(f"  Mask stats: mean_abs_fg = {mean_abs_fg:.4f}, mean_abs_bg = {mean_abs_bg:.4f}")
        plt.close()

    def _load_cached_losses(self):
        loss_file = os.path.join(self.output_dir, 'train_losses.json')
        if os.path.exists(loss_file):
            with open(loss_file, 'r') as f:
                data = json.load(f)
                return data.get('train_losses', [])
        return None
    
    def _save_losses(self, train_losses):
        loss_file = os.path.join(self.output_dir, 'train_losses.json')
        with open(loss_file, 'w') as f:
            json.dump({'train_losses': train_losses}, f, indent=2)
    
    def _compute_stress_normalization(self):
        """Compute mean and std of σ13 stress component from training data directories."""
        if not self.use_stress:
            return None, None
        
        manifest_path = self.manifest_path
        if manifest_path is None:
            # Try to find manifest in parent of first data dir
            manifest_path = os.path.join(os.path.dirname(self.train_data_dirs[0]), 'train_data', 'manifest.jsonl')
            if not os.path.exists(manifest_path):
                manifest_path = os.path.join(os.path.dirname(self.train_data_dirs[0]), '..', 'train_data', 'manifest.jsonl')
        
        if not os.path.exists(manifest_path):
            print(f"WARNING: Manifest not found, using default stress normalization")
            return np.float32(0.0), np.float32(1e7)
        
        # Get simulation types from training directories
        train_sim_types = set(os.path.basename(d) for d in self.train_data_dirs)
        
        stress_13_values = []
        with open(manifest_path, 'r') as f:
            for line in f:
                entry = json.loads(line.strip())
                dir_parts = entry['dir'].split('/')
                sim_type = dir_parts[-2] if len(dir_parts) >= 2 else 'unknown'
                if sim_type in train_sim_types:
                    # Only extract σ13 (index 4)
                    stress_13 = np.float32(entry['stress'][4])
                    stress_13_values.append(stress_13)
        
        if len(stress_13_values) == 0:
            print("WARNING: No stress values found for training, using default normalization")
            return np.float32(0.0), np.float32(1e7)
        
        stress_array = np.array(stress_13_values, dtype=np.float32)
        stress_mean = float(stress_array.mean())
        stress_std = float(stress_array.std())
        # Avoid division by zero if all stresses are identical
        if stress_std < 1e-8:
            stress_std = 1e7
        
        print(f"σ13 normalization computed from {len(stress_13_values)} simulations:")
        print(f"  Mean: {stress_mean/1e6:.2f} MPa")
        print(f"  Std:  {stress_std/1e6:.2f} MPa")
        return stress_mean, stress_std

    def train(self, no_train=False):
        print(f"Training data directories: {self.train_data_dirs}")
        print(f"Evaluation data directories: {self.eval_data_dirs}")
        print(f"Step range: {self.step_range[0]}-{self.step_range[1]-1}")
        
        # Load or compute normalization parameters
        norm_params_file = os.path.join(self.output_dir, 'normalization_params.json')
        if os.path.exists(norm_params_file):
            with open(norm_params_file, 'r') as f:
                norm_params = json.load(f)
                min_val = norm_params['min_val']
                max_val = norm_params['max_val']
                print(f"Loaded normalization params from cache: min={min_val:.6e}, max={max_val:.6e}")
                # Load σ13 stress normalization if available
                stress_mean = float(norm_params.get('stress_mean', 0.0)) if self.use_stress else None
                stress_std = float(norm_params.get('stress_std', 1e7)) if self.use_stress else None
                if self.use_stress:
                    print(f"Loaded σ13 stress normalization from cache: mean={stress_mean/1e6:.2f}MPa, std={stress_std/1e6:.2f}MPa")
        else:
            min_val, max_val = self._compute_normalization_range()
            stress_mean, stress_std = self._compute_stress_normalization()
            norm_params = {
                'min_val': min_val, 'max_val': max_val,
                'train_data_dirs': self.train_data_dirs,
                'eval_data_dirs': self.eval_data_dirs,
                'step_range': list(self.step_range)
            }
            if self.use_stress:
                norm_params['stress_mean'] = stress_mean  # scalar for σ13
                norm_params['stress_std'] = stress_std    # scalar for σ13
            with open(norm_params_file, 'w') as f:
                json.dump(norm_params, f, indent=2)
        
        # Create training dataset
        train_dataset = NyeAlpha11Alpha12Dataset2D(
            self.train_data_dirs, seq_len=self.seq_len, normalize=True,
            n_points=self.n_points, step_range=self.step_range,
            z_slice=self.z_slice,
            min_val=min_val, max_val=max_val,
            manifest_path=self.manifest_path, use_stress=self.use_stress,
            stress_mean=stress_mean, stress_std=stress_std,
            max_sims=self.max_sims)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        print(f"Train samples: {len(train_dataset)}")
        
        if self.use_stress:
            print(f"Stress conditioning ENABLED (σ13 only, FiLM modulation)")
        
        model_path = os.path.join(self.output_dir, 'models', 'benchmark_model.pth')
        loss_file = os.path.join(self.output_dir, 'train_losses.json')
        
        if no_train:
            if not os.path.exists(model_path):
                raise ValueError(f"--no_train flag set but cached model not found at {model_path}. Cannot proceed without model.")
            print("--no_train flag set: Skipping training, loading cached model...")
            model = CNN2D_ConvGRU(image_size=self.n_points, C_hid=64, use_skip=False,
                                  use_stress=self.use_stress, stress_dim=1).to(self.device)
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded cached model from {model_path}")
            if os.path.exists(loss_file):
                train_losses = self._load_cached_losses()
                if train_losses is not None:
                    print(f"Loaded {len(train_losses)} cached loss values")
                else:
                    print("WARNING: Loss file exists but could not be loaded. Will skip loss plot.")
                    train_losses = None
            else:
                print("WARNING: Loss file not found. Will skip loss plot but can still generate parity plot.")
                train_losses = None
            criterion = WeightedMaskedMSELoss(mode=self.loss_mode, thr=self.loss_thr, topk_frac=self.loss_topk_frac,
                                              w_fg=self.loss_w_fg, w_bg=self.loss_w_bg)
        else:
            # Verify dataset output
            sample = train_dataset[0]
            if self.use_stress:
                sample_input, sample_target, sample_stress = sample
                print(f"VERIFICATION: Sample stress shape: {sample_stress.shape} (should be [1] for σ13)")
                assert sample_stress.shape[0] == 1, f"Stress should have 1 component (σ13), got {sample_stress.shape[0]}"
            else:
                sample_input, sample_target = sample
            print(f"VERIFICATION: Sample input shape: {sample_input.shape} (should be [seq_len, 2, H, W])")
            print(f"VERIFICATION: Sample target shape: {sample_target.shape} (should be [2, H, W])")
            assert sample_input.shape[0] == self.seq_len, f"Input sequence length mismatch: {sample_input.shape[0]} != {self.seq_len}"
            assert sample_input.shape[1] == 2, f"Input should have 2 channels (alpha_11, alpha_12), got {sample_input.shape[1]}"
            assert sample_target.shape[0] == 2, f"Target should have 2 channels (alpha_11, alpha_12), got {sample_target.shape[0]}"
            print("✓ Dataset verification passed: Model will predict step t+1 (alpha_11, alpha_12) given steps [t-seq_len+1, ..., t]")
            
            model = CNN2D_ConvGRU(image_size=self.n_points, C_hid=64, use_skip=False,
                                  use_stress=self.use_stress, stress_dim=1).to(self.device)
            print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
            optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
            criterion = WeightedMaskedMSELoss(mode=self.loss_mode, thr=self.loss_thr, topk_frac=self.loss_topk_frac,
                                              w_fg=self.loss_w_fg, w_bg=self.loss_w_bg)
            print(f"Loss function: {self.loss_mode} mode (thr={self.loss_thr}, topk_frac={self.loss_topk_frac}, w_fg={self.loss_w_fg}, w_bg={self.loss_w_bg})")
            train_losses, best_loss = [], float('inf')
            print("Starting training...")
            stress_info = " + stress conditioning" if self.use_stress else ""
            print(f"Training setup: Model predicts step t+1 (alpha_11, alpha_12) given input sequence [t-seq_len+1, ..., t]{stress_info}")
            
            for epoch in tqdm(range(self.n_epochs), desc="Training"):
                model.train()
                epoch_loss, n_batches = 0.0, 0
                batch_mask_stats = []
                for batch in train_loader:
                    if self.use_stress:
                        input_seq, target, stress = batch
                        input_seq = input_seq.to(self.device)
                        target = target.to(self.device)
                        stress = stress.to(self.device)
                        pred, _ = model(input_seq, stress=stress)
                    else:
                        input_seq, target = batch
                        input_seq = input_seq.to(self.device)
                        target = target.to(self.device)
                        pred, _ = model(input_seq)
                    
                    loss = criterion(pred, target)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                    n_batches += 1
                    if epoch == 0 or (epoch + 1) % 10 == 0:
                        fg_ratio, mean_abs_fg, mean_abs_bg = criterion.compute_mask_stats(target)
                        batch_mask_stats.append((fg_ratio, mean_abs_fg, mean_abs_bg))
                avg_loss = epoch_loss / max(n_batches, 1)
                train_losses.append(avg_loss)
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    torch.save(model.state_dict(), os.path.join(self.output_dir, 'models', 'benchmark_model.pth'))
                if epoch == 0 or (epoch + 1) % 10 == 0:
                    if batch_mask_stats:
                        avg_fg_ratio = np.mean([s[0] for s in batch_mask_stats])
                        avg_mean_abs_fg = np.mean([s[1] for s in batch_mask_stats])
                        avg_mean_abs_bg = np.mean([s[2] for s in batch_mask_stats])
                        print(f"Epoch {epoch+1}/{self.n_epochs}: Loss={avg_loss:.2e}, LR={optimizer.param_groups[0]['lr']:.2e}, "
                              f"fg_ratio={avg_fg_ratio:.4f}, mean_abs_fg={avg_mean_abs_fg:.4f}, mean_abs_bg={avg_mean_abs_bg:.4f}")
                    else:
                        print(f"Epoch {epoch+1}/{self.n_epochs}: Loss={avg_loss:.2e}, LR={optimizer.param_groups[0]['lr']:.2e}")
            torch.save(model.state_dict(), os.path.join(self.output_dir, 'models', 'final_model.pth'))
            self._save_losses(train_losses)
            print(f"Training complete! Best loss: {best_loss:.2e}")
        
        if train_losses is not None:
            print("Generating loss plot...")
            self._plot_loss(train_losses, os.path.join(self.output_dir, 'loss_plot.png'))
        else:
            print("Skipping loss plot (no loss data available)")
        
        print("Generating parity plot...")
        model.eval()
        all_targets, all_predictions = [], []
        with torch.no_grad():
            for batch in tqdm(train_loader, desc="Evaluating"):
                if self.use_stress:
                    input_seq, target, stress = batch
                    pred, _ = model(input_seq.to(self.device), stress=stress.to(self.device))
                else:
                    input_seq, target = batch
                    pred, _ = model(input_seq.to(self.device))
                all_predictions.append(pred.cpu())
                all_targets.append(target.cpu())
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        self._plot_parity(all_targets, all_predictions, os.path.join(self.output_dir, 'parity_plot.png'), criterion)
        print("Plots generated successfully!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Train CNN2D-ConvGRU model for Nye tensor evolution prediction')
    
    # Data directories
    parser.add_argument('--train_data_dirs', type=str, nargs='+', 
                       default=['../gendata/single_loop', '../gendata/two_loops'],
                       help='Training data directories (default: single_loop and two_loops)')
    parser.add_argument('--eval_data_dirs', type=str, nargs='+', default=None,
                       help='Evaluation data directories (default: same as train_data_dirs)')
    parser.add_argument('--output_dir', type=str, default='./results_cnn2d_gru')
    
    # Model and training parameters
    parser.add_argument('--seq_len', type=int, default=10, help='Number of previous steps to use as input (default: 10)')
    parser.add_argument('--n_points', type=int, default=32)
    parser.add_argument('--n_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--z_slice', type=int, default=16, help='Z slice index to use (default: 16)')
    parser.add_argument('--step_start', type=int, default=0, help='Start step index (default: 0)')
    parser.add_argument('--step_end', type=int, default=80, help='End step index (default: 80, first 80 steps)')
    
    # Loss function parameters
    parser.add_argument('--no_train', action='store_true', help='Skip training and only generate plots using cached model/losses')
    parser.add_argument('--loss_mode', type=str, default='topk', choices=['threshold', 'topk'], help='Mask mode: threshold or topk (default: topk)')
    parser.add_argument('--thr', type=float, default=0.10, help='Threshold for threshold mode (default: 0.10)')
    parser.add_argument('--topk_frac', type=float, default=0.02, help='Fraction of top-k pixels for topk mode (default: 0.02)')
    parser.add_argument('--w_fg', type=float, default=100.0, help='Foreground weight (default: 100.0)')
    parser.add_argument('--w_bg', type=float, default=1.0, help='Background weight (default: 1.0)')
    
    # Stress conditioning arguments
    parser.add_argument('--use_stress', action='store_true', help='Enable stress conditioning (FiLM modulation)')
    parser.add_argument('--manifest_path', type=str, default=None, help='Path to manifest.jsonl containing stress info (default: auto-detect)')
    
    # Simulation selection
    parser.add_argument('--max_sims', type=int, default=None, 
                       help='Maximum number of simulations to use for training (randomly selected if less than total). Default: use all.')
    
    args = parser.parse_args()
    
    trainer = Trainer(
        train_data_dirs=args.train_data_dirs,
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        n_points=args.n_points,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
        z_slice=args.z_slice,
        step_range=(args.step_start, args.step_end),
        loss_mode=args.loss_mode,
        loss_thr=args.thr,
        loss_topk_frac=args.topk_frac,
        loss_w_fg=args.w_fg,
        loss_w_bg=args.w_bg,
        use_stress=args.use_stress,
        manifest_path=args.manifest_path,
        eval_data_dirs=args.eval_data_dirs,
        max_sims=args.max_sims
    )
    trainer.train(no_train=args.no_train)
