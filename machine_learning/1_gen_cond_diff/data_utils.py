"""Data utilities for phase field and boundary displacement datasets."""
import os, torch, numpy as np
import time
from torch.utils.data import Dataset
from pathlib import Path
try:
    from scipy.ndimage import zoom, gaussian_filter
except ImportError:
    print("scipy not available, using fallback")
    # Fallback if scipy not available
    def zoom(arr, zoom_factor, order=1):
        """Simple nearest-neighbor zoom fallback."""
        from torch.nn.functional import interpolate
        if isinstance(zoom_factor, tuple) and len(zoom_factor) > 1:
            scale = zoom_factor[1]
        else:
            scale = zoom_factor
        arr_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()
        h, w = arr_t.shape[-2:]
        new_h, new_w = int(h * scale), int(w * scale)
        resized = interpolate(arr_t, size=(new_h, new_w), mode='bilinear', align_corners=False)
        return resized.squeeze().numpy()
    def gaussian_filter(arr, sigma):
        """Fallback gaussian filter using pytorch."""
        from torch.nn.functional import conv2d
        arr_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()
        # Create Gaussian kernel
        kernel_size = int(6 * sigma) + 1
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_1d = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        kernel_1d = torch.exp(-0.5 * (kernel_1d / sigma) ** 2)
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
        filtered = conv2d(arr_t, kernel_2d, padding=kernel_size // 2)
        return filtered.squeeze().numpy()


def mean_field_upsample_sparse_measurements(sparse_values, row_indices, col_indices, 
                                            output_shape, method='bilinear'):
    """
    Upsample sparse measurements to full resolution using mean field approach.
    
    Args:
        sparse_values: (N,) measured values at sparse points
        row_indices: (N,) row coordinates
        col_indices: (N,) col coordinates  
        output_shape: (H, W) output dimensions
        method: 'bilinear' or 'nearest' interpolation method
    
    Returns:
        upsampled_map: (H, W) mean-field upsampled sparse measurements
    """
    from torch.nn.functional import interpolate
    
    H, W = output_shape
    
    # Find the grid size (assume uniform grid)
    unique_rows = np.unique(row_indices)
    unique_cols = np.unique(col_indices)
    grid_h = len(unique_rows)
    grid_w = len(unique_cols)
    
    # Create a low-resolution grid from sparse measurements
    # Map sparse points to a grid
    sparse_grid = np.zeros((grid_h, grid_w), dtype=np.float32)
    
    # Create mapping from (row, col) to grid indices
    row_map = {r: i for i, r in enumerate(sorted(unique_rows))}
    col_map = {c: i for i, c in enumerate(sorted(unique_cols))}
    
    # Fill sparse grid with measurements
    for val, r, c in zip(sparse_values, row_indices, col_indices):
        grid_i = row_map.get(r, -1)
        grid_j = col_map.get(c, -1)
        if grid_i >= 0 and grid_j >= 0:
            sparse_grid[grid_i, grid_j] = val
    
    # Upsample from grid to full resolution using bilinear interpolation
    sparse_grid_t = torch.from_numpy(sparse_grid).unsqueeze(0).unsqueeze(0).float()  # (1, 1, grid_h, grid_w)
    
    if method == 'bilinear':
        upsampled = interpolate(sparse_grid_t, size=(H, W), mode='bilinear', align_corners=False)
    else:  # nearest
        upsampled = interpolate(sparse_grid_t, size=(H, W), mode='nearest')
    
    return upsampled.squeeze().numpy()


def gaussian_upsample_sparse_measurements(sparse_values, row_indices, col_indices, 
                                          output_shape, sigma=None):
    """
    Create a Gaussian-blurred sparse measurement map.
    
    Args:
        sparse_values: (N,) measured values at sparse points
        row_indices: (N,) row coordinates
        col_indices: (N,) col coordinates  
        output_shape: (H, W) output dimensions
        sigma: Gaussian kernel std dev (defaults to ~1/10 of output size)
    
    Returns:
        sparse_map: (H, W) Gaussian-upsampled sparse measurements
    """
    H, W = output_shape
    sparse_map = np.zeros((H, W), dtype=np.float32)
    
    # Set measured points to their values
    sparse_map[row_indices, col_indices] = sparse_values
    
    # Apply Gaussian blur
    if sigma is None:
        sigma = min(H, W) * 0.05  # ~1/20 of the image size
    
    try:
        sparse_map = gaussian_filter(sparse_map, sigma)
    except NameError:
        # Fallback if scipy not available
        from torch.nn.functional import conv2d
        import torch
        sparse_map_t = torch.from_numpy(sparse_map).unsqueeze(0).unsqueeze(0).float()
        kernel_size = int(6 * sigma) + 1
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_1d = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        kernel_1d = torch.exp(-0.5 * (kernel_1d / sigma) ** 2)
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
        filtered = conv2d(sparse_map_t, kernel_2d, padding=kernel_size // 2)
        sparse_map = filtered.squeeze().numpy()
    
    return sparse_map

class PhaseFieldBoundaryDataset(Dataset):
    """Dataset for phase field φ and boundary displacement histories."""
    def __init__(self, phase_dir, boundary_dir, sim_names, image_size=128):
        self.phase_dir = phase_dir
        self.boundary_dir = boundary_dir
        self.sim_names = sim_names if isinstance(sim_names, list) else [sim_names]
        self.image_size = image_size
        self.samples = self._collect_samples()

    def _collect_samples(self):
        """Collect all (sim_name, timestep) pairs."""
        samples = []
        for sim_name in self.sim_names:
            sim_phase_dir = os.path.join(self.phase_dir, sim_name)
            if not os.path.exists(sim_phase_dir):
                continue
            phase_files = sorted([f for f in os.listdir(sim_phase_dir) if f.endswith('.npy')])
            for phase_file in phase_files:
                # Match timestep index
                timestep = phase_files.index(phase_file)
                samples.append((sim_name, timestep, phase_file))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sim_name, timestep, phase_file = self.samples[idx]

        # Load phase field φ: (1, H, W)
        phase_path = os.path.join(self.phase_dir, sim_name, phase_file)
        # Retry logic for potential race conditions with multiple DataLoader workers
        max_retries = 3
        for retry in range(max_retries):
            try:
                phi = np.load(phase_path, allow_pickle=True)  # (1, H, W) or (H, W)
                break
            except (EOFError, ValueError, OSError) as e:
                if retry == max_retries - 1:
                    raise RuntimeError(f"Failed to load phase file after {max_retries} retries: {phase_path}. Error: {e}")
                time.sleep(0.01 * (2 ** retry))  # Exponential backoff
        if phi.ndim == 2:
            phi = phi[np.newaxis, :, :]
        # Resize if needed
        if phi.shape[1] != self.image_size or phi.shape[2] != self.image_size:
            scale = self.image_size / phi.shape[1]
            phi = zoom(phi, (1, scale, scale), order=1)
        phi = torch.FloatTensor(phi)  # (1, H, W)

        # Load boundary conditions: (4, 2) = [top, bottom, left, right] x [u_x, u_y]
        boundary_path = os.path.join(self.boundary_dir, sim_name, phase_file)
        # Retry logic for potential race conditions with multiple DataLoader workers
        max_retries = 3
        for retry in range(max_retries):
            try:
                boundary = np.load(boundary_path, allow_pickle=True)  # (4, 2)
                break
            except (EOFError, ValueError, OSError) as e:
                if retry == max_retries - 1:
                    file_size = os.path.getsize(boundary_path) if os.path.exists(boundary_path) else 'N/A'
                    raise RuntimeError(f"Failed to load boundary file after {max_retries} retries: {boundary_path}. Error: {e}. File size: {file_size} bytes")
                time.sleep(0.01 * (2 ** retry))  # Exponential backoff
        boundary = torch.FloatTensor(boundary)  # (4, 2)

        return {'phi': phi,
            'boundary': boundary,
            'sim_name': sim_name,
            'timestep': timestep}

class SequentialBoundaryDataset(Dataset):
    """Dataset that provides boundary displacement histories for forward model training."""
    def __init__(self, phase_dir, boundary_dir, sim_names, seq_len=10, image_size=128):
        self.phase_dir = phase_dir
        self.boundary_dir = boundary_dir
        self.sim_names = sim_names if isinstance(sim_names, list) else [sim_names]
        self.seq_len = seq_len
        self.image_size = image_size
        self.samples = self._collect_sequences()

    def _collect_sequences(self):
        """Collect sequences of (sim_name, start_timestep) where we have seq_len consecutive frames."""
        sequences = []
        for sim_name in self.sim_names:
            sim_phase_dir = os.path.join(self.phase_dir, sim_name)
            sim_boundary_dir = os.path.join(self.boundary_dir, sim_name)
            if not os.path.exists(sim_phase_dir) or not os.path.exists(sim_boundary_dir):
                continue
            phase_files = sorted([f for f in os.listdir(sim_phase_dir) if f.endswith('.npy')])
            # For each starting point where we have seq_len frames
            for start_idx in range(len(phase_files) - self.seq_len + 1):
                sequences.append((sim_name, start_idx))
        return sequences

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sim_name, start_idx = self.samples[idx]
        # Load phase field at first timestep
        sim_phase_dir = os.path.join(self.phase_dir, sim_name)
        phase_files = sorted([f for f in os.listdir(sim_phase_dir) if f.endswith('.npy')])
        phase_path = os.path.join(self.phase_dir, sim_name, phase_files[start_idx])
        # Retry logic for potential race conditions with multiple DataLoader workers
        max_retries = 3
        for retry in range(max_retries):
            try:
                phi = np.load(phase_path, allow_pickle=True)
                break
            except (EOFError, ValueError, OSError) as e:
                if retry == max_retries - 1:
                    raise RuntimeError(f"Failed to load phase file after {max_retries} retries: {phase_path}. Error: {e}")
                time.sleep(0.01 * (2 ** retry))  # Exponential backoff
        if phi.ndim == 2:
            phi = phi[np.newaxis, :, :]
        if phi.shape[1] != self.image_size:
            scale = self.image_size / phi.shape[1]
            phi = zoom(phi, (1, scale, scale), order=1)
        phi = torch.FloatTensor(phi)  # (1, H, W)

        # Load boundary history: (seq_len, 4, 2)
        boundary_files = sorted([f for f in os.listdir(os.path.join(self.boundary_dir, sim_name)) if f.endswith('.npy')])
        boundary_history = []
        for i in range(self.seq_len):
            boundary_path = os.path.join(self.boundary_dir, sim_name, boundary_files[start_idx + i])
            # Retry logic for potential race conditions with multiple DataLoader workers
            max_retries = 3
            for retry in range(max_retries):
                try:
                    boundary = np.load(boundary_path, allow_pickle=True)  # (4, 2)
                    break
                except (EOFError, ValueError, OSError) as e:
                    if retry == max_retries - 1:
                        file_size = os.path.getsize(boundary_path) if os.path.exists(boundary_path) else 'N/A'
                        raise RuntimeError(f"Failed to load boundary file after {max_retries} retries: {boundary_path}. Error: {e}. File size: {file_size} bytes")
                    time.sleep(0.01 * (2 ** retry))  # Exponential backoff
            boundary_history.append(boundary)
        boundary_history = np.array(boundary_history)  # (seq_len, 4, 2)
        boundary_history = torch.FloatTensor(boundary_history)  # (seq_len, 4, 2)

        return {'phi': phi, 'boundary_history': boundary_history}

def collate_fn(batch):
    """Custom collate function."""
    phi = torch.stack([item['phi'] for item in batch])
    boundary = torch.stack([item['boundary'] for item in batch])
    return {'phi': phi, 'boundary': boundary}