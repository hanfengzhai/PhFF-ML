"""Data utilities for phase field and boundary displacement datasets."""
import os, torch, numpy as np
from torch.utils.data import Dataset
from pathlib import Path
try:
    from scipy.ndimage import zoom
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
        phi = np.load(phase_path)  # (1, H, W) or (H, W)
        if phi.ndim == 2:
            phi = phi[np.newaxis, :, :]
        # Resize if needed
        if phi.shape[1] != self.image_size or phi.shape[2] != self.image_size:
            scale = self.image_size / phi.shape[1]
            phi = zoom(phi, (1, scale, scale), order=1)
        phi = torch.FloatTensor(phi)  # (1, H, W)

        # Load boundary conditions: (4, 2) = [top, bottom, left, right] x [u_x, u_y]
        boundary_path = os.path.join(self.boundary_dir, sim_name, phase_file)
        boundary = np.load(boundary_path)  # (4, 2)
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
        phi = np.load(phase_path)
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
            boundary = np.load(boundary_path)  # (4, 2)
            boundary_history.append(boundary)
        boundary_history = np.array(boundary_history)  # (seq_len, 4, 2)
        boundary_history = torch.FloatTensor(boundary_history)  # (seq_len, 4, 2)

        return {'phi': phi, 'boundary_history': boundary_history}

def collate_fn(batch):
    """Custom collate function."""
    phi = torch.stack([item['phi'] for item in batch])
    boundary = torch.stack([item['boundary'] for item in batch])
    return {'phi': phi, 'boundary': boundary}