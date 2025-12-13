"""Plot mean field upsampling process: sparse measurements → mean-field upsampled field."""
import os, sys, argparse, numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.extend(['../', '../../'])
# Import from 1_gen_cond_diff - can't use standard import due to numeric prefix
import importlib.util
_ml_dir = os.path.dirname(os.path.dirname(__file__))
_data_utils_path = os.path.join(_ml_dir, "1_gen_cond_diff", "data_utils.py")
_data_utils_spec = importlib.util.spec_from_file_location("data_utils", _data_utils_path)
data_utils = importlib.util.module_from_spec(_data_utils_spec)
_data_utils_spec.loader.exec_module(data_utils)
mean_field_upsample_sparse_measurements = data_utils.mean_field_upsample_sparse_measurements
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

class MeanFieldPlotter:
    def __init__(self, phase_dir, sim_name, timestep=0, num_measurements=100, 
                 sparse_method='grid', seed=42):
        self.phase_dir = phase_dir
        self.sim_name = sim_name
        self.timestep = timestep
        self.num_measurements = num_measurements
        self.sparse_method = sparse_method
        self.seed = seed
        self.phi = None
        self.sparse_indices = None
        self.sparse_values = None
        self.sparse_map = None

    def load_phase_field(self):
        sim_phase_dir = os.path.join(self.phase_dir, self.sim_name)
        if not os.path.exists(sim_phase_dir):
            raise FileNotFoundError(f"Phase directory not found: {sim_phase_dir}")
        phase_files = sorted([f for f in os.listdir(sim_phase_dir) if f.endswith('.npy')])
        if self.timestep >= len(phase_files):
            self.timestep = 0
        phase_path = os.path.join(sim_phase_dir, phase_files[self.timestep])
        phi = np.load(phase_path)
        if phi.ndim == 3:
            phi = phi[0]
        elif phi.ndim == 1:
            raise ValueError("Unexpected 1D array shape")
        if phi.shape[0] != 128 or phi.shape[1] != 128:
            try:
                from scipy.ndimage import zoom
                scale = 128 / phi.shape[0]
                phi = zoom(phi, scale, order=1)
            except ImportError:
                import torch
                from torch.nn.functional import interpolate
                phi_t = torch.from_numpy(phi).unsqueeze(0).unsqueeze(0).float()
                phi_t = interpolate(phi_t, size=(128, 128), mode='bilinear', align_corners=False)
                phi = phi_t.squeeze().numpy()
        self.phi = phi

    def generate_sparse_measurements(self):
        if self.seed is not None:
            np.random.seed(self.seed)
        H, W = self.phi.shape
        if self.sparse_method == 'grid':
            grid_size = int(np.sqrt(self.num_measurements))
            y_coords = np.linspace(0, H-1, grid_size, dtype=int)
            x_coords = np.linspace(0, W-1, grid_size, dtype=int)
            X, Y = np.meshgrid(x_coords, y_coords)
            row_indices = Y.ravel()
            col_indices = X.ravel()
        else:
            flat_indices = np.random.choice(H * W, size=self.num_measurements, replace=False)
            row_indices = flat_indices // W
            col_indices = flat_indices % W
        self.sparse_indices = (row_indices, col_indices)
        self.sparse_values = self.phi[row_indices, col_indices]

    def apply_mean_field_upsampling(self):
        row_indices, col_indices = self.sparse_indices
        self.sparse_map = mean_field_upsample_sparse_measurements(
            self.sparse_values, row_indices, col_indices,
            output_shape=self.phi.shape, method='bilinear')

    def plot(self, output_path):
        row_indices, col_indices = self.sparse_indices
        vmin, vmax = 0, 1
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax in axes:
            ax.axis('off')
        im0 = axes[0].imshow(self.phi, cmap='seismic', vmin=vmin, vmax=vmax, origin='lower')
        axes[0].scatter(col_indices, row_indices, c='gray', s=30, edgecolors='black',
                       linewidths=0.5, marker='o', label=f'{len(row_indices)} measurements', zorder=10)
        axes[0].set_title(f'Original Phase Field\nwith Sparse Measurements', fontsize=15)
        axes[0].legend(loc='upper right', fontsize=15)
        cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
        cbar0.ax.tick_params(labelsize=15)
        scatter1 = axes[1].scatter(col_indices, row_indices, c=self.sparse_values, cmap='seismic',
                                   s=150, edgecolors='black', linewidths=1.0, marker='o',
                                   vmin=vmin, vmax=vmax, zorder=10)
        axes[1].set_xlim(0, self.phi.shape[1])
        axes[1].set_ylim(0, self.phi.shape[0])
        axes[1].set_title(f'Sparse Measurements\n({len(row_indices)} points)', fontsize=15)
        cbar1 = plt.colorbar(scatter1, ax=axes[1], fraction=0.046, pad=0.04)
        cbar1.ax.tick_params(labelsize=15)
        im2 = axes[2].imshow(self.sparse_map, cmap='seismic', vmin=vmin, vmax=vmax, origin='lower')
        axes[2].set_title(f'Low-Res Input (Mean Field)', fontsize=15)
        cbar2 = plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        cbar2.ax.tick_params(labelsize=15)
        plt.tight_layout()
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()

    def run(self, output_path):
        with tqdm(total=3, desc='Processing') as pbar:
            pbar.set_description('Loading phase field')
            self.load_phase_field()
            pbar.update(1)
            pbar.set_description('Generating sparse measurements')
            self.generate_sparse_measurements()
            pbar.update(1)
            pbar.set_description('Applying mean field upsampling')
            self.apply_mean_field_upsampling()
            pbar.update(1)
        self.plot(output_path)
        print(f"✓ Saved: {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot mean field upsampling process')
    parser.add_argument('--phase-dir', type=str, required=True)
    parser.add_argument('--sim-name', type=str, default='sim_001')
    parser.add_argument('--timestep', type=int, default=0)
    parser.add_argument('--num-measurements', type=int, default=100)
    parser.add_argument('--sparse-method', type=str, default='grid', choices=['grid', 'random'])
    parser.add_argument('--output', type=str, default='mean_field_upsampling.png')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    plotter = MeanFieldPlotter(
        args.phase_dir, args.sim_name, args.timestep, args.num_measurements,
        args.sparse_method, args.seed)
    plotter.run(args.output)