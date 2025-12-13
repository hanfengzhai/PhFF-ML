"""Test script to visualize displacement fields from NPY files."""
import os, sys, argparse, glob
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.extend(['../', '../../'])
from src.data_processing import plotting_params, natural_key
plt.rcParams.update(plotting_params)


def get_global_displacement_range(npy_dir):
    """Get global min/max displacement from the last timestep in the directory."""
    npy_files = sorted(glob.glob(os.path.join(npy_dir, '*.npy')), key=natural_key)
    if not npy_files:
        return 0.0, 1.0, 0.0, 1.0
    last_file = npy_files[-1]
    disp = np.load(last_file)
    min_ux, max_ux = disp[0].min(), disp[0].max()
    min_uy, max_uy = disp[1].min(), disp[1].max()
    return min_ux, max_ux, min_uy, max_uy


def visualize_displacement(npy_path, output_path=None):
    """Load and visualize displacement field or phase field from NPY file."""
    if not os.path.exists(npy_path):
        print(f"---> Error: File not found: {npy_path}")
        return
    data = np.load(npy_path)
    
    # Handle different input shapes
    if data.ndim == 3:
        if data.shape[0] == 2:
            # Displacement field: (2, H, W)
            ux, uy = data[0], data[1]
            npy_dir = os.path.dirname(npy_path)
            min_ux, max_ux, min_uy, max_uy = get_global_displacement_range(npy_dir)
            print(f"Loaded displacement field: {npy_path}")
            print(f"  Shape: {data.shape}")
            print(f"  u_x range: [{ux.min():.6f}, {ux.max():.6f}] (global: [{min_ux:.6f}, {max_ux:.6f}])")
            print(f"  u_y range: [{uy.min():.6f}, {uy.max():.6f}] (global: [{min_uy:.6f}, {max_uy:.6f}])")
            
            fig, axes = plt.subplots(1, 2, figsize=(11, 5))
            im0 = axes[0].imshow(ux, cmap='seismic', aspect='auto', origin='lower', vmin=min_ux, vmax=max_ux)
            axes[0].set_title(r'$u_x$', fontsize=15)
            axes[0].axis('off')
            cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.03, pad=0.01)
            cbar0.ax.tick_params(labelsize=15)
            im1 = axes[1].imshow(uy, cmap='seismic', aspect='auto', origin='lower', vmin=min_uy, vmax=max_uy)
            axes[1].set_title(r'$u_y$', fontsize=15)
            axes[1].axis('off')
            cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.03, pad=0.01)
            cbar1.ax.tick_params(labelsize=15)
        elif data.shape[0] == 1:
            # Phase field: (1, H, W) -> squeeze to (H, W)
            phi = data[0]
            print(f"Loaded phase field: {npy_path}")
            print(f"  Shape: {data.shape} -> {phi.shape}")
            print(f"  Range: [{phi.min():.6f}, {phi.max():.6f}]")
            
            fig, ax = plt.subplots(1, 1, figsize=(5.5, 5))
            im = ax.imshow(phi, cmap='seismic', aspect='auto', origin='lower', vmin=0, vmax=1)
            ax.set_title('Phase Field', fontsize=15)
            ax.axis('off')
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=15)
        else:
            print(f"---> Error: Unsupported 3D shape. Expected (1, H, W) or (2, H, W), got {data.shape}")
            return
    elif data.ndim == 2:
        # Phase field: (H, W)
        phi = data
        print(f"Loaded phase field: {npy_path}")
        print(f"  Shape: {phi.shape}")
        print(f"  Range: [{phi.min():.6f}, {phi.max():.6f}]")
        
        fig, ax = plt.subplots(1, 1, figsize=(5.5, 5))
        im = ax.imshow(phi, cmap='seismic', aspect='auto', origin='lower', vmin=0, vmax=1)
        ax.set_title('Phase Field', fontsize=15)
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=15)
    else:
        print(f"---> Error: Unsupported shape. Expected (H, W), (1, H, W), or (2, H, W), got {data.shape}")
        return
    
    plt.tight_layout()
    if output_path is None:
        output_path = npy_path.replace('.npy', '_viz.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"---> Saved: {output_path}")
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description='Visualize displacement field or phase field from NPY file')
    p.add_argument('--npy-file', type=str, default='../dataset_phase_images/sim_001/phi001510.npy', help='Path to NPY file')
    p.add_argument('--output', type=str, default='figures/test_disp_img.png', help='Output image path (default: figures/test_disp_img.png)')
    args = p.parse_args()
    visualize_displacement(args.npy_file, args.output)