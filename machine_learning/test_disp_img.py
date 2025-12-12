"""Test script to visualize displacement fields from NPY files."""
import os, sys, argparse, glob
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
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
    """Load and visualize displacement field from NPY file."""
    if not os.path.exists(npy_path):
        print(f"---> Error: File not found: {npy_path}")
        return
    # Load displacement data (2, H, W)
    disp = np.load(npy_path)
    if disp.ndim != 3 or disp.shape[0] != 2:
        print(f"---> Error: Expected shape (2, H, W), got {disp.shape}")
        return
    ux, uy = disp[0], disp[1]

    # Get global min/max from last timestep in the same directory
    npy_dir = os.path.dirname(npy_path)
    min_ux, max_ux, min_uy, max_uy = get_global_displacement_range(npy_dir)
    print(f"Loaded: {npy_path}")
    print(f"  Shape: {disp.shape}")
    print(f"  u_x range: [{ux.min():.6f}, {ux.max():.6f}] (global: [{min_ux:.6f}, {max_ux:.6f}])")
    print(f"  u_y range: [{uy.min():.6f}, {uy.max():.6f}] (global: [{min_uy:.6f}, {max_uy:.6f}])")

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    # u_x with global colorbar [min_ux, max_ux]
    im0 = axes[0].imshow(ux, cmap='seismic', aspect='auto', origin='lower', vmin=min_ux, vmax=max_ux)
    axes[0].set_title(r'$u_x$', fontsize=15)
    axes[0].axis('off')
    cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.03, pad=0.01)
    cbar0.ax.tick_params(labelsize=15)
    # u_y with global colorbar [min_uy, max_uy]
    im1 = axes[1].imshow(uy, cmap='seismic', aspect='auto', origin='lower', vmin=min_uy, vmax=max_uy)
    axes[1].set_title(r'$u_y$', fontsize=15)
    axes[1].axis('off')
    cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.03, pad=0.01)
    cbar1.ax.tick_params(labelsize=15)
    # Overall title
    filename = os.path.basename(npy_path)
    sim_name = os.path.basename(os.path.dirname(npy_path))
    # fig.suptitle(f'Displacement Field: {sim_name}/{filename}', fontweight='bold', y=0.98)
    plt.tight_layout()
    # Save or show
    if output_path is None:
        output_path = npy_path.replace('.npy', '_viz.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"---> Saved: {output_path}")
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description='Visualize displacement field from NPY file')
    p.add_argument('--npy-file', type=str, 
                   default='dataset_displacement_images/sim_001/phi001510.npy',
                   help='Path to NPY file')
    p.add_argument('--output', type=str, default=None,
                   help='Output image path (default: <npy_file>_viz.png)')
    args = p.parse_args()
    visualize_displacement(args.npy_file, args.output)