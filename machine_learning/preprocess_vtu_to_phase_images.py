import os, sys, argparse
import meshio, numpy as np
from pathlib import Path
from scipy.interpolate import griddata
import matplotlib.tri as mtri

def extract_phase_and_boundaries(vtu_path, image_size=128):
    """
    Extract phase field and boundary displacement values from VTU file.
    
    Returns:
        phase_img: (1, H, W) - phase field image
        boundary_disp: (4, 2) - boundary displacements [top, bottom, left, right] x [u_x, u_y]
    """
    mesh = meshio.read(vtu_path)
    points = mesh.points[:, :2]  # (N, 2)
    
    # Extract phase field (phi)
    if 'phi' in mesh.point_data:
        phi = mesh.point_data['phi'].ravel()  # Flatten to 1D
    elif 'f_32' in mesh.point_data:
        phi = mesh.point_data['f_32'].ravel()  # Flatten to 1D
    else:
        raise ValueError(f"No phase field data found in {vtu_path}")
    
    # Extract displacement field (if available)
    if 'displacement' in mesh.point_data:
        displacement = mesh.point_data['displacement'][:, :2]  # (N, 2) - [u_x, u_y]
    elif 'u' in mesh.point_data:
        u_data = mesh.point_data['u']
        if u_data.ndim == 1:
            displacement = np.zeros((len(u_data), 2))
            displacement[:, 0] = u_data
        else:
            displacement = u_data[:, :2]
    else:
        # No displacement data, use zeros
        displacement = np.zeros((len(points), 2))
    
    # Convert phase field to image using matplotlib triangulation
    x, y = points[:, 0], points[:, 1]
    
    # Validate data consistency
    if len(phi) != len(points):
        raise ValueError(f"Phase field length ({len(phi)}) doesn't match points ({len(points)})")
    
    # Create regular grid
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    xi = np.linspace(x_min, x_max, image_size)
    yi = np.linspace(y_min, y_max, image_size)
    xi_grid, yi_grid = np.meshgrid(xi, yi)
    
    # Triangulation for phase field - use griddata for robustness
    phi_grid = griddata(points, phi, (xi_grid, yi_grid), method='linear', fill_value=0.0)
    
    # Handle NaN values (outside domain)
    phi_grid = np.nan_to_num(phi_grid, nan=0.0)
    
    # Extract boundary displacement values
    # Define boundary tolerance
    tol = (x_max - x_min) * 0.02
    
    # Find boundary points
    top_mask = np.abs(y - y_max) < tol
    bottom_mask = np.abs(y - y_min) < tol
    left_mask = np.abs(x - x_min) < tol
    right_mask = np.abs(x - x_max) < tol
    
    # Average displacement on each boundary
    def avg_boundary(mask):
        if np.any(mask):
            return displacement[mask].mean(axis=0)  # [u_x, u_y]
        return np.zeros(2)
    boundary_disp = np.array([
        avg_boundary(top_mask),     # [0]: top
        avg_boundary(bottom_mask),  # [1]: bottom
        avg_boundary(left_mask),    # [2]: left
        avg_boundary(right_mask),   # [3]: right
    ])  # Shape: (4, 2)
    phase_img = phi_grid[np.newaxis, :, :]  # (1, H, W)
    return phase_img, boundary_disp


def process_simulation(sim_dir, output_phase_dir, output_boundary_dir, image_size=128):
    """Process all VTU files in a simulation directory."""
    sim_name = os.path.basename(sim_dir)
    vtu_files = sorted([f for f in os.listdir(sim_dir) if f.endswith('.vtu')])
    if not vtu_files:
        print(f"No VTU files found in {sim_dir}")
        return 0
    
    # Create output directories
    phase_sim_dir = os.path.join(output_phase_dir, sim_name)
    boundary_sim_dir = os.path.join(output_boundary_dir, sim_name)
    os.makedirs(phase_sim_dir, exist_ok=True)
    os.makedirs(boundary_sim_dir, exist_ok=True)
    print(f"Processing {sim_name}: {len(vtu_files)} files...")
    for vtu_file in vtu_files:
        vtu_path = os.path.join(sim_dir, vtu_file)
        base_name = os.path.splitext(vtu_file)[0]
        try:
            phase_img, boundary_disp = extract_phase_and_boundaries(vtu_path, image_size)
            # Save phase image
            phase_out = os.path.join(phase_sim_dir, f"{base_name}.npy")
            np.save(phase_out, phase_img.astype(np.float32))
            # Save boundary displacements
            boundary_out = os.path.join(boundary_sim_dir, f"{base_name}.npy")
            np.save(boundary_out, boundary_disp.astype(np.float32))
        except Exception as e:
            print(f"Error processing {vtu_file}: {e}")
            continue
    print(f"  Saved to {phase_sim_dir} and {boundary_sim_dir}")
    return len(vtu_files)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocess VTU files to phase field images and boundary conditions")
    parser.add_argument('--dataset-root', type=str, required=True,
                        help='Root directory containing simulation folders (e.g., sim_001, sim_002)')
    parser.add_argument('--output-phase-dir', type=str, default='dataset_phase_images',
                        help='Output directory for phase field images')
    parser.add_argument('--output-boundary-dir', type=str, default='dataset_boundary_conditions',
                        help='Output directory for boundary displacement data')
    parser.add_argument('--image-size', type=int, default=128,
                        help='Output image size (default: 128)')
    parser.add_argument('--sims', nargs='+', default=None,
                        help='Specific simulation folders to process (e.g., sim_001 sim_002)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.dataset_root):
        print(f"Error: Dataset root not found: {args.dataset_root}")
        sys.exit(1)
    
    # Find simulation directories
    if args.sims:
        sim_dirs = [os.path.join(args.dataset_root, s) for s in args.sims]
    else:
        sim_dirs = sorted([os.path.join(args.dataset_root, d) 
                          for d in os.listdir(args.dataset_root)
                          if os.path.isdir(os.path.join(args.dataset_root, d)) and d.startswith('sim_')])
    
    if not sim_dirs:
        print(f"No simulation directories found in {args.dataset_root}")
        sys.exit(1)
    
    print(f"Found {len(sim_dirs)} simulation directories")
    print(f"Output phase images: {args.output_phase_dir}")
    print(f"Output boundary conditions: {args.output_boundary_dir}")
    print(f"Image size: {args.image_size}x{args.image_size}")
    print("-" * 60)
    
    total_files = 0
    for sim_dir in sim_dirs:
        if os.path.exists(sim_dir):
            total_files += process_simulation(sim_dir, args.output_phase_dir, 
                                             args.output_boundary_dir, args.image_size)
    
    print("-" * 60)
    print(f"Preprocessing complete! Processed {total_files} total files.")
    print(f"Phase images saved to: {args.output_phase_dir}")
    print(f"Boundary conditions saved to: {args.output_boundary_dir}")