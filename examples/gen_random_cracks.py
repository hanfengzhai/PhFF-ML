"""Generate random cracks in a 2D phase field fracture simulation."""
import numpy as np, os, sys, argparse, glob, re
from types import SimpleNamespace
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from dolfin import *
from mshr import *
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.frac_mech_utils import PhaseFieldFracture2D
try:
    import meshio
except ImportError:
    meshio = None
try:
    import imageio
except ImportError:
    imageio = None
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None
try:
    from scipy.ndimage import zoom
except ImportError:
    zoom = None
set_log_level(LogLevel.ERROR)

plotting_params = {"font.family": "serif", "font.serif": ["Libertinus Serif"],
                   "mathtext.fontset": "cm", "xtick.labelsize": 15, "ytick.labelsize": 15,
                   "axes.labelsize": 15, "legend.fontsize": 15}
plt.rcParams.update(plotting_params)


class RandomCrackGenerator:
    """Generate and simulate random crack configurations for phase field fracture."""
    @staticmethod
    def create_crack_function(crack_params, crack_width):
        """Create function defining a crack as a thin line segment."""
        cx, cy = crack_params['center']
        length, angle = crack_params['length'], crack_params['angle']
        half_len, half_width = length / 2.0, crack_width / 2.0
        cos_neg_angle, sin_neg_angle = np.cos(-angle), np.sin(-angle)

        def crack_func(x):
            px, py = x[0] - cx, x[1] - cy
            px_rot = px * cos_neg_angle - py * sin_neg_angle
            py_rot = px * sin_neg_angle + py * cos_neg_angle
            return abs(px_rot) <= half_len and abs(py_rot) <= half_width
        return crack_func

    @staticmethod
    def generate_cracks(num_cracks, domain_bounds, min_length, max_length,
                        min_dist_from_boundary, crack_width, seed=None):
        """Generate random crack parameters."""
        if seed is not None:
            np.random.seed(seed)
        if num_cracks is None:
            num_cracks = np.random.randint(5, 11)

        x_min, x_max, y_min, y_max = domain_bounds
        inner_x_min = x_min + min_dist_from_boundary
        inner_x_max = x_max - min_dist_from_boundary
        inner_y_min = y_min + min_dist_from_boundary
        inner_y_max = y_max - min_dist_from_boundary

        cracks, max_attempts = [], 1000
        for i in range(num_cracks):
            attempts, valid, crack_params = 0, False, None
            while not valid and attempts < max_attempts:
                cx = np.random.uniform(inner_x_min, inner_x_max)
                cy = np.random.uniform(inner_y_min, inner_y_max)
                length = np.random.uniform(min_length, max_length)
                angle = np.random.uniform(0, 2 * np.pi)

                half_len = length / 2.0
                dx, dy = np.cos(angle) * half_len, np.sin(angle) * half_len
                x1, y1 = cx - dx, cy - dy
                x2, y2 = cx + dx, cy + dy

                if (x_min + min_dist_from_boundary <= x1 <= x_max - min_dist_from_boundary and
                    x_min + min_dist_from_boundary <= x2 <= x_max - min_dist_from_boundary and
                    y_min + min_dist_from_boundary <= y1 <= y_max - min_dist_from_boundary and
                    y_min + min_dist_from_boundary <= y2 <= y_max - min_dist_from_boundary):
                    valid = True
                    crack_params = {'center': (cx, cy), 'length': length, 'angle': angle}
                attempts += 1

            if valid and crack_params is not None:
                cracks.append(crack_params)
            else:
                tqdm.write(f"Warning: Could not place crack {i+1} after {max_attempts} attempts. Skipping.")
        return cracks

    @staticmethod
    def create_phase_field(mesh, precrack_functions, V):
        """Create initial phase field with phi=1 on cracks and phi=0 elsewhere."""
        phi_init = Function(V)
        phi_init.vector()[:] = 0.0

        BCs_phi = [DirichletBC(V, Constant(1.0), precrack_func) for precrack_func in precrack_functions]
        for bc in BCs_phi:
            bc.apply(phi_init.vector())

        phi_vals = phi_init.vector()[:]
        num_crack_vertices = np.sum(phi_vals > 0.5)
        total_vertices = len(phi_vals)
        crack_percentage = 100.0 * num_crack_vertices / total_vertices if total_vertices > 0 else 0.0
        tqdm.write(f"    Set phi=1 on {num_crack_vertices}/{total_vertices} vertices ({crack_percentage:.2f}%)")
        return phi_init

    @staticmethod
    def plot_phase_field(mesh, phi_func, output_path, title='Phase Field', vmin=0.0, vmax=1.0, cmap='seismic', dpi=200):
        """Plot phase field as a contour plot."""
        coords = mesh.coordinates()
        x, y = coords[:, 0], coords[:, 1]
        phi_values = phi_func.compute_vertex_values(mesh)

        cells = mesh.cells()
        triang = Triangulation(x, y, cells)
        fig, ax = plt.subplots(figsize=(6, 6))

        levels = np.linspace(vmin, vmax, 21)
        contourf = ax.tricontourf(triang, phi_values, levels=levels, cmap=cmap, vmin=vmin, vmax=vmax, extend='both')
        contour = ax.tricontour(triang, phi_values, levels=levels[::5], colors='black', linewidths=0.3, alpha=0.2)

        cbar = plt.colorbar(contourf, ax=ax, shrink=0.8, pad=0.05)
        cbar.set_label(r'Phase field $\phi$', fontsize=15)
        cbar.ax.tick_params(labelsize=15)

        ax.set_xlabel(r'$x$', fontsize=15)
        ax.set_ylabel(r'$y$', fontsize=15)
        ax.set_title(title, fontsize=15, pad=15)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.15, linestyle='--', linewidth=0.25)

        margin = 0.02
        ax.set_xlim(x.min() - margin, x.max() + margin)
        ax.set_ylim(y.min() - margin, y.max() + margin)

        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        tqdm.write(f"    Saved contour plot: {output_path} (dpi={dpi})")

    @staticmethod
    def plot_initial_phase_field(mesh, precrack_functions, V, output_dir, prefix='initial_phase_field', dpi=200):
        """Plot and save the initial phase field configuration."""
        phi_init = RandomCrackGenerator.create_phase_field(mesh, precrack_functions, V)
        output_path = os.path.join(output_dir, f'{prefix}.png')
        RandomCrackGenerator.plot_phase_field(mesh, phi_init, output_path, title='Initial Phase Field (Precracks)', cmap='seismic', dpi=dpi)

    @staticmethod
    def natural_key(s):
        """Natural sorting key for file names."""
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]

    @staticmethod
    def resize_grid(grid, target_h=256, target_w=256):
        """Resize grid to target dimensions using interpolation."""
        H, W = grid.shape
        if H == target_h and W == target_w:
            return grid
        if zoom is not None:
            zoom_h = target_h / H
            zoom_w = target_w / W
            resized = zoom(grid, (zoom_h, zoom_w), order=1, prefilter=False)
            return resized.astype(np.float32)
        elif torch is not None and F is not None:
            grid_t = torch.from_numpy(grid).unsqueeze(0).unsqueeze(0)
            resized_t = F.interpolate(grid_t, size=(target_h, target_w), mode='bilinear', align_corners=False)
            return resized_t.squeeze().cpu().numpy().astype(np.float32)
        else:
            indices_h = np.linspace(0, H - 1, target_h).astype(np.int32)
            indices_w = np.linspace(0, W - 1, target_w).astype(np.int32)
            return grid[np.ix_(indices_h, indices_w)].astype(np.float32)

    @staticmethod
    def read_vtu_to_grid(vtu_path, target_size=(256, 256)):
        """Read VTU file and return as 2D grid array, directly sampled to target_size."""
        if meshio is None:
            raise ImportError("meshio required to read VTU files")
        m = meshio.read(vtu_path)
        pts = m.points[:, :2]
        if not m.point_data:
            raise RuntimeError(f"No point_data in {vtu_path}")
        key = next(k for k, v in m.point_data.items() if v.ndim in (1, 2))
        vals = m.point_data[key]
        vals = vals[:, 0] if (vals.ndim == 2 and vals.shape[1] == 1) else vals.ravel()
        x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
        y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
        target_h, target_w = target_size
        grid = np.zeros((target_h, target_w), dtype=np.float32)
        x_range = x_max - x_min if x_max > x_min else 1.0
        y_range = y_max - y_min if y_max > y_min else 1.0
        x_scale = (target_w - 1) / x_range
        y_scale = (target_h - 1) / y_range
        for p, (x, y) in enumerate(pts):
            x_idx = int(np.clip((x - x_min) * x_scale, 0, target_w - 1))
            y_idx = int(np.clip((y - y_min) * y_scale, 0, target_h - 1))
            grid[y_idx, x_idx] = vals[p]
        return grid

    @staticmethod
    def plot_phase_field_grid(grid_data, output_path, title='Phase Field', vmin=0.0, vmax=1.0, cmap='seismic', dpi=200):
        """Plot phase field from 2D grid array."""
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(grid_data, cmap=cmap, vmin=vmin, vmax=vmax, origin='lower', aspect='equal', interpolation='bilinear')
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.05)
        cbar.set_label(r'Phase field $\phi$', fontsize=15)
        cbar.ax.tick_params(labelsize=15)
        ax.set_xlabel(r'$x$', fontsize=15)
        ax.set_ylabel(r'$y$', fontsize=15)
        ax.set_title(title, fontsize=15, pad=15)
        ax.grid(True, alpha=0.15, linestyle='--', linewidth=0.25)
        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close()

    @classmethod
    def generate_frame_plots(cls, output_dir, frames_dir='frames', dpi=200):
        """Generate PNG plots from VTU files for all simulation steps."""
        vtu_pattern = os.path.join(output_dir, 'phi*.vtu')
        vtu_files = sorted(glob.glob(vtu_pattern), key=cls.natural_key)
        if not vtu_files:
            tqdm.write(f"  Warning: No VTU files found in {output_dir}")
            return []
        frames_output_dir = os.path.join(output_dir, frames_dir)
        os.makedirs(frames_output_dir, exist_ok=True)
        tqdm.write(f"  Generating {len(vtu_files)} frame plots...")
        for idx, vtu_path in enumerate(tqdm(vtu_files, desc="  Plotting frames", leave=False)):
            try:
                grid_data = cls.read_vtu_to_grid(vtu_path)
                frame_path = os.path.join(frames_output_dir, f'frame_{idx:05d}.png')
                cls.plot_phase_field_grid(grid_data, frame_path, title=f'Phase Field Evolution (Step {idx})', cmap='seismic', dpi=dpi)
            except Exception as e:
                tqdm.write(f"  Warning: Failed to plot frame {idx}: {e}")
                continue
        tqdm.write(f"  ✓ Generated {len(vtu_files)} frame plots in {frames_output_dir}")
        return vtu_files

    @classmethod
    def create_video_from_frames(cls, frames_dir, output_path, fps=10):
        """Create video from PNG frames."""
        if imageio is None:
            tqdm.write(f"  Warning: imageio not available, skipping video creation")
            return
        png_files = sorted(glob.glob(os.path.join(frames_dir, 'frame_*.png')), key=cls.natural_key)
        if not png_files:
            tqdm.write(f"  Warning: No PNG frames found in {frames_dir}")
            return
        tqdm.write(f"  Creating video from {len(png_files)} frames...")
        try:
            with imageio.get_writer(output_path, fps=fps) as writer:
                for png_file in tqdm(png_files, desc="  Writing video", leave=False):
                    image = imageio.imread(png_file)
                    writer.append_data(image)
            tqdm.write(f"  ✓ Created video: {output_path}")
        except Exception as e:
            tqdm.write(f"  Warning: Failed to create video: {e}")

    @classmethod
    def has_valid_vtu_files(cls, output_dir):
        """Check if output directory has valid VTU files."""
        vtu_pattern = os.path.join(output_dir, 'phi*.vtu')
        vtu_files = glob.glob(vtu_pattern)
        return len(vtu_files) > 0

    @staticmethod
    def plot_force_disp_from_file(output_dir, keyword='random_cracks', dpi=300):
        """Plot force-displacement curve from existing ForcevsDisp.txt file."""
        force_disp_file = os.path.join(output_dir, 'ForcevsDisp.txt')
        if not os.path.exists(force_disp_file):
            tqdm.write(f"  Warning: ForcevsDisp.txt not found in {output_dir}")
            return
        try:
            force_disp = np.loadtxt(force_disp_file)
            if force_disp.size == 0:
                tqdm.write(f"  Warning: ForcevsDisp.txt is empty")
                return
            if force_disp.ndim == 1:
                force_disp = force_disp.reshape(1, -1)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot(force_disp[:, 0], force_disp[:, 1], 'k-', lw=2)
            ax.set_xlabel(r'Displacement', fontsize=15)
            ax.set_ylabel(r'Force', fontsize=15)
            ax.ticklabel_format(style='scientific', axis='x', scilimits=(0, 0))
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            output_path = os.path.join(output_dir, f'ForcevsDisp_{keyword}.png')
            plt.savefig(output_path, dpi=dpi, transparent=False, bbox_inches='tight', facecolor='white')
            plt.close()
            tqdm.write(f"  ✓ Replotted force-displacement curve: {output_path}")
        except Exception as e:
            tqdm.write(f"  Warning: Failed to plot force-displacement curve: {e}")
            import traceback
            traceback.print_exc()

    @classmethod
    def convert_vtu_to_data(cls, output_dir, output_file='phase_evolution.npz'):
        """Convert VTU files to 4D numpy array (time x height x width) and save as NPZ/PTH."""
        vtu_pattern = os.path.join(output_dir, 'phi*.vtu')
        vtu_files = sorted(glob.glob(vtu_pattern), key=cls.natural_key)
        if not vtu_files:
            tqdm.write(f"  Warning: No VTU files found in {output_dir}")
            return
        tqdm.write(f"  Converting {len(vtu_files)} VTU files to data format...")
        try:
            frames = []
            for vtu_path in tqdm(vtu_files, desc="  Reading VTU files", leave=False):
                grid = cls.read_vtu_to_grid(vtu_path, target_size=(256, 256))
                frames.append(grid)
            if not frames:
                tqdm.write(f"  Warning: No frames loaded")
                return
            data_array = np.stack(frames, axis=0).astype(np.float32)
            H, W = data_array.shape[1], data_array.shape[2]
            tqdm.write(f"  Data shape: {data_array.shape} (time={len(frames)}, height={H}, width={W})")
            output_path = os.path.join(output_dir, output_file)
            np.savez_compressed(output_path, phase_field=data_array)
            npz_size = os.path.getsize(output_path)
            npz_size_mb = npz_size / (1024 * 1024)
            tqdm.write(f"  ✓ Saved data as NPZ: {output_path} ({npz_size_mb:.2f} MB)")
            if torch is not None:
                pth_path = os.path.join(output_dir, output_file.replace('.npz', '.pth'))
                torch_data = torch.from_numpy(data_array)
                torch.save(torch_data, pth_path)
                pth_size = os.path.getsize(pth_path)
                pth_size_mb = pth_size / (1024 * 1024)
                tqdm.write(f"  ✓ Saved data as PTH: {pth_path} ({pth_size_mb:.2f} MB)")
        except Exception as e:
            tqdm.write(f"  Warning: Failed to convert VTU to data: {e}")
            import traceback
            traceback.print_exc()

    @classmethod
    def run(cls, args):
        """Main execution method."""
        domain_bounds = (-0.5, 0.5, -0.5, 0.5)
        domain_size = 1.0

        if args.crack_width is None:
            cell_size = domain_size / args.mesh_cells
            args.crack_width = 2.5 * cell_size
            tqdm.write(f"Auto-calculated crack width: {args.crack_width:.6f} (based on mesh resolution)")

        tqdm.write("="*70)
        tqdm.write("Random Crack Generation - Phase Field Fracture Simulation")
        tqdm.write("="*70)
        tqdm.write(f"Domain: [{domain_bounds[0]}, {domain_bounds[1]}] x [{domain_bounds[2]}, {domain_bounds[3]}]")
        tqdm.write(f"Mesh cells: {args.mesh_cells} per dimension")
        tqdm.write(f"Mesh cell size: ~{domain_size/args.mesh_cells:.6f}")
        tqdm.write(f"Crack width: {args.crack_width:.6f} ({args.crack_width/(domain_size/args.mesh_cells):.1f}x mesh cell size)")
        tqdm.write(f"Number of configurations: {args.num_configs}")
        tqdm.write("="*70)

        base_output_dir = args.output_dir
        os.makedirs(base_output_dir, exist_ok=True)

        tqdm.write("\nGenerating mesh...")
        mesh = generate_mesh(Rectangle(Point(domain_bounds[0], domain_bounds[2]), Point(domain_bounds[1], domain_bounds[3])), args.mesh_cells)
        V = FunctionSpace(mesh, 'CG', 1)
        W = VectorFunctionSpace(mesh, 'CG', 1)
        WW = FunctionSpace(mesh, 'DG', 0)

        all_configs = []

        tqdm.write("\n" + "="*70)
        tqdm.write("PHASE 1: Generating all configurations and saving initial phase fields")
        tqdm.write("="*70)

        for config_idx in tqdm(range(args.num_configs), desc="Generating configurations"):
            try:
                config_seed = args.random_seed + config_idx if args.random_seed is not None else None
                config_output_dir = os.path.join(base_output_dir, f'config_{config_idx+1:03d}') if args.num_configs > 1 else base_output_dir
                os.makedirs(config_output_dir, exist_ok=True)

                cracks = cls.generate_cracks(args.num_cracks, domain_bounds, args.min_crack_length, args.max_crack_length,
                                             args.min_boundary_dist, args.crack_width, seed=config_seed)
                tqdm.write(f"  ✓ Generated {len(cracks)} cracks")

                if len(cracks) == 0:
                    tqdm.write(f"  WARNING: No cracks were generated for configuration {config_idx + 1}. Skipping.")
                    continue

                for i, crack in enumerate(cracks, 1):
                    cx, cy = crack['center']
                    angle_deg = np.degrees(crack['angle'])
                    tqdm.write(f"    Crack {i}: center=({cx:.3f}, {cy:.3f}), length={crack['length']:.3f}, angle={angle_deg:.1f}°")

                precrack_functions = [cls.create_crack_function(crack_params, args.crack_width) for crack_params in cracks]
                tqdm.write(f"  Creating precrack functions...")

                all_configs.append({'idx': config_idx + 1, 'cracks': cracks, 'precrack_functions': precrack_functions, 'output_dir': config_output_dir})

                if args.plot_initial:
                    try:
                        prefix = f'initial_phase_field_{config_idx+1:03d}' if args.num_configs > 1 else 'initial_phase_field'
                        cls.plot_initial_phase_field(mesh, precrack_functions, V, config_output_dir, prefix=prefix, dpi=args.plot_dpi)
                        plot_path = os.path.join(config_output_dir, f'{prefix}.png')
                        if os.path.exists(plot_path):
                            file_size = os.path.getsize(plot_path) / 1024
                            tqdm.write(f"  ✓ Saved initial phase field plot: {plot_path} ({file_size:.1f} KB)")
                        else:
                            tqdm.write(f"  ✗ ERROR: Plot file not found at {plot_path}")
                    except Exception as e:
                        tqdm.write(f"  ✗ ERROR: Failed to plot initial phase field for config {config_idx + 1}: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    tqdm.write(f"  (Skipping initial plot - plot_initial=False)")

            except Exception as e:
                tqdm.write(f"  ✗ ERROR: Failed to process configuration {config_idx + 1}: {e}")
                import traceback
                traceback.print_exc()
                continue

        tqdm.write("\n" + "="*70)
        tqdm.write(f"✓ PHASE 1 COMPLETE: Processed {len(all_configs)} configurations")
        if args.plot_initial:
            saved_plots = 0
            for config_data in all_configs:
                config_idx = config_data['idx']
                config_output_dir = config_data['output_dir']
                prefix = f'initial_phase_field_{config_idx:03d}' if args.num_configs > 1 else 'initial_phase_field'
                plot_path = os.path.join(config_output_dir, f'{prefix}.png')
                if os.path.exists(plot_path):
                    saved_plots += 1
            tqdm.write(f"  Saved {saved_plots}/{len(all_configs)} initial phase field plots")
            if saved_plots < len(all_configs):
                tqdm.write(f"  WARNING: {len(all_configs) - saved_plots} plots were not saved!")
        tqdm.write("="*70)

        if not args.plot_only:
            tqdm.write("\n" + "="*70)
            tqdm.write("PHASE 2: Running simulations for all configurations")
            tqdm.write("="*70)

            sim_args = SimpleNamespace(fracture_energy=args.fracture_energy, length_scale=args.length_scale,
                                      lambda_param=args.lambda_param, mu_param=args.mu_param, tolerance=args.tolerance,
                                      time_step=args.time_step, crack_width=args.crack_width, displacement_ratio=args.displacement_ratio,
                                      mesh_cells=args.mesh_cells, precrack_length=None, precrack_center=None)

            for config_data in tqdm(all_configs, desc="Running simulations"):
                config_idx = config_data['idx']
                precrack_functions = config_data['precrack_functions']
                config_output_dir = config_data['output_dir']
                cracks = config_data['cracks']

                skip_simulation = False
                if args.skip_sim:
                    if cls.has_valid_vtu_files(config_output_dir):
                        skip_simulation = True
                        tqdm.write(f"\n[Config {config_idx}/{args.num_configs}] Skipping simulation (VTU files found)...")
                        tqdm.write(f"  Output directory: {config_output_dir}")
                        cls.plot_force_disp_from_file(config_output_dir, keyword='random_cracks', dpi=args.plot_dpi)
                    else:
                        tqdm.write(f"\n[Config {config_idx}/{args.num_configs}] Running simulation (no valid VTU files found)...")
                        tqdm.write(f"  Output directory: {config_output_dir}")
                else:
                    tqdm.write(f"\n[Config {config_idx}/{args.num_configs}] Running simulation...")
                    tqdm.write(f"  Output directory: {config_output_dir}")

                if not skip_simulation:
                    tqdm.write(f"  Number of cracks: {len(cracks)}")
                    FracMech2D = PhaseFieldFracture2D(V, W, WW, mesh, precrack_functions, sim_args, config_output_dir)
                    FracMech2D.solve(total_time=args.total_time)
                    FracMech2D.plot_force_disp(keyword='random_cracks')
                    FracMech2D.print_info()

                    if args.plot_final:
                        prefix = f'final_phase_field_{config_idx:03d}' if args.num_configs > 1 else 'final_phase_field'
                        final_phase_path = os.path.join(config_output_dir, f'{prefix}.png')
                        cls.plot_phase_field(mesh, FracMech2D.pnew, final_phase_path, title=f'Final Phase Field (t={args.total_time}, Config {config_idx})', cmap='seismic', dpi=args.plot_dpi)
                        tqdm.write(f"  ✓ Saved final phase field plot: {config_output_dir}/{prefix}.png")

                if meshio is not None:
                    tqdm.write(f"  Generating frame plots and video...")
                    vtu_files = cls.generate_frame_plots(config_output_dir, frames_dir='frames', dpi=args.plot_dpi)
                    if vtu_files:
                        video_path = os.path.join(config_output_dir, 'phase_evolution.mp4')
                        cls.create_video_from_frames(os.path.join(config_output_dir, 'frames'), video_path, fps=10)
                        cls.convert_vtu_to_data(config_output_dir, output_file='phase_evolution.npz')
                else:
                    tqdm.write(f"  Warning: meshio not available, skipping frame plots and video generation")

                tqdm.write(f"  ✓ Configuration {config_idx} {'post-processing' if skip_simulation else 'simulation'} completed")
        else:
            tqdm.write("\n[PLOT-ONLY MODE] Skipping simulations as requested.")
            tqdm.write(f"  All {len(all_configs)} initial phase field plots have been saved.")

        tqdm.write("\n" + "="*70)
        tqdm.write(f"✓ ALL CONFIGURATIONS COMPLETED!")
        tqdm.write("="*70)
        tqdm.write(f"  Total configurations: {len(all_configs)}")
        tqdm.write(f"  Base output directory: {base_output_dir}")
        if args.plot_initial:
            tqdm.write(f"  ✓ All initial phase field plots saved")
        if not args.plot_only and args.plot_final:
            tqdm.write(f"  ✓ All final phase field plots saved")
        if args.plot_only:
            tqdm.write(f"  Mode: Plot-only (no simulations run)")
        tqdm.write("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate random cracks in 2D phase field simulation')
    parser.add_argument('-Gc', '--fracture_energy', type=float, default=0.5, help='Fracture energy')
    parser.add_argument('-l', '--length_scale', type=float, default=0.01, help='Phase field length scale')
    parser.add_argument('-lmbda', '--lambda_param', type=float, default=1.0e6, help='Lamé constant')
    parser.add_argument('-mu', '--mu_param', type=float, default=1.0e6, help='Shear modulus')
    parser.add_argument('-tol', '--tolerance', type=float, default=1e-3, help='Solver tolerance')
    parser.add_argument('-deltaT', '--time_step', type=float, default=5e-2, help='Time step')
    parser.add_argument('-crack_w', '--crack_width', type=float, default=None, help='Crack width (default: auto-calculated from mesh resolution)')
    parser.add_argument('-u_r', '--displacement_ratio', type=float, default=0.005, help='Displacement ratio')
    parser.add_argument('-mesh', '--mesh_cells', type=int, default=300, help='Number of mesh cells per dimension (default: 300 for thin cracks)')
    parser.add_argument('-num_cracks', '--num_cracks', type=int, default=None, help='Number of cracks (random 5-10 if not specified)')
    parser.add_argument('-min_len', '--min_crack_length', type=float, default=0.2, help='Minimum crack length (default: 0.2 for long cracks)')
    parser.add_argument('-max_len', '--max_crack_length', type=float, default=0.4, help='Maximum crack length (default: 0.4 for long cracks)')
    parser.add_argument('-min_dist', '--min_boundary_dist', type=float, default=0.05, help='Minimum distance from domain boundary')
    parser.add_argument('-output', '--output_dir', type=str, default='ResultsDir_random_cracks', help='Output directory')
    parser.add_argument('-seed', '--random_seed', type=int, default=None, help='Random seed for reproducibility')
    parser.add_argument('-total_time', '--total_time', type=float, default=0.5, help='Total simulation time')
    parser.add_argument('--plot_initial', action='store_true', default=True, help='Plot initial phase field (default: True)')
    parser.add_argument('--plot_final', action='store_true', default=True, help='Plot final phase field after simulation (default: True)')
    parser.add_argument('--plot_dpi', type=int, default=200, help='Figure resolution in DPI (default: 200 for thin cracks)')
    parser.add_argument('--num_configs', type=int, default=1, help='Number of random crack configurations to generate (default: 1)')
    parser.add_argument('--plot_only', action='store_true', default=False, help='Only plot initial phase fields without running simulation')
    parser.add_argument('--skip_sim', action='store_true', default=False, help='Skip simulation if output directory exists with valid VTU files')
    args = parser.parse_args()
    RandomCrackGenerator.run(args)