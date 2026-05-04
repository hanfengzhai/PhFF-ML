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
        """Plot and save the initial phase field configuration. Ensures only one initial image per dir (removes alternate name if present)."""
        phi_init = RandomCrackGenerator.create_phase_field(mesh, precrack_functions, V)
        output_path = os.path.join(output_dir, '{}.png'.format(prefix))
        RandomCrackGenerator.plot_phase_field(mesh, phi_init, output_path, title='Initial Phase Field (Precracks)', cmap='seismic', dpi=dpi)
        alt_path = os.path.join(output_dir, 'initial_phase_field.png')
        if prefix != 'initial_phase_field' and os.path.isfile(alt_path):
            try:
                os.remove(alt_path)
            except OSError:
                pass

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
    def read_vtu_to_grid(vtu_path, target_size=(256, 256), key=None, component=None):
        """Read VTU file and return as 2D grid array. If key is None use first point_data key.
        If component is not None, use that column (for vector/tensor data)."""
        if meshio is None:
            raise ImportError("meshio required to read VTU files")
        m = meshio.read(vtu_path)
        pts = m.points[:, :2]
        if not m.point_data:
            raise RuntimeError("No point_data in {}".format(vtu_path))
        if key is None:
            key = next(k for k, v in m.point_data.items() if v.ndim in (1, 2))
        vals = m.point_data[key]
        if vals.ndim == 2:
            if component is not None:
                vals = vals[:, component]
            else:
                vals = vals[:, 0] if vals.shape[1] == 1 else vals.ravel()
        else:
            vals = vals.ravel()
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
    def read_vtu_vector_to_grids(vtu_path, target_size=(256, 256)):
        """Read VTU with 2D vector point_data; return (grid_x, grid_y)."""
        if meshio is None:
            raise ImportError("meshio required to read VTU files")
        m = meshio.read(vtu_path)
        if not m.point_data:
            raise RuntimeError("No point_data in {}".format(vtu_path))
        key = next(k for k, v in m.point_data.items() if v.ndim == 2 and v.shape[1] >= 2)
        g0 = RandomCrackGenerator.read_vtu_to_grid(vtu_path, target_size, key=key, component=0)
        g1 = RandomCrackGenerator.read_vtu_to_grid(vtu_path, target_size, key=key, component=1)
        return g0, g1

    @staticmethod
    def read_vtu_tensor_to_grids(vtu_path, target_size=(256, 256)):
        """Read VTU with 2x2 tensor point_data (4 or 9 components). Return (g00, g01, g10, g11).
        FEniCS writes 2D tensors as 3x3 (9 components, row-major); the 2x2 block is indices 0,1,3,4."""
        if meshio is None:
            raise ImportError("meshio required to read VTU files")
        m = meshio.read(vtu_path)
        if not m.point_data:
            raise RuntimeError("No point_data in {}".format(vtu_path))
        key = next(k for k, v in m.point_data.items() if v.ndim == 2 and v.shape[1] >= 4)
        ncomp = m.point_data[key].shape[1]
        if ncomp >= 9:
            # 3x3 row-major: (0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1),(2,2) -> 2x2 = indices 0,1,3,4
            component_indices = (0, 1, 3, 4)
        else:
            component_indices = (0, 1, 2, 3)
        grids = [RandomCrackGenerator.read_vtu_to_grid(vtu_path, target_size, key=key, component=c) for c in component_indices]
        return grids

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

    @staticmethod
    def plot_scalar_grid(grid_data, output_path, title='', vmin=None, vmax=None, cmap='viridis', cbar_label='', dpi=200):
        """Plot a 2D scalar field. NaN (e.g. fractured region) shown as distinct color."""
        fig, ax = plt.subplots(figsize=(6, 6))
        plot_data = np.ma.masked_invalid(np.asarray(grid_data, dtype=np.float64))
        if vmin is None:
            vmin = float(np.nanmin(grid_data)) if np.any(np.isfinite(grid_data)) else 0.0
        if vmax is None:
            vmax = float(np.nanmax(grid_data)) if np.any(np.isfinite(grid_data)) else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
        cmap_obj = plt.get_cmap(cmap)
        cmap_obj.set_bad(color="gray", alpha=0.6)
        im = ax.imshow(plot_data, cmap=cmap_obj, vmin=vmin, vmax=vmax, origin='lower', aspect='equal', interpolation='bilinear')
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.05)
        if cbar_label:
            cbar.set_label(cbar_label, fontsize=15)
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
    def _load_phase_array(cls, output_dir):
        """Load phase_field (T, H, W) from phase_evolution.npz or phase_evolution.pth. Build from VTU if missing. Returns array or None."""
        npz_path = os.path.join(output_dir, 'phase_evolution.npz')
        pth_path = os.path.join(output_dir, 'phase_evolution.pth')
        if os.path.isfile(npz_path):
            with np.load(npz_path) as z:
                if 'phase_field' in z:
                    return np.asarray(z['phase_field'])
        if os.path.isfile(pth_path) and torch is not None:
            try:
                d = torch.load(pth_path, map_location='cpu', weights_only=True)
            except TypeError:
                d = torch.load(pth_path, map_location='cpu')
            if isinstance(d, dict) and 'phase_field' in d:
                t = d['phase_field']
                return t.numpy() if hasattr(t, 'numpy') else np.asarray(t)
            if isinstance(d, torch.Tensor):
                return d.numpy() if hasattr(d, 'numpy') else np.asarray(d)
        # Build from VTU once
        if cls.has_valid_vtu_files(output_dir):
            cls.convert_vtu_to_data(output_dir, output_file='phase_evolution.npz')
            return cls._load_phase_array(output_dir)
        return None

    @classmethod
    def _find_propagation_window(cls, arr, max_steps=10):
        """Find the contiguous simulation steps where the crack propagates most (largest frame-to-frame change).
        Returns slice (start, end) so arr[start:end] are the propagation frames (typically 5--10 steps)."""
        T = arr.shape[0]
        if T <= 1:
            return (0, max(1, T))
        # Per-step activity: L1 change from frame t to t+1
        activity = np.zeros(T - 1, dtype=np.float64)
        for t in range(T - 1):
            activity[t] = np.sum(np.abs(arr[t + 1].astype(np.float64) - arr[t].astype(np.float64)))
        n_use = min(max_steps, T)
        if T <= n_use:
            return (0, T)
        # Sliding window: find start such that sum(activity[start:start+n_use-1]) is maximum
        window_sum = np.sum(activity[: n_use - 1])
        best_sum = window_sum
        best_start = 0
        for start in range(1, T - n_use + 1):
            window_sum = window_sum - activity[start - 1] + activity[start + n_use - 2]
            if window_sum > best_sum:
                best_sum = window_sum
                best_start = start
        return (best_start, best_start + n_use)

    @classmethod
    def extract_propagation_frames(cls, output_dir, arr, max_steps=10):
        """From full simulation array, detect propagation window (5--10 steps) and save as phase_evolution_propagation.npz."""
        start, end = cls._find_propagation_window(arr, max_steps=max_steps)
        subset = np.asarray(arr[start:end], dtype=np.float32)
        npz_path = os.path.join(output_dir, 'phase_evolution_propagation.npz')
        np.savez_compressed(npz_path, phase_field=subset)
        if torch is not None:
            pth_path = os.path.join(output_dir, 'phase_evolution_propagation.pth')
            torch.save({'phase_field': torch.from_numpy(subset)}, pth_path)
        tqdm.write(f"  ✓ Propagation window: sim steps {start}--{end-1} ({subset.shape[0]} frames) -> {npz_path}")

    @classmethod
    def generate_propagation_frame_plots(cls, output_dir, frames_dir='frames_propagation', dpi=200):
        """Generate PNG frames from phase_evolution_propagation.npz and create video."""
        npz_path = os.path.join(output_dir, 'phase_evolution_propagation.npz')
        if not os.path.isfile(npz_path):
            tqdm.write(f"  Warning: No phase_evolution_propagation.npz in {output_dir}")
            return []
        with np.load(npz_path) as z:
            if 'phase_field' not in z:
                tqdm.write(f"  Warning: No phase_field in {npz_path}")
                return []
            arr = np.asarray(z['phase_field'])
        if arr.ndim != 3:
            return []
        frames_output_dir = os.path.join(output_dir, frames_dir)
        os.makedirs(frames_output_dir, exist_ok=True)
        for idx in range(arr.shape[0]):
            frame_path = os.path.join(frames_output_dir, f'frame_{idx:05d}.png')
            cls.plot_phase_field_grid(arr[idx], frame_path, title=f'Phase field (propagation step {idx})', cmap='seismic', dpi=dpi)
        return list(range(arr.shape[0]))

    @classmethod
    def run_interp_video_only(cls, output_dir, max_propagation_steps=10, dpi=200, frame_duration_sec=0.5):
        """From existing simulation: find the 5--10 steps where the crack propagates (largest frame-to-frame change), save those frames to video. No simulation run.
        frame_duration_sec: seconds per frame (default 0.5 -> 10 steps = 5 s video)."""
        arr = cls._load_phase_array(output_dir)
        if arr is None or arr.ndim != 3:
            tqdm.write(f"  Warning: No phase data in {output_dir}, skipping")
            return
        T = arr.shape[0]
        tqdm.write(f"  Simulation has {T} steps; detecting propagation window (max {max_propagation_steps} frames)")
        cls.extract_propagation_frames(output_dir, arr, max_steps=max_propagation_steps)
        n_frames = cls.generate_propagation_frame_plots(output_dir, frames_dir='frames_propagation', dpi=dpi)
        if n_frames:
            video_path = os.path.join(output_dir, 'phase_evolution_propagation.mp4')
            fps = 1.0 / max(0.01, float(frame_duration_sec))
            cls.create_video_from_frames(os.path.join(output_dir, 'frames_propagation'), video_path, fps=fps)
            tqdm.write(f"  ✓ Propagation video: {video_path} ({len(n_frames)} frames, {frame_duration_sec}s/frame -> {len(n_frames) * frame_duration_sec:.1f}s)")

    @classmethod
    def convert_vtu_to_data(cls, output_dir, output_file='phase_evolution.npz', target_size=(256, 256)):
        """Convert VTU files to step-wise arrays. Save phase_evolution.npz/.pth (phase only) and
        step_data.npz/.pth (phase_field, displacement, strain, stress) when displacement/strain/stress VTUs exist."""
        vtu_pattern = os.path.join(output_dir, 'phi*.vtu')
        vtu_files = sorted(glob.glob(vtu_pattern), key=cls.natural_key)
        if not vtu_files:
            tqdm.write("  Warning: No VTU files found in {}".format(output_dir))
            return
        tqdm.write("  Converting {} VTU files to data format...".format(len(vtu_files)))
        try:
            frames = []
            for vtu_path in tqdm(vtu_files, desc="  Reading phi VTU", leave=False):
                grid = cls.read_vtu_to_grid(vtu_path, target_size=target_size)
                frames.append(grid)
            if not frames:
                tqdm.write("  Warning: No frames loaded")
                return
            data_array = np.stack(frames, axis=0).astype(np.float32)
            H, W = data_array.shape[1], data_array.shape[2]
            tqdm.write("  Data shape: {} (time={}, height={}, width={})".format(data_array.shape, len(frames), H, W))
            output_path = os.path.join(output_dir, output_file)
            np.savez_compressed(output_path, phase_field=data_array)
            npz_size = os.path.getsize(output_path)
            tqdm.write("  Saved phase NPZ: {} ({:.2f} MB)".format(output_path, npz_size / (1024 * 1024)))
            if torch is not None:
                pth_path = os.path.join(output_dir, output_file.replace('.npz', '.pth'))
                torch.save(torch.from_numpy(data_array), pth_path)
                tqdm.write("  Saved phase PTH: {}".format(pth_path))

            # Displacement, strain, stress: match to phi step count (try index-based, then glob)
            step_data = {"phase_field": data_array}
            T = len(vtu_files)
            for prefix, reader, key in [
                ("displacement", lambda p: np.stack(cls.read_vtu_vector_to_grids(p, target_size=target_size), axis=0), "displacement"),
                ("strain", lambda p: np.stack(cls.read_vtu_tensor_to_grids(p, target_size=target_size), axis=0), "strain"),
                ("stress", lambda p: np.stack(cls.read_vtu_tensor_to_grids(p, target_size=target_size), axis=0), "stress")]:
                collected = []
                for i, vtu_path in enumerate(vtu_files):
                    base = os.path.basename(vtu_path)
                    if base.startswith("phi_") and base.endswith(".vtu"):
                        suffix = base[4:-4]
                    else:
                        suffix = None
                    if suffix is None:
                        break
                    cands = [os.path.join(output_dir, prefix + "_" + suffix + ".vtu"),
                             os.path.join(output_dir, prefix + "_{:06d}.vtu".format(i)),
                             os.path.join(output_dir, prefix + "_{}.vtu".format(i))]
                    other_path = None
                    for c in cands:
                        if os.path.isfile(c):
                            other_path = c
                            break
                    if other_path is None:
                        break
                    try:
                        arr = reader(other_path)
                        collected.append(arr)
                    except Exception:
                        break
                if len(collected) < T:
                    for glob_prefix in [prefix, prefix.capitalize(), prefix.title()]:
                        other_files = sorted(glob.glob(os.path.join(output_dir, glob_prefix + "*.vtu")), key=cls.natural_key)
                        if len(other_files) != T:
                            continue
                        collected = []
                        for op in other_files:
                            try:
                                arr = reader(op)
                                collected.append(arr)
                            except Exception:
                                collected = []
                                break
                        if len(collected) == T:
                            step_data[key] = np.stack(collected, axis=0).astype(np.float32)
                            tqdm.write("  Matched {} {} VTU files via glob (T={})".format(T, prefix, T))
                            break
                if len(collected) == T and key not in step_data:
                    step_data[key] = np.stack(collected, axis=0).astype(np.float32)
                    tqdm.write("  Matched {} {} VTU files (T={})".format(T, prefix, T))
                if key not in step_data:
                    tqdm.write("  Skipping {} (found {}/{} matching files)".format(prefix, len(collected), T))

            if any(k in step_data for k in ("displacement", "strain", "stress")):
                damage_threshold = getattr(cls, "DAMAGE_THRESHOLD_VIZ", 0.5)
                phi = step_data["phase_field"]
                for key in ("displacement", "strain", "stress"):
                    if key not in step_data:
                        continue
                    arr = step_data[key]
                    damaged = phi >= damage_threshold
                    if arr.ndim == 4:
                        damaged = damaged[:, None, :, :]
                    arr = np.where(damaged, np.nan, arr)
                    step_data[key] = arr.astype(np.float32)
                tqdm.write("  Masked disp/strain/stress with NaN where phase >= {} (fractured)".format(damage_threshold))

            if len(step_data) > 1:
                step_npz = os.path.join(output_dir, "step_data.npz")
                np.savez_compressed(step_npz, **step_data)
                tqdm.write("  Saved step_data.npz: phase_field, " + ", ".join(k for k in step_data if k != "phase_field"))
                if torch is not None:
                    step_pth = os.path.join(output_dir, "step_data.pth")
                    torch.save({k: torch.from_numpy(v) for k, v in step_data.items()}, step_pth)
                    tqdm.write("  Saved step_data.pth")
        except Exception as e:
            tqdm.write("  Warning: Failed to convert VTU to data: {}".format(e))
            import traceback
            traceback.print_exc()

    @classmethod
    def _von_mises_2d(cls, s00, s11, s01):
        """Von Mises stress from 2D tensor components (s_xx, s_yy, s_xy)."""
        return np.sqrt(np.maximum(s00**2 + s11**2 - s00 * s11 + 3.0 * s01**2, 0.0)).astype(np.float32)

    @classmethod
    def _strain_frobenius_2d(cls, e00, e11, e01):
        """Frobenius norm of 2D symmetric strain (e_xx, e_yy, e_xy)."""
        return np.sqrt(e00**2 + e11**2 + 2.0 * e01**2).astype(np.float32)

    @classmethod
    def generate_step_field_frames_and_videos(cls, output_dir, dpi=200, fps=10):
        """From step_data.npz, generate frames and videos for displacement magnitude, strain (Frobenius), stress (von Mises)."""
        step_npz = os.path.join(output_dir, "step_data.npz")
        if not os.path.isfile(step_npz):
            return
        try:
            with np.load(step_npz) as z:
                step_data = dict(z)
        except Exception:
            return
        T_phase = step_data["phase_field"].shape[0]
        if "displacement" in step_data:
            arr = step_data["displacement"]
            if arr.ndim == 4 and arr.shape[1] == 2:
                T = min(T_phase, arr.shape[0])
                mag = np.sqrt(arr[:, 0]**2 + arr[:, 1]**2).astype(np.float32)
                frames_dir = os.path.join(output_dir, "frames_displacement")
                os.makedirs(frames_dir, exist_ok=True)
                for t in range(T):
                    out_path = os.path.join(frames_dir, "frame_{:05d}.png".format(t))
                    cls.plot_scalar_grid(mag[t], out_path, title="Displacement magnitude (step {})".format(t), cbar_label=r"$|u|$", cmap="viridis", dpi=dpi)
                video_path = os.path.join(output_dir, "displacement_evolution.mp4")
                if imageio is not None and T > 0:
                    cls.create_video_from_frames(frames_dir, video_path, fps=fps)
                tqdm.write("  Frames and video: frames_displacement ({} steps)".format(T))

        if "strain" in step_data:
            arr = step_data["strain"]
            T = min(T_phase, arr.shape[0])
            e00, e01, e10, e11 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            eq = cls._strain_frobenius_2d(e00, e11, 0.5 * (e01 + e10))
            frames_dir = os.path.join(output_dir, "frames_strain")
            os.makedirs(frames_dir, exist_ok=True)
            for t in range(T):
                out_path = os.path.join(frames_dir, "frame_{:05d}.png".format(t))
                cls.plot_scalar_grid(eq[t], out_path, title="Strain (Frobenius) (step {})".format(t), cbar_label=r"$\|\varepsilon\|$", cmap="plasma", dpi=dpi)
            video_path = os.path.join(output_dir, "strain_evolution.mp4")
            if imageio is not None and T > 0:
                cls.create_video_from_frames(frames_dir, video_path, fps=fps)
            tqdm.write("  Frames and video: frames_strain ({} steps)".format(T))

        if "stress" in step_data:
            arr = step_data["stress"]
            T = min(T_phase, arr.shape[0])
            s00, s01, s10, s11 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            s_xy = 0.5 * (s01 + s10)
            vm = cls._von_mises_2d(s00, s11, s_xy)
            frames_dir = os.path.join(output_dir, "frames_stress")
            os.makedirs(frames_dir, exist_ok=True)
            for t in range(T):
                out_path = os.path.join(frames_dir, "frame_{:05d}.png".format(t))
                cls.plot_scalar_grid(vm[t], out_path, title="Von Mises stress (step {})".format(t), cbar_label=r"$\sigma_{\mathrm{vm}}$", cmap="hot", dpi=dpi)
            video_path = os.path.join(output_dir, "stress_evolution.mp4")
            if imageio is not None and T > 0:
                cls.create_video_from_frames(frames_dir, video_path, fps=fps)
            tqdm.write("  Frames and video: frames_stress ({} steps)".format(T))

    PROFILE_FILENAME = "initial_config_profile.npz"

    @classmethod
    def save_initial_config_profile(cls, base_output_dir, all_configs, crack_width, domain_bounds, mesh_cells, random_seed):
        """Save crack parameters for all configs to npz for reproducibility."""
        meta = {"num_configs": len(all_configs),
                "crack_width": np.float64(crack_width),
                "domain_bounds": np.array(domain_bounds, dtype=np.float64),
                "mesh_cells": np.int64(mesh_cells),
                "random_seed": np.int64(-1 if random_seed is None else random_seed)}
        data = dict(meta)
        for cfg in all_configs:
            idx = cfg["idx"]
            cracks = cfg["cracks"]
            arr = np.array([[c["center"][0], c["center"][1], c["length"], c["angle"]] for c in cracks], dtype=np.float64)
            data["config_{:03d}_cracks".format(idx)] = arr
        path = os.path.join(base_output_dir, cls.PROFILE_FILENAME)
        np.savez_compressed(path, **data)
        tqdm.write("  Saved initial config profile: {} ({} configs)".format(path, len(all_configs)))

    @classmethod
    def load_initial_config_profile(cls, base_output_dir):
        """Load crack parameters from npz. Returns (all_crack_params, crack_width, domain_bounds, mesh_cells, random_seed) or None."""
        path = os.path.join(base_output_dir, cls.PROFILE_FILENAME)
        if not os.path.isfile(path):
            return None
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.keys())
            meta_keys = ["num_configs", "crack_width", "domain_bounds", "mesh_cells", "random_seed"]
            if not all(k in keys for k in meta_keys):
                return None
            num_configs = int(z["num_configs"])
            crack_width = float(z["crack_width"])
            domain_bounds = tuple(z["domain_bounds"].tolist())
            mesh_cells = int(z["mesh_cells"])
            rs = int(z["random_seed"])
            random_seed = None if rs < 0 else rs
            all_crack_params = []
            for i in range(1, num_configs + 1):
                key = "config_{:03d}_cracks".format(i)
                if key not in z:
                    return None
                arr = z[key]
                cracks = [{"center": (float(arr[j, 0]), float(arr[j, 1])), "length": float(arr[j, 2]), "angle": float(arr[j, 3])} for j in range(arr.shape[0])]
                all_crack_params.append(cracks)
        return (all_crack_params, crack_width, domain_bounds, mesh_cells, random_seed)

    @classmethod
    def _run_interp_video_only(cls, args):
        """Process only existing config dirs: find simulation steps where crack propagates (5--10 steps), save to video. No simulation."""
        base_output_dir = args.output_dir
        max_propagation_steps = getattr(args, 'interp_num_steps', 10)
        # Discover config dirs: scan for config_XXX subdirs; if none, use base dir as single config
        config_dirs = []
        if os.path.isdir(base_output_dir):
            for name in sorted(os.listdir(base_output_dir)):
                if re.match(r'^config_\d+$', name):
                    config_dirs.append(os.path.join(base_output_dir, name))
        if not config_dirs:
            config_dirs = [base_output_dir]
        to_process = []
        for d in config_dirs:
            # Prefer npz; also accept VTU or pth
            has_npz = os.path.isfile(os.path.join(d, 'phase_evolution.npz'))
            has_vtu = cls.has_valid_vtu_files(d)
            has_pth = os.path.isfile(os.path.join(d, 'phase_evolution.pth'))
            if has_npz or has_vtu or has_pth:
                to_process.append(d)
        if not to_process:
            tqdm.write(f"No config dirs with VTU or phase_evolution found under {base_output_dir}")
            return
        tqdm.write("="*70)
        tqdm.write("Propagation video only (no simulations): detect 5--{} steps where crack propagates, save video".format(max_propagation_steps))
        tqdm.write("="*70)
        frame_duration_sec = getattr(args, 'propagation_frame_duration', 0.5)
        for output_dir in tqdm(to_process, desc="Propagation video"):
            tqdm.write(f"\n  Processing: {output_dir}")
            cls.run_interp_video_only(output_dir, max_propagation_steps=max_propagation_steps, dpi=args.plot_dpi, frame_duration_sec=frame_duration_sec)
        tqdm.write("\n" + "="*70)
        tqdm.write("Done.")
        tqdm.write("="*70)

    @classmethod
    def run(cls, args):
        """Main execution method."""
        # Propagation video only: from existing sim, find steps where crack propagates (5--10), save video. No simulation.
        if getattr(args, 'interp_video_only', False):
            cls._run_interp_video_only(args)
            return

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

        profile_path = os.path.join(base_output_dir, cls.PROFILE_FILENAME)
        run_single_config_id = getattr(args, 'config_id', None)
        if run_single_config_id is not None:
            if not os.path.isfile(profile_path):
                raise SystemExit("  ERROR: --config_id requires initial_config_profile.npz in output_dir. Run initial generation first or use --load_profile from base dir.")
            loaded = cls.load_initial_config_profile(base_output_dir)
            if loaded is None:
                raise SystemExit("  ERROR: Could not load profile from {}.".format(profile_path))
            all_crack_params_full, crack_width, domain_bounds, mesh_cells, _ = loaded
            n_total = len(all_crack_params_full)
            if run_single_config_id < 1 or run_single_config_id > n_total:
                raise SystemExit("  ERROR: --config_id {} out of range (profile has 1..{}).".format(run_single_config_id, n_total))
            all_crack_params = [all_crack_params_full[run_single_config_id - 1]]
            args.crack_width = crack_width
            args.mesh_cells = mesh_cells
            args.num_configs = n_total
            use_profile = True
            tqdm.write("  Running single config {} from profile (of {} total).".format(run_single_config_id, n_total))
        else:
            use_profile = os.path.isfile(profile_path) and (getattr(args, 'load_profile', False) or args.plot_only)

        if use_profile and run_single_config_id is None:
            loaded = cls.load_initial_config_profile(base_output_dir)
            if loaded is None:
                tqdm.write("  WARNING: Profile file missing or invalid, generating new configurations.")
                use_profile = False
            else:
                all_crack_params, crack_width, domain_bounds, mesh_cells, _ = loaded
                args.crack_width = crack_width
                args.mesh_cells = mesh_cells
                args.num_configs = len(all_crack_params)
                tqdm.write("  Loaded initial config profile ({} configs), skipping random generation.".format(len(all_crack_params)))

        if not use_profile:
            if args.crack_width is None:
                cell_size = domain_size / args.mesh_cells
                args.crack_width = 2.5 * cell_size

        tqdm.write("\nGenerating mesh...")
        mesh = generate_mesh(Rectangle(Point(domain_bounds[0], domain_bounds[2]), Point(domain_bounds[1], domain_bounds[3])), args.mesh_cells)
        V = FunctionSpace(mesh, 'CG', 1)
        W = VectorFunctionSpace(mesh, 'CG', 1)
        WW = FunctionSpace(mesh, 'DG', 0)

        all_configs = []

        tqdm.write("\n" + "="*70)
        tqdm.write("PHASE 1: Generating all configurations and saving initial phase fields")
        tqdm.write("="*70)

        if use_profile:
            num_configs_for_naming = args.num_configs
            for config_idx, cracks in enumerate(all_crack_params):
                idx_onebased = run_single_config_id if run_single_config_id is not None else (config_idx + 1)
                config_output_dir = os.path.join(base_output_dir, 'config_{:03d}'.format(idx_onebased)) if (num_configs_for_naming > 1 or run_single_config_id is not None) else base_output_dir
                os.makedirs(config_output_dir, exist_ok=True)
                precrack_functions = [cls.create_crack_function({'center': (c['center'][0], c['center'][1]), 'length': c['length'], 'angle': c['angle']}, args.crack_width) for c in cracks]
                all_configs.append({'idx': idx_onebased, 'cracks': cracks, 'precrack_functions': precrack_functions, 'output_dir': config_output_dir})
                if args.plot_initial:
                    try:
                        prefix = 'initial_phase_field_{:03d}'.format(idx_onebased) if num_configs_for_naming > 1 else 'initial_phase_field'
                        cls.plot_initial_phase_field(mesh, precrack_functions, V, config_output_dir, prefix=prefix, dpi=args.plot_dpi)
                        tqdm.write("  Restored config {:03d}: {} cracks, initial plot saved.".format(idx_onebased, len(cracks)))
                    except Exception as e:
                        tqdm.write("  ERROR: Failed to plot initial phase field for config {}: {}".format(idx_onebased, e))
                else:
                    tqdm.write("  Restored config {:03d}: {} cracks.".format(idx_onebased, len(cracks)))
        else:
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
                    cls.save_initial_config_profile(base_output_dir, all_configs, args.crack_width, domain_bounds, args.mesh_cells, args.random_seed)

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

            if all_configs:
                cls.save_initial_config_profile(base_output_dir, all_configs, args.crack_width, domain_bounds, args.mesh_cells, args.random_seed)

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
                    tqdm.write("  Generating frame plots and video...")
                    vtu_files = cls.generate_frame_plots(config_output_dir, frames_dir="frames", dpi=args.plot_dpi)
                    if vtu_files:
                        video_path = os.path.join(config_output_dir, "phase_evolution.mp4")
                        cls.create_video_from_frames(os.path.join(config_output_dir, "frames"), video_path, fps=10)
                        cls.convert_vtu_to_data(config_output_dir, output_file="phase_evolution.npz")
                        cls.generate_step_field_frames_and_videos(config_output_dir, dpi=args.plot_dpi, fps=10)
                else:
                    tqdm.write("  Warning: meshio not available, skipping frame plots and video generation")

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
    parser.add_argument('--load_profile', action='store_true', default=False,
                        help='Load initial configurations from initial_config_profile.npz (reproducible; skip random generation)')
    parser.add_argument('--config_id', type=int, default=None, metavar='N',
                        help='Run only config N (1-based). Requires --output_dir=<base_dir> and profile; uses saved crack params, no regeneration.')
    parser.add_argument('--skip_sim', action='store_true', default=False, help='Skip simulation if output directory exists with valid VTU files')
    parser.add_argument('--interp_video_only', action='store_true', default=False,
                        help='Do not run simulations. From existing VTU/phase_evolution, detect 5--10 steps where crack propagates and save phase_evolution_propagation.mp4')
    parser.add_argument('--interp_num_steps', type=int, default=10, help='Max number of propagation steps to include in video (default: 10)')
    parser.add_argument('--propagation_frame_duration', type=float, default=0.5,
                        help='Seconds per frame in propagation video (default: 0.5; 10 steps -> 5 s)')
    args = parser.parse_args()
    RandomCrackGenerator.run(args)