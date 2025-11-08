import argparse, glob, os, pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import tri as mtri, colors, patches
import meshio
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

PLOT_PARAMS = {
    "font.family": "serif",
    "font.serif": ["Libertinus Serif"],
    "mathtext.fontset": "cm",
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "axes.labelsize": 15,
    "legend.fontsize": 12}

def apply_plot_style():
    matplotlib.rcParams.update(PLOT_PARAMS)
    plt.rcParams.update(PLOT_PARAMS)

PHASE_LEVELS = np.linspace(-0.1, 1.1, 60)
PHASE_NORM_FRAC = colors.Normalize(vmin=-0.1, vmax=1.1)

class FractureDemo:
    def __init__(self, args):
        self.output_dir = os.path.abspath(args.output_dir)
        self.data_src_dir = os.path.abspath(args.data_src_dir)
        self.overwrite = args.overwrite
        self.phase_threshold = args.phase_threshold
        self.mesh_cells = args.mesh_cells
        self.num_steps = args.num_steps
        self.final_disp = args.final_disp
        self.displacement_ratio = args.displacement_ratio
        self.tolerance = args.tolerance
        os.makedirs(self.output_dir, exist_ok=True)
        apply_plot_style()

    def load_mask(self):
        path = os.path.join(self.data_src_dir, "phase_dict_2D.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"phase_dict_2D.pkl not found in {self.data_src_dir}")
        with open(path, "rb") as f:
            phase_dict = pickle.load(f)
        if 1 not in phase_dict:
            raise KeyError("phase_dict_2D.pkl missing key '1'")
        rows, cols = phase_dict[1]
        h = int(np.max(rows)) + 1
        w = int(np.max(cols)) + 1
        mask = np.zeros((h, w), dtype=np.float32)
        mask[rows, cols] = 1.0
        return mask, rows, cols

    def save_initial_plots(self, mask):
        apply_plot_style()
        h, w = mask.shape
        extent = [0, w, 0, h]
        fig, ax = plt.subplots(figsize=(5,5))
        im = ax.imshow(mask, cmap="gray", origin="lower", extent=extent)
        ax.set_xlabel(r"$\mathbb{N}_x$")
        ax.set_ylabel(r"$\mathbb{N}_y$")
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "digital_rock_grayscale.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

        fig, img_ax = plt.subplots(figsize=(5.5, 5.5))
        shadow = gaussian_filter(mask.astype(float), sigma=4.0)
        img_ax.imshow(shadow, cmap="gray", origin="lower", alpha=0.55)
        img_ax.imshow(mask, cmap="seismic", origin="lower", vmin=0, vmax=1)
        img_ax.axis("off")
        arrow_y_start = 1.0
        arrow_y_end = 1.1
        arrow_positions = np.linspace(0.1, 0.9, 7)
        for x in arrow_positions:
            img_ax.annotate(
                "", xy=(x, arrow_y_end),
                xytext=(x, arrow_y_start),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.5, shrinkA=0, shrinkB=0),
                xycoords=img_ax.transAxes,
                textcoords=img_ax.transAxes,
                clip_on=False)
        triangle_width = 0.065
        triangle_height = 0.06
        triangle_centers = np.linspace(0.09, 0.91, 7)
        for x_center in triangle_centers:
            y_offset = -0.06
            verts = np.array([
                [x_center - triangle_width / 2, y_offset],
                [x_center, y_offset + triangle_height],
                [x_center + triangle_width / 2, y_offset]])
            triangle = patches.Polygon(verts, facecolor="lightgray", edgecolor="black",
                linewidth=1.5, alpha=0.9, transform=img_ax.transAxes, clip_on=False)
            img_ax.add_patch(triangle)
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "initial_phase_seismic.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    def list_vtu_paths(self):
        vtus = sorted(glob.glob(os.path.join(self.output_dir, "phi*.vtu")))
        vtus = [p for p in vtus if os.path.splitext(p)[1] == ".vtu"]
        for _ in tqdm(vtus, desc="Scanning VTU frames", leave=False):
            pass
        return vtus

    def find_last_vtu(self):
        vtus = self.list_vtu_paths()
        return vtus[-1] if vtus else None

    def find_first_vtu(self):
        vtus = self.list_vtu_paths()
        return vtus[0] if vtus else None

    def artifacts_exist(self):
        return os.path.isfile(os.path.join(self.output_dir, "ForcevsDisp.txt")) and self.find_last_vtu() is not None

    def run_simulation(self, rows, cols):
        from types import SimpleNamespace
        from dolfin import Point, FunctionSpace, VectorFunctionSpace, set_log_level, LogLevel
        from mshr import Rectangle, generate_mesh
        from crack_geometry_utils import create_phase_subdomain2D
        from frac_mech_utils import PhaseFieldFracture2D
        set_log_level(LogLevel.ERROR)
        E = 1.2e10
        nu = 0.21
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        dt = min(self.final_disp / (self.num_steps * self.displacement_ratio), 2e-2)
        total_time = dt * self.num_steps
        mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), self.mesh_cells)
        V = FunctionSpace(mesh, "CG", 1)
        W = VectorFunctionSpace(mesh, "CG", 1)
        WW = FunctionSpace(mesh, "DG", 0)
        nx = int(np.max(cols)) + 1
        ny = int(np.max(rows)) + 1
        precrack = [create_phase_subdomain2D((rows, cols), -0.5, 0.5, -0.5, 0.5, nx, ny)]
        sim_args = SimpleNamespace(
            fracture_energy=80.0,
            length_scale=0.005,
            lambda_param=lam,
            mu_param=mu,
            tolerance=self.tolerance,
            time_step=dt,
            displacement_ratio=self.displacement_ratio,
            sinusoidal_loading=False)
        simulation = PhaseFieldFracture2D(V, W, WW, mesh, precrack, sim_args, self.output_dir)
        simulation.solve(total_time=total_time)
        simulation.extract_phase_field_val(simulation.pnew)
        coords = simulation.extract_phase_positions()
        simulation.plot_phase_positions(coords, keyword="after_full")
        simulation.plot_force_disp(keyword="full")

    def regenerate_plots(self):
        vtus = self.list_vtu_paths()
        if not vtus:
            raise FileNotFoundError(f"No VTU results found in {self.output_dir}")
        first_path, last_path = vtus[0], vtus[-1]
        init_mesh = meshio.read(first_path)
        init_points = init_mesh.points[:, :2]
        init_key = next(iter(init_mesh.point_data))
        init_phi = init_mesh.point_data[init_key]
        if init_phi.ndim > 1:
            init_phi = init_phi[:, 0]
        init_cells = init_mesh.cells_dict.get("triangle")
        if init_cells is None:
            raise ValueError(f"No triangular cells found in {first_path}")
        apply_plot_style()
        tri0 = mtri.Triangulation(init_points[:, 0], init_points[:, 1], init_cells)

        mesh = meshio.read(last_path)
        points = mesh.points[:, :2]
        phi_key = next(iter(mesh.point_data))
        phi = mesh.point_data[phi_key]
        if phi.ndim > 1:
            phi = phi[:, 0]
        cells = mesh.cells_dict.get("triangle")
        if cells is None:
            raise ValueError(f"No triangular cells found in {last_path}")
        mask = phi >= self.phase_threshold
        if np.any(mask):
            apply_plot_style()
            plt.figure(figsize=(5, 5))
            plt.scatter(points[mask, 0], points[mask, 1], s=2, c="darkred", alpha=0.5)
            plt.xlabel("X (mm)")
            plt.ylabel("Y (mm)")
            plt.gca().set_aspect("equal")
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "phase_pos_after_full.png"), dpi=300, transparent=True)
            plt.close()
        apply_plot_style()
        tri = mtri.Triangulation(points[:, 0], points[:, 1], cells)
        apply_plot_style()
        fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
        fields = [np.clip(init_phi, -0.1, 1.1), np.clip(phi, -0.1, 1.1)]
        titles = ["Before Fracture", "After Fracture"]
        mtris = [tri0, tri]
        for idx, (ax, field, tri_ref, title) in enumerate(zip(axes, fields, mtris, titles)):
            h = ax.tricontourf(tri_ref, field, levels=PHASE_LEVELS, cmap="seismic", norm=PHASE_NORM_FRAC)
            ax.set_title(title, fontsize=15)
            ax.set_aspect("equal")
            ax.set_xlabel(r"$\hat{X}$")
            if idx == 0:
                ax.set_ylabel(r"$\hat{Y}$")
            else:
                ax.set_yticklabels([])
        cbar = fig.colorbar(h, ax=axes, shrink=0.75, pad=0.03, ticks=[0.0, 1.0], boundaries=PHASE_LEVELS)
        cbar.set_label(r"$\phi$")
        fig.savefig(os.path.join(self.output_dir, "fracture_profile.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        apply_plot_style()
        diff = np.clip(phi - init_phi, -0.1, 1.1)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        diff_levels = np.linspace(-0.1, 1.1, 60)
        norm = colors.Normalize(vmin=-0.1, vmax=1.1)
        diff_contour = ax.tricontourf(tri, diff, levels=diff_levels, cmap="seismic", norm=norm)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$\hat{X}$")
        ax.set_ylabel(r"$\hat{Y}$")
        ax.set_title("Damage Field", fontsize=15)
        cbar = fig.colorbar(diff_contour, shrink=0.8, boundaries=diff_levels, ticks=[0.0, 1.0])
        cbar.set_label(r"$\Delta\phi$")
        fig.tight_layout()
        fig.savefig(os.path.join(self.output_dir, "fracture_profile_compare.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        force_path = os.path.join(self.output_dir, "ForcevsDisp.txt")
        if os.path.isfile(force_path):
            try:
                data = np.loadtxt(force_path)
            except ValueError:
                data = np.empty((0, 2), dtype=float)
            if data.ndim == 1:
                data = data[None, :]
            if data.size:
                apply_plot_style()
                plt.figure(figsize=(5, 5))
                plt.plot(data[:, 0], data[:, 1], "k-", lw=2)
                plt.xlabel("Displacement (mm)")
                plt.ylabel("Force (N)")
                plt.tight_layout()
                plt.savefig(os.path.join(self.output_dir, "ForcevsDisp_full.png"), dpi=300, transparent=True)
                plt.close()

    def run(self):
        mask, rows, cols = self.load_mask()
        self.save_initial_plots(mask)
        if self.overwrite or not self.artifacts_exist():
            self.run_simulation(rows, cols)
        self.regenerate_plots()
        print(f"Simulation artifacts and plots available in {self.output_dir}")

def parse_args():
    p = argparse.ArgumentParser(description="Run or post-process a single fracture simulation.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--data-src-dir", required=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--phase-threshold", type=float, default=0.95)
    p.add_argument("--mesh-cells", type=int, default=96)
    p.add_argument("--num-steps", type=int, default=120)
    p.add_argument("--final-disp", type=float, default=0.015)
    p.add_argument("--displacement-ratio", type=float, default=0.015)
    p.add_argument("--tolerance", type=float, default=1e-3)
    return p.parse_args()


if __name__ == "__main__":
    FractureDemo(parse_args()).run()