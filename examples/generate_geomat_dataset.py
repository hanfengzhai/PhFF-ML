"""Generate phase field fracture dataset with geomaterial microstructure."""
from __future__ import annotations
import os, sys, argparse, random, pickle, glob, multiprocessing as mp
from types import SimpleNamespace
# Aggressively disable MPI before ANY imports (fixes SLURM/MPI issues)
os.environ["OMPI_MCA_btl"] = "^openib"
os.environ["OMPI_MCA_mtl"] = "^psm,^psm2"
os.environ["OMPI_MCA_pml"] = "^cm"
os.environ["OMPI_MCA_osc"] = "^pt2pt"
os.environ["DOLFIN_NOPLOT"] = "1"
os.environ["OMPI_COMM_WORLD_SIZE"] = "1"
os.environ["OMPI_COMM_WORLD_RANK"] = "0"

import numpy as np, torch
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.data_processing import plotting_params
plt.rcParams.update(plotting_params)

# Import dolfin with MPI disabled
try:
    from dolfin import *  # type: ignore
    from mshr import Rectangle, generate_mesh  # type: ignore
    # Force serial mode
    parameters["allow_extrapolation"] = True
    # Verify MPI is disabled
    if MPI.size(MPI.comm_world) > 1:
        print(f"WARNING: MPI detected ({MPI.size(MPI.comm_world)} processes), but will run in serial mode")
except Exception as e:
    print(f"Error importing dolfin: {e}")
    print("If MPI error, try running: export OMPI_COMM_WORLD_SIZE=1; python3 ...")
    raise
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(CURRENT_DIR, "../src"))
from frac_mech_utils import PhaseFieldFracture2D  # noqa
from crack_geometry_utils import create_phase_subdomain2D  # noqa


class VTUCapper:
    """Cap VTU writes to prevent disk overflow."""
    def __init__(self, fenics_file: File, out_dir: str, cap: int, start_count: int = 0):
        self._f, self.out_dir, self.cap, self.count = fenics_file, out_dir, cap, start_count

    def __lshift__(self, obj):
        if self.count >= self.cap:
            raise RuntimeError(f"VTU cap ({self.cap}) reached")
        self._f << obj
        self.count += 1
        return self


class GeomaterialDatasetGenerator:
    """Generate phase field fracture simulations with sandstone-inspired material properties."""
    def __init__(self, args):
        self.args = args
        with open(args.phase_dict_path, "rb") as f:
            self.phase_positions = pickle.load(f)[1]

        # Compute Lamé parameters if not explicitly provided (digital rock sandstone [doi])
        if args.lam is None or args.mu is None:
            E = args.youngs_modulus
            nu = args.poisson_ratio
            lam = E * nu / ((1 + nu) * (1 - 2 * nu))
            mu = E / (2 * (1 + nu))
        else:
            lam = args.lam
            mu = args.mu
        # Persist material parameters on args for downstream usage
        self.args.lambda_param = lam
        self.args.mu_param = mu
        self.args.lam = lam
        self.args.mu = mu

    @staticmethod
    def crop_phase(phase_rc, i0, j0, h, w):
        rows, cols = phase_rc
        mask = (rows >= i0) & (rows < i0+h) & (cols >= j0) & (cols < j0+w)
        return (rows[mask]-i0, cols[mask]-j0) if np.any(mask) else (np.array([]), np.array([]))

    def get_random_crop(self, seed):
        random.seed(seed); np.random.seed(seed)
        max_off = self.args.grid_size - self.args.crop_size
        for _ in range(self.args.max_crop_attempts):
            i0, j0 = np.random.randint(0, max_off+1, 2)
            crop = self.crop_phase(self.phase_positions, i0, j0, self.args.crop_size, self.args.crop_size)
            if crop[0].size > 0:
                return crop, (i0, j0)
        return (np.array([]), np.array([])), (0, 0)

    def create_sim_args(self, disp_ratio, load_params):
        a = self.args
        dt = min(a.final_disp / (a.num_steps * disp_ratio), a.max_dt)
        return SimpleNamespace(
            fracture_energy=a.gc, length_scale=a.ell, lambda_param=self.args.lambda_param, mu_param=self.args.mu_param,
            tolerance=a.tol, time_step=dt, crack_width=a.crack_w, displacement_ratio=disp_ratio,
            mesh_cells=a.mesh_cells, precrack_length=a.precrack_len, precrack_center=[0,0],
            load_amp=load_params["amp"], load_freq=load_params["freq"], load_phase=load_params["phase"],
            sinusoidal_loading=True)

    def setup_mechanics_fields(self, W, WW):
        """Create function objects for mechanics data."""
        u = Function(W, name="displacement")
        S = [Function(WW, name=f"sigma_{c}") for c in ["xx", "yy", "zz", "xy", "xz", "yz"]]
        E = [Function(WW, name=f"epsilon_{c}") for c in ["xx", "yy", "zz", "xy", "xz", "yz"]]
        return u, S, E

    def compute_mechanics(self, u_field, u_save, S, E, sargs):
        """Compute stress and strain tensors from displacement field."""
        u_save.assign(u_field)
        eps = sym(grad(u_field))
        sig = 2*Constant(sargs.mu_param)*eps + Constant(sargs.lambda_param)*tr(eps)*Identity(2)
        Z = Constant(0.0)

        # Project stress components
        for s, expr in zip(S, [sig[0,0], sig[1,1], Z, sig[0,1], Z, Z]):
            project(expr, s.function_space(), function=s)

        # Project strain components
        for e, expr in zip(E, [eps[0,0], eps[1,1], Z, eps[0,1], Z, Z]):
            project(expr, e.function_space(), function=e)

    def convert_xdmf_to_vtu(self, out_dir):
        """Convert XDMF file to individual VTU files for ML preprocessing."""
        try:
            import meshio
            xdmf_path = os.path.join(out_dir, "solution.xdmf")
            h5_path = os.path.join(out_dir, "solution.h5")
            if not os.path.exists(xdmf_path):
                print(f"Warning: {xdmf_path} not found, skipping conversion")
                return
            with meshio.xdmf.TimeSeriesReader(xdmf_path) as reader:
                points, cells = reader.read_points_cells()
                for k in range(reader.num_steps):
                    t, point_data, cell_data = reader.read_data(k)
                    # Create mesh object for this timestep
                    mesh = meshio.Mesh(
                        points=points,
                        cells=cells,
                        point_data=point_data,
                        cell_data=cell_data)
                    # Write to VTU
                    vtu_path = os.path.join(out_dir, f"phi{k:06d}.vtu")
                    meshio.write(vtu_path, mesh)
            print(f"  → Converted {reader.num_steps} timesteps to VTU")

        except Exception as e:
            print(f"Warning: XDMF conversion failed: {e}")
            # Fallback: try to at least get the final state
            try:
                mesh = meshio.read(xdmf_path)
                vtu_path = os.path.join(out_dir, "phi000000.vtu")
                meshio.write(vtu_path, mesh)
                print(f"  → Wrote fallback VTU (single timestep)")
            except:
                print(f"  → VTU conversion completely failed, continuing anyway")

    def plot_displacement_from_xdmf(self, out_dir, sim_id):
        """Plot displacement field from XDMF file at selected timesteps."""
        try:
            import meshio
            xdmf_path = os.path.join(out_dir, "solution.xdmf")
            if not os.path.exists(xdmf_path): return

            with meshio.xdmf.TimeSeriesReader(xdmf_path) as reader:
                points, cells = reader.read_points_cells()
                num_steps = reader.num_steps
                # Select timesteps to plot (initial, middle, final)
                if num_steps < 3:
                    timesteps = list(range(num_steps))
                else:
                    timesteps = [0, num_steps // 2, num_steps - 1]

                fig, axes = plt.subplots(1, len(timesteps), figsize=(5 * len(timesteps), 4))
                if len(timesteps) == 1:
                    axes = [axes]

                for idx, k in enumerate(timesteps):
                    t, point_data, cell_data = reader.read_data(k)
                    # Extract displacement field
                    if "displacement" in point_data:
                        u = point_data["displacement"]
                        # Compute displacement magnitude
                        u_mag = np.sqrt(u[:, 0]**2 + u[:, 1]**2)
                        # Create triangulation
                        x, y = points[:, 0], points[:, 1]
                        triangles = cells[0].data if hasattr(cells[0], 'data') else cells[0][1]
                        triang = mtri.Triangulation(x, y, triangles)
                        # Plot
                        ax = axes[idx]
                        tcf = ax.tricontourf(triang, u_mag, levels=20, cmap='viridis')
                        ax.set_aspect('equal')
                        ax.set_title(f'Timestep {k} (t={t:.4f})', fontsize=12, fontweight='bold')
                        ax.set_xlabel('x', fontsize=11)
                        ax.set_ylabel('y', fontsize=11)
                        plt.colorbar(tcf, ax=ax, label='|u|', fraction=0.046, pad=0.04)
                    else:
                        ax = axes[idx]
                        ax.text(0.5, 0.5, 'No displacement data', 
                               ha='center', va='center', transform=ax.transAxes)
                        ax.set_title(f'Timestep {k}', fontsize=12)
                plt.suptitle(f'Displacement Field Evolution - sim_{sim_id:03d}', 
                           fontsize=14, fontweight='bold', y=1.02)
                plt.tight_layout()
                plot_path = os.path.join(out_dir, f"displacement_vis_sim_{sim_id:03d}.png")
                plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  → Saved displacement visualization: {plot_path}")

        except Exception as e:
            print(f"Warning: Displacement plotting failed for sim_{sim_id:03d}: {e}")

    def plot_loading_profile(self, out_dir, load_params, peak_scale):
        """Plot the sinusoidal loading profile applied on the top surface."""
        x_vals = np.linspace(-0.5, 0.5, 400)
        normalized_profile = load_params["amp"] * np.sin(load_params["freq"] * x_vals + load_params["phase"])
        displacement_profile = normalized_profile * peak_scale

        plt.figure(figsize=(6, 4))
        plt.plot(x_vals, displacement_profile, label=r"$u_y(x)$")
        plt.xlabel("x-coordinate along top surface")
        plt.ylabel("Applied displacement (m)")
        plt.title("Top Surface Sinusoidal Loading")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "top_loading_profile.png"), dpi=150, bbox_inches='tight')
        plt.close()

    def run_sim(self, sim_id):
        out = os.path.join(self.args.output_dir, f"sim_{sim_id:03d}")
        # Skip if directory exists and simulation is already completed
        if os.path.isdir(out):
            vtu_files = glob.glob(os.path.join(out, "*.vtu"))
            result_file = os.path.join(out, f"result_{sim_id:03d}.pth")
            # Skip if we have enough VTU files OR if result file exists (simulation completed)
            if len(vtu_files) > self.args.vtu_cap or os.path.exists(result_file):
                return  # Silently skip already completed simulations

        crop, (i0, j0) = self.get_random_crop(sim_id)
        mask = np.zeros((self.args.crop_size, self.args.crop_size), bool)
        if crop[0].size > 0: mask[crop] = True
        porosity = float(mask.mean())

        dr = random.uniform(self.args.min_dr, self.args.max_dr)

        load_params = { "amp": float(np.random.uniform(self.args.load_amp_min, self.args.load_amp_max)),
                        "freq": float(np.random.uniform(self.args.load_freq_min, self.args.load_freq_max)),
                        "phase": float(np.random.uniform(self.args.load_phase_min, self.args.load_phase_max)),}
        sargs = self.create_sim_args(dr, load_params)
        mesh = generate_mesh(Rectangle(Point(-.5,-.5), Point(.5,.5)), self.args.mesh_cells)
        V, W, WW = FunctionSpace(mesh, "CG", 1), VectorFunctionSpace(mesh, "CG", 1), FunctionSpace(mesh, "DG", 0)

        precrack = [create_phase_subdomain2D(crop, -.5, .5, -.5, .5, self.args.crop_size, self.args.crop_size)]
        os.makedirs(out, exist_ok=True)
        sim = PhaseFieldFracture2D(V, W, WW, mesh, precrack, sargs, out)

        total_time = sargs.time_step * self.args.num_steps
        peak_scale = total_time * sargs.displacement_ratio
        load_params["peak_scale"] = float(peak_scale)
        self.plot_loading_profile(out, load_params, peak_scale)

        # Setup XDMF writer for all fields (phase, displacement, stress, strain)
        xdmf_file = XDMFFile(os.path.join(out, "solution.xdmf"))
        xdmf_file.parameters["flush_output"] = True
        xdmf_file.parameters["functions_share_mesh"] = True
        xdmf_file.parameters["rewrite_function_mesh"] = False

        # Setup mechanics fields
        u_save, S, E = self.setup_mechanics_fields(W, WW)

        # Wrapper to write all fields to XDMF
        original_writer = sim.conc_f
        class XDMFWriter:
            def __init__(self, gen, sim, xdmf, u, S, E, sargs):
                self.gen, self.sim, self.xdmf, self.u, self.S, self.E = gen, sim, xdmf, u, S, E
                self.sargs, self.t = sargs, 0.0

            def __lshift__(self, phi):
                # Rename phase field to 'phi' (instead of default 'f_32')
                phi.rename("phi", "phi")
                # Compute mechanics from current displacement
                self.gen.compute_mechanics(self.sim.unew, self.u, self.S, self.E, self.sargs)

                # Write all fields at current timestep
                self.xdmf.write(phi, self.t)
                self.xdmf.write(self.u, self.t)
                for s in self.S: self.xdmf.write(s, self.t)
                for e in self.E: self.xdmf.write(e, self.t)

                self.t += self.sargs.time_step
                return self
        sim.conc_f = XDMFWriter(self, sim, xdmf_file, u_save, S, E, sargs)
        try:
            sim.solve(total_time=sargs.time_step * self.args.num_steps)
        except RuntimeError as e:
            print(f"[abort] sim_{sim_id:03d}: {e}")
            xdmf_file.close()
            return
        xdmf_file.close()
        # Convert XDMF to VTU files for ML preprocessing
        self.convert_xdmf_to_vtu(out)
        # Plot displacement for random subset of simulations
        total_sims = self.args.num_sims
        sim_index = sim_id - self.args.start_sim_id
        if self.args.plot_samples > 0 and sim_index >= 0 and sim_index % max(1, total_sims // self.args.plot_samples) == 0:
            self.plot_displacement_from_xdmf(out, sim_id)
        sim.extract_phase_field_val(sim.pnew)
        torch.save({"phase": torch.from_numpy(sim.phase_values.copy()), "displacement_ratio": dr,
                   "porosity": porosity, "crop_origin_rc": (int(i0), int(j0)),
                   "crop_size": self.args.crop_size,
                   "loading": load_params}, os.path.join(out, f"result_{sim_id:03d}.pth"))

    def run_with_timeout(self, sim_id):
        p = mp.Process(target=self.run_sim, args=(sim_id,))
        p.start()
        p.join(timeout=int(self.args.max_hours * 3600))
        if p.is_alive():
            print(f"[timeout] sim_{sim_id:03d}")
            p.terminate(); p.join()

    def generate(self):
        os.makedirs(self.args.output_dir, exist_ok=True)
        start_id = self.args.start_sim_id
        end_id = start_id + self.args.num_sims
        print(f"\nGenerating {self.args.num_sims} simulations (sim_{start_id:03d} to sim_{end_id-1:03d}) -> {self.args.output_dir}")
        for i in tqdm(range(start_id, end_id), desc="Sims"):
            self.run_with_timeout(i)
        print(f"Done: {self.args.output_dir}\n")


def parse_args():
    p = argparse.ArgumentParser(description="Generate geomaterial phase field dataset")
    p.add_argument("--num-sims", type=int, default=500, help="Number of simulations to generate (default: 500, starting from --start-sim-id)")
    p.add_argument("--start-sim-id", type=int, default=0, help="Starting simulation ID (default: 100 to avoid existing sim_000-sim_099)")
    p.add_argument("--output-dir", type=str, default=os.path.join(CURRENT_DIR, "data_geomat_random_load"))
    p.add_argument("--phase-dict-path", type=str, 
                   default=os.path.join(CURRENT_DIR, "../data_geomat/data_sources/phase_dict_2D.pkl"))
    p.add_argument("--grid-size", type=int, default=800)
    p.add_argument("--crop-size", type=int, default=100)
    p.add_argument("--max-crop-attempts", type=int, default=20)
    p.add_argument("--mesh-cells", type=int, default=40)
    p.add_argument("--gc", type=float, default=80.0, help="Fracture energy (J/m^2) inspired by digital sandstone")
    p.add_argument("--ell", type=float, default=0.005, help="Regularization length scale (m)")
    p.add_argument("--youngs-modulus", type=float, default=1.2e10, help="Young's modulus for sandstone [Pa]")
    p.add_argument("--poisson-ratio", type=float, default=0.21, help="Poisson's ratio for sandstone")
    p.add_argument("--lam", type=float, default=None, help="Optional override for Lamé λ (Pa)")
    p.add_argument("--mu", type=float, default=None, help="Optional override for Lamé μ (Pa)")
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--crack-w", type=float, default=1e-2)
    p.add_argument("--precrack-len", type=float, default=0.3)
    p.add_argument("--min-dr", type=float, default=0.01, help="Min displacement ratio")
    p.add_argument("--max-dr", type=float, default=0.02, help="Max displacement ratio")
    p.add_argument("--final-disp", type=float, default=0.02)
    p.add_argument("--num-steps", type=int, default=100)
    p.add_argument("--max-dt", type=float, default=2e-2)
    p.add_argument("--vtu-cap", type=int, default=100)
    p.add_argument("--max-hours", type=float, default=3.0)
    p.add_argument("--plot-samples", type=int, default=5, 
                   help="Number of simulations to plot displacement fields (0=none)")
    p.add_argument("--load-amp-min", type=float, default=0.8, help="Minimum amplitude scaling for sinusoidal load")
    p.add_argument("--load-amp-max", type=float, default=1.2, help="Maximum amplitude scaling for sinusoidal load")
    p.add_argument("--load-freq-min", type=float, default=2*np.pi, help="Minimum spatial frequency (rad/m)")
    p.add_argument("--load-freq-max", type=float, default=6*np.pi, help="Maximum spatial frequency (rad/m)")
    p.add_argument("--load-phase-min", type=float, default=0.0, help="Minimum phase shift (rad)")
    p.add_argument("--load-phase-max", type=float, default=2*np.pi, help="Maximum phase shift (rad)")
    return p.parse_args()


if __name__ == "__main__":
    set_log_level(LogLevel.ERROR)
    try: mp.set_start_method("spawn", force=True)
    except: pass
    GeomaterialDatasetGenerator(parse_args()).generate()