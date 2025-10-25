"""Generate phase field fracture dataset with geomaterial microstructure."""
from __future__ import annotations
import os, sys, argparse, random, pickle, glob, multiprocessing as mp
from types import SimpleNamespace
import numpy as np, torch
from dolfin import *  # type: ignore
from mshr import Rectangle, generate_mesh  # type: ignore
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
    """Generate phase field fracture simulations."""
    def __init__(self, args):
        self.args = args
        with open(args.phase_dict_path, "rb") as f:
            self.phase_positions = pickle.load(f)[1]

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

    def create_sim_args(self, disp_ratio):
        a = self.args
        dt = min(a.final_disp / (a.num_steps * disp_ratio), a.max_dt)
        return SimpleNamespace(
            fracture_energy=a.gc, length_scale=a.ell, lambda_param=a.lam, mu_param=a.mu,
            tolerance=a.tol, time_step=dt, crack_width=a.crack_w, displacement_ratio=disp_ratio,
            mesh_cells=a.mesh_cells, precrack_length=a.precrack_len, precrack_center=[0,0])

    def setup_mechanics(self, out_dir, WW):
        f = File(os.path.join(out_dir, "mechanics.pvd"))
        S = [Function(WW, name=f"sigma_{c}") for c in ["xx","yy","zz","xy","xz","yz"]]
        E = [Function(WW, name=f"epsilon_{c}") for c in ["xx","yy","zz","xy","xz","yz"]]
        return f, S, E

    def compute_mechanics(self, u, S, E, args):
        eps = sym(grad(u))
        sig = 2*Constant(args.mu_param)*eps + Constant(args.lambda_param)*tr(eps)*Identity(2)
        Z = Constant(0.0)
        for s, expr in zip(S, [sig[0,0], sig[1,1], Z, sig[0,1], Z, Z]):
            project(expr, s.function_space(), function=s)
        for e, expr in zip(E, [eps[0,0], eps[1,1], Z, eps[0,1], Z, Z]):
            project(expr, e.function_space(), function=e)

    def create_mech_writer(self, sim, out_dir, WW, args):
        mf, S, E = self.setup_mechanics(out_dir, WW)
        orig = sim.conc_f._f if hasattr(sim.conc_f, '_f') else sim.conc_f

        class MW:
            def __init__(w, gen, sim, mf, S, E, args):
                w.gen, w.sim, w.mf, w.S, w.E, w.args = gen, sim, mf, S, E, args
            def __lshift__(w, obj):
                w.gen.compute_mechanics(w.sim.unew, w.S, w.E, w.args)
                u = Function(w.sim.W, name="displacement")
                u.assign(w.sim.unew)
                w.mf << u
                for f in w.S + w.E: w.mf << f
                return orig << obj
        return MW(self, sim, mf, S, E, args)

    def run_sim(self, sim_id):
        out = os.path.join(self.args.output_dir, f"sim_{sim_id:03d}")
        if os.path.isdir(out) and len(glob.glob(os.path.join(out, "*.vtu"))) > self.args.vtu_cap:
            return

        crop, (i0, j0) = self.get_random_crop(sim_id)
        mask = np.zeros((self.args.crop_size, self.args.crop_size), bool)
        if crop[0].size > 0: mask[crop] = True
        porosity = float(mask.mean())

        dr = random.uniform(self.args.min_dr, self.args.max_dr)
        sargs = self.create_sim_args(dr)

        mesh = generate_mesh(Rectangle(Point(-.5,-.5), Point(.5,.5)), self.args.mesh_cells)
        V, W, WW = FunctionSpace(mesh, "CG", 1), VectorFunctionSpace(mesh, "CG", 1), FunctionSpace(mesh, "DG", 0)

        precrack = [create_phase_subdomain2D(crop, -.5, .5, -.5, .5, self.args.crop_size, self.args.crop_size)]
        os.makedirs(out, exist_ok=True)
        sim = PhaseFieldFracture2D(V, W, WW, mesh, precrack, sargs, out)

        sim.conc_f = VTUCapper(self.create_mech_writer(sim, out, WW, sargs), out, self.args.vtu_cap,
                               len(glob.glob(os.path.join(out, "*.vtu"))))

        try:
            sim.solve(total_time=sargs.time_step * self.args.num_steps)
        except RuntimeError as e:
            print(f"[abort] sim_{sim_id:03d}: {e}")
            return

        if len(glob.glob(os.path.join(out, "*.vtu"))) > self.args.vtu_cap:
            return

        sim.extract_phase_field_val(sim.pnew)
        torch.save({"phase": torch.from_numpy(sim.phase_values.copy()), "displacement_ratio": dr,
                   "porosity": porosity, "crop_origin_rc": (int(i0), int(j0)),
                   "crop_size": self.args.crop_size}, os.path.join(out, f"result_{sim_id:03d}.pth"))

    def run_with_timeout(self, sim_id):
        p = mp.Process(target=self.run_sim, args=(sim_id,))
        p.start()
        p.join(timeout=int(self.args.max_hours * 3600))
        if p.is_alive():
            print(f"[timeout] sim_{sim_id:03d}")
            p.terminate(); p.join()

    def generate(self):
        os.makedirs(self.args.output_dir, exist_ok=True)
        print(f"\nGenerating {self.args.num_sims} simulations -> {self.args.output_dir}")
        for i in tqdm(range(self.args.num_sims), desc="Sims"):
            self.run_with_timeout(i)
        print(f"Done: {self.args.output_dir}\n")


def parse_args():
    p = argparse.ArgumentParser(description="Generate geomaterial phase field dataset")
    p.add_argument("--num-sims", type=int, default=110)
    p.add_argument("--output-dir", type=str, default=os.path.join(CURRENT_DIR, "dataset_geomaterial_crops"))
    p.add_argument("--phase-dict-path", type=str, 
                   default=os.path.join(CURRENT_DIR, "../data_geomat/data_sources/phase_dict_2D.pkl"))
    p.add_argument("--grid-size", type=int, default=800)
    p.add_argument("--crop-size", type=int, default=100)
    p.add_argument("--max-crop-attempts", type=int, default=20)
    p.add_argument("--mesh-cells", type=int, default=40)
    p.add_argument("--gc", type=float, default=0.5, help="Fracture energy")
    p.add_argument("--ell", type=float, default=0.01, help="Length scale")
    p.add_argument("--lam", type=float, default=1e6, help="Lamé λ")
    p.add_argument("--mu", type=float, default=1e6, help="Lamé μ")
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--crack-w", type=float, default=1e-2)
    p.add_argument("--precrack-len", type=float, default=0.3)
    p.add_argument("--min-dr", type=float, default=0.012, help="Min displacement ratio")
    p.add_argument("--max-dr", type=float, default=0.02, help="Max displacement ratio")
    p.add_argument("--final-disp", type=float, default=0.02)
    p.add_argument("--num-steps", type=int, default=100)
    p.add_argument("--max-dt", type=float, default=5e-2)
    p.add_argument("--vtu-cap", type=int, default=100)
    p.add_argument("--max-hours", type=float, default=3.0)
    return p.parse_args()


if __name__ == "__main__":
    set_log_level(LogLevel.ERROR)
    try: mp.set_start_method("spawn", force=True)
    except: pass
    GeomaterialDatasetGenerator(parse_args()).generate()
