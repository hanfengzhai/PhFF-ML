from __future__ import annotations
import os, random, sys, torch, numpy as np, pickle, glob, time, multiprocessing as mp
from types import SimpleNamespace
from dolfin import *  # type: ignore
from mshr import Rectangle, generate_mesh  # type: ignore
from tqdm import tqdm

# ---------------- config ----------------
MAX_HOURS = 3       # hard wall-clock cap per simulation
VTU_CAP   = 100      # keep your existing VTU guard
# ----------------------------------------

# Ensure src modules are importable when executed from repository root
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "../src")
DATA_DIR = os.path.join(CURRENT_DIR, "../data_geomat/data_sources")
sys.path.append(SRC_DIR)

from frac_mech_utils import PhaseFieldFracture2D  # noqa: E402
from crack_geometry_utils import create_phase_subdomain2D  # noqa: E402

# ---------- helpers ----------
def load_geomaterial_phase_positions(pkl_path: str):
    with open(pkl_path, "rb") as f:
        phase_dict = pickle.load(f)
    return phase_dict[1]  # (rows, cols) on 800x800 grid

def crop_phase_positions(phase_pos_rc, i0: int, j0: int, crop_h: int, crop_w: int):
    rows, cols = phase_pos_rc
    in_win = (rows >= i0) & (rows < i0 + crop_h) & (cols >= j0) & (cols < j0 + crop_w)
    if not np.any(in_win): return (np.array([], dtype=int), np.array([], dtype=int))
    return (rows[in_win] - i0, cols[in_win] - j0)

def count_vtu_files(path: str) -> int:
    return len(glob.glob(os.path.join(path, "*.vtu")))

class VTUCapper:
    """Wrap a fenics.File to cap number of VTU writes mid-run."""
    def __init__(self, fenics_file: File, out_dir: str, cap: int = VTU_CAP, start_count: int = 0):
        self._f = fenics_file
        self.out_dir = out_dir
        self.cap = cap
        self.count = start_count
    def __lshift__(self, obj):
        if self.count >= self.cap:
            raise RuntimeError(f"VTU cap ({self.cap}) reached in '{self.out_dir}'. Aborting solve.")
        self._f << obj
        self.count += 1
        return self

# ---------- worker that runs ONE sim (in a child process) ----------
def _worker_run_one(sim_id: int, out_dir: str, full_phase_pos_rc,
                    grid_size_full: int = 800, crop_size: int = 100):
    # early skip if dir already exploded
    if os.path.isdir(out_dir) and count_vtu_files(out_dir) > VTU_CAP:
        print(f"[skip] {out_dir} has >{VTU_CAP} .vtu — sim_id={sim_id}."); return

    seed = sim_id
    random.seed(seed); np.random.seed(seed)

    # random crop window
    max_off = grid_size_full - crop_size
    i0 = np.random.randint(0, max_off + 1); j0 = np.random.randint(0, max_off + 1)

    # crop (resample if empty)
    crop_rc = crop_phase_positions(full_phase_pos_rc, i0, j0, crop_size, crop_size)
    attempts = 0
    while crop_rc[0].size == 0 and attempts < 20:
        i0 = np.random.randint(0, max_off + 1)
        j0 = np.random.randint(0, max_off + 1)
        crop_rc = crop_phase_positions(full_phase_pos_rc, i0, j0, crop_size, crop_size)
        attempts += 1

    # porosity
    mask = np.zeros((crop_size, crop_size), dtype=bool)
    if crop_rc[0].size > 0: mask[crop_rc] = True
    porosity = float(mask.mean())

    # loading (same BC type; larger final disp)
    displacement_ratio = random.uniform(0.012, 0.02)
    steps = 100
    target_final_u = 0.02
    time_step = target_final_u / (steps * displacement_ratio)
    time_step = min(time_step, 5e-2)

    args = SimpleNamespace(
        fracture_energy=0.5, length_scale=0.01, lambda_param=1.0e6,
        mu_param=1.0e6, tolerance=1e-3, time_step=time_step,
        crack_width=1e-2, displacement_ratio=displacement_ratio,
        mesh_cells=40, precrack_length=0.3, precrack_center=[0.0, 0.0],)

    # mesh & spaces
    mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)
    V = FunctionSpace(mesh, "CG", 1)
    W = VectorFunctionSpace(mesh, "CG", 1)
    WW = FunctionSpace(mesh, "DG", 0)

    # precrack subdomain from crop
    precrack = [create_phase_subdomain2D(crop_rc, x_min=-0.5, x_max=0.5,
                                         y_min=-0.5, y_max=0.5, Nx=crop_size, Ny=crop_size)]
    os.makedirs(out_dir, exist_ok=True)
    sim = PhaseFieldFracture2D(V, W, WW, mesh, precrack, args, out_dir)

    # mid-run VTU cap
    sim.conc_f = VTUCapper(sim.conc_f, out_dir, cap=VTU_CAP, start_count=count_vtu_files(out_dir))

    try: # run
        sim.solve(total_time=args.time_step * steps)
    except RuntimeError as e:
        print(f"[abort] sim_id={sim_id}: {e}")
        return

    # final sanity on VTU count
    if count_vtu_files(out_dir) > VTU_CAP:
        print(f"[abort-save] {out_dir} >{VTU_CAP} .vtu — skipping tensor save (sim_id={sim_id}).")
        return

    # extract & save like your demo
    sim.extract_phase_field_val(sim.pnew)
    phase_tensor = torch.from_numpy(sim.phase_values.copy())
    torch.save({"phase": phase_tensor, "displacement_ratio": displacement_ratio,
                "porosity": porosity, "crop_origin_rc": (int(i0), int(j0)),
                "crop_size": crop_size}, os.path.join(out_dir, f"result_{sim_id:03d}.pth"))

# ---------- top-level loop with hard timeout per sim ----------
if __name__ == "__main__":
    set_log_level(LogLevel.ERROR)
    try: mp.set_start_method("spawn", force=True)  # safer with FEniCS objects
    except Exception: pass

    pkl_path = os.path.join(DATA_DIR, "phase_dict_2D.pkl")
    full_phase_pos_rc = load_geomaterial_phase_positions(pkl_path)
    dataset_dir = os.path.join(CURRENT_DIR, "dataset_geomaterial_crops"); os.makedirs(dataset_dir, exist_ok=True)

    for sim_id in tqdm(range(110), desc="Geomaterial crop simulations"):
        sim_dir = os.path.join(dataset_dir, f"sim_{sim_id:03d}")
        p = mp.Process(target=_worker_run_one, args=(sim_id, sim_dir, full_phase_pos_rc, 800, 100))
        p.start()
        p.join(timeout=int(MAX_HOURS * 3600))
        if p.is_alive():
            print(f"[timeout] sim_id={sim_id}: exceeded {MAX_HOURS} hours — terminating.")
            p.terminate(); p.join()
            # optional: mark the folder so you can skip later runs
            with open(os.path.join(sim_dir, "_timeout.flag"), "w") as f:
                f.write("timeout\n")