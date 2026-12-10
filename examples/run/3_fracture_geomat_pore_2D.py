'''Geological digital-rock pore phase — phase-field fracture in 2D.'''
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from _bootstrap import ensure_paths

ensure_paths()

from dolfin import *  # noqa: F401, F403
from mshr import *  # noqa: F401, F403

from src.crack_geometry_utils import create_phase_subdomain
from src.frac_mech_utils import PhaseFieldFracture2D

set_log_level(LogLevel.ERROR)


class GeomatFractureRunner:
    def __init__(self, args):
        self.args = args
        self.output_dir = args.output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.mesh = generate_mesh(
            Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)
        self.V = FunctionSpace(self.mesh, "CG", 1)
        self.W = VectorFunctionSpace(self.mesh, "CG", 1)
        self.WW = FunctionSpace(self.mesh, "DG", 0)

    def load_precrack(self):
        from _bootstrap import repo_root
        pkl_path = os.path.join(
            repo_root(), "data_geomat", "data_sources", "phase_dict2D.pkl")
        with open(pkl_path, "rb") as handle:
            phase_dict = pickle.load(handle)
        phase_positions = phase_dict[1]
        return [
            create_phase_subdomain(
                phase_positions, x_min=-0.5, x_max=0.5, y_min=-0.5, y_max=0.5,
                Nx=800, Ny=800)]

    def run(self):
        precrack = self.load_precrack()
        FracMech2D = PhaseFieldFracture2D(
            self.V, self.W, self.WW, self.mesh, precrack, self.args, self.output_dir)
        FracMech2D.solve(total_time=0.3)
        FracMech2D.extract_phase_field_val(phase_coeff=FracMech2D.pnew)
        pore_pos = FracMech2D.extract_phase_positions(threshold=0.9)
        FracMech2D.plot_phase_positions(pore_pos, keyword="after")
        FracMech2D.plot_force_disp(keyword="geomat")
        FracMech2D.print_info()
        print(f"{FracMech2D.color.GREEN}Simulation completed{FracMech2D.color.RESET}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Geomat pore 2D phase-field fracture")
    parser.add_argument("-Gc", "--fracture_energy", default=0.5, type=float, help="fracture energy")
    parser.add_argument("-l", "--length_scale", default=0.01, type=float, help="length scale")
    parser.add_argument("-lmbda", "--lambda_param", default=1.0e6, type=float, help="Lame constant")
    parser.add_argument("-mu", "--mu_param", default=1.0e6, type=float, help="shear modulus")
    parser.add_argument("-tol", "--tolerance", default=1e-3, type=float, help="tolerance")
    parser.add_argument("-deltaT", "--time_step", default=5e-2, type=float, help="time step interval")
    parser.add_argument("-crack_w", "--crack_width", default=1e-2, type=float, help="crack width")
    parser.add_argument("-u_r", "--displacement_ratio", default=0.005, type=float, help="displacement ratio")
    parser.add_argument("-mesh", "--mesh_cells", default=100, type=int, help="num of mesh cells")
    parser.add_argument("-crack_len", "--precrack_length", default=0.3, type=float, help="precrack length")
    parser.add_argument("-crack_cent", "--precrack_center", default=[0.0, 0.0], type=list, help="precrack center")
    parser.add_argument("-output", "--output_dir", default="ResultsDir_geomat_2D", type=str, help="Output folder")
    GeomatFractureRunner(parser.parse_args()).run()
