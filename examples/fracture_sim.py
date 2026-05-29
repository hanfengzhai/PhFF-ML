"""Shared 2D phase-field fracture preset runner for example scripts."""
import os
import sys

_EXAMPLES_DIR = os.path.dirname(os.path.abspath(__file__))
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)
_REPO_ROOT = os.path.dirname(_EXAMPLES_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dolfin import *  # noqa: F401, F403
from mshr import *  # noqa: F401, F403

from src.frac_mech_utils import PhaseFieldFracture2D

set_log_level(LogLevel.ERROR)


class FractureSimRunner:
    """Run a preset 2D phase-field fracture simulation on a unit square."""

    def __init__(self, args, precrack_functions, default_output_dir):
        self.args = args
        self.precrack_functions = precrack_functions
        self.output_dir = args.output_dir or default_output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.mesh = generate_mesh(
            Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)
        self.V = FunctionSpace(self.mesh, "CG", 1)
        self.W = VectorFunctionSpace(self.mesh, "CG", 1)
        self.WW = FunctionSpace(self.mesh, "DG", 0)

    def run(self, total_time, keyword):
        FracMech2D = PhaseFieldFracture2D(
            self.V, self.W, self.WW, self.mesh, self.precrack_functions,
            self.args, self.output_dir)
        FracMech2D.solve(total_time=total_time)
        FracMech2D.plot_force_disp(keyword=keyword)
        FracMech2D.print_info()
        print(f"{FracMech2D.color.GREEN}Simulation completed{FracMech2D.color.RESET}!")
        return FracMech2D

    @staticmethod
    def add_common_args(parser, default_output_dir):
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
        parser.add_argument("-output", "--output_dir", default=default_output_dir, type=str, help="Output folder")
