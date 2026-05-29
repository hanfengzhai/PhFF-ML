'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code simulates a slit crack problem as damage field in 3D.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
from dolfin import *
from mshr   import *
import argparse, sys, os
sys.path.append('../src')
from frac_mech_utils import PhaseFieldFracture3D
set_log_level(LogLevel.ERROR)

parser = argparse.ArgumentParser(description="Specify the parameters for the 3D test case")
parser.add_argument("-Gc", "--fracture_energy", default=0.5, type=float, help="fracture energy")
parser.add_argument("-l", "--length_scale", default=0.01, type=float, help="length scale")
parser.add_argument("-lmbda", "--lambda_param", default=1.0e6, type=float, help="Lame constant")
parser.add_argument("-mu", "--mu_param", default=1.0e6, type=float, help="shear modulus")
parser.add_argument("-tol", "--tolerance", default=1e-3, type=float, help="tolerance")
parser.add_argument("-deltaT", "--time_step", default=5e-2, type=float, help="time step interval")
parser.add_argument("-crack_w", "--crack_width", default=0.05, type=float, help="crack width")
parser.add_argument("-u_r", "--displacement_ratio", default=0.005, type=float, help="displacement ratio")
parser.add_argument("-mesh", "--mesh_cells", default=50, type=int, help="number of mesh cells")  # For 3D, a moderate resolution is suggested
parser.add_argument("-crack_len", "--precrack_length", default=0.35, type=float, help="precrack length")
# In 3D, the precrack center is given as three coordinates.
parser.add_argument("-crack_cent", "--precrack_center", default=[0.0, 0.0, 0.0], type=list, help="precrack center")
parser.add_argument("-output", "--output_dir", default="ResultsDir_slit_3D", type=str, help='Output folder')
args = parser.parse_args()

# Create a 3D mesh. You can either use mshr's generate_mesh or FEniCS' BoxMesh.
mesh = BoxMesh(Point(-0.5, -0.5, -0.5), Point(0.5, 0.5, 0.5), args.mesh_cells, args.mesh_cells, args.mesh_cells)
os.makedirs(args.output_dir, exist_ok=True)

'''Define Spaces (3D)'''
V  = FunctionSpace(mesh, 'CG', 1)         # For the phase field (scalar)
W  = VectorFunctionSpace(mesh, 'CG', 1)     # For displacements (vector in ℝ³)
WW = FunctionSpace(mesh, 'DG', 0)          # For projecting the history variable

'''Define the Precrack function for 3D'''
class SlitCrack3D(SubDomain):
    def __init__(self, center, width, length):
        super().__init__()
        self.cx, self.cy, self.cz = center
        self.w, self.l = width, length
    def inside(self, x, on_boundary): # *interior* strip, ignore on_boundary:
        return (abs(x[2]-self.cz) < self.w/2 and
                abs(x[1]-self.cy) < self.l/2 and
                abs(x[0]-self.cx) < self.l/2)
crack = SlitCrack3D(args.precrack_center, args.crack_width, args.precrack_length)
Precrack = [crack]

'''Instantiate and run the 3D fracture mechanics simulation'''
FracMech3D = PhaseFieldFracture3D(V, W, WW, mesh, Precrack, args, args.output_dir)
FracMech3D.solve(total_time=0.5)        # Run the simulation
FracMech3D.plot_force_disp(keyword='slit') # Plot the force–displacement curve
FracMech3D.print_info()                  # Print simulation information

print(f'{FracMech3D.color.GREEN}Simulation completed{FracMech3D.color.RESET}!')