'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code simulates a slit crack problem as damage field in 3D.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
from dolfin import *
from mshr import *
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
parser.add_argument("-crack_w", "--crack_width", default=1e-1, type=float, help="crack width")
parser.add_argument("-u_r", "--displacement_ratio", default=0.005, type=float, help="displacement ratio")
parser.add_argument("-mesh", "--mesh_cells", default=50, type=int, help="number of mesh cells")  # For 3D, a moderate resolution is suggested
parser.add_argument("-crack_len", "--precrack_length", default=0.3, type=float, help="precrack length")
# In 3D, the precrack center is given as three coordinates.
parser.add_argument("-crack_cent", "--precrack_center", default=[0.0, 0.0, 0.0], type=list, help="precrack center")
parser.add_argument("-output", "--output_dir", default="ResultsDir_slit_3D", type=str, help='Output folder')
args = parser.parse_args()

# Generate a 3D mesh (a box from (-0.5,-0.5,-0.5) to (0.5,0.5,0.5))
# mesh = generate_mesh(Box(Point(-0.5, -0.5, -0.5), Point(0.5, 0.5, 0.5)), args.mesh_cells)
mesh = BoxMesh(Point(-0.5, -0.5, -0.5), Point(0.5, 0.5, 0.5), args.mesh_cells, args.mesh_cells, args.mesh_cells)

'''Define the output directory'''
os.makedirs(args.output_dir, exist_ok=True)

'''Define Spaces (3D)'''
V = FunctionSpace(mesh, 'CG', 1)         # For the phase field (scalar field)
W = VectorFunctionSpace(mesh, 'CG', 1)     # For displacements (vector field in R^3)
WW = FunctionSpace(mesh, 'DG', 0)          # For projecting the history variable

'''Define the Precrack function for 3D'''
def SlitCrack3D(x):
    x_pos, y_pos, z_pos = args.precrack_center
    # Define a precrack as a thin region in y and z directions
    # with its x-coordinate centered on x_pos and spanning precrack_length.
    return (abs(x[2] - z_pos) < args.crack_width) and \
           (-args.precrack_length/2 <= x[1] - y_pos <= args.precrack_length/2) and \
           (-args.precrack_length/2 <= x[0] - x_pos <= args.precrack_length/2)

Precrack = [SlitCrack3D]

'''Instantiate and run the 3D fracture mechanics simulation'''
FracMech3D = PhaseFieldFracture3D(V, W, WW, mesh, Precrack, args, args.output_dir)
FracMech3D.solve(total_time=0.5)        # Run the simulation
FracMech3D.plot_force_disp(keyword='slit') # Plot the force–displacement curve
FracMech3D.print_info()                  # Print simulation information

print(f'{FracMech3D.color.GREEN}Simulation completed{FracMech3D.color.RESET}!')