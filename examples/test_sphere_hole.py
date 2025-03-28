'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code simulates a slit crack problem with a pre-existing damage field.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
from dolfin import *
from mshr import *
import argparse, sys
sys.path.append('../src')
from frac_mech_utils import fracture_mechanics
set_log_level(LogLevel.ERROR)

parser = argparse.ArgumentParser(description="Specify the parameters for the test case")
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
parser.add_argument("-hole_cent", "--hole_center", default=[0.0, 0.0], type=list, help="hole center")
parser.add_argument("-radius", "--hole_radius", default=0.1, type=float, help="hole radius")
args = parser.parse_args()

mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)

'''Define the output directory'''
output_dir = 'ResultsDir_SphHole_precrack'

'''Define Spaces'''
V = FunctionSpace(mesh, 'CG', 1)
W = VectorFunctionSpace(mesh, 'CG', 1)
WW = FunctionSpace(mesh, 'DG', 0)

'''Define the Precrack function'''
def SlitCrack(x):
    x_crack_pos, y_crack_pos = args.precrack_center
    '''Define the Precrack function (a short horizontal line centered at x=x_pos)'''
    return abs(x[1]-y_crack_pos) < args.crack_width and \
        (-args.precrack_length/2 <= x[0]-x_crack_pos <= args.precrack_length/2)

'''Spherical Hole'''
def SphericalHole(x):
    x_hole_pos, y_hole_pos = args.hole_center
    return ((x[0]-x_hole_pos)**2 + (x[1]-y_hole_pos)**2) < args.hole_radius**2

Precrack = [SlitCrack, SphericalHole]
'''Instantiate and run the fracture mechanics simulation'''
frac_mech = fracture_mechanics(V, W, WW, mesh, Precrack, args, output_dir)
frac_mech.solve(total_time=0.18) # Key fracture step:
frac_mech.plot_force_disp(keyword='hole') # plot force-displacement curve
frac_mech.print_info() # class information

print(f'{frac_mech.color.GREEN}Simulation completed{frac_mech.color.RESET}!')