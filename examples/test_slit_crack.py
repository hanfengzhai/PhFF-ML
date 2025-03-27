from dolfin import *
from mshr import *
import argparse, sys
sys.path.append('../src')
from frac_mech_utils import fracture_mechanics

parser = argparse.ArgumentParser(description="Specify the parameters for the test case")
parser.add_argument("-Gc", "--fracture_energy", default=0.5, type=float, help="fracture energy")
parser.add_argument("-l", "--length_scale", default=0.01, type=float, help="length scale")
parser.add_argument("-lmbda", "--lambda_param", default=1.0e6, type=float, help="lambda parameter")
parser.add_argument("-mu", "--mu_param", default=1.0e6, type=float, help="mu parameter")
parser.add_argument("-tol", "--tolerance", default=1e-3, type=float, help="tolerance")
parser.add_argument("-deltaT", "--time_step", default=0.1, type=float, help="time step")
parser.add_argument("-u_r", "--displacement_ratio", default=0.007, type=float, help="displacement ratio")
parser.add_argument("-mesh", "--mesh_cells", default=100, type=int, help="num of mesh cells")
parser.add_argument("-crack_len", "--precrack_length", default=0.3, type=float, help="precrack length")
args = parser.parse_args()

mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)

# Define the output directory
output_dir = 'ResultsDir_slit'

# Define Spaces
V = FunctionSpace(mesh, 'CG', 1)
W = VectorFunctionSpace(mesh, 'CG', 1)
WW = FunctionSpace(mesh, 'DG', 0)

# Define the Precrack function (a short horizontal line centered at x=0)
def Precrack(x):
    return abs(x[1]) < 1e-2 and (-args.precrack_length/2 <= x[0] <= args.precrack_length/2)

# Instantiate and run the fracture mechanics simulation
frac_mech = fracture_mechanics(V, W, WW, mesh, Precrack, args, output_dir)
frac_mech.solve()
print('Simulation completed')