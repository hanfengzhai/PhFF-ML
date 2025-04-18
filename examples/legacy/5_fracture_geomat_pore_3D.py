'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code simulates geological materials with a damage field as the pore phase
    from the digital rock scan in 2D.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
from dolfin import *
from mshr import *
import argparse, sys, pickle
sys.path.append('../src')
from frac_mech_utils import PhaseFieldFracture3D  # 3D phase-field fracture solver
from crack_geometry_utils import create_phase_subdomain3D  # use the new 3D function
set_log_level(LogLevel.ERROR)

parser = argparse.ArgumentParser(description="Specify the parameters for the 3D test case")
parser.add_argument("-Gc", "--fracture_energy", default=0.5, type=float, help="fracture energy")
parser.add_argument("-l", "--length_scale", default=0.01, type=float, help="length scale")
parser.add_argument("-lmbda", "--lambda_param", default=1.0e6, type=float, help="Lame constant")
parser.add_argument("-mu", "--mu_param", default=1.0e6, type=float, help="shear modulus")
parser.add_argument("-tol", "--tolerance", default=1e-3, type=float, help="tolerance")
parser.add_argument("-deltaT", "--time_step", default=5e-2, type=float, help="time step interval")
parser.add_argument("-crack_w", "--crack_width", default=1e-2, type=float, help="crack width")
parser.add_argument("-u_r", "--displacement_ratio", default=0.005, type=float, help="displacement ratio")
parser.add_argument("-mesh", "--mesh_cells", default=50, type=int, help="number of mesh cells in each direction")
parser.add_argument("-crack_len", "--precrack_length", default=0.3, type=float, help="precrack length")
# For 3D the precrack center is given as three numbers.
parser.add_argument("-crack_cent", "--precrack_center", default=[0.0, 0.0, 0.0], type=list, help="precrack center")
args = parser.parse_args()

# Create a 3D mesh (Box) from (-0.5,-0.5,-0.5) to (0.5,0.5,0.5)
mesh = generate_mesh(Box(Point(-0.5, -0.5, -0.5), Point(0.5, 0.5, 0.5)), args.mesh_cells)

'''Define the output directory'''
output_dir = 'ResultsDir_geomat_3D'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

'''Define Spaces (3D)'''
V = FunctionSpace(mesh, 'CG', 1)         # For the phase field (scalar)
W = VectorFunctionSpace(mesh, 'CG', 1)     # For displacement (vector in R^3)
WW = FunctionSpace(mesh, 'DG', 0)          # For projecting history variable

'''Define the Precrack function using 3D phase-data'''
with open('../data_geomat/data_sources/phase_dict2D.pkl', 'rb') as file:
    phase_dict = pickle.load(file)
# For 3D, phase_dict[1] must contain a tuple of arrays: (z_indices, y_indices, x_indices)
phase_positions = phase_dict[1]
RockPorePhase3D = create_phase_subdomain3D(
    phase_positions, 
    x_min=-0.5, x_max=0.5, 
    y_min=-0.5, y_max=0.5, 
    z_min=-0.5, z_max=0.5, 
    Nx=200, Ny=200, Nz=200
)

Precrack = [RockPorePhase3D]

'''Instantiate and run the 3D fracture mechanics simulation'''
FracMech3D = PhaseFieldFracture3D(V, W, WW, mesh, Precrack, args, output_dir)
FracMech3D.solve(total_time=0.3)  # Key fracture step (adjust time as needed)
FracMech3D.extract_phase_field_val(phase_coeff=FracMech3D.pnew)  # extract phase field value
pore_pos = FracMech3D.extract_phase_positions(threshold=0.9)       # extract pore positions (x,y,z)
FracMech3D.plot_phase_positions(pore_pos, keyword='after')         # plot pore positions (3D scatter)
FracMech3D.plot_force_disp(keyword='geomat')  # plot force–displacement curve
FracMech3D.print_info()                       # print simulation information

print(f'{FracMech3D.color.GREEN}Simulation completed{FracMech3D.color.RESET}!')