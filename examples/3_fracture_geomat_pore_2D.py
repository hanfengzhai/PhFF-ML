'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
    This code simulates geological materials with a damage field as the pore phase
    from the digital rock scan in 2D.

    Copyright ⓒ 2025 Hanfeng Zhai
    (hzhai@stanford.edu)
'''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''''
from dolfin import *
from mshr import *
import argparse, os, sys, pickle
sys.path.append('../')
from src.frac_mech_utils import PhaseFieldFracture2D
from src.crack_geometry_utils import create_phase_subdomain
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
parser.add_argument("-mesh", "--mesh_cells", default=100, type=int, help="num of mesh cells") # key step #103 for 500 meshing
parser.add_argument("-crack_len", "--precrack_length", default=0.3, type=float, help="precrack length")
parser.add_argument("-crack_cent", "--precrack_center", default=[0.0, 0.0], type=list, help="precrack center")
parser.add_argument("-output", "--output_dir", default="ResultsDir_geomat_2D", type=str, help='Output folder')
args = parser.parse_args()

mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)

'''Define the output directory'''
os.makedirs(args.output_dir, exist_ok=True)

'''Define Spaces'''
V = FunctionSpace(mesh, 'CG', 1)
W = VectorFunctionSpace(mesh, 'CG', 1)
WW = FunctionSpace(mesh, 'DG', 0)

'''Define the Precrack function'''
with open('../data_geomat/data_sources/phase_dict2D.pkl', 'rb') as file:
    phase_dict = pickle.load(file)

phase_positions = phase_dict[1]
RockPorePhase = create_phase_subdomain(phase_positions, x_min=-0.5, x_max=0.5, y_min=-0.5, y_max=0.5, Nx=800, Ny=800)

Precrack = [RockPorePhase]
'''Instantiate and run the fracture mechanics simulation'''
FracMech2D = PhaseFieldFracture2D(V, W, WW, mesh, Precrack, args, args.output_dir) 

FracMech2D.solve(total_time=0.3) # Key fracture step: 117
FracMech2D.extract_phase_field_val(phase_coeff=FracMech2D.pnew) # extract phase field value
pore_pos = FracMech2D.extract_phase_positions(threshold=0.9) # extract pore positions
FracMech2D.plot_phase_positions(pore_pos, keyword='after') # plot pore positions

FracMech2D.plot_force_disp(keyword='geomat') # plot force-displacement curve
FracMech2D.print_info() # class information

print(f'{FracMech2D.color.GREEN}Simulation completed{FracMech2D.color.RESET}!')