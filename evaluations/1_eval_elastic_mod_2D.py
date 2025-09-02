from dolfin import *
import argparse, sys, os
sys.path.append('../')
from src.solid_mech_utils import Elasticity2D
from src.fem_visualize_utils import mesh_visualizer, init_color_object
from src.crack_geometry_utils import *
set_log_level(50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Specify the simulation parameters")
    parser.add_argument("-mesh_dir", "--mesh_dir", default="Markers", type=str, help='Folder for mesh & marker')
    parser.add_argument("-output", "--output_dir", default="ElasModResults2D", type=str, help='Output folder')
    parser.add_argument("-keyword", "--keyword", default="SphericalHole", type=str, help='Keyword for the marker array')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    mesh = Mesh()
    with XDMFFile(f"{args.mesh_dir}/mesh_{args.keyword}_2D.xdmf") as mesh_file:
        mesh_file.read(mesh)
    
    markers = MeshFunction("size_t", mesh, mesh.topology().dim())
    with XDMFFile(f"{args.mesh_dir}/markers_{args.keyword}_2D.xdmf") as markers_file:
        markers_file.read(markers)

    material_parameters = {# (Young's modulus, Poisson's ratio -- taking solid assumption) 
        0: (1e-2, 0.49),  # -- for the hole phase (e.g., air, water, etc.)
        1: (70e9, 0.33)}   # --- for matrix phase (e.g., mineral, concrete, etc.)

    '''Input the geometry of the 2D heterogeneous material'''
    FEM_solver = Elasticity2D(mesh, markers, material_parameters, args.output_dir)
    '''Solve the 2D linear elasticity problem'''
    FEM_solver.compute_stiffness_matrix(print_info=True)
    FEM_solver.build_full_6x6_stiffness(print_info=True)
    FEM_solver.compute_bulk_shear_moduli()
    FEM_solver.print_all_moduli_from_C()
    FEM_solver.characterize_moduli(print_info=True)
    '''Finish solution'''
    FEM_solver.print_info()

    '''Post-process the results'''
    File(f"{args.output_dir}/displacement.pvd") << FEM_solver.u_sol
    File(f"{args.output_dir}/strain.pvd") << FEM_solver.eps_field
    File(f"{args.output_dir}/stress.pvd") << FEM_solver.sig_field