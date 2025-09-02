from dolfin import *
import argparse, sys, os
sys.path.append('../')
from src.solid_mech_utils import Elasticity3D
from src.fem_visualize_utils import mesh_visualizer, init_color_object
from src.crack_geometry_utils import *
set_log_level(50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Specify the simulation parameters")
    parser.add_argument("-mesh_dir", "--mesh_dir", default="Markers", type=str, help='Folder for mesh & marker')
    parser.add_argument("-output", "--output_dir", default="ElasModResults3D", type=str, help='Output folder')
    parser.add_argument("-keyword", "--keyword", default="SphericalHole", type=str, help='Keyword for the marker array')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Read the 3D mesh from an XDMF file (assumed to be generated previously)
    mesh = Mesh()
    with XDMFFile(f"{args.mesh_dir}/mesh_{args.keyword}_3D.xdmf") as mesh_file:
        mesh_file.read(mesh)
    
    # Read the 3D marker data as a MeshFunction (cell data)
    markers = MeshFunction("size_t", mesh, mesh.topology().dim())
    with XDMFFile(f"{args.mesh_dir}/markers_{args.keyword}_3D.xdmf") as markers_file:
        markers_file.read(markers)

    # Define the material parameters
    # Key: material phase (0 for hole, 1 for solid), Value: (Young's modulus, Poisson's ratio)
    material_parameters = {
        0: (1e-2, 0.49),  # Hole phase (e.g., fluid)
        1: (70e9, 0.33)   # Matrix phase (e.g., mineral, concrete)
    }

    '''Input the geometry of the 3D heterogeneous material'''
    FEM_solver = Elasticity3D(mesh, markers, material_parameters, args.output_dir)
    '''Solve the 3D linear elasticity problem by computing effective stiffness'''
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