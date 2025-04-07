from dolfin import *
import numpy as np, atomman as am
import argparse, sys, os
sys.path.append('../src/')
from solid_mech_utils import SolidMech2D_Homogenization
from fem_visualize_utils import mesh_visualizer
from crack_geometry_utils import generate_marker_array, create_mesh_markers

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Specify the simulation parameters")
    parser.add_argument("-Nmesh", "--mesh_num", default=100, type=int, help='Number of mesh cells')
    parser.add_argument("-Nmark", "--marker_num", default=75, type=int, help='Number of markers')
    parser.add_argument("-boxlen", "--box_length", default=10.0, type=float, help='Length of the box')
    parser.add_argument("-poro", "--porosity", default=0.3, type=float, help='Porosity of the material')
    parser.add_argument("-output", "--output_dir", default="ElasModResultsDir", type=str, help='Output folder')
    args = parser.parse_args()

    np.random.seed(0)
    if args.output_dir not in os.listdir():
        os.mkdir(args.output_dir)

    Lx, Ly = args.box_length, args.box_length
    mesh = RectangleMesh(Point(0, 0), Point(Lx, Ly), args.mesh_num, args.mesh_num)
    visualizer = mesh_visualizer(mesh, output_folder=args.output_dir)

    '''Define marker grid dimensions'''
    nx, ny = args.marker_num, args.marker_num
    '''Generate marker array with a circular hole'''
    marker_array = generate_marker_array(nx, ny)

    '''Visualize the marker array and create the mesh markers'''
    visualizer.visualize_marker(marker_array)
    markers = create_mesh_markers(mesh, marker_array, nx, ny, Lx, Ly)
    File(f"{args.output_dir}/markers.pvd") << markers

    material_parameters = {# (Young's modulus, Poisson's ratio -- taking solid assumption) 
        0: (1e-2, 0.49),  # -- for the hole phase (e.g., air, water, etc.)
        1: (70e9, 0.33)}   # --- for matrix phase (e.g., mineral, concrete, etc.)

    '''Input the geometry of the 2D heterogeneous material'''
    FEM_solver = SolidMech2D_Homogenization(mesh, markers, material_parameters)

    FEM_solver.compute_stiffness_matrix(print_info=True)
    FEM_solver.build_full_6x6_stiffness(print_info=True)
    FEM_solver.compute_bulk_shear_moduli()
    FEM_solver.print_all_moduli_from_C()
    FEM_solver.characterize_moduli(print_info=True)
    '''Finish solution'''
    FEM_solver.print_info()