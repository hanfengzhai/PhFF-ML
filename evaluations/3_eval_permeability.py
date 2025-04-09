from dolfin import *
import numpy as np
import argparse, sys, os
import matplotlib.pyplot as plt

# Append custom src directory to find the utility functions
sys.path.append('../src/')
from crack_geometry_utils import *
from fem_visualize_utils import mesh_visualizer
from fluid_mech_utils import DarcyFlow2D
set_log_level(50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Darcy Flow Simulation for Digital Rocks")
    parser.add_argument("-Nmesh", "--mesh_num", default=100, type=int, help="Number of mesh cells")
    parser.add_argument("-Nmark", "--marker_num", default=75, type=int, help="Number of markers")
    parser.add_argument("-boxlen", "--box_length", default=10.0, type=float, help="Length of the domain")
    parser.add_argument("-output", "--output_dir", default="DarcyResults", type=str, help="Output folder")
    args = parser.parse_args()

    np.random.seed(0)
    if args.output_dir not in os.listdir():
        os.mkdir(args.output_dir)

    # Generate the mesh and marker array in the main script
    Lx = args.box_length
    Ly = args.box_length
    mesh = RectangleMesh(Point(0, 0), Point(Lx, Ly), args.mesh_num, args.mesh_num)
    visualizer = mesh_visualizer(mesh, output_folder=args.output_dir)
    nx = args.marker_num
    ny = args.marker_num
    marker_array = generate_channel_marker_array(nx, ny)
    visualizer.visualize_marker(marker_array)
    markers = create_mesh_markers(mesh, marker_array, nx, ny, Lx, Ly)
    File(os.path.join(args.output_dir, "markers.pvd")) << markers

    # Create an instance of the DarcyFlow2D solver using the pre-generated mesh and markers
    darcy_solver = DarcyFlow2D(mesh=mesh, markers=markers, output_dir=args.output_dir)
    darcy_solver.solve_darcy()