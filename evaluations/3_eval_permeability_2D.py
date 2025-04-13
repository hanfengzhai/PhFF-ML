from dolfin import *
import numpy as np
import argparse, sys, os
import matplotlib.pyplot as plt

sys.path.append('../src/')
from crack_geometry_utils import *
from fem_visualize_utils import mesh_visualizer
from fluid_mech_utils import DarcyFlow2D
set_log_level(50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Darcy Flow Simulation for Digital Rocks")
    parser.add_argument("-mesh_dir", "--mesh_dir", default="Markers", type=str, help='Folder for mesh & marker')
    parser.add_argument("-output", "--output_dir", default="DarcyResults", type=str, help="Output folder")
    parser.add_argument("-keyword", "--keyword", default="SphericalHole", type=str, help='Keyword for the marker array')
    args = parser.parse_args()

    np.random.seed(0)
    if args.output_dir not in os.listdir():
        os.mkdir(args.output_dir)

    mesh = Mesh()
    with XDMFFile(f"{args.mesh_dir}/markers_{args.keyword}_2D.xdmf") as mesh_file:
        mesh_file.read(mesh)
    
    markers = MeshFunction("size_t", mesh, mesh.topology().dim())
    with XDMFFile(f"{args.mesh_dir}/markers_{args.keyword}_2D.xdmf") as markers_file:
        markers_file.read(markers)

    # Create an instance of the DarcyFlow2D solver using the pre-generated mesh and markers
    darcy_solver = DarcyFlow2D(mesh=mesh, markers=markers, output_dir=args.output_dir)
    darcy_solver.solve_darcy()
    darcy_solver.print_info()