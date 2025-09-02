from dolfin import *
import argparse, sys, os, numpy as np
import matplotlib.pyplot as plt

sys.path.append('../')
from src.crack_geometry_utils import *
from src.fem_visualize_utils import mesh_visualizer
from src.fluid_mech_utils import DarcyFlow3D
set_log_level(50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Darcy Flow Simulation for Digital Rocks (3D)")
    parser.add_argument("-mesh_dir", "--mesh_dir", default="Markers", type=str, help='Folder for mesh & marker')
    parser.add_argument("-output", "--output_dir", default="DarcyResults3D", type=str, help="Output folder")
    parser.add_argument("-keyword", "--keyword", default="SphericalHole", type=str, help='Keyword for the marker array')
    args = parser.parse_args()

    np.random.seed(0)
    os.makedirs(args.output_dir, exist_ok=True)

    # Read the 3D mesh from file (note the '_3D' in the filename)
    mesh = Mesh()
    with XDMFFile(f"{args.mesh_dir}/mesh_{args.keyword}_3D.xdmf") as mesh_file:
        mesh_file.read(mesh)

    # Read the 3D marker array (MeshFunction) from file
    markers = MeshFunction("size_t", mesh, mesh.topology().dim())
    with XDMFFile(f"{args.mesh_dir}/markers_{args.keyword}_3D.xdmf") as markers_file:
        markers_file.read(markers)

    # Create an instance of the DarcyFlow3D solver using the 3D mesh and markers.
    darcy_solver = DarcyFlow3D(mesh=mesh, markers=markers, output_dir=args.output_dir)
    darcy_solver.solve_darcy()
    darcy_solver.print_info()
