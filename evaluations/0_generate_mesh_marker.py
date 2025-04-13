from dolfin import *
import argparse, sys, os
sys.path.append('../src/')
from fem_visualize_utils import mesh_visualizer, init_color_object
from crack_geometry_utils import *

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Specify the simulation parameters")
    parser.add_argument("-Nmesh", "--mesh_num", default=100, type=int, help='Number of mesh cells')
    parser.add_argument("-Nmark", "--marker_num", default=75, type=int, help='Number of markers')
    parser.add_argument("-boxlen", "--box_length", default=10.0, type=float, help='Length of the box')
    parser.add_argument("-poro", "--porosity", default=0.3, type=float, help='Porosity of the material')
    parser.add_argument("-mesh_dir", "--mesh_dir", default="Markers", type=str, help='Folder for mesh & marker')
    parser.add_argument("-dim", "--dimension", default=2, type=int, help='Dimension of the mesh (2D or 3D)')
    parser.add_argument("-keyword", "--keyword", default="SphericalHole", type=str, help='Keyword for the marker array')
    args = parser.parse_args()

    if args.mesh_dir not in os.listdir():
        os.mkdir(args.mesh_dir)

    if args.dimension == 2: 
        Lx, Ly = args.box_length, args.box_length
        '''Create a 2D mesh (RectangleMesh)'''
        mesh = RectangleMesh(Point(0, 0), Point(Lx, Ly), args.mesh_num, args.mesh_num)
        visualizer = mesh_visualizer(mesh, output_folder=args.mesh_dir)
        '''Define marker grid dimensions'''
        nx = ny = args.marker_num
        '''Generate marker array with a circular hole'''
        # marker_array = generate_spherical_hole_marker_array(nx, ny)
        marker_array = generate_random_holes_marker_array(nx, ny, porosity=args.porosity, dimension=args.dimension, seed=123)
        '''Visualize the marker array and create the mesh markers'''
        visualizer.visualize_marker(marker_array)
        markers = create_mesh_markers_2D(mesh, marker_array, nx, ny, Lx, Ly)

    elif args.dimension == 3:
        Lx, Ly, Lz = args.box_length, args.box_length, args.box_length
        '''Create a 3D mesh (BoxMesh)'''
        mesh = BoxMesh(Point(0, 0, 0), Point(Lx, Ly, Lz), args.mesh_num, args.mesh_num, args.mesh_num)
        visualizer = mesh_visualizer(mesh, output_folder=args.mesh_dir, dim=3)
        nx = ny = nz = args.marker_num
        # marker_array = generate_spherical_hole_marker_array(nx, ny, nz, dimension=args.dimension)
        marker_array = generate_random_holes_marker_array(nx, ny, nz, porosity=args.porosity, dimension=args.dimension, seed=123)
        visualizer.visualize_marker(marker_array, slice_axis='x', slice_index=20)
        '''create_mesh_markers must be similarly updated for 3D'''
        markers = create_mesh_markers_3D(mesh, marker_array, nx, ny, nz, Lx, Ly, Lz)

    else: raise ValueError("Dimension must be either 2 or 3")

    '''Save the mesh and marker data'''
    File(f"{args.mesh_dir}/markers_{args.keyword}_{args.dimension}D.pvd") << markers
    mesh_file = XDMFFile(f"{args.mesh_dir}/mesh_{args.keyword}_{args.dimension}D.xdmf")
    mesh_file.write(mesh)
    markers_file = XDMFFile(f"{args.mesh_dir}/markers_{args.keyword}_{args.dimension}D.xdmf")
    markers_file.write(markers)

    # Uncomment the following lines to read the mesh and markers back
    # mesh_new = Mesh()
    # with XDMFFile("Markers/mesh.xdmf") as mesh_file:
    #     mesh_file.read(mesh_new)
    
    # markers_new = MeshFunction("size_t", mesh, mesh.topology().dim())
    # with XDMFFile("Markers/markers.xdmf") as markers_file:
    #     markers_file.read(markers_new)