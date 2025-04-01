from dolfin import *
import numpy as np
import argparse, sys, os
import atomman as am  # Ensure atomman is installed
sys.path.append('../src/')
from solid_mech_utils import SolidMech2D_Homogenization
from fem_visualize_utils import mesh_visualizer, init_color_object
color = init_color_object()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Specify the simulation parameters")
    parser.add_argument("-Nmesh", "--mesh_num", default=100, type=int, help='Number of mesh cells')
    parser.add_argument("-Nmark", "--marker_num", default=75, type=int, help='Number of markers')
    parser.add_argument("-boxlen", "--box_length", default=10.0, type=float, help='Length of the box')
    parser.add_argument("-poro", "--porosity", default=0.3, type=float, help='Porosity of the material')
    parser.add_argument("-output", "--output_dir", default="ElasModTestResDir", type=str, help='Output folder')
    args = parser.parse_args()
    np.random.seed(0)
    if args.output_dir not in os.listdir():
        os.mkdir(args.output_dir)

    Lx, Ly = args.box_length, args.box_length
    mesh = RectangleMesh(Point(0, 0), Point(Lx, Ly), args.mesh_num, args.mesh_num)
    visualizer = mesh_visualizer(mesh, output_folder=args.output_dir)
    
    nx, ny = args.marker_num, args.marker_num
    marker_array = np.ones((ny+1, nx+1))
    
    center_x, center_y = int(nx / 2), int(ny / 2)
    radius = int(min(nx, ny) / 4)
    
    markers = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)
    for cell in cells(mesh):
        x, y = cell.midpoint().x(), cell.midpoint().y()
        x_idx = min(int(round(x / Lx * nx)), nx)
        y_idx = min(int(round(y / Ly * ny)), ny)
        markers[cell] = int(marker_array[y_idx, x_idx])

    visualizer.visualize_marker(marker_array)
    File(f"{args.output_dir}/markers.pvd") << markers
    
    material_parameters = {
                        0: (1e-2, 0.49),  # (Young's modulus, Poisson's ratio)
                        1: (70e9, 0.33)}
    
    FEM_solver = SolidMech2D_Homogenization(mesh, markers, material_parameters)
    
    FEM_solver.compute_stiffness_matrix(print_info=True)
    FEM_solver.build_full_6x6_stiffness(print_info=True)
    
    FEM_solver.compute_bulk_shear_moduli()
    FEM_solver.print_all_moduli_from_C()
    
    FEM_solver.characterize_moduli(print_info=True)
    FEM_solver.print_info()

    if np.allclose(FEM_solver.bulk_hill / FEM_solver.K_solid, 1.0):
        print(f'test for bulk moduli using Hill avg. {color.GREEN}PASSED{color.RESET}')
    if np.allclose(FEM_solver.shear_hill / FEM_solver.G_solid, 1.0):
        print(f'test for shear moduli using Hill avg. {color.GREEN}PASSED{color.RESET}')