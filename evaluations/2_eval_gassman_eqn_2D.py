from dolfin import *
import numpy as np, atomman as am
import argparse, sys, os
sys.path.append('../src/')
from solid_mech_utils import Elasticity2D
from fem_visualize_utils import mesh_visualizer, init_color_object
from crack_geometry_utils import generate_spherical_hole_marker_array, create_mesh_markers
colors = init_color_object()
set_log_level(50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Homogenized Elastic Moduli for Porous Media: Dry vs. Saturated")
    parser.add_argument("-Nmesh", "--mesh_num", default=100, type=int, help="Number of mesh cells")
    parser.add_argument("-Nmark", "--marker_num", default=75, type=int, help="Number of markers")
    parser.add_argument("-boxlen", "--box_length", default=10.0, type=float, help="Length of the domain")
    parser.add_argument("-output", "--output_dir", default="GassmanResultsDir", type=str, help="Output folder")
    args = parser.parse_args()
    np.random.seed(0)
    if args.output_dir not in os.listdir():
        os.mkdir(args.output_dir)
    oneGPa = 1e9 # Pa
    # --------------------------------------------------------------------------
    # 1) Generate mesh and marker array (circular pore)
    # --------------------------------------------------------------------------
    Lx, Ly = args.box_length, args.box_length
    mesh = RectangleMesh(Point(0, 0), Point(Lx, Ly), args.mesh_num, args.mesh_num)
    visualizer = mesh_visualizer(mesh, output_folder=args.output_dir)

    nx, ny = args.marker_num, args.marker_num
    marker_array = generate_spherical_hole_marker_array(nx, ny)
    visualizer.visualize_marker(marker_array)
    markers = create_mesh_markers(mesh, marker_array, nx, ny, Lx, Ly)
    File(f"{args.output_dir}/markers.pvd") << markers

    # --------------------------------------------------------------------------
    # 2) Estimate porosity from marker array
    # --------------------------------------------------------------------------
    total_markers = (ny + 1) * (nx + 1)
    pore_count = np.sum(marker_array == 0)
    porosity = pore_count / total_markers
    print(f"{colors.GREEN}Estimated porosity from markers:{colors.RESET}", porosity)

    # --------------------------------------------------------------------------
    # 3) Define material parameters:
    #      - Dry rock = (mineral + air)
    #      - Saturated rock = (mineral + saturating fluid).
    # --------------------------------------------------------------------------
    '''For "dry" pores (air):'''
    Y1_dry, nu1_dry = 2.903225806452e-04 * oneGPa, 0.4516129032258
    '''Mineral (rocks):'''
    Y2, nu2         = 95.29411764705883  * oneGPa, 0.058823529411764705
    '''For "saturated" pores (fluid):'''
    Y1_sat, nu1_sat = 2.999954546143e-04 * oneGPa, 0.4999772730716

    # Assign to dictionary for the solver:
    material_parameters_dry = {0: (Y1_dry, nu1_dry), 1: (Y2, nu2)}
    material_parameters_sat = {0: (Y1_sat, nu1_sat), 1: (Y2, nu2)}

    # --------------------------------------------------------------------------
    # 4) Dry Rock Simulation
    # --------------------------------------------------------------------------
    print(f"{colors.BG_GREEN}----- Dry Rock Simulation (Mineral + Air) -----{colors.RESET}")
    dry_solver = Elasticity2D(mesh, markers, material_parameters_dry)
    dry_solver.compute_stiffness_matrix(print_info=True)
    dry_solver.build_full_6x6_stiffness(print_info=True)
    dry_solver.compute_bulk_shear_moduli()
    dry_solver.print_all_moduli_from_C()
    dry_solver.characterize_moduli(print_info=True)
    dry_solver.print_info()
    
    # Output fields for the dry simulation:
    File(f"{args.output_dir}/displacement_dry.pvd") << dry_solver.u_sol
    File(f"{args.output_dir}/strain_dry.pvd") << dry_solver.eps_field
    File(f"{args.output_dir}/stress_dry.pvd") << dry_solver.sig_field

    # Effective (Hill) bulk modulus from the solver:
    K_dry = dry_solver.bulk_hill
    print(f"{colors.BLUE}Dry rock bulk modulus (Hill):{colors.RESET} {K_dry:.4e} Pa")

    # --------------------------------------------------------------------------
    # 5) Saturated Rock Simulation
    # --------------------------------------------------------------------------
    print(f"{colors.BG_GREEN}----- Saturated Rock Simulation (Mineral + Fluid) -----{colors.RESET}")
    sat_solver = Elasticity2D(mesh, markers, material_parameters_sat)
    sat_solver.compute_stiffness_matrix(print_info=True)
    sat_solver.build_full_6x6_stiffness(print_info=True)
    sat_solver.compute_bulk_shear_moduli()
    sat_solver.print_all_moduli_from_C()
    sat_solver.characterize_moduli(print_info=True)
    sat_solver.print_info()

    # Output fields for the saturated simulation:
    File(f"{args.output_dir}/displacement_sat.pvd") << sat_solver.u_sol
    File(f"{args.output_dir}/strain_sat.pvd") << sat_solver.eps_field
    File(f"{args.output_dir}/stress_sat.pvd") << sat_solver.sig_field

    K_sat_num = sat_solver.bulk_hill
    print(f"{colors.BLUE}Saturated rock bulk modulus (Hill):{colors.RESET} {K_sat_num:.4e} Pa")

    # --------------------------------------------------------------------------
    # 6) Gassmann Equation Approach
    # --------------------------------------------------------------------------
    # Assume 3D isotropic formula: K = E / 3(1 - 2nu).
    K_matrix = dry_solver.compute_isotropic_bulk_modulus(Y2, nu2)   # mineral's bulk modulus
    K_fluid  = sat_solver.compute_isotropic_bulk_modulus(Y1_sat, nu1_sat)  # saturating fluid
    # Compute Gassmann-predicted saturated modulus from the dry rock result
    K_sat_gassmann = sat_solver.gassmann_equation(K_dry, K_matrix, K_fluid, porosity)

    # --------------------------------------------------------------------------
    # 7) Compare direct "saturated" vs. Gassmann's predicted
    # --------------------------------------------------------------------------
    rel_error = abs((K_sat_num - K_sat_gassmann) / K_sat_num) * 100.0
    print("\nComparison of Saturated Rock Bulk Moduli:")
    print(f" -> {colors.BLUE}Direct Numerical Simulation:{colors.RESET}  K_sat_num      = {K_sat_num:.4e} Pa")
    print(f" -> {colors.BLUE}Gassmann Equation Prediction:{colors.RESET} K_sat_gassmann = {K_sat_gassmann:.4e} Pa")
    print(f" -> {colors.BLUE}Relative error:{colors.RESET} {rel_error:.2f}%")