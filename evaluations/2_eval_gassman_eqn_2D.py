from dolfin import *
import numpy as np, atomman as am
import argparse, sys, os
sys.path.append('../')
from src.solid_mech_utils import Elasticity2D
from src.fem_visualize_utils import mesh_visualizer, init_color_object
from src.crack_geometry_utils import generate_spherical_hole_marker_array
colors = init_color_object()
set_log_level(50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Homogenized Elastic Moduli for Porous Media: Dry vs. Saturated")
    parser.add_argument("-mesh_dir", "--mesh_dir", default="Markers", type=str, help='Folder for mesh & marker')
    parser.add_argument("-output", "--output_dir", default="GassmanResults2D", type=str, help="Output folder")
    parser.add_argument("-keyword", "--keyword", default="SphericalHole", type=str, help='Keyword for the marker array')
    args = parser.parse_args()
    np.random.seed(0)
    
    os.makedirs(args.output_dir, exist_ok=True)
    oneGPa = 1e9 # Pa
    # --------------------------------------------------------------------------
    # 1) Generate mesh and marker array (circular pore)
    # --------------------------------------------------------------------------
    mesh = Mesh()
    with XDMFFile(f"{args.mesh_dir}/mesh_{args.keyword}_2D.xdmf") as mesh_file:
        mesh_file.read(mesh)
    
    markers = MeshFunction("size_t", mesh, mesh.topology().dim())
    with XDMFFile(f"{args.mesh_dir}/markers_{args.keyword}_2D.xdmf") as markers_file:
        markers_file.read(markers)

    # --------------------------------------------------------------------------
    # 2) Estimate porosity from marker array
    # --------------------------------------------------------------------------
    total_markers = markers.size()
    pore_count = np.sum(markers.array() == 0)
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
    dry_solver = Elasticity2D(mesh, markers, material_parameters_dry, args.output_dir)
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
    sat_solver = Elasticity2D(mesh, markers, material_parameters_sat, args.output_dir)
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