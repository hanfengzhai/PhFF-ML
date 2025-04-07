from dolfin import *
import numpy as np
import argparse, sys, os
import matplotlib.pyplot as plt
sys.path.append('../src/')
from crack_geometry_utils import generate_marker_array, create_mesh_markers
from fem_visualize_utils import mesh_visualizer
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

    # Define domain dimensions
    Lx = args.box_length
    Ly = args.box_length

    # Create a rectangular mesh and visualize the digital rock geometry
    mesh = RectangleMesh(Point(0, 0), Point(Lx, Ly), args.mesh_num, args.mesh_num)
    visualizer = mesh_visualizer(mesh, output_folder=args.output_dir)

    # Generate the marker array (e.g., a circular pore) and create mesh markers
    nx = args.marker_num
    ny = args.marker_num
    marker_array = generate_marker_array(nx, ny)
    visualizer.visualize_marker(marker_array)
    markers = create_mesh_markers(mesh, marker_array, nx, ny, Lx, Ly)
    File(f"{args.output_dir}/markers.pvd") << markers

    # Set Darcy parameters
    mu = 1.0  # fluid viscosity (assumed constant)
    # Define permeability (κ) for each phase:
    # Marker 0: pore space (high permeability), Marker 1: rock matrix (low permeability)
    permeability = {
         0: 1e-9,   # pore space permeability (e.g., in m^2)
         1: 1e-18   # rock matrix permeability
    }
    
    # Create FunctionSpace for the pressure field (scalar Lagrange elements)
    V = FunctionSpace(mesh, "Lagrange", 1)
    dx_sub = Measure("dx", domain=mesh, subdomain_data=markers)

    # Define Dirichlet boundary conditions: p = 1 at left, p = 0 at right
    p_left = Constant(1.0)
    p_right = Constant(0.0)
    def left_boundary(x, on_boundary):
        return on_boundary and near(x[0], 0)
    def right_boundary(x, on_boundary):
        return on_boundary and near(x[0], Lx)
    
    bc_left = DirichletBC(V, p_left, left_boundary)
    bc_right = DirichletBC(V, p_right, right_boundary)
    bcs = [bc_left, bc_right]

    # Define the variational problem for pressure: find p such that
    #   Σₘ (κₘ/μ)*∫₍Ωₘ₎ ∇p·∇v dx = 0  for all test functions v
    p = TrialFunction(V)
    v = TestFunction(V)
    a = 0
    for mat_id, kappa in permeability.items():
        a += (kappa/mu)*inner(grad(p), grad(v))*dx_sub(mat_id)
    L_form = Constant(0.0)*v*dx

    # Solve the pressure problem
    p_sol = Function(V)
    solve(a == L_form, p_sol, bcs)
    File(f"{args.output_dir}/pressure.pvd") << p_sol

    # To compute the Darcy velocity q = - (κ/μ)*∇p, we need to define a spatially varying coefficient.
    # Create a DG0 space to represent the piecewise constant coefficient κ/μ.
    V0 = FunctionSpace(mesh, "DG", 0)
    kappa_over_mu = Function(V0)
    cell_values = kappa_over_mu.vector().get_local()
    dofmap = V0.dofmap()
    for cell in cells(mesh):
        mat_id = markers[cell]
        cell_dof = dofmap.cell_dofs(cell.index())[0]
        cell_values[cell_dof] = permeability[mat_id] / mu
    kappa_over_mu.vector().set_local(cell_values)
    kappa_over_mu.vector().apply("insert")

    # Define a discontinuous vector space for the Darcy velocity field
    V_vec = VectorFunctionSpace(mesh, "DG", 0)
    q = project(-kappa_over_mu * grad(p_sol), V_vec)
    File(f"{args.output_dir}/velocity.pvd") << q

    # Compute the average x-direction flux over the domain (q[0]) 
    # Note: Since the flow is driven by a unit pressure drop (1.0), effective permeability k_eff is
    #       k_eff = - (q_avg * mu * Lx)   (the minus sign cancels since q_avg is negative)
    q_avg = assemble(q[0]*dx) / Ly
    k_eff = q_avg * mu * Lx
    print("Effective permeability estimated from Darcy simulation:", k_eff)

    # Plot the pressure and velocity fields
    plt.figure()
    plot(p_sol, cmap='jet')
    # Get the min and max values for normalization
    pmin, pmax = p_sol.vector().min(), p_sol.vector().max()
    # Create a ScalarMappable with the same colormap and normalization range
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=pmin, vmax=pmax))
    sm.set_array([])  # dummy array for the ScalarMappable
    plt.colorbar(sm, format="%.2e")
    plt.title("Pressure field")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "pressure.png"), dpi=300)

    plt.figure()
    plot(q, cmap='jet')
    vmin, vmax = q.vector().min(), q.vector().max()
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    plt.colorbar(sm, format="%.2e")
    plt.title("Darcy velocity field")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "velocity.png"), dpi=300)