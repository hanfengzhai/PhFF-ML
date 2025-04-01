from dolfin import *
import numpy as np
import argparse
import atomman as am  # Ensure atomman is installed

# ----------------------- Bi-material homogenization class -----------------------
class BiMaterialSolidMechanics2D_Homogenization:
    def __init__(self, mesh, markers, material_parameters):
        """
        mesh: a FEniCS Mesh
        markers: MeshFunction on cells indicating the material (e.g. 0 for void, 1 for solid)
        material_parameters: dictionary {material_id: (E, nu)}
        """
        self.mesh = mesh
        self.markers = markers
        self.material_parameters = material_parameters

        self.V = VectorFunctionSpace(mesh, "CG", 1)
        self.W = TensorFunctionSpace(mesh, "DG", 0)
        # Define dx measure with subdomain_data for integration on different materials
        self.dx = Measure("dx", domain=mesh, subdomain_data=markers)
        
    def strain(self, u):
        return sym(grad(u))
    
    def cell_stress(self, eps, mat_id):
        E, nu = self.material_parameters[mat_id]
        lmbda = (E * nu) / ((1 + nu) * (1 - 2*nu))
        mu = E / (2*(1+nu))
        # Ensure eps is reshaped to a 2x2 array
        eps_mat = np.array(eps).reshape(2, 2)
        return lmbda * np.trace(eps_mat) * np.eye(2) + 2 * mu * eps_mat
    
    def solve_load_case(self, load_type):
        u_trial = TrialFunction(self.V)
        v = TestFunction(self.V)
        u_sol = Function(self.V)
        
        # Boundary conditions
        bcs = []
        if load_type == "tension_x":
            bc0 = DirichletBC(self.V.sub(0), Constant(0.0), "on_boundary && near(x[0], 0)")
            bc1 = DirichletBC(self.V.sub(0), Constant(1.0), "on_boundary && near(x[0], {L})".format(L=self.mesh.coordinates()[:,0].max()))
            bcs = [bc0, bc1]
        elif load_type == "tension_y":
            bc0 = DirichletBC(self.V.sub(1), Constant(0.0), "on_boundary && near(x[1], 0)")
            bc1 = DirichletBC(self.V.sub(1), Constant(1.0), "on_boundary && near(x[1], {L})".format(L=self.mesh.coordinates()[:,1].max()))
            bcs = [bc0, bc1]
        elif load_type == "shear_xy":
            bc_bottom = DirichletBC(self.V.sub(0), Constant(-1.0), "on_boundary && near(x[1], 0)")
            bc_top = DirichletBC(self.V.sub(0), Constant(1.0), "on_boundary && near(x[1], {L})".format(L=self.mesh.coordinates()[:,1].max()))
            # Pin one corner to remove rigid body motion
            corner = DirichletBC(self.V.sub(1), Constant(0.0), "on_boundary && near(x[0], 0) && near(x[1], 0)")
            bcs = [bc_bottom, bc_top, corner]
        else:
            raise ValueError("Unknown load type")

        # Build the weak form by summing contributions from each material region
        a = 0
        for mat_id, (E, nu) in self.material_parameters.items():
            # Compute Lamé parameters for the current material
            lmbda = (E * nu) / ((1 + nu) * (1 - 2*nu))
            mu = E / (2*(1+nu))
            # For this material region, the stress-strain relation is:
            # sigma = lmbda*tr(eps)*I + 2*mu*eps.
            # We add its contribution weighted by the integration measure over that subdomain.
            a += inner(lmbda*tr(self.strain(u_trial))*Identity(2) + 2*mu*self.strain(u_trial),
                       self.strain(v)) * self.dx(mat_id)
        
        L = Constant(0.0) * v[0] * dx  # Right-hand side is zero body forces
        
        solve(a == L, u_sol, bcs)
        
        # Compute the strain field (projected onto a DG0 space)
        eps_field = project(self.strain(u_sol), self.W)
        
        # Compute the stress field cell-by-cell (since stress is material-dependent)
        sig_field = Function(self.W)
        sig_array = sig_field.vector().get_local().copy()
        # The tensor space has one degree of freedom per cell (as a flattened 2x2)
        cell2dofs = self.W.dofmap().cell_dofs
        # Loop over cells and compute the stress based on the material marker
        for cell in cells(self.mesh):
            eps_val = eps_field(cell.midpoint())
            mat_id = self.markers[cell]
            stress_val = self.cell_stress(eps_val, mat_id)
            # stress_val is a 2x2 numpy array. We flatten it in row-major order.
            dofs = cell2dofs(cell.index())
            sig_array[dofs] = stress_val.flatten()
        sig_field.vector().set_local(sig_array)
        sig_field.vector().apply("insert")
        
        # Compute volume (over entire domain)
        vol = assemble(Constant(1.0)*dx(domain=self.mesh))
        
        # Average strain and stress in tensor form
        avg_eps = np.zeros((2,2))
        avg_sig = np.zeros((2,2))
        for i in range(2):
            for j in range(2):
                avg_eps[i,j] = assemble(eps_field[i,j]*dx(domain=self.mesh)) / vol
                avg_sig[i,j] = assemble(sig_field[i,j]*dx(domain=self.mesh)) / vol

        # Convert to Voigt notation for 2D plane strain:
        # Strain vector: [ε_xx, ε_yy, 2ε_xy]; Stress vector: [σ_xx, σ_yy, σ_xy]
        eps_vec = np.array([avg_eps[0,0], avg_eps[1,1], 2.0 * avg_eps[0,1]])
        sig_vec = np.array([avg_sig[0,0], avg_sig[1,1], avg_sig[0,1]])
        return eps_vec, sig_vec

    def compute_stiffness_matrix(self):
        # Define the three independent load cases
        eps_mat = np.zeros((3,3))
        sig_mat = np.zeros((3,3))
        load_cases = ["tension_x", "tension_y", "shear_xy"]
        for i, load in enumerate(load_cases):
            eps_vec, sig_vec = self.solve_load_case(load)
            eps_mat[:, i] = eps_vec
            sig_mat[:, i] = sig_vec
            print(f"Load case {load}: eps = {eps_vec}, sig = {sig_vec}")
            
        # Effective 2D stiffness matrix in Voigt notation: sig = C_eff * eps
        C_eff = np.dot(sig_mat, np.linalg.inv(eps_mat))
        self.C_eff_2D = C_eff
        return C_eff

def build_full_6x6_stiffness(C_eff_2D):
    """
    Build a full 6x6 isotropic stiffness matrix from the effective 2D moduli.
    Here we assume the in-plane modulus (C11_2D) and coupling (C12_2D) from homogenization,
    and use the effective 2D shear modulus (C33_2D) as mu.
    """
    C11_2D = C_eff_2D[0,0]
    C12_2D = C_eff_2D[0,1]
    C33_2D = C_eff_2D[2,2]  # effective shear modulus
    
    # Effective in-plane Poisson's ratio and Young's modulus (approximate)
    nu_eff = C12_2D / C11_2D
    E_eff = C11_2D * (1 - nu_eff**2)
    
    # For 3D, assume:
    C11_3D = C11_2D
    C12_3D = C12_2D
    mu_eff = C33_2D
    
    C_full = np.array([
        [C11_3D, C12_3D, C12_3D,    0,      0,      0],
        [C12_3D, C11_3D, C12_3D,    0,      0,      0],
        [C12_3D, C12_3D, C11_3D,    0,      0,      0],
        [    0,      0,      0,  mu_eff,     0,      0],
        [    0,      0,      0,      0,  mu_eff,     0],
        [    0,      0,      0,      0,      0,  mu_eff]
    ])
    return C_full

def compute_bulk_shear_moduli(C_full):
    """
    Compute the bulk and shear moduli using atomman on the full 6x6 stiffness matrix.
    """
    C = am.ElasticConstants(Cij=C_full)
    bulk_voigt  = C.bulk("Voigt")
    bulk_reuss  = C.bulk("Reuss")
    bulk_hill   = C.bulk("Hill")
    shear_voigt = C.shear("Voigt")
    shear_reuss = C.shear("Reuss")
    shear_hill  = C.shear("Hill")
    
    return {
        "bulk_voigt": bulk_voigt,
        "bulk_reuss": bulk_reuss,
        "bulk_hill": bulk_hill,
        "shear_voigt": shear_voigt,
        "shear_reuss": shear_reuss,
        "shear_hill": shear_hill,
    }

# ----------------------- Mesh, marker, and argument parsing -----------------------
def mesh_visualizer(mesh, output_folder="."):
    # Simple visualizer class to write the mesh to file
    class Visualizer:
        def __init__(self, mesh, output_folder):
            self.mesh = mesh
            self.output_folder = output_folder
        def visualize_marker(self, marker_array):
            import matplotlib.pyplot as plt
            plt.imshow(marker_array, origin="lower", cmap="viridis")
            plt.colorbar(label="Marker")
            plt.title("Material marker distribution")
            plt.savefig(f"{self.output_folder}/marker_array.png")
            plt.close()
    return Visualizer(mesh, output_folder)

if __name__ == "__main__":
    # Parse input arguments
    parser = argparse.ArgumentParser(description="Specify the simulation parameters")
    parser.add_argument("-Nmesh", "--mesh_num", default=100, type=int, help='Number of mesh cells')
    parser.add_argument("-Nmark", "--marker_num", default=75, type=int, help='Number of markers')
    parser.add_argument("-boxlen", "--box_length", default=10.0, type=float, help='Length of the box')
    parser.add_argument("-poro", "--porosity", default=0.3, type=float, help='Porosity of the material')
    args = parser.parse_args()
    np.random.seed(0)

    # Create a RectangleMesh spanning [0,Lx] x [0,Ly]
    Lx, Ly = args.box_length, args.box_length
    mesh = RectangleMesh(Point(0, 0), Point(Lx, Ly), args.mesh_num, args.mesh_num)

    visualizer = mesh_visualizer(mesh, output_folder=".")
    
    nx, ny = args.marker_num, args.marker_num
    # Create a marker array with ones (default material = 1)
    marker_array = np.ones((ny+1, nx+1))
    
    # Create a spherical hole in the middle (material 0)
    center_x = int(nx / 2)
    center_y = int(ny / 2)
    radius = int(min(nx, ny) / 4)
    for i in range(ny+1):
        for j in range(nx+1):
            if (i - center_y)**2 + (j - center_x)**2 <= radius**2:
                marker_array[i, j] = 0

    # Create a MeshFunction for markers on cells
    markers = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)
    for cell in cells(mesh):
        x, y = cell.midpoint().x(), cell.midpoint().y()
        # Map from physical coordinates to marker_array indices
        x_idx = min(int(round(x / Lx * nx)), nx)
        y_idx = min(int(round(y / Ly * ny)), ny)
        markers[cell] = int(marker_array[y_idx, x_idx])
    
    # Count cells with material 0
    num_zero = sum(1 for cell in cells(mesh) if markers[cell] == 0)
    print("Total number of cells with material 0:", num_zero)
    
    # Save marker visualization and markers for ParaView
    visualizer.visualize_marker(marker_array)
    File("markers.pvd") << markers
    
    # Define material parameters: 0 => "vacuum-like", 1 => solid
    material_parameters = {
        0: (1e-2, 0.49),  # (Young's modulus, Poisson's ratio)
        1: (70e9, 0.33)
    }
    
    # ----------------------- Run Bi-material Homogenization -----------------------
    solver = BiMaterialSolidMechanics2D_Homogenization(mesh, markers, material_parameters)
    C_eff_2D = solver.compute_stiffness_matrix()
    print("Effective 3x3 Stiffness Matrix C_eff (2D, Voigt notation):")
    print(C_eff_2D)
    
    # Build full 6x6 stiffness tensor based on effective in-plane moduli
    C_full = build_full_6x6_stiffness(C_eff_2D)
    print("\nFull 6x6 Stiffness Matrix C (Voigt notation, isotropic assumption):")
    print(C_full)
    
    # Compute effective moduli using atomman on the 6x6 matrix
    moduli = compute_bulk_shear_moduli(C_full)
    print("\nBulk and Shear Moduli from atomman:")
    print(f"Bulk (Voigt): {moduli['bulk_voigt']}")
    print(f"Bulk (Reuss): {moduli['bulk_reuss']}")
    print(f"Bulk (Hill): {moduli['bulk_hill']}")
    print(f"Shear (Voigt): {moduli['shear_voigt']}")
    print(f"Shear (Reuss): {moduli['shear_reuss']}")
    print(f"Shear (Hill): {moduli['shear_hill']}")

    # Compute reference bulk and shear moduli for a single material
    K_ref = E / (3 * (1 - 2 * nu))
    G_ref = E / (2 * (1 + nu))

    print("Reference Bulk Modulus, K_ref =", K_ref)
    print("Reference Shear Modulus, G_ref =", G_ref)

    # If you have computed effective moduli (for example, from atomman)
    # as in the variable moduli (with keys 'bulk_hill' and 'shear_hill'),
    # you can compare them as follows:
    print("\nEffective moduli from homogenization (Hill averages):")
    print("Bulk Modulus (Hill) =", moduli['bulk_hill'])
    print("Shear Modulus (Hill) =", moduli['shear_hill'])

    # Optionally, compute the relative error:
    bulk_error = abs(moduli['bulk_hill'] - K_ref) / K_ref * 100
    shear_error = abs(moduli['shear_hill'] - G_ref) / G_ref * 100

    print("\nRelative Error:")
    print("Bulk modulus error: {:.2f}%".format(bulk_error))
    print("Shear modulus error: {:.2f}%".format(shear_error))