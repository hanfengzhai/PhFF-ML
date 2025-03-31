from dolfin import *
import numpy as np
import atomman as am  # Ensure atomman is installed
import sys
sys.path.append('../src')
from fem_visualize_utils import mesh_visualizer, init_color_object

class SolidMechanics2D_Homogenization:
    def __init__(self, mesh, E=None, nu=None, markers=None, material_parameters=None):
        """
        Parameters:
          mesh: The FEniCS mesh.
          E, nu: If the problem is homogeneous, the global Young's modulus and Poisson's ratio.
          markers: (Optional) A MeshFunction defining material regions.
          material_parameters: (Optional) A dictionary mapping marker values to a tuple (E, nu)
                               for that material. For example: {0: (E0, nu0), 1: (E1, nu1)}.
        """
        self.mesh = mesh
        self.dx = Measure("dx", domain=self.mesh)
        # Define function spaces for displacement and tensor fields.
        self.V = VectorFunctionSpace(mesh, "CG", 1)
        self.W = TensorFunctionSpace(mesh, "DG", 0)
        
        self.markers = markers  # This can be None for a homogeneous material.
        self.material_parameters = material_parameters

        if markers is not None and material_parameters is not None:
            # For heterogeneous materials, we create DG0 functions for the Lame parameters.
            DG0 = FunctionSpace(mesh, "DG", 0)
            self.lam_f = Function(DG0)
            self.mu_f  = Function(DG0)
            lam_array = self.lam_f.vector().get_local()
            mu_array  = self.mu_f.vector().get_local()
            # Loop over all cells and assign local properties.
            for cell in cells(mesh):
                m = markers[cell.index()]
                if m in material_parameters:
                    E_loc, nu_loc = material_parameters[m]
                else:
                    raise ValueError(f"Material marker {m} not found in material_parameters.")
                # For plane strain, compute Lame parameters.
                lam_val = (E_loc*nu_loc)/((1+nu_loc)*(1-2*nu_loc))
                mu_val  = E_loc/(2*(1+nu_loc))
                lam_array[cell.index()] = lam_val
                mu_array[cell.index()] = mu_val
            self.lam_f.vector().set_local(lam_array)
            self.mu_f.vector().set_local(mu_array)
            self.homogeneous = False
        else:
            # If no markers provided, assume homogeneous material.
            if E is None or nu is None:
                raise ValueError("For homogeneous materials, E and nu must be provided.")
            self.lmbda = (E*nu)/((1+nu)*(1-2*nu))
            self.mu    = E/(2*(1+nu))
            self.homogeneous = True

    def strain(self, u):
        return sym(grad(u))
    
    def stress(self, u):
        eps = self.strain(u)
        if self.homogeneous:
            return self.lmbda * tr(eps) * Identity(2) + 2 * self.mu * eps
        else:
            # Multiply DG0 functions (lam_f and mu_f) with cell-wise constant quantities.
            return self.lam_f * tr(eps) * Identity(2) + 2 * self.mu_f * eps

    def solve_load_case(self, load_type):
        u_trial = TrialFunction(self.V)
        v = TestFunction(self.V)
        u_sol = Function(self.V)

        # Define boundary conditions for load cases.
        bcs = []
        if load_type == "tension_x":
            bc0 = DirichletBC(self.V.sub(0), Constant(0.0), "on_boundary && near(x[0], 0)")
            bc1 = DirichletBC(self.V.sub(0), Constant(1.0), "on_boundary && near(x[0], 1)")
            bcs = [bc0, bc1]
        elif load_type == "tension_y":
            bc0 = DirichletBC(self.V.sub(1), Constant(0.0), "on_boundary && near(x[1], 0)")
            bc1 = DirichletBC(self.V.sub(1), Constant(1.0), "on_boundary && near(x[1], 1)")
            bcs = [bc0, bc1]
        elif load_type == "shear_xy":
            bc_bottom = DirichletBC(self.V.sub(0), Constant(-1.0), "on_boundary && near(x[1], 0)")
            bc_top = DirichletBC(self.V.sub(0), Constant(1.0), "on_boundary && near(x[1], 1)")
            corner = DirichletBC(self.V.sub(1), Constant(0.0), "on_boundary && near(x[0], 0) && near(x[1], 0)")
            bcs = [bc_bottom, bc_top, corner]
        else:
            raise ValueError("Unknown load type")

        # Define variational problem.
        a = inner(self.stress(u_trial), self.strain(v)) * self.dx
        L = Constant(0.0) * v[0] * self.dx

        solve(a == L, u_sol, bcs)

        # Project fields for postprocessing.
        eps_field = project(self.strain(u_sol), self.W)
        sig_field = project(self.stress(u_sol), self.W)
        vol = assemble(Constant(1.0) * self.dx)

        avg_eps = np.zeros((2,2))
        avg_sig = np.zeros((2,2))
        for i in range(2):
            for j in range(2):
                avg_eps[i,j] = assemble(eps_field[i,j] * self.dx) / vol
                avg_sig[i,j] = assemble(sig_field[i,j] * self.dx) / vol

        # Convert to Voigt notation for 2D plane strain:
        # Strain: [ε_xx, ε_yy, 2ε_xy]
        # Stress: [σ_xx, σ_yy, σ_xy]
        eps_vec = np.array([avg_eps[0,0], avg_eps[1,1], 2.0 * avg_eps[0,1]])
        sig_vec = np.array([avg_sig[0,0], avg_sig[1,1], avg_sig[0,1]])
        return eps_vec, sig_vec

    def compute_stiffness_matrix(self):
        # Use three independent load cases.
        eps_mat = np.zeros((3,3))
        sig_mat = np.zeros((3,3))
        load_cases = ["tension_x", "tension_y", "shear_xy"]
        for i, load in enumerate(load_cases):
            eps_vec, sig_vec = self.solve_load_case(load)
            eps_mat[:, i] = eps_vec
            sig_mat[:, i] = sig_vec
            print(f"Load case {load}: eps = {eps_vec}, sig = {sig_vec}")
        # Compute effective 2D stiffness matrix in Voigt notation.
        C_eff = np.dot(sig_mat, np.linalg.inv(eps_mat))
        self.C_eff_2D = C_eff
        return C_eff

# Example function to build full 6x6 stiffness tensor from effective 2D homogenization
def build_full_6x6_stiffness(C_eff_2D):
    """
    Given the 2D effective stiffness matrix (3x3 in Voigt notation for plane strain)
    extract effective moduli and build the full isotropic 6x6 stiffness tensor.
    """
    C11_2D = C_eff_2D[0,0]
    C12_2D = C_eff_2D[0,1]
    # Extract effective Poisson's ratio and Young's modulus (for plane strain):
    nu_eff = C12_2D / C11_2D
    E_eff = C11_2D * (1 - nu_eff**2)
    lam_eff = (nu_eff * E_eff) / ((1+nu_eff)*(1-2*nu_eff))
    mu_eff  = E_eff / (2*(1+nu_eff))
    C11_3D = lam_eff + 2*mu_eff
    C12_3D = lam_eff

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
    Compute bulk and shear moduli using atomman on the full 6x6 stiffness matrix.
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

# ---- RUN THE 2D HOMOGENIZATION SIMULATION ----
if __name__ == "__main__":
    # Create a unit square mesh.
    mesh = UnitSquareMesh(20, 20)
    
    visualizer = mesh_visualizer(mesh, output_folder=".")
    
    # Uncomment and adjust the following for bi-material simulation:
    # Assume marker 0 represents a "vacuum" with very low stiffness,
    # and marker 1 represents a "solid" material.
    import numpy.random as rnd
    nx, ny = 75, 75
    Lx, Ly = 10.0, 10.0
    porosity = 0.3  # Probability of marker 0
    rnd.seed(0)
    marker_array = rnd.choice([0, 1], size=(ny+1, nx+1), p=[porosity, 1-porosity])

    # Create a MeshFunction for cell markers
    markers = MeshFunction("size_t", mesh, mesh.topology().dim(), 0)

    # Assign marker values to the cells using their midpoints
    for cell in cells(mesh):
        x, y = cell.midpoint().x(), cell.midpoint().y()
        x_idx = int(round(x / Lx * nx))
        y_idx = int(round(y / Ly * ny))
        markers[cell] = int(marker_array[y_idx, x_idx])

    # Visualize the marker array
    visualizer.visualize_marker(marker_array)

    # Save markers to a file (optional)
    File("markers.pvd") << markers

    # For example, marker 0: vacuum-like properties; marker 1: solid material.
    material_parameters = {
        0: (1e-4 * 1e9, 0.49),  # Very low E for "vacuum"
        1: (70e9, 0.33)         # Solid material properties
    }
    
    # Instantiate the homogenization solver with bi-material data.
    solver = SolidMechanics2D_Homogenization(mesh, markers=markers,
                                             material_parameters=material_parameters)
    C_eff_2D = solver.compute_stiffness_matrix()
    print("Effective 3x3 Stiffness Matrix C_eff (2D, Voigt notation):")
    print(C_eff_2D)
    
    # Build the full 6x6 stiffness matrix.
    C_full = build_full_6x6_stiffness(C_eff_2D)
    print("\nFull 6x6 Stiffness Matrix C (Voigt notation, isotropic assumption):")
    print(C_full)
    
    # Compute effective moduli using atomman.
    moduli = compute_bulk_shear_moduli(C_full)
    print("\nBulk and Shear Moduli from atomman:")
    print(f"Bulk (Voigt): {moduli['bulk_voigt']}")
    print(f"Bulk (Reuss): {moduli['bulk_reuss']}")
    print(f"Bulk (Hill): {moduli['bulk_hill']}")
    print(f"Shear (Voigt): {moduli['shear_voigt']}")
    print(f"Shear (Reuss): {moduli['shear_reuss']}")
    print(f"Shear (Hill): {moduli['shear_hill']}")