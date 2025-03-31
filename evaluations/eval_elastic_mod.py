from dolfin import *
import numpy as np
import atomman as am  # Ensure atomman is installed

class SolidMechanics2D_Homogenization:
    def __init__(self, mesh, E, nu):
        self.mesh = mesh
        self.E = E
        self.nu = nu

        # Function spaces for displacement and stress/strain
        self.V = VectorFunctionSpace(mesh, "CG", 1)
        self.W = TensorFunctionSpace(mesh, "DG", 0)
        self.dx = Measure("dx", domain=self.mesh)

        # Lame parameters (for plane strain)
        self.lmbda = (E * nu) / ((1 + nu) * (1 - 2*nu))
        self.mu = E / (2*(1+nu))
    
    def strain(self, u):
        return sym(grad(u))
    
    def stress(self, u):
        eps = self.strain(u)
        return self.lmbda * tr(eps) * Identity(2) + 2 * self.mu * eps

    def solve_load_case(self, load_type):
        u_trial = TrialFunction(self.V)
        v = TestFunction(self.V)
        u_sol = Function(self.V)

        # Define boundary conditions for the load cases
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
            # Pin one corner to remove rigid-body motion.
            corner = DirichletBC(self.V.sub(1), Constant(0.0), "on_boundary && near(x[0], 0) && near(x[1], 0)")
            bcs = [bc_bottom, bc_top, corner]
        else:
            raise ValueError("Unknown load type")

        # Variational formulation: a(u,v) = 0 (no body force)
        a = inner(self.stress(u_trial), self.strain(v)) * self.dx
        L = Constant(0.0) * v[0] * self.dx

        solve(a == L, u_sol, bcs)

        # Project strain and stress for postprocessing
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
        # Strain vector: [ε_xx, ε_yy, 2ε_xy]
        # Stress vector: [σ_xx, σ_yy, σ_xy]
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
    Given the 2D effective stiffness matrix (3x3 in Voigt notation for plane strain):
      C_eff_2D = [C11_2D, C12_2D,  ? ]
    we extract effective in-plane moduli assuming:
        C11_2D = E_eff/(1-nu_eff^2)
        C12_2D = nu_eff*E_eff/(1-nu_eff^2)
        C33_2D = G_eff  where G_eff = E_eff/(2*(1+nu_eff))
    Thus, we can compute:
        nu_eff = C12_2D / C11_2D
        E_eff = C11_2D * (1 - nu_eff**2)
    Then, under the assumption that the full 3D material is isotropic,
    we compute:
        lam_eff = (nu_eff * E_eff) / ((1+nu_eff)*(1-2*nu_eff))
        mu_eff  = E_eff / (2*(1+nu_eff))
    and build the 6x6 stiffness tensor:
    
      [ C11, C12, C12,  0,    0,    0 ]
      [ C12, C11, C12,  0,    0,    0 ]
      [ C12, C12, C11,  0,    0,    0 ]
      [  0,   0,   0,  mu,    0,    0 ]
      [  0,   0,   0,   0,   mu,    0 ]
      [  0,   0,   0,   0,    0,   mu ]
    """
    # Extract effective 2D stiffness components
    C11_2D = C_eff_2D[0,0]
    C12_2D = C_eff_2D[0,1]
    C33_2D = C_eff_2D[2,2]  # effective shear modulus in 2D

    # Compute effective in-plane Poisson's ratio and Young's modulus
    nu_eff = C12_2D / C11_2D
    E_eff = C11_2D * (1 - nu_eff**2)
    # You may also check that the computed shear modulus satisfies:
    # G_eff = E_eff/(2*(1+nu_eff)) ~ C33_2D

    # Now, compute the 3D Lamé parameters for an isotropic material
    # lam_eff = (nu_eff * E_eff) / ((1+nu_eff)*(1-2*nu_eff))
    # mu_eff  = E_eff / (2*(1+nu_eff))
    C11_3D = C11_2D #lam_eff + 2*mu_eff
    C12_3D = C12_2D #lam_eff
    mu_eff = C33_2D

    # Build the full 6x6 stiffness tensor in Voigt notation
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

# ---- RUN THE 2D HOMOGENIZATION SIMULATION ----
if __name__ == "__main__":
    # Create a unit square mesh (refinement level can be adjusted)
    mesh = UnitSquareMesh(20, 20)
    E = 70e9    # Young's modulus in Pa
    nu = 0.33   # Poisson's ratio
    
    K_ref = E / (3 * (1 - 2 * nu))
    G_ref = E / (2 * (1 + nu))

    # Perform 2D plane strain homogenization
    solver = SolidMechanics2D_Homogenization(mesh, E, nu)
    C_eff_2D = solver.compute_stiffness_matrix()
    print("Effective 3x3 Stiffness Matrix C_eff (2D, Voigt notation):")
    print(C_eff_2D)
    
    # Build the full 6x6 stiffness tensor using effective in-plane moduli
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