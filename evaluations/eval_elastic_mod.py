from dolfin import *
from mshr import *
import numpy as np

# Define a subdomain for the bottom-left corner
class BottomLeft(SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and near(x[0], -0.5, 1e-2) and near(x[1], -0.5, 1e-2)

class solid_mechanics:
    def __init__(self, mesh, E, nu):
        self.mesh = mesh
        self.E = E
        self.nu = nu

        # Function spaces: V for displacement (vector), W for stress/strain (tensor)
        self.V = VectorFunctionSpace(mesh, "CG", 1)
        self.W = TensorFunctionSpace(mesh, "DG", 0)

        # Lame parameters
        self.lmbda = (E * nu) / ((1 + nu) * (1 - 2 * nu))
        self.mu    = E / (2 * (1 + nu))

        # Integration measure on the mesh
        self.dx = Measure("dx", domain=self.mesh)

    def strain(self, u):
        """Compute the small-strain tensor."""
        return sym(grad(u))

    def stress(self, u):
        """Compute stress tensor using Hooke's law."""
        eps = self.strain(u)
        return self.lmbda * tr(eps) * Identity(u.geometric_dimension()) + 2 * self.mu * eps

    def solve_load_case(self, load_type):
        """
        Solve the static elasticity problem for a given load case and return the
        volume-averaged strain and stress vectors in Voigt notation.
        """
        u_trial = TrialFunction(self.V)
        v = TestFunction(self.V)
        u_sol = Function(self.V)

        # Define boundary conditions according to load_type
        if load_type == "tension_x":
            bc_left  = DirichletBC(self.V.sub(0), Constant(0.0), "on_boundary && near(x[0], -0.5)")
            bc_right = DirichletBC(self.V.sub(0), Constant(1.0), "on_boundary && near(x[0], 0.5)")
            bcs = [bc_left, bc_right]
        elif load_type == "tension_y":
            bc_bottom = DirichletBC(self.V.sub(1), Constant(0.0), "on_boundary && near(x[1], -0.5)")
            bc_top    = DirichletBC(self.V.sub(1), Constant(1.0), "on_boundary && near(x[1], 0.5)")
            bcs = [bc_bottom, bc_top]
        elif load_type == "shear_xy":
            # Impose horizontal displacement for shear: u_x = -1 at bottom, u_x = 1 at top.
            bc_bottom = DirichletBC(self.V.sub(0), Constant(-1.0), "on_boundary && near(x[1], -0.5)")
            bc_top    = DirichletBC(self.V.sub(0), Constant(1.0), "on_boundary && near(x[1], 0.5)")
            # Remove rigid body motion by pinning u_y at the bottom-left corner.
            corner = BottomLeft()
            bc_corner = DirichletBC(self.V.sub(1), Constant(0.0), corner)
            bcs = [bc_bottom, bc_top, bc_corner]
        else:
            raise ValueError("Unknown load type")

        # Define the variational problem
        a = inner(self.stress(u_trial), self.strain(v)) * self.dx
        L = Constant(0.0) * v[0] * self.dx
        solve(a == L, u_sol, bcs)

        # Project the computed fields to discontinuous spaces for accurate integration
        eps_field = project(self.strain(u_sol), self.W)
        sig_field = project(self.stress(u_sol), self.W)

        # Compute the domain volume
        vol = assemble(Constant(1.0) * self.dx)

        # Compute the volume-averaged components of strain and stress (2x2 tensors)
        avg_eps = np.zeros((2,2))
        avg_sig = np.zeros((2,2))
        for i in range(2):
            for j in range(2):
                avg_eps[i,j] = assemble(eps_field[i,j] * self.dx) / vol
                avg_sig[i,j] = assemble(sig_field[i,j] * self.dx) / vol

        # Convert 2x2 tensors to Voigt notation: [xx, yy, xy]
        eps_vec = np.array([avg_eps[0,0], avg_eps[1,1], avg_eps[0,1]])
        sig_vec = np.array([avg_sig[0,0], avg_sig[1,1], avg_sig[0,1]])
        return eps_vec, sig_vec

    def compute_effective_stiffness(self):
        """
        For each load case, impose a unit average strain and extract the corresponding
        volume-averaged stress as a column of the effective stiffness matrix.
        """
        load_cases = ["tension_x", "tension_y", "shear_xy"]
        C_eff = np.zeros((3,3))
        for i, load in enumerate(load_cases):
            eps_vec, sig_vec = self.solve_load_case(load)
            # Ideally, eps_vec should match the prescribed unit strain.
            # The computed sig_vec is then used as the corresponding column of C_eff.
            C_eff[:, i] = sig_vec
        # Enforce symmetry of the effective stiffness tensor
        C_eff = 0.5 * (C_eff + C_eff.T)
        self.C = C_eff
        return C_eff

    def compute_bulk_and_shear_modulus(self):
        """
        Compute homogenized bulk (K) and shear (G) moduli from the effective stiffness tensor.
        For a 2D material in Voigt notation:
          K = (C11 + C22 + C12) / 3
          G = C33
        """
        C = self.compute_effective_stiffness()
        K = (C[0,0] + C[1,1] + C[0,1]) / 3.0
        G = C[2,2]
        self.K_voigt = K
        self.G_voigt = G
        return K, G

# ---- RUN THE SIMULATION FOR HOMOGENIZATION ----
if __name__ == "__main__":
    # Create a mesh for the domain [-0.5, 0.5] x [-0.5, 0.5]
    mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), 100)

    # Material properties: Young's modulus and Poisson's ratio
    E = 1.0e10  # Pa
    nu = 0.22

    # Instantiate the simulation
    solid = solid_mechanics(mesh, E, nu)

    # Compute effective stiffness and then bulk and shear moduli
    C_eff = solid.compute_effective_stiffness()
    K, G = solid.compute_bulk_and_shear_modulus()

    print("Effective Stiffness Tensor C (Voigt, 3x3):")
    print(C_eff)
    print(f"Homogenized Bulk Modulus (K): {K:.3e} Pa")
    print(f"Homogenized Shear Modulus (G): {G:.3e} Pa")