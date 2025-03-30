from dolfin import *
import numpy as np
from mshr import *

class solid_mechanics:
    def __init__(self, mesh, E, nu):
        self.mesh = mesh
        self.E = E
        self.nu = nu

        # Define function spaces
        self.V = VectorFunctionSpace(mesh, "CG", 1)  # Displacement space
        self.W = TensorFunctionSpace(mesh, "DG", 0)  # Stress and strain fields

        # Lame parameters
        self.lmbda = (E * nu) / ((1 + nu) * (1 - 2 * nu))
        self.mu = E / (2 * (1 + nu))
        self.dx = Measure("dx", domain=self.mesh)

    def strain(self, u):
        """Compute small-strain tensor."""
        return sym(grad(u))

    def stress(self, u):
        """Compute stress tensor using Hooke's law."""
        eps = self.strain(u)
        return self.lmbda * tr(eps) * Identity(2) + 2 * self.mu * eps

    def solve_for_loading(self, traction, loading_type):
        """Solve for displacement, stress, and strain under a given traction load."""
        # Define trial and test functions
        u = TrialFunction(self.V)
        v = TestFunction(self.V)
        u_sol = Function(self.V)

        # Define weak form
        a = inner(self.stress(u), self.strain(v)) * dx
        L = dot(traction, v) * ds  # External traction

        # Define boundary conditions
        bcs = [DirichletBC(self.V, Constant((0.0, 0.0)), "on_boundary && near(x[0], -0.5)")]

        # Apply additional conditions for shear
        if loading_type == "shear_xy":
            shear_bc = DirichletBC(self.V.sub(1), Constant(1.0), "on_boundary && near(x[0], 0.5)")
            bcs.append(shear_bc)

        # Solve system
        solve(a == L, u_sol, bcs)

        # Compute projected stress and strain
        sigma = project(self.stress(u_sol), self.W)
        epsilon = project(self.strain(u_sol), self.W)

        return sigma, epsilon
    
    def compute_average_tensor(self, tensor_field):
        """Compute the average of a tensor field component-wise."""
        num_components = tensor_field.ufl_shape[0] * tensor_field.ufl_shape[1]
        avg_tensor = np.zeros((tensor_field.ufl_shape[0], tensor_field.ufl_shape[1]))

        for i in range(tensor_field.ufl_shape[0]):
            for j in range(tensor_field.ufl_shape[1]):
                avg_tensor[i, j] = assemble(tensor_field[i, j] * self.dx) / assemble(Constant(1.0) * self.dx)

        return avg_tensor

    def compute_effective_stiffness(self):
        """Compute the homogenized stiffness tensor using volume averaging."""
        # Define three loading cases
        load_cases = {
            "tension_x": Constant((1.0, 0.0)),
            "tension_y": Constant((0.0, 1.0)),
            "shear_xy": Constant((0.0, 0.0))  # Adjusted via BC later
        }

        C = np.zeros((3, 3))  # 3x3 stiffness matrix in 2D

        for i, (load_name, traction) in enumerate(load_cases.items()):
            sigma, epsilon = self.solve_for_loading(traction, load_name)

            # # Compute volume-averaged stress and strain
            # stress_avg = assemble(sigma * dx) / assemble(Constant(1.0) * dx)
            # strain_avg = assemble(epsilon * dx) / assemble(Constant(1.0) * dx)
            stress_avg_tensor = self.compute_average_tensor(sigma)
            strain_avg_tensor = self.compute_average_tensor(epsilon)

            # Convert 2x2 tensor to Voigt notation (3x1 vector in 2D)
            stress_avg = np.array([stress_avg_tensor[0, 0], stress_avg_tensor[1, 1], stress_avg_tensor[0, 1]])
            strain_avg = np.array([strain_avg_tensor[0, 0], strain_avg_tensor[1, 1], strain_avg_tensor[0, 1]])

            # Store the column of stiffness tensor
            C[:, i] = stress_avg

        return C

    def compute_bulk_and_shear_modulus(self, averaging_scheme="Voigt"):
        """Compute homogenized bulk and shear moduli using Voigt or Hill averaging."""
        C = self.compute_effective_stiffness()

        # Voigt bulk and shear modulus
        K_voigt = (C[0, 0] + C[1, 1] + C[0, 1]) / 3.0  # Bulk modulus
        G_voigt = C[2, 2]  # Shear modulus from deviatoric response

        if averaging_scheme == "Voigt":
            return K_voigt, G_voigt
        elif averaging_scheme == "Hill":
            return K_voigt, G_voigt  # Hill is same as Voigt for now
        else:
            raise ValueError("Averaging scheme not implemented.")

# ---- RUN THE SIMULATION ----
if __name__ == "__main__":
    mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), 100)

    E = 1.0e6  # Young's modulus
    nu = 0.3   # Poisson's ratio

    solid = solid_mechanics(mesh, E, nu)
    K, G = solid.compute_bulk_and_shear_modulus(averaging_scheme="Voigt")

    print(f"Homogenized Bulk Modulus (K): {K:.3e}")
    print(f"Homogenized Shear Modulus (G): {G:.3e}")
