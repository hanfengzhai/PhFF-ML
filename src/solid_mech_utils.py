from dolfin import *
import numpy as np, atomman as am
from tqdm import tqdm  # Added for progress visualization
from fem_visualize_utils import init_color_object
set_log_level(50)  # Suppress FEniCS warnings
colors = init_color_object()

class Elasticity2D:
    def __init__(self, mesh, markers, material_parameters, output_dir=None):
        """
            mesh: a FEniCS Mesh
            markers: MeshFunction on cells indicating the material (e.g. 0 for void, 1 for solid)
            material_parameters: dictionary {material_id: (E, nu)}
        """
        self.mesh = mesh
        self.markers = markers
        self.material_parameters = material_parameters
        self.output_dir = output_dir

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
        eps_mat = np.array(eps).reshape(2, 2)  # Ensure eps is reshaped to a 2x2 array
        return lmbda * np.trace(eps_mat) * np.eye(2) + 2 * mu * eps_mat
    
    def solve_load_case(self, load_type):
        u_trial = TrialFunction(self.V)
        v = TestFunction(self.V)
        self.u_sol = Function(self.V)
        
        '''Boundary conditions'''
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

        '''Build the weak form by summing contributions from each material region'''
        a = 0
        for mat_id, (E, nu) in self.material_parameters.items():
            # Compute Lamé parameters for the current material
            lmbda = (E * nu) / ((1 + nu) * (1 - 2*nu))
            mu = E / (2*(1+nu))
            # sigma = lmbda*tr(eps)*I + 2*mu*eps. | weighted by the integration measure over that subdomain.
            a += inner(lmbda*tr(self.strain(u_trial))*Identity(2) + 2*mu*self.strain(u_trial),
                       self.strain(v)) * self.dx(mat_id)

        L = Constant(0.0) * v[0] * dx  # Zero body forces
        solve(a == L, self.u_sol, bcs)

        # Project strain field
        self.eps_field = project(self.strain(self.u_sol), self.W)
        self.sig_field = Function(self.W)
        sig_array = self.sig_field.vector().get_local().copy()

        cell2dofs = self.W.dofmap().cell_dofs  # Tensor space has one degree of freedom per cell

        # Loop over cells with a progress bar
        total_cells = self.mesh.num_cells()
        for cell in tqdm(cells(self.mesh), total=total_cells, desc="Computing cell stresses"):
            eps_val = self.eps_field(cell.midpoint())
            mat_id = self.markers[cell]
            stress_val = self.cell_stress(eps_val, mat_id)
            dofs = cell2dofs(cell.index())
            sig_array[dofs] = stress_val.flatten()
        self.sig_field.vector().set_local(sig_array)
        self.sig_field.vector().apply("insert")

        # Compute volume (over entire domain)
        vol = assemble(Constant(1.0)*dx(domain=self.mesh))
        
        # Average strain and stress in tensor form
        avg_eps = np.zeros((2,2))
        avg_sig = np.zeros((2,2))
        for i in range(2):
            for j in range(2):
                avg_eps[i,j] = assemble(self.eps_field[i,j]*dx(domain=self.mesh)) / vol
                avg_sig[i,j] = assemble(self.sig_field[i,j]*dx(domain=self.mesh)) / vol

        # Convert to Voigt notation for 2D plane strain:
        # Strain vector: [ε_xx, ε_yy, 2ε_xy]; Stress vector: [σ_xx, σ_yy, σ_xy]
        eps_vec = np.array([avg_eps[0,0], avg_eps[1,1], 2.0 * avg_eps[0,1]])
        sig_vec = np.array([avg_sig[0,0], avg_sig[1,1], avg_sig[0,1]])
        return eps_vec, sig_vec

    def compute_stiffness_matrix(self, print_info=False):
        # Define the three independent load cases
        eps_mat = np.zeros((3,3))
        sig_mat = np.zeros((3,3))
        load_cases = ["tension_x", "tension_y", "shear_xy"]
        # Loop over load cases with tqdm progress bar
        for i, load in enumerate(tqdm(load_cases, desc="Solving load cases", total=len(load_cases))):
            eps_vec, sig_vec = self.solve_load_case(load)
            eps_mat[:, i] = eps_vec
            sig_mat[:, i] = sig_vec
            tqdm.write(f"Load case {load}: eps = {eps_vec}, sig = {sig_vec}")
            
        # Effective 2D stiffness matrix in Voigt notation: sig = C_eff * eps
        C_eff = np.dot(sig_mat, np.linalg.inv(eps_mat))
        self.C_eff_2D = C_eff
        if print_info:
            print(f"\n✅ Effective 3x3 Stiffness Matrix C_eff (2D, Voigt notation):")
            np.set_printoptions(precision=2)
            print(C_eff)

    def build_full_6x6_stiffness(self, print_info=False):
        """
            Build a full 6x6 isotropic stiffness matrix from the effective 2D moduli.
            Here we assume the in-plane modulus (C11_2D) and coupling (C12_2D) from homogenization,
            and use the effective 2D shear modulus (C33_2D) as mu.
        """
        C11_2D = self.C_eff_2D[0,0]
        C12_2D = self.C_eff_2D[0,1]
        C33_2D = self.C_eff_2D[2,2]  # effective shear modulus

        # Effective in-plane Poisson's ratio and Young's modulus (approximate)
        nu_eff = C12_2D / C11_2D
        E_eff = C11_2D * (1 - nu_eff**2)

        # For 3D, assume:
        C11_3D = C11_2D
        C12_3D = C12_2D
        mu_eff = C33_2D

        self.C_full = np.array([
            [C11_3D, C12_3D, C12_3D,    0,      0,      0],
            [C12_3D, C11_3D, C12_3D,    0,      0,      0],
            [C12_3D, C12_3D, C11_3D,    0,      0,      0],
            [    0,      0,      0,  mu_eff,     0,      0],
            [    0,      0,      0,      0,  mu_eff,     0],
            [    0,      0,      0,      0,      0,  mu_eff]
        ])
        if print_info:
            print(f"\n✅ Full 6x6 Stiffness Matrix C_full (3D, Voigt notation):")
            np.set_printoptions(precision=2)
            print(self.C_full)

    def compute_bulk_shear_moduli(self):
        """
            Compute the bulk and shear moduli using atomman on the full 6x6 stiffness matrix.
        """
        self.C = am.ElasticConstants(Cij=self.C_full)
        self.bulk_voigt  = self.C.bulk("Voigt")
        self.bulk_reuss  = self.C.bulk("Reuss")
        self.bulk_hill   = self.C.bulk("Hill")
        self.shear_voigt = self.C.shear("Voigt")
        self.shear_reuss = self.C.shear("Reuss")
        self.shear_hill  = self.C.shear("Hill")

    def print_all_moduli_from_C(self):
        print("\n✅ Effective moduli from homogenization:")
        print(f" -> {colors.BLUE}Bulk Modulus (Hill) = {colors.RESET}{self.bulk_hill}")
        print(f" -> {colors.BLUE}Shear Modulus (Hill) = {colors.RESET}{self.shear_hill}")
        print(f" -> {colors.BLUE}Bulk Modulus (Voigt) = {colors.RESET}{self.bulk_voigt}")
        print(f" -> {colors.BLUE}Shear Modulus (Voigt) = {colors.RESET}{self.shear_voigt}")
        print(f" -> {colors.BLUE}Bulk Modulus (Reuss) = {colors.RESET}{self.bulk_reuss}")
        print(f" -> {colors.BLUE}Shear Modulus (Reuss) = {colors.RESET}{self.shear_reuss}")

    def characterize_moduli(self, print_info=False):
        self.E_solid = self.material_parameters[1][0]
        self.nu_solid = self.material_parameters[1][1]
        self.K_solid = self.E_solid / (3 * (1 - 2 * self.nu_solid))
        self.G_solid = self.E_solid / (2 * (1 + self.nu_solid))
        if print_info:
            print("\n✅ Solid material properties:")
            print(f" -> {colors.BLUE}Bulk modulus = {colors.RESET}{self.K_solid}")
            print(f" -> {colors.BLUE}Shear modulus = {colors.RESET}{self.G_solid}")
            print("\n✅ Effective moduli from homogenization:")
            print(f" -> {colors.BLUE}Bulk Modulus (Hill) = {colors.RESET}{self.bulk_hill}")
            print(f" -> {colors.BLUE}Shear Modulus (Hill) = {colors.RESET}{self.shear_hill}")
            print("\n✅ Ratio of effective to solid moduli:")
            print(f" -> {colors.BLUE}Bulk Modulus (Hill) = {colors.RESET}{self.bulk_hill / self.K_solid}")
            print(f" -> {colors.BLUE}Shear Modulus (Hill) = {colors.RESET}{self.shear_hill / self.G_solid}")
    
    @staticmethod
    def compute_isotropic_bulk_modulus(E, nu):
        """
            Computes the 3D isotropic bulk modulus from Young's modulus E and Poisson's ratio nu.
            K = E / (3 * (1 - 2 nu))
        """
        return E / (3.0 * (1.0 - 2.0 * nu))

    @staticmethod
    def gassmann_equation(K_dry, K_matrix, K_fluid, phi):
        """
            Gassmann's equation to estimate the saturated bulk modulus.

            K_dry   = bulk modulus of the dry rock
            K_matrix = bulk modulus of the mineral matrix
            K_fluid = bulk modulus of the saturating fluid
            phi     = porosity (0-1)
        """
        top = (1.0 - K_dry / K_matrix)**2
        bottom = (phi / K_fluid) + ((1.0 - phi) / K_matrix) - (K_dry / (K_matrix**2))
        return K_dry + top / bottom

    def print_info(self):
        print('')
        print('                 ##################################################################')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 #     Homogenization of 2D Elasticity for Heterogeneous Media    #')
        print('                 #               Hanfeng Zhai (hzhai@stanford.edu)                #')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 ##################################################################')
        print('')