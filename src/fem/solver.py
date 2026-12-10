import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from dolfin import *
from mshr import *
from tqdm import tqdm
from copy import copy
from dolfin import MPI as dfMPI

from types import SimpleNamespace


def init_color_object():
    """Minimal ANSI terminal color namespace for solver progress logs."""
    return SimpleNamespace(
        RESET="\033[0m",
        BOLD="\033[1m",
        BLUE="\033[94m",
        GREEN="\033[92m",
        YELLOW="\033[93m",
        RED="\033[91m",
        CYAN="\033[96m",
        PURPLE="\033[95m",
        GRAY="\033[90m",
    )

set_log_level(50)

class PhaseFieldFracture2D:
    '''class to solve phase-field fracture mechanics problems'''
    def __init__(self, V, W, WW, mesh, Precrack, args, output_dir):
        self.color = init_color_object()
        # Store provided objects and parameters
        self.mesh   = mesh
        self.args   = args
        self.V      = V
        self.W      = W
        self.WW     = WW
        self.output_dir = output_dir

        # Define displacement BCs (top and bottom boundaries)
        self.top = CompiledSubDomain("near(x[1], 0.5) && on_boundary")
        self.bot = CompiledSubDomain("near(x[1], -0.5) && on_boundary")
        self.sine_loading = getattr(args, "sinusoidal_loading", False)
        if self.sine_loading:
            amp = float(getattr(args, "load_amp", 1.0))
            freq = float(getattr(args, "load_freq", 0.0))
            phase = float(getattr(args, "load_phase", 0.0))
            self.load = Expression("A*sin(B*x[0] + C)*t", A=amp, B=freq, C=phase, t=0.0, degree=3)
            self.load_params = {"amp": amp, "freq": freq, "phase": phase}
        else:
            self.load = Expression("t", t=0.0, degree=1)
            self.load_params = {"amp": 1.0, "freq": 0.0, "phase": 0.0}
        self.bcbot = DirichletBC(self.W, Constant((0.0, 0.0)), self.bot)
        self.bctop = DirichletBC(self.W.sub(1), self.load, self.top)
        self.bc_u = [self.bcbot, self.bctop]
        # Phase-field BC: set phase = 1.0 on the Precrack subdomain.
        BCs_phi = []
        for precrack in Precrack:
            BCs_phi.append(DirichletBC(self.V, Constant(1.0), precrack))
        self.bc_phi = BCs_phi # DirichletBC(self.V, Constant(1.0), Precrack)

        # Define trial and test functions for the phase field (p) and displacement (u)
        self.p, self.q = TrialFunction(self.V), TestFunction(self.V)
        self.u, self.v = TrialFunction(self.W), TestFunction(self.W)

        # Material parameters
        self.Gc     = args.fracture_energy
        self.l      = args.length_scale
        self.lmbda  = args.lambda_param
        self.mu     = args.mu_param
        
        # Functions for the solution fields
        self.unew, self.uold = Function(self.W), Function(self.W)
        self.pnew, self.pold = Function(self.V), Function(self.V)
        self.Hold = Function(self.V)
        self.u_linear = Function(self.W)
        self.damage_threshold_intact = 0.5

        # Time stepping parameters
        self.t = 0
        self.deltaT = args.time_step
        self.tol = args.tolerance
        self.u_r = args.displacement_ratio
        
        # Output files (phase, displacement, strain, stress at each static step)
        self.conc_f = File(self.output_dir + "/phi.pvd")
        self.disp_f = File(self.output_dir + "/displacement.pvd")
        self.strain_f = File(self.output_dir + "/strain.pvd")
        self.stress_f = File(self.output_dir + "/stress.pvd")
        self.TS = TensorFunctionSpace(self.mesh, "CG", 1)  # 2x2 tensor for strain/stress
        self.fname  = open(self.output_dir + "/ForcevsDisp.txt", "w")
    
    def epsilon(self, u):
        '''Compute strain for a given displacement field u'''
        return sym(grad(u))
    
    def sigma(self, u):
        '''Compute stress for a given displacement field u'''
        E = self.epsilon(u)
        return 2.0 * self.mu * E + self.lmbda * tr(E) * Identity(u.geometric_dimension())
    
    def psi(self, u):
        '''Compute strain energy density for a given displacement field u'''
        E = self.epsilon(u)
        return 0.5*(self.lmbda + self.mu) * (0.5*(tr(E) + abs(tr(E))))**2 + \
               self.mu*inner(dev(E), dev(E))
    
    def H(self, uold, unew):
        '''Compute the history variable H from the displacement fields'''
        return conditional(lt(self.psi(uold), self.psi(unew)), self.psi(unew), self.Hold)
    
    def E_du(self, v):
        '''Variational form for the displacement problem'''
        # Note: Here we use self.u as the unknown displacement.
        return ((1.0 - self.pold)**2) * inner(grad(v), self.sigma(self.u)) * dx
    
    def E_phi(self, uold, unew):
        '''Variational form for the phase field problem'''
        return (self.Gc*self.l*inner(grad(self.p), grad(self.q))
                + ((self.Gc/self.l) + 2.0*self.H(uold, unew))*inner(self.p, self.q)
                - 2.0*self.H(uold, unew)*self.q) * dx
    
    def p_disp(self, unew):
        '''Create displacement problem'''
        return LinearVariationalProblem(lhs(self.E_du(self.v)),
                                        rhs(self.E_du(self.v)), unew, self.bc_u)
    
    def p_phi(self, uold, unew, pnew):
        '''Create phase-field problem'''
        return LinearVariationalProblem(lhs(self.E_phi(uold, unew)),
                                        rhs(self.E_phi(uold, unew)), pnew, self.bc_phi)
    
    def solver_disp(self, unew):
        '''Return solver for displacement problem'''
        return LinearVariationalSolver(self.p_disp(unew))
    
    def solver_phi(self, uold, unew, pnew):
        '''Return solver for phase field problem'''
        return LinearVariationalSolver(self.p_phi(uold, unew, pnew))

    def solve_linear_elasticity_intact(self):
        '''Solve linear elasticity only in the intact region (phase < threshold).
        The boundary of the damage field is treated as a free surface (traction-free).
        Integration is over intact cells only; natural BC on the crack boundary gives sigma.n = 0.'''
        phi_cell = project(self.pnew, self.WW)
        cell_markers = MeshFunction("size_t", self.mesh, self.mesh.topology().dim())
        cell_markers.set_all(0)
        for c in cells(self.mesh):
            dofs = self.WW.dofmap().cell_dofs(c.index())
            phi_val = phi_cell.vector()[dofs[0]]
            cell_markers[c.index()] = 1 if phi_val < self.damage_threshold_intact else 0
        dx_sub = Measure("dx", domain=self.mesh, subdomain_data=cell_markers)
        a_intact = inner(grad(self.v), self.sigma(self.u)) * dx_sub(1)
        alpha_reg = 1e-12
        a_reg = alpha_reg * inner(self.v, self.u) * dx_sub(0)
        L_intact = inner(Constant((0.0, 0.0)), self.v) * dx
        p_linear = LinearVariationalProblem(a_intact + a_reg, L_intact, self.u_linear, self.bc_u)
        solver_linear = LinearVariationalSolver(p_linear)
        solver_linear.solve()

    def solve(self, total_time=1.0, print_interval=10):
        '''Main solution loop (staggered scheme)'''
        # Setup boundary markers for traction computation
        boundaries = MeshFunction("size_t", self.mesh, self.mesh.topology().dim()-1)
        boundaries.set_all(0)
        self.top.mark(boundaries, 1)
        ds = Measure("ds", subdomain_data=boundaries)
        n = FacetNormal(self.mesh)

        curr_step = 0
        steps_after_low_force = 0
        force_dropped_below_100 = False
        with tqdm(total=total_time*1.5, desc='FEniCS Phase-Field Fracture Steps') as pbar:
            while self.t <= total_time:
                self.t += self.deltaT
                if self.t >= self.u_r:
                    self.deltaT = 1e-3
                self.load.t = self.t * self.u_r
                iter = 0
                err = 1.0 # error tolerance
                
                while err > self.tol:
                    iter += 1
                    self.solver_disp(self.unew).solve()
                    self.solver_phi(self.uold, self.unew, self.pnew).solve()
                    err_u = errornorm(self.unew, self.uold, norm_type='l2', mesh=self.mesh)
                    err_phi = errornorm(self.pnew, self.pold, norm_type='l2', mesh=self.mesh)
                    err = max(err_u, err_phi)
                    
                    self.uold.assign(self.unew)
                    self.pold.assign(self.pnew)
                    self.Hold.assign(project(self.psi(self.unew), self.WW))
                    
                    if iter >= 10:
                        self.deltaT /= 10 # reduce time step if convergence is slow
                        if iter >= 100:
                            self.deltaT /= 10 # keep reducing time step

                        if self.deltaT < 1e-32:
                            tqdm.write(f' ---> {self.color.RED}Aborting: Δt < 1e-32 at t={self.t}{self.color.RESET}')
                            return  # exit solve() early

                        tqdm.write(f' ---> {self.color.RED}Itr{self.color.RESET}: {iter}, '
                                f'{self.color.RED}Δt{self.color.RESET}:{self.deltaT}, '
                                f'{self.color.RED}t{self.color.RESET}: {self.t}')
                        break

                    if err < self.tol:
                        curr_step += 1
                        # Save phase field
                        self.conc_f << self.pnew
                        # Elasticity on intact region only; damage boundary = free surface (traction-free)
                        self.solve_linear_elasticity_intact()
                        self.disp_f << self.u_linear
                        strain_proj = project(self.epsilon(self.u_linear), self.TS)
                        stress_proj = project(self.sigma(self.u_linear), self.TS)
                        self.strain_f << strain_proj
                        self.stress_f << stress_proj
                        Traction = dot(self.sigma(self.unew), n)
                        fy = assemble(Traction[1]*ds(1))
                        self.fname.write(f"{self.t*self.u_r}\t{fy}\n")
                        tqdm.write(f' ---> {self.color.BLUE}Itr{self.color.RESET}: {iter}, {self.color.BLUE}Δt{self.color.RESET}:{self.deltaT}, {self.color.BLUE}t{self.color.RESET}: {self.t}, {self.color.BLUE}step{self.color.RESET}: {curr_step}, {self.color.BLUE}F{self.color.RESET}: {fy:.2f}')
                        # Check if force dropped below 100
                        if fy < 100.0:
                            if not force_dropped_below_100:
                                force_dropped_below_100 = True
                                tqdm.write(f' ---> {self.color.YELLOW}Force dropped below 100 (F={fy:.2f}). Running 10 more steps...{self.color.RESET}')
                            steps_after_low_force += 1
                            if steps_after_low_force >= 10:
                                tqdm.write(f' ---> {self.color.GREEN}Stopping simulation: Force < 100 for 10 steps (F={fy:.2f}){self.color.RESET}')
                                self.fname.close()
                                return
                        else:
                            # Reset counter if force goes back above 100
                            if force_dropped_below_100:
                                force_dropped_below_100 = False
                                steps_after_low_force = 0
                                tqdm.write(f' ---> {self.color.YELLOW}Force back above 100 (F={fy:.2f}). Resetting counter.{self.color.RESET}')
                        
                    pbar.update(self.deltaT)
        self.fname.close()
        
    def extract_phase_field_val(self, phase_coeff=None, target_degree=1):
        self.phase_func = interpolate(phase_coeff, self.V)
        self.phase_values = self.phase_func.compute_vertex_values(self.mesh)
    
    def extract_phase_positions(self, threshold=0.95):
        self.phase_threshold = threshold
        mesh_coord = self.mesh.coordinates()
        
        pore_ind = np.where(self.phase_values >= self.phase_threshold)[0]
        x_coords = mesh_coord[pore_ind, 0]
        y_coords = mesh_coord[pore_ind, 1]
        return np.array([x_coords, y_coords])
    
    def plot_phase_positions(self, pore_pos, keyword='before'):
        plt.figure(figsize=(5, 5))
        x_coords, y_coords = pore_pos[0], pore_pos[1]
        plt.scatter(x_coords, y_coords, s=2, c='darkred', label=f'Phase >= {self.phase_threshold}', alpha=0.5)
        plt.xlabel(r"$X$"); plt.ylabel(r"$Y$")
        plt.legend()
        plt.gca().set_aspect('equal')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/phase_pos_{keyword}.png", dpi=300, transparent=True)
        plt.close()
    
    def plot_force_disp(self, keyword='crack'):
        force_disp = np.loadtxt(f"{self.output_dir}/ForcevsDisp.txt")
        plt.figure(figsize=(5,5))
        plt.plot(force_disp[:,0], force_disp[:,1], 'k-', lw=2)
        plt.xlabel(r'$u$', fontsize=15)
        plt.ylabel(r'$F$', fontsize=15)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/ForcevsDisp_{keyword}.png", dpi=300, transparent=True)
        plt.close()
    
    def print_info(self):
        print('')
        print('                 ##################################################################')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 #     2D Phase-Field Fracture Mechanics FEniCS Implementation    #')
        print('                 #               Hanfeng Zhai (hzhai@stanford.edu)                #')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 ##################################################################')
        print('')


class PhaseFieldFracture3D:
    '''Class to solve phase‑field fracture mechanics problems in 3D.'''
    def __init__(self, V, W, WW, mesh, Precrack, args, output_dir):
        self.color = init_color_object()
        # Store provided objects and parameters
        self.mesh   = mesh
        self.args   = args
        self.V      = V      # Function space for the phase field (scalar)
        self.W      = W      # Function space for displacement (vector, ℝ³)
        self.WW     = WW     # Additional space for projection (e.g., for history variable)
        self.output_dir = output_dir

        # Set up MPI communicator and rank.
        self.comm = dfMPI.comm_world
        self.rank = dfMPI.rank(self.comm)
        self.conc_f = File(self.comm, f"{output_dir}/phi.pvd")

        # Determine y-coordinate range for the domain
        coords = mesh.coordinates()
        self.y_min = np.min(coords[:, 1])
        self.y_max = np.max(coords[:, 1])
        
        # Define displacement boundary subdomains in 3D:
        # Top boundary: where y is near y_max; Bottom boundary: where y is near y_min.
        self.top = CompiledSubDomain("near(x[1], y_max) && on_boundary", y_max=self.y_max)
        self.bot = CompiledSubDomain("near(x[1], y_min) && on_boundary", y_min=self.y_min)
        self.load = Expression("t", t=0.0, degree=1)
        # For displacement BCs, set bottom with full zero displacement (3 components)
        self.bcbot = DirichletBC(W, Constant((0.0, 0.0, 0.0)), self.bot)
        # On the top boundary, only the z‑component is prescribed, leaving others free.
        self.bctop = DirichletBC(W.sub(2), self.load, self.top)
        self.bc_u = [self.bcbot, self.bctop]

        # Phase‑field BC: impose phi = 1.0 on each provided precrack surface (assumed to be a SubDomain)
        BCs_phi = []
        for precrack in Precrack:
            BCs_phi.append(DirichletBC(V, Constant(1.0), precrack))
        self.bc_phi = BCs_phi

        # Define trial and test functions for the phase field (p) and displacement (u)
        self.p, self.q = TrialFunction(V), TestFunction(V)
        self.u, self.v = TrialFunction(W), TestFunction(W)

        # Material parameters
        self.Gc     = args.fracture_energy
        self.l      = args.length_scale
        self.lmbda  = args.lambda_param
        self.mu     = args.mu_param

        # Functions for the solution fields
        self.unew, self.uold = Function(W), Function(W)
        self.pnew, self.pold = Function(V), Function(V)
        self.Hold = Function(V)  # History variable

        # Time stepping parameters
        self.t = 0
        self.deltaT = args.time_step
        self.tol = args.tolerance
        self.u_r = args.displacement_ratio

        # Output files for the phase field and force-displacement data (output only on rank 0)
        if self.rank == 0:
            self.conc_f = File(self.comm, f"{output_dir}/phi.pvd")
            self.fname  = open(f"{output_dir}/ForcevsDisp.txt", 'w')
        else:
            self.conc_f = None
            self.fname  = None

    def epsilon(self, u):
        '''Compute strain for a displacement field u.'''
        return sym(grad(u))

    def sigma(self, u):
        '''Compute stress for a displacement field u.'''
        E = self.epsilon(u)
        return 2.0 * self.mu * E + self.lmbda * tr(E) * Identity(u.geometric_dimension())

    def psi(self, u):
        '''Compute the strain energy density for a displacement field u.'''
        E = self.epsilon(u)
        return 0.5*(self.lmbda + self.mu) * (0.5*(tr(E) + abs(tr(E))))**2 + self.mu * inner(dev(E), dev(E))

    def H(self, uold, unew):
        '''Compute the history variable H from displacement fields.'''
        return conditional(lt(self.psi(uold), self.psi(unew)), self.psi(unew), self.Hold)

    def E_du(self, v):
        '''Variational form for the displacement problem in 3D.'''
        # Add a small residual stiffness term to ensure a nonzero contribution in fully damaged regions.
        return (((1.0 - self.pold)**2 + 1e-6) * inner(grad(v), self.sigma(self.u))) * dx

    def E_phi(self, uold, unew):
        '''Variational form for the phase-field problem in 3D.'''
        return (self.Gc * self.l * inner(grad(self.p), grad(self.q))
                + ((self.Gc / self.l) + 2.0 * self.H(uold, unew)) * inner(self.p, self.q)
                - 2.0 * self.H(uold, unew) * self.q) * dx

    def p_disp(self, unew):
        '''Create the linear variational problem for displacement.'''
        return LinearVariationalProblem(lhs(self.E_du(self.v)),
                                        rhs(self.E_du(self.v)), unew, self.bc_u)

    def p_phi(self, uold, unew, pnew):
        '''Create the linear variational problem for the phase field.'''
        return LinearVariationalProblem(lhs(self.E_phi(uold, unew)),
                                        rhs(self.E_phi(uold, unew)), pnew, self.bc_phi)

    def solver_disp(self, unew):
        '''Return a solver for the displacement problem.'''
        return LinearVariationalSolver(self.p_disp(unew))

    def solver_phi(self, uold, unew, pnew):
        '''Return a solver for the phase-field problem.'''
        return LinearVariationalSolver(self.p_phi(uold, unew, pnew))

    def solve(self, total_time=1.0, print_interval=10):
        '''Main staggered solution loop.'''
        # Setup boundary markers for traction computation on the top surface.
        boundaries = MeshFunction("size_t", self.mesh, self.mesh.topology().dim()-1)
        boundaries.set_all(0)
        self.top.mark(boundaries, 1)
        ds = Measure("ds", subdomain_data=boundaries)
        n = FacetNormal(self.mesh)

        curr_step = 0
        with tqdm(total=total_time*1.5, desc='FEniCS Phase-Field Fracture Steps', disable=(self.rank != 0)) as pbar:
            while self.t <= total_time:
                self.t += self.deltaT
                if self.t >= self.u_r:
                    self.deltaT = 1e-3
                self.load.t = self.t * self.u_r
                iter = 0
                err = 1.0

                while err > self.tol:
                    iter += 1
                    self.solver_disp(self.unew).solve()
                    self.solver_phi(self.uold, self.unew, self.pnew).solve()
                    err_u = errornorm(self.unew, self.uold, norm_type='l2', mesh=self.mesh)
                    err_phi = errornorm(self.pnew, self.pold, norm_type='l2', mesh=self.mesh)
                    err = max(err_u, err_phi)
                    
                    self.uold.assign(self.unew)
                    self.pold.assign(self.pnew)
                    self.Hold.assign(project(self.psi(self.unew), self.WW))
                    
                    if iter >= 10:
                        self.deltaT /= 10
                        if iter >= 100:
                            self.deltaT /= 10
                        if self.rank == 0:
                            tqdm.write(f' ---> {self.color.RED}Itr{self.color.RESET}: {iter}, '
                                       f'{self.color.RED}Δt{self.color.RESET}:{self.deltaT}, '
                                       f'{self.color.RED}t{self.color.RESET}: {self.t}')
                        break

                    if err < self.tol:
                        curr_step += 1

                if self.rank == 0:
                    # Save phase field and compute traction (force in the y-direction)
                    self.conc_f << self.pnew
                    Traction = dot(self.sigma(self.unew), n)
                    fy = assemble(Traction[1] * ds(1))
                    self.fname.write(f"{self.t*self.u_r}\t{fy}\n")
                    tqdm.write(f' ---> {self.color.BLUE}Itr{self.color.RESET}: {iter}, '
                               f'{self.color.BLUE}Δt{self.color.RESET}:{self.deltaT}, '
                               f'{self.color.BLUE}t{self.color.RESET}: {self.t}, '
                               f'{self.color.BLUE}step{self.color.RESET}: {curr_step}')

                pbar.update(self.deltaT)
        if self.rank == 0:
            self.fname.close()

    def extract_phase_field_val(self, phase_coeff=None, target_degree=1):
        '''Interpolate the phase field solution and extract vertex values.'''
        self.phase_func = interpolate(phase_coeff, self.V)
        self.phase_values = self.phase_func.compute_vertex_values(self.mesh)

    def extract_phase_positions(self, threshold=0.95):
        '''Return the (x,y,z) coordinates where the phase field exceeds the threshold.'''
        self.phase_threshold = threshold
        mesh_coord = self.mesh.coordinates()
        pore_ind = np.where(self.phase_values >= self.phase_threshold)[0]
        x_coords = mesh_coord[pore_ind, 0]
        y_coords = mesh_coord[pore_ind, 1]
        z_coords = mesh_coord[pore_ind, 2]
        return np.array([x_coords, y_coords, z_coords])

    def plot_phase_positions(self, pore_pos, keyword='before'):
        '''Plot the 3D positions of the phase field (using a 3D scatter plot).'''
        from mpl_toolkits.mplot3d import Axes3D
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection='3d')
        x_coords, y_coords, z_coords = pore_pos[0], pore_pos[1], pore_pos[2]
        ax.scatter(x_coords, y_coords, z_coords, s=2, c='darkred', alpha=0.5,
                   label=f'Phase >= {self.phase_threshold}')
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.legend()
        plt.tight_layout()
        if self.rank == 0:
            plt.savefig(f"{self.output_dir}/phase_pos_{keyword}.png", dpi=300, transparent=True)
        plt.close()

    def plot_force_disp(self, keyword='crack'):
        '''Plot force versus displacement curve.'''
        if self.rank == 0:
            force_disp = np.loadtxt(f"{self.output_dir}/ForcevsDisp.txt")
            plt.figure(figsize=(5,5))
            plt.plot(force_disp[:,0], force_disp[:,1], 'k-', lw=2)
            plt.xlabel(r'$u$', fontsize=15)
            plt.ylabel(r'$F$', fontsize=15)
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/ForcevsDisp_{keyword}.png", dpi=300, transparent=True)
            plt.close()

    def print_info(self):
        print('')
        print('                 ##################################################################')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 #    3D Phase-Field Fracture Mechanics FEniCS Implementation     #')
        print('                 #               Hanfeng Zhai (hzhai@stanford.edu)                #')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 ##################################################################')
        print('')