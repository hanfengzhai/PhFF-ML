from dolfin import *
import numpy as np
import argparse, sys, os
import matplotlib.pyplot as plt
from data_processing import plotting_params
plt.rcParams.update(plotting_params)

class DarcyFlow2D:
    def __init__(self, mesh, markers, output_dir, mu=1.0, permeability=None):
        """
        Initializes the DarcyFlow2D simulation solver.

        Parameters:
            mesh (Mesh): FEniCS mesh of the domain.
            markers (MeshFunction): Markers indicating material phases.
            output_dir (str): Directory to store output files.
            mu (float): Fluid viscosity.
            permeability (dict): Dictionary mapping marker IDs to permeability values.
                                 Example: {0: high permeability (pore), 1: low permeability (matrix)}
        """
        self.mesh = mesh
        self.markers = markers
        self.output_dir = output_dir
        self.mu = mu
        # Use default permeability if none is provided
        if permeability is None:
            self.permeability = {0: 1e-9, 1: 1e-18}
        else:
            self.permeability = permeability

        # Determine domain dimensions from the mesh coordinates
        coords = mesh.coordinates()
        self.Lx = coords[:, 0].max()
        self.Ly = coords[:, 1].max()

    def solve_pressure(self):
        """
        Solves the Darcy pressure problem using a variational formulation:
              ∇·((κ/μ)∇p) = 0
        with Dirichlet boundary conditions p=1 on the left and p=0 on the right.
        """
        # Create function space for pressure
        V = FunctionSpace(self.mesh, "Lagrange", 1)
        self.V = V
        dx_sub = Measure("dx", domain=self.mesh, subdomain_data=self.markers)
        self.dx_sub = dx_sub

        # Define boundary conditions: p=1 at left, p=0 at right
        p_left = Constant(1.0)
        p_right = Constant(0.0)

        def left_boundary(x, on_boundary):
            return on_boundary and near(x[0], 0)

        def right_boundary(x, on_boundary):
            return on_boundary and near(x[0], self.Lx)

        bc_left = DirichletBC(V, p_left, left_boundary)
        bc_right = DirichletBC(V, p_right, right_boundary)
        bcs = [bc_left, bc_right]

        # Define the variational problem
        p_trial = TrialFunction(V)
        v_test = TestFunction(V)
        a = 0
        for mat_id, kappa in self.permeability.items():
            a += (kappa/self.mu) * inner(grad(p_trial), grad(v_test)) * dx_sub(mat_id)
        L_form = Constant(0.0) * v_test * dx

        # Solve the pressure problem
        p_sol = Function(V)
        solve(a == L_form, p_sol, bcs)
        self.p_sol = p_sol
        File(os.path.join(self.output_dir, "pressure.pvd")) << p_sol

    def compute_velocity(self):
        """
        Computes the Darcy velocity field:
            q = - (κ/μ)*∇p
        by creating a piecewise constant function for κ/μ.
        """
        # Create a DG0 function space for piecewise constant representation
        V0 = FunctionSpace(self.mesh, "DG", 0)
        kappa_over_mu = Function(V0)
        cell_values = kappa_over_mu.vector().get_local()
        dofmap = V0.dofmap()
        for cell in cells(self.mesh):
            mat_id = self.markers[cell]
            cell_dof = dofmap.cell_dofs(cell.index())[0]
            cell_values[cell_dof] = self.permeability[mat_id] / self.mu
        kappa_over_mu.vector().set_local(cell_values)
        kappa_over_mu.vector().apply("insert")
        self.kappa_over_mu = kappa_over_mu

        # Create a vector function space for the Darcy velocity field
        V_vec = VectorFunctionSpace(self.mesh, "DG", 0)
        q = project(-kappa_over_mu * grad(self.p_sol), V_vec)
        self.q = q
        File(os.path.join(self.output_dir, "velocity.pvd")) << q

    def compute_effective_permeability(self):
        """
        Estimates the effective permeability using the average x-direction flux.
        Effective permeability is defined as:
            k_eff = - (q_avg * μ * Lx)
        where q_avg is the domain-averaged x-component of q.
        """
        q_avg = assemble(self.q[0] * dx) / self.Ly
        k_eff = q_avg * self.mu * self.Lx
        self.k_eff = k_eff
        return k_eff

    def plot_results(self):
        """
        Plots the pressure and velocity fields with colorbars using the FEniCS plot() function.
        """
        # Plot pressure field
        plt.figure()
        plot(self.p_sol, cmap='jet')
        pmin, pmax = self.p_sol.vector().min(), self.p_sol.vector().max()
        sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=pmin, vmax=pmax))
        sm.set_array([])
        plt.colorbar(sm, format="%.2e")
        plt.title("Pressure field")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "pressure.png"), dpi=300)

        # Plot velocity field
        plt.figure()
        plot(self.q, cmap='jet')
        vmin, vmax = self.q.vector().min(), self.q.vector().max()
        sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])
        plt.colorbar(sm, format="%.2e")
        plt.title("Darcy velocity field")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "velocity.png"), dpi=300)

    def solve_darcy(self, plot_results=True, print_info=True):
        """
        Runs the Darcy flow simulation: solves for pressure, computes velocity,
        estimates effective permeability, and plots results.
        """
        self.solve_pressure()
        self.compute_velocity()
        k_eff = self.compute_effective_permeability()
        print("✅ Effective permeability estimated from Darcy simulation:", k_eff)
        if plot_results: self.plot_results()
        if print_info:
            print("\n✅ Simulation completed successfully!")

    def print_info(self):
        print('')
        print('                 ##################################################################')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 #   Darcy Flow for Permeability Calculation in 2D Geomaterials   #')
        print('                 #               Hanfeng Zhai (hzhai@stanford.edu)                #')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 ##################################################################')
        print('')


class DarcyFlow3D:
    def __init__(self, mesh, markers, output_dir, mu=1.0, permeability=None):
        """
        Initializes the DarcyFlow3D simulation solver.

        Parameters:
            mesh (Mesh): FEniCS mesh of the 3D domain.
            markers (MeshFunction): Markers indicating material phases.
            output_dir (str): Directory to store output files.
            mu (float): Fluid viscosity.
            permeability (dict): Dictionary mapping marker IDs to permeability values.
                Example: {0: high permeability (pore), 1: low permeability (matrix)}
        """
        self.mesh = mesh
        self.markers = markers
        self.output_dir = output_dir
        self.mu = mu
        # Use default permeability if none is provided
        if permeability is None:
            self.permeability = {0: 1e-9, 1: 1e-18}
        else:
            self.permeability = permeability

        # Determine domain dimensions from the mesh coordinates.
        coords = mesh.coordinates()
        self.Lx = coords[:, 0].max()
        self.Ly = coords[:, 1].max()
        self.Lz = coords[:, 2].max()

    def solve_pressure(self):
        """
        Solves the 3D Darcy pressure problem:
              ∇·((κ/μ)∇p) = 0,
        with Dirichlet boundary conditions: p=1 on x=0 and p=0 on x=Lx.
        """
        # Create function space for pressure.
        V = FunctionSpace(self.mesh, "Lagrange", 1)
        self.V = V
        dx_sub = Measure("dx", domain=self.mesh, subdomain_data=self.markers)
        self.dx_sub = dx_sub

        p_left = Constant(1.0)
        p_right = Constant(0.0)

        def left_boundary(x, on_boundary):
            return on_boundary and near(x[0], 0)

        def right_boundary(x, on_boundary):
            return on_boundary and near(x[0], self.Lx)

        bc_left = DirichletBC(V, p_left, left_boundary)
        bc_right = DirichletBC(V, p_right, right_boundary)
        bcs = [bc_left, bc_right]

        p_trial = TrialFunction(V)
        v_test = TestFunction(V)
        a = 0
        # Build a weighted Laplacian over the different material regions.
        for mat_id, kappa in self.permeability.items():
            a += (kappa / self.mu) * inner(grad(p_trial), grad(v_test)) * dx_sub(mat_id)
        L_form = Constant(0.0) * v_test * dx

        p_sol = Function(V)
        solve(a == L_form, p_sol, bcs)
        self.p_sol = p_sol
        File(os.path.join(self.output_dir, "pressure.pvd")) << p_sol

    def compute_velocity(self):
        """
        Computes the Darcy velocity field:
            q = - (κ/μ)∇p,
        by first creating a piecewise constant function for κ/μ, then projecting the
        velocity into a DG0 vector function space.
        """
        # Create a DG0 function space for piecewise constant representation.
        V0 = FunctionSpace(self.mesh, "DG", 0)
        kappa_over_mu = Function(V0)
        cell_values = kappa_over_mu.vector().get_local()
        dofmap = V0.dofmap()
        for cell in cells(self.mesh):
            mat_id = self.markers[cell]
            cell_dof = dofmap.cell_dofs(cell.index())[0]
            cell_values[cell_dof] = self.permeability[mat_id] / self.mu
        kappa_over_mu.vector().set_local(cell_values)
        kappa_over_mu.vector().apply("insert")
        self.kappa_over_mu = kappa_over_mu

        # Create a vector function space for the Darcy velocity field.
        V_vec = VectorFunctionSpace(self.mesh, "DG", 0)
        q = project(-kappa_over_mu * grad(self.p_sol), V_vec)
        self.q = q
        File(os.path.join(self.output_dir, "velocity.pvd")) << q

    def compute_effective_permeability(self):
        # Compute the averaged x-component of the velocity.
        q_avg = assemble(self.q[0] * dx) / (self.Ly * self.Lz)
        k_eff = q_avg * self.mu * self.Lx
        self.k_eff = k_eff
        return k_eff

    # def plot_results(self):
    #     # Plot the pressure field.
    #     plt.figure()
    #     p = plot(self.p_sol, title="Pressure Field")
    #     plt.colorbar(p)
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(self.output_dir, "pressure.png"), dpi=300)

    #     # Plot the magnitude of the velocity field.
    #     V0 = FunctionSpace(self.mesh, "DG", 0)
    #     q_mag = project(sqrt(dot(self.q, self.q)), V0)
    #     plt.figure()
    #     q_plot = plot(q_mag, title="Darcy Velocity Magnitude")
    #     plt.colorbar(q_plot)
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(self.output_dir, "velocity.png"), dpi=300)
    #     plt.close("all")

    def solve_darcy(self, plot_results=False, print_info=True):
        self.solve_pressure()
        self.compute_velocity()
        k_eff = self.compute_effective_permeability()
        print("✅ Effective permeability estimated from Darcy simulation:", k_eff)
        # if plot_results:
        #     self.plot_results()
        if print_info:
            print("\n✅ Simulation completed successfully!")

    def print_info(self):
        print('')
        print('                 ##################################################################')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 #  Darcy Flow for Permeability Calculation in 3D Geomaterials    #')
        print('                 #               Hanfeng Zhai (hzhai@stanford.edu)                #')
        print('                 #                                                                #')
        print('                 #                                                                #')
        print('                 ##################################################################')
        print('')