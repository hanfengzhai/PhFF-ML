import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from fenics import *

class fracture_mechanics():
    def __init__(self, mesh, args):
        self.mesh = mesh
        self.args = args
        self.V = FunctionSpace(mesh, 'CG', 1)
        self.W = VectorFunctionSpace(mesh, 'CG', 1)
        self.WW = FunctionSpace(mesh, 'DG', 0)
        self.p, self.q = TrialFunction(self.V), TestFunction(self.V)
        self.u, self.v = TrialFunction(self.W), TestFunction(self.W)
        self.Gc = args.fracture_energy
        self.l = args.length_scale
        self.lmbda = args.lambda_param
        self.mu = args.mu_param
    
    def epsilon(self, u):
        return sym(grad(u))
    
    def sigma(self, u):
        return 2.0*self.mu*self.epsilon(u) + self.lmbda*tr(self.epsilon(u))*Identity(len(u))
    
    def psi(self, u):
        return 0.5*(self.lmbda+self.mu)*(0.5*(tr(self.epsilon(u)) + abs(tr(self.epsilon(u)))))**2 + \
               self.mu*inner(dev(self.epsilon(u)), dev(self.epsilon(u)))
    
    def H(self, uold, unew, Hold):  
        return conditional(lt(self.psi(uold), self.psi(unew)), self.psi(unew), Hold)
    
    def print_info(self):
        print('##################################################################')
        print('#                                                                #')
        print('#                                                                #')
        print('#      Phase-Field Fracture Mechanics FEniCS Implementation      #')
        print('#                                                                #')
        print('#                                                                #')
        print('##################################################################')