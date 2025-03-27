from dolfin import *
from mshr import *
import argparse
from frac_mech_utils import fracture_mechanics

parser = argparse.ArgumentParser(description="Specify the parameters for the test case")
parser.add_argument("-precrack", "--with_precrack", action='store_true', help="with precrack or not")
parser.add_argument("-Gc", "--fracture_energy", default=0.5, type=float, help="fracture energy")
parser.add_argument("-l", "--length_scale", default=0.01, type=float, help="length scale")
parser.add_argument("-lmbda", "--lambda_param", default=1.0e6, type=float, help="lambda parameter")
parser.add_argument("-mu", "--mu_param", default=1.0e6, type=float, help="mu parameter")
parser.add_argument("-tol", "--tolerance", default=1e-3, type=float, help="tolerance")
parser.add_argument("-deltaT", "--time_step", default=0.1, type=float, help="time step")
parser.add_argument("-u_r", "--displacement_ratio", default=0.007, type=float, help="displacement ratio")
parser.add_argument("-mesh", "--mesh_cells", default=100, type=int, help="num of mesh cells")
args = parser.parse_args()

# Generate the mesh
mesh = generate_mesh(Rectangle(Point(-0.5, -0.5), Point(0.5, 0.5)), args.mesh_cells)

# Define the output directory
output_dir = 'ResultsDir_SphHole_precrack' if args.with_precrack else 'ResultsDir_SphHole'

fracture_mechanics = fracture_mechanics(mesh, args)

# Define Spaces
V = FunctionSpace(mesh, 'CG', 1)
W = VectorFunctionSpace(mesh, 'CG', 1)
WW = FunctionSpace(mesh, 'DG', 0)
p, q = TrialFunction(V), TestFunction(V)
u, v = TrialFunction(W), TestFunction(W)

# Material parameters
Gc = args.fracture_energy
l = args.length_scale
lmbda = args.lambda_param
mu = args.mu_param

# Constitutive functions
def epsilon(u):
    return sym(grad(u))
def sigma(u):
    return 2.0*mu*epsilon(u) + lmbda*tr(epsilon(u))*Identity(len(u))
def psi(u):
    return 0.5*(lmbda+mu)*(0.5*(tr(epsilon(u)) + abs(tr(epsilon(u)))))**2 + \
           mu*inner(dev(epsilon(u)), dev(epsilon(u)))
def H(uold, unew, Hold):
    return conditional(lt(psi(uold), psi(unew)), psi(unew), Hold)

# Boundary conditions for displacement
top = CompiledSubDomain("near(x[1], 0.5) && on_boundary")
bot = CompiledSubDomain("near(x[1], -0.5) && on_boundary")
load = Expression("t", t=0.0, degree=1)
bcbot = DirichletBC(W, Constant((0.0, 0.0)), bot)
bctop = DirichletBC(W.sub(1), load, top)
bc_u = [bcbot, bctop] # apply displacement boundary conditions on the top and bottom boundaries

# Circular damage field centered at (0,0).
def SphericalHole(x):
    return (x[0]**2 + x[1]**2) < 0.01

# Precrack along the x-axis on the circular damage field
def Precrack(x):
    return abs(x[1]) < 1e-2 and -0.2 <= x[0] <= 0.2

# Create Dirichlet boundary conditions for precracks
bc_phi_hole = DirichletBC(V, Constant(1.0), SphericalHole)
if args.with_precrack:
    bc_phi_precrack = DirichletBC(V, Constant(1.0), Precrack)
    bc_phi = [bc_phi_hole, bc_phi_precrack]
else:
    bc_phi = [bc_phi_hole]

# For traction computation (mark the top boundary)
boundaries = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
boundaries.set_all(0)
top.mark(boundaries, 1)
ds = Measure("ds", subdomain_data=boundaries)
n = FacetNormal(mesh)

# Variational forms
unew, uold = Function(W), Function(W)
pnew, pold, Hold = Function(V), Function(V), Function(V)
E_du = ((1.0 - pold)**2) * inner(grad(v), sigma(u)) * dx
E_phi = (Gc*l*inner(grad(p), grad(q)) + ((Gc/l) + 2.0*H(uold, unew, Hold))*inner(p, q) - 2.0*H(uold, unew, Hold)*q) * dx

p_disp = LinearVariationalProblem(lhs(E_du), rhs(E_du), unew, bc_u)
p_phi = LinearVariationalProblem(lhs(E_phi), rhs(E_phi), pnew, bc_phi)
solver_disp = LinearVariationalSolver(p_disp)
solver_phi = LinearVariationalSolver(p_phi)

# Initialization of the iterative procedure and output requests
t = 0
deltaT = args.time_step
tol = args.tolerance
u_r = args.displacement_ratio
conc_f = File(f"{output_dir}/phi.pvd")
fname = open(f'{output_dir}/ForcevsDisp.txt', 'w')

# Staggered scheme
while t <= 1.0:
    t += deltaT
    if t >= 0.7:
        deltaT = 0.0001
    load.t = t*u_r
    iter = 0
    err = 1 # error tolerance

    while err > tol:
        iter += 1
        solver_disp.solve()
        solver_phi.solve()
        err_u = errornorm(unew, uold, norm_type='l2', mesh=None)
        err_phi = errornorm(pnew, pold, norm_type='l2', mesh=None)
        err = max(err_u, err_phi)
        
        uold.assign(unew)
        pold.assign(pnew)
        Hold.assign(project(psi(unew), WW))

        if err < tol:
            print('Iterations:', iter, ', Total time', t)
            if round(t*1e4) % 10 == 0:
                conc_f << pnew
                Traction = dot(sigma(unew), n)
                fy = Traction[1]*ds(1)
                fname.write(str(t*u_r) + "\t" + str(assemble(fy)) + "\n")
	    	    
fname.close()
print('Simulation completed')