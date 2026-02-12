from dolfin import *
parameters["form_compiler"]["cpp_optimize"] = True

'''

u,p,T formulation

BCs are 

 * inflow vel 
 * zero outlet stress

'''


fileO = XDMFFile("outputs/PastFiveCylinders-PrimalBoussinesq.xdmf")
fileO.parameters["functions_share_mesh"] = True
fileO.parameters["flush_output"] = True


# ********* Model coefficients and parameters ********* #

t = 0.0; dt = 0.002; Tfinal = 1.5; frequencySave = 10;

mu    = Constant(0.001)
grav  = Constant((0.0,-9.81))
beta  = Constant(0.21)
# ******* Data ****** #

mesh = Mesh("wmesh.xml");
bdry = MeshFunction("size_t", mesh, "wmesh_facet_region.xml");
ds = Measure("ds", subdomain_data=bdry)
nn = FacetNormal(mesh)

# ********* Finite dimensional spaces ********* #
k = 1 # TAylor-Hood elements
Vh = VectorElement("CG", mesh.ufl_cell(), k+1)
Zh = FiniteElement("CG", mesh.ufl_cell(), k)
Qh = FiniteElement("CG", mesh.ufl_cell(), k)

# Mixed space
Hh = FunctionSpace(mesh,MixedElement([Vh,Qh,Zh]))

# test and trial functions for product space
Sol = Function(Hh)
dSol = TrialFunction(Hh)
u, p, T = split(Sol)
v, q, S = TestFunctions(Hh)

uold=Function(Hh.sub(0).collapse())

print("Degrees of Freedom : ",   Hh.dim())

# ********* Boundaries and boundary conditions ********* #

inl = 41; out = 42; wall = 43; cyl = 44;

u0 = Constant(1.5)
uin = Expression(("u0*atan(40*x[1]*(1.-x[1]))","0"),u0=u0,degree=2)


bcuInl = DirichletBC(Hh.sub(0), uin, bdry, inl)
bcuWall = DirichletBC(Hh.sub(0), Constant((0,0)), bdry, wall)
bcuCyl  = DirichletBC(Hh.sub(0), Constant((0,0)), bdry, cyl)
bcTInl = DirichletBC(Hh.sub(2), Constant(1.0), bdry, inl)
bcTCyl = DirichletBC(Hh.sub(2), Constant(0.0), bdry, cyl)
#bcwInl = DirichletBC(Hh.sub(1), win, bdry, inl)

bcs=[bcuInl,bcuWall,bcuCyl,bcTInl,bcTCyl]
uold = Function(Hh.sub(0).collapse())
Told = interpolate(Constant(0.5),Hh.sub(2).collapse())
#pout = Constant(0.)

# ******** Weak forms ************* #

FF = 1.0/dt * dot(u-uold,v)*dx \
     + mu*inner(grad(u),grad(v))*dx \
     + dot(grad(u)*u,v)*dx \
     - p*div(v)*dx - q*div(u)*dx \
     - dot(grav,v)*beta*(T - Constant(0.5))*dx \
    + 1.0/dt*(T - Told)*S*dx \
    + dot(u,grad(T))*S*dx \
    + dot(grad(T),grad(S))*dx \
    - Constant(0.001)*q*dx

Tang = derivative(FF, Sol, dSol)

# ******* Solving *************** #
inc = 0
while (t <= Tfinal+dt):

    print("t=%.3f" % t)
    solve(FF == 0, Sol, J=Tang, bcs=bcs, solver_parameters={'newton_solver':{'absolute_tolerance':1e-6}})
    u_h,p_h, T_h = Sol.split()

    assign(uold,u_h)
    assign(Told,T_h)

    if (inc % frequencySave == 0):
        u_h.rename("u","u"); fileO.write(u_h,t)
        p_h.rename("p","p"); fileO.write(p_h,t)
        T_h.rename("T","T"); fileO.write(T_h,t)
    t += dt; inc += 1

