from dolfin import *
parameters["form_compiler"]["cpp_optimize"] = True

'''
RT0 seems not enough. We might want BDM

sigma,u formulation

BCs are 

 * inflow vel 
 * zero outlet stress

'''


fileO = XDMFFile("outputs/PastFiveCylinders-MixedNS.xdmf")
fileO.parameters["functions_share_mesh"] = True
fileO.parameters["flush_output"] = True


# ********* Model coefficients and parameters ********* #

t = 0.0; dt = 0.002; T = 0.501; frequencySave = 50;

mu    = Constant(0.001)

# ******* Data ****** #

mesh = Mesh("wmesh.xml");
bdry = MeshFunction("size_t", mesh, "wmesh_facet_region.xml");
ds = Measure("ds", subdomain_data=bdry)
nn = FacetNormal(mesh)

# ********* Finite dimensional spaces ********* #
k = 0
Sh = FiniteElement("BDM", mesh.ufl_cell(), k+1)
Vh = VectorElement("DG", mesh.ufl_cell(), k)
#Zh = FiniteElement("CG", mesh.ufl_cell(), k)

# Mixed space
Hh = FunctionSpace(mesh,MixedElement([Sh,Sh,Vh]))

# test and trial functions for product space
Sol = Function(Hh)
dSol = TrialFunction(Hh)

sig1,sig2,u = split(Sol)
tau1,tau2,v = TestFunctions(Hh)
sig = as_tensor((sig1,sig2))
tau = as_tensor((tau1,tau2))

uold=Function(Hh.sub(2).collapse())

print("Degrees of Freedom : ",   Hh.dim())

# ********* Boundaries and boundary conditions ********* #

inl = 41; out = 42; wall = 43; cyl = 44;

u0 = Constant(1.5)
uin = Expression(("u0*atan(40*x[1]*(1.-x[1]))","0"),u0=u0,degree=2)


bcSig1 = DirichletBC(Hh.sub(0), Constant((0,0)), bdry, out)
bcSig2 = DirichletBC(Hh.sub(1), Constant((0,0)), bdry, out)
bcs = [bcSig1,bcSig2]

uold = Function(Hh.sub(2).collapse())

# ******** Weak forms ************* #

FF = -1.0/dt * dot(u-uold,v)*dx \
     + 1./mu*inner(dev(sig),dev(tau))*dx \
     - 1.0/mu*dot(dev(sig)*u,v)*dx \
     + dot(u,div(tau))*dx + dot(v,div(sig))*dx \
     - dot(uin,tau*nn)*ds(inl)

Tang = derivative(FF, Sol, dSol)

# ******* Solving *************** #
inc = 0
while (t <= T+dt):

    print("t=%.3f" % t)
    solve(FF == 0, Sol, J=Tang, bcs=bcs, solver_parameters={'newton_solver':{'absolute_tolerance':1e-6}})
    sig1_h,sig2_h,u_h = Sol.split()

    assign(uold,u_h)
    
    sig_h = project(as_tensor((sig1_h,sig2_h)),TensorFunctionSpace(mesh,"CG",k+1))
    
    p_h = project(-0.5*tr(sig_h),FunctionSpace(mesh,"DG",k))
    
    
    if (inc % frequencySave == 0):
        sig_h.rename("sig","sig"); fileO.write(sig_h,t)
        u_h.rename("u","u"); fileO.write(u_h,t)
        p_h.rename("p","p"); fileO.write(p_h,t)
    t += dt; inc += 1

