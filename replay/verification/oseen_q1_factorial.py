#!/usr/bin/env python3
"""Independent affine Q1 Oseen control with matched weak operators."""
import json
import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

NU = 0.01
B = np.array([1., 0.4])
PI = np.pi
METRICS = ['velocity_l2', 'velocity_h1_seminorm', 'pressure_l2', 'divergence_l2']

def quadrature(order, h):
    a, w = np.polynomial.legendre.leggauss(order)
    x, y = [z.ravel() for z in np.meshgrid((a + 1)/2, (a + 1)/2)]
    N = np.stack(((1-x)*(1-y), x*(1-y), (1-x)*y, x*y), axis=1)
    dx = np.stack((y-1, 1-y, -y, y), axis=1)/h
    dy = np.stack((x-1, -x, 1-x, x), axis=1)/h
    return h*np.column_stack((x, y)), N, np.stack((dx, dy), axis=-1), np.outer(w,w).ravel()*h*h/4

def truth(points, case):
    x, y = points[...,0], points[...,1]
    u = np.zeros_like(points)
    grad_u = np.zeros((*x.shape,2,2))
    laplace = np.zeros_like(points)
    if case == 'mms':
        u[...,0] = np.sin(PI*x)**2*np.sin(2*PI*y)
        u[...,1] = -np.sin(2*PI*x)*np.sin(PI*y)**2
        grad_u[...,0,0] = PI*np.sin(2*PI*x)*np.sin(2*PI*y)
        grad_u[...,1,1] = -grad_u[...,0,0]
        grad_u[...,0,1] = 2*PI*np.sin(PI*x)**2*np.cos(2*PI*y)
        grad_u[...,1,0] = -2*PI*np.cos(2*PI*x)*np.sin(PI*y)**2
        laplace[...,0] = 2*PI**2*(2*np.cos(2*PI*x)-1)*np.sin(2*PI*y)
        laplace[...,1] = -2*PI**2*(2*np.cos(2*PI*y)-1)*np.sin(2*PI*x)
    if case == 'affine':
        p = x-.5
        grad_p = np.stack((np.ones_like(x), np.zeros_like(y)), axis=-1)
    else:
        p = np.sin(PI*x)*np.sin(PI*y)-4/PI**2
        grad_p = PI*np.stack((np.cos(PI*x)*np.sin(PI*y),np.sin(PI*x)*np.cos(PI*y)),axis=-1)
    f = -NU*laplace + grad_u@B + grad_p
    return u, grad_u, p, f

def run(n, full, c, cases):
    # Velocity components and pressure use consecutive global Q1 node blocks.
    h = 1/n
    gx,gy = np.meshgrid(np.arange(n+1),np.arange(n+1))
    coords = h*np.column_stack((gx.ravel(),gy.ravel()))
    local = np.arange((n+1)**2).reshape(n+1,n+1)
    conn = np.column_stack([a.ravel() for a in (local[:-1,:-1],local[:-1,1:],local[1:,:-1],local[1:,1:])])
    count=len(coords)
    indices=np.concatenate((conn,conn+count,conn+2*count),axis=1)
    origin=coords[conn[:,0]]
    offsets,N,dN,w=quadrature(10,h)
    values = np.zeros((len(w), 12, 2))
    values[:, :4, 0] = N
    values[:, 4:8, 1] = N
    grad = np.zeros((len(w), 12, 2, 2))
    grad[:, :4, 0, :] = dN
    grad[:, 4:8, 1, :] = dN
    p = np.zeros((len(w), 12))
    p[:, 8:] = N
    grad_p = np.zeros_like(values)
    grad_p[:, 8:, :] = dN
    adv=grad@B
    div=np.trace(grad,axis1=2,axis2=3)
    eps=(grad+grad.swapaxes(-1,-2))*.5
    g=adv+grad_p
    strong=g.copy()
    # The affine Q1 Laplacian vanishes, but the mixed derivative remains.
    if full:
        mixed=np.array([1,-1,-1,1])/h**2
        strong[:,:4,1]-=NU*mixed
        strong[:,4:8,0]-=NU*mixed
    base=(4*np.dot(B,B)/h**2+(4*NU/h**2)**2)**-.5
    tau_m,tau_c=c*base,c*h*h/base
    # Symmetric weak stress and the same mixed signs in all four operators.
    K = 2*NU*np.einsum('q,qvij,quij->vu',w,eps,eps)
    K += np.einsum('q,qvi,qui->vu',w,values,adv)
    K += np.einsum('q,qv,qu->vu',w,p,div) - np.einsum('q,qv,qu->vu',w,div,p)
    K += tau_c*np.einsum('q,qv,qu->vu',w,div,div) + tau_m*np.einsum('q,qvi,qui->vu',w,g,strong)
    i = np.broadcast_to(indices[:,:,None], (len(conn),12,12)).ravel()
    j = np.broadcast_to(indices[:,None,:], (len(conn),12,12)).ravel()
    A=coo_matrix((np.tile(K.ravel(),len(conn)),(i,j)),shape=(3*count,3*count)).tocsc()
    vfix=local[(gx==0)|(gx==n)|(gy==0)|(gy==n)].ravel()
    # Eliminate zero wall velocities and one pressure reference coefficient.
    free=np.setdiff1d(np.arange(3*count),np.r_[vfix,vfix+count,2*count])
    lu=splu(A[free][:,free])
    output={}
    for case in cases:
        f=truth(origin[:,None,:]+offsets,case)[3]
        f_elem=np.einsum('q,qvi,eqi->ev',w,values+tau_m*g,f)
        rhs=np.bincount(indices.ravel(),f_elem.ravel(),minlength=3*count)
        z = np.zeros_like(rhs)
        z[free] = lu.solve(rhs[free])
        q,Nq,dNq,wq=quadrature(16,h)
        z_u=np.stack((z[:count][conn],z[count:2*count][conn]),axis=-1)
        u_h=np.einsum('qa,eac->eqc',Nq,z_u)
        du_h=np.einsum('qad,eac->eqcd',dNq,z_u)
        p_h=np.einsum('qa,ea->eq',Nq,z[2*count:][conn])
        ut,dut,pt,_=truth(origin[:,None,:]+q,case)
        p_error=p_h-pt
        p_error-=np.sum(p_error*wq)
        values_n=[np.sum((u_h-ut)**2,axis=-1),np.sum((du_h-dut)**2,axis=(-1,-2)),p_error**2,
                  np.trace(du_h,axis1=-2,axis2=-1)**2]
        result = {name: float(np.sqrt(np.sum(wq*v))) for name,v in zip(METRICS,values_n)}
        result["max_free_residual"] = float(np.max(np.abs((A@z-rhs)[free])))
        output[case]=result
    return {"n":n,"residual":"full" if full else "vector","multiplier":c,"cases":output}

if __name__ == '__main__':
    data = [run(n, full, c, ("mms", "affine", "sine"))
            for n in (8, 16, 24, 32) for full in (False, True) for c in (1., .249)]
    receipt = {
        "numpy": np.__version__, "scipy": scipy.__version__,
        "viscosity": NU, "advection": B.tolist(),
        "scope": "stationary affine Q1 Oseen control with frozen coefficients; no learned arm",
        "cases": data,
    }
    print(json.dumps(receipt, indent=2, allow_nan=False))
