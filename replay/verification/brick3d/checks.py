"""Verification before training, including separate channel re-solves."""
from itertools import permutations, product
import json
import numpy as np
from fields import exact,features
from solver import System,rule

def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def manufactured(flow,rng):
    x = rng.uniform(.02,.98,(192,3))
    u,g,p,f = exact(x,flow)
    h = 2.e-4
    # Fourth-order differences of values only. Neither analytic gradient
    # nor analytic Laplacian enters the independent forcing reconstruction.
    lap = np.zeros_like(u)
    cols,grads = [],[]
    for e in np.eye(3):
        data = [exact(x+j*h*e,flow,False) for j in [-2,-1,1,2]]
        for k,out in [(0,cols),(2,grads)]:
            a,b,c,d = [t[k] for t in data]
            out.append((a-8*b+8*c-d)/(12*h))
        a,b,c,d = [t[0] for t in data]
        lap += (-a+16*b-30*u+16*c-d)/(12*h*h)
    grad = np.stack(cols,axis=2)
    forcing = np.einsum("eij,ej->ei",grad,u)-flow[3]*lap+np.column_stack(grads)
    faces = []
    for axis,side in product(range(3),range(2)):
        y = x.copy()
        y[:,axis] = side
        faces.append(np.max(abs(exact(y,flow,False)[0])))
    x,w,_,_ = rule(22)
    v,G,_ = exact(x,flow,False)
    conv = np.einsum("eij,ej->ei",G,v)
    eig = np.linalg.eigvalsh(v.T@(w[:,None]*v))
    out = dict(flow=flow,max_wall=max(faces),max_div=abs(g.trace(axis1=1,axis2=2)).max(),
               gradient_rel=rel(grad,g),forcing_rel=rel(forcing,f),
               velocity_gram=eig.tolist(),advection_L2=np.sqrt(w@(conv*conv).sum(1)))
    assert max(faces)<1.e-12 and out["max_div"]<1.e-12
    assert out["gradient_rel"]<1.e-8 and out["forcing_rel"]<1.e-6
    assert eig.min()>1.e-5 and out["advection_L2"]>.01
    return out

def verify():
    rng = np.random.default_rng(3256)
    flows = [(f,m,k,nu) for f in ("S","P") for m,k,nu in
             ((1.1,1.75,.06),(1.6,2.25,.035))]
    report = dict(analytic=[manufactured(q,rng) for q in flows])
    flow,grid = ("S",1.,1.5,.05),(4,5,4)
    S = System(flow,grid,tol=1.e-13)
    m = np.exp(rng.uniform(-2,1,(S.ne,2)))
    z = S.z0.copy()
    z[S.free] = rng.normal(0,.15,len(S.free))
    delta = S.z0.copy()
    delta[S.free] = rng.normal(size=len(S.free))
    tangents = []
    for directional in [False, True]:
        rhs,J,*_ = S.assemble(z,m,True,directional)
        for h in (1.e-4,1.e-5,1.e-6):
            fd = (S.assemble(z+h*delta,m,False,directional)-
                  S.assemble(z-h*delta,m,False,directional))/(2*h)
            tangents.append(dict(directional=directional,h=h,rel=rel(fd,J@delta[S.free])))
    report["jvp"] = tangents
    assert max(a["rel"] for a in tangents if a["h"]==1.e-6)<1.e-8
    rhs,J,*_ = S.assemble(z,m)
    T = System(flow,grid,U=2.3,L=1.7)
    zz = T.z0.copy()
    zz[T.free] = z[T.free]*T.unit
    R,H,*_ = T.assemble(zz,m)
    similarity = dict(value=rel(R/T.scale,rhs),
                      tangent=rel((H@(T.unit*delta[T.free]))/T.scale,J@delta[S.free]),
                      features=rel(T.design(zz),S.design(z)))
    report["similarity"] = similarity
    assert max(similarity.values())<1.e-12
    shifted = z.copy()
    shifted[3*S.n:] += 1.7
    report["pressure_shift"] = dict(residual=rel(S.assemble(shifted,m,False),rhs),
        score=abs(S.scores(z)["p"]-S.scores(shifted)["p"]),
        features=rel(S.design(shifted),S.design(z)))
    assert max(report["pressure_shift"].values())<1.e-12
    a = np.array([.3,-1.2,.7])
    T = System(flow,grid)
    T.force[:] = a
    test = T.z0.copy()
    xyz = np.array(list(product(*(np.linspace(0,1,n+1) for n in grid))))
    test[3*T.n:] = xyz@a
    report["affine_pressure"] = abs(T.assemble(test,m,False)).max()
    assert report["affine_pressure"]<1.e-13
    # 48 signed permutations on anisotropic cells.
    v,B,b,f,x = (rng.normal(size=(25,3)),rng.normal(size=(25,3,3)),
                 rng.normal(size=(25,3)),rng.normal(size=(25,3)),rng.random((25,3)))
    hx = np.array([.2,.3,.1])
    ref = features(v,B,b,f,x,hx,.04)
    vals = []
    for axes,sign in product(permutations(range(3)),product((-1,1),repeat=3)):
        Q = np.eye(3)[list(axes)]*np.array(sign)[:,None]
        u = features(v@Q.T,Q@B@Q.T,b@Q.T,f@Q.T,(x-.5)@Q.T+.5,hx[list(axes)],.04)
        vals.append(abs(u-ref).max())
    report["axis_feature_max"] = max(vals)
    assert max(vals)<1.e-12
    z,info = S.solve(m)
    g = S.gradient(z,m)
    adj = []
    for k in range(2):
        dz = np.zeros_like(m)
        dz[:,k] = rng.normal(size=S.ne)
        target = np.sum(g*dz)
        for h in (1.e-2,1.e-3,1.e-4):
            scores = []
            for sign in (-1,1):
                y,_ = S.solve(m*np.exp(sign*h*dz),start=z)
                scores.append(S.scores(y)["F"])
            fd = (scores[1]-scores[0])/(2*h)
            adj.append(dict(channel=k,h=h,fd=fd,adjoint=target,rel=abs(fd/target-1)))
        assert adj[-1]["rel"]<1.e-6, adj[-1]
    report["adjoint"] = adj
    return report

if __name__=="__main__":
    print(json.dumps(verify(),indent=2,allow_nan=False))
