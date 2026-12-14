"""Steady, trilinear equal-order Navier–Stokes on affine Cartesian bricks."""
from functools import cached_property, lru_cache
from itertools import product
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from fields import exact, features

corners = np.array(list(product(range(2),repeat=3)))

@lru_cache(None)
def rule(order):
    r,w = np.polynomial.legendre.leggauss(order)
    idx = np.array(list(product(range(order),repeat=3)))
    x = (1+r[idx])/2
    phi = np.where(corners[None,:,:],x[:,None,:],1-x[:,None,:])
    N = phi.prod(2)
    D = (2*corners-1)*np.roll(phi,-1,2)*np.roll(phi,1,2)
    return x,w[idx].prod(1)/8,N,D

class System:
    def __init__(self,flow,grid,order=4,error_order=8,U=1.,L=1.,tol=1.e-11):
        self.flow,self.grid,self.U,self.L,self.tol = flow,tuple(grid),U,L,tol
        self.error_order = error_order
        self.nu = nu = flow[-1]*U*L
        self.hx = hx = L/np.array(grid)
        self.h = np.prod(hx)**(1/3)
        idx = np.array(list(product(*(range(d) for d in grid))))
        self.lo = idx*hx
        dims = np.array(grid)+1
        self.n = n = int(np.prod(dims))
        self.conn = C = np.ravel_multi_index((idx[:,None]+corners).transpose(2,0,1),dims)
        self.ne = len(C)
        self.loc = np.hstack([C+i*n for i in range(4)])
        ids = np.arange(n).reshape(dims)[1:-1,1:-1,1:-1].ravel()
        self.free = np.r_[ids,ids+n,ids+2*n,np.arange(3*n+1,4*n)]
        self.rows = np.repeat(self.loc,32,axis=1).ravel()
        self.cols = np.tile(self.loc,(1,32)).ravel()
        self.scale = np.where(self.free<3*n,U**2,U)*L**2
        self.unit = np.where(self.free<3*n,U,U**2)
        x,w,N,D = rule(order)
        self.w = w*np.prod(hx)
        V = self.V = np.zeros((len(w),32,3))
        G = self.G = np.zeros((len(w),32,3,3))
        P = self.P = np.zeros_like(V)
        Q = np.zeros((len(w),32))
        for i in range(3):
            V[:,8*i:8*i+8,i] = N
            G[:,8*i:8*i+8,i] = D/hx
        P[:,24:] = D/hx
        Q[:,24:] = N
        self.div = G.trace(axis1=2,axis2=3)
        E = .5*(G+G.transpose(0,1,3,2))
        A = Q.T@(self.w[:,None]*self.div)
        self.K = A-A.T+2*nu*np.einsum("q,qvij,qbij->vb",self.w,E,E)
        points = ((self.lo[:,None]+hx*x)/L).reshape(-1,3)
        self.force = exact(points,flow)[-1].reshape(len(C),-1,3)*U**2/L
        self.z0 = np.zeros(4*n)

    def design(self,z):
        x = (self.lo+.5*self.hx)/self.L
        a = z[self.loc].reshape(-1,4,8)
        _,_,N,D = rule(1)
        grad = a@(D[0]/self.hx)
        f = exact(x,self.flow)[-1]*self.U**2/self.L
        return features(a[:,:3]@N[0],grad[:,:3],grad[:,3],f,x,
                        self.hx,self.nu,self.L)

    def gather(self,local):
        return np.bincount(self.loc.ravel(),local.ravel(),minlength=4*self.n)[self.free]

    def assemble(self,z,m,jac=True,directional=False):
        a = z[self.loc]
        V,G,P,w = self.V,self.G,self.P,self.w
        u = np.einsum("qvi,ev->eqi",V,a)
        du = np.einsum("qvij,ev->eqij",G,a)
        adv = np.einsum("eqij,eqj->eqi",du,u)-self.force
        strong = adv+np.einsum("qvi,ev->eqi",P,a)
        test = np.einsum("qvij,eqj->eqvi",G,u)+P
        div = a@self.div.T
        metric = self.hx**-2 if directional else np.full(3,self.h**-2)
        T = 1/np.sqrt(4*((u*u)*metric).sum(2)+(4*self.nu)**2*np.mean(metric**2))
        tm,tc = w*m[:,0,None]*T,w*m[:,1,None]/(metric.mean()*T)
        M = np.einsum("eqvi,eqi->ev",test,tm[:,:,None]*strong)
        C = (tc*div)@self.div
        rhs = self.gather(a@self.K.T+np.einsum("qvi,eqi->ev",V,w[:,None]*adv)+M+C)
        if not jac:
            return rhs
        # Derivative in the state for a fixed cell field. Include the moving test.
        ds = test+np.einsum("eqij,qvj->eqvi",du,V)
        logt = (-4*T**2)[:,:,None]*np.einsum("eqi,qvi->eqv",u*metric,V)
        K = self.K+np.einsum("qvi,eqbi->evb",V,w[:,None,None]*(ds-P),optimize=True)
        K += self.div.T@(tc[:,:,None]*(self.div-div[:,:,None]*logt))
        dflux = tm[:,:,None,None]*(ds+strong[:,:,None,:]*logt[:,:,:,None])
        def mat(Y):
            return Y.transpose(0,2,1,3).reshape(len(a),32,-1)
        K += mat(test)@mat(dflux).transpose(0,2,1)
        K += np.einsum("qvij,eqi,qbj->evb",G,tm[:,:,None]*strong,V,optimize=True)
        J = coo_matrix((K.ravel(),(self.rows,self.cols)),shape=(len(z),len(z))).tocsc()
        return rhs,J[self.free][:,self.free],M,C

    def solve(self,m,directional=False,start=None):
        z = self.z0.copy() if start is None else start.copy()
        for it in range(31):
            rhs,J,M,C = self.assemble(z,m,True,directional)
            err = float(abs(rhs/self.scale).max())
            if err < self.tol:
                return z,dict(iterations=it,residual=err)
            step = splu(J).solve(-rhs)
            for i in range(12):
                trial = z.copy()
                trial[self.free] += step*2.**(-i)
                check = self.assemble(trial,m,False,directional)
                if np.linalg.norm(check/self.scale)<np.linalg.norm(rhs/self.scale):
                    z = trial
                    break
            else:
                raise ArithmeticError(f"line search failed at iteration {it}, residual {err}")
        raise ArithmeticError(f"iteration limit, residual {err}")

    def reference(self,order):
        x,w,N,D = rule(order)
        pts = (self.lo[:,None]+self.hx*x)/self.L
        u,g,p = exact(pts.reshape(-1,3),self.flow,False)
        return w/self.ne,N,D*(self.L/self.hx),u.reshape(self.ne,-1,3),g.reshape(self.ne,-1,3,3),p.reshape(self.ne,-1)

    @cached_property
    def ref(self):
        return self.reference(self.error_order)

    def scores(self,z,derivative=False,order=None):
        w,N,D,u,grad,p = self.ref if order is None else self.reference(order)
        a = z[self.loc].reshape(self.ne,4,8)
        V,Q = a[:,:3]/self.U,a[:,3]/self.U**2
        e = N@V.transpose(0,2,1)-u
        g = np.einsum("qai,eja->eqji",D,V)
        d = g.trace(axis1=2,axis2=3)
        r = Q@N.T-p
        r -= np.sum(r*w)
        def square(t):
            return np.sum(t.reshape(self.ne,len(w),-1)**2*w[:,None])
        eu,ep,ed,H1 = np.sqrt([square(t) for t in (e,r,d,g-grad)])
        if not min(eu,ep,ed)>0 or not np.isfinite([eu,ep,ed,H1]).all():
            raise ArithmeticError("nonpositive or invalid norms")
        out = dict(u=eu,p=ep,d=ed,H1=H1,F=np.log(eu)+np.log(ep)+.2*np.log(ed))
        if not derivative:
            return out
        dv = (e.transpose(0,2,1)*w)@N/eu**2
        dv += .2*np.einsum("eq,qai->eia",d*w,D)/ed**2
        dp = (r*w)@N/ep**2
        local = np.hstack([dv.reshape(self.ne,24)/self.U,dp/self.U**2])
        return out,self.gather(local)

    def gradient(self,z,m):
        _,J,M,C = self.assemble(z,m)
        _,b = self.scores(z,True)
        lam = np.zeros_like(z)
        lam[self.free] = splu(J).solve(b,trans="T")
        return -np.column_stack([(lam[self.loc]*s).sum(1) for s in (M,C)])
