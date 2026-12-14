"""Post hoc: the steady similarity experiment of the parent directory with the sixteen-input refit as a sixth arm."""
import argparse, itertools, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # parent: fit.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit import DATA, KEEP, fit
import fit16
sys.path.insert(0,str(DATA))
import continuous_metric, inference, rect_fe

ARMS = ['SH','constant','ridge','uniform','reduced','dimless16']
SCALES = [(1,1),(2,1),(1,2)]

def exact(x,y,k,nu):
    pi = np.pi
    sx,sy = np.sin(pi*x)**2,np.sin(pi*y)**2
    a,b = np.sin(2*pi*x),np.sin(2*pi*y)
    c,d = np.cos(2*pi*x),np.cos(2*pi*y)
    u,v = sx*b,-a*sy
    X,Y = k*pi*x,k*pi*y
    f = pi*a*b*u + 2*pi*sx*d*v - nu*2*pi**2*(2*c-1)*b + k*pi*np.cos(X)*np.sin(Y)
    g = -2*pi*c*sy*u - pi*a*b*v + nu*2*pi**2*(2*d-1)*a + k*pi*np.sin(X)*np.cos(Y)
    return np.stack((u,v,np.sin(X)*np.sin(Y)),-1),np.stack((f,g),-1)

class System:
    def __init__(self,nx,ny,k,nu,U,L,order):
        self.nu,self.U,self.L = nu*U*L,U,L
        self.cell = np.array([L/nx,L/ny])
        self.area = np.prod(self.cell)
        ids = np.arange((ny+1)*(nx+1)).reshape(ny+1,nx+1)
        self.n = n = ids.size
        self.conn = C = np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1],ids[1:,1:]],-1).reshape(-1,4)
        self.lo = np.stack(np.meshgrid(np.arange(nx),np.arange(ny)),-1).reshape(-1,2)*self.cell
        self.loc = np.hstack([C,C+n,C+2*n])
        self.free = np.r_[ids[1:-1,1:-1].ravel(),ids[1:-1,1:-1].ravel()+n,np.arange(2*n+1,3*n)]
        self.rows = np.repeat(self.loc,12,axis=1).ravel()
        self.cols = np.tile(self.loc,(1,12)).ravel()
        t,w = np.polynomial.legendre.leggauss(order)
        x,y = np.stack(np.meshgrid((t+1)/2,(t+1)/2),0).reshape(2,-1)
        self.w = np.outer(w,w).ravel()*self.area/4
        N = np.stack([(1-x)*(1-y),x*(1-y),(1-x)*y,x*y],-1)
        D = np.stack([np.stack([y-1,1-y,-y,y],-1),np.stack([x-1,-x,1-x,x],-1)],-1)/self.cell
        self.V = V = np.zeros((len(x),12,2))
        V[:,:4,0],V[:,4:8,1] = N,N
        self.G = G = np.zeros((len(x),12,2,2))
        G[:,:4,0],G[:,4:8,1] = D,D
        self.P = P = np.zeros_like(V)
        P[:,8:] = D
        Q = np.zeros((len(x),12))
        Q[:,8:] = N
        self.div = div = G.trace(axis1=2,axis2=3)
        E = .5*(G+G.swapaxes(2,3))
        M = Q.T@(self.w[:,None]*div)
        self.K = M-M.T+2*self.nu*np.einsum('q,qvij,quij->vu',self.w,E,E)
        points = (self.lo[:,None]+self.cell*np.stack([x,y],-1))/L
        self.force = (U**2/L)*exact(*points.transpose(2,0,1),k,nu)[1]

    def assemble(self,z,m,jac):
        a = z[self.loc]
        u = np.einsum('qvi,ev->eqi',self.V,a)
        du = np.einsum('qvij,ev->eqij',self.G,a)
        adv = np.einsum('eqij,eqj->eqi',du,u)-self.force
        strong = adv+np.einsum('qvi,ev->eqi',self.P,a)
        test = np.einsum('qvij,eqj->eqvi',self.G,u)+self.P
        div = a@self.div.T
        T = 1/np.sqrt(4*(u*u).sum(-1)/self.area+(4*self.nu/self.area)**2)
        tm,tc = self.w*m[:,None]*T,self.w*m[:,None]*self.area/T
        local = a@self.K.T + np.einsum('qvi,eqi->ev',self.V,self.w[:,None]*adv)
        local += (tc*div)@self.div + np.einsum('eqvi,eqi->ev',test,tm[:,:,None]*strong)
        rhs = np.bincount(self.loc.ravel(),local.ravel(),minlength=3*self.n)[self.free]
        if not jac:
            return rhs
        # Exact Newton derivative including both clocks and the moving Petrov test.
        ds = test + np.einsum('eqij,quj->equi',du,self.V)
        logt = (-4/self.area*T**2)[:,:,None]*np.einsum('eqi,qui->equ',u,self.V)
        K = self.K + np.einsum('qvi,equi->evu',self.V,self.w[:,None,None]*(ds-self.P))
        K += np.einsum('qv,equ->evu',self.div,tc[:,:,None]*(self.div-div[:,:,None]*logt))
        dflux = tm[:,:,None,None]*(ds+strong[:,:,None,:]*logt[:,:,:,None])
        K += test.transpose(0,2,1,3).reshape(len(a),12,-1)@dflux.transpose(0,2,1,3).reshape(len(a),12,-1).swapaxes(1,2)
        K += np.einsum('qvij,eqi,quj->evu',self.G,tm[:,:,None]*strong,self.V,optimize=True)
        H = coo_matrix((K.ravel(),(self.rows,self.cols)),shape=(len(z),len(z))).tocsc()
        return rhs,H[self.free][:,self.free]

    def solve(self,m):
        z = np.zeros(3*self.n)
        scale = np.where(self.free<2*self.n,self.U**2,self.U)*self.L
        for it in range(31):
            rhs,J = self.assemble(z,m,True)
            err = float(np.max(abs(rhs/scale)))
            if err<1e-12:
                return z,it,err
            step = spsolve(J,-rhs)
            for i in range(10):
                tmp = z.copy()
                tmp[self.free] += step*2.**(-i)
                if np.linalg.norm(self.assemble(tmp,m,False)/scale)<np.linalg.norm(rhs/scale):
                    z = tmp
                    break
            else:
                break
        raise ArithmeticError(f'Newton stopped at {it}, residual {err}')

    def mesh(self,z):
        return dict(ids=np.arange(len(self.conn)),lo=self.lo,size=np.tile(self.cell,(len(self.conn),1)),
                    p=1,values=z.reshape(3,-1).T[self.conn].reshape(-1,2,2,3))

def run(config):
    nx,ny,k,nu,U,L,order = config
    s = System(*config)
    out = dict(nx=nx,ny=ny,k=k,nu=nu,U=U,L=L,order=order,arms={})
    fitdata = fit()
    fit16d = fit16.fit()
    c = np.ones(len(s.conn))
    fields = dict(SH=c,constant=c*fitdata['constant'])
    for arm in ARMS:
        if arm not in fields:
            out['arms'][arm] = dict(failure='missing predictor')
            continue
        m = fields[arm]
        try:
            z,it,err = s.solve(m)
        except ArithmeticError as exc:
            out['arms'][arm] = dict(failure=str(exc))
            continue
        mesh = s.mesh(z)
        if arm=='SH':
            _,X = continuous_metric.augment(mesh,s.nu)
            published = json.loads((DATA/'selected_ridge.json').read_text())
            fields['ridge'] = inference.predict(published,X,'continuous_metric24')
            fields['uniform'] = c*np.exp(np.mean(np.log(fields['ridge'])))
            fields['reduced'] = inference.predict(fitdata['reduced'],X[:,KEEP],'similarity10')
            fields['dimless16'] = inference.predict(fit16d['reduced'],X[:,fit16.KEEP],'similarity10')
        scaled = dict(mesh,lo=s.lo/L,size=mesh['size']/L,values=mesh['values']/[U,U,U*U])
        norms = rect_fe.integrate(scaled,lambda x,y:exact(x,y,k,nu)[0],order=16)
        out['arms'][arm] = dict(iterations=it,residual=err,gm=float(np.exp(np.log(m).mean())),
                               minimum=float(min(m)),maximum=float(max(m)),**norms)
    return out

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--order',type=int,default=8)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    cases = [(nx,ny,k,nu,U,L,args.order) for (nx,ny),k,nu,(U,L) in
             itertools.product([(12,8),(8,12)],[1.25,2.75],[.032,.064],SCALES)]
    if args.pilot:
        cases = cases[:1]
    with ProcessPoolExecutor(args.workers) as pool:
        print(json.dumps(list(pool.map(run,cases)),indent=2,allow_nan=False))
