"""Separated derivatives of the vector potential and pressure on the unit cube."""
from itertools import product
from math import comb
from functools import lru_cache
import numpy as np

def exact(X, flow, forcing=True):
    family, m, k, nu = flow
    pi = np.pi
    x = X.T
    orders = 4 if forcing else 3
    if family == "S":
        w = [np.sin(pi*x)**2] + [
            -.5*(2*pi)**d*np.cos(2*pi*x+d*pi/2) for d in range(1, orders)]
        shift = np.array([pi/2, 0, pi/2])
    elif family == "P":
        w = [16*x*x*(1-x)**2, 32*x*(1-x)*(1-2*x),
             32*(1-6*x+6*x*x), 192*(2*x-1)]
        shift = np.array([0, pi/2, 0])
    else:
        raise ValueError(family)
    mod = [sum(comb(d,j)*w[d-j]*(m*pi)**j*np.sin(m*pi*x+j*pi/2)
               for j in range(d+1)) for d in range(orders)]
    @lru_cache(None)
    def potential(i, *dirs):
        value = (1, .7, .4)[i]/pi
        for axis in range(3):
            tab = mod if axis == (i+1)%3 else w
            value = value * tab[dirs.count(axis)][axis]
        return value

    def vel(i,*dirs):
        a,b = (i+1)%3,(i+2)%3
        return potential(b,a,*dirs)-potential(a,b,*dirs)
    u = np.column_stack([vel(i) for i in range(3)])
    grad = np.column_stack([vel(i,j) for i,j in product(range(3),repeat=2)]).reshape(-1,3,3)
    freq = pi*(k+np.arange(3)*.25)
    phase = X*freq+shift
    wave = np.sin(phase)
    p = wave.prod(1)
    if not forcing:
        return u,grad,p
    gp = np.cos(phase)*freq*np.roll(wave,1,1)*np.roll(wave,-1,1)
    lap = np.column_stack([sum(vel(i,j,j) for j in range(3)) for i in range(3)])
    f = np.einsum("eij,ej->ei",grad,u)-nu*lap+gp
    return u,grad,p,f

def features(u,grad,gp,force,x,hx,nu,L=1.):
    h = np.prod(hx)**(1/3)
    v = h*u/nu
    B = h*h*grad/nu
    b,f = gp*h**3/nu**2,force*h**3/nu**2
    bv = np.einsum("eij,ej->ei",B,v)
    r = bv+b-f
    ell = hx/h
    s = np.minimum(x,1-x)*L/hx
    def norm(a):
        return np.linalg.norm(a.reshape(len(v),-1),axis=1)
    def dot(a,b):
        return (a*b).sum(1)
    t = B.trace(axis1=1,axis2=2)
    raw = np.column_stack([
        norm(v),norm(B),norm((B+B.transpose(0,2,1))/2),norm((B-B.transpose(0,2,1))/2),
        t,abs(t),norm(b),norm(f),norm(r),norm(bv),dot(v,b),dot(v,r),dot(b,r),
        dot(v/ell,v/ell),dot(v*ell,v*ell),np.full(len(v),ell.max()/ell.min()),
        s.min(1),np.exp(-s).sum(1),(s*ell).min(1),norm(B)/(1+norm(v)),
        norm(r)/(1+norm(b)+norm(f)),abs(t)/(1+norm(B))])
    return np.arcsinh(raw)
