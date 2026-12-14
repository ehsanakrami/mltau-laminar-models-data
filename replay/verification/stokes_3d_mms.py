#!/usr/bin/env python3
"""Verify a classical Q2/Q1 Stokes discretization on the unit cube."""

import json

import numpy as np
import scipy
import skfem
from scipy.sparse import bmat, csc_matrix
from scipy.sparse.linalg import spsolve
from skfem import Basis, BilinearForm, ElementHex1, ElementHex2, ElementVector, LinearForm, MeshHex, asm
from skfem.helpers import ddot, div, dot, grad


NU = 0.01
PI = np.pi


def exact(points):
    sin = np.sin(PI*points)
    cos = np.cos(PI*points)
    square = sin**2
    wave = np.sin(2*PI*points)
    derivative = PI*wave
    derivative_wave = 2*PI*np.cos(2*PI*points)
    second = 2*PI**2*np.cos(2*PI*points)
    shape = points.shape
    u = np.zeros(shape)
    du = np.zeros((3, *shape))
    laplace = np.zeros(shape)
    for i, j, sign in ((0, 1, 1), (1, 0, -1)):
        u[i] = sign*square[i]*wave[j]*square[2]
        du[i, i] = sign*derivative[i]*wave[j]*square[2]
        du[i, j] = sign*square[i]*derivative_wave[j]*square[2]
        du[i, 2] = sign*square[i]*wave[j]*derivative[2]
        laplace[i] = (sign*(second[i]*wave[j]*square[2] + square[i]*wave[j]*second[2])
                      - 4*PI**2*u[i])
    p = np.prod(sin, axis=0) - 8/PI**3
    dp = PI*cos*np.stack((sin[1]*sin[2], sin[0]*sin[2], sin[0]*sin[1]))
    return u, du, p, -NU*laplace + dp


@BilinearForm
def viscosity(u, v, _):
    return NU*ddot(grad(u), grad(v))


@BilinearForm
def pressure_row(u, q, _):
    return -q*div(u)


@LinearForm
def mean(q, _):
    return q


@LinearForm
def force(v, problem):
    return dot(exact(problem.x)[3], v)


def solve(n):
    grid = np.linspace(0, 1, n+1)
    mesh = MeshHex.init_tensor(grid, grid, grid)
    velocity = Basis(mesh, ElementVector(ElementHex2()), intorder=8)
    pressure = Basis(mesh, ElementHex1(), intorder=8)
    B = asm(pressure_row, velocity, pressure)
    pmean = csc_matrix(asm(mean, pressure).reshape(-1, 1))
    mixed = bmat([[asm(viscosity, velocity), B.T, None],
                  [B, None, pmean],
                  [None, pmean.T, csc_matrix((1, 1))]], format="csc")
    free = np.setdiff1d(np.arange(mixed.shape[0]), velocity.get_dofs().all())
    rhs = np.r_[asm(force, velocity), np.zeros(pressure.N+1)]
    state = np.zeros_like(rhs)
    state[free] = spsolve(mixed[free][:, free], rhs[free])

    velocity = Basis(mesh, velocity.elem, intorder=10)
    pressure = Basis(mesh, pressure.elem, intorder=10)
    u = velocity.interpolate(state[:velocity.N])
    p = pressure.interpolate(state[velocity.N:-1])
    u_exact, du_exact, p_exact, _ = exact(velocity.global_coordinates())
    return {
        "n": n, "free_dofs": int(free.size),
        "velocity_l2": float(np.sqrt(np.sum((u-u_exact)**2*velocity.dx))),
        "velocity_h1_seminorm": float(np.sqrt(np.sum((u.grad-du_exact)**2*velocity.dx))),
        "pressure_l2": float(np.sqrt(np.sum((p-p_exact)**2*pressure.dx))),
        "divergence_l2": float(np.sqrt(np.sum(div(u)**2*velocity.dx))),
        "max_free_residual": float(np.max(np.abs((mixed@state-rhs)[free]))),
    }


def main():
    rows = [solve(n) for n in (2, 4, 8)]
    metrics = ("velocity_l2", "velocity_h1_seminorm", "pressure_l2")
    rates = {metric: [float(np.log2(a[metric]/b[metric])) for a, b in zip(rows[:-1], rows[1:])]
             for metric in metrics}
    print(json.dumps({
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit_fem": skfem.__version__},
        "scope": "classical steady Q2/Q1 Stokes MMS; no learned multiplier",
        "cases": rows, "rates": rates,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
