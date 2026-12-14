"""Manufactured steady incompressible flows with wall-vanishing velocity on the unit box.

A flow object f is called as f(X, forcing): it returns (u, grad u, p) or, with forcing=True,
(u, grad u, p, body force); grad[:, i, j] = d u_i / d x_j. f.visc(X) returns nu * Laplacian(u).

brick(family, m, k, nu)      the two three-dimensional families S and P of the S53 study (fields.py)
sym2d(...), sym3d(...)       symbolic construction from a stream function / vector potential
planar(family, m, k, nu)     two-dimensional analogues of S and P
layer2d(delta, k, nu)        two-dimensional flow with a wall layer of thickness delta at y = 0
"""
import pathlib
import sys
import numpy as np
import sympy as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "brick3d"))
from fields import exact as _brick_exact  # noqa: E402


class brick:
    def __init__(self, family, m, k, nu):
        self.flow, self.nu, self.d = (family, m, k, nu), nu, 3
        self.label = f"{family}3(m={m},k={k})"

    def __call__(self, X, forcing):
        return _brick_exact(X, self.flow, forcing)

    def visc(self, X):
        f = _brick_exact(X, self.flow, True)[3]
        f0 = _brick_exact(X, self.flow[:3] + (0.,), True)[3]
        return f0 - f


class _symbolic:
    """Velocity from a potential, pressure and force as vectorised functions."""

    def __init__(self, coords, velocity, pressure, nu, label):
        d = len(coords)
        self.d, self.nu, self.label = d, nu, label
        assert sp.simplify(sum(sp.diff(velocity[i], coords[i]) for i in range(d))) == 0
        grad = [[sp.diff(velocity[i], coords[j]) for j in range(d)] for i in range(d)]
        lap = [sum(sp.diff(velocity[i], c, 2) for c in coords) for i in range(d)]
        gp = [sp.diff(pressure, c) for c in coords]
        conv = [sum(grad[i][j] * velocity[j] for j in range(d)) for i in range(d)]
        flat = [g for row in grad for g in row]
        self._kin = sp.lambdify(coords, list(velocity) + flat + [pressure], "numpy", cse=True)
        self._dyn = sp.lambdify(coords, conv + lap + gp, "numpy", cse=True)

    def _eval(self, fun, X, n):
        out = fun(*X.T)
        return np.column_stack([np.broadcast_to(np.asarray(o, float), (len(X),)) for o in out]).reshape(len(X), n)

    def __call__(self, X, forcing):
        d = self.d
        k = self._eval(self._kin, X, d + d * d + 1)
        u, grad, p = k[:, :d], k[:, d:d + d * d].reshape(-1, d, d), k[:, -1]
        if not forcing:
            return u, grad, p
        y = self._eval(self._dyn, X, 3 * d)
        return u, grad, p, y[:, :d] - self.nu * y[:, d:2 * d] + y[:, 2 * d:]

    def visc(self, X):
        d = self.d
        return self.nu * self._eval(self._dyn, X, 3 * d)[:, d:2 * d]


def sym2d(psi, pressure, nu, label="sym2d"):
    x, y = sp.symbols("x y", real=True)
    psi, pressure = psi(x, y), pressure(x, y)
    return _symbolic((x, y), (sp.diff(psi, y), -sp.diff(psi, x)), pressure, nu, label)


def sym3d(potential, pressure, nu, label="sym3d"):
    x, y, z = c = sp.symbols("x y z", real=True)
    A, pressure = potential(x, y, z), pressure(x, y, z)
    u = (sp.diff(A[2], y) - sp.diff(A[1], z), sp.diff(A[0], z) - sp.diff(A[2], x), sp.diff(A[1], x) - sp.diff(A[0], y))
    return _symbolic(c, u, pressure, nu, label)


def _envelope(family, *c):
    if family == "S":
        return sp.Mul(*[sp.sin(sp.pi * t) ** 2 for t in c])
    if family == "P":
        return sp.Mul(*[16 * t ** 2 * (1 - t) ** 2 for t in c])
    raise ValueError(family)


def planar(family, m, k, nu):
    """Two-dimensional analogue of the S and P families: psi = W [sin(m pi x) + 0.7 cos(m pi y)] / pi."""
    pi = sp.pi
    psi = lambda x, y: _envelope(family, x, y) * (sp.sin(m * pi * x) + sp.Rational(7, 10) * sp.cos(m * pi * y)) / pi
    if family == "S":
        prs = lambda x, y: sp.cos(k * pi * x) * sp.sin((k + sp.Rational(1, 4)) * pi * y)
    else:
        prs = lambda x, y: sp.sin(k * pi * x) * sp.cos((k + sp.Rational(1, 4)) * pi * y)
    return sym2d(psi, prs, nu, f"{family}2(m={m},k={k})")


def layer2d(delta, k, nu):
    """Wall layer of thickness delta at y = 0: psi = sin^2(pi x) Phi(y), Phi = (y - delta (1 - exp(-y/delta))) (1 - y)^2 / c."""
    pi = sp.pi
    dl = sp.Float(delta)

    def psi(x, y):
        phi = (y - dl * (1 - sp.exp(-y / dl))) * (1 - y) ** 2
        return sp.sin(pi * x) ** 2 * phi * sp.Float(27 / 4)       # max of y (1 - y)^2 is 4/27

    prs = lambda x, y: sp.cos(k * pi * x) * sp.sin((k + sp.Rational(1, 4)) * pi * y)
    return sym2d(psi, prs, nu, f"L2(delta={delta},k={k})")
