"""Flow objects for X7 of PROTOCOL.md (regularised lid-driven cavity), with the interface of flows.py:
f(X, forcing) -> (u, grad u, p) or (u, grad u, p, body force); grad[:, i, j] = d u_i / d x_j; f.visc(X); f.d, f.nu,
f.label.

cavity(d, nu)        boundary data of the regularised cavity on the unit box: lid velocity
                       d = 2: u_x(x, 1)    = 16 x^2 (1 - x)^2
                       d = 3: u_x(x, y, 1) = 256 x^2 (1 - x)^2 y^2 (1 - y)^2
                     zero elsewhere, zero body force, zero pressure. Only its values at boundary nodes and its
                     (zero) force are used by fem.Problem; its interior values (zero) serve as the interpolant start.
reference(prob, z)   the discrete Q1 solution z of a fine Problem as a flow object: velocity, velocity gradient and
                     pressure of the multilinear field at arbitrary points (exact evaluation of the fine field),
                     zero body force. A coarse Problem built with it as `exact` (nested meshes) gets the lid data
                     as boundary values, zero force, and scores/floors measured against the fine field.
"""
import numpy as np
from itertools import product


class cavity:
    def __init__(self, d, nu):
        assert d in (2, 3)
        self.d, self.nu = d, float(nu)
        self.label = f"cavity{d}(nu={nu:g})"

    def lid(self, X):
        """Lid value of u_x at points X (applied where x_d = 1)."""
        if self.d == 2:
            x = X[:, 0]
            return 16 * x ** 2 * (1 - x) ** 2
        x, y = X[:, 0], X[:, 1]
        return 256 * x ** 2 * (1 - x) ** 2 * y ** 2 * (1 - y) ** 2

    def __call__(self, X, forcing):
        X = np.asarray(X, float)
        n, d = len(X), self.d
        u = np.zeros((n, d))
        top = np.abs(X[:, d - 1] - 1.) <= 1.e-12
        u[top, 0] = self.lid(X[top])
        out = (u, np.zeros((n, d, d)), np.zeros(n))
        return out + (np.zeros((n, d)),) if forcing else out

    def visc(self, X):
        return np.zeros((len(X), self.d))


class reference:
    """Exact evaluation of a fine Q1 field (nodal values in the unknown ordering of fem.Problem)."""

    def __init__(self, prob, z, label=None, law=None):
        self.d = d = prob.d
        self.nu = prob.nu
        self.grid = np.array(prob.grid)
        self.box = np.array(prob.box, float)
        self.hx = self.box / self.grid
        self.dims = tuple(int(n) + 1 for n in self.grid)
        n = prob.n
        z = np.asarray(z, float)
        self.U = z[:d * n].reshape(d, n).copy()          # (d, nodes), C order over dims
        self.P = z[d * n:(d + 1) * n].copy()
        self.law = law
        self.label = label or f"reference{d}(grid={tuple(self.grid)},nu={self.nu:g})"
        self._corners = np.array(list(product(range(2), repeat=d)))

    @classmethod
    def from_arrays(cls, grid, nu, U, P, box=None, label=None, law=None):
        obj = cls.__new__(cls)
        obj.d = d = len(grid)
        obj.nu = float(nu)
        obj.grid = np.array(grid)
        obj.box = np.ones(d) if box is None else np.asarray(box, float)
        obj.hx = obj.box / obj.grid
        obj.dims = tuple(int(n) + 1 for n in grid)
        obj.U, obj.P = np.asarray(U, float), np.asarray(P, float)
        obj.law = law
        obj.label = label or f"reference{d}(grid={tuple(grid)},nu={nu:g})"
        obj._corners = np.array(list(product(range(2), repeat=d)))
        return obj

    def locate(self, X):
        """Cell index (clamped so that points on the upper faces belong to the last cell) and local coordinates."""
        s = np.asarray(X, float) / self.hx
        r = np.rint(s)
        s = np.where(np.abs(s - r) <= 1.e-10 * np.maximum(1., np.abs(s)), r, s)     # nested nodes land exactly
        i = np.clip(np.floor(s).astype(np.int64), 0, self.grid - 1)
        return i, s - i

    def __call__(self, X, forcing, chunk=1 << 18):
        X = np.asarray(X, float)
        m, d = len(X), self.d
        u, g, p = np.empty((m, d)), np.empty((m, d, d)), np.empty(m)
        for a in range(0, m, chunk):
            sl = slice(a, min(m, a + chunk))
            u[sl], g[sl], p[sl] = self._eval(X[sl])
        out = (u, g, p)
        return out + (np.zeros((m, d)),) if forcing else out

    def _eval(self, X):
        d = self.d
        i, t = self.locate(X)
        u = np.zeros((len(X), d))
        g = np.zeros((len(X), d, d))
        p = np.zeros(len(X))
        for c in self._corners:
            f = np.where(c, t, 1 - t)                               # (m, d) one-dimensional factors
            w = f.prod(1)
            node = np.ravel_multi_index((i + c).T, self.dims)
            Uc, Pc = self.U[:, node].T, self.P[node]                 # (m, d), (m,)
            u += w[:, None] * Uc
            p += w * Pc
            for j in range(d):
                dw = (2 * c[j] - 1) / self.hx[j] * np.delete(f, j, axis=1).prod(1)
                g[:, :, j] += dw[:, None] * Uc
        return u, g, p

    def visc(self, X):
        return np.zeros((len(X), self.d))

    def nodal(self):
        """Velocity (d, *dims) and pressure (*dims) arrays."""
        return self.U.reshape((self.d,) + self.dims), self.P.reshape(self.dims)


def save_reference(path, prob, z, **meta):
    np.savez_compressed(path, z=z, grid=np.array(prob.grid), box=np.array(prob.box), nu=prob.nu,
                        **{k: np.asarray(v) for k, v in meta.items()})


def load_reference(path):
    a = np.load(path)
    grid = tuple(int(n) for n in a["grid"])
    d = len(grid)
    n = int(np.prod(np.array(grid) + 1))
    z = a["z"]
    law = str(a["law"]) if "law" in a else None
    return reference.from_arrays(grid, float(a["nu"]), z[:d * n].reshape(d, n), z[d * n:], a["box"], law=law), z
