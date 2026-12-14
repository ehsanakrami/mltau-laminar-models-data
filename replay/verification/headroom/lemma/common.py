"""Shared pieces of the wall-row checks: the manufactured flows, exact derivatives at points, the wall rows of a mesh,
the wall-layer mask, multiplier fields and the zero-flux correction of through-flow data.

The solver modules (fem.py, fem_split.py, flows.py) are imported from the parent directory.
"""
import pathlib
import sys

import numpy as np
import sympy as sp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import flows  # noqa: E402
from fem import Problem, SH  # noqa: E402,F401

RECORDS = HERE / "records"


def kovasznay(nu):
    Re = 1 / nu
    lam = Re / 2 - sp.sqrt(Re ** 2 / 4 + 4 * sp.pi ** 2)
    psi = lambda x, y: (y - 0.5) - sp.exp(lam * (x - 0.5)) * sp.sin(2 * sp.pi * (y - 0.5)) / (2 * sp.pi)
    prs = lambda x, y: (1 - sp.exp(2 * lam * (x - 0.5))) / 2
    return flows.sym2d(psi, prs, nu, "Kovasznay")


def sinus(nu):
    """Through-flow data: separable stream function, non-zero velocity on all four sides."""
    psi = lambda x, y: (sp.sin(sp.pi * (x + sp.Rational(1, 5))) * sp.sin(sp.pi * (sp.Rational(4, 5) * y + sp.Rational(3, 10)))
                        / sp.pi)
    prs = lambda x, y: sp.cos(sp.pi * x) * sp.sin(sp.Rational(3, 2) * sp.pi * y)
    return flows.sym2d(psi, prs, nu, "sinus")


def make(name, nu):
    """S2, P2: planar no-slip families; S3, P3: the three-dimensional no-slip families; K2: Kovasznay; T2: through-flow."""
    if name == "S2":
        return flows.planar("S", 1.1, 1.75, nu)
    if name == "P2":
        return flows.planar("P", 1.6, 2.25, nu)
    if name == "S3":
        return flows.brick("S", 1.1, 1.75, nu)
    if name == "P3":
        return flows.brick("P", 1.6, 2.25, nu)
    if name == "K2":
        return kovasznay(nu)
    if name == "T2":
        return sinus(nu)
    raise ValueError(name)


def derivs(flow, X, d):
    """(Lap u)_i from flow.visc / nu, and d^2 u_j / dx_j^2 by fourth-order central differences of the exact gradient."""
    lap = flow.visc(X) / flow.nu
    dd = np.zeros((len(X), d))
    dlt = 1.e-4
    for j in range(d):
        e = np.zeros(d)
        e[j] = dlt
        gp, gm = flow(X + e, False)[1][:, j, j], flow(X - e, False)[1][:, j, j]
        g2p, g2m = flow(X + 2 * e, False)[1][:, j, j], flow(X - 2 * e, False)[1][:, j, j]
        dd[:, j] = (8 * (gp - gm) - (g2p - g2m)) / (12 * dlt)
    return lap, dd


def wall_rows(prob):
    """Wall nodes that lie on exactly one wall: node index, normal axis, sign of the inward normal."""
    idx = np.stack(np.unravel_index(np.arange(prob.n), prob.dims), 1)
    onlo, onhi = idx == 0, idx == prob.dims - 1
    out = []
    for j in np.flatnonzero((onlo | onhi).sum(1) == 1):
        ax = int(np.flatnonzero(onlo[j] | onhi[j])[0])
        out.append((j, ax, 1. if onlo[j, ax] else -1.))
    return out


def wall_layer_mask(prob, layers=2):
    """Cells within `layers` cell layers of any wall, and the per-axis distance (in cells) to the nearest wall."""
    idx = np.stack(np.unravel_index(np.arange(prob.ne), prob.grid), 1)
    g = np.array(prob.grid)
    dist = np.minimum(idx, g - 1 - idx)
    return (dist < layers).any(1), dist


def multipliers(prob, flow, spec, c):
    """Momentum multiplier per cell.
    uniform     c everywhere;
    wallnormal  c in the interior and (h_n/h)^2/3 in cells touching exactly one wall (alpha = 1/12 there);
    alphastar   as wallnormal with the pointwise consistent value alpha*(x) = d_n^2 u_n / (12 (Lap u).n) at the foot
                of the cell centre on the wall, clipped to [1e-3, 1]."""
    m = np.full(prob.ne, float(c))
    if spec == "uniform":
        return m
    _, dist = wall_layer_mask(prob, 1)
    touch = dist == 0
    one = touch.sum(1) == 1
    ax = np.argmax(touch, 1)
    hn = prob.hx[ax]
    if spec == "wallnormal":
        m[one] = (hn[one] / prob.h) ** 2 / 3
        return m
    if spec == "alphastar":
        cells = np.flatnonzero(one)
        X = prob.lo[cells] + .5 * prob.hx
        a = ax[cells]
        lo = prob.lo[cells, a] < .5
        X[np.arange(len(cells)), a] = np.where(lo, 0., prob.box[a])
        lap, dd = derivs(flow, X, prob.d)
        k = np.arange(len(cells))
        with np.errstate(divide="ignore", invalid="ignore"):
            ast = dd[k, a] / (12 * lap[k, a])
        ast = np.clip(np.where(np.isfinite(ast), ast, 1 / 12), 1.e-3, 1.)
        m[cells] = 4 * ast * (hn[cells] / prob.h) ** 2
        return m
    raise ValueError(spec)


def boundary_flux(prob, z):
    """Discrete outward flux of the nodal boundary velocity (d = 2, unit square): the sum of all continuity rows of the
    Galerkin term, int_{boundary} I_h u . n_out ds."""
    n, N = prob.grid, prob.n
    idx = np.stack(np.unravel_index(np.arange(N), prob.dims), 1)
    tot = 0.
    for ax in range(2):
        for side, s in ((0, -1.), (n[ax], 1.)):
            nodes = np.flatnonzero(idx[:, ax] == side)
            t = 1 - ax
            nodes = nodes[np.argsort(idx[nodes, t])]
            v = z[ax * N + nodes]
            tot += s * np.sum((v[1:] + v[:-1]) / 2) * prob.hx[t]
    return tot


def fix_flux(prob):
    """Add the uniform outward normal velocity -F/|boundary| (an O(h^2) change of the data) so that the discrete boundary
    flux of the interpolated data vanishes and the continuity rows are compatible."""
    N = prob.n
    idx = np.stack(np.unravel_index(np.arange(N), prob.dims), 1)
    F = boundary_flux(prob, prob.z0)
    for ax in range(2):
        for side, s in ((0, -1.), (prob.grid[ax], 1.)):
            nodes = np.flatnonzero(idx[:, ax] == side)
            prob.z0[ax * N + nodes] += -s * F / 4.
    assert abs(boundary_flux(prob, prob.z0)) < 1.e-14
    return F
