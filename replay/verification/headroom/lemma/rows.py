"""Continuity rows of the nodal interpolant of the exact solution, assembled by the solver, against the leading term
of the wall-row lemma,

    rho_W = H h_n^2 [ (1/12) d_n^2 u_n - alpha (Lap u).n ](x0),   n the inward unit normal,

H the product of the tangential spacings and alpha = tau nu / h_n^2, tau the value of the parameter law at the node.
Rows of wall nodes on exactly one wall are compared; interior rows and edge/corner rows (pinned node excluded) are
reported by their maxima.

Parameter settings
  frozen  tau constant: algebraic law with kv = 1e8 and multiplier c sqrt(kv), so that tau = c h^2/(4 nu) up to a
          relative perturbation of order Pe^2/kv; alpha = c (h/h_n)^2/4
  SH      the default law (velocity dependent), multiplier c; alpha from tau(u(x0)) at the node
consistent=True subtracts nu Lap u (exact) from the strong residual; the leading term is then (1/12) d_n^2 u_n alone.

usage: python rows.py SET [--quick] [--out FILE]
  SET: noslip2d | stretch2d | through2d | 3d
"""
import argparse
import json
import sys

import numpy as np

from common import Problem, SH, make, derivs, wall_rows, RECORDS


def check(name, nu, grid, setting, c, consistent=False):
    flow = make(name, nu)
    d = len(grid)
    kv = 1.e8 if setting == "frozen" else 1.
    prob = Problem(flow, nu, grid, law=dict(SH, tc="none", kv=kv), consistent=consistent)
    u, g, p = flow(prob.xn, False)
    z = np.concatenate([u[:, i] for i in range(d)] + [p])
    mult = c * np.sqrt(kv)
    rhs = prob.assemble(z, np.tile([mult, 1.], (prob.ne, 1)), jac=False)
    rows = wall_rows(prob)
    nodes = np.array([r[0] for r in rows])
    ax = np.array([r[1] for r in rows])
    sgn = np.array([r[2] for r in rows])
    lap, dd = derivs(flow, prob.xn[nodes], d)
    hn = prob.hx[ax]
    H = np.prod(prob.hx) / hn
    alpha = prob.tau(u[nodes])[0] * mult * nu / hn ** 2
    k = np.arange(len(nodes))
    lead = sgn * H * hn ** 2 * (dd[k, ax] / 12 - (0. if consistent else alpha) * lap[k, ax])
    rho = rhs[prob.pos[d * prob.n + nodes]]
    scale = max(np.abs(lead).max(), 1e-300)
    interior = float(np.abs(rhs[prob.pos[d * prob.n + prob.inner]]).max())
    idx = np.stack(np.unravel_index(np.arange(prob.n), prob.dims), 1)
    nb = ((idx == 0) | (idx == prob.dims - 1)).sum(1)
    low = np.flatnonzero((nb >= 2) & (np.arange(prob.n) > 0))
    err = rho - lead
    return dict(flow=name, nu=nu, grid=list(grid), setting=setting, c=c, consistent=consistent, rows=len(nodes),
                max_lead=float(scale), max_rho=float(np.abs(rho).max()), rel_max=float(np.abs(err).max() / scale),
                abs_max=float(np.abs(err).max()), interior_max=interior,
                edge_corner_max=float(np.abs(rhs[prob.pos[d * prob.n + low]]).max()),
                alpha_range=[float(alpha.min()), float(alpha.max())])


def jobs(which, quick):
    out = []
    if which == "noslip2d":
        ns = (16, 32) if quick else (16, 32, 64, 128)
        for name in ("S2", "P2"):
            for nu in (0.2, 0.01):
                for n in ns:
                    for setting, c, cons in (("frozen", 1 / 3, False), ("frozen", 1., False), ("frozen", 3., False),
                                             ("SH", 1., False), ("frozen", 1., True)):
                        if cons and nu != 0.2:
                            continue
                        out.append(dict(name=name, nu=nu, grid=[n, n], setting=setting, c=c, consistent=cons))
    elif which == "stretch2d":
        grids = ([32, 8], [64, 16]) if quick else ([32, 8], [64, 16], [128, 32])
        for name in ("S2", "P2"):
            for g in grids:
                for c in (1 / 3, 1.):
                    out.append(dict(name=name, nu=0.2, grid=g, setting="frozen", c=c))
    elif which == "through2d":
        ns = (16, 32) if quick else (16, 32, 64, 128)
        for name, nus in (("T2", (0.2, 0.01)), ("K2", (0.1, 0.025))):
            for nu in nus:
                for n in ns:
                    for setting, c in (("frozen", 1 / 3), ("frozen", 1.), ("SH", 1.)):
                        out.append(dict(name=name, nu=nu, grid=[n, n], setting=setting, c=c))
    elif which == "3d":
        ns = (8, 12) if quick else (8, 12, 16, 24)
        for name in ("S3", "P3"):
            for nu in (0.16, 0.01):
                for n in ns:
                    for setting, c in (("frozen", 1 / 3), ("frozen", 1.), ("SH", 1.)):
                        out.append(dict(name=name, nu=nu, grid=[n, n, n], setting=setting, c=c))
    else:
        raise ValueError(which)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    RECORDS.mkdir(exist_ok=True)
    fh = open(a.out, "w") if a.out else sys.stdout
    for job in jobs(a.set, a.quick):
        print(json.dumps(check(**job)), file=fh, flush=True)
