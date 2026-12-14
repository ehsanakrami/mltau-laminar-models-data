"""Next-order wall-row term at alpha = 1/12 on no-slip walls (d = 2, square cells, tau frozen at h^2/(12 nu)):

    rho = H h_n^2 [ -(h_n^2/144) d_n^4 u_n - (h_t^2/(144 nu)) d_t^2 f_n ](x0) + O(h^(d+4)),   u_n = u . n_inward,

compared with the rows assembled by the solver for the flows S2 and P2 at nu = 0.2 and 0.01. The deviation should
decrease with order d + 4 = 6.

usage: python next_term.py [--quick] [--out FILE]
"""
import argparse
import json
import sys

import numpy as np
import sympy as sp

from common import Problem, SH, make, wall_rows, flows, RECORDS

x, y = sp.symbols("x y", real=True)


def expressions(family, m, k, nu):
    pi = sp.pi
    psi = flows._envelope(family, x, y) * (sp.sin(m * pi * x) + sp.Rational(7, 10) * sp.cos(m * pi * y)) / pi
    if family == "S":
        p = sp.cos(k * pi * x) * sp.sin((k + sp.Rational(1, 4)) * pi * y)
    else:
        p = sp.sin(k * pi * x) * sp.cos((k + sp.Rational(1, 4)) * pi * y)
    u = [sp.diff(psi, y), -sp.diff(psi, x)]
    X = (x, y)
    f = [sum(sp.diff(u[i], X[j]) * u[j] for j in range(2)) + sp.diff(p, X[i])
         - nu * (sp.diff(u[i], x, 2) + sp.diff(u[i], y, 2)) for i in range(2)]
    d4 = [sp.lambdify(X, sp.diff(u[a], X[a], 4)) for a in range(2)]          # d_a^4 u_a
    ft = [sp.lambdify(X, sp.diff(f[a], X[1 - a], 2)) for a in range(2)]      # d_t^2 f_a, t the other axis
    return d4, ft


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    RECORDS.mkdir(exist_ok=True)
    fh = open(a.out, "w") if a.out else sys.stdout
    ns = (16, 32) if a.quick else (16, 32, 64, 128)
    kv, c = 1.e8, 1 / 3
    for fam, name, m, k in (("S", "S2", 1.1, 1.75), ("P", "P2", 1.6, 2.25)):
        for nu in (0.2, 0.01):
            d4, ft = expressions(fam, sp.Float(m), sp.Float(k), nu)
            flow = make(name, nu)
            prev = None
            for n in ns:
                prob = Problem(flow, nu, (n, n), law=dict(SH, tc="none", kv=kv))
                uu, g, pp = flow(prob.xn, False)
                z = np.concatenate([uu[:, 0], uu[:, 1], pp])
                rhs = prob.assemble(z, np.tile([c * np.sqrt(kv), 1.], (prob.ne, 1)), jac=False)
                rows = wall_rows(prob)
                nodes = np.array([r[0] for r in rows])
                ax = np.array([r[1] for r in rows])
                sg = np.array([r[2] for r in rows])
                P = prob.xn[nodes]
                hn, ht = prob.hx[ax], prob.hx[1 - ax]
                D4 = np.array([d4[i](*pt) for i, pt in zip(ax, P)])
                FT = np.array([ft[i](*pt) for i, pt in zip(ax, P)])
                pred = sg * ht * hn ** 2 * (-(hn ** 2 / 144) * D4 - (ht ** 2 / 144) * FT / nu)
                rho = rhs[prob.pos[2 * prob.n + nodes]]
                err, sc = np.abs(rho - pred).max(), np.abs(pred).max()
                out = dict(flow=name, nu=nu, n=n, max_rho=float(np.abs(rho).max()), max_pred=float(sc),
                           rel_dev=float(err / sc))
                if prev:
                    out["order_dev"] = float(np.log2(prev / err))
                prev = err
                print(json.dumps(out), file=fh, flush=True)
