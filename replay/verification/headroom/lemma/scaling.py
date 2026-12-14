"""Scaling of the wall-layer pressure excess (heuristic of the supplement).

For every record of the square-cell convergence sets S2 and P2 with c != 1/3, the measured excess is the part of
||p_h(c) - p_h(1/3)|| (mean-free L2 norm) carried by the two cell layers next to the walls,
    E = dp * sqrt(dp_wall_share),
and the heuristic predicts E ~ K |1/12 - alpha| alpha^(-beta) nu h^(3/2) ||d_n^2 u_n||_{L2(boundary)}, beta = 1/4,
alpha = c/4, h = 1/n. The script prints, per flow, viscosity and mesh, the mean and coefficient of variation of K over
the multipliers for beta in {0, 1/4, 1/2, 1}, and writes one JSON line per record (x = predicted scale without K,
y = E) to records/collapse.jsonl.

usage: python scaling.py [records/convergence_S2.jsonl records/convergence_P2.jsonl]
"""
import json
import sys

import numpy as np

from common import make, derivs, RECORDS


def wall_curvature_norm(name):
    """||d_n^2 u_n||_{L2(boundary of the unit square)} by the composite midpoint rule on 4000 points per side."""
    flow = make(name, 1.)
    s = (np.arange(4000) + .5) / 4000
    tot = 0.
    for ax in range(2):
        for side in (0., 1.):
            X = np.zeros((len(s), 2))
            X[:, ax] = side
            X[:, 1 - ax] = s
            _, dd = derivs(flow, X, 2)
            tot += np.sum(dd[:, ax] ** 2) / len(s)
    return float(np.sqrt(tot))


if __name__ == "__main__":
    files = sys.argv[1:] or [str(RECORDS / "convergence_S2.jsonl"), str(RECORDS / "convergence_P2.jsonl")]
    rows = [json.loads(l) for f in files for l in open(f) if '"dp"' in l]
    norms = {name: wall_curvature_norm(name) for name in sorted({r["flow"] for r in rows})}
    print("||d_n^2 u_n||_L2(boundary):", {k: round(v, 4) for k, v in norms.items()})
    with open(RECORDS / "collapse.jsonl", "w") as fh:
        for r in rows:
            a, h = r["c"] / 4, 1 / r["grid"][0]
            x = abs(1 / 12 - a) * a ** -.25 * r["nu"] * h ** 1.5 * norms[r["flow"]]
            y = r["dp"] * np.sqrt(r["dp_wall_share"])
            fh.write(json.dumps(dict(flow=r["flow"], nu=r["nu"], n=r["grid"][0], c=r["c"], x=x, y=y, K=y / x)) + "\n")
    print("fit of E = K |1/12-alpha| alpha^-beta nu h^1.5 ||d_n^2 u_n||, mean and cv of K over the multipliers")
    for name in sorted(norms):
        for nu in sorted({r["nu"] for r in rows}, reverse=True):
            for n in sorted({r["grid"][0] for r in rows}):
                sel = [r for r in rows if r["flow"] == name and r["nu"] == nu and r["grid"][0] == n]
                if not sel:
                    continue
                a = np.array([r["c"] / 4 for r in sel])
                E = np.array([r["dp"] * np.sqrt(r["dp_wall_share"]) for r in sel])
                out = []
                for beta in (0, .25, .5, 1.):
                    K = E / (abs(1 / 12 - a) * a ** -beta * nu * (1 / n) ** 1.5 * norms[name])
                    out.append("beta=%.2f: K %.3g cv %.2f" % (beta, K.mean(), K.std() / K.mean()))
                print(name, "nu", nu, "n", n, " | ".join(out))
