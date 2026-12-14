"""Momentum rows of the nodal interpolant (tau frozen at c h^2/(4 nu)): maximum over the first node layer next to the
wall against the maximum over nodes at least three layers away, and their observed orders.

usage: python momentum_rows.py [--quick] [--out FILE]
"""
import argparse
import json
import sys

import numpy as np

from common import Problem, SH, make, RECORDS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    RECORDS.mkdir(exist_ok=True)
    fh = open(a.out, "w") if a.out else sys.stdout
    ns = (16, 32) if a.quick else (16, 32, 64, 128)
    kv = 1.e8
    for name, nu, c in (("S2", 0.2, 1.0), ("S2", 0.2, 1 / 3), ("P2", 0.01, 1.0), ("T2", 0.2, 1.0)):
        prev = None
        for n in ns:
            flow = make(name, nu)
            prob = Problem(flow, nu, (n, n), law=dict(SH, tc="none", kv=kv))
            u, g, p = flow(prob.xn, False)
            z = np.concatenate([u[:, 0], u[:, 1], p])
            rhs = prob.assemble(z, np.tile([c * np.sqrt(kv), 1.], (prob.ne, 1)), jac=False)
            idx = np.stack(np.unravel_index(np.arange(prob.n), prob.dims), 1)
            dist = np.minimum(idx, n - idx).min(1)
            out = {}
            for lab, sel in (("layer1", dist == 1), ("deep", dist >= 3)):
                nodes = np.flatnonzero(sel)
                vals = np.concatenate([rhs[prob.pos[i * prob.n + nodes]] for i in range(2)])
                out[lab] = float(np.abs(vals).max())
            r = dict(flow=name, nu=nu, c=c, n=n, **out)
            if prev:
                r["ord_layer1"] = float(np.log2(prev["layer1"] / out["layer1"]))
                r["ord_deep"] = float(np.log2(prev["deep"] / out["deep"]))
            prev = out
            print(json.dumps(r), file=fh, flush=True)
