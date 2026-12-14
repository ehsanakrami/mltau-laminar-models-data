"""Through-flow data (flow T2, nu = 0.2, SH law, grad-div off): discrete boundary flux of the interpolated data before
and after the zero-flux correction, pressure error, and the shares of the squared pressure error in the four corner
blocks of 3 x 3 cells and in the two-cell wall strip.

usage: python through_flux.py [--quick] [--out FILE]
"""
import argparse
import json
import sys

import numpy as np

from common import Problem, SH, make, boundary_flux, fix_flux, RECORDS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    RECORDS.mkdir(exist_ok=True)
    fh = open(a.out, "w") if a.out else sys.stdout
    nu = 0.2
    for n in ((16, 32) if a.quick else (16, 32, 64, 128)):
        for fix in (False, True):
            for c in (1 / 3, 1.0):
                prob = Problem(make("T2", nu), nu, (n, n), law=dict(SH, tc="none"))
                F0 = boundary_flux(prob, prob.z0)
                if fix:
                    fix_flux(prob)
                F1 = boundary_flux(prob, prob.z0)
                z = prob.solve(np.tile([c, 1.], (prob.ne, 1)))
                w, N, D, e, ge, dv, r = prob.fields(z)
                cell = (r ** 2 * w).sum(1).reshape(n, n)
                corner = cell[:3, :3].sum() + cell[:3, -3:].sum() + cell[-3:, :3].sum() + cell[-3:, -3:].sum()
                strip = cell.sum() - cell[2:-2, 2:-2].sum()
                print(json.dumps(dict(flow="T2", nu=nu, n=n, c=c, fix=fix, flux_before=F0, flux_after=F1,
                                      e_p=prob.scores(z)["p"], corner_share=float(corner / cell.sum()),
                                      strip_share=float(strip / cell.sum()))), file=fh, flush=True)
