"""Pressure convergence against the momentum multiplier with the grad-div term off (SH law, tau_C = 0).

For every mesh of a set and every multiplier c (alpha = c/4 at walls in the diffusive limit of the SH law on square
cells) the script solves the discrete problem and records the velocity and mean-free pressure errors, the
best-approximation floors, the share of the squared pressure error in the two cell layers next to the walls and,
for c different from the reference multiplier (1/3 unless stated), the L2 norm of p_h(c) - p_h(ref) (mean-free) with
its wall share.

Multiplier fields (common.multipliers): uniform; wallnormal (alpha = 1/12 in the first layer of every wall, using
the wall-normal spacing); alphastar (pointwise consistent value of through-flow data in the first layer).
'fixflux' corrects the interpolated through-flow data to zero discrete boundary flux.

usage: python convergence.py SET [--quick] [--out FILE]
  SET: S2 | P2 | 3d | A4 | A16 | T | Tfix | Kfix
"""
import argparse
import json
import sys
import time

import numpy as np

from common import Problem, SH, make, multipliers, wall_layer_mask, fix_flux, RECORDS

C2 = [0.1, 0.2, 0.5, 1.0, 2.0]
SQ = [[16, 16], [32, 32], [64, 64], [128, 128]]
A4 = [[32, 8], [64, 16], [128, 32], [256, 64]]
A16 = [[64, 4], [128, 8], [256, 16], [512, 32]]
CUBES = [[6, 6, 6], [8, 8, 8], [12, 12, 12], [16, 16, 16]]

SETS = {
    "S2": [dict(flow="S2", nu=nu, grids=SQ, cs=C2) for nu in (0.2, 0.01)],
    "P2": [dict(flow="P2", nu=nu, grids=SQ, cs=C2) for nu in (0.2, 0.01)],
    "3d": [dict(flow=f, nu=nu, grids=CUBES, cs=[0.15, 1.0]) for f in ("S3", "P3") for nu in (0.16, 0.02)],
    "A4": [j for f in ("S2", "P2") for j in (
        dict(flow=f, nu=0.2, grids=A4, cs=[1 / 12, 1 / 3, 1.0, 4 / 3]),
        dict(flow=f, nu=0.2, grids=A4, cs=[0.2361, 1 / 3, 1.0], law={"directional": True}),
        dict(flow=f, nu=0.2, grids=A4, cs=[1 / 3, 1.0], spec="wallnormal"))],
    "A16": [j for f in ("S2", "P2") for j in (
        dict(flow=f, nu=0.2, grids=A16, cs=[1 / 48, 1 / 3, 1.0, 16 / 3]),
        dict(flow=f, nu=0.2, grids=A16, cs=[1 / 3, 1.0], law={"directional": True}),
        dict(flow=f, nu=0.2, grids=A16, cs=[1 / 3, 1.0], spec="wallnormal"))],
    "T": [dict(flow="T2", nu=0.2, grids=SQ, cs=[0.1, 0.13, 0.2, 1 / 3, 1.0]),
          dict(flow="T2", nu=0.2, grids=SQ, cs=[1 / 3], spec="alphastar", ref=0.13),
          dict(flow="K2", nu=0.1, grids=SQ, cs=[0.01, 0.1, 1 / 3, 1.0]),
          dict(flow="K2", nu=0.1, grids=SQ, cs=[1 / 3], spec="alphastar", ref=0.01)],
    "Tfix": [dict(flow="T2", nu=0.2, grids=SQ, cs=[0.13, 0.2, 1 / 3, 1.0], fixflux=True),
             dict(flow="T2", nu=0.2, grids=SQ, cs=[], spec="alphastar", fixflux=True)],
    "Kfix": [dict(flow="K2", nu=0.1, grids=SQ, cs=[0.01, 0.1, 1 / 3, 1.0], fixflux=True),
             dict(flow="K2", nu=0.1, grids=SQ, cs=[], spec="alphastar", fixflux=True)],
}


def run(job, fh):
    flow = make(job["flow"], job["nu"])
    law = dict(SH, tc="none", **job.get("law", {}))
    ref = job.get("ref", 1 / 3)
    spec = job.get("spec", "uniform")
    for grid in job["grids"]:
        t0 = time.time()
        prob = Problem(flow, job["nu"], grid, law=law)
        if job.get("fixflux"):
            fix_flux(prob)
        bnd = np.setdiff1d(np.arange(len(prob.z0)), prob.free)
        fl = prob.floors()
        wall, _ = wall_layer_mask(prob, 2)
        sols, z = {}, None
        for c in [ref] + [c for c in job["cs"] if c != ref]:
            m = multipliers(prob, flow, spec, c)
            info = {}
            try:
                z = prob.robust_solve(np.column_stack([m, np.ones(prob.ne)]), z, info=info)
            except ArithmeticError as err:
                print(json.dumps(dict(job=job, grid=grid, c=c, failure=str(err))), file=fh, flush=True)
                continue
            # the boundary data of every converged branch must be those of the (possibly corrected) problem
            assert np.array_equal(z[bnd], prob.z0[bnd]), "boundary data changed by the solve branch"
            sols[c] = z
            sc = prob.scores(z)
            w, N, D, e, ge, dv, r = prob.fields(z)
            cell = (r ** 2 * w).sum(1)
            out = dict(flow=job["flow"], nu=job["nu"], grid=list(grid), c=c,
                       spec=spec + ("+fixflux" if job.get("fixflux") else ""), law=job.get("law", {}),
                       e_p=sc["p"], e_u=sc["u"], e_H1=sc["H1"], div=sc["d"], floor_p=fl["p"], floor_u=fl["u"],
                       wall_share=float(cell[wall].sum() / cell.sum()), m_range=[float(m.min()), float(m.max())],
                       newton=info.get("iterations"), start=info.get("start"))
            if ref in sols and c != ref:
                dp = (z - sols[ref])[prob.loc][:, prob.d * prob.na:] @ N.T
                dp = dp - np.sum(dp * w) / (w.sum() * prob.ne)
                cd = (dp ** 2 * w).sum(1)
                out.update(dp=float(np.sqrt(cd.sum())), dp_wall_share=float(cd[wall].sum() / cd.sum()))
            out["seconds"] = round(time.time() - t0, 1)
            print(json.dumps(out), file=fh, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=sorted(SETS))
    ap.add_argument("--quick", action="store_true", help="two coarsest meshes and at most two multipliers per job")
    ap.add_argument("--out")
    a = ap.parse_args()
    RECORDS.mkdir(exist_ok=True)
    fh = open(a.out, "w") if a.out else sys.stdout
    for job in SETS[a.set]:
        if a.quick:
            job = dict(job, grids=job["grids"][:2], cs=job["cs"][:2])
        run(job, fh)
