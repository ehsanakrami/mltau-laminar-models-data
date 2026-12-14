"""Diagonal (direction-split) momentum parameter, fem_split.SplitProblem, grad-div term off.

stretch   flows S2 and P2, nu = 0.2, cells of aspect ratio 1, 4 and 16: kv = 9 and multiplier 1, so that in the
          diffusive limit T_ii = h_i^2/(12 nu), the wall-consistent value at every wall whatever the aspect ratio.
through   flow T2 (through-flow data corrected to zero discrete flux), square cells: kv_i = 1/(16 alpha*_i^2) per
          direction, so that T_ii = alpha*_i h^2/nu with the consistent values alpha*_x = 1/(12*1.64) on the walls
          x = 0, 1 and alpha*_y = 0.64/(12*1.64) on y = 0, 1 (constant on each wall for this flow).
Records: pressure error, its ratio to the best-approximation floor, wall share of the squared error (two cell
layers), velocity error and floor, observed order between successive meshes.

usage: python tensor.py SET [--quick] [--out FILE]      SET: stretch | through
"""
import argparse
import json
import sys

import numpy as np

from common import make, wall_layer_mask, fix_flux, RECORDS
from fem_split import SplitProblem

GRIDS = {1: [[16, 16], [32, 32], [64, 64]], 4: [[32, 8], [64, 16], [128, 32], [256, 64]],
         16: [[64, 4], [128, 8], [256, 16], [512, 32]]}
ASTAR = np.array([1 / (12 * 1.64), 0.64 / (12 * 1.64)])


def run(flow_name, nu, grids, kv, fixflux, label, fh):
    prev = None
    for g in grids:
        prob = SplitProblem(make(flow_name, nu), nu, tuple(g), law=dict(tc="none", kv=kv))
        if fixflux:
            fix_flux(prob)
        info = {}
        z = prob.robust_solve(np.ones((prob.ne, 2)), None, info=info)
        sc, fl = prob.scores(z), prob.floors()
        w, N, D, e, ge, dv, r = prob.fields(z)
        cell = (r ** 2 * w).sum(1)
        wall, _ = wall_layer_mask(prob, 2)
        out = dict(flow=flow_name, nu=nu, grid=g, setting=label, e_p=sc["p"], ratio=sc["p"] / fl["p"],
                   e_u=sc["u"], ratio_u=sc["u"] / fl["u"], wall_share=float(cell[wall].sum() / cell.sum()),
                   newton=info.get("iterations"), start=info.get("start"))
        if prev:
            out["order"] = float(np.log(prev[0] / sc["p"]) / np.log(g[-1] / prev[1]))
        prev = (sc["p"], g[-1])
        print(json.dumps(out), file=fh, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=("stretch", "through"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    RECORDS.mkdir(exist_ok=True)
    fh = open(a.out, "w") if a.out else sys.stdout
    k = 2 if a.quick else None
    if a.set == "stretch":
        for name in ("S2", "P2"):
            for ar in (1, 4, 16):
                run(name, 0.2, GRIDS[ar][:k], 9., False, "diagonal tensor, aspect %d" % ar, fh)
    else:
        sq = [[16, 16], [32, 32], [64, 64], [128, 128]][:k]
        run("T2", 0.2, sq, 1 / (16 * ASTAR ** 2), True, "per-wall tensor, zero flux", fh)
