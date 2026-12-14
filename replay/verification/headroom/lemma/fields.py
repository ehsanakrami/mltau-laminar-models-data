"""Pressure-error fields and their profile across the cell layers, for the figure of the wall-row condition.

Flow S (planar no-slip family), nu = 0.2, SH law with the grad-div term off, uniform momentum multipliers
c_M = 1 (default, alpha = 1/4), 1/3 (alpha = 1/12), 0.1 and 2, on n x n square cells.
Output: records/fields_S2.npz with
  cs                the multipliers;
  x, y              sample coordinates (SUB x SUB uniform samples per cell);
  err[k, iy, ix]    mean-free pressure error p_h - p* at the samples for multiplier cs[k], divided by the L2 norm
                    of the mean-free exact pressure;
  node[k, iy, ix]   the same error at the mesh nodes (xn, yn), i.e. the discrete pressure minus the nodal
                    interpolant of the exact one, without the interpolation error inside the cells;
  cell[k, iy, ix]   root-mean-square pressure error of each cell (same normalisation), integrated with the error
                    quadrature of the solver;
  layer[k, j]       root-mean-square pressure error over the cells whose distance to the nearest wall is j cells
                    (same normalisation), integrated with the error quadrature of the solver;
  e_p[k], floor_p   pressure error and best-approximation error of the mesh.
Usage: python3 fields.py [n]     (default n = 32)
"""
import sys

import numpy as np

from common import Problem, SH, make, wall_layer_mask, RECORDS

SUB = 4
CS = [1.0, 1 / 3, 0.1, 2.0]


def sample(prob, flow, z):
    """Mean-free pressure error at SUB x SUB uniform samples of every cell, as an image (ny*SUB, nx*SUB)."""
    nx, ny = prob.grid
    t = (np.arange(SUB) + .5) / SUB
    X, Y = np.meshgrid(t, t, indexing="ij")
    xi = np.column_stack([X.ravel(), Y.ravel()])                       # local points, x index first
    # shape functions in the corner order of the solver: (0,0), (0,1), (1,0), (1,1) as (i_x, i_y)
    N = np.stack([(1 - xi[:, 0]) * (1 - xi[:, 1]), (1 - xi[:, 0]) * xi[:, 1],
                  xi[:, 0] * (1 - xi[:, 1]), xi[:, 0] * xi[:, 1]], 1)
    pa = z[prob.loc][:, prob.d * prob.na:]                             # nodal pressures per cell
    ph = pa @ N.T                                                       # (ne, SUB^2)
    pts = (prob.lo[:, None] + prob.hx * xi).reshape(-1, 2)
    pex = flow(pts, False)[2].reshape(prob.ne, -1)
    w, Nq, D, e, ge, dv, r = prob.fields(z)
    aq = pa @ Nq.T
    # offset of the discrete pressure relative to the exact one, from the quadrature of the solver
    _, _, _, _, _, pq = prob._ref(prob.error_order)
    offset = np.sum((aq - pq) * w) / (w.sum() * prob.ne)
    err = ph - pex - offset
    img = err.reshape(nx, ny, SUB, SUB).transpose(1, 3, 0, 2).reshape(ny * SUB, nx * SUB)
    pn = z[prob.d * prob.n:] - flow(prob.xn, False)[2] - offset         # nodal error, node index = ix * (ny + 1) + iy
    return img, r, w, pn.reshape(nx + 1, ny + 1).T


def main(n=32):
    nu = 0.2
    flow = make("S2", nu)
    prob = Problem(flow, nu, (n, n), law=dict(SH, tc="none"))
    fl = prob.floors()
    _, dist = wall_layer_mask(prob, 1)
    depth = dist.min(1)
    area = float(np.prod(prob.hx))
    imgs, layers, eps, nodes, cells = [], [], [], [], []
    z = None
    for c in CS:
        m = np.column_stack([np.full(prob.ne, c), np.ones(prob.ne)])
        z = prob.robust_solve(m, z)
        img, r, w, pn = sample(prob, flow, z)
        nodes.append(pn)
        cell = (r ** 2 * w).sum(1)
        sc = prob.scores(z)
        assert abs(np.sqrt(cell.sum()) - sc["p"]) < 1e-12 * sc["p"]
        layers.append([np.sqrt(cell[depth == j].sum() / (area * (depth == j).sum())) for j in range(n // 2)])
        cells.append(np.sqrt(cell / area).reshape(n, n).T)
        imgs.append(img)
        eps.append(sc["p"])
        print(f"c_M = {c:.4f}: e_p = {sc['p']:.6e}, e_p/floor = {sc['p'] / fl['p']:.3f}, "
              f"max |sampled error| = {abs(img).max():.4e}")
    scale = fl["norm_p"]
    t = (np.arange(n * SUB) + .5) / (n * SUB)
    out = RECORDS / "fields_S2.npz"
    tn = np.arange(n + 1) / n
    np.savez_compressed(out, cs=np.array(CS), x=t, y=t, err=np.array(imgs) / scale, layer=np.array(layers) / scale,
                        xn=tn, yn=tn, node=np.array(nodes) / scale, cell=np.array(cells) / scale,
                        e_p=np.array(eps), floor_p=fl["p"], norm_p=scale, n=n, nu=nu)
    print("written", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 32)
