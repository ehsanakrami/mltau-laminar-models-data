"""Checks of the dimension-generic solver: regression against the stored S53 results, tangent, adjoint,
floors and a manufactured convergence ladder. Run: python3 tests.py > tests.json"""
import json, pathlib, sys
import numpy as np
from fem import Problem, SH
from flows import brick, planar, layer2d

here = pathlib.Path(__file__).resolve().parent
LAWS = dict(SH=SH, SH9=dict(kv=9., kc=.25), metric=dict(kv=None, kc=None, directional=True),
            coth=dict(tm="coth", tc="coth"), coth_none=dict(tm="coth", tc="none"))

def law(name, d):
    L = dict(LAWS[name])
    if name == "metric":
        L.update(kv=36. * d, kc=1 / (4. * d))
    return L

def regression():
    """SH arm and two uniform pairs on the twelve primary positions of the S53 study."""
    recs = json.loads((here.parent / "brick3d/results/results.json").read_text())
    worst = 0.
    for r in recs:
        if r["mode"] != "test":
            continue
        flow, grid = r["case"]
        prob = Problem(brick(*flow), flow[3], grid)
        for arm, pair in (("SH", (1., 1.)), ("grid", (1., 1 / 128))):
            z = prob.solve(np.tile(pair, (prob.ne, 1)))
            sc = prob.scores(z)
            for k in "upd":
                worst = max(worst, abs(sc[k] / r["arms"][arm][k] - 1))
            worst = max(worst, abs(sc["H1"] / r["arms"][arm]["H1"] - 1))
    return dict(max_relative_difference=worst)

def tangent_adjoint(flow, grid, name, seed=0):
    rng = np.random.default_rng(seed)
    prob = Problem(flow, flow.nu, grid, law=law(name, flow.d))
    m = np.exp(rng.uniform(-1.5, 1., (prob.ne, 2)))
    z = prob.z0.copy()
    z[prob.free] = .3 * rng.standard_normal(prob.nfree)
    r0, J, _, _ = prob.assemble(z, m)
    v = rng.standard_normal(prob.nfree)
    out = {}
    for eps in (1.e-5, 1.e-6):
        zp, zm = z.copy(), z.copy()
        zp[prob.free] += eps * v
        zm[prob.free] -= eps * v
        fd = (prob.assemble(zp, m, False) - prob.assemble(zm, m, False)) / (2 * eps)
        out[f"tangent_{eps:g}"] = float(np.linalg.norm(fd - J @ v) / np.linalg.norm(J @ v))
    zs = prob.robust_solve(m)
    g = prob.gradients(zs, m, keys=("u", "p", "d", "H1"))
    dm = rng.standard_normal((prob.ne, 2))
    eps = 1.e-4
    sp_, sm_ = (prob.scores(prob.solve(m * np.exp(s * eps * dm), start=zs)) for s in (1, -1))
    for k in g:
        fd = (np.log(sp_[k]) - np.log(sm_[k])) / (2 * eps)
        out[f"adjoint_{k}"] = float(abs(fd - (g[k] * dm).sum()) / abs(fd))
    fl = prob.floors()
    sc = prob.scores(zs)
    out["floor_ok"] = bool(fl["u"] <= sc["u"] * (1 + 1e-12) and fl["p"] <= sc["p"] * (1 + 1e-12))
    return out

def ladder(flow, name, grids):
    rows = []
    for n in grids:
        prob = Problem(flow, flow.nu, (n,) * flow.d, law=law(name, flow.d), error_order=6)
        info = {}
        z = prob.solve(np.ones((prob.ne, 2)), info=info)
        sc, fl = prob.scores(z), prob.floors()
        rows.append(dict(n=n, **sc, floor_u=fl["u"], floor_p=fl["p"], **info))
    for a, b in zip(rows, rows[1:]):
        for k in ("u", "p", "H1", "floor_u", "floor_p"):
            b["order_" + k] = float(np.log(a[k] / b[k]) / np.log(b["n"] / a["n"]))
    return rows

if __name__ == "__main__":
    out = dict(regression=regression() if '--quick' not in sys.argv else None)
    print("regression", out["regression"], file=sys.stderr, flush=True)
    out["checks"] = {}
    cases = (("3D-S", brick("S", 1.1, 1.75, .06), (4, 3, 5)), ("2D-S", planar("S", 1.1, 1.75, .02), (7, 5)),
             ("2D-P", planar("P", 1.6, 2.25, .01), (6, 9)), ("2D-L", layer2d(.05, 1.5, .01), (8, 8)))
    if "--quick" in sys.argv:
        cases = cases[3:]
    for label, flow, grid in cases:
        for name in LAWS:
            try:
                c = tangent_adjoint(flow, grid, name)
            except ArithmeticError as err:
                c = dict(failure=str(err))
            out["checks"][f"{label}/{name}"] = c
            print(label, name, c, file=sys.stderr, flush=True)
    out["ladder2d"] = {name: ladder(planar("S", 1.1, 1.75, .02), name, (8, 16, 32, 64)) for name in ("SH", "SH9", "coth")}
    print(json.dumps(out, indent=1))
