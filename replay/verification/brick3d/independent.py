#!/usr/bin/env python3
"""Independent saved-state verification for the steady Q1 brick experiments.

Run python independent.py [brick3d_directory] with NumPy and SymPy.
No solver module is imported. The checker uses symbolic differentiation,
direct tensor contraction, a weighted least-squares refit and explicit
permutations. It verifies the complete saved roster including the final
teacher fields. Intermediate descent and optimization iterates have no
saved state vectors. The validation optimizer is checked from its traces.
The original training predictors are represented by their saved features.
"""

import argparse
import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp


KEYS = ("u", "p", "d", "H1", "F")
LOW, HIGH = 1 / 128, 4.
SHAPES = ((5, 5, 5), (8, 4, 4), (4, 4, 8))
TRAIN = [(("S", m, k, nu), shape) for (m, k), nu, shape in product(
    [(.75, 1.), (1.25, 2.), (1.75, 1.5)], [.04, .08], [(4, 4, 4), (6, 4, 4)])]
VAL = [(("S", m, k, nu), shape) for (m, k, nu), shape in product(
    [(1., 1.5, .05), (1.5, 1.25, .07)], [(5, 5, 4), (4, 6, 4)])]
TEST = [((family, m, k, nu), shape) for family, (m, k, nu), shape in product(
    "SP", [(1.1, 1.75, .06), (1.6, 2.25, .035)], SHAPES)]
CENTER = [((family, m, k, nu), shape) for family, (m, k, nu), shape in product(
    "SP", [(.9, 1.375, .045), (1.4, 2.125, .055)], SHAPES)]
PAIRS = list(product([LOW, 1 / 64, 1 / 16, 1 / 4, 1., HIGH], repeat=2))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def case(row):
    return tuple(map(tuple, row["case"]))


def maxabs(x):
    return float(np.max(np.abs(x)))


@lru_cache(None)
def symbolic(family):
    """Derive velocity, pressure, gradients and forcing from the potential."""
    x, y, z, m, k, nu = sp.symbols("x y z m k nu", real=True)
    pi, q = sp.pi, sp.Rational
    axes = (x, y, z)
    w = sp.prod(sp.sin(pi*t)**2 if family == "S" else 16*t*t*(1-t)**2 for t in axes)
    a = [c*w*sp.sin(m*pi*t)/pi for c, t in zip((1, q(7, 10), q(2, 5)), (y, z, x))]
    u = sp.Matrix([a[2].diff(y) - a[1].diff(z),
                   a[0].diff(z) - a[2].diff(x),
                   a[1].diff(x) - a[0].diff(y)])
    if family == "S":
        p = sp.cos(k*pi*x)*sp.sin((k+q(1, 4))*pi*y)*sp.cos((k+q(1, 2))*pi*z)
    else:
        p = sp.sin(k*pi*x)*sp.cos((k+q(1, 4))*pi*y)*sp.sin((k+q(1, 2))*pi*z)
    g = u.jacobian(axes)
    lap = sp.Matrix([sum(v.diff(t, 2) for t in axes) for v in u])
    force = g*u - nu*lap + sp.Matrix([p.diff(t) for t in axes])
    return sp.lambdify([x, y, z, m, k, nu], [*u, p, *g, *force], "numpy", cse=True)


@lru_cache(maxsize=3)
def quadrature(grid, flow, order):
    """Unit-volume Cartesian domain. N and D have a separate nodal axis."""
    points, weights = np.polynomial.legendre.leggauss(order)
    points, weights = (points+1)/2, weights/2
    g = np.array(grid)
    w = np.einsum("a,b,c->abc", weights, weights, weights).ravel()/g.prod()
    corner = np.indices([2]*3).reshape(3, -1).T
    cell = np.indices(grid).reshape(3, -1).T
    rule = np.stack(np.meshgrid(points, points, points, indexing="ij"), axis=-1).reshape(-1, 3)
    ids = (cell[:, None]+corner) @ np.array([(g[1]+1)*(g[2]+1), g[2]+1, 1])
    phi = np.where(corner[:, None] == 1, rule, 1-rule)
    N = np.prod(phi, axis=-1)
    D = np.stack([phi[:, :, (i+1) % 3]*phi[:, :, (i+2) % 3]*(2*corner[:, i, None]-1)*g[i]
                  for i in range(3)])
    xyz = (cell[:, None]+rule)/g
    truth = np.stack(symbolic(flow[0])(*np.moveaxis(xyz, -1, 0), *flow[1:]))
    return w, N, D, ids, truth, xyz


def sample(z, order, grid, flow):
    w, N, D, cells, truth, xyz = quadrature(grid, flow, order)
    coefficients = z.reshape(4, -1)[:, cells]
    field = coefficients @ N
    grad = np.einsum("iek,jkq->ijeq", coefficients, D, optimize=True)
    return w, N, D, cells, truth, xyz, field, grad


def metrics(z, order, grid, flow):
    w, _, _, _, truth, _, field, grad = sample(z, order, grid, flow)
    err = field - truth[:4]
    err[3] -= (err[3] @ w).sum()
    graderr = grad[:3] - truth[4:13].reshape(grad[:3].shape)
    div = grad[0, 0]+grad[1, 1]+grad[2, 2]
    u, p, d, h1 = np.sqrt([np.sum((v*v) @ w) for v in (err[:3], err[3], div, graderr)])
    return np.array([u, p, d, h1, np.log(u*p*d**.2)])


def residual(z, mu, order, grid, flow, directional):
    """Integrate the free steady equations directly, without forming a matrix."""
    w, N, D, cells, truth, _, field, grad = sample(z, order, grid, flow)
    v, p, J, gradp, nu = field[:3], field[3], grad[:3], grad[3], flow[-1]
    g = np.array(grid)
    metric = g**2 if directional else np.full(3, g.prod()**(2/3))
    adv = np.einsum("i,ieq,ieq->eq", metric, v, v)
    tau = (16*nu**2*np.mean(metric*metric)+4*adv)**(-.5)
    M = mu[:, 0, None]*tau
    C = mu[:, 1, None]/(tau*metric.mean())
    div = J[0, 0]+J[1, 1]+J[2, 2]
    conv_minus_force = np.einsum("ijeq,jeq->ieq", J, v) - truth[-3:]
    strong = conv_minus_force + gradp
    momentum = (conv_minus_force*w) @ N.T
    for i in range(3):
        flux = nu*(J[:, i]+J[i]) + v*M*strong[i]
        flux[i] += C*div - p
        momentum[i] += sum((flux[j]*w) @ D[j].T for j in range(3))
    pressure = (div*w) @ N.T + sum((M*strong[i]*w) @ D[i].T for i in range(3))

    def scatter(a):
        return np.bincount(cells.ravel(), weights=a.ravel(), minlength=len(z)//4)

    A = np.array([scatter(row) for row in momentum]).reshape((3,)+tuple(g+1))
    return max(maxabs(A[:, 1:-1, 1:-1, 1:-1]), maxabs(scatter(pressure)[1:]))


def features(z, grid, flow):
    """Reconstruct the 22 dimensionless predictor diagnostics."""
    _, _, _, _, truth, xyz, field, grad = sample(z, 1, grid, flow)
    nu = flow[-1]
    hx = 1/np.array(grid)
    h = np.cbrt(hx.prod())
    ell = hx/h
    v = field[:3, :, 0].T*h/nu
    B = grad[:3, :, :, 0].transpose(2, 0, 1)*h**2/nu
    b = grad[3, :, :, 0].T*h**3/nu**2
    f = truth[-3:, :, 0].T*h**3/nu**2
    s = (.5-np.abs(xyz[:, 0]-.5))/hx
    bv = np.einsum("ijk,ik->ij", B, v)
    r = bv + b - f
    tr = B.trace(axis1=1, axis2=2)

    def norm(a):
        return np.sqrt((a*a).reshape(len(a), -1).sum(1))

    return np.arcsinh(np.array([
        norm(v), norm(B), norm(B+B.transpose(0, 2, 1))/2, norm(B-B.transpose(0, 2, 1))/2,
        tr, abs(tr), norm(b), norm(f), norm(r), norm(bv), (v*b).sum(1), (v*r).sum(1),
        (b*r).sum(1), norm(v/ell)**2, norm(v*ell)**2, np.full(len(v), max(ell)/min(ell)),
        s.min(1), np.exp(-s).sum(1), (s*ell).min(1), norm(B)/(1+norm(v)),
        norm(r)/(1+norm(b)+norm(f)), abs(tr)/(1+norm(B))]).T)


def fit(X, y, w, model):
    """Use an augmented least-squares system for the weighted ridge."""
    X, y, w = map(np.array, (X, y, w))
    require(X.shape == (960, 22) and y.shape == (960, 2), "Training dimensions")
    mean = np.average(X, axis=0, weights=w)
    scale = np.maximum(1.e-8, np.sqrt(np.average((X-mean)**2, axis=0, weights=w)))
    A = np.c_[(X-mean)/scale, np.ones(len(X))]
    penalty = np.diag([.1]*X.shape[1]+[0])
    beta = np.linalg.lstsq(np.vstack([A*np.sqrt(w[:, None]), penalty]),
                           np.vstack([y*np.sqrt(w[:, None]), np.zeros((23, 2))]), rcond=None)[0]
    diff = max(maxabs(mean-model["mean"]), maxabs(scale-model["scale"]),
               maxabs(beta-np.vstack([model["coef"], model["intercept"]])))
    require(diff < 1.e-10 and model["train_cells"] == len(X), "Ridge refit mismatch")
    return mean, scale, beta, diff


class Audit:
    def __init__(self):
        self.groups = {}

    def check(self, label, item, z, mu, row, directional=False, orders=(4, 8),
              tolerance=1.e-11, expected=None):
        flow, grid = item
        g = np.array(grid)
        require(z.shape == (4*(g+1).prod(),) and mu.shape == (g.prod(), 2), label+" shape")
        require(np.isfinite(z).all() and np.isfinite(mu).all(), label+" nonfinite")
        require(mu.min() >= LOW-1.e-14 and mu.max() <= HIGH+1.e-14, label+" bounds")
        nodes = np.indices(g+1)
        wall = np.any((nodes == 0) | (nodes == g[:, None, None, None]), axis=0).ravel()
        v = z.reshape(4, -1)
        require(maxabs(v[:3, wall]) == 0 and v[3, 0] == 0, label+" wall or gauge")
        field_diff = 0. if expected is None else maxabs(mu-expected)
        require(field_diff < 1.e-10, label+" applied coefficient mismatch")
        defect = residual(z, mu, orders[0], grid, flow, directional)
        require(0 <= row["residual"] < tolerance and defect < tolerance, label+" residual")
        score = metrics(z, orders[1], grid, flow)
        score_diff = maxabs(score - np.array([row[k] for k in KEYS]))
        require(score_diff < 1.e-11, label+" score mismatch")
        if "reintegrated" in row:
            other = metrics(z, 10, grid, flow)
            diff = maxabs(other - np.array([row["reintegrated"][k] for k in KEYS]))
            require(diff < 1.e-11, label+" repeat integration")
            score_diff = max(score_diff, diff)
        rec = self.groups.setdefault(label, dict(states=0, max_score_difference=0.,
                                                 max_residual=0., max_field_difference=0.))
        rec["states"] += 1
        rec["max_score_difference"] = max(rec["max_score_difference"], score_diff)
        rec["max_residual"] = max(rec["max_residual"], defect)
        rec["max_field_difference"] = max(rec["max_field_difference"], field_diff)
        return float(score[-1])


def train_and_validate(root, audit):
    data = root/"results"
    model = read(data/"model.json")
    X, y, w = [], [], []
    training = read(data/"training.json")
    require([case(r) for r in training] == TRAIN, "Training roster")
    with np.load(data/"teachers.npz", allow_pickle=False) as saved:
        require(len(saved.files) == 3*len(TRAIN), "Training archive size")
        for i, row in enumerate(training):
            xx, yy, z = [saved[f"{i}_{k}"] for k in ("X", "y", "z")]
            accepted = [a for a in row["history"] if a["accepted"]]
            require(accepted and np.all(np.diff([a["F"] for a in accepted]) < 0),
                    "Teacher descent")
            audit.check("teacher", TRAIN[i], z, np.exp(yy), accepted[-1])
            X.extend(xx)
            y.extend(yy)
            w.extend([1/(len(TRAIN)*len(xx))]*len(xx))
    mean, scale, beta, diff = fit(X, y, w, model)
    validation = read(data/"validation.json")
    design = list(product(VAL, PAIRS))
    require([(case(t), tuple(t["pair"])) for t in validation] == design, "Validation roster")
    scores = {p: [] for p in PAIRS}
    with np.load(data/"validation.npz", allow_pickle=False) as saved:
        require(len(saved.files) == len(design), "Validation archive size")
        for i, row in enumerate(validation):
            item, pair = design[i]
            mu = np.tile(pair, (np.prod(item[1]), 1))
            objective = audit.check("validation", item, saved[str(i)], mu, row)
            scores[pair].append(objective)
    best = min((np.mean(vals), p) for p, vals in scores.items())[1]
    require(tuple(model["selected"]) == best, "Validation pair selection")
    optimization = read(root/"followup"/"optimization.json")
    traces = optimization["traces"]
    require(len(traces) == 2, "Optimization trace count")
    for run, start in zip(traces, [best, np.exp(beta[-1])]):
        history = run["trace"]
        require(run["success"] and maxabs(np.array(history[0]["pair"])-start) < 1.e-10,
                "Optimization start or status")
        for step in history:
            q = step["scores"]
            require(len(q) == 4 and max(s["residual"] for s in q) < 1.e-11, "Optimization roster")
            F = np.mean([np.log(s["u"]*s["p"]*s["d"]**.2) for s in q])
            require(abs(F-step["mean"]) < 1.e-12, "Optimization objective")
        last = history[-1]
        require(last["pair"] == run["pair"] and last["mean"] == run["mean"], "Trace endpoint")
        x = np.log(last["pair"])
        projected = x - np.clip(x-last["gradient"], np.log(LOW), np.log(HIGH))
        require(maxabs(projected) <= 1.e-7, "Projected derivative")
    opt = min((t["mean"], t["pair"]) for t in traces)[1]
    require(opt == optimization["selected"] and abs(opt[1]-LOW) < 1.e-15, "Continuous pair")
    return mean, scale, beta, diff, np.array(best), np.array(opt)


def roster(stage, mode):
    if mode == "ladder":
        return [(n, (VAL[0][0], (n, n, n))) for n in (4, 6, 8)]
    cases = CENTER if stage == "centered" else TEST
    ids = (0, 11) if mode in ("tight", "refined") else range(12)
    factor = 2 if mode == "fine" else 1
    return [(i, (cases[i][0], tuple(factor*j for j in cases[i][1]))) for i in ids]


def verify(root):
    audit = Audit()
    mean, scale, beta, diff, best, opt = train_and_validate(root, audit)
    original = read(root/"results"/"results.json")
    max_log_error = 0.
    factors = []
    for stage, modes in [("results", ["test", "tight", "refined", "ladder"]),
                         ("followup", ["extra", "gauss", "fine"]),
                         ("centered", ["base", "gauss", "fine"])]:
        centered = stage == "centered"
        primary = stage == "results"
        for mode in modes:
            if primary:
                rows = [r for r in original if r["mode"] == mode]
                path = root/stage/"states.npz"
            else:
                rows = read(root/stage/(mode+".json"))
                path = root/stage/(mode+".npz")
            label = stage+"/"+mode
            require([(r["index"], case(r)) for r in rows] == roster(stage, mode),
                    label+" roster")
            orders = {"gauss": (6, 10), "refined": (5, 10)}.get(mode, (4, 8))
            tol = 1.e-13 if mode in ("gauss", "refined", "tight") else 1.e-11
            with np.load(path, allow_pickle=False) as saved:
                present = [k for k in saved.files if not primary or k.startswith(mode)]
                require(len(present) == 2*sum(len(r["arms"]) for r in rows), label+" archive size")
                for row in rows:
                    i = row["index"]
                    flow, grid = case(row)
                    key = (mode if primary else "")+str(i)+"_"
                    expected = {"optimized": opt}
                    if mode != "extra":
                        X = features(saved[key+"SH_z"], grid, flow)
                        design = np.c_[(X-mean)/scale, np.ones(len(X))]
                        m = np.exp(np.clip(design @ beta, np.log(LOW), np.log(HIGH)))
                        expected.update(SH=1., learned=m)
                        if centered:
                            c = opt[0]
                            d = np.log(m[:, 0])
                            d -= d.mean()
                            b = min(1., np.log(HIGH/c)/d.max() if d.max() > 0 else 1.,
                                    np.log(LOW/c)/d.min() if d.min() < 0 else 1.)
                            field = np.column_stack([c*np.exp(b*d), np.full(len(m), LOW)])
                            rng = np.random.Generator(np.random.PCG64(98300+i))
                            expected.update(optimized=np.array([c, LOW]), centered=field,
                                            permuted=rng.permutation(field, axis=0))
                            applied = saved[key+"centered_m"]
                            require(np.array_equal(applied[:, 1], np.full(len(m), LOW)),
                                    label+" fixed continuity coefficient")
                            require(abs(b-row["b"]) < 1.e-10, label+" centering factor")
                            perm = saved[key+"permuted_m"]
                            require(np.array_equal(np.sort(perm, axis=0), np.sort(applied, axis=0)),
                                    label+" coefficient distribution")
                            err = abs(np.log(applied[:, 0]).mean()-np.log(c))
                            require(err < 1.e-13, label+" mean log coefficient")
                            max_log_error = max(max_log_error, float(err))
                            factors.append(float(b))
                        elif mode == "ladder":
                            del expected["optimized"]
                        else:
                            rng = np.random.Generator(np.random.PCG64(91200+i))
                            expected.update(directional=1., grid=best, constant=np.exp(beta[-1]),
                                            uniform=np.exp(np.log(m).mean(0)),
                                            permuted=rng.permutation(m, axis=0))
                            if primary:
                                del expected["optimized"]
                    require(row["mode"] == mode and set(row["arms"]) == set(expected), label+" arms")
                    for arm, rec in row["arms"].items():
                        prefix = key+arm
                        audit.check(label, (flow, grid), saved[prefix+"_z"], saved[prefix+"_m"],
                                    rec, arm == "directional", orders, tol, expected[arm])
    total = sum(v["states"] for v in audit.groups.values())
    require(total == 658, "Expected 658 saved solutions")
    return dict(passed=True, states=total, max_refit_difference=diff, grid_pair=best.tolist(),
                local_pair=opt.tolist(), max_centered_log_error=max_log_error,
                centering_factor_range=[min(factors), max(factors)], groups=audit.groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(verify(parser.parse_args().directory), indent=2, allow_nan=False))
