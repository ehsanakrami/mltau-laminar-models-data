"""Checks of the corrections made after the independent verification (deviation D2 of PROTOCOL.md):
diagnostics in two and three dimensions, one-sided clip derivative, serial/pooled equality, failure-safe
optimisers, release of cached arrays. Run: python3 tests_d2.py"""
import gc, json, pathlib, sys, weakref
import numpy as np
import rules, study
from fem import Problem
from flows import brick, planar, layer2d

here = pathlib.Path(__file__).resolve().parent
out = {}

# 1. diagnostics: three dimensions equal the S53 implementation; two dimensions use h = (hx hy)^(1/2)
sys.path.insert(0, str(here.parent / "brick3d"))
from solver import System  # noqa: E402
flow, grid = ("S", 1.1, 1.75, .06), (5, 4, 6)
S = System(flow, grid); z0, _ = S.solve(np.ones((S.ne, 2)))
P3 = Problem(brick(*flow), .06, grid); z1 = P3.solve(np.ones((P3.ne, 2)))
out["features_3d_max_difference"] = float(abs(S.design(z0) - study.cell_features(P3, z1)).max())
p = Problem(planar("S", 1.1, 1.75, .05), .05, (16, 16)); z = p.solve(np.ones((p.ne, 2)))
X = study.cell_features(p, z)
u = z[p.loc].reshape(p.ne, 3, 4)[:, :2].mean(2)
out["features_2d_column0_vs_h_u_over_nu"] = float(abs(np.sinh(X[:, 0]) - np.linalg.norm(u, axis=1) * (1 / 16) / .05).max())
out["features_2d_aspect_column"] = [float(np.sinh(X[:, 15]).min()), float(np.sinh(X[:, 15]).max())]

# 2. one-sided clip derivative at a start that lies on a bound
def builder(n):
    def b():
        q = Problem(planar("P", 1.6, 2.25, .05), .05, (n, n)); zq = q.solve(np.ones((q.ne, 2)))
        return q, study.cell_features(q, zq)
    return b
raw = {n: builder(n)() for n in (10, 14)}
stats = rules.standardise([raw[n][1] for n in raw])
lin = lambda n: (lambda: (raw[n][0], rules.design(raw[n][1], stats)))
th0 = np.zeros((23, 2)); th0[0] = [np.log(.5), study.BOUNDS[0]]          # continuity exactly on its lower bound
tr = rules.Trainer({n: lin(n) for n in (10, 14)})
F0, G0 = tr(th0)
rng = np.random.default_rng(3)
d = np.zeros_like(th0); d[:, 1] = rng.standard_normal(23)
e = 1.e-6
fd = (tr(th0 + e * d, grad=False) - F0) / e                              # one-sided: the rule is not differentiable here
# directional derivative of the clipped rule along d: only cells moving inward respond
lo = study.BOUNDS[0]
pred = 0.
for n in (10, 14):
    A = tr.A[n]; step = A @ d[:, 1]
    q = raw[n][0]; m = np.exp(np.clip(A @ th0, *study.BOUNDS)); zq = q.robust_solve(m)
    g = sum(study.WEIGHTS[k] * v for k, v in q.gradients(zq, m).items())[:, 1]
    pred += (g * np.where(step > 0, step, 0.)).sum() / 2
out["bound_start"] = dict(gradient_norm_continuity=float(np.linalg.norm(G0[:, 1])), one_sided_fd=float(fd), predicted=float(pred),
                          relative_error=float(abs(fd - pred) / abs(pred)))
theta, info = tr.fit(th0, maxiter=15)
out["bound_start"]["fit"] = dict(info, moved_continuity=float(abs(theta[:, 1] - th0[:, 1]).max()), F0=float(F0))
tr.close()

# 3. serial and pooled trainers give the same numbers
vals = []
for workers in (1, 2):
    t = rules.Trainer({n: lin(n) for n in (10, 14)}, workers=workers)
    th = np.zeros((23, 2)); th[0] = np.log([.5, .05]); th[1:] = .02 * np.random.default_rng(0).standard_normal((22, 2))
    seq = []
    for k in range(3):
        F, G = t(th - .05 * k * 1.e-1 * np.ones_like(th)); seq.append((F, float(np.abs(G).sum())))
    vals.append(seq); t.close()
out["serial_pooled_max_difference"] = float(np.abs(np.array(vals[0]) - np.array(vals[1])).max())

# 4. failure-safe oracle and calibration on a case where trial points fail
hard = Problem(layer2d(.04, 1.5, .01), .01, (6, 6))
try:
    info = []
    pair, F = study.calibrate([hard], info=info)
    m, zz, rec = study.oracle(hard, pair, maxiter=20)
    out["hard_case"] = dict(pair=pair.tolist(), F=F, starts=info, oracle_F=rec.get("F"), oracle_failed_trials=rec.get("failed_trials"),
                            message=rec.get("message"))
except ArithmeticError as err:
    out["hard_case"] = dict(failure=str(err))

# 5. problems are released
refs = []
for k in range(3):
    q = Problem(planar("S", 1.1, 1.75, .05), .05, (48, 48)); q.floors(); refs.append(weakref.ref(q)); del q
gc.collect()
out["problems_alive_after_delete"] = sum(r() is not None for r in refs)
print(json.dumps(out, indent=1, default=float))
