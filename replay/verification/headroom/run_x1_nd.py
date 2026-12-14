"""Regime map, three dimensions, finest level n = 24 of X1, with the Newton systems factorised in nested-dissection
order.

The discrete problem, the Newton iteration, its tolerance and its fallbacks are those of fem.Problem; only the
ordering and pivoting of the sparse factorisation differ (run_x7.newton with ordering="nd": node-major
nested-dissection order, threshold partial pivoting, full pivoting if the linear residual is large). The default
factorisation needs several times the memory and time at this size. `--check N` compares the two factorisations
on the level n = N (default 12) for one flow and prints the largest relative difference of the scores.
  python3 run_x1_nd.py OUT.jsonl [--workers 2] [--n 24]                 three dimensions, level n
  python3 run_x1_nd.py OUT.jsonl --set 2d [--n 128] [--workers 2]      two dimensions, level n (all arms of the
                                                                       regime map, per-case pairs included)
  python3 run_x1_nd.py OUT.jsonl --set 2d --n 128 --nu 0.2 0.1 --factor default
                                                                       the registered runner run_x1.run on a part
                                                                       of a level (default factorisation)
  python3 run_x1_nd.py --check 8          compare the two factorisations in three dimensions at n = 8
  python3 run_x1_nd.py --check2d 32       the same in two dimensions, calibrated pairs included
One JSON line per case with the arms of the three-dimensional regime map at that level (the four untuned laws, the
uniform pair fitted on the validation flows of the earlier study, and the earlier ridge); existing keys are skipped.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse, json, multiprocessing, sys, time               # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                         # noqa: E402
import numpy as np                                               # noqa: E402

from scipy.sparse.linalg import splu                              # noqa: E402

import fem                                                        # noqa: E402
import run_x1                                                     # noqa: E402
from fem import Problem                                           # noqa: E402
from run_x1 import cases, make_flow, key, S53_PAIR                # noqa: E402
from run_x7 import newton, nd_permutation, ND_PIVOT               # noqa: E402


class NDProblem(Problem):
    """fem.Problem whose Newton systems are factorised in nested-dissection order."""

    def solve(self, m, start=None, maxit=40, info=None):
        z0 = self.z0.copy() if start is None else start.copy()
        hist = []
        z = newton(self, m, z0, maxit=maxit, hist=hist, ordering="nd")
        if info is not None:
            info.update(iterations=hist[-1]["it"], residual=hist[-1]["residual"],
                        lu_nnz=max((h.get("lu_nnz", 0) for h in hist), default=0))
        return z

    def gradients(self, z, m, keys=("u", "p", "d")):
        """As fem.Problem.gradients, with the adjoint systems solved by the nested-dissection factorisation."""
        _, J, M, C = self.assemble(z, m)
        perm = nd_permutation(self)
        Jp = J[perm][:, perm].tocsc()
        del J
        b = self.score_gradients(z)
        out = {}
        for thresh in ND_PIVOT:
            lu = splu(Jp, permc_spec="NATURAL", diag_pivot_thresh=thresh)
            sols = {k: lu.solve(b[k][perm], trans="T") for k in keys}
            lres = max(float(abs(Jp.T @ sols[k] - b[k][perm]).max() / max(abs(b[k]).max(), 1e-300)) for k in keys)
            if lres < 1e-8 or thresh == ND_PIVOT[-1]:
                break
            del lu
        for k in keys:
            x = np.empty(self.nfree)
            x[perm] = sols[k]
            lam = np.zeros_like(z)
            lam[self.free] = x
            ll = lam[self.loc]
            out[k] = -np.column_stack([(ll * M).sum(1), (ll * C).sum(1)])
        return out


def run2d(c):
    """One two-dimensional regime-map case with every arm of run_x1.run, all solves and adjoints through NDProblem."""
    saved = fem.Problem
    fem.Problem = NDProblem
    try:
        rec = run_x1.run(c)
    finally:
        fem.Problem = saved
    rec["factorisation"] = "nested dissection"
    return rec


def check2d(n):
    c = dict(flow=("planar", "S", 1.1, 1.75), nu=0.05, grid=(n, n))
    a, b = run_x1.run(c), run2d(c)
    worst, wpair = 0., 0.
    for arm in a["arms"]:
        for q in ("u", "p", "d", "H1"):
            x, y = a["arms"][arm][q], b["arms"][arm][q]
            d = abs(x - y) / abs(x)
            if "pair" in a["arms"][arm]:
                wpair = max(wpair, d)
            else:
                worst = max(worst, d)
    pairs = {arm: (a["arms"][arm]["pair"], b["arms"][arm]["pair"]) for arm in a["arms"] if "pair" in a["arms"][arm]}
    print(f"n = {n} (2D): largest relative difference of the scores, untuned arms {worst:.2e}, calibrated arms {wpair:.2e}; "
          f"pairs {pairs}; seconds default {a['seconds']:.1f}, nested dissection {b['seconds']:.1f}")
    return worst, wpair


def run(c, cls=NDProblem):
    from study import law, evaluate, cell_features, predict_ridge
    t0 = time.time()
    nu, grid = c["nu"], tuple(c["grid"])
    flow = make_flow(c["flow"], nu)
    eo = 6 if max(grid) > 16 else 8
    rec = dict(key=key(c), flow=c["flow"], nu=nu, grid=list(grid), arms={}, factorisation="nested dissection")
    zsh = None
    for label in ("SH", "ST", "metric", "coth"):
        prob = cls(flow, nu, grid, law=law(label, 3), error_order=eo)
        if "floors" not in rec:
            rec["floors"], rec["peclet"] = prob.floors(), prob.peclet()
            rec["cells"], rec["unknowns"] = prob.ne, prob.nfree
        t = time.time()
        z, r = evaluate(prob, np.ones((prob.ne, 2)))
        r["seconds"] = time.time() - t
        rec["arms"][label] = r
        if label == "SH":
            zsh = z
        del prob
    prob = cls(flow, nu, grid, error_order=eo)
    t = time.time()
    z, r = evaluate(prob, np.tile(S53_PAIR, (prob.ne, 1)))
    r["seconds"] = time.time() - t
    rec["arms"]["pair_S53"] = r
    if zsh is not None:
        model = json.loads((Path(__file__).resolve().parent.parent / "brick3d/results/model.json").read_text())
        m = predict_ridge(model, cell_features(prob, zsh))
        t = time.time()
        z, r = evaluate(prob, m)
        r.update(seconds=time.time() - t, gm=np.exp(np.log(m).mean(0)).tolist(), min=m.min(0).tolist(),
                 max=m.max(0).tolist())
        rec["arms"]["ridge_S53"] = r
    else:
        rec["arms"]["ridge_S53"] = dict(failure="missing SH predictor")
    rec["seconds"] = time.time() - t0
    return rec


def check(n):
    c = dict(flow=("brick", "S", 1.1, 1.75), nu=0.04, grid=(n, n, n))
    a, b = run(c, Problem), run(c, NDProblem)
    worst = 0.
    for arm in a["arms"]:
        for q in ("u", "p", "d", "H1"):
            x, y = a["arms"][arm][q], b["arms"][arm][q]
            worst = max(worst, abs(x - y) / abs(x))
    print(f"n = {n}: largest relative difference of the scores between the two factorisations: {worst:.2e}; "
          f"seconds default {a['seconds']:.1f}, nested dissection {b['seconds']:.1f}")
    return worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--set", choices=["2d", "3d"], default="3d")
    ap.add_argument("--nu", type=float, nargs="*", default=None, help="restrict the level to these viscosities")
    ap.add_argument("--factor", choices=["nd", "default"], default="nd",
                    help="two dimensions only: 'default' runs run_x1.run unchanged on the selected cases (the "
                         "nested-dissection order is slower where the pressure diagonal is weak and pivoting sets in)")
    ap.add_argument("--check", type=int, default=None)
    ap.add_argument("--check2d", type=int, default=None)
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check(a.check) < 1e-8 else 1)
    if a.check2d:
        w, wp = check2d(a.check2d)
        sys.exit(0 if (w < 1e-8 and wp < 1e-5) else 1)
    level = a.n or (24 if a.set == "3d" else 128)
    worker = run if a.set == "3d" else (run2d if a.factor == "nd" else run_x1.run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {json.loads(l)["key"] for l in a.out.read_text().splitlines() if l.strip()}
    todo = [c for c in cases(a.set) if max(c["grid"]) == level and key(c) not in done
            and (a.nu is None or any(abs(c["nu"] - v) < 1e-12 for v in a.nu))]
    todo.sort(key=lambda c: -c["nu"])
    print(f"{len(todo)} cases to run, {len(done)} done", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool, \
            a.out.open("a") as fh:
        futs = {pool.submit(worker, c): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rec = f.result()
            except Exception as err:
                c = futs[f]
                rec = dict(key=key(c), flow=c["flow"], nu=c["nu"], grid=list(c["grid"]), error=repr(err))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(i + 1, len(todo), rec["key"], round(rec.get("seconds", 0), 1), flush=True)
