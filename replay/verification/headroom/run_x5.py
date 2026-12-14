"""X5 of PROTOCOL.md: wall-clock cost of one solve and of the rule pipeline, single process and thread.

Flows S(1.1, 1.75): planar at nu = 0.05 (2D, n = 16 ... 256), brick at nu = 0.06 (3D, n = 6 ... 24); SH law.
Procedures (one unit = one procedure, one mesh, one repetition, run in a fresh child process so that the peak
resident set size of the unit is its own; units run one at a time):
  a      Problem setup + Newton from the zero start with the uniform pair (0.6068641230167042, 1/128);
  b      setup + SH solve from zero + 22 cell diagnostics + rule evaluation + corrected solve from the SH solution;
  c      as b, corrected solve from the zero start;
  coth   auxiliary, repetition 0 only (not a protocol timing): one solve with the untuned coth law, so that the
         error-versus-time curves of analyze_x5.py have a coth point at nu = 0.06, where X1 has no 3D case.
Rule: 3D the frozen S53 ridge; 2D an affine rule with zero slopes and intercept log(0.6, 1/128) (the cost of an
affine rule does not depend on its coefficients). Times are time.perf_counter; errors and floors are evaluated on
repetition 0 after the timed section and the memory reading, and are never timed. The sympy construction of the
manufactured flow precedes the timed section (it is not part of a solver).
One JSON line per unit, flushed at once; finished keys are skipped on a rerun.

  python3 run_x5.py OUT.jsonl --set 2d|3d [--reps 5] [--max-n N] [--quick]
--quick: n = 16, 32 (2D) or n = 6 (3D), one repetition (smoke test; write to compute/x5/smoke/).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse, json, multiprocessing, resource, time      # noqa: E401,E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402
from pathlib import Path                                      # noqa: E402
import numpy as np                                            # noqa: E402

HERE = Path(__file__).resolve().parent
MESHES = {"2d": (16, 32, 64, 128, 256), "3d": (6, 8, 12, 16, 24)}
QUICK = {"2d": (16, 32), "3d": (6,)}
NU = {"2d": .05, "3d": .06}
PAIR = (0.6068641230167042, 1 / 128)
PROCS = ("a", "b", "c")


def key(s, n, rep, proc):
    return json.dumps([s, n, rep, proc])


def rule_model(s):
    if s == "3d":
        return json.loads((HERE.parent / "brick3d/results/model.json").read_text())
    return dict(mean=np.zeros(22), scale=np.ones(22), intercept=np.log([.6, 1 / 128]), coef=np.zeros((22, 2)))


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.


def unit(s, n, rep, proc):
    """Run one timed unit in this (fresh) process; returns the record."""
    from fem import Problem
    from flows import planar, brick
    from study import law, cell_features, predict_ridge
    d = 2 if s == "2d" else 3
    flow = planar("S", 1.1, 1.75, NU[s]) if d == 2 else brick("S", 1.1, 1.75, NU[s])
    eo = 6 if (d == 3 and n > 16) else 8
    model = rule_model(s)
    rec = dict(key=key(s, n, rep, proc), set=s, n=n, rep=rep, proc=proc, nu=NU[s], rss_start_mb=rss_mb())
    T, newton, sols = {}, {}, {}
    try:
        t0 = time.perf_counter()
        prob = Problem(flow, NU[s], (n,) * d, law=law("coth" if proc == "coth" else "SH", d), error_order=eo)
        T["setup"] = time.perf_counter() - t0
        ones = np.ones((prob.ne, 2))
        if proc in ("a", "coth"):
            info = {}
            t0 = time.perf_counter()
            sols[proc] = (prob.robust_solve(np.tile(PAIR, (prob.ne, 1)) if proc == "a" else ones, info=info),
                          None)
            T["solve"] = time.perf_counter() - t0
            newton["solve"] = info
        else:
            info = {}
            t0 = time.perf_counter()
            zsh = prob.robust_solve(ones, info=info)
            T["solve_SH"] = time.perf_counter() - t0
            newton["solve_SH"] = info
            t0 = time.perf_counter()
            X = cell_features(prob, zsh)
            T["diagnostics"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            m = predict_ridge(model, X)
            T["rule"] = time.perf_counter() - t0
            info = {}
            t0 = time.perf_counter()
            z = prob.robust_solve(m, zsh if proc == "b" else None, info=info)
            T["solve_corrected"] = time.perf_counter() - t0
            newton["solve_corrected"] = info
            sols = dict(SH=(zsh, ones), rule=(z, m))
            rec["rule_field"] = dict(gm=np.exp(np.log(m).mean(0)).tolist(), min=m.min(0).tolist(), max=m.max(0).tolist())
    except ArithmeticError as err:
        rec["failure"] = str(err)
    rec.update(times=T, newton=newton, rss_peak_mb=rss_mb(), cells=prob.ne, unknowns=prob.nfree)
    T["assembly_solve"] = sum(v for k, v in T.items() if k in ("setup", "solve", "solve_SH", "solve_corrected"))
    T["diagnostics_rule"] = T.get("diagnostics", 0.) + T.get("rule", 0.)
    T["total"] = T["assembly_solve"] + T["diagnostics_rule"]
    if rep == 0 and "failure" not in rec:
        rec["scores"] = {k: prob.scores(z) for k, (z, _) in sols.items()}
        if proc == "a":
            rec["floors"] = prob.floors()
            rec["peclet"] = prob.peclet()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", required=True, choices=["2d", "3d"])
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    reps = a.reps or (1 if a.quick else 5)
    meshes = [n for n in (QUICK if a.quick else MESHES)[a.set] if n <= a.max_n]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["key"] for l in a.out.read_text().splitlines() if l.strip()}
    todo = [(a.set, n, rep, p) for n in meshes for rep in range(reps) for p in PROCS + (("coth",) if rep == 0 else ())
            if key(a.set, n, rep, p) not in done]
    print(f"{len(todo)} units to run, {len(done)} done", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    with a.out.open("a") as fh:
        for u in todo:
            with ProcessPoolExecutor(1, mp_context=ctx) as pool:      # one fresh process per unit
                try:
                    rec = pool.submit(unit, *u).result()
                except Exception as err:                              # keep the failure on record
                    rec = dict(key=key(*u), set=u[0], n=u[1], rep=u[2], proc=u[3], error=repr(err))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(rec["key"], round(rec.get("times", {}).get("total", float("nan")), 3),
                  round(rec.get("rss_peak_mb", float("nan"))), flush=True)


if __name__ == "__main__":
    main()
