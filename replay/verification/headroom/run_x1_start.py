"""Post hoc start control of the regime map and of the two-constant factorial (designed after the confirmatory
records had been seen; PROTOCOL.md, "Post hoc controls").

The registered solve of every arm starts Newton's method from the zero start (boundary values, zero interior), then
from the nodal interpolant of the exact solution, then by continuation in the multipliers (fem.Problem.robust_solve).
At small viscosity on the wall-layer flows the discrete nonlinear problem has more than one solution: from the zero
start some arms converge to a solution far from the exact one, while others fail there and reach the solution next
to the interpolant through the second start. The registered records can therefore hold two solution branches within
one case.

This program computes the cases again with the unchanged case programs (run_x1.run, run_x1_nd.run,
run_factorial.run) and the order of the first two starts reversed: nodal interpolant first, then the zero start,
then continuation. Solves that are given a start (the warm starts inside a calibration) are unchanged. Nothing else
differs; per-case pairs are calibrated again in the same way.

  python3 run_x1_start.py OUT.jsonl --set 2d|stretched|3d|factorial2d|factorial3d [--workers N]
                                    [--min-n N] [--max-n N]

One JSON line per case in the format of the registered records, with "control": "interpolant start first" and, in
every arm, the start that converged ("interpolant", "zero", "continuation4", "continuation16"; "given" inside
calibrations). Existing keys are skipped, so a run can be resumed. As in the registered runs, the two-dimensional
level n = 128 at viscosity 0.05 and below and the three-dimensional level n = 24 use the nested-dissection
factorisation of run_x1_nd.py.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse, json, multiprocessing, time                     # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                         # noqa: E402
import numpy as np                                               # noqa: E402

import fem                                                        # noqa: E402
import run_x1                                                     # noqa: E402
import run_x1_nd                                                  # noqa: E402
import run_factorial                                              # noqa: E402
from fem import Problem                                           # noqa: E402
from run_x1 import cases, key                                     # noqa: E402
from run_x1_nd import NDProblem                                   # noqa: E402


class _InterpolantFirst:
    """robust_solve with the first two starts in reversed order when no start is given."""

    def robust_solve(self, m, start=None, info=None):
        if start is None:
            try:
                z = self.solve(m, self.interpolant(), info=info)
                if info is not None:
                    info["start"] = "interpolant"
                return z
            except ArithmeticError:
                pass
        z = super().robust_solve(m, start, info=info)          # zero (or given) start, interpolant, continuation
        if start is None and info is not None and info.get("start") == "given":
            info["start"] = "zero"
        return z


class IProblem(_InterpolantFirst, Problem):
    pass


class INDProblem(_InterpolantFirst, NDProblem):
    pass


def nested(c):
    g = c["grid"]
    if len(g) == 2:
        return len(set(g)) == 1 and max(g) >= 128 and c["nu"] <= 0.05 + 1e-12
    return max(g) >= 24


def work(job):
    which, c = job
    nd = nested(c) and not which.startswith("factorial")
    saved = fem.Problem
    fem.Problem = INDProblem if nd else IProblem
    try:
        if which.startswith("factorial"):
            rec = run_factorial.run(c)
        elif len(c["grid"]) == 3 and max(c["grid"]) >= 24:
            rec = run_x1_nd.run(c, cls=INDProblem)
        else:
            rec = run_x1.run(c)
    finally:
        fem.Problem = saved
    rec["control"] = "interpolant start first"
    rec["factorisation"] = "nested dissection" if nd else "default"
    return rec


def roster(which):
    if which == "factorial2d":
        return [c for c in cases("2d") if max(c["grid"]) <= run_factorial.LIMIT["2d"]]
    if which == "factorial3d":
        return [c for c in cases("3d") if max(c["grid"]) <= run_factorial.LIMIT["3d"]]
    return cases(which)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", required=True, choices=["2d", "stretched", "3d", "factorial2d", "factorial3d"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-n", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {json.loads(l)["key"] for l in a.out.read_text().splitlines() if l.strip()}
    todo = [c for c in roster(a.set) if key(c) not in done and a.min_n <= max(c["grid"]) <= a.max_n]
    todo.sort(key=lambda c: -np.prod(c["grid"]))                 # largest cases first
    print(f"{len(todo)} cases to run, {len(done)} done", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool, \
            a.out.open("a") as fh:
        futs = {pool.submit(work, (a.set, c)): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rec = f.result()
            except Exception as err:                             # keep the failure on record
                c = futs[f]
                rec = dict(key=key(c), flow=c["flow"], nu=c["nu"], grid=list(c["grid"]), error=repr(err),
                           control="interpolant start first")
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(i + 1, len(todo), rec["key"], round(rec.get("seconds", 0), 1), flush=True)
