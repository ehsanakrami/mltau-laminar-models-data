"""Post hoc two-constant factorial on the regime-map roster. NOT part of the pre-specified study: written after the
regime-map records had shown that the per-case pair on SH has its momentum multiplier near 1/3 and its continuity
multiplier on the lower bound, to separate what each of the two constants contributes.

Arms (uniform multipliers on the SH law): (c_M, c_C) = (1, 1) [the default], (1/3, 1), (1, 1/128), (1/3, 1/128).
(1/3, 1) changes the momentum (SUPG/PSPG) constant only: wall coefficient 1/12 instead of 1/4 at zero speed.
(1, 1/128) removes the grad-div term to the lower bound of the multiplier box only.
Roster: the two-dimensional regime-map cases with n <= 64 and the three-dimensional ones with n <= 12 (the cases
on which the per-case pair exists).
  python3 run_factorial.py OUT.jsonl --set 2d|3d [--workers 2] [--max-n N]
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse, json, multiprocessing, time                     # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                         # noqa: E402
import numpy as np                                               # noqa: E402

from run_x1 import cases, make_flow, key                          # noqa: E402

ARMS = {"c1_1": (1., 1.), "c3_1": (1 / 3, 1.), "c1_b": (1., 1 / 128), "c3_b": (1 / 3, 1 / 128)}
LIMIT = {"2d": 64, "3d": 12}


def run(c):
    from fem import Problem
    from study import law, evaluate
    t0 = time.time()
    nu, grid = c["nu"], tuple(c["grid"])
    d = len(grid)
    prob = Problem(make_flow(c["flow"], nu), nu, grid, law=law("SH", d), error_order=8)
    rec = dict(key=key(c), flow=c["flow"], nu=nu, grid=list(grid), arms={}, posthoc=True, floors=prob.floors(),
               peclet=prob.peclet())
    for name, pair in ARMS.items():
        try:
            z, r = evaluate(prob, np.tile(pair, (prob.ne, 1)))
        except Exception as err:
            r = dict(failure=repr(err))
        rec["arms"][name] = r
    rec["seconds"] = time.time() - t0
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", required=True, choices=["2d", "3d"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-n", type=int, default=None)
    a = ap.parse_args()
    lim = a.max_n or LIMIT[a.set]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {json.loads(l)["key"] for l in a.out.read_text().splitlines() if l.strip()}
    todo = sorted((c for c in cases(a.set) if key(c) not in done and max(c["grid"]) <= lim), key=lambda c: np.prod(c["grid"]))
    print(f"{len(todo)} cases to run, {len(done)} done", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool, a.out.open("a") as fh:
        futs = {pool.submit(run, c): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rec = f.result()
            except Exception as err:
                c = futs[f]
                rec = dict(key=key(c), flow=c["flow"], nu=c["nu"], grid=list(c["grid"]), error=repr(err))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(i + 1, len(todo), rec["key"], round(rec.get("seconds", 0), 1), flush=True)
