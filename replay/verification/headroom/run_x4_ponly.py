"""Post hoc control of the two-dimensional rule tests: uniform pairs fitted for pressure alone, and the family
pair without grad-div term (designed after the confirmatory records had been seen).

The rules R3 and R4 minimise the mean objective F of the training cases; on the test cases their gain over the
family pair, which minimises the same F, is in the pressure error. This control asks whether that gain is
available from a uniform pair once the pair is fitted for the pressure error alone.

  python3 run_x4_ponly.py OUTDIR [--workers 6]        OUTDIR = directory of the two-dimensional rule experiment

fit    pressure pair: the uniform pair minimising the mean of log e_p over the training cases of the rules, with
       the program, starts, bounds and iteration limit of the family pair (run_x4.fit_pair on rules.Trainer, with
       the weights {p: 1} in place of those of F).
test   on every test case of the rule experiment:
         pressure_pair           the pressure pair
         percase_pressure_pair   the pair minimising log e_p of the test case itself (study.calibrate with the
                                 weights {p: 1}, starts and iteration limit of the per-case pair); a ceiling of the
                                 uniform class, since it uses the exact solution of the test case
         family_pair_c0          the family pair with the continuity multiplier set to zero (no grad-div term)
       Comparators (SH, coth, family pair, per-case pair) and rules are those of the confirmatory records.

Output: OUTDIR/posthoc_pressure_pair.jsonl, one JSON line for the fit and one per test case; a rerun skips
finished keys. --smoke runs three training cases, two iterations and one test case, for testing the program.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse, json, multiprocessing, time                      # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                           # noqa: E402
import numpy as np                                                 # noqa: E402

from study import calibrate                                        # noqa: E402
from rules import Trainer                                          # noqa: E402
from run_x4 import (roster_2d, index, key, problem, builders, fit_pair, scored, done_records, FULL)   # noqa: E402

W = dict(p=1.)        # the objective of this control: log e_p alone


def fit(cases, workers, maxiter):
    t0 = time.time()
    mats = [np.ones((int(np.prod(c["grid"])), 1)) for c in cases]
    tr = Trainer(builders(cases, mats), workers, weights=W)
    try:
        pair, info = fit_pair(tr, maxiter)
    finally:
        tr.close()
    return dict(key="pressure_pair", pair=pair.tolist(), cases=len(cases), weights=W, workers=workers,
                seconds=time.time() - t0, **info)


def one(c, pair_p, fam, maxiter):
    t0 = time.time()
    prob = problem(c)
    ones = np.ones((prob.ne, 2))
    arms = {"pressure_pair": scored(prob, ones * np.asarray(pair_p), pair=list(pair_p))}
    t = time.time()
    try:
        info = []
        pc, obj = calibrate([prob], weights=W, maxiter=maxiter, info=info)
        arms["percase_pressure_pair"] = scored(prob, ones * pc, pair=pc.tolist(), objective_fit=obj,
                                               seconds_fit=time.time() - t, fits=info)
    except ArithmeticError as err:
        arms["percase_pressure_pair"] = dict(failure=str(err))
    arms["family_pair_c0"] = scored(prob, ones * np.array([fam[0], 0.]), pair=[float(fam[0]), 0.])
    return dict(key=key(c), tag=f"{c['group']}_{c['index']}", group=c["group"], flow=list(c["flow"]), nu=c["nu"],
                grid=list(c["grid"]), arms=arms, seconds=time.time() - t0)


if __name__ == "__main__":
    multiprocessing.set_start_method("fork")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    train, _, test = roster_2d(False)
    train, test = index(train), index(test)
    lim = dict(FULL)
    path = a.out / "posthoc_pressure_pair.jsonl"
    if a.smoke:
        train, test, lim = train[:3], test[:1], dict(family=2, pair=2)
        path = a.out / "smoke_pressure_pair.jsonl"
    fam = np.array(done_records(a.out / "fit.jsonl")["family_pair"]["pair"])
    done = done_records(path)
    with path.open("a") as fh:
        if "pressure_pair" not in done:
            rec = fit(train, a.workers, lim["family"])
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done["pressure_pair"] = rec
        pair_p = done["pressure_pair"]["pair"]
        print("pressure pair", pair_p, "objective", done["pressure_pair"]["objective"],
              round(done["pressure_pair"]["seconds"], 1), flush=True)
        todo = [c for c in test if key(c) not in done]
        print(f"{len(todo)} cases to do, {len(done) - 1} done", flush=True)
        with ProcessPoolExecutor(a.workers) as pool:
            futs = {pool.submit(one, c, pair_p, fam, lim["pair"]): c for c in todo}
            for i, f in enumerate(as_completed(futs)):
                rec = f.result()
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(i + 1, len(todo), rec["key"], round(rec["seconds"], 1), flush=True)
