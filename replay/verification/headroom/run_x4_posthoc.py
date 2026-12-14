"""Post hoc control of the two-dimensional rule tests (designed after the confirmatory records had been seen).

One of the 22 inputs of the rules is constant over the square cells of every training case, so its training scale
is the lower clip 1e-8 of the standardisation (rules.standardise, study.fit_ridge). On stretched cells the
standardised input is of order 1e8, and the outputs of the rules trained through the solver sit on the bounds of
the box. This program evaluates the SAME stored rules with every input whose training scale is on that clip held at
its training mean (standardised value zero). Nothing is refitted and no other input is touched.

  python3 run_x4_posthoc.py OUTDIR [--workers 2]        OUTDIR = directory of the two-dimensional rule experiment

For every test case the fields of the rules are recomputed from the stored diagnostics of the SH solution; on the
stretched group (iii) each rule is solved with its field, with the casewise geometric-mean replacement and with five
cell permutations (seeds of run_x4.py). On the square-cell groups only the largest change of the log multipliers is
recorded (it is small but not at rounding level: the input equals its training mean there up to rounding, and the
clipped scale 1e-8 amplifies that rounding in the stored fields). Comparators (SH, coth,
family pair, per-case pair) are those of the confirmatory records. Output: OUTDIR/posthoc_frozen_input.jsonl, one
JSON line per test case; a rerun skips finished keys.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse, json, time                                       # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                           # noqa: E402
import numpy as np                                                 # noqa: E402

from study import BOUNDS                                           # noqa: E402
from run_x4 import (roster_2d, index, key, problem, load_rules, field_of, scored, done_records,  # noqa: E402
                    SEEDS_PERM)

CLIP = 1.e-8          # the lower clip of the training scale


def frozen_inputs(par):
    return np.flatnonzero(np.asarray(par["scale"]) <= CLIP * (1 + 1e-9))


def one(c, out):
    t0 = time.time()
    rules, _ = load_rules(out, "2d")
    tag = f"{c['group']}_{c['index']}"
    arr = dict(np.load(out / "test" / f"{tag}.npz"))
    X = arr["X"]
    rec = dict(key=key(c), tag=tag, group=c["group"], flow=list(c["flow"]), nu=c["nu"], grid=list(c["grid"]),
               arms={}, frozen={}, field_change={})
    prob = problem(c) if c["group"] == "iii" else None
    ones = np.ones((len(X), 2))
    for name, (kind, par, controls) in rules.items():
        J = frozen_inputs(par)
        Xf = X.copy()
        Xf[:, J] = np.asarray(par["mean"])[J]
        m = field_of(kind, par, Xf)
        lm = np.log(m)
        rec["frozen"][name] = J.tolist()
        rec["field_change"][name] = float(np.abs(lm - np.log(arr["m_" + name])).max())
        if prob is None or not controls:
            continue
        rec["arms"][name] = scored(prob, m, gm=np.exp(lm.mean(0)).tolist(), log_std=lm.std(0).tolist(),
                                   min=m.min(0).tolist(), max=m.max(0).tolist(),
                                   at_bound=np.mean((lm <= BOUNDS[0] + 1e-9) | (lm >= BOUNDS[1] - 1e-9), 0).tolist())
        rec["arms"][name + "/gm"] = scored(prob, ones * np.exp(lm.mean(0)))
        for s in SEEDS_PERM:
            rec["arms"][f"{name}/perm{s}"] = scored(prob, np.random.default_rng(s).permutation(m, axis=0))
    rec["seconds"] = time.time() - t0
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    _, _, test = roster_2d(False)
    test = index(test)
    path = a.out / "posthoc_frozen_input.jsonl"
    done = done_records(path)
    todo = [c for c in test if key(c) not in done]
    print(f"{len(todo)} cases to do, {len(done)} done", flush=True)
    with ProcessPoolExecutor(a.workers) as pool, path.open("a") as fh:
        futs = {pool.submit(one, c, a.out): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            rec = f.result()
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            ch = max(rec["field_change"].values())
            print(i + 1, len(todo), rec["key"], f"largest field change {ch:.2e}", round(rec["seconds"], 1), flush=True)
