"""Post hoc control for X8 (wall-graded meshes). NOT part of the pre-specified experiment: written after the
confirmatory X8 records had been seen, to test one explanation of them, namely that on these meshes the pressure
errors of the untuned laws differ mainly through the continuity (grad-div) parameter and not through the length used
in the diffusive limit of the momentum parameter.

Factorial on the X8 roster (same flows, viscosities, gradings and meshes; no calibration):
  momentum parameter   ST   : scalar length h = (h_x h_y)^(1/2), factor 9
                       WN   : wall-normal length h_min in the diffusive limit, directional advective part
                       coth : scalar length, coth law
  continuity parameter inv  : h^2/(4 tau_M) (ST) or h_min^2/(4 tau_M) (WN)          [the X8 arms ST and WN]
                       coth : |u| h xi(P), which vanishes with the cell Peclet number [the X8 arm coth]
                       none : no grad-div term
New arms: ST_c (ST momentum, coth continuity), WN_c, ST_0, WN_0, coth_0 (subscript 0: no grad-div term).
  python3 run_x8_posthoc.py OUTDIR [--workers 2] [--max-n N]   -> OUTDIR/x8_posthoc.jsonl
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse, json, multiprocessing, time                     # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                         # noqa: E402
import numpy as np                                               # noqa: E402

from run_x8 import cases, make_flow, make_law, key, _arm          # noqa: E402

ARMS = {
    "ST_c": lambda: dict(make_law("ST"), tc="coth"),
    "WN_c": lambda: dict(make_law("WN"), tc="coth"),
    "ST_0": lambda: dict(make_law("ST"), tc="none"),
    "WN_0": lambda: dict(make_law("WN"), tc="none"),
    "coth_0": lambda: dict(make_law("coth"), tc="none"),
}


def run(c):
    from fem_graded import GradedProblem
    t0 = time.time()
    flow = make_flow(c["flow"], c["nu"])
    rec = dict(key=key(c), flow=c["flow"], nu=c["nu"], beta=c["beta"], n=c["n"], arms={}, posthoc=True)
    for name, law in ARMS.items():
        prob = GradedProblem.graded(flow, c["nu"], c["n"], c["beta"], law=law(), error_order=8)
        if "floors" not in rec:
            rec.update(floors=prob.floors(), mesh=prob.mesh_data())
        rec["arms"][name] = _arm(prob, np.ones((prob.ne, 2)))
        del prob
    rec["seconds"] = time.time() - t0
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    a = ap.parse_args()
    out = a.outdir / "x8_posthoc.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out):
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = sorted((c for c in cases() if c["n"] <= a.max_n and key(c) not in done), key=lambda c: c["n"])
    print(len(todo), "cases to run,", len(done), "done", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as ex:
        futs = {ex.submit(run, c): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            rec = f.result()
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(i + 1, len(todo), rec["key"], round(rec["seconds"], 1), flush=True)
