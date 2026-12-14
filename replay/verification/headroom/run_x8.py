"""X8 of PROTOCOL.md: wall-graded meshes, six untuned laws and the per-case pairs on ST and WN.

One JSON line per case (flow, nu, beta, n); finished keys are skipped, so the run can be resumed. Every arm is
kept, failed solves with their error text.
  python3 run_x8.py OUTDIR [--workers 2] [--max-n N]     -> OUTDIR/x8.jsonl
  python3 run_x8.py OUTDIR --quick                       -> OUTDIR/smoke/x8_smoke.jsonl (S(1.1, 1.75), n = 16 only)
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):         # single-threaded linear algebra in every worker
    os.environ[_v] = "1"

import argparse, json, multiprocessing, time                     # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                         # noqa: E402
import numpy as np                                               # noqa: E402

FLOWS = (("planar", "S", 1.1, 1.75), ("planar", "P", 1.6, 2.25), ("layer", 4., 1.5))
NUS = (.05, .0125)
BETAS = (1.5, 2.)
NS = (16, 32, 64, 128)
CAL_MAX_N = 64
LAWS = ("SH", "ST", "coth", "metric", "coth_dir", "WN")
CALIBRATED = (("cal_ST", "ST"), ("cal_WN", "WN"))


def cases(quick=False):
    flows = FLOWS[:1] if quick else FLOWS
    ns = (16,) if quick else NS
    return [dict(flow=fl, nu=nu, beta=b, n=n) for fl in flows for nu in NUS for b in BETAS for n in ns]


def make_flow(spec, nu):
    from flows import planar, layer2d
    if spec[0] == "planar":
        return planar(spec[1], spec[2], spec[3], nu)
    return layer2d(spec[1] * nu, spec[2], nu)


def make_law(name):
    """The six untuned laws of X8: SH, ST and coth with the scalar length h = (h_x h_y)^(1/2), the metric law, the
    directional coth law of X1 and WN."""
    from study import law
    from fem_graded import WN
    if name == "WN":
        return dict(WN)
    if name == "coth_dir":
        return dict(law("coth", 2), directional=True)
    return law(name, 2)


def key(c):
    return json.dumps([c["flow"], c["nu"], c["beta"], c["n"]])


def _arm(prob, m):
    from study import evaluate
    t, c = time.time(), time.process_time()
    try:
        z, r = evaluate(prob, m)                      # Newton failures come back as dict(failure=...)
    except Exception as err:                          # e.g. a singular factorisation: kept as a failed arm
        z, r = None, dict(failure=repr(err))
    r.update(seconds=time.time() - t, cpu_seconds=time.process_time() - c)
    if z is not None:
        r["wall"] = prob.wall_share(z)
    return r


def run(c):
    from fem_graded import GradedProblem
    from study import calibrate
    t0, c0 = time.time(), time.process_time()
    nu, beta, n = c["nu"], c["beta"], c["n"]
    flow = make_flow(c["flow"], nu)
    rec = dict(key=key(c), flow=c["flow"], nu=nu, beta=beta, n=n, arms={})
    for name in LAWS:
        prob = GradedProblem.graded(flow, nu, n, beta, law=make_law(name), error_order=8)
        if name == "SH":
            rec.update(mesh=prob.mesh_data(), floors=prob.floors(), peclet=prob.peclet(), cells=prob.ne,
                       unknowns=prob.nfree, wall_cells_fraction=float(prob.wall_mask().mean()))
        rec["arms"][name] = _arm(prob, np.ones((prob.ne, 2)))
        del prob
    if n <= CAL_MAX_N:
        for label, name in CALIBRATED:
            prob = GradedProblem.graded(flow, nu, n, beta, law=make_law(name), error_order=8)
            t, cp = time.time(), time.process_time()
            starts = []
            try:
                pair, F = calibrate([prob], info=starts)
                r = _arm(prob, np.tile(pair, (prob.ne, 1)))
                r.update(pair=pair.tolist(), F_calibration=F)
            except ArithmeticError as err:
                r = dict(failure=str(err))
            except Exception as err:
                r = dict(failure=repr(err))
            r.update(starts=starts, seconds_total=time.time() - t, cpu_seconds_total=time.process_time() - cp)
            rec["arms"][label] = r
            del prob
    rec.update(seconds=time.time() - t0, cpu_seconds=time.process_time() - c0)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = a.outdir / "smoke" / "x8_smoke.jsonl" if a.quick else a.outdir / "x8.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                pass                                          # a truncated last line is rerun
    todo = [c for c in cases(a.quick) if key(c) not in done and c["n"] <= a.max_n]
    todo.sort(key=lambda c: c["n"])
    print(f"{len(todo)} cases to run, {len(done)} done -> {out}", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool, out.open("a") as fh:
        futs = {pool.submit(run, c): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rec = f.result()
            except Exception as err:                          # keep the failure on record
                c = futs[f]
                rec = dict(key=key(c), flow=c["flow"], nu=c["nu"], beta=c["beta"], n=c["n"], error=repr(err))
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
            print(i + 1, len(todo), rec["key"], round(rec.get("seconds", 0), 1), flush=True)
