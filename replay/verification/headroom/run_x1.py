"""X1 of PROTOCOL.md: untuned laws and per-case uniform pairs over viscosity and mesh ladders.
One JSON line per case; existing keys are skipped, so the run can be resumed.
  python3 run_x1.py OUT.jsonl --set 2d|stretched|3d [--workers N] [--max-n N]"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

NU2, N2 = (.2, .1, .05, .025, .0125, .00625), (8, 16, 32, 64, 128)
NU3, N3 = (.16, .08, .04, .02, .01), (6, 8, 12, 16, 24)
TUPLES = ((1.1, 1.75), (1.6, 2.25))
S53_PAIR = (0.6068641230167042, 1 / 128)


def cases(which):
    out = []
    if which == "2d":
        for nu in NU2:
            flows = [("planar", f, m, k) for f in "SP" for m, k in TUPLES] + [("layer", 4., 1.5), ("layer", 8., 1.)]
            out += [dict(flow=fl, nu=nu, grid=(n, n)) for fl in flows for n in N2]
    elif which == "stretched":
        for nu in (.05, .0125):
            for fl in (("planar", "S", 1.1, 1.75), ("planar", "P", 1.6, 2.25), ("layer", 4., 1.5)):
                out += [dict(flow=fl, nu=nu, grid=(4 * n, n)) for n in (8, 16, 32)]
                out += [dict(flow=fl, nu=nu, grid=(16 * n, n)) for n in (4, 8, 16)]
    elif which == "3d":
        for nu in NU3:
            out += [dict(flow=("brick", f, m, k), nu=nu, grid=(n, n, n)) for f in "SP" for m, k in TUPLES for n in N3]
    return out


def make_flow(spec, nu):
    from flows import brick, planar, layer2d
    if spec[0] == "planar":
        return planar(spec[1], spec[2], spec[3], nu)
    if spec[0] == "layer":
        return layer2d(spec[1] * nu, spec[2], nu)
    return brick(spec[1], spec[2], spec[3], nu)


def key(c):
    return json.dumps([c["flow"], c["nu"], list(c["grid"])])


def run(c):
    from fem import Problem
    from study import law, calibrate, evaluate, cell_features, predict_ridge
    t0 = time.time()
    nu, grid = c["nu"], tuple(c["grid"])
    d = len(grid)
    flow = make_flow(c["flow"], nu)
    eo = 6 if (d == 3 and max(grid) > 16) else 8
    rec = dict(key=key(c), flow=c["flow"], nu=nu, grid=list(grid), arms={})
    stretched = len(set(grid)) > 1
    names = [("SH", "SH", None), ("ST", "ST", None), ("metric", "metric", None), ("coth", "coth", None)]
    if stretched:
        names.append(("coth_dir", "coth", True))
    base = None
    for label, lw, directional in names:
        L = law(lw, d)
        if directional is not None:
            L["directional"] = directional
        prob = Problem(flow, nu, grid, law=L, error_order=eo)
        if base is None:
            base = prob
            rec["floors"], rec["peclet"] = prob.floors(), prob.peclet()
            rec["cells"], rec["unknowns"] = prob.ne, prob.nfree
        t = time.time()
        z, r = evaluate(prob, np.ones((prob.ne, 2)))
        r["seconds"] = time.time() - t
        rec["arms"][label] = r
        if label == "SH":
            zsh = z
    # per-case optimal pairs
    do_cal = d == 2 or max(grid) <= 12
    if do_cal:
        for label, lw in (("cal_SH", "SH"),) + ((("cal_coth", "coth"),) if (d == 2 and not stretched) else ()):
            prob = Problem(flow, nu, grid, law=law(lw, d), error_order=eo)
            try:
                t = time.time()
                pair, F = calibrate([prob])
                z, r = evaluate(prob, np.tile(pair, (prob.ne, 1)))
                r.update(pair=pair.tolist(), seconds_total=time.time() - t)
            except ArithmeticError as err:
                r = dict(failure=str(err))
            rec["arms"][label] = r
    if d == 3:
        prob = Problem(flow, nu, grid, error_order=eo)
        t = time.time()
        z, r = evaluate(prob, np.tile(S53_PAIR, (prob.ne, 1)))
        r["seconds"] = time.time() - t
        rec["arms"]["pair_S53"] = r
        if zsh is not None:
            model = json.loads((Path(__file__).resolve().parent.parent / "brick3d/results/model.json").read_text())
            m = predict_ridge(model, cell_features(prob, zsh))
            t = time.time()
            z, r = evaluate(prob, m)
            r.update(seconds=time.time() - t, gm=np.exp(np.log(m).mean(0)).tolist(),
                     min=m.min(0).tolist(), max=m.max(0).tolist())
            rec["arms"]["ridge_S53"] = r
        else:
            rec["arms"]["ridge_S53"] = dict(failure="missing SH predictor")
    rec["seconds"] = time.time() - t0
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", required=True, choices=["2d", "stretched", "3d"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-n", type=int, default=10 ** 9)
    a = ap.parse_args()
    done = set()
    if a.out.exists():
        done = {json.loads(l)["key"] for l in a.out.read_text().splitlines() if l.strip()}
    todo = [c for c in cases(a.set) if key(c) not in done and max(c["grid"]) <= a.max_n]
    todo.sort(key=lambda c: np.prod(c["grid"]))
    print(f"{len(todo)} cases to run, {len(done)} done", flush=True)
    with ProcessPoolExecutor(a.workers) as pool, a.out.open("a") as fh:
        futs = {pool.submit(run, c): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                rec = f.result()
            except Exception as err:                         # keep the failure on record
                c = futs[f]
                rec = dict(key=key(c), flow=c["flow"], nu=c["nu"], grid=list(c["grid"]), error=repr(err))
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(i + 1, len(todo), rec["key"], round(rec.get("seconds", 0), 1), flush=True)
