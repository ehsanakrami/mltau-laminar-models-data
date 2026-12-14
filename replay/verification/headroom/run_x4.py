"""X4 of PROTOCOL.md: deployed coefficient rules trained on flows disjoint from the test flows.

  python3 run_x4.py OUTDIR --set 2d|3d --stage teachers|fit|test|all [--workers N] [--quick]

teachers  2d: per training case the SH solution, the 22 diagnostics, the per-case pair, the per-cell oracle field
              (300 L-BFGS-B iterations from the per-case pair) and the smoothed oracle field (lambda = 1e-2); per
              validation case the SH solution and diagnostics. 3d: SH solution and diagnostics of the S53 TRAIN cases.
fit       2d: family pair (intercept-only rule on the solver objective), R1/R2 ridge on the oracle / smoothed
              fields, R3 affine rule on the solver objective (all, half and quarter of the training flows),
              R4 tanh network (seeds 0, 1, 2, selected on the validation objective).
              3d: family pair of the S53 TRAIN cases and R3' (affine rule, 200 iterations); R1' is the frozen ridge.
test      every test case: controls (SH, coth, family pair, per-case pair; 3d also ST and the S53 validation pair)
          and every rule with its casewise geometric-mean replacement and five cell permutations (seeds 0-4).

Outputs (one JSON line per finished unit, a rerun skips finished keys): teachers.jsonl + teachers/<kind>_<i>.npz,
fit.jsonl + models/<name>.npz, test.jsonl + test/<group>_<i>.npz. --quick cuts rosters and iteration limits
and must be used with an OUTDIR of its own (enforced through OUTDIR/mode.json)."""
import argparse, json, multiprocessing, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from fem import Problem
from study import BOUNDS, PENALTY, law, calibrate, oracle, evaluate, cell_features, fit_ridge, predict_ridge
from rules import Trainer, NetTrainer, standardise, design, mlp_init, apply_linear, apply_net, pack, unpack
from run_x1 import make_flow, S53_PAIR

HERE = Path(__file__).resolve().parent
EPS = 1.e-9          # uniform-pair fits stay EPS inside the bounds: rules.Trainer has zero gradient exactly on a bound
FULL = dict(pair=40, oracle=300, family=40, R3=300, R4=500, R3p=200)
QUICK = dict(pair=10, oracle=15, family=10, R3=15, R4=15, R3p=10)
STARTS = ((1., 1 / 128), (.25, .25))           # the starts of study.calibrate
SMOOTH = 1.e-2
SEEDS_PERM = range(5)


# ----------------------------------------------------------------------------- rosters
def roster_2d(quick):
    """Training flows in roster order (viscosity, family, m, k); a flow is one family-(m,k)-viscosity combination."""
    flows = [(("planar", f, m, k), nu) for nu in (.08, .04, .02, .01) for f in "SP"
             for m, k in product((.75, 1.25, 1.75), (1., 1.5, 2.))]
    ns = (12, 16, 24)
    if quick:
        flows, ns = flows[::18], (8, 12)
    train = [dict(kind="train", flow=fl, nu=nu, grid=(n, n), flow_index=j) for j, (fl, nu) in enumerate(flows) for n in ns]
    val = [dict(kind="val", flow=("planar", f, m, k), nu=nu, grid=(n, n))
           for f in "SP" for m, k in ((1., 1.5), (1.5, 1.25)) for nu in (.06, .015) for n in (16, 24)]
    tuples = [("planar", f, m, k) for f in "SP" for m, k in ((1.1, 1.75), (1.6, 2.25))]
    layers = [("layer", 4., 1.5), ("layer", 8., 1.)]
    test = [dict(kind="test", group=g, flow=fl, nu=nu, grid=(n, n), percase=True)
            for g, fls in (("i", tuples), ("ii", layers)) for fl in fls for nu in (.05, .0125) for n in (16, 32, 48)]
    test += [dict(kind="test", group="iii", flow=fl, nu=.05, grid=gr, percase=True)
             for fl in (("planar", "S", 1.1, 1.75), ("planar", "P", 1.6, 2.25)) for gr in ((64, 16), (128, 8))]
    if quick:
        val = [dict(c, grid=(8, 8)) for c in (val[0], val[-1])]
        test = [dict(test[0]), dict(test[24]), dict(test[-4], grid=(32, 8))]
    return train, val, test


def roster_3d(quick):
    import sys
    sys.path.insert(0, str(HERE.parent / "brick3d"))
    from experiment import TRAIN, TEST
    from centering import CASES
    spec = lambda item, **kw: dict(flow=("brick",) + tuple(item[0][:3]), nu=item[0][3], grid=tuple(item[1]), **kw)
    train = [spec(it, kind="train") for it in TRAIN]
    test = [spec(it, kind="test", group="primary", percase=True) for it in TEST]
    test += [spec((it[0], tuple(2 * n for n in it[1])), kind="test", group="doubled", percase=False) for it in TEST]
    test += [spec(it, kind="test", group="centred", percase=False) for it in CASES]
    if quick:
        train, test = train[:4], [test[0], test[24]]
    return train, [], test


def key(c):
    return json.dumps([c["kind"], c.get("group"), list(c["flow"]), c["nu"], list(c["grid"])])


def problem(c, lw="SH"):
    grid = tuple(c["grid"])
    d = len(grid)
    return Problem(make_flow(c["flow"], c["nu"]), c["nu"], grid, law=law(lw, d),
                   error_order=6 if (d == 3 and max(grid) > 16) else 8)


# ----------------------------------------------------------------------------- generic resumable runner
def done_records(path):
    if not path.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def run_units(cases, func, extra, out, name, workers):
    """func(case, *extra) -> (record, arrays); arrays go to out/name/<tag>.npz before the JSON line is written."""
    path = out / f"{name}.jsonl"
    done = done_records(path)
    todo = [c for c in cases if key(c) not in done]
    todo.sort(key=lambda c: -np.prod(c["grid"]))
    print(f"{name}: {len(todo)} to run, {len(done)} done", flush=True)
    (out / name).mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool, path.open("a") as fh:
        futs = {pool.submit(_guard, func, c, *extra): c for c in todo}
        for i, f in enumerate(as_completed(futs)):
            rec, arrays = f.result()
            if arrays:
                np.savez_compressed(out / name / f"{rec['tag']}.npz", **arrays)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(name, i + 1, len(todo), rec["key"], rec.get("status"), round(rec.get("seconds", 0), 1), flush=True)


def _guard(func, c, *extra):
    t0 = time.time()
    base = dict(key=key(c), tag=f"{c.get('group') or c['kind']}_{c['index']}", **{k: v for k, v in c.items()})
    try:
        rec, arrays = func(c, *extra)
        rec = dict(base, **rec)
    except Exception as err:                                   # unexpected errors stay on record
        rec, arrays = dict(base, status="error", error=repr(err), trace=traceback.format_exc()), None
    rec["seconds"] = time.time() - t0
    return rec, arrays


# ----------------------------------------------------------------------------- stage teachers
def teacher(c, lim):
    prob = problem(c)
    z, sh = evaluate(prob, np.ones((prob.ne, 2)))
    rec = dict(SH=sh, cells=prob.ne, floors=prob.floors(), peclet=prob.peclet())
    if z is None:
        return dict(rec, status="dropped", reason="SH: " + sh["failure"]), None
    arrays = dict(X=cell_features(prob, z), z_SH=z)
    if c["kind"] != "train" or prob.d == 3:
        return dict(rec, status="ok"), arrays
    try:
        pair, F = calibrate([prob], maxiter=lim["pair"])
    except ArithmeticError as err:
        return dict(rec, status="dropped", reason=f"pair: {err}"), None
    rec.update(pair=pair.tolist(), pair_F=F)
    for name, smooth in (("oracle", 0.), ("smooth", SMOOTH)):
        try:
            m, zo, r = oracle(prob, pair, maxiter=lim["oracle"], smooth=smooth)
        except ArithmeticError as err:
            return dict(rec, status="dropped", reason=f"{name}: {err}"), None
        rec[name] = r
        if zo is None:
            return dict(rec, status="dropped", reason=f"{name}: {r['failure']}"), None
        arrays["m_" + name] = m
    return dict(rec, status="ok"), arrays


def load_teachers(out, cases):
    recs = done_records(out / "teachers.jsonl")
    ok, dropped = [], []
    for c in cases:
        r = recs.get(key(c))
        if r is None:
            raise SystemExit(f"teacher missing for {key(c)}: run --stage teachers first")
        if r["status"] == "ok":
            ok.append((c, dict(np.load(out / "teachers" / f"{r['tag']}.npz"))))
        else:
            dropped.append(dict(key=r["key"], status=r["status"], reason=r.get("reason", r.get("error"))))
    return ok, dropped


# ----------------------------------------------------------------------------- stage fit
def train(trainer, x0, maxiter):
    """L-BFGS-B on trainer(x) with the options of rules.Trainer.fit, recording every objective value. A trial point
    without a converged solve gets the value study.PENALTY and a zero gradient; the best parameters seen are returned."""
    shape, best, trace = x0.shape, [np.inf, x0], []

    failed = [0]

    def fun(x):
        try:
            F, G = trainer(x.reshape(shape))
        except ArithmeticError:                 # no converged solve at this trial point: penalise, the line search backtracks
            failed[0] += 1
            return PENALTY, np.zeros(x.size)
        trace.append(F)
        if F < best[0]:
            best[:] = [F, x.reshape(shape).copy()]
        return F, np.ravel(G)

    r = minimize(fun, x0.ravel(), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, maxfun=int(1.5 * maxiter) + 20, ftol=1.e-11, gtol=1.e-7))
    if not np.isfinite(best[0]):
        raise ArithmeticError("no converged solve at the start of the rule optimisation")
    info = dict(iterations=int(r.nit), evaluations=int(r.nfev), failed_trials=failed[0], message=str(r.message))
    return best[1], dict(objective=float(best[0]), **info), np.array(trace)


def fit_pair(trainer, maxiter):
    """Uniform pair minimising the mean objective (intercept-only linear rule), the starts and options of
    study.calibrate, bounds shrunk by EPS."""
    lo, hi = BOUNDS[0] + EPS, BOUNDS[1] - EPS
    def fun(x):
        try:
            F, G = trainer(x.reshape(1, 2))
        except ArithmeticError:
            return PENALTY, np.zeros(2)
        return F, G.ravel()
    runs = []
    for s in STARTS:
        try:
            r = minimize(fun, np.clip(np.log(s), lo, hi), jac=True, method="L-BFGS-B", bounds=[(lo, hi)] * 2,
                         options=dict(maxiter=maxiter, ftol=1.e-12, gtol=1.e-8))
            runs.append(dict(start=list(s), pair=np.exp(r.x).tolist(), objective=float(r.fun), iterations=int(r.nit),
                             message=str(r.message)))
        except ArithmeticError as err:
            runs.append(dict(start=list(s), failure=str(err)))
    good = [r for r in runs if "pair" in r and r["objective"] < PENALTY / 2]
    if not good:
        raise ArithmeticError("uniform pair failed from every start")
    best = min(good, key=lambda r: r["objective"])
    return np.array(best["pair"]), dict(objective=best["objective"], starts=runs)


def builders(cases, mats):
    """Problems are built in the parent; the fork workers of rules.Trainer inherit them."""
    flows = {}
    out = {}
    for c, A in zip(cases, mats):
        fk = (tuple(c["flow"]), c["nu"])
        if fk not in flows:
            flows[fk] = make_flow(c["flow"], c["nu"])
        grid = tuple(c["grid"])
        prob = Problem(flows[fk], c["nu"], grid, error_order=6 if (len(grid) == 3 and max(grid) > 16) else 8)
        out[key(c)] = (lambda p=prob, a=A: (p, a))
    return out


def fit_stage(out, setname, quick, workers):
    lim = QUICK if quick else FULL
    tr_cases, val_cases, _ = (roster_2d if setname == "2d" else roster_3d)(quick)
    ok, dropped = load_teachers(out, index(tr_cases))
    Xs = [a["X"] for _, a in ok]
    cases = [c for c, _ in ok]
    path = out / "fit.jsonl"
    (out / "models").mkdir(exist_ok=True)
    done = done_records(path)
    fh = path.open("a")

    def unit(name, func):
        if name in done:
            return done[name]
        t0 = time.time()
        try:
            rec, arrays = func()
            rec = dict(key=name, status="ok", **rec)
        except Exception as err:
            rec, arrays = dict(key=name, status="error", error=repr(err), trace=traceback.format_exc()), None
        rec["seconds"] = time.time() - t0
        if arrays:
            np.savez_compressed(out / "models" / f"{name}.npz", **arrays)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        done[name] = rec
        print("fit", name, rec["status"], rec.get("objective"), round(rec["seconds"], 1), flush=True)
        return rec

    def pair_fit(sub):
        tr = Trainer(builders(sub, [np.ones((len(X), 1)) for X in subX(sub)]), workers)
        try:
            pair, info = fit_pair(tr, lim["family"])
        finally:
            tr.close()
        return pair, info

    def subX(sub):
        lookup = {key(c): X for c, X in zip(cases, Xs)}
        return [lookup[key(c)] for c in sub]

    unit("teachers_used", lambda: (dict(cases=len(cases), dropped=dropped, n_dropped=len(dropped)), None))

    def family():
        pair, info = pair_fit(cases)
        return dict(pair=pair.tolist(), cases=len(cases), **info), dict(pair=pair)
    fam = unit("family_pair", family)
    if fam["status"] != "ok":
        raise SystemExit("family pair failed; see fit.jsonl")
    lpair = np.log(fam["pair"])

    def check():
        sub = cases[:3]
        ref, Fref = calibrate([problem(c) for c in sub], maxiter=lim["family"])
        pair, info = pair_fit(sub)
        return dict(cases=[key(c) for c in sub], calibrate=dict(pair=ref.tolist(), objective=Fref),
                    trainer=dict(pair=pair.tolist(), **info),
                    max_abs_log_difference=float(np.abs(np.log(pair / ref)).max()),
                    objective_difference=info["objective"] - Fref), None
    unit("pair_check", check)

    stats = standardise(Xs)

    def affine(sub, maxiter):
        st = standardise(subX(sub))
        tr = Trainer(builders(sub, [design(X, st) for X in subX(sub)]), workers)
        theta0 = np.zeros((Xs[0].shape[1] + 1, 2))
        theta0[0] = lpair
        try:
            theta, info, trace = train(tr, theta0, maxiter)
        finally:
            tr.close()
        return dict(cases=len(sub), flows=len({c.get("flow_index", key(c)) for c in sub}), **info), \
            dict(theta=theta, mean=st[0], scale=st[1], trace=trace, theta0=theta0)

    if setname == "3d":
        unit("R3p", lambda: affine(cases, lim["R3p"]))
        fh.close()
        return

    def ridge(target):
        X = np.vstack(Xs)
        y = np.vstack([np.log(a["m_" + target]) for _, a in ok])
        w = np.concatenate([np.full(len(X_), 1 / (len(Xs) * len(X_))) for X_ in Xs])
        model = fit_ridge(X, y, w)
        return dict(cases=len(Xs), cells=len(w), intercept=model["intercept"].tolist()), model
    unit("R1", lambda: ridge("oracle"))
    unit("R2", lambda: ridge("smooth"))

    unit("R3", lambda: affine(cases, lim["R3"]))
    for name, step in (("R3_half", 2), ("R3_quarter", 4)):
        sub = [c for c in cases if c["flow_index"] % step == 0]
        unit(name, lambda sub=sub: affine(sub, lim["R3"]))

    vok, vdrop = load_teachers(out, index(val_cases))

    def net(seed):
        like = mlp_init(Xs[0].shape[1], 16, np.random.default_rng(seed), lpair)
        tr = NetTrainer(builders(cases, [(X - stats[0]) / stats[1] for X in Xs]), like, workers)
        try:
            x, info, trace = train(tr, pack(like), lim["R4"])
        finally:
            tr.close()
        par = unpack(x, like)
        vals = []
        for c, a in vok:
            _, r = evaluate(problem(c), apply_net(par, (a["X"] - stats[0]) / stats[1]))
            vals.append(dict(key=key(c), **r))
        vF = [v.get("F", np.inf) for v in vals]
        return dict(seed=seed, cases=len(cases), validation_objective=float(np.mean(vF)), validation=vals,
                    validation_dropped=vdrop, **info), \
            dict(x=x, x0=pack(like), trace=trace, mean=stats[0], scale=stats[1])

    seeds = [unit(f"R4_s{s}", lambda s=s: net(s)) for s in (0, 1, 2)]
    good = [r for r in seeds if r["status"] == "ok" and np.isfinite(r["validation_objective"])]
    unit("R4", lambda: (dict(selected_seed=min(good, key=lambda r: r["validation_objective"])["seed"] if good else None,
                             validation_objectives={r["key"]: r.get("validation_objective") for r in seeds}), None))
    fh.close()


# ----------------------------------------------------------------------------- stage test
def load_rules(out, setname):
    """name -> (kind, parameters, with controls)."""
    fits = done_records(out / "fit.jsonl")
    M = lambda n: dict(np.load(out / "models" / f"{n}.npz"))
    rules = {}
    if setname == "3d":
        rules["R1p"] = ("ridge", json.loads((HERE.parent / "brick3d/results/model.json").read_text()), True)
        names = ["R3p"]
    else:
        names = ["R1", "R2", "R3", "R3_half", "R3_quarter"]
    for n in names:
        if fits.get(n, {}).get("status") != "ok":
            raise SystemExit(f"model {n} missing or failed; run --stage fit")
        rules[n] = ("ridge" if n in ("R1", "R2") else "linear", M(n), True)
    if setname == "2d":
        sel = fits.get("R4", {}).get("selected_seed")
        for s in (0, 1, 2):
            if fits.get(f"R4_s{s}", {}).get("status") == "ok":
                p = M(f"R4_s{s}")
                rules["R4" if s == sel else f"R4_s{s}"] = ("net", p, s == sel)
    pair = np.array(fits["family_pair"]["pair"])
    return rules, pair


def field_of(kind, par, X):
    if kind == "ridge":
        return predict_ridge(par, X)
    if kind == "linear":
        return apply_linear(design(X, (par["mean"], par["scale"])), par["theta"])
    like = mlp_init(X.shape[1], 16, np.random.default_rng(0), np.zeros(2))     # shapes only
    return apply_net(unpack(par["x"], like), (X - par["mean"]) / par["scale"])


def scored(prob, m, **extra):
    t = time.time()
    _, r = evaluate(prob, m)
    return dict(r, seconds=time.time() - t, **extra)


def test_case(c, rules, pair, lim):
    prob = problem(c)
    d, ne = prob.d, prob.ne
    ones = np.ones((ne, 2))
    arms = {}
    t = time.time()
    z, arms["SH"] = evaluate(prob, ones)
    arms["SH"]["seconds"] = time.time() - t
    rec = dict(cells=ne, floors=prob.floors(), peclet=prob.peclet(), arms=arms)
    for lw in ("coth",) + (("ST",) if d == 3 else ()):
        arms[lw] = scored(problem(c, lw), ones)
    arms["family_pair"] = scored(prob, ones * pair, pair=pair.tolist())
    if d == 3:
        arms["S53_pair"] = scored(prob, ones * S53_PAIR, pair=list(S53_PAIR))
    if c["percase"]:
        t = time.time()
        try:
            pc, _ = calibrate([prob], maxiter=lim["pair"])
            arms["percase_pair"] = scored(prob, ones * pc, pair=pc.tolist(), seconds_fit=time.time() - t)
        except ArithmeticError as err:
            arms["percase_pair"] = dict(failure=str(err))
    if z is None:
        for name in rules:
            arms[name] = dict(failure="missing SH predictor")
        return dict(rec, status="SH failed"), None
    X = cell_features(prob, z)
    arrays = dict(X=X, z_SH=z)
    for name, (kind, par, controls) in rules.items():
        t = time.time()
        m = field_of(kind, par, X)
        lm = np.log(m)
        arrays["m_" + name] = m
        arms[name] = scored(prob, m, seconds_rule=time.time() - t, gm=np.exp(lm.mean(0)).tolist(),
                            log_std=lm.std(0).tolist(), min=m.min(0).tolist(), max=m.max(0).tolist(),
                            at_bound=np.mean((lm <= BOUNDS[0] + 1e-9) | (lm >= BOUNDS[1] - 1e-9), 0).tolist())
        if controls:
            arms[name + "/gm"] = scored(prob, ones * np.exp(lm.mean(0)))
            for s in SEEDS_PERM:
                arms[f"{name}/perm{s}"] = scored(prob, np.random.default_rng(s).permutation(m, axis=0))
    return dict(rec, status="ok"), arrays


# ----------------------------------------------------------------------------- main
def index(cases):
    return [dict(c, index=i) for i, c in enumerate(cases)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", required=True, choices=["2d", "3d"])
    ap.add_argument("--stage", required=True, choices=["teachers", "fit", "test", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mode = dict(set=a.set, quick=a.quick)
    mf = a.out / "mode.json"
    if mf.exists() and json.loads(mf.read_text()) != mode:
        raise SystemExit(f"{a.out} holds a run with {mf.read_text()}; use another OUTDIR")
    mf.write_text(json.dumps(mode) + "\n")
    lim = QUICK if a.quick else FULL
    tr, val, te = (roster_2d if a.set == "2d" else roster_3d)(a.quick)
    if a.stage in ("teachers", "all"):
        run_units(index(tr) + index(val), teacher, (lim,),
                  a.out, "teachers", a.workers)
    if a.stage in ("fit", "all"):
        fit_stage(a.out, a.set, a.quick, a.workers)
    if a.stage in ("test", "all"):
        rules, pair = load_rules(a.out, a.set)
        run_units(index(te), test_case, (rules, pair, lim), a.out, "test", a.workers)


if __name__ == "__main__":
    multiprocessing.set_start_method("fork")
    main()
