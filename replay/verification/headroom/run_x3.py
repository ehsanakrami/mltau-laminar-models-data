"""X3 of PROTOCOL.md (ceilings), SH law, bounds [1/128, 4], objective F = log e_u + log e_p + 0.2 log d.

  python3 run_x3.py OUTDIR --set 2d|3d|perm3d [--items a,b,c,d,e,f] [--workers N] [--quick]

  pair  per-case optimal uniform pair (study.calibrate, both X1 starts), the reference of every ratio
  a     per-cell oracle field from the pair and from the SH start (study.oracle)
  b     the same with the neighbour penalty lambda/N sum (log differences)^2 (2D)
  c     piecewise-constant transfer of every a/b field from mesh n to 2n (study.prolong)
  d     K x K lattice field optimised jointly on three meshes, scored on four (2D)
  e     affine rule of the 22 S53 diagnostics: e1 one case, e2 three meshes of one flow, e3 the whole roster
  f     22-16-16-2 tanh network in the settings of e, seeds 0, 1, 2 (2D)
  perm  (--set perm3d) frozen S53 ridge field, its geometric-mean replacement and random cell permutations

Outputs: OUTDIR/<set>.jsonl, one JSON line per unit (the key is a JSON list, see NOTES.md); the arrays of a unit
(log multiplier fields, rule parameters, standardisation statistics, features, traces) in
OUTDIR/arrays_<set>/<item>_<sha1 of key>.npz, which also stores the key. Work proceeds in phases: pairs; independent
units in a process pool (a fresh process per unit); e3/f3 in this process with the Trainer's worker pool; transfers.
A rerun skips every key on record; a unit whose input is not on record yet is listed and left for a later run
(exit status 3); a unit whose input failed is recorded as failed. --quick cuts rosters and iteration limits."""
import argparse, hashlib, json, resource, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
import numpy as np
import study
from fem import Problem
from run_x1 import make_flow
from rules import Trainer, NetTrainer, lattice, standardise, design, mlp_init, mlp_forward, pack, apply_linear, apply_net

HERE = Path(__file__).resolve().parent
S53_PAIR = (0.6068641230167042, 1 / 128)
FLOWS2 = [("planar", f, m, k) for f in "SP" for m, k in ((1.1, 1.75), (1.6, 2.25))] + [("layer", 4., 1.5)]
CASES3 = [(("brick", f, m, k), nu) for f in "SP" for m, k, nu in ((1.1, 1.75, .06), (1.6, 2.25, .035))]
CASE_KEYS = ("flow", "nu", "grid", "cells", "unknowns", "floors", "peclet", "SH", "pair", "pair_scores")
FROZEN = ("PROTOCOL.md", "protocol.sha256", "fem.py", "flows.py", "study.py", "rules.py", "run_x1.py", "tests.py")


def config(which, quick):
    if which == "2d":
        c = dict(cases=[(f, nu) for f in FLOWS2 for nu in (.05, .0125)], a=(8, 16, 32, 64), it_a=400,
                 lams=(1e-3, 1e-2, 1e-1), c_from=(8, 16, 32, 64), K=(3, 5, 9), train=(12, 16, 24), start_n=16,
                 score_d=(16, 32, 48, 64), score_e2=(32, 48), e1=(8, 16, 32, 64), e3=(16, 32), it_d=300, it_e=300,
                 it_f=500, seeds=(0, 1, 2), cal=40, items="abcdef")
        if quick:
            c.update(cases=c["cases"][:1], a=(8, 16), it_a=20, lams=(1e-2,), c_from=(8, 16), K=(3,), train=(8, 12),
                     start_n=8, score_d=(8, 16), score_e2=(16,), e1=(8,), e3=(8, 16), it_d=20, it_e=20, it_f=20,
                     seeds=(0,), cal=10)
    elif which == "3d":
        c = dict(cases=CASES3, a=(5, 8, 10), it_a=300, lams=(), c_from=(5,), e1=(5, 8), e3=(5, 8), it_e=300,
                 cal=40, items="ace")
        if quick:
            c.update(cases=CASES3[:1], a=(4,), it_a=10, c_from=(4,), e1=(4,), e3=(4, 5), it_e=10, cal=5)
    else:
        from experiment import TEST                                  # brick3d roster (on sys.path via study)
        pos = [(("brick",) + tuple(f[:3]), f[3], tuple(g)) for f, g in TEST]
        c = dict(positions=pos + [(f, nu, tuple(2 * n for n in g)) for f, nu, g in pos], nperm=20, cal=40)
        if quick:
            c.update(positions=pos[:2], nperm=3, cal=5)
    return c


# ----------------------------------------------------------------------------------------------- helpers
def kjson(*parts):
    return json.dumps(list(parts))


def pair_key(flow, nu, grid):
    return kjson("pair", flow, nu, list(grid))


def problem(flow, nu, grid):
    grid = tuple(grid)
    return Problem(make_flow(flow, nu), nu, grid, error_order=6 if len(grid) == 3 and max(grid) > 16 else 8)


def uniform(prob, pair):
    return np.tile(np.asarray(pair, float), (prob.ne, 1))


def scored(sc):
    """Score dictionary of a successful Trainer evaluation (the Trainer records no F)."""
    return dict(sc, F=study.objective(sc))


def entry(label, case, scores, **extra):
    return dict(label=label, case=case, scores=scores, **extra)


def calibrate_logged(prob, maxiter):
    """study.calibrate on one problem, recording start, iterations, evaluations and message of each start."""
    runs, orig = [], study.minimize

    def logged(fun, x0, **kw):
        run = dict(start=np.exp(x0).tolist())
        runs.append(run)
        try:
            r = orig(fun, x0, **kw)
        except ArithmeticError as err:
            run["failure"] = str(err)
            raise
        run.update(end=np.exp(r.x).tolist(), F=float(r.fun), iterations=int(r.nit), evaluations=int(r.nfev),
                   message=str(r.message))
        return r

    study.minimize = logged
    try:
        pair, _ = study.calibrate([prob], maxiter=maxiter)
    finally:
        study.minimize = orig
    for run in runs:
        run["start_scores"] = study.evaluate(prob, uniform(prob, run["start"]))[1]
        if "end" in run:
            run["end_scores"] = study.evaluate(prob, uniform(prob, run["end"]))[1]
    return pair, runs


def sh_features(case):
    prob = problem(case["flow"], case["nu"], case["grid"])
    z, sh = study.evaluate(prob, uniform(prob, (1, 1)))
    if z is None:
        raise ArithmeticError(f"SH solve failed on {case['grid']}: {sh['failure']}")
    return prob, z, study.cell_features(prob, z)


def _given(prob, A):
    return prob, A


def joint(builders, p0, maxiter, workers, net):
    """Rule parameters minimising the mean objective of the builders' problems; scores of start and end per case."""
    tr = NetTrainer(builders, p0, workers) if net else Trainer(builders, workers)
    flat = pack if net else (lambda p: p)
    trace = []
    try:
        F0 = tr(flat(p0), grad=False)
        s0 = {k: scored(v) for k, v in tr.last.items()}
        p1, info = tr.fit(p0, maxiter=maxiter, trace=trace)
        F1 = tr(flat(p1), grad=False)
        s1 = {k: scored(v) for k, v in tr.last.items()}
        logm = {k: np.clip(mlp_forward(p1, tr.A[k])[0], *study.BOUNDS) if net else tr.fields(p1)[k] for k in tr.keys}
    finally:
        tr.close()
    return p1, dict(info, objective_start=F0, objective_end=F1), s0, s1, logm, np.array(trace)


# ----------------------------------------------------------------------------------------------- units
def run_pair(u, inp):
    prob = problem(u["flow"], u["nu"], u["grid"])
    _, sh = study.evaluate(prob, uniform(prob, (1, 1)))
    pair, runs = calibrate_logged(prob, inp["cal"])
    _, ps = study.evaluate(prob, uniform(prob, pair))
    return dict(cells=prob.ne, unknowns=prob.nfree, floors=prob.floors(), peclet=prob.peclet(), SH=sh,
                pair=pair.tolist(), pair_scores=ps, calibration=dict(maxiter=inp["cal"], runs=runs)), {}


def run_oracle(u, inp):
    case, lam = inp["case"], u.get("lam", 0.)
    prob = problem(case["flow"], case["nu"], case["grid"])
    start = case["pair"] if u["start"] == "pair" else [1., 1.]
    _, s0 = study.evaluate(prob, uniform(prob, start))
    trace = []
    m, _, end = study.oracle(prob, np.asarray(start), maxiter=inp["maxiter"], smooth=lam, trace=trace)
    lm = np.log(m)
    if lam:
        nb = study.neighbours(prob)
        end["penalty"] = lam / prob.ne * float(((lm[nb[:, 0]] - lm[nb[:, 1]]) ** 2).sum())
        if "F" in end:
            end["F_penalised"] = end["F"] + end["penalty"]
    rec = dict(start_pair=list(start), maxiter=inp["maxiter"], optimisation=dict(
        {k: end.pop(k) for k in ("iterations_opt", "evaluations", "message", "at_bound", "log_mean", "log_std",
                                 "penalty") if k in end}),
               scored=[entry("start", case, s0), entry("end", case, end)])
    return rec, dict(logm=lm, trace=np.array([[t[k] for k in ("f", "u", "p", "d", "H1")] for t in trace]))


def run_transfer(u, inp):
    case, src = inp["case"], inp["source"]
    with np.load(inp["npz"]) as f:
        logm = f["logm"]
    prob = problem(case["flow"], case["nu"], case["grid"])
    _, sc = study.evaluate(prob, np.exp(study.prolong(logm, src["grid"])))
    return dict(source_key=src["key"], source_npz=Path(inp["npz"]).name,
                scored=[entry("source_end", src["case"], src["end"]), entry("transfer", case, sc)]), {}


def run_lattice(u, inp):
    K, start = u["K"], np.log(inp["start_pair"])
    if not inp["train"]:
        raise ArithmeticError(f"no training case is usable: {inp['dropped']}")
    probs = {c["key"]: problem(c["flow"], c["nu"], c["grid"]) for c in inp["train"]}
    builders = {k: partial(_given, p, lattice(p, K)) for k, p in probs.items()}
    theta0 = np.tile(start, (K ** 2, 1))
    theta, info, s0, s1, logm, trace = joint(builders, theta0, inp["maxiter"], 1, False)
    out = [e for c in inp["train"] for e in (entry("train_start", c, s0[c["key"]]), entry("train_end", c, s1[c["key"]]))]
    arrays = dict(theta=theta, theta0=theta0, trace=trace, **{f"logm_train_{c['grid'][0]}": logm[c["key"]]
                                                               for c in inp["train"]})
    for c in inp["score"]:
        prob = problem(c["flow"], c["nu"], c["grid"])
        A = lattice(prob, K)
        out += [entry("start", c, study.evaluate(prob, uniform(prob, inp["start_pair"]))[1]),
                entry("end", c, study.evaluate(prob, apply_linear(A, theta))[1])]
        arrays[f"logm_score_{c['grid'][0]}"] = np.log(apply_linear(A, theta))
    return dict(start_pair=list(inp["start_pair"]), maxiter=inp["maxiter"], optimisation=info,
                dropped=inp.get("dropped", []), scored=out), arrays


def run_rule(u, inp):
    """Affine rule (u['net'] False) or tanh network on the 22 diagnostics of the SH solution."""
    net, start = u["net"], np.log(inp["start_pair"])
    prep, dropped = {}, list(inp.get("dropped", []))
    for c in inp["train"]:
        try:
            prep[c["key"]] = sh_features(c)
        except ArithmeticError as err:                   # dropped and counted, as in X4
            dropped.append(dict(key=c["key"], failure=str(err)))
    if not prep:
        raise ArithmeticError(f"no training case is usable: {dropped}")
    train = [c for c in inp["train"] if c["key"] in prep]
    mu, scale = standardise([X for _, _, X in prep.values()])
    inputs = (lambda X: (X - mu) / scale) if net else (lambda X: design(X, (mu, scale)))
    if net:
        p0 = mlp_init(22, 16, np.random.default_rng(u["seed"]), start)
    else:
        p0 = np.zeros((23, 2))
        p0[0] = start
    builders = {k: partial(_given, prob, inputs(X)) for k, (prob, _, X) in prep.items()}
    p1, info, s0, s1, logm, trace = joint(builders, p0, inp["maxiter"], inp.get("workers", 1), net)
    out = [e for c in train for e in (entry("train_start", c, s0[c["key"]]), entry("train_end", c, s1[c["key"]]))]
    params = {f"par_{i}": p for i, p in enumerate(p1)} if net else dict(theta=p1)
    arrays = dict(stats_mean=mu, stats_scale=scale, trace=np.array(trace), case_keys=np.array(list(prep)), **params)
    arrays.update({f"logm_train_{i}": logm[k] for i, k in enumerate(prep)})
    arrays.update({f"features_train_{i}": X for i, (_, _, X) in enumerate(prep.values())})
    for i, c in enumerate(inp.get("score", [])):
        try:
            prob, z, X = sh_features(c)
        except ArithmeticError as err:
            out.append(entry("end", c, dict(failure=str(err))))
            continue
        m = apply_net(p1, inputs(X)) if net else apply_linear(inputs(X), p1)
        out += [entry("start", c, study.evaluate(prob, uniform(prob, inp["start_pair"]))[1]),
                entry("end", c, study.evaluate(prob, m, z)[1])]
        arrays[f"logm_score_{i}"] = np.log(m)
    return dict(start_pair=list(inp["start_pair"]), maxiter=inp["maxiter"], optimisation=info, dropped=dropped,
                scored=out), arrays


def run_perm(u, inp):
    model = json.loads((HERE.parent / "brick3d/results/model.json").read_text())
    prob = problem(u["flow"], u["nu"], u["grid"])
    zsh, sh = study.evaluate(prob, uniform(prob, (1, 1)))
    if zsh is None:
        raise ArithmeticError(f"SH solve failed: {sh['failure']}")
    pair, runs = calibrate_logged(prob, inp["cal"])
    _, ps = study.evaluate(prob, uniform(prob, pair))
    case = dict(flow=u["flow"], nu=u["nu"], grid=u["grid"], cells=prob.ne, unknowns=prob.nfree, floors=prob.floors(),
                peclet=prob.peclet(), SH=sh, pair=pair.tolist(), pair_scores=ps)
    X = study.cell_features(prob, zsh)
    m = study.predict_ridge(model, X)
    gm = np.exp(np.log(m).mean(0))
    perms = np.array([np.random.Generator(np.random.PCG64(s)).permutation(prob.ne) for s in range(inp["nperm"])])
    out = [entry("SH", case, sh), entry("pair", case, ps),
           entry("pair_S53", case, study.evaluate(prob, uniform(prob, S53_PAIR), zsh)[1]),
           entry("learned", case, study.evaluate(prob, m, zsh)[1], gm=gm.tolist(), min=m.min(0).tolist(),
                 max=m.max(0).tolist()),
           entry("gm", case, study.evaluate(prob, uniform(prob, gm), zsh)[1])]
    out += [entry(f"perm_{s}", case, study.evaluate(prob, m[idx], zsh)[1], seed=s) for s, idx in enumerate(perms)]
    return dict(calibration=dict(maxiter=inp["cal"], runs=runs), scored=out), dict(logm=np.log(m), features=X,
                                                                                  permutations=perms)


FUNCS = dict(pair=run_pair, oracle=run_oracle, transfer=run_transfer, lattice=run_lattice, rule=run_rule,
             perm=run_perm)


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def execute(fn, unit, inp, adir):
    """Run one unit; exceptions inside the unit become a failure record. Arrays are written before the record."""
    t0, c0 = time.time(), time.process_time()
    try:
        rec, arrays = FUNCS[fn](unit, inp)
    except Exception as err:
        rec, arrays = dict(failure=f"{type(err).__name__}: {err}", traceback=traceback.format_exc(limit=-4)), {}
    rec = dict(unit, **rec)
    if arrays:
        path = Path(adir) / f"{unit['item']}_{hashlib.sha1(unit['key'].encode()).hexdigest()[:16]}.npz"
        np.savez_compressed(path, key=np.array(unit["key"]), **arrays)
        rec["npz"] = path.name
    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    rec.update(seconds=time.time() - t0, cpu_seconds=time.process_time() - c0 + ch.ru_utime + ch.ru_stime,
               max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, max_rss_children_mb=ch.ru_maxrss / 1024)
    return rec


# ----------------------------------------------------------------------------------------------- driver
class Run:
    def __init__(self, out, which, workers):
        self.which, self.workers = which, workers
        self.path = out / f"{which}.jsonl"
        self.adir = out / f"arrays_{which}"
        self.adir.mkdir(parents=True, exist_ok=True)
        self.recs = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.recs[r["key"]] = r
        self.missing = []

    def sink(self, rec):
        with self.path.open("a") as fh:
            fh.write(json.dumps(rec, default=_json) + "\n")
            fh.flush()
        self.recs[rec["key"]] = rec
        print(f"{len(self.recs):5d} {rec['key']} {'FAILED ' + rec['failure'] if 'failure' in rec else 'ok'} "
              f"{rec.get('seconds', 0):.1f}s", flush=True)

    def todo(self, jobs):
        return [j for j in jobs if j[1]["key"] not in self.recs]

    def pool(self, jobs):
        jobs = self.todo(jobs)
        if not jobs:
            return
        print(f"--- {len(jobs)} units in a pool of {self.workers}", flush=True)
        with ProcessPoolExecutor(self.workers, max_tasks_per_child=1) as pool:
            futs = {pool.submit(execute, fn, u, inp, self.adir): u for fn, u, inp in jobs}
            for f in as_completed(futs):
                try:
                    self.sink(f.result())
                except Exception as err:          # the worker died: nothing is recorded, a rerun retries the unit
                    print(f"LOST {futs[f]['key']}: {err!r}", file=sys.stderr, flush=True)

    def here(self, jobs):
        for fn, u, inp in self.todo(jobs):
            print(f"--- {u['key']} in this process, {inp.get('workers', 1)} Trainer workers", flush=True)
            self.sink(execute(fn, u, inp, self.adir))

    def case(self, flow, nu, n, d):
        """Case information from the pair record; Missing or Failed if it is not usable."""
        k = pair_key(flow, nu, [n] * d)
        r = self.recs.get(k)
        if r is None:
            raise Missing(k)
        if "failure" in r:
            raise Failed(k)
        return dict({x: r[x] for x in CASE_KEYS}, key=k)

    def cases(self, flow, nu, ns, d):
        """Case information of several meshes; meshes whose pair failed are dropped and listed."""
        got, dropped = [], []
        for n in ns:
            try:
                got.append(self.case(flow, nu, n, d))
            except Failed as err:
                dropped.append(dict(key=str(err), failure="pair failed"))
        return got, dropped

    def gather(self, specs):
        """specs: (fn, unit, builder) with builder() -> input dict; dependency problems are resolved here."""
        jobs = []
        for fn, u, build in specs:
            if u["key"] in self.recs:
                continue
            try:
                jobs.append((fn, u, build()))
            except Missing as m:
                self.missing.append((u["key"], str(m)))
            except Failed as f:
                self.sink(dict(u, failure=f"input failed: {f}"))
        return jobs


class Missing(Exception):
    pass


class Failed(Exception):
    pass


def unit(item, *parts, **fields):
    return dict(key=kjson(item, *parts), item=item, **fields)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", required=True, choices=["2d", "3d", "perm3d"])
    ap.add_argument("--items", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-n", type=int, default=None,
                    help="schedule only the single-mesh units (items a, b, c sources, e1, f1) with at most this many "
                         "cells per side; a later call without the option runs the rest. Keys, settings and results "
                         "of every unit are unchanged; only the order in which units are computed differs.")
    a = ap.parse_args()
    cfg = config(a.set, a.quick)
    if a.max_n:
        for k in ("a", "c_from", "e1"):
            cfg[k] = tuple(n for n in cfg[k] if n <= a.max_n)
    a.out.mkdir(parents=True, exist_ok=True)
    run = Run(a.out, a.set, a.workers)
    prov = a.out / f"provenance_{a.set}.jsonl"
    with prov.open("a") as fh:
        fh.write(json.dumps(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), argv=sys.argv, config=cfg, digests={
            f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FROZEN})) + "\n")

    if a.set == "perm3d":
        run.pool([("perm", dict(key=kjson("perm", f, nu, list(g)), item="perm", flow=f, nu=nu, grid=list(g)),
                   dict(cal=cfg["cal"], nperm=cfg["nperm"])) for f, nu, g in cfg["positions"]])
        return finish(run)

    d = 2 if a.set == "2d" else 3
    items = set(a.items.split(",")) if a.items else set(cfg["items"])
    if not items <= set(cfg["items"]):
        ap.error(f"items of --set {a.set}: {','.join(cfg['items'])}")
    need = set()
    if items & set("ab"):
        need |= set(cfg["a"])
    if "c" in items:
        need |= set(cfg["c_from"]) | {2 * n for n in cfg["c_from"]}
    if "d" in items:
        need |= set(cfg["train"]) | set(cfg["score_d"]) | {cfg["start_n"]}
    if items & set("ef"):
        need |= set(cfg["e1"]) | set(cfg["e3"])
        if d == 2:
            need |= set(cfg["train"]) | set(cfg["score_e2"]) | {cfg["start_n"]}
    run.pool([("pair", dict(key=pair_key(f, nu, [n] * d), item="pair", flow=f, nu=nu, grid=[n] * d), dict(cal=cfg["cal"]))
              for f, nu in cfg["cases"] for n in sorted(need, reverse=True)])

    C = lambda f, nu, n: run.case(f, nu, n, d)

    def several(f, nu, train, score, start_n, maxiter):
        tr, dt = run.cases(f, nu, train, d)
        sc, ds = run.cases(f, nu, score, d)
        return dict(train=tr, score=sc, dropped=dt + ds, start_pair=C(f, nu, start_n)["pair"], maxiter=maxiter)
    specs = []
    for f, nu in cfg["cases"]:
        for n in cfg["a"]:
            for start in ("pair", "SH"):
                if "a" in items:
                    specs.append(("oracle", unit("a", f, nu, [n] * d, start, flow=f, nu=nu, grid=[n] * d, start=start),
                                  lambda f=f, nu=nu, n=n: dict(case=C(f, nu, n), maxiter=cfg["it_a"])))
                for lam in cfg["lams"] if "b" in items else ():
                    specs.append(("oracle", unit("b", f, nu, [n] * d, start, lam, flow=f, nu=nu, grid=[n] * d,
                                                 start=start, lam=lam),
                                  lambda f=f, nu=nu, n=n: dict(case=C(f, nu, n), maxiter=cfg["it_a"])))
        for K in cfg["K"] if "d" in items else ():
            specs.append(("lattice", unit("d", f, nu, K, flow=f, nu=nu, K=K), partial(
                several, f, nu, cfg["train"], cfg["score_d"], cfg["start_n"], cfg["it_d"])))
        for net, it in ((False, "e"), (True, "f")):
            if it not in items:
                continue
            maxiter = cfg["it_f"] if net else cfg["it_e"]
            for seed in cfg["seeds"] if net else (None,):
                sd = dict(net=net, seed=seed) if net else dict(net=net)
                tail = [seed] if net else []
                for n in cfg["e1"]:
                    specs.append(("rule", unit(it + "1", f, nu, [n] * d, *tail, flow=f, nu=nu, grid=[n] * d, **sd),
                                  partial(several, f, nu, [n], [], n, maxiter)))
                if d == 2:
                    specs.append(("rule", unit(it + "2", f, nu, *tail, flow=f, nu=nu, **sd), partial(
                        several, f, nu, cfg["train"], cfg["score_e2"], cfg["start_n"], maxiter)))
    specs.sort(key=lambda s: -max(s[1].get("grid", [10 ** 6])))      # joint units and fine meshes first
    run.pool(run.gather(specs))

    big = []
    for net, it in ((False, "e"), (True, "f")):
        if it in items:
            for seed in cfg["seeds"] if net else (None,):
                def build(net=net):
                    got = [run.cases(f, nu, cfg["e3"], d) for f, nu in cfg["cases"]]
                    train = [c for tr, _ in got for c in tr]
                    if not train:
                        raise Failed("every pair of the roster")
                    return dict(train=train, dropped=[x for _, dr in got for x in dr], maxiter=cfg["it_f"] if net else
                                cfg["it_e"], start_pair=np.exp(np.mean([np.log(c["pair"]) for c in train], 0)).tolist(),
                                workers=run.workers)
                sd = dict(net=net, seed=seed) if net else dict(net=net)
                big.append(("rule", unit(it + "3", *([seed] if net else []), **sd), build))
    run.here(run.gather(big))

    if "c" in items:
        specs = []
        for k, r in list(run.recs.items()):
            if r["item"] in "ab" and r["grid"][0] in cfg["c_from"]:
                def build(r=r):
                    if "failure" in r:
                        raise Failed(r["key"])
                    return dict(source=dict(key=r["key"], grid=r["grid"], case=r["scored"][1]["case"],
                                            end=r["scored"][1]["scores"]),
                                npz=str(run.adir / r["npz"]), case=C(r["flow"], r["nu"], 2 * r["grid"][0]))
                specs.append(("transfer", dict(key=kjson("c", *json.loads(k)), item="c", source=k, flow=r["flow"],
                                               nu=r["nu"], grid=[2 * n for n in r["grid"]]), build))
        expected = len(cfg["cases"]) * len(cfg["c_from"]) * 2 * (1 + len(cfg["lams"]))
        have = sum(1 for r in run.recs.values() if r["item"] in "ab" and r["grid"][0] in cfg["c_from"])
        if have < expected:
            run.missing.append(("c", f"only {have} of {expected} source fields of a/b are on record"))
        run.pool(run.gather(specs))
    return finish(run)


def finish(run):
    failed = sum("failure" in r for r in run.recs.values())
    print(f"=== {len(run.recs)} records, {failed} failed, {len(run.missing)} units waiting for inputs", flush=True)
    for k, why in run.missing:
        print(f"MISSING {k}: needs {why}", flush=True)
    return 3 if run.missing else 0


if __name__ == "__main__":
    sys.exit(main())
