"""Score a coefficient rule on the test roster of the article and print the scorecard of its rules.

  python3 score_rule.py RULE [--groups i ii iii cavity] [--max-n N] [--workers W] [--out DIR]
                             [--recompute-comparators] [--study-starts] [--fresh SEED COUNT]
                             [--results DIR] [--name NAME]
  python3 score_rule.py --list-training

RULE is one of
  * a stored model (.npz as written by run_x4.py, or .json with the same keys):
      ridge   keys mean, scale, intercept, coef        (R1, R2; also the S53 ridge model.json)
      affine  keys theta, mean, scale                  (R3 and its learning-curve variants)
      network keys x, mean, scale                      (R4: 22-16-16-2 tanh network)
      pair    key  pair                                (a uniform pair, e.g. family_pair.npz)
  * a Python file defining  rule(features, problem) -> array (cells, 2)  of multipliers (c_M, c_C).

Contract of a Python rule
  features  study.cell_features(problem, z_SH): the 22 dimensionless (arcsinh-transformed) diagnostics of the
            default (SH) solution, one row per cell, cells in the order of the mesh.
  problem   a read-only view of the case (RuleView): the mesh (d, grid, hx, h, box, lo, ne, xn, conn) and the
            viscosity nu. Nothing else of the fem.Problem is reachable through it: the exact solution (on the
            cavity: the fine-mesh reference), the forcing, the boundary data, the solves, the error norms and the
            floors are not, and reading any other attribute raises AttributeError.
  output    positive multipliers of the SH parameters tau_M and tau_C, shape (cells, 2). Values outside the box
            [1/128, 4] are clipped as in the study, m = exp(clip(log m, log(1/128), log 4)); values inside are used
            unchanged. A field with a wrong shape or a non-finite or non-positive entry is a failure of the rule on
            that case (recorded, counted, no solve).
  If the default solve of a case fails, the rule cannot be applied: its arms are recorded as failed and counted.
  The default solve is part of the rule: its time is reported with the rule.

For every selected case: the errors of the comparators (default SH, the untuned coth law, the family pair fitted
on the training flows, the per-case pair) are taken from the stored test records (recomputed only with
--recompute-comparators, which solves them with the three starts of the study as the records were); the default
solve is repeated (its features feed the rule; its errors are compared with the record); the rule's field, its
casewise geometric-mean replacement and five random cell permutations (PCG64 seeds 0-4) are solved. Cases: groups
i, ii, iii are the 40 two-dimensional test cases of run_x4.py; 'cavity' the 9 cavity cases of run_x7.py, scored
with the exact composite error integrals against the coth reference (primary) and the ST reference.

Starts of the rule's own solves (the default solve, the rule, its replacement and its permutations):
  default         deployable: Newton from the zero start; on failure, continuation in the log multipliers from the
                  default pair (1, 1), whose solve is started from zero only (4, then 16 steps). No solve uses the
                  exact solution. A case whose rule solve fails under these starts is a failed case.
  --study-starts  the three starts of the study, of which the second uses the exact solution; reproduces the
                  records of the article.

--fresh SEED COUNT scores the rule on COUNT flows of the families S and P drawn with numpy's default_rng(SEED)
instead of the test roster (see fresh_roster); these cases have no records, and SH, coth and the family pair are
solved on the spot with the three starts of the study. --list-training prints the training and validation roster
of run_x4.py and exits.

Output: DIR/score.jsonl (one JSON line per case, resumable), DIR/rule.json (identity of the rule, start mode and
roster; a DIR holding another rule or mode is refused), DIR/scorecard.json and DIR/scorecard.md; the scorecard is
also printed."""
import argparse, hashlib, importlib.util, json, multiprocessing, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from study import BOUNDS, calibrate, evaluate, cell_features, objective  # noqa: E402
import run_x4                                                               # noqa: E402
import run_x7                                                               # noqa: E402
from analyze_x4 import compare                                              # noqa: E402

Q = ("u", "p", "d", "H1")
GROUPS2 = ("i", "ii", "iii")
REFS7 = run_x7.REF_LAWS                       # ("coth", "ST"): primary and second cavity reference
CAV = run_x7.FULL                             # cavity roster: viscosities and meshes of the confirmatory run
LIM4 = run_x4.FULL
COMPARATORS = ("SH", "coth", "family_pair", "percase_pair")
STARTS = dict(
    deployable="deployable starts: the zero start, then continuation in the log multipliers from the default pair "
               "(1, 1) started from zero; no solve uses the exact solution",
    study="the three starts of the study, of which the second uses the exact solution; reproduces the records of "
          "the article")


# ============================================================================= what a rule may see
class RuleView:
    """Read-only view of a case for a rule: the mesh and the viscosity, nothing that reaches the exact solution.

    d      dimension                      grid   cells per direction          ne    number of cells
    hx     cell edge lengths (d,)         h      cell length (prod hx)^(1/d)  box   edge lengths of the domain
    lo     cell origins (ne, d)           xn     node coordinates (nodes, d)  conn  nodes of each cell (ne, 2^d)
    nu     viscosity
    Arrays are copies that cannot be written to. Any other attribute raises AttributeError."""
    FIELDS = ("d", "grid", "ne", "hx", "h", "box", "lo", "xn", "conn", "nu")

    def __init__(self, prob):
        for k in self.FIELDS:
            v = getattr(prob, k)
            if isinstance(v, np.ndarray):
                v = v.copy()
                v.flags.writeable = False
            object.__setattr__(self, k, v)

    def __getattr__(self, name):
        raise AttributeError(f"'{name}' is not available to a rule: the exact solution is not available to a rule "
                             "(nor the forcing, the boundary data, the solves, the error norms or the floors); "
                             f"a rule may read {', '.join(self.FIELDS)}")

    def __setattr__(self, name, value):
        raise AttributeError("the view of the case given to a rule is read-only")


# ============================================================================= solves of the rule
def deployable_solve(prob, m, info=None):
    """Newton from the zero start; on failure, continuation in the log multipliers from the default pair (1, 1),
    whose solve starts from zero (4, then 16 steps). The branch of fem.Problem.robust_solve without its starts from
    the interpolant of the exact solution; info["start"] records the branch that converged."""
    try:
        z = prob.solve(m, None, info=info)
        if info is not None:
            info["start"] = "zero"
        return z
    except ArithmeticError as err:
        first = err
    ones = np.ones((prob.ne, 2))
    if np.all(m == 1.):
        raise ArithmeticError(f"zero start failed: {first}")
    try:
        z1 = prob.solve(ones)
    except ArithmeticError as err:
        raise ArithmeticError(f"zero start failed ({first}); default pair from zero failed ({err})")
    for steps in (4, 16):
        try:
            z = z1
            for k in range(1, steps + 1):
                z = prob.solve(np.exp(np.log(m) * k / steps), z, info=info)
            if info is not None:
                info["start"] = f"continuation{steps}"
            return z
        except ArithmeticError as err:
            last = err
    raise ArithmeticError(f"zero start failed ({first}); continuation failed ({last})")


def solve_eval(prob, m, mode):
    """study.evaluate with the starts of the mode: (z, record) or (None, failure record)."""
    if mode == "study":
        return evaluate(prob, m)
    info = {}
    try:
        z = deployable_solve(prob, m, info)
        sc = prob.scores(z)
        return z, dict(**sc, F=objective(sc), **info)
    except ArithmeticError as err:
        return None, dict(failure=str(err))


def scored(prob, m, mode):
    """run_x4.scored with the starts of the mode."""
    t = time.time()
    _, r = solve_eval(prob, m, mode)
    return dict(r, seconds=time.time() - t)


def run_arm7(ps, probs, m, ref_obs, nu, mode):
    """run_x7.run_arm with the starts of the mode."""
    if mode == "study":
        return run_x7.run_arm("", ps, probs, m, ref_obs, nu)
    t = time.process_time()
    info = {}
    try:
        z = deployable_solve(ps, m, info)
    except ArithmeticError as err:
        return None, dict(failure=str(err), cpu_s=time.process_time() - t)
    rec = dict(iterations=info.get("iterations"), residual=info.get("residual"), start=info.get("start"),
               cpu_s=time.process_time() - t)
    try:
        vs, obs = run_x7.score_all(probs, z, ref_obs, ps.hx, nu)
    except ArithmeticError as err:
        return z, dict(rec, failure="scores: " + str(err))
    return z, dict(rec, vs=vs, observables=obs)


# ============================================================================= rules
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rule(path):
    """Returns (kind, callable(features, problem) -> multipliers)."""
    path = Path(path)
    if path.suffix == ".py":
        spec = importlib.util.spec_from_file_location(f"user_rule_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not callable(getattr(mod, "rule", None)):
            raise SystemExit(f"{path} defines no function rule(features, problem)")
        return "python", mod.rule
    if path.suffix == ".npz":
        par = dict(np.load(path))
    elif path.suffix == ".json":
        par = {k: np.asarray(v, float) for k, v in json.loads(path.read_text()).items()
               if k in ("mean", "scale", "intercept", "coef", "theta", "x", "pair")}
    else:
        raise SystemExit(f"{path}: a rule is a .py, .npz or .json file")
    if "coef" in par:
        kind = "ridge"
    elif "theta" in par:
        kind = "linear"
    elif "x" in par:
        kind = "net"
    elif "pair" in par:
        pair = np.asarray(par["pair"], float).ravel()
        return "pair", lambda X, prob: np.ones((len(X), 2)) * pair
    else:
        raise SystemExit(f"{path}: not a stored model (keys {sorted(par)})")
    return kind, lambda X, prob: run_x4.field_of(kind, par, X)      # the implementation of the test stage


def clip_field(m, ne):
    """The rule's multipliers as used: checked, then clipped to the box exactly as the study clips log multipliers."""
    m = np.array(m, float)
    if m.shape != (ne, 2):
        raise ValueError(f"rule returned shape {m.shape}, expected ({ne}, 2)")
    if not (np.isfinite(m).all() and (m > 0).all()):
        raise ValueError("rule returned a non-finite or non-positive multiplier")
    lm = np.log(m)
    out = (lm < BOUNDS[0]) | (lm > BOUNDS[1])
    return np.where(out, np.exp(np.clip(lm, *BOUNDS)), m)


def field_stats(m):
    lm = np.log(m)
    return dict(gm=np.exp(lm.mean(0)).tolist(), log_std=lm.std(0).tolist(), min=m.min(0).tolist(),
                max=m.max(0).tolist(),
                at_bound=np.mean((lm <= BOUNDS[0] + 1e-9) | (lm >= BOUNDS[1] - 1e-9), 0).tolist())


def rule_fields(m):
    """The rule's field, its casewise geometric-mean replacement and its permutations (as in run_x4.test_case)."""
    lm = np.log(m)
    out = {"rule": m, "rule/gm": np.ones_like(m) * np.exp(lm.mean(0))}
    for s in run_x4.SEEDS_PERM:
        out[f"rule/perm{s}"] = np.random.default_rng(s).permutation(m, axis=0)
    return out


# ============================================================================= rosters
def roster(groups, max_n):
    cases = []
    if any(g in GROUPS2 for g in groups):
        for c in run_x4.index(run_x4.roster_2d(False)[2]):
            if c["group"] in groups and max(c["grid"]) <= max_n:
                cases.append(dict(c, set="x4", key=run_x4.key(c)))
    if "cavity" in groups:
        for u in run_x7.test_units(2, CAV):
            if u["kind"] == "case" and u["n"] <= max_n:
                cases.append(dict(u, set="x7", group="cavity", grid=[u["n"]] * 2))
    return cases


def flow_text(flow):
    if flow[0] == "planar":
        return f"{flow[1]}  m={flow[2]:g}  k={flow[3]:g}"
    return f"L  delta/nu={flow[1]:g}  k={flow[2]:g}"


def list_training():
    """The training and validation cases of run_x4.py (roster_2d), one line per case."""
    train, val, _ = run_x4.roster_2d(False)
    print(f"{'set':<6} {'flow: family and parameters':<27} {'viscosity':<11} grid")
    for c in train + val:
        print(f"{c['kind']:<6} {flow_text(c['flow']):<27} nu={c['nu']:<8g} {'x'.join(map(str, c['grid']))}")
    flows = {(c["flow"], c["nu"]) for c in train}
    print(f"{len(train)} training cases ({len(flows)} flows, each on {len(train) // len(flows)} meshes) and "
          f"{len(val)} validation cases (the network rule R4 was selected among three seeds on them)")


def fresh_ranges():
    """Ranges of the fresh draws: (m, k) span every planar flow of the training, validation and test rosters; the
    viscosities and meshes are those of the square-cell test cases of the planar flows (group i)."""
    tr, val, te = run_x4.roster_2d(False)
    pl = [c["flow"] for c in tr + val + te if c["flow"][0] == "planar"]
    gi = [c for c in te if c["group"] == "i"]
    return dict(m=(min(f[2] for f in pl), max(f[2] for f in pl)), k=(min(f[3] for f in pl), max(f[3] for f in pl)),
                nu=sorted({c["nu"] for c in gi}, reverse=True), n=sorted({c["grid"][0] for c in gi}))


def fresh_roster(seed, count, max_n):
    """COUNT flows drawn with default_rng(SEED): family S or P with probability 1/2, m and k uniform on the ranges
    of fresh_ranges (rounded to 4 decimals), viscosity and mesh uniform among those of group i with n <= max_n."""
    R = fresh_ranges()
    ns = [n for n in R["n"] if n <= max_n]
    if not ns:
        raise SystemExit(f"--fresh: no mesh of the test roster with n <= {max_n}")
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(count):
        fam = "SP"[rng.integers(2)]
        m, k = (round(float(rng.uniform(*R[q])), 4) for q in ("m", "k"))
        nu, n = R["nu"][rng.integers(len(R["nu"]))], ns[rng.integers(len(ns))]
        c = dict(set="fresh", group="fresh", flow=("planar", fam, m, k), nu=nu, grid=(n, n), index=i)
        cases.append(dict(c, key=json.dumps(["fresh", seed, i, list(c["flow"]), nu, [n, n]])))
    return cases


def stored_records(results):
    rec = {}
    for path in (results / "x4" / "2d" / "test.jsonl", results / "x7" / "2d" / "test.jsonl"):
        if path.exists():
            rec.update(run_x4.done_records(path))
    return rec


# ============================================================================= one case: test set of run_x4
def errors(arm):
    """Compact arm record: the four errors, start, iterations, time; or the failure."""
    if arm is None:
        return dict(failure="not on record")
    if "failure" in arm or not all(k in arm for k in Q):
        return dict(failure=arm.get("failure", "incomplete record"))
    return dict({k: arm[k] for k in Q}, start=arm.get("start"), iterations=arm.get("iterations"),
                seconds=arm.get("seconds", arm.get("cpu_s")))


def rel_diff(a, b):
    if "failure" in a or "failure" in b:
        return None if ("failure" in a) == ("failure" in b) else float("inf")
    return max(abs(a[k] - b[k]) / abs(b[k]) for k in Q)


def case_x4(c, rule, stored, recompute, results, mode):
    """A two-dimensional test case of run_x4.py or a fresh flow. Comparators that are recomputed (always on fresh
    flows) are solved with the three starts of the study, as in the records; the rule's solves use the mode."""
    prob = run_x4.problem(c)
    ones = np.ones((prob.ne, 2))
    t = time.time()
    z, sh = solve_eval(prob, ones, mode)
    sh["seconds"] = time.time() - t
    rec = dict(cells=prob.ne, default=errors(sh))
    old = stored.get(c["key"], {}).get("arms", {})
    if recompute or c["set"] == "fresh":
        fit = run_x4.done_records(results / "x4" / "2d" / "fit.jsonl")
        pair = np.array(fit["family_pair"]["pair"])
        arms = dict(SH=errors(sh) if mode == "study" else errors(run_x4.scored(prob, ones)),
                    coth=errors(run_x4.scored(run_x4.problem(c, "coth"), ones)),
                    family_pair=errors(run_x4.scored(prob, ones * pair)))
        if c["set"] != "fresh":                                # no per-case pair on fresh flows
            t = time.time()
            try:
                pc, _ = calibrate([prob], maxiter=LIM4["pair"])
                arms["percase_pair"] = dict(errors(run_x4.scored(prob, ones * pc)), pair=pc.tolist(),
                                            seconds_fit=time.time() - t)
            except ArithmeticError as err:
                arms["percase_pair"] = dict(failure=str(err))
        rec["comparators"] = "computed" if c["set"] == "fresh" else "recomputed"
    else:
        arms = {a: errors(old.get(a)) for a in COMPARATORS}
        rec["comparators"] = "stored"
    rec["default_vs_stored"] = rel_diff(errors(sh), errors(old.get("SH"))) if old else None
    rec["arms"] = arms
    if z is None:
        return finish_failed(rec, arms, "missing SH predictor (default solve failed)")
    t = time.time()
    try:
        m = clip_field(rule(cell_features(prob, z), RuleView(prob)), prob.ne)
    except Exception as err:
        rec["rule_error"] = traceback.format_exc()
        return finish_failed(rec, arms, f"rule: {err!r}")
    rec["seconds_rule"] = time.time() - t
    rec["field"] = field_stats(m)
    for name, f in rule_fields(m).items():
        arms[name] = errors(scored(prob, f, mode))
    return dict(rec, status="ok")


def finish_failed(rec, arms, why):
    for name in ["rule", "rule/gm"] + [f"rule/perm{s}" for s in run_x4.SEEDS_PERM]:
        arms[name] = dict(failure=why)
    return dict(rec, status="rule not applied", reason=why)


# ============================================================================= one case: cavity of run_x7
def cav_errors(rec_arm, z=None):
    """Per reference: exact composite errors, observables, wall share; or the failure."""
    if rec_arm is None:
        return {lw: dict(failure="not on record") for lw in REFS7}
    if "failure" in rec_arm or "vs" not in rec_arm:
        return {lw: dict(failure=rec_arm.get("failure", "incomplete record")) for lw in REFS7}
    out = {}
    for lw in REFS7:
        v = rec_arm["vs"][lw]
        e = v["exact"]
        out[lw] = dict({k: e[k] for k in Q}, start=rec_arm.get("start"), iterations=rec_arm.get("iterations"),
                       seconds=rec_arm.get("cpu_s"), wall_p=e["wall"]["p"]["all"],
                       obs={k: v["obs"][k] for k in ("lid_force_rel", "profiles_rel", "wall_p_rel")},
                       order8={k: v[k] for k in Q})
    return out


def case_x7(c, rule, stored, recompute, results, mode):
    sub = results / "x7" / "2d"
    nu, n = c["nu"], c["n"]
    grid = (n, n)
    refs = run_x7.load_refs(sub, nu)
    probs = {lw: run_x7.problem(R, nu, grid) for lw, R in refs.items()}
    for lw, pr in probs.items():
        run_x7.install_exact_rule(pr, refs[lw].grid)
    ref_obs = {lw: run_x7.observables(*R.nodal(), R.hx, nu) for lw, R in refs.items()}
    pA = probs[REFS7[0]]
    ones = np.ones((pA.ne, 2))
    run = lambda ps, m: run_x7.run_arm("", ps, probs, m, ref_obs, nu)          # comparators: starts of the study
    own = lambda ps, m: run_arm7(ps, probs, m, ref_obs, nu, mode)              # the rule's solves
    zSH, sh = own(pA, ones)
    rec = dict(cells=pA.ne, default=cav_errors(sh))
    old = stored.get(c["key"], {}).get("arms", {})
    if recompute:
        pair = np.array(np.load(sub.parents[1] / "x4" / "2d" / "models" / "family_pair.npz")["pair"], float)
        A = dict(SH=cav_errors(sh if mode == "study" else run(pA, ones)[1]),
                 coth=cav_errors(run(run_x7.problem(refs[REFS7[0]], nu, grid, "coth"), ones)[1]),
                 family_pair=cav_errors(run(pA, ones * pair)[1]))
        for lw, pr in probs.items():
            try:
                pc, _ = calibrate([pr], maxiter=CAV["pair"])
                A[f"percase_pair@{lw}"] = cav_errors(run(pr, ones * pc)[1])
            except ArithmeticError as err:
                A[f"percase_pair@{lw}"] = cav_errors(dict(failure=str(err)))
        rec["comparators"] = "recomputed"
    else:
        A = {a: cav_errors(old.get(a)) for a in ("SH", "coth", "family_pair", "percase_pair@coth", "percase_pair@ST")}
        rec["comparators"] = "stored"
    rec["default_vs_stored"] = max((rel_diff(cav_errors(sh)[lw], cav_errors(old.get("SH"))[lw]) or 0.)
                                   for lw in REFS7) if old else None
    # per reference: the comparators, the per-case pair being the one fitted against that reference
    by_ref = {lw: {a: A[a][lw] for a in ("SH", "coth", "family_pair")} for lw in REFS7}
    for lw in REFS7:
        by_ref[lw]["percase_pair"] = A[f"percase_pair@{lw}"][lw]
    rec["arms"], rec["arms_ST"] = by_ref[REFS7[0]], by_ref[REFS7[1]]
    if zSH is None:
        for arms in (rec["arms"], rec["arms_ST"]):
            finish_failed({}, arms, "missing SH predictor (default solve failed)")
        return dict(rec, status="rule not applied", reason="missing SH predictor (default solve failed)")
    t = time.time()
    try:
        m = clip_field(rule(cell_features(pA, zSH), RuleView(pA)), pA.ne)
    except Exception as err:
        rec["rule_error"] = traceback.format_exc()
        for arms in (rec["arms"], rec["arms_ST"]):
            finish_failed({}, arms, f"rule: {err!r}")
        return dict(rec, status="rule not applied", reason=f"rule: {err!r}")
    rec["seconds_rule"] = time.time() - t
    rec["field"] = field_stats(m)
    for name, f in rule_fields(m).items():
        e = cav_errors(own(pA, f)[1])
        rec["arms"][name], rec["arms_ST"][name] = e[REFS7[0]], e[REFS7[1]]
    return dict(rec, status="ok")


# ============================================================================= driver
def one(c, rule, stored, recompute, results, mode):
    t0 = time.time()
    base = {k: c[k] for k in ("key", "set", "group", "nu", "grid") if k in c}
    if c["set"] in ("x4", "fresh"):
        base["flow"] = c["flow"]
    base["starts"] = mode
    try:
        rec = (case_x7 if c["set"] == "x7" else case_x4)(c, rule, stored, recompute, results, mode)
    except Exception as err:                                   # unexpected errors stay on record
        rec = dict(status="error", error=repr(err), trace=traceback.format_exc())
    return dict(base, **rec, seconds_case=time.time() - t0)


_STATE = {}


def _one_forked(c):
    return one(c, *_STATE["args"])


def run_cases(cases, out, rule, stored, recompute, results, workers, mode):
    path = out / "score.jsonl"
    done = run_x4.done_records(path)
    todo = [c for c in cases if c["key"] not in done or done[c["key"]].get("status") == "error"]
    todo.sort(key=lambda c: -np.prod(c["grid"]))
    print(f"score: {len(todo)} cases to run, {len(cases) - len(todo)} on record", flush=True)
    if not todo:
        return
    args = (rule, stored, recompute, results, mode)
    with path.open("a") as fh:
        def write(i, rec):
            fh.write(json.dumps(rec, default=run_x7._json) + "\n")
            fh.flush()
            print("score", i + 1, len(todo), rec["key"], rec.get("status"), round(rec["seconds_case"], 1), flush=True)
        if workers <= 1:
            for i, c in enumerate(todo):
                write(i, one(c, *args))
        else:
            _STATE["args"] = args                                  # inherited by the forked workers
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
                futs = [pool.submit(_one_forked, c) for c in todo]
                for i, f in enumerate(as_completed(futs)):
                    write(i, f.result())


# ============================================================================= scorecard
def scopes(recs):
    """Scope name -> list of arm dictionaries (one per case)."""
    out = {}
    A = lambda r, k="arms": dict(r[k], _field=r.get("field", {}))
    for g in GROUPS2:
        S = [A(r) for r in recs if r.get("group") == g and "arms" in r]
        if S:
            out[g] = S
    S = [A(r) for r in recs if r.get("group") in GROUPS2 and "arms" in r]
    if len({r.get("group") for r in recs if r.get("group") in GROUPS2}) > 1:
        out["all 2D"] = S
    C = [r for r in recs if r.get("group") == "cavity" and "arms" in r]
    if C:
        out["cavity (coth ref.)"] = [A(r) for r in C]
        out["cavity (ST ref.)"] = [A(r, "arms_ST") for r in C]
    F = [A(r) for r in recs if r.get("group") == "fresh" and "arms" in r]
    if F:
        out["fresh"] = F
    return out


PERMS = [f"rule/perm{s}" for s in run_x4.SEEDS_PERM]
FIRST = (None, "given", "zero")           # starts that are not a fallback: the zero start (records: "given")


def card(S):
    """Paired comparisons of one scope (definitions of analyze_x4.compare and of the article), over the cases where
    the rule's own solve converged; the cases where it failed (or the rule was not applied) are counted."""
    conv = [x for x in S if "failure" not in x.get("rule", {"failure": 1})]
    pc = lambda a, b: compare([(x.get(a), x.get(b)) for x in conv])
    perm = lambda ref: compare([(x.get(p), x.get(ref)) for x in conv for p in PERMS])
    rows = {}
    for ref in COMPARATORS:
        rows[f"rule vs {ref}"] = pc("rule", ref)
    for ref in COMPARATORS:
        rows[f"replacement vs {ref}"] = pc("rule/gm", ref)
    for ref in ("family_pair", "SH"):
        rows[f"permutations vs {ref}"] = perm(ref)
    rows["rule vs replacement"] = pc("rule", "rule/gm")
    rows["rule vs permutations"] = compare([(x.get("rule"), x.get(p)) for x in conv for p in PERMS])
    arms = ["rule", "rule/gm"] + PERMS
    failed = {a: sum("failure" in x.get(a, {"failure": 1}) for x in S) for a in arms}
    failed.update({a: sum("failure" in x[a] for x in S if a in x) for a in COMPARATORS})
    fallback = {a: sum(x.get(a, {}).get("start") not in FIRST and "failure" not in x.get(a, {})
                       for x in S) for a in arms}
    comp_starts = {a: dict(interpolant=sum(x.get(a, {}).get("start") == "interpolant" for x in S),
                           continuation=sum(str(x.get(a, {}).get("start")).startswith("continuation") for x in S),
                           failed=failed[a], present=sum(a in x for x in S)) for a in COMPARATORS}
    uniform = sum(max(x.get("_field", {}).get("log_std", [1.])) < 1e-9 for x in conv)
    failed_cases = len(S) - len(conv)
    read = reading(rows)
    if failed_cases:
        read = f"incomplete ({failed_cases} of {len(S)} cases failed); " + read
    return dict(cases=len(S), converged_cases=len(conv), failed_cases=failed_cases, complete=not failed_cases,
                rows=rows, failed=failed, fallback=fallback, comparator_starts=comp_starts, uniform_fields=uniform,
                rule_solves=len(S) * len(arms), rule_failed=sum(failed[a] for a in arms),
                rule_fallback=sum(fallback.values()), reading=read)


TIE = 1.e-9           # a geometric mean within TIE of 1 is a tie (rounding), not a gain


def below(c):
    return bool(c.get("n")) and c["gm"]["u"] < 1 - TIE and c["gm"]["p"] < 1 - TIE


def reading(rows):
    gain = below(rows["rule vs family_pair"])
    place = below(rows["rule vs replacement"]) and below(rows["rule vs permutations"])
    g = "gain over the family pair" if gain else "no gain over the family pair"
    if gain and place:
        return g + "; gain is placement"
    if gain:
        return g + "; gain is not placement (the replacement or the permutations do as well)"
    return g + ("; the field's placement beats its replacement and permutations" if place else
                "; placement does not help")


CRITERION = ("'beats X' = paired geometric means of e_u and e_p over X both below 1 - 1e-9; 'gain is placement' "
             "only if the rule beats the family pair, its own geometric-mean replacement and its own permutations "
             "(all five per case pooled). Joint wins follow the article (strict inequalities): on a field that is "
             "uniform up to rounding they count rounding differences.")


def fmt_row(name, c):
    if not c.get("n"):
        return f"| {name} | 0 | - | - | - | - | - |"
    g = c["gm"]
    return (f"| {name} | {c['n']} | {g['u']:.3f} | {g['p']:.3f} | {g['d']:.3f} | "
            f"{c['wins_strict'][0]}/{c['wins_strict'][1]} | {c['wins_margin'][0]}/{c['wins_margin'][1]} |")


COMP_SOURCE = dict(stored="records of the article", recomputed="recomputed",
                   computed="computed here (fresh flows; no per-case pair)")


def markdown(sc, meta):
    L = [f"# Scorecard of {meta['name']}", "",
         f"Rule: {meta['file']} ({meta['kind']}, sha256 {meta['sha256'][:16]}); comparators: "
         f"{COMP_SOURCE[meta['comparators']]}, solved with the three starts of the study.",
         f"Starts of the rule's own solves (default solve, rule, replacement, permutations): {STARTS[meta['starts']]}.",
         f"Score: {'complete' if meta['complete'] else 'INCOMPLETE'} ({meta['failed_cases']} failed cases of "
         f"{meta['cases']})."]
    if meta.get("fresh"):
        f = meta["fresh"]
        L += [f"Fresh flows: seed {f['seed']}, {f['count']} cases; families S and P, m uniform on "
              f"[{f['ranges']['m'][0]:g}, {f['ranges']['m'][1]:g}], k uniform on [{f['ranges']['k'][0]:g}, "
              f"{f['ranges']['k'][1]:g}], viscosity among {', '.join(f'{v:g}' for v in f['ranges']['nu'])}, "
              f"n among {', '.join(map(str, f['n']))}."]
    L += ["", "Ratios are paired geometric means of A/B errors over the cases where the rule converged and both A "
          "and B converged (n pairs); wins are joint wins A/B and B/A: strict (both errors lower, divergence ratio "
          "<= 1.2) and with a 5% margin. Permutation rows pair each of the five permutations with the case (5 pairs "
          "per case). Cavity: exact composite error integrals; the per-case pair is the one fitted against the same "
          "reference. A scope with failed cases is incomplete: its ratios cover only the cases where the rule "
          "converged.", "", CRITERION, ""]
    for s, c in sc.items():
        mark = "" if c["complete"] else f", INCOMPLETE: the rule failed in {c['failed_cases']}"
        L += [f"## {s}: {c['cases']} cases{mark}", "",
              "| A vs B | n | e_u | e_p | d | wins strict | wins 5% |", "|---|---|---|---|---|---|---|"]
        L += [fmt_row(k, v) for k, v in c["rows"].items()]
        fl = ", ".join(f"{a} {v}" for a, v in c["failed"].items() if v) or "none"
        cs = c["comparator_starts"]
        shown = [a for a in COMPARATORS if cs[a]["present"]]
        L += ["", f"Cases: {c['cases']}; the rule converged in {c['converged_cases']} and failed (or was not "
              f"applied) in {c['failed_cases']}.",
              f"Solves of the rule, replacement and permutations: {c['rule_solves']}; failed {c['rule_failed']}; "
              f"converged only from a fallback start {c['rule_fallback']} (a start other than zero: continuation, "
              f"or with --study-starts also the interpolant of the exact solution or reference). Failed arms: {fl}.",
              "Comparators that converged only from the interpolant of the exact solution or reference: " +
              ", ".join(f"{a} {cs[a]['interpolant']}" for a in shown) + "; only from continuation (whose first "
              "solve may itself have started from the interpolant): " +
              ", ".join(f"{a} {cs[a]['continuation']}" for a in shown) + f" (of {c['cases']} cases).", ""]
        if c["uniform_fields"]:
            L += [f"Fields uniform up to rounding (log std below 1e-9): {c['uniform_fields']} of {c['cases']} cases; "
                  "there the rule, its replacement and its permutations differ only by rounding.", ""]
        L += [
              f"Reading: {c['reading']}.", ""]
    L += [f"Default solve repeated: largest relative difference to the stored record {meta['default_vs_stored']} "
          f"(cases where both converged); failed in {meta['default_failed']} cases. Time of the default solve "
          f"(belongs to the rule) {meta['seconds_default']:.1f} s in total, rule evaluation "
          f"{meta['seconds_rule']:.2f} s, all cases {meta['seconds_cases']:.1f} s (wall-clock time on this machine; "
          "the scorecard does not compute the time to equal accuracy).", ""]
    return "\n".join(L)


def scorecard(recs):
    return {s: card(S) for s, S in scopes(recs).items()}


# ============================================================================= main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rule", type=Path, nargs="?")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS2) + ["cavity"], choices=list(GROUPS2) + ["cavity"])
    ap.add_argument("--max-n", type=int, default=10 ** 6, help="only cases whose largest cell count per side <= N")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help="default: score_<rule file stem> in the current directory")
    ap.add_argument("--recompute-comparators", action="store_true",
                    help="solve the comparators again (three starts of the study) instead of reading the records")
    ap.add_argument("--study-starts", action="store_true", help="the rule's own solves use " + STARTS["study"] +
                    " (default: " + STARTS["deployable"] + ")")
    ap.add_argument("--fresh", nargs=2, type=int, metavar=("SEED", "COUNT"), default=None,
                    help="score on COUNT freshly drawn flows of the families S and P instead of the test roster")
    ap.add_argument("--list-training", action="store_true",
                    help="print the training and validation cases a rule may be fitted on, and exit")
    ap.add_argument("--results", type=Path, default=HERE / "results", help="records of the study (default: results/)")
    ap.add_argument("--name", default=None, help="name of the rule in the scorecard (default: file stem)")
    a = ap.parse_args(argv)
    if a.list_training:
        list_training()
        return None
    if a.rule is None:
        ap.error("RULE is required (or --list-training)")
    mode = "study" if a.study_starts else "deployable"
    out = a.out or Path(f"score_{a.rule.stem}")
    out.mkdir(parents=True, exist_ok=True)
    kind, rule = load_rule(a.rule)
    comparators = "computed" if a.fresh else "recomputed" if a.recompute_comparators else "stored"
    ident = dict(file=a.rule.name, kind=kind, sha256=sha256(a.rule), comparators=comparators, starts=mode)
    if a.fresh:
        ident["fresh"] = dict(seed=a.fresh[0], count=a.fresh[1])
    idf = out / "rule.json"
    if idf.exists() and json.loads(idf.read_text()) != ident:
        raise SystemExit(f"{out} holds the scores of {idf.read_text().strip()}; use another --out")
    idf.write_text(json.dumps(ident) + "\n")
    if a.fresh:
        cases = fresh_roster(a.fresh[0], a.fresh[1], a.max_n)
        stored = {}
    else:
        cases = roster(a.groups, a.max_n)
        stored = {} if a.recompute_comparators else stored_records(a.results)
    if comparators == "stored":
        miss = [c["key"] for c in cases if c["key"] not in stored]
        if miss:
            raise SystemExit(f"{len(miss)} cases have no stored record under {a.results} (first: {miss[0]}); "
                             "use --recompute-comparators or --results")
    run_cases(cases, out, rule, stored, a.recompute_comparators, a.results, a.workers, mode)
    done = run_x4.done_records(out / "score.jsonl")
    recs = [done[c["key"]] for c in cases if c["key"] in done]
    sc = scorecard(recs)
    dv = [r["default_vs_stored"] for r in recs if r.get("default_vs_stored") is not None
          and np.isfinite(r["default_vs_stored"])]
    dflt = lambda r: r.get("default", {}) if r["set"] != "x7" else r.get("default", {}).get(REFS7[0], {})
    failed_cases = sum(s["failed_cases"] for k, s in sc.items() if k in GROUPS2 + ("cavity (coth ref.)", "fresh"))
    failed_cases += sum(r.get("status") == "error" for r in recs)          # unexpected errors: failed cases too
    meta = dict(ident, name=a.name or a.rule.stem, cases=len(recs), failed_cases=failed_cases,
                complete=failed_cases == 0 and len(recs) == len(cases),
                status={s: sum(r.get("status") == s for r in recs) for s in {r.get("status") for r in recs}},
                default_vs_stored=f"{max(dv):.1e}" if dv else "not compared",
                default_failed=sum("failure" in dflt(r) for r in recs),
                seconds_default=sum(dflt(r).get("seconds") or 0. for r in recs),
                seconds_rule=sum(r.get("seconds_rule", 0.) for r in recs),
                seconds_cases=sum(r.get("seconds_case", 0.) for r in recs))
    if a.fresh:
        R = fresh_ranges()
        meta["fresh"] = dict(ident["fresh"], ranges=R, n=[n for n in R["n"] if n <= a.max_n])
    (out / "scorecard.json").write_text(json.dumps(dict(meta=meta, criterion=CRITERION, scopes=sc), indent=1) + "\n")
    md = markdown(sc, meta)
    (out / "scorecard.md").write_text(md + "\n")
    print(md)
    return sc


if __name__ == "__main__":
    main()
