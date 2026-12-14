"""Checks of score_rule.py.

  python3 tests_score.py [--out DIR] [--workers W] [--max-n N] [--skip-fresh]

0. The view of a case given to a rule exposes the mesh and the viscosity only: reading the exact solution (or the
   interpolant, the forcing, the error norms, the floors, the boundary data) raises AttributeError, and a rule
   that calls problem.exact is recorded as not applied on every case, with that error.
1. With --study-starts, the stored affine rule R3 and network rule R4 (the selected seed) are scored with
   score_rule.py on the cases of groups i and ii and of the cavity with at most N cells per side (default 16). The
   errors (u, p, d, H1) of the rule, of its geometric-mean replacement and of its permutations must agree with the
   stored test records to 1e-9 relative (cavity: exact composite errors against both references; no permutations
   are on record there). The repeated default solve is compared as well.
2. With --study-starts, example_rule.py (the constant pair (1/3, 1/128)) is scored on the same cases; its scorecard
   must equal the scorecard built from the uniform pair solved directly (fem/study calls, no score_rule code in the
   solves).
3. Report: R3 and R4 scored on the same cases with the deployable starts (the default). Lists the cases that fail
   and the solves that needed continuation, and the geometric means of each scope beside those of check 1. Passes
   if every case is scored without an unexpected error and every arm that converged in both start modes agrees
   with the stored record to 1e-6 relative (the same discrete solution).
4. Unless --skip-fresh: example_rule.py on two fresh flows (seed 1) at n = 16; the comparators SH, coth and the
   family pair must be computed on both cases and the seed must appear in the scorecard.
Writes DIR/tests_score.json; exits with status 1 if a check fails."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_rule as sr                                                     # noqa: E402
import run_x4, run_x7                                                       # noqa: E402
from study import evaluate                                                  # noqa: E402

TOL = 1.e-9
Q = ("u", "p", "d", "H1")


def rel(a, b):
    if "failure" in a or "failure" in b:
        return 0. if ("failure" in a) == ("failure" in b) else float("inf")
    return max(abs(a[k] - b[k]) / abs(b[k]) for k in Q)


def score(rule, out, args, extra=(), groups=("i", "ii", "cavity"), max_n=None):
    cmd = [sys.executable, str(HERE / "score_rule.py"), str(rule), "--groups", *groups,
           "--max-n", str(max_n or args.max_n), "--workers", str(args.workers), "--out", str(out), *extra]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return [json.loads(l) for l in (out / "score.jsonl").read_text().splitlines() if l.strip()]


def check_stored(name, recs, stored):
    """Largest relative difference of rule / replacement / permutations / default to the stored record."""
    worst = dict(rule=0., replacement=0., permutations=0., default=0.)
    counts = dict(rule=0, replacement=0, permutations=0)
    for r in recs:
        old = stored[r["key"]]["arms"]
        worst["default"] = max(worst["default"], r["default_vs_stored"] or 0.)
        if r["set"] == "x4":
            mine = [(r["arms"], lambda a: sr.errors(a))]
        else:
            mine = [(r["arms"], lambda a: sr.cav_errors(a)[sr.REFS7[0]]),
                    (r["arms_ST"], lambda a: sr.cav_errors(a)[sr.REFS7[1]])]
        for arms, conv in mine:
            pairs = [("rule", "rule", name), ("replacement", "rule/gm", f"{name}/gm")]
            pairs += [("permutations", f"rule/perm{s}", f"{name}/perm{s}") for s in run_x4.SEEDS_PERM]
            for what, a, b in pairs:
                if b not in old:
                    continue
                worst[what] = max(worst[what], rel(arms[a], conv(old[b])))
                counts[what] += 1
    return worst, counts


def gm_pair(pair, ne):
    return np.exp(np.log(np.tile(pair, (ne, 1))).mean(0))


def direct_uniform(recs, pair, results):
    """Records with the rule arms replaced by the uniform pair solved directly. The replacement of a uniform field
    is the pair exp(mean log), which may differ from the pair by rounding; it is solved directly as well, so that the
    strict joint-win counts (which see rounding differences) are reproduced."""
    out = []
    for r in recs:
        r = json.loads(json.dumps(r))
        if r["set"] == "x4":
            c = dict(flow=tuple(r["flow"]), nu=r["nu"], grid=tuple(r["grid"]))
            prob = run_x4.problem(c)
            ones = np.ones((prob.ne, 2))
            e = sr.errors(evaluate(prob, ones * pair)[1])
            for a in ["rule"] + sr.PERMS:
                r["arms"][a] = e
            r["arms"]["rule/gm"] = sr.errors(evaluate(prob, ones * gm_pair(pair, prob.ne))[1])
        else:
            nu, n = r["nu"], r["grid"][0]
            refs = run_x7.load_refs(results / "x7" / "2d", nu)
            probs = {lw: run_x7.problem(R, nu, (n, n)) for lw, R in refs.items()}
            for lw, pr in probs.items():
                run_x7.install_exact_rule(pr, refs[lw].grid)
            ref_obs = {lw: run_x7.observables(*R.nodal(), R.hx, nu) for lw, R in refs.items()}
            pA = probs[sr.REFS7[0]]
            ones = np.ones((pA.ne, 2))
            e = sr.cav_errors(run_x7.run_arm("pair", pA, probs, ones * pair, ref_obs, nu)[1])
            g = sr.cav_errors(run_x7.run_arm("gm", pA, probs, ones * gm_pair(pair, pA.ne), ref_obs, nu)[1])
            for a in ["rule"] + sr.PERMS:
                r["arms"][a], r["arms_ST"][a] = e[sr.REFS7[0]], e[sr.REFS7[1]]
            r["arms"]["rule/gm"], r["arms_ST"]["rule/gm"] = g[sr.REFS7[0]], g[sr.REFS7[1]]
        out.append(r)
    return out


def card_diff(A, B):
    """Largest relative difference of the geometric means and whether every count agrees."""
    worst, same = 0., A.keys() == B.keys()
    for s in A:
        for k, c in A[s]["rows"].items():
            d = B[s]["rows"][k]
            same &= c.get("n") == d.get("n") and c.get("wins_strict") == d.get("wins_strict") and \
                c.get("wins_margin") == d.get("wins_margin")
            if c.get("n"):
                worst = max(worst, max(abs(c["gm"][q] - d["gm"][q]) / d["gm"][q] for q in Q))
        same &= A[s]["failed"] == B[s]["failed"] and A[s]["reading"] == B[s]["reading"]
    return worst, bool(same)


READS_EXACT = """import numpy as np


def rule(features, problem):
    problem.exact(problem.xn, False)
    return np.ones((len(features), 2))
"""
MESSAGE = "the exact solution is not available to a rule"
HIDDEN = ("exact", "interpolant", "scores", "fields", "floors", "peclet", "solve", "robust_solve", "assemble", "z0",
          "_refs", "_force", "_data", "law", "tol")


def check_view(args):
    """Check 0: the view hides the exact solution; a rule that reads it fails on every case with that message."""
    c = sr.roster(["i"], 16)[0]
    prob = run_x4.problem(c)
    view = sr.RuleView(prob)
    hidden = {}
    for name in HIDDEN:
        try:
            getattr(view, name)
            hidden[name] = "readable"
        except AttributeError as err:
            hidden[name] = "hidden" if MESSAGE in str(err) else f"other message: {err}"
    shown = all(np.array_equal(np.asarray(getattr(view, k)), np.asarray(getattr(prob, k))) for k in view.FIELDS)
    frozen = True
    try:
        view.lo[0, 0] = 1.
        frozen = False
    except ValueError:
        pass
    try:
        view.nu = 1.
        frozen = False
    except AttributeError:
        pass
    path = args.out / "reads_exact.py"
    path.write_text(READS_EXACT)
    recs = score(path, args.out / "reads_exact", args, groups=("i",), max_n=16)
    refused = [r.get("status") == "rule not applied" and "AttributeError" in r.get("reason", "") and
               MESSAGE in r.get("reason", "") for r in recs]
    card = json.loads((args.out / "reads_exact" / "scorecard.json").read_text())
    good = (all(v == "hidden" for v in hidden.values()) and shown and frozen and len(recs) > 0 and all(refused)
            and not card["meta"]["complete"])
    return dict(hidden=hidden, mesh_and_viscosity_equal=shown, read_only=frozen, cases=len(recs),
                cases_refused=sum(refused), scorecard_incomplete=not card["meta"]["complete"],
                reason=recs[0].get("reason") if recs else None, pass_=good)


def stored_arm(r, old, name):
    """The stored record of a rule arm in the form of the score record (cavity: primary reference)."""
    if r["set"] == "x4":
        return sr.errors(old.get(name))
    return sr.cav_errors(old.get(name))[sr.REFS7[0]]


def check_deployable(name, recs, study_recs, stored):
    """Check 3: what the stored rule does under the deployable starts, beside the records and check 1."""
    arms = [("rule", name), ("rule/gm", f"{name}/gm")]
    arms += [(f"rule/perm{s}", f"{name}/perm{s}") for s in run_x4.SEEDS_PERM]
    failed_cases, fallback, worst, errors = [], [], 0., []
    for r in recs:
        if r.get("status") == "error":
            errors.append(r["key"])
            continue
        old = stored[r["key"]]["arms"]
        if "failure" in r["arms"]["rule"]:
            failed_cases.append(dict(key=r["key"], reason=r["arms"]["rule"]["failure"][:160],
                                     stored_start=stored_arm(r, old, name).get("start"),
                                     stored_SH_start=stored_arm(r, old, "SH").get("start")))
        for a, b in arms:
            if b not in old:
                continue
            mine, rec = r["arms"][a], stored_arm(r, old, b)
            if "failure" not in mine and mine.get("start") != "zero":
                fallback.append(dict(key=r["key"], arm=a, start=mine.get("start"), stored_start=rec.get("start")))
            if "failure" in mine and "failure" not in rec and a != "rule":
                fallback.append(dict(key=r["key"], arm=a, start="failed", stored_start=rec.get("start")))
            if "failure" not in mine and "failure" not in rec:
                worst = max(worst, rel(mine, rec))
    dep, stu = sr.scorecard(recs), sr.scorecard(study_recs)
    means = {}
    for s in dep:
        means[s] = dict(cases=dep[s]["cases"], failed_cases=dep[s]["failed_cases"])
        for ref in ("family_pair", "coth", "SH"):
            row = f"rule vs {ref}"
            g = lambda c: {q: round(c["rows"][row]["gm"][q], 4) for q in ("u", "p")} if c["rows"][row].get("n") \
                else None
            means[s][row] = dict(study=g(stu[s]), study_n=stu[s]["rows"][row].get("n"),
                                 deployable=g(dep[s]), deployable_n=dep[s]["rows"][row].get("n"))
    good = not errors and worst <= 1.e-6
    return dict(cases=len(recs), failed_cases=failed_cases, fallback_or_failed_arms=fallback,
                largest_relative_difference_where_both_converged=worst, unexpected_errors=errors,
                scorecard_means=means, pass_=good)


def check_fresh(args):
    """Check 4: two fresh flows at n = 16 with comparators computed on the spot."""
    out = args.out / "fresh"
    score(HERE / "example_rule.py", out, args, extra=("--fresh", "1", "2"), max_n=16)
    recs = [json.loads(l) for l in (out / "score.jsonl").read_text().splitlines() if l.strip()]
    md = (out / "scorecard.md").read_text()
    comp = all(all(q in r["arms"][a] for q in Q) for r in recs for a in ("SH", "coth", "family_pair"))
    good = len(recs) == 2 and comp and all(r["comparators"] == "computed" for r in recs) and "seed 1" in md \
        and all(r["grid"] == [16, 16] for r in recs)
    return dict(cases=[dict(flow=r["flow"], nu=r["nu"], grid=r["grid"], status=r.get("status")) for r in recs],
                comparators_computed=comp, seed_in_scorecard="seed 1" in md, pass_=good)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("tests_score_out"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-n", type=int, default=16)
    ap.add_argument("--skip-fresh", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = HERE / "results"
    stored = sr.stored_records(results)
    fit = run_x4.done_records(results / "x4" / "2d" / "fit.jsonl")
    models = results / "x4" / "2d" / "models"
    res, ok = {}, True
    res["view"] = check_view(args)
    ok &= res["view"]["pass_"]
    print("view", "PASS" if res["view"]["pass_"] else "FAIL", json.dumps(res["view"]["hidden"]),
          res["view"]["cases_refused"], "of", res["view"]["cases"], "cases refused", flush=True)
    study = {}
    rules = (("R3", "R3"), ("R4", f"R4_s{fit['R4']['selected_seed']}"))
    for name, f in rules:
        recs = score(models / f"{f}.npz", args.out / name, args, extra=("--study-starts",))
        study[name] = recs
        worst, counts = check_stored(name, recs, stored)
        good = all(v <= TOL for v in worst.values()) and all(counts.values())
        res[name] = dict(model=f"{f}.npz", starts="study", cases=len(recs), compared=counts,
                         largest_relative_difference=worst, pass_=good)
        ok &= good
        print(name, "PASS" if good else "FAIL", json.dumps(worst), json.dumps(counts), flush=True)
    import example_rule
    recs = score(HERE / "example_rule.py", args.out / "example", args, extra=("--study-starts",))
    direct = direct_uniform(recs, np.array(example_rule.PAIR), results)
    worst, same = card_diff(sr.scorecard(recs), sr.scorecard(direct))
    good = worst <= TOL and same
    res["example_rule"] = dict(cases=len(recs), largest_relative_difference_of_geometric_means=worst,
                               counts_and_readings_equal=same, pass_=good)
    ok &= good
    print("example_rule", "PASS" if good else "FAIL", worst, same, flush=True)
    for name, f in rules:
        recs = score(models / f"{f}.npz", args.out / f"{name}_deployable", args)
        rep = check_deployable(name, recs, study[name], stored)
        res[f"{name}_deployable"] = rep
        ok &= rep["pass_"]
        print(f"{name} deployable", "PASS" if rep["pass_"] else "FAIL", "cases", rep["cases"], "failed",
              len(rep["failed_cases"]), "fallback or failed arms", len(rep["fallback_or_failed_arms"]),
              "largest difference", rep["largest_relative_difference_where_both_converged"], flush=True)
        for fc in rep["failed_cases"]:
            print("  failed:", fc["key"], "| stored start of the rule:", fc["stored_start"], "| of SH:",
                  fc["stored_SH_start"], flush=True)
        for fb in rep["fallback_or_failed_arms"]:
            print("  start:", fb["key"], fb["arm"], fb["start"], "| stored:", fb["stored_start"], flush=True)
        for s, m in rep["scorecard_means"].items():
            print(f"  {s}: cases {m['cases']}, failed {m['failed_cases']}; rule vs family pair (u, p): study",
                  m["rule vs family_pair"]["study"], "deployable", m["rule vs family_pair"]["deployable"], flush=True)
    if not args.skip_fresh:
        res["fresh"] = check_fresh(args)
        ok &= res["fresh"]["pass_"]
        print("fresh", "PASS" if res["fresh"]["pass_"] else "FAIL", json.dumps(res["fresh"]["cases"]), flush=True)
    res["all_pass"] = bool(ok)
    (args.out / "tests_score.json").write_text(json.dumps(res, indent=1) + "\n")
    print("tests_score:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
