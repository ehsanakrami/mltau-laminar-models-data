"""Analysis of X5 (PROTOCOL.md): cost of one solve versus the rule pipeline, and the break-even condition.

Reads the JSON lines of run_x5.py (one or both sets) and writes summary.json and summary.md next to them:
  * medians over repetitions per mesh and procedure (stage times, Newton iterations, peak RSS);
  * fitted cost exponents beta in t = c N^beta (N = free unknowns), all meshes and the three finest, for one
    solve (procedure a) and for the pipelines (b, c);
  * kappa(n) = t_pipeline / t_single (b/a and c/a);
  * error-versus-time points: SH law (time: setup + SH stage of b), coth law (auxiliary unit, one repetition),
    uniform pair (a), the rule (b and c; in 3D the frozen S53 ridge); errors from repetition 0 of run_x5, and
    the X1 errors of the same flow, viscosity and mesh where X1 has them (2D only), as a cross-check;
  * break-even. With e = C N^(-r/d) and t = c N^beta, a one-solve method at fixed time has e ~ t^(-r/(d beta)).
    A pipeline costing kappa times one solve on mesh N buys the time of one solve on a mesh N' with
    t(N') = kappa t(N), where the one-solve error is e_1(N) kappa^(-r/(d beta)). The rule therefore beats
    refinement only if it lowers the error of the one-solve method on the same mesh by more than
        B = kappa^(r / (d beta)).
    r is the observed order of the one-solve method (finest pair of meshes), per quantity; B is reported against
    the achieved factor e_1(N)/e_rule(N), and against the empirical equal-time comparison (log-log interpolation
    of the one-solve error curve at the pipeline's time).

  python3 analyze_x5.py X5_2D.jsonl [X5_3D.jsonl ...] [--x1 DIR] [--out DIR]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

X1 = Path(__file__).resolve().parent / "results" / "x1"
X1_FLOW = {"2d": (["planar", "S", 1.1, 1.75], "x1_2d.jsonl"), "3d": (["brick", "S", 1.1, 1.75], "x1_3d.jsonl")}
Q = ("u", "p", "H1")


def load(paths):
    recs = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            recs[r["key"]] = r
    return list(recs.values())


def fit(N, t):
    N, t = np.log(N), np.log(t)
    return float(np.polyfit(N, t, 1)[0]) if len(N) > 1 else None


def x1_errors(s, nu, root):
    flow, name = X1_FLOW[s]
    out = {}
    path = root / name
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("flow") == flow and abs(r.get("nu", 0) - nu) < 1e-12 and "arms" in r:
                out[r["grid"][0]] = r["arms"]
    return out


def analyse(recs, s, x1root):
    d = 2 if s == "2d" else 3
    good = [r for r in recs if r["set"] == s and "error" not in r and "failure" not in r]
    fails = [dict(key=r["key"], message=r.get("error") or r.get("failure")) for r in recs
             if r["set"] == s and ("error" in r or "failure" in r)]
    # only timings reached from the stated start are reported: a unit in which any timed solve needed the
    # interpolant of the exact solution or the continuation is excluded and listed
    stated = lambda r: all(v.get("start", "given") == "given" for v in r["newton"].values())
    other_start = [dict(key=r["key"], starts={k: v.get("start") for k, v in r["newton"].items()})
                   for r in good if not stated(r)]
    good = [r for r in good if stated(r)]
    by = defaultdict(list)
    for r in good:
        by[(r["proc"], r["n"])].append(r)
    meshes = sorted({r["n"] for r in good})
    med = {}
    for (proc, n), rs in sorted(by.items()):
        stages = sorted({k for r in rs for k in r["times"]})
        med[f"{proc}/{n}"] = dict(
            proc=proc, n=n, reps=len(rs), unknowns=rs[0]["unknowns"],
            times={k: float(np.median([r["times"].get(k, 0.) for r in rs])) for k in stages},
            newton={k: float(np.median([r["newton"][k].get("iterations", np.nan) for r in rs])) for k in rs[0]["newton"]},
            continuation=sum(1 for r in rs for v in r["newton"].values() if v.get("continuation")),
            rss_peak_mb=float(np.median([r["rss_peak_mb"] for r in rs])))
    T = lambda proc, n, k="total": med.get(f"{proc}/{n}", {}).get("times", {}).get(k)
    N = {n: next(v["unknowns"] for v in med.values() if v["n"] == n) for n in meshes}

    exps = {}
    for label, proc, k in (("single solve (a)", "a", "total"), ("Newton only (a)", "a", "solve"),
                           ("pipeline warm (b)", "b", "total"), ("pipeline cold (c)", "c", "total")):
        pts = [(N[n], T(proc, n, k)) for n in meshes if T(proc, n, k)]
        exps[label] = dict(all=fit(*zip(*pts)) if len(pts) > 1 else None,
                           finest3=fit(*zip(*pts[-3:])) if len(pts) > 2 else None, points=len(pts))
    kappa = {n: dict(b=T("b", n) / T("a", n) if T("b", n) and T("a", n) else None,
                     c=T("c", n) / T("a", n) if T("c", n) and T("a", n) else None,
                     diagnostics_rule_share_b=T("b", n, "diagnostics_rule") / T("b", n) if T("b", n) else None)
             for n in meshes}

    # error-versus-time curves (errors from repetition 0)
    sc = {(r["proc"], r["n"]): r for r in good if r["rep"] == 0}
    x1 = x1_errors(s, good[0]["nu"], x1root) if good else {}
    curves = defaultdict(list)
    for n in meshes:
        def add(method, proc, part, t):
            r = sc.get((proc, n))
            if r and "scores" in r and t:
                curves[method].append(dict(n=n, unknowns=N[n], time=t, **{q: r["scores"][part][q] for q in Q + ("d",)}))
        add("SH", "b", "SH", (T("b", n, "setup") or 0.) + (T("b", n, "solve_SH") or 0.) if T("b", n) else None)
        add("coth", "coth", "coth", T("coth", n))
        add("pair", "a", "a", T("a", n))
        add("rule warm (b)", "b", "rule", T("b", n))
        add("rule cold (c)", "c", "rule", T("c", n))
    check = []
    for method, arm in (("SH", "SH"), ("coth", "coth")):
        for e in curves.get(method, []):
            a = x1.get(e["n"], {}).get(arm)
            if a and "failure" not in a:
                check.append(dict(method=method, n=e["n"], **{f"x5_over_x1_{q}": e[q] / a[q] for q in Q}))

    def order(curve):
        c = sorted(curve, key=lambda e: e["n"])
        if len(c) < 2:
            return None
        a, b = c[-2], c[-1]
        return {q: float(np.log(a[q] / b[q]) / np.log(b["n"] / a["n"])) for q in Q}

    orders = {m: order(c) for m, c in curves.items()}
    beta = exps["single solve (a)"]["finest3"] or exps["single solve (a)"]["all"]
    breakeven = []
    for one in ("SH", "pair", "coth"):
        r1 = orders.get(one)
        c1 = {e["n"]: e for e in curves.get(one, [])}
        for rule in ("rule warm (b)", "rule cold (c)"):
            for e in curves.get(rule, []):
                n = e["n"]
                if n not in c1 or not (r1 and beta):
                    continue
                kap = e["time"] / c1[n]["time"]
                row = dict(one_solve=one, rule=rule, n=n, kappa=kap)
                for q in Q:
                    row[f"B_{q}"] = float(kap ** (r1[q] / (d * beta)))
                    row[f"achieved_{q}"] = c1[n][q] / e[q]
                    pts = sorted(c1.values(), key=lambda v: v["time"])
                    lt, le = np.log([v["time"] for v in pts]), np.log([v[q] for v in pts])
                    if lt[0] <= np.log(e["time"]) <= lt[-1]:
                        row[f"equal_time_{q}"] = float(np.exp(np.interp(np.log(e["time"]), lt, le)) / e[q])
                breakeven.append(row)
    return dict(units=len([r for r in recs if r["set"] == s]), failures=fails, other_start=other_start,
                medians=med, exponents=exps,
                kappa=kappa, curves=curves, orders=orders, beta_used=beta, x1_crosscheck=check,
                breakeven=breakeven)


def f(x, p=3):
    return "-" if x is None else f"{x:.{p}g}"


def markdown(S):
    L = ["# X5 summary (generated by analyze_x5.py)", "",
         "Break-even: a rule whose pipeline costs kappa single solves must lower the error of the one-solve method "
         "on the same mesh by more than B = kappa^(r/(d beta)) (r observed order of the one-solve method, beta the "
         "single-solve cost exponent) to beat spending the same time on a finer mesh. 'achieved' is e_1(N)/e_rule(N); "
         "'equal time' is e_1 interpolated (log-log) at the pipeline's time over e_rule; values above 1 favour the rule.",
         ""]
    for s, A in S.items():
        L += [f"## Set {s}: {A['units']} units, {len(A['failures'])} failures, "
              f"{len(A['other_start'])} units excluded because a timed solve did not converge from its stated start", "",
              "### Medians per mesh", "", "| proc | n | reps | unknowns | total s | assembly+solve s | diagnostics+rule s "
              "| Newton its | peak RSS MB |", "|---|---|---|---|---|---|---|---|---|"]
        for v in A["medians"].values():
            t = v["times"]
            L.append(f"| {v['proc']} | {v['n']} | {v['reps']} | {v['unknowns']} | {f(t['total'])} | "
                     f"{f(t['assembly_solve'])} | {f(t['diagnostics_rule'])} | "
                     f"{', '.join(f'{k}={x:g}' for k, x in v['newton'].items())} | {f(v['rss_peak_mb'])} |")
        L += ["", "### Cost exponents beta (t ~ N^beta)", "", "| quantity | all meshes | finest three |", "|---|---|---|"]
        L += [f"| {k} | {f(v['all'])} | {f(v['finest3'])} |" for k, v in A["exponents"].items()]
        L += ["", "### kappa(n) = pipeline / single solve", "", "| n | b/a | c/a | diagnostics+rule share of b |",
              "|---|---|---|---|"]
        L += [f"| {n} | {f(k['b'])} | {f(k['c'])} | {f(k['diagnostics_rule_share_b'])} |" for n, k in A["kappa"].items()]
        L += ["", "### Error versus time (repetition 0 errors, median times)", "", "| method | n | time s | e_u | e_p | H1 |",
              "|---|---|---|---|---|---|"]
        L += [f"| {m} | {e['n']} | {f(e['time'])} | {f(e['u'])} | {f(e['p'])} | {f(e['H1'])} |"
              for m, c in A["curves"].items() for e in c]
        L += ["", "Observed orders (finest pair): " + json.dumps({m: o and {q: round(v, 3) for q, v in o.items()}
                                                                for m, o in A["orders"].items()}),
              f"beta used: {f(A['beta_used'])}", "",
              "X1 cross-check (same flow, viscosity, mesh): " + (json.dumps(A["x1_crosscheck"]) if A["x1_crosscheck"]
                                                                   else "no matching X1 case"), "",
              "### Break-even", "", "| one-solve | rule | n | kappa | B_u | achieved_u | equal-time_u | B_p | achieved_p "
              "| equal-time_p |", "|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {b['one_solve']} | {b['rule']} | {b['n']} | {f(b['kappa'])} | {f(b['B_u'])} | {f(b['achieved_u'])} | "
              f"{f(b.get('equal_time_u'))} | {f(b['B_p'])} | {f(b['achieved_p'])} | {f(b.get('equal_time_p'))} |"
              for b in A["breakeven"]]
        L += ["", "Failures:"] + [f"- {x['key']}: {x['message']}" for x in A["failures"]] + [""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--x1", type=Path, default=X1)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    recs = load(a.inputs)
    out = a.out or a.inputs[0].parent
    S = {s: analyse(recs, s, a.x1) for s in ("2d", "3d") if any(r["set"] == s for r in recs)}
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    (out / "summary.md").write_text(markdown(S))
    print({s: (A["units"], len(A["failures"])) for s, A in S.items()})


if __name__ == "__main__":
    main()
