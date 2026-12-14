"""Endpoints of X4 (PROTOCOL.md) from the outputs of run_x4.py.

  python3 analyze_x4.py ROOT          (ROOT holds 2d/ and/or 3d/ as written by run_x4.py)

Writes ROOT/summary.json and ROOT/summary.md: by set and test group, paired geometric means of the error ratios
(u, p, d, H1) of every arm to each reference (2d: family pair, coth law; 3d: also the S53 validation pair), joint-win
counts in both directions (strict: both errors lower and divergence ratio <= 1.2; margin: both errors at least 5%
lower and divergence ratio <= 1.2), the mean-replacement and permutation controls of every rule, the learning curve
of R3 and every failure on record."""
import json, sys
from pathlib import Path
import numpy as np

Q = ("u", "p", "d", "H1")
REFS = {"2d": ("family_pair", "coth"), "3d": ("family_pair", "S53_pair", "coth")}


def jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def ok(arm):
    return arm is not None and all(k in arm for k in Q)


def compare(pairs):
    """pairs: list of (a, b) score dicts. Ratios a/b and joint wins of a over b and of b over a."""
    pairs = [(a, b) for a, b in pairs if ok(a) and ok(b)]
    if not pairs:
        return dict(n=0)
    r = np.array([[a[k] / b[k] for k in Q] for a, b in pairs])
    win = lambda x, y, f: bool(x["u"] < f * y["u"] and x["p"] < f * y["p"] and x["d"] / y["d"] <= 1.2)
    return dict(n=len(pairs), gm=dict(zip(Q, np.exp(np.log(r).mean(0)).tolist())),
                wins_strict=[sum(win(a, b, 1.) for a, b in pairs), sum(win(b, a, 1.) for a, b in pairs)],
                wins_margin=[sum(win(a, b, .95) for a, b in pairs), sum(win(b, a, .95) for a, b in pairs)])


def analyse(d, setname):
    recs = jsonl(d / "test.jsonl")
    fits = {r["key"]: r for r in jsonl(d / "fit.jsonl")}
    teach = jsonl(d / "teachers.jsonl")
    arms = sorted({a for r in recs for a in r.get("arms", {}) if "/" not in a})
    rules = sorted({a.split("/")[0] for r in recs for a in r.get("arms", {}) if a.endswith("/gm")})
    groups = sorted({r["group"] for r in recs})
    out = dict(cases=len(recs), groups={}, controls={}, failures={})
    for g in groups + ["all"]:
        rs = [r for r in recs if g in ("all", r["group"])]
        out["groups"][g] = {ref: {a: compare([(r["arms"].get(a), r["arms"].get(ref)) for r in rs])
                                  for a in arms if a != ref} for ref in REFS[setname]}
        out["controls"][g] = {
            rule: dict(vs_gm=compare([(r["arms"].get(rule), r["arms"].get(rule + "/gm")) for r in rs]),
                       vs_perm=compare([(r["arms"].get(rule), r["arms"].get(f"{rule}/perm{s}"))
                                        for r in rs for s in range(5)]),
                       gm_vs_family=compare([(r["arms"].get(rule + "/gm"), r["arms"].get("family_pair")) for r in rs]),
                       perm_vs_family=compare([(r["arms"].get(f"{rule}/perm{s}"), r["arms"].get("family_pair"))
                                               for r in rs for s in range(5)]))
            for rule in rules}
    out["learning_curve"] = [dict(rule=n, cases=fits[n].get("cases"), flows=fits[n].get("flows"),
                                  train_objective=fits[n].get("objective"), message=fits[n].get("message"),
                                  vs_family={g: out["groups"][g]["family_pair"].get(n, {}).get("gm") for g in out["groups"]})
                             for n in ("R3_quarter", "R3_half", "R3") if n in fits]
    out["fits"] = {k: {f: v.get(f) for f in ("status", "objective", "iterations", "message", "pair", "selected_seed",
                                              "validation_objective", "cases", "n_dropped", "seconds")}
                   for k, v in fits.items()}
    out["failures"] = dict(
        teachers=[dict(key=r["key"], status=r["status"], reason=r.get("reason", r.get("error"))) for r in teach
                  if r["status"] != "ok"],
        fits=[dict(key=k, status=v["status"], message=v.get("message", v.get("error"))) for k, v in fits.items()
              if v["status"] != "ok" or str(v.get("message", "")).startswith("stopped")],
        test_units=[dict(key=r["key"], status=r["status"], error=r.get("error")) for r in recs if r["status"] != "ok"],
        arms={a: sum(1 for r in recs if "failure" in r.get("arms", {}).get(a, {}))
              for a in sorted({a for r in recs for a in r.get("arms", {})})})
    out["failures"]["arms"] = {a: n for a, n in out["failures"]["arms"].items() if n}
    return out


def fmt(c):
    if not c.get("n"):
        return "| - | - | - | - | 0 | - | - |"
    g = c["gm"]
    return (f"| {g['u']:.3f} | {g['p']:.3f} | {g['d']:.3f} | {g['H1']:.3f} | {c['n']} | "
            f"{c['wins_strict'][0]}/{c['wins_strict'][1]} | {c['wins_margin'][0]}/{c['wins_margin'][1]} |")


HEAD = "| arm | u | p | d | H1 | n | wins strict (arm/ref) | wins 5% (arm/ref) |\n|---|---|---|---|---|---|---|---|"


def markdown(summary):
    L = ["# X4 summary", "", "Paired geometric means of arm/reference error ratios; wins are joint wins (both errors "
         "lower, divergence ratio <= 1.2; 5%: both errors at least 5% lower).", ""]
    for s, res in summary.items():
        L += [f"## {s}: {res['cases']} test cases", ""]
        for g, refs in res["groups"].items():
            for ref, rows in refs.items():
                L += [f"### {s} group {g}, reference {ref}", "", HEAD]
                L += [f"| {a} " + fmt(c) for a, c in rows.items()] + [""]
            L += [f"### {s} group {g}, controls (rule / control)", "", HEAD]
            for rule, c in res["controls"][g].items():
                L += [f"| {rule} vs own gm " + fmt(c["vs_gm"]), f"| {rule} vs own permutations " + fmt(c["vs_perm"]),
                      f"| {rule} gm vs family pair " + fmt(c["gm_vs_family"]),
                      f"| {rule} permutations vs family pair " + fmt(c["perm_vs_family"])]
            L += [""]
        if res["learning_curve"]:
            L += [f"### {s} learning curve of R3 (u, p ratios to the family pair by group)", "",
                  "| rule | cases | flows | train objective | " + " | ".join(res["groups"]) + " |",
                  "|---|---|---|---|" + "---|" * len(res["groups"])]
            for r in res["learning_curve"]:
                cells = [f"{v['u']:.3f}, {v['p']:.3f}" if v else "-" for v in r["vs_family"].values()]
                L += [f"| {r['rule']} | {r['cases']} | {r['flows']} | {r['train_objective']:.4f} | " + " | ".join(cells) + " |"]
            L += [""]
        f = res["failures"]
        L += [f"### {s} failures", "", f"- training/validation cases dropped: {len(f['teachers'])}",
              f"- fits failed or stopped by a solver failure: {len(f['fits'])} {[x['key'] for x in f['fits']]}",
              f"- test units failed: {len(f['test_units'])}", f"- failed arms: {f['arms'] or 'none'}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    summary = {s: analyse(root / s, s) for s in ("2d", "3d") if (root / s / "test.jsonl").exists()}
    (root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (root / "summary.md").write_text(markdown(summary) + "\n")
    print(f"wrote {root / 'summary.json'} and summary.md for {list(summary)}")
