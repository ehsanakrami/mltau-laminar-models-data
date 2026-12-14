"""Analysis of the post hoc pressure-pair control of the two-dimensional rule tests (run_x4_ponly.py).

  python3 analyze_x4_ponly.py [OUTDIR]        default OUTDIR: results/x4/2d next to this file

Reads OUTDIR/posthoc_pressure_pair.jsonl and the confirmatory records OUTDIR/test.jsonl and writes
OUTDIR/../posthoc_pressure_pair_summary.json and .md: per group, geometric means over the cases of the ratios of
the pressure and velocity errors, and counts of cases, for

  the pressure pair, the per-case pressure pair and the family pair without grad-div term, each against the family pair;
  the rules R3 and R4 against the pressure pair and against the per-case pressure pair (a ceiling).

A case enters a ratio only if both arms converged; the number of cases is given with every mean.
"""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "x4" / "2d"


def load(path):
    return {r["key"]: r for r in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


ctl = load(out / "posthoc_pressure_pair.jsonl")
fit = ctl.pop("pressure_pair")
conf = load(out / "test.jsonl")
assert set(ctl) == set(conf), "the control and the confirmatory records must hold the same cases"

NEW = ("pressure_pair", "percase_pressure_pair", "family_pair_c0")


def arm(key, name):
    return (ctl[key]["arms"] if name in NEW else conf[key]["arms"]).get(name, {})


def ratio(group, num, den):
    """Geometric means of e_p and e_u of num relative to den over the cases of a group, and case counts."""
    lp, lu, below_p, below_u = [], [], 0, 0
    for k, r in conf.items():
        if group != "all" and r["group"] != group:
            continue
        a, b = arm(k, num), arm(k, den)
        if "p" not in a or "p" not in b:
            continue
        lp.append(np.log(a["p"] / b["p"]))
        lu.append(np.log(a["u"] / b["u"]))
        below_p += a["p"] < b["p"]
        below_u += a["u"] < b["u"]
    n = len(lp)
    if not n:
        return dict(cases=0)
    return dict(cases=n, p=float(np.exp(np.mean(lp))), u=float(np.exp(np.mean(lu))),
                p_min=float(np.exp(min(lp))), p_max=float(np.exp(max(lp))),
                below_p=int(below_p), below_u=int(below_u))


groups = ("i", "ii", "iii")
pairs = [("pressure_pair", "family_pair"), ("percase_pressure_pair", "family_pair"), ("family_pair_c0", "family_pair"),
         ("percase_pair", "family_pair"), ("percase_pressure_pair", "percase_pair"),
         ("R3", "family_pair"), ("R4", "family_pair"),
         ("R3", "pressure_pair"), ("R4", "pressure_pair"),
         ("R3", "percase_pressure_pair"), ("R4", "percase_pressure_pair")]
summary = dict(fit=dict(pair=fit["pair"], objective=fit["objective"], cases=fit["cases"], seconds=fit["seconds"],
                        starts=fit["starts"]),
               family_pair=arm(next(iter(conf)), "family_pair").get("pair"),
               ratios={f"{n}/{d}": {g: ratio(g, n, d) for g in groups} for n, d in pairs},
               starts={}, percase_pairs={})
for name in NEW:
    summary["starts"][name] = {g: {} for g in groups}
    for k, r in conf.items():
        a = arm(k, name)
        s = a.get("start", "failed")
        summary["starts"][name][r["group"]][s] = summary["starts"][name][r["group"]].get(s, 0) + 1
lo = 1 / 128
for g in groups:
    pc = [arm(k, "percase_pressure_pair").get("pair") for k, r in conf.items() if r["group"] == g]
    pc = np.array([p for p in pc if p])
    summary["percase_pairs"][g] = dict(cases=len(pc), cM_min=float(pc[:, 0].min()), cM_max=float(pc[:, 0].max()),
                                       cC_on_lower_bound=int((pc[:, 1] <= lo * (1 + 1e-6)).sum()),
                                       cC_max=float(pc[:, 1].max()))

dst = out.parent
(dst / "posthoc_pressure_pair_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
L = ["# Pressure-pair control of the rule tests (post hoc)", "",
     f"Pressure pair (fitted on {fit['cases']} training cases for log e_p alone): "
     f"c_M = {fit['pair'][0]:.4f}, c_C = {fit['pair'][1]:.5f}; family pair: "
     f"c_M = {summary['family_pair'][0]:.4f}, c_C = {summary['family_pair'][1]:.5f}.", "",
     "Geometric means over the cases of a group of the error of the first arm relative to the second "
     "(pressure, velocity; cases; cases in which the first arm has the lower pressure error).", "",
     "| ratio | group i | group ii | group iii |", "|---|---|---|---|"]
for n, d in pairs:
    cells = []
    for g in groups:
        r = summary["ratios"][f"{n}/{d}"][g]
        cells.append(f"{r['p']:.3f}, {r['u']:.3f} ({r['cases']}; {r['below_p']})" if r["cases"] else "none")
    L.append(f"| {n} / {d} | " + " | ".join(cells) + " |")
L += ["", "Starts of the new arms by group: " + json.dumps(summary["starts"]), "",
      "Per-case pressure pairs: " + json.dumps(summary["percase_pairs"]), ""]
(dst / "posthoc_pressure_pair_summary.md").write_text("\n".join(L))
print("\n".join(L))
