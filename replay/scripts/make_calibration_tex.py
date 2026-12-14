"""Numbers and tables of Section 5 ("What calibration recovers") and Supplement S10 ("Regime map").

Every number printed in article/calibration_results.tex and article/supp/s10_regime_map.tex comes from this script.

Inputs (records of the open study, all under verification/headroom/results; nothing outside the paper directory)
  regime map, square cells      x1/x1_2d.jsonl, x1/x1_2d_n128_*.jsonl
  regime map, stretched cells   x1/x1_stretched.jsonl
  regime map, cubic cells       x1/x1_3d.jsonl, x1/x1_3d_n24*.jsonl
  wall-graded meshes            x8/x8.jsonl, x8/summary.json (verdicts of the predictions, written by analyze_x8.py)
  post hoc control, graded      x8/x8_posthoc.jsonl
  post hoc two-constant factorial  factorial/factorial_2d.jsonl, factorial/factorial_3d.jsonl
  small experiments E1, E2, E7  e/summary.json
A record replaces an earlier one with the same key (repeated keys are counted and compared); a regime-map level
(dimension, n) enters only if every case of its roster is on record. Override a set with --set NAME=FILE[,FILE...].

Outputs
  data/elev_20261213/calibration_numbers.tex       one \\newcommand per number (letters-only names), each preceded by
                                                   a comment with its definition and source
  data/elev_20261213/calibration_table.tex         main-text table of Section 5
  data/elev_20261213/calibration_s10_*.tex         tables of Supplement S10
  verification/headroom/results/calibration_values.json   every value with its definition and the cases behind it

Definitions (Section 4 of the article and the design of the study)
  paired geometric mean of arm A over arm B: exp(mean log(e_A/e_B)) over the cases on which A and B converged;
  common set of an aggregate: the cases on which EVERY arm compared in that aggregate converged (counts are printed);
  recovered fraction of arm A: sum log(e_SH/e_A) over the common set divided by sum log(e_SH/e_pair) over the same
  set, with "pair" the per-case pair on SH (square/cubic/stretched cells) or on ST (wall-graded cells);
  observed order between meshes n1 < n2 of one flow and viscosity: log(e(n1)/e(n2)) / log(n2/n1).
  Where the design gives no definition (which meshes enter an aggregate), the most inclusive choice is taken: every
  case of the set on which the compared arms converged.

Usage: python3 scripts/make_calibration_tex.py [--res DIR] [--set NAME=FILE,...] [--out DIR] [--values FILE]
"""
import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]                     # work/paper
H = ROOT / "verification" / "headroom"

CANDIDATES = {   # paths relative to the results directory of the study; glob patterns are read in sorted order and a
    # later record replaces an earlier one with the same key (every file holds records of the final code only)
    "x1_2d": ["x1/x1_2d.jsonl", "x1/x1_2d_n128_*.jsonl"],
    "x1_str": ["x1/x1_stretched.jsonl"],
    "x1_3d": ["x1/x1_3d.jsonl", "x1/x1_3d_n24*.jsonl"],
    "x8": ["x8/x8.jsonl"],
    "x8ph": ["x8/x8_posthoc.jsonl"],
    "fac2d": ["factorial/factorial_2d.jsonl"],
    "fac3d": ["factorial/factorial_3d.jsonl"],
}
CTL = {          # post hoc start control (interpolant start first), same format; read like the registered records
    "x1_2d": ["x1_start/x1_2d*.jsonl"],
    "x1_str": ["x1_start/x1_stretched.jsonl"],
    "x1_3d": ["x1_start/x1_3d*.jsonl"],
    "fac2d": ["x1_start/factorial_2d.jsonl"],
    "fac3d": ["x1_start/factorial_3d.jsonl"],
}
LOWER, UPPER = 1 / 128, 4.0                                     # multiplier box of the study
ONB = 1e-6                                                      # relative tolerance for "on a bound"
LAWS = ("ST", "metric", "coth")                                 # untuned laws besides SH, square and cubic cells
GLAWS = ("SH", "ST", "metric", "coth", "coth_dir", "WN")        # six untuned laws on graded cells
PH_ARMS = ("ST_c", "WN_c", "ST_0", "WN_0", "coth_0")            # post hoc arms on graded cells
FAC = ("c1_1", "c3_1", "c1_b", "c3_b")                          # post hoc factorial arms
NAME = {"SH": "SH", "ST": "ST", "metric": "metric", "coth": "coth", "coth_dir": "directional coth", "WN": "WN",
        "cal_SH": "per-case pair", "cal_coth": "per-case pair on coth", "cal_ST": "per-case pair on ST",
        "cal_WN": "per-case pair on WN", "pair_S53": "continuous pair $(0.607,1/128)$", "ridge_S53": "earlier 3D ridge",
        "c1_1": "$(1,1)$", "c3_1": "$(1/3,1)$", "c1_b": "$(1,1/128)$", "c3_b": "$(1/3,1/128)$",
        "ST_c": "ST, $\\tau_C$ of coth", "WN_c": "WN, $\\tau_C$ of coth", "ST_0": "ST, $\\tau_C=0$",
        "WN_0": "WN, $\\tau_C=0$", "coth_0": "coth, $\\tau_C=0$"}
LETTER = "ABCDEFGH"                                             # macro suffix of the k-th largest viscosity


# ----------------------------------------------------------------------------------------------------------- input
def relpath(p):
    """Path relative to the paper directory (no absolute path is written to any output)."""
    p = Path(p)
    try:
        return str(p.absolute().relative_to(ROOT.absolute()))
    except ValueError:
        try:
            return str(p.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            return p.name


def find_files(res, rels):
    """Existing files for each relative path or glob pattern under the results directory (nothing outside it)."""
    out, seen = [], set()
    for rel in rels:
        hits = sorted(res.glob(rel)) if any(c in rel for c in "*?[") else [res / rel]
        for p in hits:
            rp = p.resolve()
            if p.exists() and rp not in seen:
                seen.add(rp)
                out.append(p)
    return out


def _numbers(r):
    """Every number of a record that a later record with the same key must reproduce (errors, pairs, floors)."""
    out = {}
    for a, v in r.get("arms", {}).items():
        if isinstance(v, dict) and "failure" not in v:
            for q in ("u", "p", "d", "H1"):
                if q in v:
                    out[(a, q)] = v[q]
            for i, x in enumerate(v.get("pair", [])):
                out[(a, "pair", i)] = x
        elif isinstance(v, dict):
            out[(a, "failed")] = 1.0
    for q, x in r.get("floors", {}).items():
        out[("floor", q)] = x
    return out


def load(files):
    """Records keyed by case; a later record replaces an earlier one. Duplicated keys are counted and compared."""
    recs, bad, src, lines, dup = {}, 0, Counter(), 0, []
    for f in files:
        for line in open(f):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            lines += 1
            r["_src"] = f"{f.parent.name}/{f.name}"
            if r["key"] in recs:
                a, b = _numbers(recs[r["key"]]), _numbers(r)
                same = set(a) == set(b)
                diff = max((abs(a[k] - b[k]) / max(abs(a[k]), 1e-300) for k in a if k in b), default=0.0)
                dup.append(dict(key=r["key"], files=[recs[r["key"]]["_src"], r["_src"]], same_fields=same,
                                max_rel_diff=diff))
            recs[r["key"]] = r
    for r in recs.values():
        src[r["_src"]] += 1
    return list(recs.values()), bad, dict(src, lines=lines, duplicated_keys=len({d["key"] for d in dup}),
                                         extra_lines=len(dup),
                                         duplicates_same_fields=all(d["same_fields"] for d in dup),
                                         duplicates_max_rel_diff=max((d["max_rel_diff"] for d in dup), default=0.0))


def levels(recs, which):
    """Split the records of a regime-map set by level (cells per side). A level enters the statistics only if every
    case of its roster has a record. Returns (records of complete levels, dict of level -> info)."""
    sys.path.insert(0, str(H))
    from run_x1 import cases, key
    roster = defaultdict(set)
    for c in cases(which):
        roster[c["grid"][-1]].add(key(c))
    have = {r["key"] for r in recs}
    info = {}
    for n, ks in sorted(roster.items()):
        on = ks & have
        nus_all = sorted({json.loads(k)[1] for k in ks}, reverse=True)
        nus_have = sorted({json.loads(k)[1] for k in on}, reverse=True)
        miss = [nu for nu in nus_all if not all(k in have for k in ks if json.loads(k)[1] == nu)]
        info[n] = dict(cases=len(ks), on_record=len(on), complete=on == ks, viscosities_with_records=nus_have,
                       viscosities_incomplete=miss)
    extra = [r["key"] for r in recs if r["key"] not in set().union(*roster.values())]
    assert not extra, f"records outside the roster: {extra[:3]}"
    keep = [r for r in recs if info[n_of(r)]["complete"]]
    return keep, info


def ok(a):
    return isinstance(a, dict) and "failure" not in a and "p" in a and "u" in a


def arm(r, name):
    a = r.get("arms", {}).get(name)
    return a if ok(a) else None


def gm(v):
    v = [x for x in v]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def n_of(r):
    return r["n"] if "n" in r else r["grid"][-1]


def flow_tex(f):
    if f[0] == "layer":
        return f"L$({f[1]:g}\\nu,{f[2]:g})$"
    return f"{f[1]}$({f[2]:g},{f[3]:g})$"


def flow_id(f):
    return json.dumps(f)


def ckey(r):
    out = [flow_tex(r["flow"]), f"nu={r['nu']:g}"]
    if "beta" in r:
        out.append(f"beta={r['beta']:g}")
    out.append("n=" + ("x".join(map(str, r["grid"])) if "grid" in r else str(r["n"])))
    return ", ".join(out)


def roster(name):
    """Planned cases of a set (from the runners of the study); None if the runner cannot be imported."""
    try:
        sys.path.insert(0, str(H))
        if name == "x8":
            from run_x8 import cases
            return len(cases())
        from run_x1 import cases
        return len(cases({"x1_2d": "2d", "x1_3d": "3d", "x1_str": "stretched"}[name]))
    except Exception:                                           # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------------ formatting
def fr(x):
    """Ratio: three decimals below 1, two below 10, one above."""
    if x is None or not np.isfinite(x):
        return "--"
    ax = abs(x)
    return f"{x:.3f}" if ax < 1 else f"{x:.2f}" if ax < 10 else f"{x:.1f}" if ax < 100 else f"{x:.0f}"


def fo(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}".replace("-", "$-$")


def fpc(x):
    if x is None or not np.isfinite(x):
        return "--"
    t = f"{100 * abs(x):.1f}\\%" if abs(x) < 0.095 else f"{100 * abs(x):.0f}\\%"
    return ("$-$" + t) if x < 0 and t.strip("0.\\%") else t


def fsg(x, d=2):
    """Signed decimal with a typographic minus."""
    t = f"{abs(x):.{d}f}"
    return ("$-$" + t) if x < 0 and float(t) != 0 else t


def frange(lo, hi, f):
    a, b = f(lo), f(hi)
    return a if a == b else f"{a}--{b}"


def fm(x):
    """Multiplier."""
    if x is None or not np.isfinite(x):
        return "--"
    if abs(x - LOWER) <= ONB * LOWER:
        return "$1/128$"
    return f"{x:.3f}" if x < 1 else f"{x:.2f}"


def fnu(x):
    return f"{x:g}"


# ------------------------------------------------------------------------------------------------------- registry
class Reg:
    def __init__(self):
        self.m = {}

    def __call__(self, name, value, definition, source, cases=()):
        assert name.isalpha(), name
        assert name not in self.m, f"duplicate macro {name}"
        self.m[name] = dict(value=str(value), definition=definition, source=source, cases=list(cases))

    def tex(self):
        out = ["% generated by scripts/make_calibration_tex.py; do not edit. One macro per number of Section 5 and S10.",
               "% Each macro is preceded by its definition and its source records."]
        for k, v in self.m.items():
            out.append(f"% {k}: {v['definition']} [{v['source']}]")
            out.append(f"\\newcommand{{\\{k}}}{{{v['value']}}}")
        return "\n".join(out) + "\n"


class SubReg:
    """Registers into a parent registry with a name suffix (post hoc start control: suffix Ctl), or into a private
    registry (suffix None) for values that are only compared, not printed."""
    def __init__(self, parent, suffix, note):
        self.parent, self.suffix, self.note, self.m = parent, suffix, note, {}

    def __call__(self, name, value, definition, source, cases=()):
        assert name not in self.m, name
        self.m[name] = dict(value=str(value), definition=definition, source=source, cases=list(cases))
        if self.suffix:
            self.parent(name + self.suffix, value, f"{self.note}: {definition}", f"{source} ({self.note})", cases)


# ------------------------------------------------------------------------------------------------- generic pieces
def common(recs, arms):
    return [r for r in recs if all(arm(r, a) for a in arms)]


def paired_gm(rs, a, b, q):
    return gm([arm(r, a)[q] / arm(r, b)[q] for r in rs])


def recovered(rs, a, ref, pair, q):
    num = sum(math.log(arm(r, ref)[q] / arm(r, a)[q]) for r in rs)
    den = sum(math.log(arm(r, ref)[q] / arm(r, pair)[q]) for r in rs)
    return num / den if den else float("nan")


def law_ratio(law, P, d):
    """tau_M of a law over tau_M of SH at cell Peclet number P (scalar length), d dimensions."""
    if law == "ST":
        return math.sqrt((P * P + 1) / (P * P + 9))
    if law == "metric":
        return math.sqrt((P * P + 1) / (P * P + 36 * d))
    if law == "coth":
        if P < 1e-3:
            xi = P / 3 - P ** 3 / 45
        else:
            xi = 1 / math.tanh(P) - 1 / P
        return xi * math.sqrt(1 + 1 / (P * P))
    raise KeyError(law)


def orders_between(lad, name, q="p", floor=False):
    """lad: dict n -> record. Returns list of (n1, n2, order)."""
    ns = sorted(lad)
    out = []
    for n1, n2 in zip(ns, ns[1:]):
        if floor:
            e1, e2 = lad[n1]["floors"][q], lad[n2]["floors"][q]
        else:
            a1, a2 = arm(lad[n1], name), arm(lad[n2], name)
            if not (a1 and a2):
                continue
            e1, e2 = a1[q], a2[q]
        out.append((n1, n2, math.log(e1 / e2) / math.log(n2 / n1)))
    return out


def ladders(recs, extra=()):
    lad = defaultdict(dict)
    for r in recs:
        lad[(flow_id(r["flow"]), r["nu"]) + tuple(r[k] for k in extra)][n_of(r)] = r
    return lad


# ======================================================================================== regime map: square/cubic
def regime(reg, V, recs, tag, label, d, expected, bad, src):
    """tag: 'Two' or 'Three'."""
    D = dict(cases_seen=len(recs), cases_expected=expected, truncated_lines=bad, sources=src)
    reg(f"Cal{tag}Seen", len(recs), f"{label}: regime-map cases with a record", src)
    reg(f"Cal{tag}Expected", expected if expected is not None else "--", f"{label}: cases of the design", "design")
    arms = ["SH", *LAWS, "cal_SH"]
    C = common(recs, arms)
    reg(f"Cal{tag}N", len(C), f"{label}: common set, cases on which SH, ST, metric, coth and the per-case pair on SH all "
        "converged", "x1", [ckey(r) for r in C])
    D["common"] = [ckey(r) for r in C]
    D["meshes_common"] = sorted({n_of(r) for r in C})
    reg(f"Cal{tag}MeshMax", max(D["meshes_common"]), f"{label}: largest n in the common set", "x1")
    # paired geometric means and recovered fractions over the common set
    D["gm"], D["frac"] = {}, {}
    for a in [*LAWS, "cal_SH"]:
        D["gm"][a] = {q: paired_gm(C, a, "SH", q) for q in ("u", "p", "H1", "d")}
        if a != "cal_SH":
            D["frac"][a] = {q: recovered(C, a, "SH", "cal_SH", q) for q in ("u", "p")}
    T = {"ST": "ST", "metric": "Metric", "coth": "Coth", "cal_SH": "Pair"}
    for a in [*LAWS, "cal_SH"]:
        for q, Q in (("u", "U"), ("p", "P")):
            reg(f"Cal{tag}{T[a]}{Q}", fr(D["gm"][a][q]),
                f"{label}: paired geometric mean of e_{q}({NAME[a]})/e_{q}(SH) over the common set", "x1")
            if a != "cal_SH":
                reg(f"Cal{tag}Frac{T[a]}{Q}", fpc(D["frac"][a][q]),
                    f"{label}: recovered fraction of {NAME[a]} in e_{q}: sum log(e_SH/e_arm) / sum log(e_SH/e_pair), "
                    "common set", "x1")
    reg(f"Cal{tag}PairDiv", fr(D["gm"]["cal_SH"]["d"]),
        f"{label}: paired geometric mean of e_div(per-case pair)/e_div(SH), common set", "x1")
    # by viscosity
    nus = sorted({r["nu"] for r in C}, reverse=True)
    D["by_nu"] = {}
    for nu in nus:
        S = [r for r in C if r["nu"] == nu]
        D["by_nu"][fnu(nu)] = dict(n=len(S), gm={a: {q: paired_gm(S, a, "SH", q) for q in ("u", "p")}
                                                  for a in [*LAWS, "cal_SH"]},
                                   frac={a: {q: recovered(S, a, "SH", "cal_SH", q) for q in ("u", "p")} for a in LAWS})
    hi, lo = nus[0], nus[-1]
    reg(f"Cal{tag}NuList", ", ".join(fnu(x) for x in sorted({r["nu"] for r in recs}, reverse=True)),
        f"{label}: viscosities of the roster, descending", "x1")
    reg(f"Cal{tag}NuHi", fnu(hi), f"{label}: largest viscosity of the common set", "x1")
    reg(f"Cal{tag}NuLo", fnu(lo), f"{label}: smallest viscosity of the common set", "x1")
    reg(f"Cal{tag}PairPNuHi", fr(D["by_nu"][fnu(hi)]["gm"]["cal_SH"]["p"]),
        f"{label}: GM e_p(pair)/e_p(SH) at the largest viscosity, common set ({D['by_nu'][fnu(hi)]['n']} cases)", "x1")
    reg(f"Cal{tag}PairPNuLo", fr(D["by_nu"][fnu(lo)]["gm"]["cal_SH"]["p"]),
        f"{label}: GM e_p(pair)/e_p(SH) at the smallest viscosity, common set ({D['by_nu'][fnu(lo)]['n']} cases)", "x1")
    reg(f"Cal{tag}PairNNuHi", D["by_nu"][fnu(hi)]["n"], f"{label}: common-set cases at the largest viscosity", "x1")
    reg(f"Cal{tag}PairNNuLo", D["by_nu"][fnu(lo)]["n"], f"{label}: common-set cases at the smallest viscosity", "x1")
    pu = [v["gm"]["cal_SH"]["u"] for v in D["by_nu"].values()]
    reg(f"Cal{tag}PairUByNu", f"{fr(min(pu))}--{fr(max(pu))}",
        f"{label}: range over viscosities of GM e_u(pair)/e_u(SH), common set", "x1")
    pp = [v["gm"]["cal_SH"]["p"] for v in D["by_nu"].values()]
    reg(f"Cal{tag}PairPByNu", f"{fr(min(pp))}--{fr(max(pp))}",
        f"{label}: range over viscosities of GM e_p(pair)/e_p(SH), common set", "x1")
    mono = all(x <= y for x, y in zip(pp, pp[1:])) or all(x >= y for x, y in zip(pp, pp[1:]))
    reg(f"Cal{tag}PairPMono", "changes monotonically" if mono else "does not change monotonically",
        f"{label}: whether GM e_p(pair)/e_p(SH) changes monotonically with the viscosity", "x1")
    nmin = min(v["n"] for v in D["by_nu"].values())
    reg(f"Cal{tag}ByNuMinN", nmin, f"{label}: fewest common-set cases at one viscosity", "x1")
    for a_, A_ in (("coth", "Coth"), ("ST", "ST"), ("metric", "Metric")):
        fp = [v["frac"][a_]["p"] for v in D["by_nu"].values()]
        reg(f"Cal{tag}Frac{A_}PByNu", f"{fpc(min(fp))}--{fpc(max(fp))}" if min(fp) >= 0 else
            f"{fpc(min(fp))} to {fpc(max(fp))}", f"{label}: range over viscosities of the recovered fraction of "
            f"{NAME[a_]} in e_p (common set at each viscosity)", "x1")
    fc = {nu: v["frac"]["coth"]["p"] for nu, v in D["by_nu"].items()}
    reg(f"Cal{tag}FracCothPNuHi", fpc(fc[fnu(hi)]), f"{label}: recovered fraction of coth in e_p at the largest "
        "viscosity", "x1")
    reg(f"Cal{tag}FracCothPNuLo", fpc(fc[fnu(lo)]), f"{label}: recovered fraction of coth in e_p at the smallest "
        "viscosity", "x1")
    numin = min(fc, key=fc.get)
    reg(f"Cal{tag}FracCothPMinNu", numin, f"{label}: viscosity with the smallest recovered fraction of coth", "x1")
    cu = [v["gm"]["coth"]["p"] / v["gm"]["cal_SH"]["p"] for v in D["by_nu"].values()]
    # per-case pairs: multipliers against the cell Peclet number
    P = [r for r in recs if arm(r, "cal_SH") and "pair" in arm(r, "cal_SH")]
    D["pairs"] = [dict(case=ckey(r), Pe=r["peclet"]["rms"], n=n_of(r), nu=r["nu"], cM=arm(r, "cal_SH")["pair"][0],
                       cC=arm(r, "cal_SH")["pair"][1]) for r in P]
    reg(f"Cal{tag}Pairs", len(P), f"{label}: cases with a converged per-case pair on SH", "x1")
    onb = [e for e in D["pairs"] if e["cC"] <= LOWER * (1 + ONB)]
    reg(f"Cal{tag}CCBound", len(onb), f"{label}: per-case pairs with c_C on its lower bound 1/128", "x1",
        [e["case"] for e in onb])
    cmb = [e for e in D["pairs"] if e["cM"] <= LOWER * (1 + ONB) or e["cM"] >= UPPER * (1 - ONB)]
    reg(f"Cal{tag}CMBound", len(cmb), f"{label}: per-case pairs with c_M on a bound of the box", "x1",
        [e["case"] for e in cmb])
    # per-case momentum multiplier under refinement, by viscosity: range over the flows on each mesh; per flow,
    # whether the distance |log(3 c_M)| from 1/3 shrinks with every refinement
    cmr = defaultdict(dict)
    for e in D["pairs"]:
        cmr[e["nu"]].setdefault(e["n"], []).append(e)
    D["cM_by_nu_mesh"] = {}
    D["cM_monotone"] = {}
    exceptions = []
    nus_p = sorted(cmr, reverse=True)
    for k, nu in enumerate(nus_p):
        ns = sorted(cmr[nu])
        D["cM_by_nu_mesh"][fnu(nu)] = {str(n): dict(n=len(cmr[nu][n]), lo=min(e["cM"] for e in cmr[nu][n]),
                                                    hi=max(e["cM"] for e in cmr[nu][n]),
                                                    gm=gm([e["cM"] for e in cmr[nu][n]]),
                                                    above=sum(e["cM"] > 1 / 3 for e in cmr[nu][n]))
                                       for n in ns}
        flows = defaultdict(dict)
        for n in ns:
            for e in cmr[nu][n]:
                flows[e["case"].split(", nu=")[0]][n] = e["cM"]
        mono = 0
        for fl, seq in flows.items():
            m = sorted(seq)
            bad = [(m1, m2) for m1, m2 in zip(m, m[1:]) if abs(math.log(3 * seq[m2])) > abs(math.log(3 * seq[m1])) + 1e-12]
            mono += not bad
            exceptions += [dict(flow=fl, nu=nu, meshes=[m1, m2], cM=[seq[m1], seq[m2]]) for m1, m2 in bad]
        endc = sum(abs(math.log(3 * seq[max(seq)])) < abs(math.log(3 * seq[min(seq)])) for seq in flows.values())
        D["cM_monotone"][fnu(nu)] = dict(flows=len(flows), monotone=mono, end_closer=endc)
        c0, c1 = D["cM_by_nu_mesh"][fnu(nu)][str(ns[0])], D["cM_by_nu_mesh"][fnu(nu)][str(ns[-1])]
        L = LETTER[k]
        reg(f"Cal{tag}CMNu{L}", fnu(nu), f"{label}: viscosity number {k + 1} (descending) with per-case pairs", "x1")
        reg(f"Cal{tag}CMCoarse{L}", f"{fm(c0['lo'])}--{fm(c0['hi'])}", f"{label}: range over the flows of the per-case "
            f"c_M at nu = {nu:g} on the coarsest mesh n = {ns[0]} ({c0['n']} flows)", "x1")
        reg(f"Cal{tag}CMFine{L}", f"{fm(c1['lo'])}--{fm(c1['hi'])}", f"{label}: range over the flows of the per-case "
            f"c_M at nu = {nu:g} on the finest mesh with pairs, n = {ns[-1]} ({c1['n']} flows)", "x1")
        reg(f"Cal{tag}CMNFine{L}", ns[-1], f"{label}: finest mesh with per-case pairs at nu = {nu:g}", "x1")
        reg(f"Cal{tag}CMNCoarse{L}", ns[0], f"{label}: coarsest mesh at nu = {nu:g}", "x1")
        reg(f"Cal{tag}CMMono{L}", f"{mono} of {len(flows)}", f"{label}: flows at nu = {nu:g} whose distance "
            "|log(3 c_M)| from 1/3 does not grow under any refinement", "x1")
    for k, nu in enumerate(nus_p):
        e = D["cM_monotone"][fnu(nu)]
        reg(f"Cal{tag}CMEnd{LETTER[k]}", f"{e['end_closer']} of {e['flows']}", f"{label}: flows at nu = {nu:g} whose "
            "per-case c_M is closer to 1/3 (in |log(3 c_M)|) on the finest than on the coarsest mesh", "x1")
    allc = None
    for nu in nus_p:                                  # descending: smallest nu such that every larger one qualifies
        e = D["cM_monotone"][fnu(nu)]
        if e["end_closer"] == e["flows"]:
            allc = nu
        else:
            break
    reg(f"Cal{tag}CMEndAllNu", fnu(allc) if allc is not None else "--", f"{label}: smallest viscosity such that at it "
        "and every larger viscosity the per-case c_M of every flow is closer to 1/3 on the finest than on the coarsest "
        "mesh", "x1")
    D["cM_exceptions"] = exceptions
    nflows = sum(v["flows"] for v in D["cM_monotone"].values())
    nmono = sum(v["monotone"] for v in D["cM_monotone"].values())
    reg(f"Cal{tag}CMMonoAll", nmono, f"{label}: (flow, viscosity) ladders whose per-case c_M moves towards 1/3 under "
        "every refinement", "x1")
    reg(f"Cal{tag}CMLadders", nflows, f"{label}: (flow, viscosity) ladders with per-case pairs", "x1")
    reg(f"Cal{tag}CMExc", len(exceptions), f"{label}: refinements in which |log(3 c_M)| grows", "x1",
        [f"{e['flow']}, nu={e['nu']:g}, n={e['meshes'][0]}->{e['meshes'][1]}" for e in exceptions])
    # viscosities at which the range over the flows on the finest mesh is closer to 1/3 than on the coarsest
    towards = []
    for nu in nus_p:
        e = D["cM_by_nu_mesh"][fnu(nu)]
        k0, k1 = min(e, key=int), max(e, key=int)
        dist = lambda f: max(abs(math.log(3 * f["lo"])), abs(math.log(3 * f["hi"])))
        if dist(e[k1]) < dist(e[k0]):
            towards.append(nu)
    D["cM_towards_viscosities"] = towards
    tmin = None
    for nu in nus_p:                                  # descending: contiguous from the largest viscosity
        if nu in towards:
            tmin = nu
        else:
            break
    reg(f"Cal{tag}CMTowardsNuMin", fnu(tmin) if tmin is not None else "--", f"{label}: smallest viscosity such that "
        "at it and every larger viscosity the range of the per-case c_M over the flows is closer to 1/3 (largest "
        "|log(3 c_M)|) on the finest than on the coarsest mesh", "x1")
    e_lo = D["cM_by_nu_mesh"][fnu(nus_p[-1])]
    k_lo = max(e_lo, key=int)
    reg(f"Cal{tag}CMGMFineLo", fr(e_lo[k_lo]["gm"]), f"{label}: geometric mean over the flows of the per-case c_M at "
        f"the smallest viscosity on the finest mesh n = {k_lo}", "x1")
    reg(f"Cal{tag}CMTowardsN", len(towards), f"{label}: viscosities at which the largest distance |log(3 c_M)| over "
        "the flows is smaller on the finest than on the coarsest mesh", "x1", [fnu(x) for x in towards])
    reg(f"Cal{tag}CMNuCount", len(nus_p), f"{label}: viscosities with per-case pairs", "x1")
    nmax_nu = nus_p[0]
    reg(f"Cal{tag}CMNu", fnu(nmax_nu), f"{label}: largest viscosity with a per-case pair", "x1")
    # Peclet bins
    bins = [(0, 0.25), (0.25, 1.0), (1.0, float("inf"))]
    D["pe_bins"] = []
    for blo, bhi in bins:
        s = [e for e in D["pairs"] if blo <= e["Pe"] < bhi]
        below = [e for e in s if e["cM"] < min(law_ratio(l, e["Pe"], d) for l in LAWS)]
        coth_r = [law_ratio("coth", e["Pe"], d) for e in s]
        D["pe_bins"].append(dict(bin=[blo, bhi], n=len(s), gm_cM=gm([e["cM"] for e in s]) if s else None,
                                 min_cM=min((e["cM"] for e in s), default=None),
                                 max_cM=max((e["cM"] for e in s), default=None),
                                 gm_coth_ratio=gm(coth_r) if s else None, below_every_law=len(below),
                                 below_cases=[e["case"] for e in below]))
    lowb, midb, hib = D["pe_bins"]
    reg(f"Cal{tag}PeLowN", lowb["n"], f"{label}: per-case pairs with rms cell Peclet number below 0.25", "x1")
    reg(f"Cal{tag}PeLowCM", fr(lowb["gm_cM"]) if lowb["n"] else "--",
        f"{label}: geometric mean of per-case c_M at rms cell Peclet number below 0.25", "x1")
    reg(f"Cal{tag}PeMidN", midb["n"], f"{label}: per-case pairs with rms cell Peclet number in [0.25, 1)", "x1")
    reg(f"Cal{tag}PeMidCM", fr(midb["gm_cM"]) if midb["n"] else "--",
        f"{label}: geometric mean of per-case c_M at rms cell Peclet number in [0.25, 1)", "x1")
    reg(f"Cal{tag}PeMidCoth", fr(midb["gm_coth_ratio"]) if midb["n"] else "--",
        f"{label}: geometric mean over the same cases of tau_M(coth)/tau_M(SH) at the rms cell Peclet number", "x1")
    reg(f"Cal{tag}PeHighN", hib["n"], f"{label}: per-case pairs with rms cell Peclet number at least 1", "x1")
    reg(f"Cal{tag}PeHighBelow", hib["below_every_law"],
        f"{label}: of these, pairs whose c_M lies below tau_M(law)/tau_M(SH) of ST, metric and coth evaluated at the rms "
        "cell Peclet number", "x1", hib["below_cases"])
    reg(f"Cal{tag}PeBelowOneN", lowb["n"] + midb["n"], f"{label}: per-case pairs with rms cell Peclet number below 1",
        "x1")
    reg(f"Cal{tag}PeHighMin", fm(hib["min_cM"]) if hib["n"] else "--",
        f"{label}: smallest per-case c_M at rms cell Peclet number at least 1", "x1")
    # the class limits 0.25 and 1 were chosen after the pairs had been seen; sensitivity of the middle class
    alts = []
    for blo in (0.15, 0.2, 0.25, 0.3, 0.35):
        for bhi in (0.75, 1.0, 1.25, 1.5):
            s_ = [e["cM"] for e in D["pairs"] if blo <= e["Pe"] < bhi]
            if s_:
                alts.append(dict(lo=blo, hi=bhi, n=len(s_), gm=gm(s_)))
    D["pe_mid_alternatives"] = alts
    if alts:
        reg(f"Cal{tag}PeMidAlt", f"{fr(min(a['gm'] for a in alts))}--{fr(max(a['gm'] for a in alts))}",
            f"{label}: range of the GM per-case c_M of the middle class when its limits vary over 0.15-0.35 and "
            "0.75-1.5", "x1")
    # coth more accurate in pressure than the per-case pair (the pair minimises F, not e_p)
    beat = [r for r in C if arm(r, "coth")["p"] < arm(r, "cal_SH")["p"]]
    reg(f"Cal{tag}CothBeatsPair", len(beat), f"{label}: common-set cases in which coth has a smaller e_p than the "
        "per-case pair", "x1", [ckey(r) for r in beat])
    beatF = [r for r in C if arm(r, "coth")["F"] < arm(r, "cal_SH")["F"] - 1e-9]
    reg(f"Cal{tag}CothBeatsPairF", len(beatF), f"{label}: common-set cases in which coth has a smaller objective F "
        "than the per-case pair (a local optimum of F over uniform pairs on SH)", "x1", [ckey(r) for r in beatF])
    # pressure error over floor and observed orders at the largest viscosity: every mean over the same flows at
    # every mesh (the flows on which the arm converged on every mesh where it was computed)
    lad = ladders(recs)
    nu_top = max(r["nu"] for r in recs)
    D["floor_ratio_top_nu"], D["orders_top_nu"] = {"nu": nu_top}, {}
    T2 = {"SH": "SH", "ST": "ST", "metric": "Metric", "coth": "Coth", "cal_SH": "Pair"}
    for a in ("SH", *LAWS, "cal_SH"):
        Ls = [L for (fid, nu), L in lad.items() if nu == nu_top]
        Ls_ok = [L for L in Ls if all(arm(r, a) for r in L.values() if a in r.get("arms", {}))]
        byn = defaultdict(list)
        for L in Ls_ok:
            for n, r in L.items():
                if arm(r, a):
                    byn[n].append(arm(r, a)["p"] / r["floors"]["p"])
        D["floor_ratio_top_nu"][a] = {int(n): [gm(v), len(v)] for n, v in sorted(byn.items())}
        D["floor_ratio_top_nu"][a + "_flows"] = len(Ls_ok)
        last = defaultdict(list)
        for L in Ls:
            for n1, n2, val in orders_between({n: r for n, r in L.items() if arm(r, a)}, a):
                last[(n1, n2)].append(val)
        D["orders_top_nu"][a] = {f"{k[0]}-{k[1]}": v for k, v in sorted(last.items())}
    nu_lo = min(r["nu"] for r in recs)
    fl = [v["p"] / r["floors"]["p"] for r in recs if r["nu"] == nu_lo for v in r.get("arms", {}).values() if ok(v)]
    mx = max(fl)
    reg(f"Cal{tag}FloorMaxLo", (f"{mx:.1e}".replace("e+0", "e+").replace("e+", "\\times10^{") + "}") if mx >= 1e3
        else fr(mx), f"{label}: largest e_p/floor of any converged arm solve at the smallest viscosity", "x1")
    reg(f"Cal{tag}TopNu", fnu(nu_top), f"{label}: largest viscosity of the roster", "x1")
    for a in ("SH", *LAWS, "cal_SH"):
        fr_ = {k: v for k, v in D["floor_ratio_top_nu"][a].items()}
        nlo, nhi = min(fr_), max(fr_)
        reg(f"Cal{tag}Floor{T2[a]}Lo", fr(fr_[nlo][0]),
            f"{label}: GM over flows of e_p/floor of {NAME[a]} at the largest viscosity on the coarsest mesh n={nlo} "
            f"({fr_[nlo][1]} flows)", "x1")
        reg(f"Cal{tag}Floor{T2[a]}Hi", fr(fr_[nhi][0]),
            f"{label}: GM over flows of e_p/floor of {NAME[a]} at the largest viscosity on the finest mesh n={nhi} "
            f"({fr_[nhi][1]} flows, the same at every mesh)", "x1")
        reg(f"Cal{tag}Floor{T2[a]}NLo", nlo, f"{label}: coarsest mesh of {NAME[a]} at the largest viscosity", "x1")
        reg(f"Cal{tag}Floor{T2[a]}NHi", nhi, f"{label}: finest mesh of {NAME[a]} at the largest viscosity", "x1")
        od = D["orders_top_nu"][a]
        kk = max(od, key=lambda s_: int(s_.split("-")[1]))
        reg(f"Cal{tag}Ord{T2[a]}", frange(min(od[kk]), max(od[kk]), fo),
            f"{label}: range over flows of the observed pressure order of {NAME[a]} between the two finest meshes "
            f"{kk} at the largest viscosity ({len(od[kk])} flows)", "x1")
        reg(f"Cal{tag}Ord{T2[a]}From", kk.split("-")[0], f"{label}: coarser mesh of that order", "x1")
        reg(f"Cal{tag}Ord{T2[a]}To", kk.split("-")[1], f"{label}: finer mesh of that order", "x1")
    # order gap between SH and coth (and ST) on the two finest meshes, per flow, by viscosity
    D["order_gap"] = {}
    for nu in sorted({r["nu"] for r in recs}, reverse=True):
        g_c, g_s = [], []
        for (fid, nu_), L in lad.items():
            if nu_ != nu:
                continue
            ns_ = sorted(n for n, r in L.items() if all(arm(r, x) for x in ("SH", "ST", "coth")))
            if len(ns_) < 2:
                continue
            n1, n2 = ns_[-2], ns_[-1]
            o = {x: math.log(arm(L[n1], x)["p"] / arm(L[n2], x)["p"]) / math.log(n2 / n1) for x in ("SH", "ST", "coth")}
            g_c.append(o["coth"] - o["SH"])
            g_s.append(o["ST"] - o["SH"])
        if g_c:
            D["order_gap"][fnu(nu)] = dict(flows=len(g_c), coth_minus_SH=[min(g_c), max(g_c)],
                                           ST_minus_SH=[min(g_s), max(g_s)])
    gtop = D["order_gap"][fnu(nu_top)]
    reg(f"Cal{tag}GapTop", frange(*gtop["coth_minus_SH"], fo), f"{label}: range over flows of the observed pressure "
        "order of coth minus that of SH on the two finest meshes at the largest viscosity", "x1")
    reg(f"Cal{tag}GapSTTop", frange(*gtop["ST_minus_SH"], fo), f"{label}: the same for ST minus SH", "x1")
    # failures and starts
    F = [(r, a) for r in recs for a, v in r.get("arms", {}).items() if not ok(v)]
    whole = [r for r in recs if "error" in r]
    D["failures"] = [dict(case=ckey(r), arm=a, message=str(r["arms"][a].get("failure"))[:160]) for r, a in F]
    D["whole_case_errors"] = [ckey(r) for r in whole]
    cnt = Counter((r["nu"], a) for r, a in F)
    D["failures_by_nu_arm"] = {f"{nu:g}|{a}": c for (nu, a), c in sorted(cnt.items())}
    reg(f"Cal{tag}FailArms", len(F), f"{label}: failed arm solves (all arms, failed after every start and the "
        "continuation)", "x1", [f"{ckey(r)} {a}" for r, a in F])
    reg(f"Cal{tag}FailCases", len({r['key'] for r, _ in F} | {r['key'] for r in whole}),
        f"{label}: cases with at least one failed arm", "x1")
    reg(f"Cal{tag}FailSH", sum(a == "SH" for _, a in F), f"{label}: failed solves of SH", "x1")
    nf = len(F)
    fl = sorted({(r["nu"], n_of(r)) for r, _ in F})
    reg(f"Cal{tag}FailPhrase", "no solve failed" if nf == 0 else
        (("one solve failed" if nf == 1 else f"{nf} solves failed") +
         (f" (at $\\nu={fnu(fl[0][0])}$, $n={fl[0][1]}$)" if len(fl) == 1 else
          f" (all at $\\nu\\le{fnu(max(x[0] for x in fl))}$)")), f"{label}: failed solves, as a phrase", "x1")
    reg(f"Cal{tag}FailNuMax", fnu(max((r["nu"] for r, _ in F), default=float("nan"))) if F else "--",
        f"{label}: largest viscosity with a failed solve", "x1")
    V[f"regime_{tag}"] = D
    return D, C


# ============================================================================================ starts and failures
START = {"given": "zero", "zero": "zero", "interpolant": "interpolant", "continuation4": "continuation",
         "continuation16": "continuation"}


def starts(reg, V, sets):
    """Every solve of every arm starts from zero; on failure from the nodal interpolant of the exact solution; on
    failure by continuation in the multipliers from (1, 1) in 4, then 16 steps. Every record states the branch that
    converged; a failed solve failed in all of them. Counted by set and arm."""
    D = {}
    for tag, label, recs, arms in sets:
        by = {}
        for a in arms:
            c = Counter()
            for r in recs:
                v = r.get("arms", {}).get(a)
                if v is None:
                    continue
                if ok(v):
                    c[START.get(v.get("start"), "not recorded")] += 1
                else:
                    c["failed"] += 1
            by[a] = dict(c)
        tot = Counter()
        for c in by.values():
            tot.update(c)
        D[tag] = dict(label=label, by_arm=by, total=dict(tot))
        assert tot.get("not recorded", 0) == 0, f"{label}: a converged solve states no start"
        reg(f"Cal{tag}Solves", sum(v for k, v in tot.items() if k != "failed"), f"{label}: converged solves", "records")
        reg(f"Cal{tag}Interp", tot.get("interpolant", 0), f"{label}: converged solves from the nodal-interpolant "
            "start (in the primary records the second start, after the zero start failed; in the control records "
            "the first start)", "records")
        reg(f"Cal{tag}Zero", tot.get("zero", 0), f"{label}: converged solves from the zero start", "records")
        reg(f"Cal{tag}Cont", tot.get("continuation", 0), f"{label}: converged solves that needed the continuation",
            "records")
        reg(f"Cal{tag}Failed", tot.get("failed", 0), f"{label}: failed solves (every start and the continuation "
            "failed)", "records")
    V["starts"] = D
    return D


def tab_starts(D):
    L = [r"\begin{tabular}{@{}l l r r r r@{}}", r"\toprule",
         r"cells & arm & zero start & interpolant & continuation & failed\\", r"\midrule"]
    for tag, e in D.items():
        lab = e["label"]
        for a, c in e["by_arm"].items():
            if not c:
                continue
            L.append(f"{lab} & {NAME.get(a, a)} & {c.get('zero', 0)} & {c.get('interpolant', 0)} & "
                     f"{c.get('continuation', 0)} & {c.get('failed', 0)}\\\\")
            lab = ""
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


# ============================================================================================ stretched cells
def stretched(reg, V, recs, expected, bad, src):
    D = dict(cases_seen=len(recs), cases_expected=expected, truncated_lines=bad, sources=src)
    arms = ["SH", "ST", "metric", "coth", "coth_dir", "cal_SH"]
    C = common(recs, arms)
    reg("CalStrSeen", len(recs), "stretched cells: cases with a record", src)
    reg("CalStrExpected", expected if expected is not None else "--", "stretched cells: cases of the design", "design")
    reg("CalStrN", len(C), "stretched cells: common set (all five laws and the per-case pair converged)", "x1",
        [ckey(r) for r in C])
    T = {"ST": "ST", "metric": "Metric", "coth": "Coth", "coth_dir": "Dir", "cal_SH": "Pair"}
    D["gm"], D["frac"] = {}, {}
    for a in ("ST", "metric", "coth", "coth_dir", "cal_SH"):
        D["gm"][a] = {q: paired_gm(C, a, "SH", q) for q in ("u", "p", "H1", "d")}
        for q, Q in (("u", "U"), ("p", "P")):
            reg(f"CalStr{T[a]}{Q}", fr(D["gm"][a][q]),
                f"stretched cells: GM e_{q}({NAME[a]})/e_{q}(SH), common set", "x1")
        if a != "cal_SH":
            D["frac"][a] = {q: recovered(C, a, "SH", "cal_SH", q) for q in ("u", "p")}
            for q, Q in (("u", "U"), ("p", "P")):
                reg(f"CalStrFrac{T[a]}{Q}", fpc(D["frac"][a][q]),
                    f"stretched cells: recovered fraction of {NAME[a]} in e_{q}, common set", "x1")
    best = max(D["frac"], key=lambda a: D["frac"][a]["p"])
    reg("CalStrBestLaw", NAME[best], "stretched cells: untuned law with the largest recovered fraction in e_p", "x1")
    reg("CalStrBestFracP", fpc(D["frac"][best]["p"]), "stretched cells: its recovered fraction in e_p", "x1")
    nneg = [NAME[a] for a in D["frac"] if D["gm"][a]["p"] > 1]
    reg("CalStrWorseThanSH", len(nneg), "stretched cells: untuned laws whose GM pressure error exceeds that of SH", "x1",
        nneg)
    D["by_nu"] = {}
    for nu in sorted({r["nu"] for r in C}, reverse=True):
        S = [r for r in C if r["nu"] == nu]
        D["by_nu"][fnu(nu)] = dict(n=len(S), gm={a: {q: paired_gm(S, a, "SH", q) for q in ("u", "p")}
                                                  for a in ("ST", "metric", "coth", "coth_dir", "cal_SH")},
                                   frac={a: {q: recovered(S, a, "SH", "cal_SH", q) for q in ("u", "p")}
                                         for a in ("ST", "metric", "coth", "coth_dir")})
    # per-case multiplier against the aspect ratio
    P = [r for r in recs if arm(r, "cal_SH") and "pair" in arm(r, "cal_SH")]
    rows = []
    for r in P:
        A = r["grid"][0] / r["grid"][1]
        cM, cC = arm(r, "cal_SH")["pair"]
        rows.append(dict(case=ckey(r), A=A, nu=r["nu"], Pe=r["peclet"]["rms"], cM=cM, cC=cC, over_A3=cM / (A / 3),
                         over_1_3A=cM * 3 * A, upper=cM >= UPPER * (1 - ONB)))
    D["pairs"] = rows
    nus = sorted({e["nu"] for e in rows}, reverse=True)
    As = sorted({e["A"] for e in rows})
    D["by_nu_A"] = {}
    for nu in nus:
        for A in As:
            s = [e for e in rows if e["nu"] == nu and e["A"] == A]
            if s:
                D["by_nu_A"][f"{nu:g}|{A:g}"] = dict(n=len(s), min_over_A3=min(e["over_A3"] for e in s),
                                                     max_over_A3=max(e["over_A3"] for e in s),
                                                     upper=sum(e["upper"] for e in s), gm_cM=gm([e["cM"] for e in s]),
                                                     min_cM=min(e["cM"] for e in s), max_cM=max(e["cM"] for e in s))
    nuH, Alo, Ahi = nus[0], As[0], As[-1]
    e1, e2 = D["by_nu_A"][f"{nuH:g}|{Alo:g}"], D["by_nu_A"][f"{nuH:g}|{Ahi:g}"]
    reg("CalStrNuHi", fnu(nuH), "stretched cells: larger viscosity", "x1")
    reg("CalStrNuLo", fnu(nus[-1]), "stretched cells: smaller viscosity", "x1")
    reg("CalStrALo", f"{Alo:g}", "stretched cells: smaller aspect ratio", "x1")
    reg("CalStrAHi", f"{Ahi:g}", "stretched cells: larger aspect ratio", "x1")
    reg("CalStrAThirdHi", f"{Ahi / 3:.2f}", "stretched cells: A/3 at the larger aspect ratio", "x1")
    reg("CalStrAThirdLo", f"{Alo / 3:.2f}", "stretched cells: A/3 at the smaller aspect ratio", "x1")
    reg("CalStrOverAThirdLo", f"{e1['min_over_A3']:.2f}--{e1['max_over_A3']:.2f}",
        f"stretched cells: range of c_M/(A/3) at the larger viscosity and A = {Alo:g} ({e1['n']} cases)", "x1")
    reg("CalStrCMLowA", f"{fm(e1['min_cM'])}--{fm(e1['max_cM'])}",
        f"stretched cells: range of per-case c_M at the larger viscosity and A = {Alo:g}", "x1")
    reg("CalStrLowAOne", "includes" if e1["min_cM"] <= 1 <= e1["max_cM"] else "excludes",
        f"stretched cells: whether the range of per-case c_M at the larger viscosity and A = {Alo:g} includes the "
        "default 1", "x1")
    for A_, T_ in ((Alo, "LowA"), (Ahi, "HighA")):
        e_ = D["by_nu_A"].get(f"{nus[-1]:g}|{A_:g}")
        reg(f"CalStrCMNuLo{T_}", f"{fm(e_['min_cM'])}--{fm(e_['max_cM'])}", f"stretched cells: range of per-case c_M "
            f"at the smaller viscosity and A = {A_:g} ({e_['n']} cases)", "x1")
    nb = sum(e["cM"] >= UPPER * (1 - ONB) or e["cM"] <= LOWER * (1 + ONB) for e in rows if e["nu"] == nus[-1])
    reg("CalStrBoundNuLo", nb, "stretched cells: per-case c_M on a bound of the box at the smaller viscosity", "x1")
    reg("CalStrNuLoN", sum(e["nu"] == nus[-1] for e in rows), "stretched cells: pairs at the smaller viscosity", "x1")
    reg("CalStrUpperHi", e2["upper"], f"stretched cells: per-case c_M on the upper bound 4 at the larger viscosity and "
        f"A = {Ahi:g}", "x1")
    reg("CalStrUpperHiOf", e2["n"], "stretched cells: cases in that group", "x1")
    reg("CalStrCMHighA", f"{fm(e2['min_cM'])}--{fm(e2['max_cM'])}",
        f"stretched cells: range of per-case c_M at the larger viscosity and A = {Ahi:g}", "x1")
    lowr = [e for e in rows if e["nu"] == nus[-1]]
    reg("CalStrCMNuLo", f"{fm(min(e['cM'] for e in lowr))}--{fm(max(e['cM'] for e in lowr))}",
        "stretched cells: range of per-case c_M at the smaller viscosity (both aspect ratios)", "x1")
    reg("CalStrOverShortMin", f"{min(e['over_1_3A'] for e in rows):.1f}",
        "stretched cells: smallest ratio of per-case c_M to 1/(3A), the value that gives tau = h_min^2/(12 nu)", "x1")
    offb = [e for e in rows if e["cC"] > LOWER * (1 + ONB)]
    hiv = [e for e in rows if e["nu"] == nuH]
    reg("CalStrOverShortMinHi", f"{min(e['over_1_3A'] for e in hiv):.1f}",
        "stretched cells: smallest ratio of per-case c_M to 1/(3A) at the larger viscosity", "x1")
    reg("CalStrCCOff", len(offb), "stretched cells: per-case pairs with c_C above its lower bound", "x1",
        [e["case"] for e in offb])
    reg("CalStrPairs", len(rows), "stretched cells: per-case pairs", "x1")
    F = [(r, a) for r in recs for a, v in r.get("arms", {}).items() if not ok(v)]
    reg("CalStrFailArms", len(F), "stretched cells: failed arm solves", "x1", [f"{ckey(r)} {a}" for r, a in F])
    V["stretched"] = D
    return D, C


# ============================================================================================ wall-graded meshes
def graded(reg, V, recs, ph, summ, expected, bad, src, ph_src):
    D = dict(cases_seen=len(recs), cases_expected=expected, truncated_lines=bad, sources=src)
    reg("CalGrSeen", len(recs), "wall-graded meshes: cases with a record", src)
    reg("CalGrExpected", expected if expected is not None else "--", "wall-graded meshes: cases of the design", "design")
    F = [(r, a) for r in recs for a, v in r.get("arms", {}).items() if not ok(v)]
    reg("CalGrFailArms", len(F), "wall-graded meshes: failed solves", "x8", [f"{ckey(r)} {a}" for r, a in F])
    # verdicts as written by the analysis of the study; counts re-derived below from the records and compared
    P = summ["predictions"]
    D["predictions"] = {k: dict(verdict=v["verdict"], counts=v["counts"]) for k, v in P.items()}
    for k in ("P1", "P2", "P3", "P4"):
        reg(f"CalGr{k.replace('1', 'One').replace('2', 'Two').replace('3', 'Three').replace('4', 'Four')}Verdict",
            P[k]["verdict"].split(" ")[0].lower(), f"verdict of prediction {k} as reported by the analysis of the study",
            "x8 summary")
    c = P["P1"]["counts"]
    reg("CalGrPOneWN", c["WN_order_at_least_1_8"], "P1: combinations with WN pressure order >= 1.8 (64 to 128)", "x8 summary")
    reg("CalGrPOneSH", c["SH_order_below_1_8"], "P1: combinations with SH pressure order < 1.8", "x8 summary")
    reg("CalGrPOneOf", c["of"], "P1: combinations", "x8 summary")
    reg("CalGrPOneNeed", c["need"], "P1: required count for each part", "x8 summary")
    c = P["P2"]["counts"]
    reg("CalGrPTwoLarger", c["larger_at_beta_2"], "P2: combinations with e_p(ST)/e_p(WN) larger at beta=2", "x8 summary")
    reg("CalGrPTwoNeedLarger", c["need_larger"], "P2: required", "x8 summary")
    reg("CalGrPTwoAbove", c["above_1_at_beta_2"], "P2: combinations with the ratio above 1 at beta=2", "x8 summary")
    reg("CalGrPTwoNeedAbove", c["need_above"], "P2: required", "x8 summary")
    reg("CalGrPTwoOf", c["of"], "P2: combinations", "x8 summary")
    c = P["P3"]["counts"]
    reg("CalGrPThreeWN", c["WN_smallest"], "P3: cases (n=64,128) in which WN has the smallest e_p", "x8 summary")
    reg("CalGrPThreeSH", c["SH_largest"], "P3: cases in which SH has the largest e_p", "x8 summary")
    reg("CalGrPThreeOf", c["of"], "P3: cases", "x8 summary")
    reg("CalGrPThreeNeed", c["need"], "P3: required", "x8 summary")
    c = P["P4"]["counts"]
    reg("CalGrPFourST", c["ST_below_0_5"], "P4: cases with per-case c_M on ST below 0.5", "x8 summary")
    reg("CalGrPFourWN", c["WN_in_0_5_2"], "P4: cases with per-case c_M on WN in [0.5, 2]", "x8 summary")
    reg("CalGrPFourOf", c["of"], "P4: cases", "x8 summary")
    reg("CalGrPFourNeed", c["need"], "P4: required", "x8 summary")
    # independent recount from the records (must agree with the analysis of the study)
    lad = ladders(recs, ("beta",))
    p1wn = p1sh = 0
    for (fid, nu, b), L in lad.items():
        if 64 in L and 128 in L:
            o = lambda a: math.log(arm(L[64], a)["p"] / arm(L[128], a)["p"]) / math.log(2)
            p1wn += o("WN") >= 1.8
            p1sh += o("SH") < 1.8
    big = [r for r in recs if n_of(r) in (64, 128) and all(arm(r, a) for a in GLAWS)]
    best = Counter(min(GLAWS, key=lambda a: arm(r, a)["p"]) for r in big)
    worst = Counter(max(GLAWS, key=lambda a: arm(r, a)["p"]) for r in big)
    p4 = [r for r in recs if r["beta"] == 2.0 and n_of(r) in (32, 64) and arm(r, "cal_ST") and arm(r, "cal_WN")]
    recount = dict(P1=[p1wn, p1sh], P3=[best["WN"], worst["SH"]],
                   P4=[sum(arm(r, "cal_ST")["pair"][0] < 0.5 for r in p4),
                       sum(0.5 <= arm(r, "cal_WN")["pair"][0] <= 2 for r in p4)])
    D["recount"] = recount
    agree = (recount["P1"] == [P["P1"]["counts"]["WN_order_at_least_1_8"], P["P1"]["counts"]["SH_order_below_1_8"]]
             and recount["P3"] == [P["P3"]["counts"]["WN_smallest"], P["P3"]["counts"]["SH_largest"]]
             and recount["P4"] == [P["P4"]["counts"]["ST_below_0_5"], P["P4"]["counts"]["WN_in_0_5_2"]])
    D["recount_agrees"] = agree
    if not agree:
        print("WARNING: recount of P1/P3/P4 from the records differs from the analysis summary:", recount)
    reg("CalGrBigN", len(big), "wall-graded meshes: cases with n = 64 or 128 and all six laws converged", "x8")
    for a, T in (("coth", "Coth"), ("coth_dir", "Dir"), ("metric", "Metric"), ("ST", "ST"), ("WN", "WN"), ("SH", "SH")):
        reg(f"CalGrBest{T}", best.get(a, 0), f"wall-graded meshes: cases (n = 64, 128) in which {NAME[a]} has the "
            "smallest e_p of the six untuned laws", "x8")
    reg("CalGrWorstMetric", worst.get("metric", 0), "wall-graded meshes: cases (n=64,128) in which metric has the "
        "largest e_p", "x8")
    # pressure error of each law relative to ST, by viscosity and grading (GM over flows and meshes, with range)
    D["rel_ST"] = {}
    for nu in sorted({r["nu"] for r in recs}, reverse=True):
        for b in sorted({r["beta"] for r in recs}):
            S = [r for r in recs if r["nu"] == nu and r["beta"] == b and all(arm(r, a) for a in GLAWS)]
            D["rel_ST"][f"{nu:g}|{b:g}"] = {a: dict(gm=paired_gm(S, a, "ST", "p"),
                                                    lo=min(arm(r, a)["p"] / arm(r, "ST")["p"] for r in S),
                                                    hi=max(arm(r, a)["p"] / arm(r, "ST")["p"] for r in S), n=len(S))
                                            for a in GLAWS}
    D["rel_ST_nu"] = {}
    for nu in sorted({r["nu"] for r in recs}, reverse=True):
        S = [r for r in recs if r["nu"] == nu and all(arm(r, a) for a in GLAWS)]
        D["rel_ST_nu"][f"{nu:g}"] = {a: dict(gm=paired_gm(S, a, "ST", "p"),
                                             lo=min(arm(r, a)["p"] / arm(r, "ST")["p"] for r in S),
                                             hi=max(arm(r, a)["p"] / arm(r, "ST")["p"] for r in S), n=len(S),
                                             gm_u=paired_gm(S, a, "ST", "u")) for a in GLAWS}
    nus = sorted({r["nu"] for r in recs}, reverse=True)
    reg("CalGrNuHi", fnu(nus[0]), "wall-graded meshes: larger viscosity", "x8")
    reg("CalGrNuLo", fnu(nus[-1]), "wall-graded meshes: smaller viscosity", "x8")
    for nu, T in ((nus[0], "Hi"), (nus[-1], "Lo")):
        e = D["rel_ST_nu"][f"{nu:g}"]
        for a, A in (("coth", "Coth"), ("WN", "WN"), ("SH", "SH"), ("metric", "Metric"), ("coth_dir", "Dir")):
            reg(f"CalGr{A}ST{T}", fr(e[a]["gm"]), f"wall-graded meshes: GM e_p({NAME[a]})/e_p(ST) over flows, gradings "
                f"and meshes at nu = {nu:g} ({e[a]['n']} cases)", "x8")
            reg(f"CalGr{A}ST{T}Range", f"{fr(e[a]['lo'])}--{fr(e[a]['hi'])}",
                f"wall-graded meshes: range of e_p({NAME[a]})/e_p(ST) at nu = {nu:g}", "x8")
        reg(f"CalGrN{T}", e["coth"]["n"], f"wall-graded meshes: cases at nu = {nu:g} with all six laws", "x8")
    # WN against coth
    wc = [arm(r, "WN")["p"] / arm(r, "coth")["p"] for r in big]
    reg("CalGrWNCothRange", f"{fr(min(wc))}--{fr(max(wc))}", "wall-graded meshes: range of e_p(WN)/e_p(coth) over the "
        "cases with n = 64, 128", "x8")
    # wall shares and error over floor on the finest mesh
    nfin = max(n_of(r) for r in recs)
    fin = [r for r in recs if n_of(r) == nfin and all(arm(r, a) for a in GLAWS)]
    D["finest"] = dict(n=nfin, cases=len(fin),
                       wall_median={a: float(np.median([arm(r, a)["wall"]["p"] for r in fin])) for a in GLAWS},
                       wall_range={a: [min(arm(r, a)["wall"]["p"] for r in fin), max(arm(r, a)["wall"]["p"] for r in fin)]
                                   for a in GLAWS},
                       area_fraction=[min(arm(r, "SH")["wall"]["area_fraction"] for r in fin),
                                      max(arm(r, "SH")["wall"]["area_fraction"] for r in fin)],
                       over_floor={a: gm([arm(r, a)["p"] / r["floors"]["p"] for r in fin]) for a in GLAWS})
    reg("CalGrNFine", nfin, "wall-graded meshes: finest mesh", "x8")
    for a, A in (("SH", "SH"), ("ST", "ST"), ("coth", "Coth"), ("WN", "WN"), ("coth_dir", "Dir"), ("metric", "Metric")):
        reg(f"CalGrWall{A}", fpc(D["finest"]["wall_median"][a]), f"wall-graded meshes: median over the {len(fin)} cases "
            f"on the finest mesh of the share of the squared pressure error of {NAME[a]} in the two wall layers", "x8")
        reg(f"CalGrFloor{A}", fr(D["finest"]["over_floor"][a]), f"wall-graded meshes: GM of e_p/floor of {NAME[a]} on "
            "the finest mesh", "x8")
    reg("CalGrArea", f"{fpc(D['finest']['area_fraction'][0])}--{fpc(D['finest']['area_fraction'][1])}"
        if abs(D['finest']['area_fraction'][0] - D['finest']['area_fraction'][1]) > 5e-3 else fpc(D['finest']['area_fraction'][0]),
        "wall-graded meshes: area share of the two wall layers on the finest mesh", "x8")
    # observed pressure orders between the two finest meshes, by viscosity
    D["orders"] = {}
    for nu in nus:
        for a in GLAWS:
            v = []
            for (fid, nu_, b), L in lad.items():
                if nu_ != nu:
                    continue
                o = orders_between(L, a)
                if o:
                    v.append(o[-1][2])
            D["orders"][f"{nu:g}|{a}"] = v
    for nu, T in ((nus[0], "Hi"), (nus[-1], "Lo")):
        for a, A in (("SH", "SH"), ("WN", "WN"), ("coth", "Coth"), ("ST", "ST")):
            v = D["orders"][f"{nu:g}|{a}"]
            reg(f"CalGrOrd{A}{T}", frange(min(v), max(v), fo), f"wall-graded meshes: range over flows and gradings "
                f"of the observed pressure order of {NAME[a]} between the two finest meshes at nu = {nu:g}", "x8")
    for nu, T in ((nus[0], "Hi"), (nus[-1], "Lo")):
        v = D["orders"][f"{nu:g}|SH"]
        reg(f"CalGrSHBelow{T}", sum(x < 1.8 for x in v), f"wall-graded meshes: combinations at nu = {nu:g} with the "
            "observed pressure order of SH between n = 64 and 128 below 1.8", "x8")
        reg(f"CalGrComb{T}", len(v), f"wall-graded meshes: (flow, grading) combinations at nu = {nu:g}", "x8")
    # per-case multipliers
    cal = [r for r in recs if arm(r, "cal_ST") and arm(r, "cal_WN")]
    D["pairs"] = [dict(case=ckey(r), ST=arm(r, "cal_ST")["pair"], WN=arm(r, "cal_WN")["pair"]) for r in cal]
    for nu, T in ((nus[0], "Hi"), (nus[-1], "Lo")):
        s = [r for r in cal if r["nu"] == nu]
        for a, A in (("cal_ST", "ST"), ("cal_WN", "WN")):
            v = [arm(r, a)["pair"][0] for r in s]
            reg(f"CalGrCM{A}{T}", f"{fm(min(v))}--{fm(max(v))}", f"wall-graded meshes: range of the per-case c_M on "
                f"{a[4:]} at nu = {nu:g} ({len(v)} cases)", "x8")
        lb = [r for r in s if min(arm(r, "cal_ST")["pair"][0], arm(r, "cal_WN")["pair"][0]) <= 2 * LOWER]
        reg(f"CalGrCMLow{T}", len(lb), f"wall-graded meshes: cases at nu = {nu:g} with a per-case c_M (ST or WN) at most "
            "twice the lower bound 1/128", "x8", [ckey(r) for r in lb])
        reg(f"CalGrCalN{T}", len(s), f"wall-graded meshes: cases with both per-case pairs at nu = {nu:g}", "x8")
    reg("CalGrCCBound", sum(arm(r, "cal_ST")["pair"][1] <= LOWER * (1 + ONB) and
                            arm(r, "cal_WN")["pair"][1] <= LOWER * (1 + ONB) for r in cal),
        "wall-graded meshes: cases in which both per-case pairs have c_C on its lower bound", "x8")
    reg("CalGrCalN", len(cal), "wall-graded meshes: cases with both per-case pairs", "x8")
    # recovered fractions of the SH -> per-case pair on ST log gain
    Cf = common(recs, [*GLAWS, "cal_ST"])
    D["frac_to_calST"] = {a: {q: recovered(Cf, a, "SH", "cal_ST", q) for q in ("u", "p")} for a in GLAWS if a != "SH"}
    reg("CalGrFracN", len(Cf), "wall-graded meshes: common set of the six laws and the per-case pair on ST", "x8")
    for a, A in (("coth", "Coth"), ("WN", "WN"), ("ST", "ST"), ("metric", "Metric"), ("coth_dir", "Dir")):
        reg(f"CalGrFrac{A}P", fpc(D["frac_to_calST"][a]["p"]), f"wall-graded meshes: recovered fraction in e_p of "
            f"{NAME[a]} (gain from SH to the per-case pair on ST)", "x8")
    reg("CalGrCalSTP", fr(paired_gm(Cf, "cal_ST", "SH", "p")), "wall-graded meshes: GM e_p(pair on ST)/e_p(SH)", "x8")
    reg("CalGrCalWNST", fr(paired_gm(Cf, "cal_WN", "cal_ST", "p")) if all(arm(r, "cal_WN") for r in Cf) else "--",
        "wall-graded meshes: GM e_p(pair on WN)/e_p(pair on ST)", "x8")
    # post hoc control
    PHd = {r["key"]: r for r in ph}
    both = [(r, PHd[r["key"]]) for r in recs if r["key"] in PHd]
    good = [(r, q) for r, q in both if all(arm(q, a) for a in PH_ARMS) and all(arm(r, a) for a in ("ST", "WN", "coth"))]
    D["posthoc"] = dict(cases=len(ph), expected=expected, sources=ph_src, complete=len(ph) >= (expected or 0),
                        failures=[f"{ckey(q)} {a}" for q in ph for a, v in q["arms"].items() if not ok(v)])
    reg("CalPhSeen", len(ph), "post hoc control on graded meshes: cases with a record", ph_src)
    reg("CalPhN", len(good), "post hoc control: cases with every post hoc arm and ST, WN, coth converged", "x8 post hoc",
        [ckey(r) for r, _ in good])
    reg("CalPhComplete", "complete" if D["posthoc"]["complete"] else "incomplete",
        "post hoc control: whether every case of the graded roster has a record", "x8 post hoc")
    reg("CalPhNote", "" if D["posthoc"]["complete"] else
        f"\\pending{{post hoc control incomplete: {len(ph)} of {expected} cases; re-run the generator}}",
        "post hoc control: visible marker while the post hoc records are incomplete (empty when complete)",
        "x8 post hoc")
    reg("CalPhFail", len(D["posthoc"]["failures"]), "post hoc control: failed solves", "x8 post hoc",
        D["posthoc"]["failures"])
    if good:
        def val(r, q, k):
            return (arm(q, k) if k in PH_ARMS else arm(r, k))["p"]

        def rat(num, den):
            return [val(r, q, num) / val(r, q, den) for r, q in good]
        g = lambda num, den: gm(rat(num, den))
        rngs = lambda num, den: (min(rat(num, den)), max(rat(num, den)))
        D["posthoc"]["gm"] = {f"{a}/{b}": g(a, b) for a, b in (("ST", "coth"), ("ST_c", "coth"), ("WN", "coth"),
                                                                ("WN_c", "coth"), ("ST_0", "coth_0"), ("WN_0", "coth_0"),
                                                                ("ST_0", "coth"), ("coth_0", "coth"), ("WN_c", "ST_c"))}
        D["posthoc"]["range"] = {f"{a}/{b}": rngs(a, b) for a, b in (("ST_c", "coth"), ("WN_c", "coth"),
                                                                     ("ST", "coth"), ("coth_0", "coth"))}
        num = sum(math.log((arm(r, "ST"))["p"] / arm(q, "ST_c")["p"]) for r, q in good)
        den = sum(math.log(arm(r, "ST")["p"] / arm(r, "coth")["p"]) for r, q in good)
        D["posthoc"]["share_ST_gap"] = num / den
        num = sum(math.log((arm(r, "WN"))["p"] / arm(q, "WN_c")["p"]) for r, q in good)
        den = sum(math.log(arm(r, "WN")["p"] / arm(r, "coth")["p"]) for r, q in good)
        D["posthoc"]["share_WN_gap"] = num / den
        reg("CalPhSTCoth", fr(g("ST", "coth")), "post hoc control: GM e_p(ST)/e_p(coth) on its cases", "x8, x8 post hoc")
        reg("CalPhSTcCoth", fr(g("ST_c", "coth")), "post hoc control: GM e_p(ST momentum, coth continuity)/e_p(coth)",
            "x8 post hoc")
        lo, hi = rngs("ST_c", "coth")
        reg("CalPhSTcCothRange", f"{fr(lo)}--{fr(hi)}", "post hoc control: range of e_p(ST momentum, coth continuity)/"
            "e_p(coth)", "x8 post hoc")
        reg("CalPhWNCoth", fr(g("WN", "coth")), "post hoc control: GM e_p(WN)/e_p(coth)", "x8, x8 post hoc")
        reg("CalPhWNcCoth", fr(g("WN_c", "coth")), "post hoc control: GM e_p(WN momentum, coth continuity)/e_p(coth)",
            "x8 post hoc")
        lo, hi = rngs("WN_c", "coth")
        reg("CalPhWNcCothRange", f"{fr(lo)}--{fr(hi)}", "post hoc control: range of e_p(WN momentum, coth continuity)/"
            "e_p(coth)", "x8 post hoc")
        reg("CalPhShareST", fpc(D["posthoc"]["share_ST_gap"]), "post hoc control: share of the log pressure gap between "
            "ST and coth removed by giving ST the continuity parameter of coth: sum log(e_ST/e_STc) / sum "
            "log(e_ST/e_coth)", "x8, x8 post hoc")
        reg("CalPhShareWN", fpc(D["posthoc"]["share_WN_gap"]), "post hoc control: the same for WN", "x8, x8 post hoc")
        reg("CalPhNoneCoth", fr(g("coth_0", "coth")), "post hoc control: GM e_p(coth without grad-div)/e_p(coth)",
            "x8, x8 post hoc")
        reg("CalPhSTnoneCothnone", fr(g("ST_0", "coth_0")), "post hoc control: GM e_p(ST without grad-div)/e_p(coth "
            "without grad-div)", "x8 post hoc")
        reg("CalPhWNnoneCothnone", fr(g("WN_0", "coth_0")), "post hoc control: GM e_p(WN without grad-div)/e_p(coth "
            "without grad-div)", "x8 post hoc")
        for k_, base, T_ in (("ST_0", "ST", "ST"), ("WN_0", "WN", "WN"), ("coth_0", "coth", "Coth")):
            v = rat(k_, base)
            reg(f"CalPhNoGd{T_}", fr(gm(v)), f"post hoc control: GM e_p({NAME[k_]})/e_p({NAME[base]}), removing "
                "the grad-div term", "x8, x8 post hoc")
            reg(f"CalPhNoGdLower{T_}", sum(x < 1 for x in v), f"post hoc control: cases in which removing the "
                f"grad-div term lowers e_p of {NAME[base]}", "x8, x8 post hoc")
        reg("CalPhSTnoneCoth", fr(g("ST_0", "coth")), "post hoc control: GM e_p(ST without grad-div)/e_p(coth)",
            "x8, x8 post hoc")
        reg("CalPhSTnoneBelowCoth", sum(x < 1 for x in rat("ST_0", "coth")), "post hoc control: cases with "
            "e_p(ST without grad-div) < e_p(coth)", "x8, x8 post hoc")
        reg("CalPhWNnoneCoth", fr(g("WN_0", "coth")), "post hoc control: GM e_p(WN without grad-div)/e_p(coth)",
            "x8, x8 post hoc")
    V["graded"] = D
    return D


# ============================================================================================ post hoc factorial
def factorial(reg, V, F, X, tag, label):
    Xd = {r["key"]: r for r in X}
    D = dict(cases=len(F))
    fails = [(r, a) for r in F for a, v in r["arms"].items() if not ok(v)]
    D["failures"] = [f"{ckey(r)} {a}" for r, a in fails]
    full = [r for r in F if all(arm(r, a) for a in FAC)]
    withpair = [r for r in full if r["key"] in Xd and arm(Xd[r["key"]], "cal_SH")]
    reg(f"CalFac{tag}Seen", len(F), f"post hoc factorial, {label}: cases with a record", "factorial")
    reg(f"CalFac{tag}Full", len(full), f"post hoc factorial, {label}: cases with all four arms converged", "factorial")
    reg(f"CalFac{tag}N", len(withpair), f"post hoc factorial, {label}: cases with all four arms and the per-case pair",
        "factorial, x1", [ckey(r) for r in withpair])
    reg(f"CalFac{tag}FailArms", len(fails), f"post hoc factorial, {label}: failed solves", "factorial",
        D["failures"])
    reg(f"CalFac{tag}FailCases", len({r['key'] for r, _ in fails}), f"post hoc factorial, {label}: cases with a failed "
        "arm", "factorial")
    # consistency: the default arm equals SH of the regime map
    dev = [abs(arm(r, "c1_1")["p"] / arm(Xd[r["key"]], "SH")["p"] - 1) for r in withpair if arm(Xd[r["key"]], "SH")]
    D["default_vs_SH_max_rel_diff"] = max(dev) if dev else None
    pr = lambda r, q: arm(Xd[r["key"]], "cal_SH")[q]
    D["gm"] = {a: {q: gm([arm(r, a)[q] / arm(r, "c1_1")[q] for r in withpair]) for q in ("u", "p", "d")}
               for a in FAC[1:]}
    D["gm"]["pair"] = {q: gm([pr(r, q) / arm(r, "c1_1")[q] for r in withpair]) for q in ("u", "p", "d")}
    D["frac"] = {a: {q: sum(math.log(arm(r, "c1_1")[q] / arm(r, a)[q]) for r in withpair) /
                     sum(math.log(arm(r, "c1_1")[q] / pr(r, q)) for r in withpair) for q in ("u", "p")}
                 for a in FAC[1:]}
    T = {"c3_1": "M", "c1_b": "C", "c3_b": "B", "pair": "Pair"}
    for a in (*FAC[1:], "pair"):
        for q, Q in (("u", "u"), ("p", "p"), ("d", "d")):
            reg(f"CalFac{tag}{T[a]}{Q}", fr(D["gm"][a][q]), f"post hoc factorial, {label}: GM e_{q}({a})/e_{q}(default), "
                "cases with all arms and the pair", "factorial, x1")
        if a != "pair":
            for q in ("u", "p"):
                reg(f"CalFac{tag}Frac{T[a]}{q}", fpc(D["frac"][a][q]), f"post hoc factorial, {label}: fraction of the "
                    f"log e_{q} gain from the default to the per-case pair recovered by {a}", "factorial, x1")
    # by viscosity and mesh
    nus = sorted({r["nu"] for r in withpair}, reverse=True)
    D["by_nu"] = {}
    for nu in nus:
        S = [r for r in withpair if r["nu"] == nu]
        e = dict(n=len(S), gm={a: {q: gm([arm(r, a)[q] / arm(r, "c1_1")[q] for r in S]) for q in ("u", "p", "d")}
                               for a in FAC[1:]},
                 pair={q: gm([pr(r, q) / arm(r, "c1_1")[q] for r in S]) for q in ("u", "p")}, by_n={})
        e["product_p"] = e["gm"]["c3_1"]["p"] * e["gm"]["c1_b"]["p"]
        for n in sorted({n_of(r) for r in S}):
            Sn = [r for r in S if n_of(r) == n]
            e["by_n"][str(n)] = dict(n=len(Sn), p={a: gm([arm(r, a)["p"] / arm(r, "c1_1")["p"] for r in Sn])
                                                   for a in FAC[1:]})
        D["by_nu"][fnu(nu)] = e
    top = D["by_nu"][fnu(nus[0])]
    reg(f"CalFac{tag}NuHi", fnu(nus[0]), f"post hoc factorial, {label}: largest viscosity", "factorial")
    reg(f"CalFac{tag}ProdHi", fr(top["product_p"]), f"post hoc factorial, {label}: product of the GM pressure ratios of "
        "(1/3,1) and (1,1/128) at the largest viscosity", "factorial")
    reg(f"CalFac{tag}BothHi", fr(top["gm"]["c3_b"]["p"]), f"post hoc factorial, {label}: GM pressure ratio of "
        "(1/3,1/128) at the largest viscosity", "factorial")
    reg(f"CalFac{tag}MHi", fr(top["gm"]["c3_1"]["p"]), f"post hoc factorial, {label}: GM pressure ratio of (1/3,1) at "
        "the largest viscosity", "factorial")
    reg(f"CalFac{tag}CHi", fr(top["gm"]["c1_b"]["p"]), f"post hoc factorial, {label}: GM pressure ratio of (1,1/128) "
        "at the largest viscosity", "factorial")
    # half-order pattern of the momentum constant alone at the two largest viscosities
    ex = []
    for nu in nus[:2]:
        Sall = [r for r in full if r["nu"] == nu]
        bn = {str(n): gm([arm(r, "c3_1")["p"] / arm(r, "c1_1")["p"] for r in Sall if n_of(r) == n])
              for n in sorted({n_of(r) for r in Sall})}
        ns = sorted(int(k) for k in bn)
        for n1, n2 in zip(ns, ns[1:]):
            r1, r2 = bn[str(n1)], bn[str(n2)]
            ex.append(dict(nu=nu, n=[n1, n2], ratio=[r1, r2], exponent=math.log(r1 / r2) / math.log(n2 / n1)))
    D["momentum_exponents"] = ex
    if ex:
        lo, hi = min(e["exponent"] for e in ex), max(e["exponent"] for e in ex)
        reg(f"CalFac{tag}ExpLo", fo(lo), f"post hoc factorial, {label}: smallest observed exponent of the decay of GM "
            "e_p(1/3,1)/e_p(default) per mesh refinement, two largest viscosities", "factorial")
        reg(f"CalFac{tag}ExpHi", fo(hi), f"post hoc factorial, {label}: largest such exponent", "factorial")
        fac = [e["ratio"][1] / e["ratio"][0] for e in ex if e["n"][1] == 2 * e["n"][0]]
        reg(f"CalFac{tag}HalvLo", fr(min(fac)) if fac else "--", f"post hoc factorial, {label}: smallest factor by which "
            "that ratio changes per mesh halving", "factorial")
        reg(f"CalFac{tag}HalvHi", fr(max(fac)) if fac else "--", f"post hoc factorial, {label}: largest such factor",
            "factorial")
        D["half_order_supported"] = bool(0.35 <= lo and hi <= 0.65)
        reg(f"CalFac{tag}NuSecond", fnu(nus[1]), f"post hoc factorial, {label}: second-largest viscosity", "factorial")
    # every case with all four arms (with or without a per-case pair), by viscosity
    D["by_nu_all"] = {}
    for nu in sorted({r["nu"] for r in full}, reverse=True):
        S = [r for r in full if r["nu"] == nu]
        D["by_nu_all"][fnu(nu)] = dict(n=len(S), p={a: gm([arm(r, a)["p"] / arm(r, "c1_1")["p"] for r in S])
                                                     for a in FAC[1:]},
                                       u={a: gm([arm(r, a)["u"] / arm(r, "c1_1")["u"] for r in S]) for a in FAC[1:]})
    # viscosities at which the momentum constant alone does not lower the pressure error (definition of the first
    # version of this section, kept: the largest nu* such that at every nu <= nu* the GM pressure ratio of (1/3,1) to
    # the default is at least 0.95), now over EVERY case with the four arms at that viscosity
    nus_all = sorted(D["by_nu_all"], key=float)
    lowset = []
    for nu in nus_all:
        if D["by_nu_all"][nu]["p"]["c3_1"] >= 0.95:
            lowset.append(nu)
        else:
            break
    D["no_gain_viscosities"] = lowset
    if lowset:
        v = [D["by_nu_all"][nu]["p"]["c3_1"] for nu in lowset]
        reg(f"CalFac{tag}NoGainNu", max(lowset, key=float), f"post hoc factorial, {label}: largest viscosity nu* such "
            "that at every viscosity up to nu* the GM e_p(1/3,1)/e_p(default) over all cases with the four arms is at "
            "least 0.95", "factorial")
        reg(f"CalFac{tag}NoGainRange", f"{fr(min(v))}--{fr(max(v))}", f"post hoc factorial, {label}: range of that GM "
            "ratio over those viscosities (all cases with the four arms)", "factorial")
        reg(f"CalFac{tag}NoGainN", sum(D["by_nu_all"][nu]["n"] for nu in lowset), f"post hoc factorial, {label}: "
            "cases at those viscosities", "factorial")
    else:
        reg(f"CalFac{tag}NoGainNu", "--", f"post hoc factorial, {label}: no viscosity without gain", "factorial")
        reg(f"CalFac{tag}NoGainRange", "--", f"post hoc factorial, {label}: (none)", "factorial")
        reg(f"CalFac{tag}NoGainN", 0, f"post hoc factorial, {label}: (none)", "factorial")
    nx = nus_all[1:3]
    vv = [D["by_nu_all"][nu]["p"]["c3_1"] for nu in nx]
    reg(f"CalFac{tag}MNextNu", f"$\\nu={nx[0]}$ and ${nx[1]}$" if len(nx) == 2 else "--", f"post hoc factorial, {label}: second and "
        "third smallest viscosities", "factorial")
    reg(f"CalFac{tag}MNext", f"{fr(min(vv))}--{fr(max(vv))}" if vv else "--", f"post hoc factorial, {label}: range of GM "
        "e_p(1/3,1)/e_p(default) over the second and third smallest viscosities, all cases with the four arms", "factorial")
    bm = defaultdict(list)
    for r in full:
        if r["nu"] in [float(x) for x in nx]:
            bm[n_of(r)].append(arm(r, "c3_1")["p"] / arm(r, "c1_1")["p"])
    gmn = {n: gm(v) for n, v in sorted(bm.items())}
    if gmn:
        nfin = max(gmn)
        byv = defaultdict(dict)
        for r in full:
            if r["nu"] in [float(x) for x in nx]:
                byv[r["nu"]].setdefault(n_of(r), []).append(arm(r, "c3_1")["p"] / arm(r, "c1_1")["p"])
        allv = [gm(v) for d_ in byv.values() for v in d_.values()]
        fin = [gm(d_[nfin]) for d_ in byv.values() if nfin in d_]
        reg(f"CalFac{tag}MNextMax", fr(max(allv)), f"post hoc factorial, {label}: largest GM e_p(1/3,1)/e_p(default) "
            "over the meshes at the second and third smallest viscosities (GM over the flows of one viscosity and mesh)",
            "factorial")
        reg(f"CalFac{tag}MNextFine", f"{fr(min(fin))}--{fr(max(fin))}" if len(fin) > 1 else fr(fin[0]),
            f"post hoc factorial, {label}: that ratio on the finest mesh n = {nfin}, at the two viscosities", "factorial")
        reg(f"CalFac{tag}MNextNFine", nfin, f"post hoc factorial, {label}: finest mesh of the factorial", "factorial")
    reg(f"CalFac{tag}MSecondNu", nus_all[1], f"post hoc factorial, {label}: second smallest viscosity", "factorial")
    reg(f"CalFac{tag}MSecond", fr(D["by_nu_all"][nus_all[1]]["p"]["c3_1"]), f"post hoc factorial, {label}: GM "
        "e_p(1/3,1)/e_p(default) at the second smallest viscosity, all cases with the four arms", "factorial")
    lo_nu = nus_all[0]
    reg(f"CalFac{tag}NuLo", lo_nu, f"post hoc factorial, {label}: smallest viscosity", "factorial")
    reg(f"CalFac{tag}MLo", fr(D["by_nu_all"][lo_nu]["p"]["c3_1"]), f"post hoc factorial, {label}: GM "
        "e_p(1/3,1)/e_p(default) at the smallest viscosity, all cases with the four arms", "factorial")
    reg(f"CalFac{tag}MLoN", D["by_nu_all"][lo_nu]["n"], f"post hoc factorial, {label}: those cases", "factorial")
    # per flow: factor per mesh halving of e_p(1/3,1)/e_p(default) at the two largest viscosities
    pf = []
    lad = ladders(full)
    for (fid, nu), L in lad.items():
        if fnu(nu) not in [fnu(x) for x in nus[:2]]:
            continue
        ns_ = sorted(L)
        for n1, n2 in zip(ns_, ns_[1:]):
            if n2 == 2 * n1:
                r1 = arm(L[n1], "c3_1")["p"] / arm(L[n1], "c1_1")["p"]
                r2 = arm(L[n2], "c3_1")["p"] / arm(L[n2], "c1_1")["p"]
                pf.append(r2 / r1)
    D["halving_per_flow"] = pf
    if pf:
        reg(f"CalFac{tag}HalvFlow", f"{fr(min(pf))}--{fr(max(pf))}", f"post hoc factorial, {label}: range over flows "
            "and mesh pairs of the per-halving factor of e_p(1/3,1)/e_p(default), two largest viscosities", "factorial")
    V[f"factorial_{tag}"] = D
    return D


# ========================================================================================== E1 and E2 (divergence)
def divergence(reg, V, e_summary, sets):
    rows = {(r["set"], flow_id(r["flow"]), r["nu"], tuple(r["grid"])): r for r in e_summary["e1"]["rows"]}
    out, pe = defaultdict(list), defaultdict(list)
    for s, recs in sets.items():
        for r in recs:
            k = (s, flow_id(r["flow"]), r["nu"], tuple(r["grid"]))
            if k not in rows:
                continue
            dI = rows[k]["d_interp"]
            for a, v in r["arms"].items():
                if ok(v):
                    out[a].append(v["d"] / dI)
                    pe[a].append(r["peclet"]["rms"])
    D = {a: dict(n=len(v), median=float(np.median(v)), lo=min(v), hi=max(v),
                 within5=int(sum(abs(x - 1) <= 0.05 for x in v))) for a, v in out.items()}
    allv = [x for v in out.values() for x in v]
    D["all"] = dict(n=len(allv), median=float(np.median(allv)), lo=min(allv), hi=max(allv),
                    within5=int(sum(abs(x - 1) <= 0.05 for x in allv)), within10=int(sum(abs(x - 1) <= 0.10 for x in allv)))
    reg("CalDivAllN", D["all"]["n"], "E1 extended: converged solves (every arm of the regime map, square, cubic and "
        "stretched cells) with an interpolant divergence on the same mesh", "x1, e")
    reg("CalDivAllMedian", f"{D['all']['median']:.3f}", "E1 extended: median of e_div(solution)/e_div(nodal interpolant)",
        "x1, e")
    reg("CalDivAllFive", D["all"]["within5"], "E1 extended: solves with that ratio within 5% of 1", "x1, e")
    reg("CalDivAllTen", D["all"]["within10"], "E1 extended: solves with that ratio within 10% of 1", "x1, e")
    lowp = [x for a in out for x, P in zip(out[a], pe[a]) if P < 1]
    D["all"]["low_peclet"] = dict(n=len(lowp), within10=int(sum(abs(x - 1) <= 0.10 for x in lowp)),
                                  within5=int(sum(abs(x - 1) <= 0.05 for x in lowp)))
    reg("CalDivLowPeN", len(lowp), "E1 extended: solves with rms cell Peclet number below 1", "x1, e")
    reg("CalDivLowPeTen", D["all"]["low_peclet"]["within10"], "E1 extended: of these, ratio within 10% of 1", "x1, e")
    reg("CalDivLowPeFive", D["all"]["low_peclet"]["within5"], "E1 extended: of these, ratio within 5% of 1", "x1, e")
    reg("CalDivAllRange", f"{D['all']['lo']:.2f}--{D['all']['hi']:.2f}", "E1 extended: range of that ratio", "x1, e")
    if "cal_SH" in D:
        reg("CalDivPairMedian", f"{D['cal_SH']['median']:.3f}", "E1 extended: median ratio for the per-case pair", "x1, e")
        reg("CalDivSHMedian", f"{D['SH']['median']:.3f}", "E1 extended: median ratio for SH", "x1, e")
    V["divergence"] = D
    return D


def captionize(text, capmacro, label):
    """Give a generated longtable a numbered caption (text in the macro \\capmacro, defined by the section that
    inputs the table) and a repeated head with a continuation line."""
    import re
    L = text.split("\n")
    i = next(k for k, l in enumerate(L) if "\\begin{longtable}" in l)
    j = next(k for k, l in enumerate(L) if "\\endhead" in l)
    m = re.search(r"\\multicolumn\{(\d+)\}\{r\}\{continued\}", text)
    ncol = int(m.group(1)) if m else 4
    head = L[i + 1:j] + [L[j].replace("\\endhead", "").strip()]
    cap = rf"\caption{{\{capmacro}}}\label{{{label}}}\\"
    cont = rf"\multicolumn{{{ncol}}}{{l}}{{\tablename~\thetable\ (continued)}}\\"
    new = L[:i + 1] + [cap] + head + [r"\endfirsthead", cont] + head + [r"\endhead"] + L[j + 1:]
    return "\n".join(new)


# ===================================================================================================== tables
def tab_main(S2, S3, SS, n2, n3, ns):
    rows = [("ST", "ST"), ("metric", "metric"), ("coth", "coth"), ("coth_dir", "directional coth"),
            ("cal_SH", "per-case pair")]
    L = [r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}l cccc cccc cccc@{}}", r"\toprule",
         rf" & \multicolumn{{4}}{{c}}{{square cells, 2D ({n2} cases)}} & \multicolumn{{4}}{{c}}{{cubic cells, 3D "
         rf"({n3} cases)}} & \multicolumn{{4}}{{c}}{{stretched cells, 2D ({ns} cases)}}\\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}",
         r"law & $r_u$ & $r_p$ & $f_u$ & $f_p$ & $r_u$ & $r_p$ & $f_u$ & $f_p$ & $r_u$ & $r_p$ & $f_u$ & $f_p$\\",
         r"\midrule"]
    for a, lab in rows:
        cells = []
        for D in (S2, S3, SS):
            if a in D["gm"]:
                g = D["gm"][a]
                f = D["frac"].get(a, {"u": 1.0, "p": 1.0}) if a != "cal_SH" else {"u": 1.0, "p": 1.0}
                cells += [fr(g["u"]), fr(g["p"]), fsg(f["u"]), fsg(f["p"])]
            else:
                cells += ["", "", "", ""]
        L.append(f"{lab} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_cases(recs, arms, show_sh=True, pair_arms=()):
    """Per-case longtable: optionally SH over the floors, then ratio of each arm to SH (u, p) and, for the arms in
    pair_arms, the multipliers (c_M, c_C) of that per-case pair. Where SH failed, absolute errors are printed."""
    lab = lambda a: {"cal_SH": "per-case pair", "cal_coth": "pair on coth", "pair_S53": "continuous pair $(0.607,1/128)$",
                     "ridge_S53": "earlier ridge"}.get(a, NAME[a])
    w = {a: 4 if a in pair_arms else 2 for a in arms}
    head = ["flow", r"$\nu$", "$n$"] + (["Pe", r"$\frac{e_u}{\underline e_u}$", r"$\frac{e_p}{\underline e_p}$"]
                                        if show_sh else [])
    head += [rf"\multicolumn{{{w[a]}}}{{c}}{{{lab(a)}}}" for a in arms]
    nlead = 6 if show_sh else 3
    sub = [""] * nlead + [("$r_u$ & $r_p$ & $c_M$ & $c_C$" if a in pair_arms else "$r_u$ & $r_p$") for a in arms]
    ncol = nlead + sum(w.values())
    spec = "@{}l r r " + ("r rr " if show_sh else "") + " ".join("rrll" if a in pair_arms else "rr" for a in arms) + "@{}"
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.6pt}", rf"\begin{{longtable}}{{{spec}}}",
         r"\toprule", " & ".join(head) + r"\\", " & ".join(sub) + r"\\", r"\midrule\endhead",
         rf"\bottomrule\multicolumn{{{ncol}}}{{r}}{{continued}}\\\endfoot", r"\bottomrule\endlastfoot"]
    for r in sorted(recs, key=lambda r: (r["flow"][0] == "layer", r["flow"][1:], -r["nu"], n_of(r))):
        if not any(a in r.get("arms", {}) for a in arms):
            continue
        sh = arm(r, "SH")
        cells = [flow_tex(r["flow"]), fnu(r["nu"]), str(n_of(r))]
        if show_sh:
            cells.append(fr(r["peclet"]["rms"]))
            cells += [fr(sh["u"] / r["floors"]["u"]), fr(sh["p"] / r["floors"]["p"])] if sh else ["F", "F"]
        for a in arms:
            v = r["arms"].get(a)
            if v is None:
                cells += [""] * w[a]
            elif not ok(v):
                cells += [rf"\multicolumn{{{w[a]}}}{{c}}{{F}}"]
            else:
                mark = r"$^\dagger$" if v.get("start") == "interpolant" else ""
                cells += ([fr(v["u"] / sh["u"]) + mark, fr(v["p"] / sh["p"])] if sh else
                          [f"{v['u']:.2e}" + mark, f"{v['p']:.2e}"])
                if a in pair_arms:
                    cells += [fm(v["pair"][0]), fm(v["pair"][1])] if "pair" in v else ["", ""]
        L.append(" & ".join(cells) + r"\\")
    L += [r"\end{longtable}}"]
    return "\n".join(L) + "\n"


def tab_byvisc(S2, S3, SS):
    L = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l r r cc cc cc cc cc@{}}", r"\toprule",
         r"cells & $\nu$ & cases & \multicolumn{2}{c}{ST} & \multicolumn{2}{c}{metric} & \multicolumn{2}{c}{coth} & "
         r"\multicolumn{2}{c}{directional coth} & \multicolumn{2}{c}{per-case pair}\\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(l){12-13}",
         r" & & & $r_p$ & $f_p$ & $r_p$ & $f_p$ & $r_p$ & $f_p$ & $r_p$ & $f_p$ & $r_u$ & $r_p$\\", r"\midrule"]
    for lab, D in (("square", S2), ("cubic", S3), ("stretched", SS)):
        for nu, e in D["by_nu"].items():
            cells = [lab, nu, str(e["n"])]
            for a in ("ST", "metric", "coth", "coth_dir"):
                if a in e["gm"]:
                    cells += [fr(e["gm"][a]["p"]), fsg(e["frac"][a]["p"])]
                else:
                    cells += ["", ""]
            cells += [fr(e["gm"]["cal_SH"]["u"]), fr(e["gm"]["cal_SH"]["p"])]
            L.append(" & ".join(cells) + r"\\")
            lab = ""
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_orders(recs_by_set):
    arms = ("SH", "ST", "metric", "coth", "cal_SH")
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.6pt}",
         r"\begin{longtable}{@{}l l r l rrrrr rrrrr@{}}", r"\toprule",
         r"cells & flow & $\nu$ & meshes & \multicolumn{5}{c}{observed order of $e_p$} & "
         r"\multicolumn{5}{c}{$e_p/\underline e_p$ on the finer mesh}\\",
         r"\cmidrule(lr){5-9}\cmidrule(l){10-14}",
         r" & & & & SH & ST & metric & coth & pair & SH & ST & metric & coth & pair\\", r"\midrule\endhead",
         r"\bottomrule\multicolumn{14}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for lab, recs in recs_by_set:
        lad = ladders(recs)
        for (fid, nu), Ld in sorted(lad.items(), key=lambda kv: (json.loads(kv[0][0])[0] == "layer",
                                                                 json.loads(kv[0][0])[1:], -kv[0][1])):
            ns = sorted(Ld)
            for n1, n2 in zip(ns, ns[1:]):
                cells = [lab, flow_tex(json.loads(fid)), fnu(nu), f"{n1}--{n2}"]
                for a in arms:
                    a1, a2 = arm(Ld[n1], a), arm(Ld[n2], a)
                    cells.append(fo(math.log(a1["p"] / a2["p"]) / math.log(n2 / n1)) if a1 and a2 else
                                 ("F" if (n1 in Ld and a in Ld[n1]["arms"] and n2 in Ld and a in Ld[n2]["arms"]) else ""))
                for a in arms:
                    a2 = arm(Ld[n2], a)
                    cells.append(fr(a2["p"] / Ld[n2]["floors"]["p"]) if a2 else
                                 ("F" if a in Ld[n2]["arms"] else ""))
                L.append(" & ".join(cells) + r"\\")
                lab = ""
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_cmrefine(S2, S3):
    """Per-case c_M on SH by viscosity and mesh: range over the flows and the number above 1/3."""
    L = [r"\begin{tabular}{@{}l r r r l r r@{}}", r"\toprule",
         r"cells & $\nu$ & $n$ & flows & range of $c_M$ & above $1/3$ & closer on finest\\", r"\midrule"]
    for lab, D in (("square", S2), ("cubic", S3)):
        for nu, e in D["cM_by_nu_mesh"].items():
            nl = nu
            mo = D["cM_monotone"][nu]
            cl = f"{mo['end_closer']} of {mo['flows']}"
            for n, f in sorted(e.items(), key=lambda kv: int(kv[0])):
                L.append(f"{lab} & {nl} & {n} & {f['n']} & {fm(f['lo'])}--{fm(f['hi'])} & {f['above']} & {cl}\\\\")
                lab, nl, cl = "", "", ""
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_gap(S2, S3):
    """Observed pressure order of coth and ST minus that of SH on the two finest meshes, by viscosity."""
    L = [r"\begin{tabular}{@{}l r r l l@{}}", r"\toprule",
         r"cells & $\nu$ & flows & coth $-$ SH & ST $-$ SH\\", r"\midrule"]
    for lab, D in (("square", S2), ("cubic", S3)):
        for nu, e in D["order_gap"].items():
            L.append(f"{lab} & {nu} & {e['flows']} & {frange(*e['coth_minus_SH'], fsg)} & "
                     f"{frange(*e['ST_minus_SH'], fsg)}\\\\")
            lab = ""
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_pairs(S2, S3):
    L = [r"\begin{tabular}{@{}l l r r r r r@{}}", r"\toprule",
         r"cells & rms cell P\'eclet number & pairs & GM $c_M$ & range of $c_M$ & GM $\tau^{\mathrm{coth}}/\tau^{\mathrm{SH}}$"
         r" & below every law\\", r"\midrule"]
    for lab, D in (("square", S2), ("cubic", S3)):
        for b in D["pe_bins"]:
            lo, hi = b["bin"]
            rng = f"[{lo:g}, {hi:g})" if np.isfinite(hi) else f"$\\ge{lo:g}$"
            if not b["n"]:
                L.append(f"{lab} & {rng} & 0 & & & & \\\\")
            else:
                L.append(f"{lab} & {rng} & {b['n']} & {fr(b['gm_cM'])} & {fm(b['min_cM'])}--{fm(b['max_cM'])} & "
                         f"{fr(b['gm_coth_ratio'])} & {b['below_every_law']}\\\\")
            lab = ""
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_failures(sets):
    L = [r"\begin{tabular}{@{}l r l r@{}}", r"\toprule", r"cells & $\nu$ & arm & failed solves\\", r"\midrule"]
    any_ = False
    for lab, D in sets:
        for k, c in D.get("failures_by_nu_arm", {}).items():
            nu, a = k.split("|")
            L.append(f"{lab} & {nu} & {NAME.get(a, a)} & {c}\\\\")
            lab = ""
            any_ = True
        if lab:
            L.append(f"{lab} & \\multicolumn{{3}}{{l}}{{none}}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_stretched(recs):
    arms = ("ST", "metric", "coth", "coth_dir", "cal_SH")
    L = [r"{\scriptsize\setlength{\tabcolsep}{1.3pt}",
         r"\begin{longtable}{@{}l r r r r rr rr rr rr rr rr l l@{}}", r"\toprule",
         r"flow & $\nu$ & mesh & $A$ & Pe & \multicolumn{2}{c}{SH} & " +
         " & ".join(rf"\multicolumn{{2}}{{c}}{{{NAME[a].replace('directional coth', 'dir. coth')}}}" for a in arms[:-1]) +
         r" & \multicolumn{2}{c}{pair} & $c_M$ & $c_C$\\",
         r" & & & & & $\frac{e_u}{\underline e_u}$ & $\frac{e_p}{\underline e_p}$ & " +
         " & ".join(["$r_u$ & $r_p$"] * len(arms)) + r" & & \\", r"\midrule\endhead",
         r"\bottomrule\multicolumn{19}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for r in sorted(recs, key=lambda r: (r["flow"][0] == "layer", r["flow"][1:], -r["nu"],
                                         r["grid"][0] // r["grid"][1], r["grid"][1])):
        sh = arm(r, "SH")
        A = r["grid"][0] // r["grid"][1]
        shm = r"$^\dagger$" if sh and sh.get("start") == "interpolant" else ""
        cells = [flow_tex(r["flow"]), fnu(r["nu"]), f"{r['grid'][0]}$\\times${r['grid'][1]}", str(A),
                 fr(r["peclet"]["rms"]), fr(sh["u"] / r["floors"]["u"]) + shm if sh else "F",
                 fr(sh["p"] / r["floors"]["p"]) if sh else "F"]
        for a in arms:
            v = arm(r, a)
            mark = r"$^\dagger$" if v and v.get("start") == "interpolant" else ""
            cells += [fr(v["u"] / sh["u"]) + mark, fr(v["p"] / sh["p"])] if v and sh else [r"\multicolumn{2}{c}{F}"]
        c = arm(r, "cal_SH")
        cells += [fm(c["pair"][0]), fm(c["pair"][1])] if c else ["", ""]
        L.append(" & ".join(cells) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_graded_meshes(summ):
    L = [r"\begin{tabular}{@{}r r r r r@{}}", r"\toprule",
         r"$\beta$ & $n$ & $A_w$ & $h_{\min}$ & $h_{\max}$\\", r"\midrule"]
    for k, m in summ["meshes"].items():
        L.append(f"{m['beta']:g} & {m['n']} & {m['A_w']:.2f} & {sci(m['h_min'])} & {sci(m['h_max'])}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_graded_cases(recs):
    arms = (*GLAWS, "cal_ST", "cal_WN")
    head = (r"flow & $\nu$ & $\beta$ & $n$ & " + " & ".join(NAME[a].replace("directional coth", "dir.\\ coth")
                                                           .replace("per-case pair on ", "pair ") for a in arms) +
            r" & \multicolumn{3}{c}{wall share of $e_p^2$}\\")
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.4pt}",
         r"\begin{longtable}{@{}l r r r rrrrrrrr rrr@{}}", r"\toprule",
         r" & & & & \multicolumn{8}{c}{$e_p/\underline e_p$} & & & \\", r"\cmidrule(lr){5-12}",
         head, r" & & & & & & & & & & & & SH & coth & WN\\", r"\midrule\endhead",
         r"\bottomrule\multicolumn{15}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for r in sorted(recs, key=lambda r: (r["flow"][0] == "layer", r["flow"][1:], -r["nu"], r["beta"], r["n"])):
        cells = [flow_tex(r["flow"]), fnu(r["nu"]), f"{r['beta']:g}", str(r["n"])]
        for a in arms:
            v = r["arms"].get(a)
            cells.append("" if v is None else "F" if not ok(v) else
                         fr(v["p"] / r["floors"]["p"]) + (r"$^\dagger$" if v.get("start") == "interpolant" else ""))
        for a in ("SH", "coth", "WN"):
            v = arm(r, a)
            cells.append(f"{v['wall']['p']:.3f}" if v else "F")
        L.append(" & ".join(cells) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_graded_velocity(recs):
    arms = (*GLAWS, "cal_ST", "cal_WN")
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.4pt}",
         r"\begin{longtable}{@{}l r r r rrrrrrrr@{}}", r"\toprule",
         r" & & & & \multicolumn{8}{c}{$e_u/\underline e_u$}\\", r"\cmidrule(l){5-12}",
         r"flow & $\nu$ & $\beta$ & $n$ & " + " & ".join(NAME[a].replace("directional coth", "dir.\\ coth")
                                                        .replace("per-case pair on ", "pair ") for a in arms) + r"\\",
         r"\midrule\endhead", r"\bottomrule\multicolumn{12}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for r in sorted(recs, key=lambda r: (r["flow"][0] == "layer", r["flow"][1:], -r["nu"], r["beta"], r["n"])):
        cells = [flow_tex(r["flow"]), fnu(r["nu"]), f"{r['beta']:g}", str(r["n"])]
        for a in arms:
            v = r["arms"].get(a)
            cells.append("" if v is None else "F" if not ok(v) else fr(v["u"] / r["floors"]["u"]))
        L.append(" & ".join(cells) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_predictions(recs, summ):
    """Each prediction as fixed, its counts, verdict and the cases against it (re-derived from the records)."""
    P = summ["predictions"]
    lad = ladders(recs, ("beta",))
    lab = lambda fid, nu, b: f"{flow_tex(json.loads(fid))}, $\\nu={nu:g}$, $\\beta={b:g}$"
    ag = {"P1": [], "P2": [], "P3": [], "P4": []}
    for (fid, nu, b), L in sorted(lad.items()):
        if 64 in L and 128 in L:
            o = lambda a: math.log(arm(L[64], a)["p"] / arm(L[128], a)["p"]) / math.log(2)
            if o("WN") < 1.8:
                ag["P1"].append(f"WN: {lab(fid, nu, b)} (order {o('WN'):.2f})")
            if o("SH") >= 1.8:
                ag["P1"].append(f"SH: {lab(fid, nu, b)} (order {o('SH'):.2f})")
    for (fid, nu, b), L in sorted(lad.items()):
        if b != 2.0 or 64 not in L:
            continue
        L15 = lad.get((fid, nu, 1.5), {})
        r2 = arm(L[64], "ST")["p"] / arm(L[64], "WN")["p"]
        r15 = arm(L15[64], "ST")["p"] / arm(L15[64], "WN")["p"] if 64 in L15 else float("nan")
        if not r2 > r15:
            ag["P2"].append(f"not larger: {flow_tex(json.loads(fid))}, $\\nu={nu:g}$ ({r15:.3f} at $\\beta=1.5$, "
                            f"{r2:.3f} at $\\beta=2$)")
        if not r2 > 1:
            ag["P2"].append(f"not above one: {flow_tex(json.loads(fid))}, $\\nu={nu:g}$ ({r2:.3f})")
    big = [r for r in recs if n_of(r) in (64, 128) and all(arm(r, a) for a in GLAWS)]
    for r in sorted(big, key=lambda r: (r["flow"][0] == "layer", r["flow"][1:], -r["nu"], r["beta"], r["n"])):
        e = {a: arm(r, a)["p"] for a in GLAWS}
        s, w = min(e, key=e.get), max(e, key=e.get)
        if s != "WN" or w != "SH":
            ag["P3"].append(f"{flow_tex(r['flow'])}, $\\nu={r['nu']:g}$, $\\beta={r['beta']:g}$, $n={r['n']}$: "
                            f"smallest {NAME[s]}, largest {NAME[w]}; $e_p$(WN)/$e_p$({NAME[s]}) $={e['WN'] / e[s]:.2f}$")
    for r in sorted(recs, key=lambda r: (r["flow"][0] == "layer", r["flow"][1:], -r["nu"], r["n"])):
        if r["beta"] == 2.0 and r["n"] in (32, 64) and arm(r, "cal_ST") and arm(r, "cal_WN"):
            cs, cw = arm(r, "cal_ST")["pair"][0], arm(r, "cal_WN")["pair"][0]
            if not cs < 0.5 or not 0.5 <= cw <= 2:
                ag["P4"].append(f"{flow_tex(r['flow'])}, $\\nu={r['nu']:g}$, $n={r['n']}$: $c_M$ on ST {fm(cs)}, "
                                f"on WN {fm(cw)}")
    txt = {"P1": ("Between $n=64$ and $128$ the observed pressure order of WN is at least 1.8 in at least 9 of the 12 "
                  "(flow, $\\nu$, $\\beta$) combinations, and that of SH is below 1.8 in at least 9 of the 12.",
                  lambda c: f"WN {c['WN_order_at_least_1_8']} of {c['of']}; SH {c['SH_order_below_1_8']} of {c['of']}"),
           "P2": ("At $n=64$ the ratio $e_p(\\mathrm{ST})/e_p(\\mathrm{WN})$ is larger at $\\beta=2$ than at $\\beta=1.5$ in "
                  "at least 5 of the 6 (flow, $\\nu$) combinations and exceeds 1 in all 6 at $\\beta=2$.",
                  lambda c: f"larger {c['larger_at_beta_2']} of {c['of']}; above one {c['above_1_at_beta_2']} of {c['of']}"),
           "P3": ("Over the 24 cases with $n=64$ or $128$, WN has the smallest pressure error of the six untuned laws in "
                  "at least 18 and SH the largest in at least 18.",
                  lambda c: f"WN smallest {c['WN_smallest']} of {c['of']}; SH largest {c['SH_largest']} of {c['of']}"),
           "P4": ("At $\\beta=2$ and $n=32$, $64$ (12 cases) the per-case momentum multiplier on ST is below 0.5 in at "
                  "least 10, and that on WN lies in $[0.5,2]$ in at least 10.",
                  lambda c: f"ST {c['ST_below_0_5']} of {c['of']}; WN {c['WN_in_0_5_2']} of {c['of']}")}
    L = [r"\begin{longtable}{@{}p{0.05\textwidth}p{0.46\textwidth}p{0.25\textwidth}p{0.11\textwidth}@{}}", r"\toprule",
         r"& prediction (as fixed before the runs) & counts & verdict\\", r"\midrule\endhead", r"\bottomrule\endlastfoot"]
    for k in ("P1", "P2", "P3", "P4"):
        L.append(f"{k} & {txt[k][0]} & {txt[k][1](P[k]['counts'])} & {P[k]['verdict'].split(' ')[0]}\\\\")
    L.append(r"\end{longtable}")
    L2 = []
    for k in ("P1", "P2", "P3", "P4"):
        L2.append(rf"\paragraph{{Cases against {k} ({len(ag[k])})}}")
        L2.append("; ".join(ag[k]) + "." if ag[k] else "None.")
    return "\n".join(L) + "\n", "\n".join(L2) + "\n", ag


def tab_posthoc(recs, ph):
    PHd = {r["key"]: r for r in ph}
    arms = ("ST", "ST_c", "ST_0", "WN", "WN_c", "WN_0", "coth_0")
    hdr = {"ST": "ST", "ST_c": r"ST, $\tau_C^{\mathrm{coth}}$", "ST_0": r"ST, $\tau_C=0$", "WN": "WN",
           "WN_c": r"WN, $\tau_C^{\mathrm{coth}}$", "WN_0": r"WN, $\tau_C=0$", "coth_0": r"coth, $\tau_C=0$"}
    L = [r"{\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}l r r r rrrrrrr@{}}", r"\toprule",
         r" & & & & \multicolumn{7}{c}{$e_p/e_p(\mathrm{coth})$}\\", r"\cmidrule(l){5-11}",
         r"flow & $\nu$ & $\beta$ & $n$ & " + " & ".join(hdr[a] for a in arms) + r"\\", r"\midrule\endhead",
         r"\bottomrule\multicolumn{11}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for r in sorted(recs, key=lambda r: (r["flow"][0] == "layer", r["flow"][1:], -r["nu"], r["beta"], r["n"])):
        q = PHd.get(r["key"])
        cells = [flow_tex(r["flow"]), fnu(r["nu"]), f"{r['beta']:g}", str(r["n"])]
        c = arm(r, "coth")
        for a in arms:
            src = r if a in ("ST", "WN") else q
            if src is None:
                cells.append("--" if a not in ("ST", "WN") else fr(arm(r, a)["p"] / c["p"]))
                continue
            v = src["arms"].get(a)
            cells.append("F" if v is not None and not ok(v) else "" if v is None else fr(v["p"] / c["p"]))
        L.append(" & ".join(cells) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_factorial(F2, F3):
    L = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l r r ccc ccc ccc cc r@{}}", r"\toprule",
         r"cells & $\nu$ & cases & \multicolumn{3}{c}{$(1/3,1)$} & \multicolumn{3}{c}{$(1,1/128)$} & "
         r"\multicolumn{3}{c}{$(1/3,1/128)$} & \multicolumn{2}{c}{per-case pair} & product\\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}\cmidrule(lr){13-14}",
         r" & & & $r_u$ & $r_p$ & $r_{\mathrm{div}}$ & $r_u$ & $r_p$ & $r_{\mathrm{div}}$ & $r_u$ & $r_p$ & "
         r"$r_{\mathrm{div}}$ & $r_u$ & $r_p$ & $r_p$\\", r"\midrule"]
    for lab, D in (("square", F2), ("cubic", F3)):
        if D is None:
            continue
        for nu, e in D["by_nu"].items():
            g = e["gm"]
            L.append(" & ".join([lab, nu, str(e["n"])] + [fr(g[a][q]) for a in ("c3_1", "c1_b", "c3_b")
                                                           for q in ("u", "p", "d")] +
                                [fr(e["pair"]["u"]), fr(e["pair"]["p"]), fr(e["product_p"])]) + r"\\")
            lab = ""
        g = D["gm"]
        L.append(" & ".join(["", "all", str(sum(e["n"] for e in D["by_nu"].values()))] +
                            [fr(g[a][q]) for a in ("c3_1", "c1_b", "c3_b") for q in ("u", "p", "d")] +
                            [fr(g["pair"]["u"]), fr(g["pair"]["p"]), ""]) + r"\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_factorial_mesh(F2, F3):
    L = [r"\begin{tabular}{@{}l r r r ccc@{}}", r"\toprule",
         r"cells & $\nu$ & $n$ & cases & $(1/3,1)$ & $(1,1/128)$ & $(1/3,1/128)$\\", r"\midrule"]
    for lab, D in (("square", F2), ("cubic", F3)):
        if D is None:
            continue
        for nu, e in D["by_nu"].items():
            for n, f in e["by_n"].items():
                L.append(" & ".join([lab, nu, n, str(f["n"])] + [fr(f["p"][a]) for a in ("c3_1", "c1_b", "c3_b")]) + r"\\")
                lab, nu = "", ""
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_divergence(Dv, e_summary):
    L = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
         r"arm & solves & median & range & within 5\%\\", r"\midrule"]
    for a in ("SH", "ST", "metric", "coth", "coth_dir", "cal_SH", "cal_coth", "pair_S53", "ridge_S53"):
        if a in Dv:
            e = Dv[a]
            L.append(f"{NAME[a]} & {e['n']} & {e['median']:.3f} & {e['lo']:.2f}--{e['hi']:.2f} & {e['within5']}\\\\")
    e = Dv["all"]
    L.append(r"\midrule")
    L.append(f"all & {e['n']} & {e['median']:.3f} & {e['lo']:.2f}--{e['hi']:.2f} & {e['within5']}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    L2 = [r"\begin{tabular}{@{}r c r r r@{}}", r"\toprule",
          r"weight of $\log\ediv$ & fitted pair $(c_M,c_C)$ & GM $e_u$ & GM $e_p$ & GM $\ediv$\\", r"\midrule"]
    for f in e_summary["e2"]["fits"]:
        ms = f["mean_scores"]
        L2.append(f"{f['w']:g} & $({f['pair'][0]:.4f},\\ {fm(f['pair'][1]).strip('$')})$ & {ms['u']:.4f} & {ms['p']:.4f} & "
                  f"{ms['d']:.4f}\\\\")
    L2 += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n", "\n".join(L2) + "\n"


# ======================================================================================== record-set pipeline
def level_macros(reg, L2, L3, s2, s3, what):
    for tag, L, label, src_ in (("Two", L2, "square cells (2D)", s2), ("Three", L3, "cubic cells (3D)", s3)):
        comp = [n for n, e in L.items() if e["complete"]]
        part = [n for n, e in L.items() if not e["complete"]]
        reg(f"Cal{tag}Levels", ", ".join(map(str, comp)) if comp else "none", f"{label}: levels n with every case on "
            "record", "x1")
        reg(f"Cal{tag}MeshTop", max(comp) if comp else "--", f"{label}: finest complete level", "x1")
        reg(f"Cal{tag}Unique", sum(e["on_record"] for e in L.values()), f"{label}: cases on record (unique keys)",
            "x1")
        reg(f"Cal{tag}DupKeys", src_["duplicated_keys"], f"{label}: case keys written more than once (identical "
            "code; the later record is used)", "x1")
        reg(f"Cal{tag}Lines", src_["lines"], f"{label}: record lines read", "x1")
        reg(f"Cal{tag}DupDiff", f"{src_['duplicates_max_rel_diff']:.1e}".replace("e-", "\\times10^{-") + "}"
            if src_["duplicates_max_rel_diff"] > 0 else "0", f"{label}: largest relative difference between the two "
            "records of a duplicated key (errors, pairs, floors)", "x1")
        if part:
            bits = []
            for n in part:
                e = L[n]
                full_nus = [nu for nu in e["viscosities_with_records"] if nu not in e["viscosities_incomplete"]]
                bits.append(f"of the {what}level $n={n}$ only {e['on_record']} of its {e['cases']} cases are on "
                            "record " + (f"(complete at $\\nu={', '.join(fnu(x) for x in full_nus)}$)" if full_nus else
                                         "(no viscosity complete)"))
            note = "; ".join(bits)
            note = note[0].upper() + note[1:] + ", and this level enters none of the numbers, tables and figures."
        else:
            note = ""
        reg(f"Cal{tag}PartialNote", note, f"{label}: sentence on incomplete levels (empty when every level is "
            "complete)", "x1")
        reg(f"Cal{tag}PartialMain", "" if not part else
            f" (the level $n={part[-1]}$ is incomplete, with {L[part[-1]]['on_record']} of {L[part[-1]]['cases']} "
            "cases on record, and is not used)", f"{label}: parenthesis for the main text on an incomplete level",
            "x1")


def compute(reg, V, x2, x3, xs, f2, f3, esum, s2, s3, ss, b2, b3, bs):
    """Every regime-map and factorial quantity of one record set (primary or control)."""
    S2, C2 = regime(reg, V, x2, "Two", "square cells (2D)", 2, roster("x1_2d"), b2, s2)
    S3, C3 = regime(reg, V, x3, "Three", "cubic cells (3D)", 3, roster("x1_3d"), b3, s3)
    SS, CS = stretched(reg, V, xs, roster("x1_str"), bs, ss)
    F2 = factorial(reg, V, f2, x2, "Two", "square cells (2D)")
    F3 = factorial(reg, V, f3, x3, "Three", "cubic cells (3D)") if f3 else None
    Dv = divergence(reg, V, esum, {"2d": x2, "3d": x3, "stretched": xs})
    STs = starts(reg, V, [
        ("Two", "square cells", x2, ("SH", "ST", "metric", "coth", "cal_SH", "cal_coth")),
        ("Three", "cubic cells", x3, ("SH", "ST", "metric", "coth", "pair_S53", "ridge_S53", "cal_SH")),
        ("Str", "stretched cells", xs, ("SH", "ST", "metric", "coth", "coth_dir", "cal_SH")),
        ("FacTwo", "factorial, square", f2, FAC),
        ("FacThree", "factorial, cubic", f3, FAC)])
    f3n, fsn = int(reg.m["CalThreeFailArms"]["value"]), int(reg.m["CalStrFailArms"]["value"])
    reg("CalCubStrFailPhrase", "no solve failed" if f3n == 0 and fsn == 0 else
        f"{f3n} and {fsn} solves failed", "cubic and stretched cells: failed solves, as a phrase", "x1")
    # converged solves far from the exact solution (velocity error above half the norm of the exact velocity)
    for tag, recs in (("Two", x2), ("Three", x3), ("Str", xs), ("FacTwo", f2), ("FacThree", f3)):
        far = [(r, a) for r in recs for a, v in r.get("arms", {}).items() if ok(v) and v["u"] > 0.5 * r["floors"]["norm_u"]]
        reg(f"Cal{tag}Far", len(far), "converged solves with a velocity error above half the norm of the exact velocity",
            "records", [f"{ckey(r)} {a}" for r, a in far])
        reg(f"Cal{tag}FarCases", len({r["key"] for r, _ in far}), "cases with such a solve", "records")
        reg(f"Cal{tag}FarMaxN", max((n_of(r) for r, _ in far), default="--"), "largest mesh with such a solve",
            "records")
    return S2, C2, S3, C3, SS, CS, F2, F3, Dv, STs


def starts_graded(reg, V, x8, ph, STs):
    D = starts(reg, {}, [("Gr", "wall-graded", x8, (*GLAWS, "cal_ST", "cal_WN")),
                         ("Ph", "post hoc, wall-graded", ph, PH_ARMS)])
    STs.update(D)


# ================================================================================ post hoc start control: compare
def _rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def classify_all(reg, V, sets):
    """Pre-specified criterion: an arm solve is 'changed' if both solves converged and one of the four errors (u, p,
    div, H1) differs by more than 1e-6 (relative), or if only one of the two converged. Changed solves are split at a
    relative difference of 1e-2 (below: both starts reach the same solution within the solver tolerance)."""
    out = {}
    for name, (R_, C_) in sets.items():
        Cd = {r["key"]: r for r in C_}
        rows, cnt = [], Counter()
        by = {k: Counter() for k in ("arm", "nu", "n", "family")}
        for r in R_:
            q = Cd.get(r["key"])
            if q is None:
                continue
            for a_, v in r.get("arms", {}).items():
                w = q.get("arms", {}).get(a_)
                if w is None:
                    continue
                okr, okc = ok(v), ok(w)
                diff = None
                if okr and okc:
                    diff = max(_rel(v[k], w[k]) for k in ("u", "p", "d", "H1"))
                    cls = "same" if diff <= 1e-6 else ("changed, tolerance" if diff <= 1e-2 else "changed")
                elif okr != okc:
                    cls = "changed, one converged"
                else:
                    cls = "both failed"
                cnt[cls] += 1
                if cls != "same":
                    fam = "L" if r["flow"][0] == "layer" else r["flow"][1]
                    for k, val in (("arm", a_), ("nu", fnu(r["nu"])), ("n", str(n_of(r))), ("family", fam)):
                        by[k][(val, cls)] += 1
                    nu_, np_ = r["floors"]["norm_u"], r["floors"]["norm_p"]
                    rows.append(dict(case=ckey(r), flow=r["flow"], nu=r["nu"], n=n_of(r), arm=a_, cls=cls, diff=diff,
                                     reg=(v["u"] / nu_, v["p"] / np_, START.get(v.get("start"))) if okr else None,
                                     ctl=(w["u"] / nu_, w["p"] / np_, START.get(w.get("start"))) if okc else None,
                                     pair_reg=v.get("pair"), pair_ctl=w.get("pair")))
        n_cases = len([r for r in R_ if r["key"] in Cd])
        out[name] = dict(cases=n_cases, counts=dict(cnt), rows=rows,
                         by={k: {f"{a}|{b}": c for (a, b), c in v.items()} for k, v in by.items()},
                         max_tol=max((x["diff"] for x in rows if x["cls"] == "changed, tolerance"), default=None))
        T = {"2d": "Two", "stretched": "Str", "3d": "Three", "factorial 2d": "FacTwo", "factorial 3d": "FacThree"}[name]
        tot = sum(cnt.values())
        chg = sum(c for k, c in cnt.items() if k.startswith("changed"))
        mat = cnt.get("changed", 0) + cnt.get("changed, one converged", 0)
        reg(f"Cal{T}ClsCases", n_cases, f"start control, {name}: cases in both record sets", "x1, x1_start")
        reg(f"Cal{T}ClsSolves", tot, f"start control, {name}: arm solves compared", "x1, x1_start")
        reg(f"Cal{T}ClsSame", cnt.get("same", 0), f"start control, {name}: arm solves 'same'", "x1, x1_start")
        reg(f"Cal{T}ClsChanged", chg, f"start control, {name}: arm solves 'changed' (pre-specified criterion)",
            "x1, x1_start")
        reg(f"Cal{T}ClsMaterial", mat, f"start control, {name}: changed solves with an error difference above 1e-2 or "
            "with only one converged solve", "x1, x1_start")
        reg(f"Cal{T}ClsOne", cnt.get("changed, one converged", 0), f"start control, {name}: changed solves with only "
            "one converged solve", "x1, x1_start")
        reg(f"Cal{T}ClsBothFail", cnt.get("both failed", 0), f"start control, {name}: both solves failed",
            "x1, x1_start")
        reg(f"Cal{T}ClsMatCases", len({x["case"] for x in rows if x["cls"] in ("changed", "changed, one converged")}),
            f"start control, {name}: cases with a material change", "x1, x1_start")
        mt = out[name]["max_tol"]
        reg(f"Cal{T}ClsTolMax", "--" if mt is None else f"{mt:.1e}".replace("e-0", "e-").replace("e-", "\\times10^{-") + "}",
            f"start control, {name}: largest relative error difference among the changed solves below 1e-2",
            "x1, x1_start")
        mat_rows = [x for x in rows if x["cls"] in ("changed", "changed, one converged")]
        reg(f"Cal{T}ClsMatNu", ", ".join(sorted({fnu(x["nu"]) for x in mat_rows}, key=float, reverse=True)) or "none",
            f"start control, {name}: viscosities of the material changes", "x1, x1_start")
        reg(f"Cal{T}ClsMatFam", ", ".join(sorted({("L" if x["flow"][0] == "layer" else x["flow"][1]) for x in mat_rows}))
            or "none", f"start control, {name}: flow families of the material changes", "x1, x1_start")
        br = [x for x in mat_rows if x["reg"] and x["ctl"] and x["reg"][2] == "zero" and x["reg"][0] > 0.5
              and x["ctl"][0] <= 0.5]
        reg(f"Cal{T}ClsBranch", len(br), f"start control, {name}: material changes in which the primary solve converged "
            "from the zero start with a velocity error above half the norm of the exact velocity and the control solve "
            "below it", "x1, x1_start")
        reg(f"Cal{T}ClsMatNuMax", fnu(max(x["nu"] for x in mat_rows)) if mat_rows else "--",
            f"start control, {name}: largest viscosity with a material change", "x1, x1_start")
    V["start_control_classification"] = out
    brs = [x for nm in ("2d", "factorial 2d") for x in out[nm]["rows"]
           if x["cls"] in ("changed", "changed, one converged") and x["reg"] and x["ctl"] and x["reg"][2] == "zero"
           and x["reg"][0] > 0.5 and x["ctl"][0] <= 0.5]
    if brs:
        reg("CalCtlBranchU", f"{min(x['reg'][0] for x in brs):.2f}--{max(x['reg'][0] for x in brs):.2f}",
            "start control: range of e_u/|u| (velocity error over the norm of the exact velocity) of the primary solves "
            "on the second branch (square cells and factorial)", "x1, x1_start")
        reg("CalCtlBranchP", f"{min(x['reg'][1] for x in brs):.1f}--{max(x['reg'][1] for x in brs):.1f}",
            "start control: range of e_p/|p| of the same solves", "x1, x1_start")
        reg("CalCtlBranchN", len(brs), "start control: number of those solves", "x1, x1_start")
        reg("CalCtlBranchMeshes", ", ".join(map(str, sorted({x["n"] for x in brs}))), "start control: meshes of those "
            "solves", "x1, x1_start")
    # phrase for the main text: stretched cells, cubic cells, three-dimensional factorial
    chg = {nm: sum(c for k, c in out[nm]["counts"].items() if k.startswith("changed"))
           for nm in ("stretched", "3d", "factorial 3d")}
    done3 = out["3d"]["cases"] >= 100
    ph = ("no stretched-cell, cubic-cell or three-dimensional factorial solve changes" if not any(chg.values())
          else "; ".join(f"{c} {lab} solves change" for (nm, c), lab in
                          zip(chg.items(), ("stretched-cell", "cubic-cell", "three-dimensional factorial")) if c))
    if not done3:
        ph += f" (cubic cells: {out['3d']['cases']} of 100 cases compared)"
    reg("CalCtlOtherPhrase", ph[0].upper() + ph[1:] + ".", "start control: outcome on stretched cells, cubic cells and "
        "the three-dimensional factorial, as a sentence", "x1, x1_start")
    return out


NUMRE = None


def _nums(t):
    import re
    t = t.replace("$-$", "-").replace("\\%", "").replace("$1/128$", "0.0078125")
    t = re.sub(r"(\d)--(\d)", r"\1 \2", t)
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", t)]


def compare_macros(base, ctl):
    """Quantities whose registered and control values differ by more than 2 percent, in a count or in a sign."""
    out = []
    for k, v in ctl.items():
        if k not in base or k.endswith(("Interp", "Cont", "Zero", "Solves", "Lines", "DupKeys", "DupDiff", "Unique")):  # by design
            continue
        a, b = base[k]["value"], v["value"]
        if a == b:
            continue
        na, nb = _nums(a), _nums(b)
        why = []
        if len(na) != len(nb) or (not na and a != b):
            why.append("form")
        else:
            for x, y in zip(na, nb):
                if (x < 0) != (y < 0):
                    why.append("sign")
                elif float(x).is_integer() and float(y).is_integer() and x != y and "." not in a + b and "%" not in a + b:
                    why.append("count")
                elif _rel(x, y) > 0.02:
                    why.append(f"{100 * _rel(x, y):.0f}%")
        if why:
            out.append(dict(macro=k, registered=a, control=b, why=sorted(set(why)), definition=v["definition"]))
    return out


def sci(x, digits=3):
    """Typeset scientific notation with a fixed number of decimals of the mantissa (4.720e-02 -> $4.720\\times10^{-2}$)."""
    m, e = f"{x:.{digits}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def sig3(x):
    """Three significant figures with trailing zeros (2.40, 57.0, 0.0490); integers above 999."""
    if x == 0:
        return "0"
    if abs(x) >= 999.5:
        return f"{x:.0f}"
    t = f"{x:#.3g}"
    return t.rstrip(".") if "e" not in t else f"{x:.2e}"


def tab_ctl_breakdown(CLS):
    """Changed solves (pre-specified criterion) and solves that failed in both sets, by viscosity, mesh, flow family
    and arm: square-cell regime map and two-dimensional factorial."""
    L = [r"\begin{tabular}{@{}l l l r r@{}}", r"\toprule", r"set & by & value & changed & both failed\\", r"\midrule"]
    for name in ("2d", "factorial 2d"):
        e = CLS[name]
        lab = {"2d": "square cells", "factorial 2d": "factorial, square"}[name]
        for k, kl in (("nu", r"$\nu$"), ("n", "$n$"), ("family", "flow family"), ("arm", "arm")):
            vals = {}
            for key, c in e["by"][k].items():
                v, cls = key.split("|")
                d = vals.setdefault(v, [0, 0])
                d[1 if cls == "both failed" else 0] += c
            order = sorted(vals, key=(lambda x: -float(x)) if k == "nu" else (lambda x: int(x)) if k == "n" else str)
            for v in order:
                vn = NAME.get(v, v) if k == "arm" else {"L": "wall layer L", "S": "S", "P": "P"}.get(v, v)
                L.append(f"{lab} & {kl} & {vn} & {vals[v][0]} & {vals[v][1]}\\\\")
                lab, kl = "", ""
            L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


SETLAB = {"2d": "square cells", "stretched": "stretched cells", "3d": "cubic cells",
          "factorial 2d": "factorial, square", "factorial 3d": "factorial, cubic"}


def tab_ctl_class(CLS):
    L = [r"\begin{tabular}{@{}l r r r r r r r@{}}", r"\toprule",
         r" & & & & \multicolumn{3}{c}{changed} & \\", r"\cmidrule(lr){5-7}",
         r"set & cases & solves & same & $\le10^{-2}$ & $>10^{-2}$ & one converged & both failed\\", r"\midrule"]
    for name, e in CLS.items():
        c = e["counts"]
        L.append(f"{SETLAB[name]} & {e['cases']} & {sum(c.values())} & {c.get('same', 0)} & {c.get('changed, tolerance', 0)} & "
                 f"{c.get('changed', 0)} & {c.get('changed, one converged', 0)} & {c.get('both failed', 0)}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_ctl_changed(CLS):
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.2pt}", r"\begin{longtable}{@{}l l r r l rrl rrl@{}}", r"\toprule",
         r" & & & & & \multicolumn{3}{c}{primary (zero start first)} & \multicolumn{3}{c}{control (interpolant first)}\\",
         r"\cmidrule(lr){6-8}\cmidrule(l){9-11}",
         r"set & flow & $\nu$ & $n$ & arm & $e_u/\|u\|$ & $e_p/\|p\|$ & start & $e_u/\|u\|$ & $e_p/\|p\|$ & start\\",
         r"\midrule\endhead", r"\bottomrule\multicolumn{11}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for name, e in CLS.items():
        for x in sorted(e["rows"], key=lambda x: (x["flow"][0] == "layer", str(x["flow"]), -x["nu"], x["n"], x["arm"])):
            if x["cls"] not in ("changed", "changed, one converged", "both failed"):
                continue
            f = lambda t: [sig3(t[0]), sig3(t[1]), t[2] or ""] if t else [r"\multicolumn{3}{c}{failed}"]
            L.append(" & ".join([SETLAB[name], flow_tex(x["flow"]), fnu(x["nu"]), str(x["n"]), NAME.get(x["arm"], x["arm"])]
                                + f(x["reg"]) + f(x["ctl"])) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


SIDE = [  # (group, label, macro)
    ("square cells", "common set (cases)", "CalTwoN"),
    ("square cells", "$r_p$ per-case pair", "CalTwoPairP"), ("square cells", "$r_u$ per-case pair", "CalTwoPairU"),
    ("square cells", "$r_p$ pair, range over viscosities", "CalTwoPairPByNu"),
    ("square cells", "$f_p$ coth", "CalTwoFracCothP"), ("square cells", "$f_u$ coth", "CalTwoFracCothU"),
    ("square cells", "$f_p$ coth, range over viscosities", "CalTwoFracCothPByNu"),
    ("square cells", "$f_p$ ST", "CalTwoFracSTP"), ("square cells", "$f_p$ metric", "CalTwoFracMetricP"),
    ("square cells", "$f_p$ metric, range over viscosities", "CalTwoFracMetricPByNu"),
    ("square cells", "coth below pair in $e_p$ (cases)", "CalTwoCothBeatsPair"),
    ("square cells", "$c_C$ of pair on lower bound", "CalTwoCCBound"), ("square cells", "pairs", "CalTwoPairs"),
    ("square cells", "$c_M$ of pair on a bound", "CalTwoCMBound"),
    ("square cells", "$c_M$ range, finest mesh, $\\nu=0.0125$", "CalTwoCMFineE"),
    ("square cells", "$c_M$ range, finest mesh, $\\nu=0.00625$", "CalTwoCMFineF"),
    ("square cells", "Pe $\\ge1$: pairs below every law", "CalTwoPeHighBelow"),
    ("square cells", "Pe $\\ge1$: pairs", "CalTwoPeHighN"),
    ("square cells", "converged solves from the interpolant", "CalTwoInterp"),
    ("square cells", "failed solves", "CalTwoFailed"),
    ("square cells", "solves with $e_u>\\|u\\|/2$", "CalTwoFar"),
    ("cubic cells", "common set (cases)", "CalThreeN"),
    ("cubic cells", "$r_p$ per-case pair", "CalThreePairP"), ("cubic cells", "$f_p$ coth", "CalThreeFracCothP"),
    ("cubic cells", "$f_p$ coth, range over viscosities", "CalThreeFracCothPByNu"),
    ("cubic cells", "$f_p$ metric", "CalThreeFracMetricP"),
    ("cubic cells", "Pe $\\ge1$: pairs below every law", "CalThreePeHighBelow"),
    ("cubic cells", "SH order, finest meshes, largest $\\nu$", "CalThreeOrdSH"),
    ("cubic cells", "ST order, finest meshes, largest $\\nu$", "CalThreeOrdST"),
    ("cubic cells", "failed solves", "CalThreeFailed"),
    ("factorial, square", "cases with four arms and pair", "CalFacTwoN"),
    ("factorial, square", "$r_p$ $(1/3,1)$", "CalFacTwoMp"), ("factorial, square", "$r_p$ $(1,1/128)$", "CalFacTwoCp"),
    ("factorial, square", "$r_p$ $(1/3,1/128)$", "CalFacTwoBp"), ("factorial, square", "$f_p$ $(1/3,1/128)$", "CalFacTwoFracBp"),
    ("factorial, square", "$r_p$ $(1/3,1)$, $\\nu\\le\\nu^\\ast$", "CalFacTwoNoGainRange"),
    ("factorial, square", "$\\nu^\\ast$", "CalFacTwoNoGainNu"),
    ("factorial, square", "$r_p$ $(1/3,1)$, smallest $\\nu$", "CalFacTwoMLo"),
    ("factorial, square", "failed solves", "CalFacTwoFailed"),
    ("factorial, cubic", "$r_p$ $(1/3,1/128)$", "CalFacThreeBp"),
    ("factorial, cubic", "$r_p$ $(1/3,1)$, smallest $\\nu$", "CalFacThreeMLo"),
]


def tab_ctl_side(m):
    L = [r"\begin{tabular}{@{}l l l l@{}}", r"\toprule", r" & quantity & primary & control (post hoc)\\", r"\midrule"]
    last = None
    for g, lab, k in SIDE:
        if k not in m or k + "Ctl" not in m:
            continue
        if last is not None and g != last:
            L.append(r"\addlinespace")
        L.append(f"{g if g != last else ''} & {lab} & {m[k]['value']} & {m[k + 'Ctl']['value']}\\\\")
        last = g
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_ctl_byvisc(S2, S2c, S3, S3c, F2, F2c):
    L = [r"\begin{tabular}{@{}l r rr rr rr rr@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{cases} & \multicolumn{2}{c}{$r_p$ pair} & \multicolumn{2}{c}{$r_p$ coth} & "
         r"\multicolumn{2}{c}{$f_p$ coth}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
         r"cells & $\nu$ & prim. & ctl. & prim. & ctl. & prim. & ctl. & prim. & ctl.\\", r"\midrule"]
    for lab, A, B in (("square", S2, S2c), ("cubic", S3, S3c)):
        if B is None:
            continue
        for nu, e in A["by_nu"].items():
            f = B["by_nu"].get(nu)
            g = lambda d, x, q: fr(d["gm"][x][q]) if d else "--"
            L.append(" & ".join([lab, nu, str(e["n"]), str(f["n"]) if f else "--", g(e, "cal_SH", "p"), g(f, "cal_SH", "p"),
                                 g(e, "coth", "p"), g(f, "coth", "p"), fsg(e["frac"]["coth"]["p"]),
                                 fsg(f["frac"]["coth"]["p"]) if f else "--"]) + r"\\")
            lab = ""
        L.append(r"\addlinespace")
    L.append(r"\midrule")
    L.append(r" & & \multicolumn{2}{c}{cases} & \multicolumn{2}{c}{$r_p$ $(1/3,1)$} & \multicolumn{2}{c}{$r_p$ $(1,1/128)$}"
             r" & \multicolumn{2}{c}{$r_p$ $(1/3,1/128)$}\\")
    L.append(r"\midrule")
    lab = "factorial, square"
    for nu, e in F2["by_nu_all"].items():
        f = F2c["by_nu_all"].get(nu)
        L.append(" & ".join([lab, nu, str(e["n"]), str(f["n"]) if f else "--"] +
                            [x for a_ in ("c3_1", "c1_b", "c3_b") for x in (fr(e["p"][a_]), fr(f["p"][a_]) if f else "--")])
                 + r"\\")
        lab = ""
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


# ======================================================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=H / "results")
    ap.add_argument("--set", action="append", default=[], help="NAME=FILE[,FILE...] (names: " + ", ".join(CANDIDATES) + ")")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "elev_20261213")
    ap.add_argument("--values", type=Path, default=H / "results" / "calibration_values.json")
    a = ap.parse_args()
    files = {k: find_files(a.res, v) for k, v in CANDIDATES.items()}
    for s in a.set:
        k, _, v = s.partition("=")
        assert k in CANDIDATES, k
        files[k] = [Path(x) for x in v.split(",")]
    data = {k: load(v) for k, v in files.items()}
    reg, V = Reg(), {"files": {k: [relpath(p) for p in v] for k, v in files.items()}}
    x2, b2, s2 = data["x1_2d"]
    x3, b3, s3 = data["x1_3d"]
    xs, bs, ss = data["x1_str"]
    x8, b8, s8 = data["x8"]
    ph, _, sph = data["x8ph"]
    f2, _, _ = data["fac2d"]
    f3, _, _ = data["fac3d"]
    summ = json.load(open(a.res / "x8" / "summary.json"))
    esum = json.load(open(a.res / "e" / "summary.json"))

    # levels: a (dimension, n) level enters only if every case of its roster has a record
    x2all, x3all = x2, x3
    x2, L2 = levels(x2all, "2d")
    x3, L3 = levels(x3all, "3d")
    V["levels"] = {"2d": L2, "3d": L3}
    level_macros(reg, L2, L3, s2, s3, "")
    R = compute(reg, V, x2, x3, xs, f2, f3, esum, s2, s3, ss, b2, b3, bs)
    S2, C2, S3, C3, SS, CS, F2, F3, Dv, STs = R
    G = graded(reg, V, x8, ph, summ, roster("x8"), b8, s8, sph)
    starts_graded(reg, V, x8, ph, STs)
    # cross-check of the time-step reading (E7 flow L(4 nu, 1.5), nu = 0.05, as fixed in the design): the factorial
    # arm (1/3, 1) has the momentum parameter of SH with the time-step term at the crossover, but tau_C = 4 nu
    e7n = max(r["n"] for r in esum["e7"]["rows"])
    q = [r for r in f2 if r["flow"] == ["layer", 4.0, 1.5] and r["nu"] == 0.05 and n_of(r) == e7n]
    if q and arm(q[0], "c3_1"):
        reg("CalTsFacFloor", f"{arm(q[0], 'c3_1')['p'] / q[0]['floors']['p']:.1f}", "factorial arm (1/3,1): e_p/floor "
            f"on the E7 case L(4nu,1.5), nu = 0.05, n = {e7n}", "factorial")
        reg("CalTsFacSHFloor", f"{arm(q[0], 'c1_1')['p'] / q[0]['floors']['p']:.1f}", "factorial arm (1,1) (= SH): "
            f"e_p/floor on the same case", "factorial")

    # ---------------------------------------------------------------- post hoc start control
    cfiles = {k: find_files(a.res, v) for k, v in CTL.items()}
    cdata = {k: load(v) for k, v in cfiles.items()}
    V["control_files"] = {k: [relpath(p) for p in v] for k, v in cfiles.items()}
    c2, cb2, cs2 = cdata["x1_2d"]
    c3, cb3, cs3 = cdata["x1_3d"]
    cs, cbs, css = cdata["x1_str"]
    cf2, _, _ = cdata["fac2d"]
    cf3, _, _ = cdata["fac3d"]
    c2, CL2 = levels(c2, "2d")
    c3, CL3 = levels(c3, "3d")
    VC = {"levels": {"2d": CL2, "3d": CL3}}
    creg = SubReg(reg, "Ctl", "post hoc start control")
    level_macros(creg, CL2, CL3, cs2, cs3, "control ")
    # the control is compared with the registered records on the same complete levels
    keep2 = {n for n, e in CL2.items() if e["complete"]}
    keep3 = {n for n, e in CL3.items() if e["complete"]}
    for tag, keep, L in (("Two", keep2, L2), ("Three", keep3, L3)):
        miss = [n for n in L if n not in keep]
        reg(f"Cal{tag}CtlMissing", ", ".join(map(str, miss)) if miss else "none", f"{'square' if tag == 'Two' else 'cubic'}"
            " cells: levels n whose start control is not complete", "x1_start")
        reg(f"Cal{tag}CtlNote", "" if not miss else
            f"The start control of the level{'s' if len(miss) > 1 else ''} $n={', '.join(map(str, miss))}$ was not "
            "finished when these numbers were generated; the control numbers below exclude "
            f"{'them' if len(miss) > 1 else 'it'}, and so do the primary numbers they are compared with.",
            "visible sentence on unfinished control levels (empty when complete)", "x1_start")
    c3f = [r for r in cf3 if n_of(r) in keep3] if keep3 else []
    ok3 = bool(keep3) and any(n <= 12 for n in keep3) and len(keep3) >= 2
    VC["available"] = dict(two=bool(keep2) and len(keep2) >= 2, three=ok3)
    RC = compute(creg, VC, c2, c3 if ok3 else x3, cs, cf2, cf3 if ok3 else f3, esum, cs2, cs3, css, cb2, cb3, cbs)
    V["control"] = VC
    # registered records restricted to the levels of the control (for the comparison only)
    if keep2 != {n for n, e in L2.items() if e["complete"]} or keep3 != {n for n, e in L3.items() if e["complete"]}:
        rreg = SubReg(None, None, "")
        compute(rreg, {}, [r for r in x2 if n_of(r) in keep2], [r for r in x3 if n_of(r) in keep3] if ok3 else x3,
                xs, f2, f3, esum, s2, s3, ss, b2, b3, bs)
        base = rreg.m
    else:
        base = reg.m
    # classification of every arm solve (registered criterion) and branch diagnostics
    CLS = classify_all(reg, V, {"2d": (x2all, cdata["x1_2d"][0]), "stretched": (xs, cs), "3d": (x3all, cdata["x1_3d"][0]),
                                "factorial 2d": (f2, cf2), "factorial 3d": (f3, cf3)})
    DIFF = compare_macros(base, creg.m)
    V["control_differences"] = DIFF
    S2c, C2c, S3c, C3c, SSc, CSc, F2c, F3c, Dvc, STc = RC
    # control values of the entries of the main-text table, in the table's own format, where the printed value differs
    items, nsame = [], 0
    for colname, A_, B_ in (("square cells", S2, S2c), ("cubic cells", S3, S3c if ok3 else None),
                            ("stretched cells", SS, SSc)):
        if B_ is None:
            continue
        sub = []
        for a_ in ("ST", "metric", "coth", "coth_dir", "cal_SH"):
            if a_ not in A_["gm"]:
                continue
            ents = [("$r_u$", fr(A_["gm"][a_]["u"]), fr(B_["gm"][a_]["u"])),
                    ("$r_p$", fr(A_["gm"][a_]["p"]), fr(B_["gm"][a_]["p"]))]
            if a_ != "cal_SH":
                ents += [("$f_u$", fsg(A_["frac"][a_]["u"]), fsg(B_["frac"][a_]["u"])),
                         ("$f_p$", fsg(A_["frac"][a_]["p"]), fsg(B_["frac"][a_]["p"]))]
            dif = [(q, y) for q, x, y in ents if x != y]
            nsame += len(ents) - len(dif)
            if dif:
                sub.append(", ".join(q for q, _ in dif) + f" of {NAME[a_]} " + ", ".join(y for _, y in dif))
        if sub:
            items.append(f"{colname}, " + "; ".join(sub))
    reg("CalTabCtlNote", ("Post hoc start control: " + "; ".join(items) + "; every other printed entry is the same.")
        if items else "Post hoc start control: every printed entry is the same.", "main-text table: control values of the "
        "entries whose printed value differs between the record sets, in the format of the table", "x1, x1_start")
    # largest by-viscosity difference (relative for ratios, absolute for fractions) above the material viscosities
    numax = max([x["nu"] for x in CLS["2d"]["rows"] + CLS["factorial 2d"]["rows"]
                 if x["cls"] in ("changed", "changed, one converged")], default=0)
    dd = []
    for nu, e in S2["by_nu"].items():
        f = S2c["by_nu"].get(nu)
        if float(nu) > numax and f:
            dd += [abs(f["gm"][a][q] / e["gm"][a][q] - 1) for a in e["gm"] for q in ("u", "p")]
            dd += [abs(f["frac"][a][q] - e["frac"][a][q]) for a in e["frac"] for q in ("u", "p")]
    for nu, e in F2["by_nu_all"].items():
        f = F2c["by_nu_all"].get(nu)
        if float(nu) > numax and f:
            dd += [abs(f["p"][a] / e["p"][a] - 1) for a in e["p"]]
    reg("CalTwoCtlAboveDiff", f"{max(dd):.1e}".replace("e-0", "e-").replace("e-", "\\times10^{-") + "}" if dd and max(dd) > 0
        else "0", "square cells and factorial: largest difference between the record sets of any by-viscosity ratio "
        "(relative) or recovered fraction (absolute) at the viscosities above those of the material changes",
        "x1, x1_start")
    if not ok3:
        for k in list(reg.m):
            if k.endswith("Ctl") and (k.startswith("CalThree") or k.startswith("CalFacThree")) and "Cls" not in k \
                    and not k.startswith(("CalThreeLevels", "CalThreeMeshTop", "CalThreeUnique", "CalThreeDupKeys",
                                          "CalThreeLines", "CalThreeDupDiff", "CalThreePartial")):
                reg.m[k]["value"] = "--"
        DIFF[:] = [d for d in DIFF if not (d["macro"].startswith("CalThree") or d["macro"].startswith("CalFacThree"))]
        S3c = None
    if not ok3:
        reg("CalThreeCtlAvail", "not available", "cubic cells: start control usable for 3D statements", "x1_start")
    else:
        reg("CalThreeCtlAvail", "available", "cubic cells: start control usable for 3D statements", "x1_start")

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_numbers.tex").write_text(reg.tex())
    hdr = "% generated by scripts/make_calibration_tex.py; do not edit\n"
    (out / "calibration_table.tex").write_text(hdr + tab_main(S2, S3, SS, len(C2), len(C3), len(CS)))
    for nm, recs, laws_, cal_, cap in (("2d", x2, ("ST", "metric", "coth"), ("cal_SH", "cal_coth"), "Two"),
                                       ("3d", x3, ("ST", "metric", "coth"), ("cal_SH", "pair_S53", "ridge_S53"), "Three")):
        (out / f"calibration_s10_cases{nm}.tex").write_text(
            hdr + captionize(tab_cases(recs, laws_), f"CalCapCases{cap}", f"tab:s10-cases{nm}"))
        (out / f"calibration_s10_cases{nm}_cal.tex").write_text(
            hdr + captionize(tab_cases(recs, cal_, show_sh=False, pair_arms=("cal_SH", "cal_coth")),
                             f"CalCapCases{cap}Cal", f"tab:s10-cases{nm}-cal"))
    (out / "calibration_s10_byvisc.tex").write_text(hdr + tab_byvisc(S2, S3, SS))
    (out / "calibration_s10_starts.tex").write_text(hdr + tab_starts(STs))
    (out / "calibration_s10_cmrefine.tex").write_text(hdr + tab_cmrefine(S2, S3))
    (out / "calibration_s10_gap.tex").write_text(hdr + tab_gap(S2, S3))
    exc = []
    for lab, D in (("square cells", S2), ("cubic cells", S3)):
        items = [f"{e['flow']}, $\\nu={fnu(e['nu'])}$, $n={e['meshes'][0]}\\to{e['meshes'][1]}$ "
                 f"({fm(e['cM'][0]).strip('$')} to {fm(e['cM'][1]).strip('$')})" for e in D["cM_exceptions"]]
        exc.append(f"{lab.capitalize()}: " + ("; ".join(items) if items else "none") + ".")
    (out / "calibration_s10_cmexceptions.tex").write_text(hdr + "\n\n".join(exc) + "\n")
    (out / "calibration_s10_orders.tex").write_text(hdr + captionize(tab_orders([("square", x2), ("cubic", x3)]),
                                                                       "CalCapOrders", "tab:s10-orders"))
    (out / "calibration_s10_pairs.tex").write_text(hdr + tab_pairs(S2, S3))
    (out / "calibration_s10_failures.tex").write_text(hdr + tab_failures([("square", S2), ("cubic", S3),
                                                                          ("stretched", {"failures_by_nu_arm": {}})]))
    (out / "calibration_s10_stretched.tex").write_text(hdr + captionize(tab_stretched(xs), "CalCapStretched", "tab:s10-stretched"))
    (out / "calibration_s10_graded_meshes.tex").write_text(hdr + tab_graded_meshes(summ))
    (out / "calibration_s10_graded_cases.tex").write_text(hdr + captionize(tab_graded_cases(x8), "CalCapGraded", "tab:s10-graded"))
    (out / "calibration_s10_graded_velocity.tex").write_text(hdr + captionize(tab_graded_velocity(x8), "CalCapGradedU", "tab:s10-graded-u"))
    t1, t2, ag = tab_predictions(x8, summ)
    G["against"] = ag
    (out / "calibration_s10_predictions.tex").write_text(hdr + captionize(t1, "CalCapPredictions",
                                                                                     "tab:s10-predictions"))
    (out / "calibration_s10_predictions_against.tex").write_text(hdr + t2)
    (out / "calibration_s10_posthoc.tex").write_text(hdr + captionize(tab_posthoc(x8, ph), "CalCapPosthoc", "tab:s10-posthoc"))
    (out / "calibration_s10_factorial.tex").write_text(hdr + tab_factorial(F2, F3))
    (out / "calibration_s10_factorial_mesh.tex").write_text(hdr + tab_factorial_mesh(F2, F3))
    d1, d2 = tab_divergence(Dv, esum)
    (out / "calibration_s10_divergence.tex").write_text(hdr + d1)
    (out / "calibration_s10_etwo.tex").write_text(hdr + d2)
    (out / "calibration_s10_ctl_class.tex").write_text(hdr + tab_ctl_class(CLS))
    (out / "calibration_s10_ctl_breakdown.tex").write_text(hdr + tab_ctl_breakdown(CLS))
    (out / "calibration_s10_ctl_changed.tex").write_text(hdr + captionize(tab_ctl_changed(CLS), "CalCapCtlChanged",
                                                                          "tab:s10-ctl-changed"))
    (out / "calibration_s10_ctl_side.tex").write_text(hdr + tab_ctl_side(reg.m))
    (out / "calibration_s10_ctl_byvisc.tex").write_text(hdr + tab_ctl_byvisc(S2, S2c, S3, S3c if ok3 else None, F2, F2c))
    (out / "calibration_s10_starts_ctl.tex").write_text(hdr + tab_starts(STc))
    V["macros"] = reg.m
    a.values.write_text(json.dumps(V, indent=1, default=float))
    for k, v in reg.m.items():
        print(f"{k:28s} {v['value']}")
    print("files:", {k: [p.name for p in v] for k, v in files.items()})
    print("cases:", {k: len(v[0]) for k, v in data.items()})


if __name__ == "__main__":
    main()
