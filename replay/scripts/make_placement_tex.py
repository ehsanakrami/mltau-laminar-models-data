"""Numbers and tables of Section 6 ("What placement adds"), Supplement S15 ("Ceilings") and S16 ("Rules trained on
other flows").

Every number printed in article/placement_results.tex, article/supp/s15_ceilings.tex and
article/supp/s16_trained_rules.tex comes from this script. Records may still be growing: a truncated last line is
skipped and counted, every aggregate prints its case count, and a quantity without records is written as a visible
\\pending{...} marker that names what is missing (rerun the script when the records are complete).

Inputs (records of the open study, under --res, default verification/headroom/results)
  ceilings          x3/2d.jsonl, x3/3d.jsonl, x3/perm3d.jsonl and the arrays x3/arrays_2d/*.npz (fields)
  deployed rules    x4/2d/{test,fit,teachers}.jsonl, x4/3d/{test,fit}.jsonl
  cavity            x7/2d/{test,reference}.jsonl, x7/3d/{test,reference}.jsonl (3D: may be absent or refused)
  regime map        x1 records of the untuned laws on the same flows (found as in make_calibration_tex.py)
  field figure      placement_fields_values.json written by scripts/plot_placement_fields.py (optional)

Outputs
  data/elev_20261213/placement_numbers.tex       one \\newcommand per number (letters-only names), each preceded by a
                                                 comment with its definition and source
  data/elev_20261213/placement_table.tex         main-text table of Section 6
  data/elev_20261213/placement_s15_*.tex, placement_s16_*.tex   tables of the supplement
  verification/headroom/results/placement_values.json   every value with its definition and the cases behind it

Definitions (Section 4 of the article; where the design is silent, the most inclusive choice, stated here)
  paired geometric mean of arm A over arm B: exp(mean log(e_A/e_B)) over the cases on which both converged;
  permutation control: the five permuted fields of a rule are paired with the rule on their own case (5 pairs/case);
  per-cell ceiling (L7) of a case: of the optimizations from the per-case pair and from SH (1, 1), the one with the
      lower F; defined only once both optimizations are on record (a failed one counts as on record);
  smoothed ceiling: the same with the lower penalised objective, for each penalty lambda;
  mesh-independent ceiling (L6) of a flow and viscosity: the lattice K in {3, 5, 9} with the lowest training
      objective (defined once all three are on record); in sample on n = 16, a transfer on n = 32, 48, 64;
  class ceiling (L5): affine rule optimized on the case (e1); network: the seed with the lowest objective (f1,
      defined once all three seeds are on record);
  ladder: rungs L0 SH, L1 coth, L2 family pair, L3 deployed rule of the class (R3 affine, R4 network), L4 per-case
      pair, L5 class ceiling, L6 mesh-independent field (2D only), L7 per-cell field, L8 floor, on the cases on which
      every rung exists; share of rung k = log(GM_k/GM_{k-1}) / log(GM_floor/GM_SH) of the geometric means over that
      set (the shares add up to one by Eq. (att-telescope));
  start of a solve: 'given' = the start stated by the experiment (zero for every deployed arm); 'interpolant' = the
      nodal interpolant of the exact solution (cavity: of the reference); 'continuation*' = multiplier continuation.

Usage: python3 scripts/make_placement_tex.py [--res DIR] [--out DIR] [--values FILE]
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]                     # work/paper
H = ROOT / "verification" / "headroom"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_calibration_tex as mc                              # noqa: E402  (record lookup, formatting)

fpc, fnu = mc.fpc, mc.fnu


def fr(x):
    """Ratio with three significant figures (0.988, 1.00, 12.3); a value that rounds to one prints as 1.00."""
    t = mc.fr(x)
    return "1.00" if t == "1.000" else t
LOWER, UPPER = 1 / 128, 4.0
Q4 = ("u", "p", "d", "H1")
RN = {"R1": "Rone", "R2": "Rtwo", "R3": "Rthree", "R4": "Rfour", "R3_half": "Rthreehalf",
      "R3_quarter": "Rthreequarter", "R1p": "Ronep", "R3p": "Rthreep"}
RULES2 = ("R1", "R2", "R3", "R4")
G2 = {"i": "Gi", "ii": "Gii", "iii": "Giii", "all": "Gall"}
G3 = {"primary": "Primary", "doubled": "Doubled", "centred": "Centred", "all": "All"}
NAME = {"SH": "SH", "coth": "coth", "ST": "ST", "metric": "metric", "family_pair": "family pair",
        "percase_pair": "per-case pair", "S53_pair": "pair $(0.607,1/128)$", "R1": "R1", "R2": "R2", "R3": "R3",
        "R4": "R4", "R3_half": "R3, half of the flows", "R3_quarter": "R3, quarter of the flows",
        "R1p": "R1$'$", "R3p": "R3$'$", "R4_s1": "R4, seed 1", "R4_s2": "R4, seed 2"}
PEND = r"\pending{%s}"
TIE = 1e-9                                                     # joint wins: |ratio - 1| < TIE is a tie


# ======================================================================================================== input
def read_jsonl(path):
    recs, bad = [], 0
    if not path.exists():
        return recs, bad
    for line in open(path):
        if not line.strip():
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return recs, bad


def gm(v):
    v = [x for x in v if x is not None and np.isfinite(x) and x > 0]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def okd(a):
    return isinstance(a, dict) and "failure" not in a and "u" in a and "p" in a


def flow_tex(f):
    if f[0] == "layer":
        return f"L$({f[1]:g}\\nu,{f[2]:g})$"
    return f"{f[1]}$({f[2]:g},{f[3]:g})$"


def grid_tex(g):
    g = list(g)
    if len(set(g)) == 1:
        return f"${g[0]}^{len(g)}$" if len(g) == 3 else str(g[0])
    return "$" + r"\times".join(map(str, g)) + "$"


def ckey(flow, nu, grid):
    return json.dumps([flow, nu, list(grid)])


def ctext(flow, nu, grid):
    return f"{flow_tex(flow)}, nu={nu:g}, n={'x'.join(map(str, grid))}"


# ======================================================================================================= registry
class Reg(mc.Reg):
    def tex(self):
        out = ["% generated by scripts/make_placement_tex.py; do not edit. One macro per number of Section 6, S15, S16.",
               "% Each macro is preceded by its definition and its source records."]
        for k, v in self.m.items():
            out.append(f"% {k}: {v['definition']} [{v['source']}]")
            out.append(f"\\newcommand{{\\{k}}}{{{v['value']}}}")
        return "\n".join(out) + "\n"


def num(x, f=fr, what="value not on record yet"):
    """Formatted value, or a pending marker if the value does not exist."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return PEND % what
    return f(x)


def fsh(x):
    """Share (fraction of the default-to-floor distance), percent with sign."""
    if x is None or not np.isfinite(x):
        return "--"
    t = f"{100 * abs(x):.0f}\\%"
    return ("$-$" + t) if x < 0 and round(100 * abs(x)) != 0 else t


def fsci(x):
    """Small positive number in LaTeX scientific notation, two digits."""
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def frac_range(v, f=fr):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "--"
    return mc.frange(min(v), max(v), f)


# =========================================================================================== generic paired pieces
def pairs(recs, a, b, q, arms=lambda r: r["arms"]):
    out = []
    for r in recs:
        A, B = arms(r).get(a), arms(r).get(b)
        if okd(A) and okd(B):
            out.append(A[q] / B[q])
    return out


def wins(recs, a, b, arms=lambda r: r["arms"]):
    """joint criterion: strict and 5% margin, both directions (Section 4)."""
    s_ab = s_ba = m_ab = m_ba = 0
    for r in recs:
        A, B = arms(r).get(a), arms(r).get(b)
        if not (okd(A) and okd(B)):
            continue
        ru, rp, rd = A["u"] / B["u"], A["p"] / B["p"], A["d"] / B["d"]
        lt = lambda x: x < 1 - TIE                              # ratios within 1e-9 of one are ties, not wins
        s_ab += lt(ru) and lt(rp) and rd <= 1.2
        m_ab += ru < 0.95 and rp < 0.95 and rd <= 1.2
        ru, rp, rd = 1 / ru, 1 / rp, 1 / rd
        s_ba += lt(ru) and lt(rp) and rd <= 1.2
        m_ba += ru < 0.95 and rp < 0.95 and rd <= 1.2
    return dict(strict=[s_ab, s_ba], margin=[m_ab, m_ba])


def cmp(recs, a, b, arms=lambda r: r["arms"]):
    d = {q: gm(pairs(recs, a, b, q, arms)) for q in Q4}
    d["n"] = len(pairs(recs, a, b, "u", arms))
    d.update(wins(recs, a, b, arms))
    return d


def perm_cmp(recs, rule, ref=None, nperm=5):
    """rule vs its permutations (ref None) or permutations vs ref; 5 pairs per case."""
    out = {q: [] for q in Q4}
    w = dict(strict=[0, 0], margin=[0, 0])
    for r in recs:
        for k in range(nperm):
            P = f"{rule}/perm{k}"
            if P not in r["arms"]:
                continue
            a, b = (rule, P) if ref is None else (P, ref)
            A, B = r["arms"].get(a), r["arms"].get(b)
            if not (okd(A) and okd(B)):
                continue
            for q in Q4:
                out[q].append(A[q] / B[q])
            ww = wins([dict(arms={"a": A, "b": B})], "a", "b")
            for kk in w:
                w[kk] = [w[kk][0] + ww[kk][0], w[kk][1] + ww[kk][1]]
    d = {q: gm(v) for q, v in out.items()}
    d["n"] = len(out["u"])
    d.update(w)
    return d


# ============================================================================================ X4: deployed rules
def starts_of(recs, arms_of=lambda r: r["arms"]):
    c = defaultdict(Counter)
    for r in recs:
        for a, v in arms_of(r).items():
            if okd(v) or (isinstance(v, dict) and "start" in v and "failure" not in v):
                c[a][v.get("start", "not recorded")] += 1
            elif isinstance(v, dict) and "failure" in v:
                c[a]["failed"] += 1
    return c


def x4_two(reg, V, res):
    T, bad = read_jsonl(res / "x4" / "2d" / "test.jsonl")
    fit, _ = read_jsonl(res / "x4" / "2d" / "fit.jsonl")
    teach, _ = read_jsonl(res / "x4" / "2d" / "teachers.jsonl")
    F = {r["key"]: r for r in fit}
    D = dict(cases=len(T), truncated=bad)
    groups = {"i": [r for r in T if r["group"] == "i"], "ii": [r for r in T if r["group"] == "ii"],
              "iii": [r for r in T if r["group"] == "iii"], "all": T}
    reg("PlTwoTestN", len(T), "rule tests 2D: test cases with a record (groups i, ii, iii)", "x4/2d/test.jsonl")
    for g, G in G2.items():
        reg(f"PlTwo{G}N", len(groups[g]), f"rule tests 2D: cases of group {g}", "x4/2d/test.jsonl",
            [ctext(r["flow"], r["nu"], r["grid"]) for r in groups[g]])
    tr = [r for r in teach if r.get("kind") == "train"]
    va = [r for r in teach if r.get("kind") == "val"]
    reg("PlTwoTrainN", len(tr), "rule tests 2D: training cases with a record", "x4/2d/teachers.jsonl")
    reg("PlTwoTrainDropped", sum(r.get("status") != "ok" for r in tr), "training cases dropped (failed SH or oracle)",
        "x4/2d/teachers.jsonl")
    reg("PlTwoValN", len(va), "validation cases", "x4/2d/teachers.jsonl")
    reg("PlTwoTrainFlows", len({json.dumps([r['flow'], r['nu']]) for r in tr}),
        "training flows (flow and viscosity) of the 2D rules", "x4/2d/teachers.jsonl")
    fp = F["family_pair"]["pair"]
    reg("PlTwoFamCM", f"{fp[0]:.3f}", "2D family pair: momentum multiplier (fitted on the training cases)", "x4/2d/fit")
    reg("PlTwoFamCC", mc.fm(fp[1]), "2D family pair: continuity multiplier", "x4/2d/fit")
    # comparisons by group
    refs = ("family_pair", "coth", "percase_pair")
    arms = ("SH", "coth", "family_pair", "percase_pair", *RULES2, "R3_half", "R3_quarter", "R4_s1", "R4_s2")
    D["groups"] = {}
    for g, G in G2.items():
        S = groups[g]
        E = D["groups"][g] = {"n": len(S), "cmp": {}, "controls": {}}
        for ref in refs:
            for a in arms:
                if a != ref:
                    E["cmp"][f"{a}|{ref}"] = cmp(S, a, ref)
        for rule in (*RULES2, "R3_half", "R3_quarter"):
            E["controls"][rule] = dict(vs_gm=cmp(S, rule, f"{rule}/gm"), vs_perm=perm_cmp(S, rule),
                                       gm_vs_family=cmp(S, f"{rule}/gm", "family_pair"),
                                       perm_vs_family=perm_cmp(S, rule, "family_pair"),
                                       gm_vs_coth=cmp(S, f"{rule}/gm", "coth"))
        RF = {"family_pair": "Fam", "coth": "Coth", "percase_pair": "Case"}
        for a in (*RULES2, "R3_half", "R3_quarter", "SH", "coth", "percase_pair"):
            for ref in refs:
                if a == ref:
                    continue
                c = E["cmp"][f"{a}|{ref}"]
                nm = RN.get(a, {"SH": "SH", "coth": "Coth", "percase_pair": "Case"}.get(a))
                for q, Qn in (("u", "U"), ("p", "P"), ("d", "D")):
                    reg(f"PlTwo{G}{nm}{RF[ref]}{Qn}", fr(c[q]),
                        f"2D group {g}: paired GM of e_{q}({NAME[a]})/e_{q}({NAME[ref]}) ({c['n']} cases)", "x4/2d")
                reg(f"PlTwo{G}{nm}{RF[ref]}WinFor", c["strict"][0],
                    f"2D group {g}: joint wins of {NAME[a]} over {NAME[ref]} (strict)", "x4/2d")
                reg(f"PlTwo{G}{nm}{RF[ref]}WinAgainst", c["strict"][1],
                    f"2D group {g}: joint wins of {NAME[ref]} over {NAME[a]} (strict)", "x4/2d")
                reg(f"PlTwo{G}{nm}{RF[ref]}MarFor", c["margin"][0],
                    f"2D group {g}: joint wins of {NAME[a]} over {NAME[ref]} with 5% margin", "x4/2d")
                reg(f"PlTwo{G}{nm}{RF[ref]}MarAgainst", c["margin"][1],
                    f"2D group {g}: joint wins of {NAME[ref]} over {NAME[a]} with 5% margin", "x4/2d")
        for rule in (*RULES2, "R3_half", "R3_quarter"):
            C = E["controls"][rule]
            for q, Qn in (("u", "U"), ("p", "P")):
                reg(f"PlTwo{G}{RN[rule]}Gm{Qn}", fr(C["vs_gm"][q]),
                    f"2D group {g}: GM e_{q}({rule})/e_{q}(its casewise geometric-mean replacement)", "x4/2d")
                reg(f"PlTwo{G}{RN[rule]}Perm{Qn}", fr(C["vs_perm"][q]),
                    f"2D group {g}: GM e_{q}({rule})/e_{q}(its permutations), 5 per case ({C['vs_perm']['n']} pairs)",
                    "x4/2d")
                reg(f"PlTwo{G}{RN[rule]}GmFam{Qn}", fr(C["gm_vs_family"][q]),
                    f"2D group {g}: GM e_{q}(geometric-mean replacement of {rule})/e_{q}(family pair)", "x4/2d")
                reg(f"PlTwo{G}{RN[rule]}PermFam{Qn}", fr(C["perm_vs_family"][q]),
                    f"2D group {g}: GM e_{q}(permutations of {rule})/e_{q}(family pair)", "x4/2d")
            reg(f"PlTwo{G}{RN[rule]}GmWinFor", C["vs_gm"]["strict"][0],
                f"2D group {g}: joint wins of {rule} over its geometric-mean replacement", "x4/2d")
            reg(f"PlTwo{G}{RN[rule]}GmWinAgainst", C["vs_gm"]["strict"][1],
                f"2D group {g}: joint wins of the replacement over {rule}", "x4/2d")
            reg(f"PlTwo{G}{RN[rule]}PermWinFor", C["vs_perm"]["strict"][0],
                f"2D group {g}: joint wins of {rule} over its permutations (of {C['vs_perm']['n']} pairs)", "x4/2d")
            reg(f"PlTwo{G}{RN[rule]}PermPairs", C["vs_perm"]["n"], f"2D group {g}: rule-permutation pairs", "x4/2d")
    # placement share of the pressure gain of R3 and R4 over the family pair (groups i and ii together)
    S12 = groups["i"] + groups["ii"]
    D["placement_share"] = {}
    for rule in ("R3", "R4"):
        lr = sum(math.log(r["arms"][rule]["p"] / r["arms"]["family_pair"]["p"]) for r in S12)
        lg = sum(math.log(r["arms"][f"{rule}/gm"]["p"] / r["arms"]["family_pair"]["p"]) for r in S12)
        share = 1 - lg / lr if lr else float("nan")
        D["placement_share"][rule] = dict(log_rule=lr, log_gm=lg, share=share, n=len(S12))
        reg(f"PlTwo{RN[rule]}PlaceShare", fpc(share),
            f"2D groups i+ii: share of the log pressure gain of {rule} over the family pair NOT reached by its "
            f"geometric-mean replacement, 1 - sum log(gm/fam) / sum log(rule/fam) ({len(S12)} cases)", "x4/2d")
        c = cmp(S12, rule, "family_pair")
        for q, Qn in (("u", "U"), ("p", "P")):
            reg(f"PlTwoGonetwo{RN[rule]}Fam{Qn}", fr(c[q]),
                f"2D groups i and ii together: GM e_{q}({rule})/e_{q}(family pair) ({c['n']} cases)", "x4/2d")
    reg("PlTwoGonetwoN", len(S12), "2D groups i and ii together: cases", "x4/2d")
    # identical-to-replacement fields on stretched cells (saturated rules)
    sat = {}
    for rule in (*RULES2, "R3_half", "R3_quarter"):
        s = [r for r in groups["iii"] if r["arms"][rule].get("log_std") is not None and
             max(r["arms"][rule]["log_std"]) < 1e-9]
        sat[rule] = len(s)
        reg(f"PlTwoGiii{RN[rule]}Uniform", len(s),
            f"2D group iii: cases on which the field of {rule} is uniform (log std below 1e-9 in both channels)", "x4/2d")
        ab = [r["arms"][rule].get("at_bound") for r in groups["iii"]]
        reg(f"PlTwoGiii{RN[rule]}AtBoundM", frac_range([a[0] for a in ab if a], fpc),
            f"2D group iii: share of cells with c_M of {rule} on a bound (range over the cases)", "x4/2d")
        gmv = [r["arms"][rule]["gm"][0] for r in groups["iii"]]
        reg(f"PlTwoGiii{RN[rule]}CM", frac_range(gmv, mc.fm),
            f"2D group iii: geometric mean of c_M of {rule} (range over the cases)", "x4/2d")
    D["stretched_uniform"] = sat
    # learning curve and seeds
    D["learning"] = {}
    for rule in ("R3_quarter", "R3_half", "R3"):
        f = F[rule]
        D["learning"][rule] = dict(cases=f["cases"], flows=f["flows"], objective=f["objective"],
                                   iterations=f["iterations"], message=f["message"],
                                   by_group={g: {q: E["cmp"][f"{rule}|family_pair"][q] for q in ("u", "p")}
                                             for g, E in D["groups"].items()})
        reg(f"Pl{RN[rule]}Flows", f["flows"], f"training flows of {rule}", "x4/2d/fit")
        reg(f"Pl{RN[rule]}Cases", f["cases"], f"training cases of {rule}", "x4/2d/fit")
        reg(f"Pl{RN[rule]}Iter", f["iterations"], f"L-BFGS-B iterations of {rule}", "x4/2d/fit")
    sel = F["R4"]["selected_seed"]
    vo = F["R4"]["validation_objectives"]
    reg("PlRfourSeed", sel, "seed of the selected network R4 (lowest validation objective)", "x4/2d/fit")
    reg("PlRfourValRange", f"from {mc.fsg(min(vo.values()))} to {mc.fsg(max(vo.values()))}",
        "range of the validation objectives (mean F) of the three seeds", "x4/2d/fit")
    others = sorted(k for k in vo if k != f"R4_s{sel}")
    D["seeds"] = {}
    for k in [f"R4_s{sel}"] + others:
        arm = "R4" if k == f"R4_s{sel}" else k
        D["seeds"][k] = {g: {q: E["cmp"][f"{arm}|family_pair"][q] for q in ("u", "p")} for g, E in D["groups"].items()}
        D["seeds"][k]["iterations"] = F[k]["iterations"]
        D["seeds"][k]["message"] = F[k]["message"]
        D["seeds"][k]["validation"] = F[k]["validation_objective"]
    for g, G in G2.items():
        ps = [D["seeds"][k][g]["p"] for k in D["seeds"]]
        us = [D["seeds"][k][g]["u"] for k in D["seeds"]]
        reg(f"PlTwo{G}SeedsP", frac_range(ps), f"2D group {g}: range over the three seeds of R4 of GM e_p/e_p(family pair)",
            "x4/2d")
        reg(f"PlTwo{G}SeedsU", frac_range(us), f"2D group {g}: range over the three seeds of R4 of GM e_u/e_u(family pair)",
            "x4/2d")
    n_iter_lim = sum(F[k]["iterations"] >= 500 for k in vo)
    reg("PlRfourSeedsAtLimit", n_iter_lim, "seeds of R4 whose training stopped at the iteration limit 500", "x4/2d/fit")
    reg("PlRthreeMessage", "converged" if F["R3"]["message"].startswith("CONVERGENCE") else "stopped at the limit",
        "termination of the R3 training", "x4/2d/fit")
    both = all(F[k]["message"].startswith("CONVERGENCE") for k in ("R3", "R3_half"))
    reg("PlRthreeBothMessage", "both converged" if both else "not both converged",
        "termination of the R3 trainings on half and on all of the flows", "x4/2d/fit")
    # failures
    fails = [(r["key"], a) for r in T for a, v in r["arms"].items() if not okd(v)]
    fit_fail = [k for k, f in F.items() if f.get("status") != "ok"]
    D["failures"] = dict(arms=fails, fits=fit_fail, dropped=[r["key"] for r in tr if r.get("status") != "ok"])
    reg("PlTwoFailArms", len(fails), "2D rule tests: failed arm solves (all arms and controls)", "x4/2d")
    reg("PlTwoFailFits", len(fit_fail) + sum(f.get("failed_trials", 0) > 0 for f in F.values()),
        "2D fits failed or with trial points without a converged solve", "x4/2d/fit")
    # starts (F20)
    st = starts_of(T)
    D["starts"] = {a: dict(c) for a, c in st.items()}
    dep = ["SH", "coth", "family_pair", *RULES2, "R3_half", "R3_quarter", "R4_s1", "R4_s2"]
    ctl = [a for a in st if "/" in a]
    nint = lambda arms: sum(st[a].get("interpolant", 0) for a in arms)
    ncont = lambda arms: sum(v for a in arms for k, v in st[a].items() if k.startswith("continuation"))
    ntot = lambda arms: sum(v for a in arms for k, v in st[a].items() if k != "failed")
    reg("PlTwoDepSolves", ntot(dep), "2D rule tests: converged solves of deployable arms (SH, coth, family pair, "
        "R1-R4 with the subset rules and seeds)", "x4/2d")
    reg("PlTwoDepInterp", nint(dep), "of these, solves that converged only from the nodal interpolant of the exact "
        "solution", "x4/2d")
    reg("PlTwoDepCont", ncont(dep), "of these, solves that needed the multiplier continuation", "x4/2d")
    reg("PlTwoCtlSolves", ntot(ctl), "2D rule tests: converged solves of the controls (replacements, permutations)",
        "x4/2d")
    reg("PlTwoCtlInterp", nint(ctl), "of these, from the nodal interpolant", "x4/2d")
    reg("PlTwoCaseInterp", nint(["percase_pair"]), "per-case pair solves from the interpolant", "x4/2d")
    icases = sorted({r["key"] for r in T for a in dep if r["arms"][a].get("start") == "interpolant"})
    D["interp_cases"] = icases
    reg("PlTwoInterpCases", len(icases), "2D rule tests: cases with at least one deployable-arm solve from the "
        "interpolant", "x4/2d", icases)
    nus = Counter(json.loads(k)[3] for k in icases)
    reg("PlTwoInterpNu", ", ".join(f"{k:g}" for k in sorted(nus)) if nus else "--",
        "viscosities of those cases", "x4/2d")
    gr = Counter(json.loads(k)[1] for k in icases)
    reg("PlTwoInterpGroups", ", ".join(sorted(gr)) if gr else "--", "groups of those cases", "x4/2d")
    for rule in RULES2:
        reg(f"PlTwo{RN[rule]}Interp", st[rule].get("interpolant", 0),
            f"2D: solves of {rule} (40 test cases) from the interpolant", "x4/2d")
    reg("PlTwoSHInterp", st["SH"].get("interpolant", 0), "2D: SH solves from the interpolant", "x4/2d")
    reg("PlTwoFamInterp", st["family_pair"].get("interpolant", 0), "2D: family-pair solves from the interpolant (of 40)",
        "x4/2d")
    reg("PlTwoRuleSolves", sum(st[r].get("given", 0) + st[r].get("interpolant", 0) for r in RULES2),
        "2D: converged solves of R1-R4", "x4/2d")
    reg("PlTwoRuleInterp", sum(st[r].get("interpolant", 0) for r in RULES2), "2D: of these from the interpolant",
        "x4/2d")
    V["x4_2d"] = D
    return D, T, groups


def x4_three(reg, V, res):
    T, bad = read_jsonl(res / "x4" / "3d" / "test.jsonl")
    fit, _ = read_jsonl(res / "x4" / "3d" / "fit.jsonl")
    F = {r["key"]: r for r in fit}
    D = dict(cases=len(T), truncated=bad, groups={})
    groups = {g: [r for r in T if r["group"] == g] for g in ("primary", "doubled", "centred")}
    groups["all"] = T
    reg("PlThreeTestN", len(T), "3D rule tests: test cases with a record", "x4/3d")
    fp = F["family_pair"]["pair"]
    reg("PlThreeFamCM", f"{fp[0]:.3f}", "3D family pair (fitted on the twelve training cases): c_M", "x4/3d/fit")
    reg("PlThreeRthreepIter", F["R3p"]["iterations"], "L-BFGS-B iterations of R3'", "x4/3d/fit")
    reg("PlThreeRthreepMessage", "converged" if F["R3p"]["message"].startswith("CONVERGENCE") else
        "stopped at the iteration limit", "termination of the R3' training", "x4/3d/fit")
    RF = {"family_pair": "Fam", "S53_pair": "Val", "coth": "Coth", "percase_pair": "Case"}
    for g, G in G3.items():
        S = groups[g]
        E = D["groups"][g] = {"n": len(S), "cmp": {}, "controls": {}}
        reg(f"PlThree{G}N", len(S), f"3D group {g}: cases", "x4/3d")
        for ref in RF:
            for a in ("SH", "ST", "coth", "S53_pair", "family_pair", "percase_pair", "R1p", "R3p"):
                if a == ref:
                    continue
                c = E["cmp"][f"{a}|{ref}"] = cmp(S, a, ref)
                if a in ("R1p", "R3p", "coth", "S53_pair", "percase_pair") and c["n"]:
                    nm = RN.get(a, {"coth": "Coth", "S53_pair": "Val", "percase_pair": "Case"}.get(a))
                    for q, Qn in (("u", "U"), ("p", "P")):
                        reg(f"PlThree{G}{nm}{RF[ref]}{Qn}", fr(c[q]),
                            f"3D group {g}: GM e_{q}({NAME[a]})/e_{q}({NAME[ref]}) ({c['n']} cases)", "x4/3d")
                    reg(f"PlThree{G}{nm}{RF[ref]}WinFor", c["strict"][0], f"3D {g}: wins of {a} over {ref}", "x4/3d")
                    reg(f"PlThree{G}{nm}{RF[ref]}WinAgainst", c["strict"][1], f"3D {g}: wins of {ref} over {a}",
                        "x4/3d")
        for rule in ("R1p", "R3p"):
            C = E["controls"][rule] = dict(vs_gm=cmp(S, rule, f"{rule}/gm"), vs_perm=perm_cmp(S, rule),
                                           gm_vs_family=cmp(S, f"{rule}/gm", "family_pair"))
            for q, Qn in (("u", "U"), ("p", "P")):
                reg(f"PlThree{G}{RN[rule]}Gm{Qn}", fr(C["vs_gm"][q]), f"3D {g}: GM {rule}/its replacement, e_{q}",
                    "x4/3d")
                reg(f"PlThree{G}{RN[rule]}Perm{Qn}", fr(C["vs_perm"][q]), f"3D {g}: GM {rule}/its permutations, e_{q}",
                    "x4/3d")
    uu = [D["groups"][g]["cmp"][f"{r}|family_pair"]["u"] for g in ("primary", "doubled", "centred") for r in ("R1p", "R3p")]
    reg("PlThreeRulesFamURange", frac_range(uu), "3D: range over groups and over R1', R3' of GM e_u/e_u(family pair)",
        "x4/3d")
    st = starts_of(T)
    D["starts"] = {a: dict(c) for a, c in st.items()}
    dep = ["SH", "ST", "coth", "family_pair", "S53_pair", "R1p", "R3p"]
    reg("PlThreeDepSolves", sum(v for a in dep for k, v in st[a].items() if k != "failed"),
        "3D rule tests: converged solves of deployable arms", "x4/3d")
    reg("PlThreeDepInterp", sum(st[a].get("interpolant", 0) for a in dep), "of these from the interpolant", "x4/3d")
    fails = [(r["key"], a) for r in T for a, v in r["arms"].items() if not okd(v)]
    reg("PlThreeFailArms", len(fails), "3D rule tests: failed arm solves", "x4/3d")
    D["failures"] = fails
    V["x4_3d"] = D
    return D, T, groups


def x1_laws(reg, V, res, T2):
    """ST and metric of the regime map on the 2D test cases that the regime map contains (n = 16, 32)."""
    files = mc.find_files(res, mc.CANDIDATES["x1_2d"])
    recs, _, _ = mc.load(files)
    idx = {ckey(r["flow"], r["nu"], r["grid"] if "grid" in r else [r["n"]] * 2): r for r in recs}
    rows, agree = [], []
    for r in T2:
        k = ckey(r["flow"], r["nu"], r["grid"])
        x = idx.get(k)
        if x is None:
            continue
        arms = dict(r["arms"])
        for lw in ("ST", "metric"):
            a = x["arms"].get(lw)
            arms[lw] = a if okd(a) else {"failure": "x1"}
        if okd(x["arms"].get("SH")) and okd(r["arms"]["SH"]):
            agree.append(max(abs(x["arms"]["SH"][q] / r["arms"]["SH"][q] - 1) for q in ("u", "p")))
            if okd(x["arms"].get("coth")) and okd(r["arms"]["coth"]):
                agree.append(max(abs(x["arms"]["coth"][q] / r["arms"]["coth"][q] - 1) for q in ("u", "p")))
        rows.append(dict(r, arms=arms))
    D = dict(n=len(rows), max_rel_diff_SH_coth=max(agree) if agree else None, cmp={})
    reg("PlLawN", len(rows), "2D rule tests on meshes of the regime map (n = 16, 32): cases", "x1+x4",
        [ctext(r["flow"], r["nu"], r["grid"]) for r in rows])
    reg("PlLawAgree", f"{max(agree):.0e}" if agree else "--",
        "largest relative difference of e_u, e_p of SH and coth between the regime map and the rule tests", "x1+x4")
    best = None
    for lw in ("ST", "metric", "coth"):
        c = cmp(rows, lw, "family_pair")
        D["cmp"][lw] = c
        if best is None or c["p"] < D["cmp"][best]["p"]:
            best = lw
    D["best_law_p"] = best
    reg("PlLawBest", best, "untuned law with the smallest GM e_p on these cases", "x1+x4")
    for lw in ("ST", "metric", "coth"):
        for q, Qn in (("u", "U"), ("p", "P")):
            reg(f"PlLaw{lw.capitalize()}Fam{Qn}", fr(D["cmp"][lw][q]),
                f"GM e_{q}({lw})/e_{q}(family pair) on the {len(rows)} cases", "x1+x4")
    for rule in RULES2:
        for lw in ("ST", "metric", "coth"):
            c = D["cmp"][f"{rule}|{lw}"] = cmp(rows, rule, lw)
        cb = D["cmp"][f"{rule}|{best}"]
        for q, Qn in (("u", "U"), ("p", "P")):
            reg(f"PlLaw{RN[rule]}Best{Qn}", fr(cb[q]),
                f"GM e_{q}({rule})/e_{q}(best untuned law, {best}) on the {len(rows)} cases", "x1+x4")
        reg(f"PlLaw{RN[rule]}BestWinFor", cb["strict"][0], f"joint wins of {rule} over {best}", "x1+x4")
        reg(f"PlLaw{RN[rule]}BestWinAgainst", cb["strict"][1], f"joint wins of {best} over {rule}", "x1+x4")
    V["x1_laws_on_tests"] = D
    return D, rows


# ============================================================================================ X7: cavity
def x7(reg, V, res):
    T, bad = read_jsonl(res / "x7" / "2d" / "test.jsonl")
    cases = [r for r in T if r.get("kind") == "case"]
    rd = [r for r in T if r.get("kind") == "refdiff"]
    refs_rec, _ = read_jsonl(res / "x7" / "2d" / "reference.jsonl")
    D = dict(cases=len(cases), truncated=bad)
    reg("PlCavN", len(cases), "cavity 2D: test cases (3 viscosities x 3 meshes)", "x7/2d")
    nus = sorted({r["nu"] for r in cases})
    reg("PlCavNus", ", ".join(f"1/{round(1 / n)}" for n in sorted(nus, reverse=True)), "cavity viscosities", "x7/2d")
    reg("PlCavMeshes", ", ".join(str(n) for n in sorted({r["n"] for r in cases})), "cavity test meshes", "x7/2d")
    ref_ok = [r for r in refs_rec if r.get("kind") == "reference" and r.get("status") == "ok"]
    reg("PlCavRefN", len(ref_ok), "cavity references converged (two laws x three viscosities, 512^2 cells)", "x7/2d")
    reg("PlCavRefIts", frac_range([r["iterations"] for r in ref_ok], lambda x: f"{x:g}"),
        "Newton iterations of the reference solves", "x7/2d")
    diff = {q: max(r["rel"][q] for r in rd) for q in ("u", "p", "H1")} if rd else {}
    D["refdiff"] = [dict(nu=r["nu"], rel=r["rel"], obs=r["observable_diff"]) for r in rd]
    for q, Qn in (("u", "U"), ("p", "P"), ("H1", "H")):
        reg(f"PlCavRefDiff{Qn}", fsci(diff[q]) if diff else "--",
            f"cavity: largest relative difference of the two references in {q} over the viscosities", "x7/2d")
    reg("PlCavRefDiffObs", fsci(max(abs(r['observable_diff'][k]) for r in rd for k in ('lid_force_rel', 'profiles_rel', 'wall_p_rel')))
        if rd else "--", "cavity: largest relative difference of the two references in the three observables", "x7/2d")
    arms = ["SH", "ST", "metric", "coth", "family_pair", *[a for r in RULES2 for a in (r, f"{r}/gm")],
            "percase_pair@coth", "percase_pair@ST"]

    def arms_of(ref):
        def f(r):
            out = {}
            for a, v in r["arms"].items():
                if "vs" in v and ref in v["vs"]:
                    e = v["vs"][ref]["exact"]
                    out[a] = dict(u=e["u"], p=e["p"], d=e["d"], H1=e["H1"], obs=v["vs"][ref]["obs"],
                                  wall=v["vs"][ref]["exact"]["wall"]["p"]["all"])
                else:
                    out[a] = {"failure": v.get("failure", "missing")}
            return out
        return f
    D["gm"] = {}
    same_side = {}
    for ref in ("coth", "ST"):
        af = arms_of(ref)
        for a in arms:
            for b in ("SH", "family_pair"):
                if a != b:
                    D["gm"][f"{a}|{b}|{ref}"] = cmp(cases, a, b, af)
    for a in arms:
        for b in ("SH", "family_pair"):
            if a == b:
                continue
            x, y = D["gm"][f"{a}|{b}|coth"], D["gm"][f"{a}|{b}|ST"]
            same_side[f"{a}|{b}"] = all((x[q] - 1) * (y[q] - 1) > 0 for q in ("u", "p"))
    D["same_side_both_references"] = same_side
    reg("PlCavSameSide", "every" if all(same_side.values()) else "not every",
        "cavity: whether every arm ratio to SH and to the family pair (u, p) lies on the same side of one against "
        "both references", "x7/2d")
    AN = {"SH": "SH", "ST": "ST", "metric": "Metric", "coth": "Coth", "family_pair": "Fam", "R1": "Rone", "R2": "Rtwo",
          "R3": "Rthree", "R4": "Rfour", "R1/gm": "RoneGm", "R2/gm": "RtwoGm", "R3/gm": "RthreeGm", "R4/gm": "RfourGm",
          "percase_pair@coth": "Case"}
    for a, nm in AN.items():
        for b, bn in (("SH", "SH"), ("family_pair", "Fam")):
            if a == b:
                continue
            for q, Qn in (("u", "U"), ("p", "P")):
                x, y = D["gm"][f"{a}|{b}|coth"][q], D["gm"][f"{a}|{b}|ST"][q]
                reg(f"PlCav{nm}{bn}{Qn}", fr(x),
                    f"cavity: GM e_{q}({a})/e_{q}({b}) over the {D['gm'][f'{a}|{b}|coth']['n']} cases, coth reference "
                    f"(ST reference: {fr(y)})", "x7/2d")
                reg(f"PlCav{nm}{bn}{Qn}ST", fr(y), f"cavity: the same against the ST reference", "x7/2d")
            c = D["gm"][f"{a}|{b}|coth"]
            reg(f"PlCav{nm}{bn}WinFor", c["strict"][0], f"cavity (coth ref.): joint wins of {a} over {b}", "x7/2d")
            reg(f"PlCav{nm}{bn}WinAgainst", c["strict"][1], f"cavity (coth ref.): joint wins of {b} over {a}", "x7/2d")
    # rules vs family pair: worst case and count of cases worse in p
    for rule in RULES2:
        af = arms_of("coth")
        rp = [af(r)[rule]["p"] / af(r)["family_pair"]["p"] for r in cases]
        ru = [af(r)[rule]["u"] / af(r)["family_pair"]["u"] for r in cases]
        reg(f"PlCav{RN[rule]}FamWorseP", sum(x > 1 for x in rp),
            f"cavity: cases in which {rule} has a larger e_p than the family pair (coth reference)", "x7/2d")
        reg(f"PlCav{RN[rule]}FamWorseU", sum(x > 1 for x in ru),
            f"cavity: cases in which {rule} has a larger e_u than the family pair (coth reference)", "x7/2d")
        reg(f"PlCav{RN[rule]}FamRangeP", frac_range(rp), f"cavity: range of e_p({rule})/e_p(family pair)", "x7/2d")
    rr = [D["gm"][f"{r}|family_pair|coth"]["p"] for r in RULES2]
    reg("PlCavRulesFamPRange", frac_range(rr), "cavity: range over R1-R4 of GM e_p(rule)/e_p(family pair), coth ref.",
        "x7/2d")
    ru_ = [D["gm"][f"{r}|family_pair|coth"]["u"] for r in RULES2]
    reg("PlCavRulesFamURange", frac_range(ru_), "cavity: range over R1-R4 of GM e_u(rule)/e_u(family pair)", "x7/2d")
    # observables: GM over cases of the relative errors (coth reference)
    D["obs"] = {}
    af = arms_of("coth")
    for a in arms:
        vals = {k: [abs(af(r)[a]["obs"][k]) for r in cases if okd(af(r)[a])]
                for k in ("lid_force_rel", "profiles_rel", "wall_p_rel")}
        D["obs"][a] = {k: gm(v) for k, v in vals.items()}
        D["obs"][a]["wall_share_p"] = float(np.median([af(r)[a]["wall"] for r in cases if okd(af(r)[a])]))
    for a, nm in AN.items():
        o = D["obs"][a]
        reg(f"PlCav{nm}Lid", fr(o["lid_force_rel"]), f"cavity: GM over cases of |relative error of the lid force| of {a}",
            "x7/2d")
        reg(f"PlCav{nm}Prof", fr(o["profiles_rel"]), f"cavity: GM of the relative centreline-profile error of {a}",
            "x7/2d")
        reg(f"PlCav{nm}WallP", fr(o["wall_p_rel"]), f"cavity: GM of the relative bottom-wall pressure error of {a}",
            "x7/2d")
        reg(f"PlCav{nm}WallShare", fpc(o["wall_share_p"]),
            f"cavity: median share of the squared pressure error in the two wall layers, {a}", "x7/2d")
    reg("PlCavRulesWallPRange", frac_range([D["obs"][r]["wall_p_rel"] for r in RULES2]),
        "cavity: range over R1-R4 of the GM relative bottom-wall pressure error", "x7/2d")
    # per-case pair multipliers and starts
    pc = [r["arms"]["percase_pair@coth"]["pair"] for r in cases if "pair" in r["arms"]["percase_pair@coth"]]
    reg("PlCavCaseCM", frac_range([p[0] for p in pc], mc.fm), "cavity: range of c_M of the per-case pair (coth ref.)",
        "x7/2d")
    reg("PlCavCaseCCBound", sum(p[1] <= LOWER * (1 + 1e-6) for p in pc),
        "cavity: per-case pairs with c_C on its lower bound", "x7/2d")
    st = starts_of(cases)
    D["starts"] = {a: dict(c) for a, c in st.items()}
    dep = ["SH", "ST", "metric", "coth", "family_pair", *RULES2]
    reg("PlCavDepSolves", sum(v for a in dep for k, v in st[a].items() if k != "failed"),
        "cavity: converged solves of deployable arms", "x7/2d")
    reg("PlCavDepInterp", sum(st[a].get("interpolant", 0) for a in dep),
        "cavity: of these, solves that converged only from the interpolated reference", "x7/2d")
    ic = sorted({(r["nu"], r["n"]) for r in cases for a in dep if r["arms"][a].get("start") == "interpolant"})
    by_nu = defaultdict(list)
    for nu_, n_ in ic:
        by_nu[nu_].append(n_)
    txt = "; ".join(f"$\\nu=1/{round(1 / nu_)}$, " + " and ".join(f"$n={n_}$" for n_ in sorted(ns_))
                    for nu_, ns_ in sorted(by_nu.items(), reverse=True))
    reg("PlCavInterpCases", txt if ic else "none", "cavity: cases with such solves", "x7/2d")
    reg("PlCavFail", sum(not okd(af(r)[a]) for r in cases for a in arms), "cavity: failed arm solves", "x7/2d")
    # three-dimensional cube
    R3, _ = read_jsonl(res / "x7" / "3d" / "reference.jsonl")
    T3, _ = read_jsonl(res / "x7" / "3d" / "test.jsonl")
    c3 = [r for r in T3 if r.get("kind") == "case"]
    est = [r for r in R3 if r.get("kind") == "estimate"]
    skip = [r for r in R3 if r.get("kind") == "skip3d"]
    if c3:
        state = f"computed on {len(c3)} cases"
    elif skip or (est and est[-1].get("admitted") is False):
        e = est[-1] if est else {}
        state = ("not run: one reference solve on $32^3$ cells was estimated to need "
                 f"{e.get('cpu_min_per_solve_estimate', float('nan')):.0f} minutes of CPU time, more than the "
                 "30 minutes allowed by the admission rule fixed before the runs (estimated memory "
                 f"{e.get('maxrss_gb', float('nan')):.1f}\\,GB, limit 12\\,GB)")
    elif R3:
        state = "running"
    else:
        state = "not run"
    D["cube"] = dict(state=state, estimate=est[-1] if est else None, cases=len(c3))
    reg("PlCavCubeState", state, "three-dimensional cavity: state of the records", "x7/3d")
    V["x7"] = D
    return D, cases, arms_of


# ============================================================================================ X3: ceilings
def x3_load(res, which):
    recs, bad = read_jsonl(res / "x3" / f"{which}.jsonl")
    return recs, bad


def entries(r, label):
    return [e for e in r.get("scored", []) if e["label"] == label]


def ratio(sc, case, q, kind="pair"):
    if not okd(sc) and not (isinstance(sc, dict) and q in sc):
        return None
    if kind == "pair":
        return sc[q] / case["pair_scores"][q]
    return sc[q] / case["floors"][q]


def x3_two(reg, V, res, dim="Two"):
    which = "2d" if dim == "Two" else "3d"
    recs, bad = x3_load(res, which)
    D = dict(units=len(recs), truncated=bad, by_item=dict(Counter(r["item"] for r in recs)),
             failed=[dict(key=r["key"], failure=r["failure"][:200]) for r in recs if "failure" in r])
    lab = "2D" if dim == "Two" else "3D"
    reg(f"PlCeil{dim}Units", len(recs), f"ceilings {lab}: units on record", f"x3/{which}")
    reg(f"PlCeil{dim}Failed", len(D["failed"]), f"ceilings {lab}: failed units", f"x3/{which}")
    pairs_ = {json.dumps([r["flow"], r["nu"], r["grid"]]): r for r in recs if r["item"] == "pair" and "failure" not in r}
    reg(f"PlCeil{dim}Pairs", len(pairs_), f"ceilings {lab}: per-case pairs on record", f"x3/{which}")
    # ---- a: per-cell ceilings (both starts on record)
    A = defaultdict(dict)
    for r in recs:
        if r["item"] == "a":
            A[json.dumps([r["flow"], r["nu"], r["grid"]])][r["start"]] = r
    cell = {}
    for k, d in A.items():
        if not {"pair", "SH"} <= set(d):
            continue
        good = [r for r in d.values() if "failure" not in r and okd(entries(r, "end")[0]["scores"])]
        if not good:
            cell[k] = dict(failed=True)
            continue
        best = min(good, key=lambda r: entries(r, "end")[0]["scores"]["F"])
        e = entries(best, "end")[0]
        other = [r for r in good if r is not best]
        cell[k] = dict(rec=best, start=best["start"], case=e["case"], scores=e["scores"],
                       p=ratio(e["scores"], e["case"], "p"), u=ratio(e["scores"], e["case"], "u"),
                       d=ratio(e["scores"], e["case"], "d"), H1=ratio(e["scores"], e["case"], "H1"),
                       pf=ratio(e["scores"], e["case"], "p", "floor"), uf=ratio(e["scores"], e["case"], "u", "floor"),
                       other_p=(ratio(entries(other[0], "end")[0]["scores"], e["case"], "p") if other else None),
                       iters={r["start"]: r["optimisation"]["iterations_opt"] for r in good},
                       msgs={r["start"]: r["optimisation"]["message"] for r in good},
                       at_bound=best["optimisation"]["at_bound"], npz=best.get("npz"),
                       failed_starts=[r["start"] for r in d.values() if "failure" in r])
    D["percell"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("rec", "case", "scores")} for k, v in cell.items()}
    good = {k: v for k, v in cell.items() if not v.get("failed")}
    reg(f"PlCeil{dim}CellN", len(good), f"ceilings {lab}: cases with a per-cell ceiling (both starts on record)",
        f"x3/{which}", [ctext(*json.loads(k)) for k in good])
    planned = (5 * 2 * 4) if dim == "Two" else (4 * 3)
    reg(f"PlCeil{dim}CellPlanned", planned, f"ceilings {lab}: cases planned for the per-cell ceiling", "design")
    for q, Q in (("p", "P"), ("u", "U")):
        v = [c[q] for c in good.values()]
        reg(f"PlCeil{dim}Cell{Q}", num(gm(v), what=f"per-cell ceiling {lab}, {len(v)} cases on record"),
            f"ceilings {lab}: GM e_{q}(per-cell ceiling)/e_{q}(per-case pair) over {len(v)} cases", f"x3/{which}")
        reg(f"PlCeil{dim}Cell{Q}Range", frac_range(v), f"ceilings {lab}: range of that ratio", f"x3/{which}")
    D["percell_by_nu"], D["percell_by_n"] = {}, {}
    for k, c in good.items():
        f, nu, g = json.loads(k)
        D["percell_by_nu"].setdefault(fnu(nu), []).append(c)
        D["percell_by_n"].setdefault(g[0], []).append(c)
    for dct in (D["percell_by_nu"], D["percell_by_n"]):
        for kk in list(dct):
            cs = dct[kk]
            dct[kk] = dict(n=len(cs), p=gm([c["p"] for c in cs]), u=gm([c["u"] for c in cs]),
                           pf=gm([c["pf"] for c in cs]), uf=gm([c["uf"] for c in cs]))
    for nu, e in D["percell_by_nu"].items():
        nm = {"0.05": "NuHi", "0.0125": "NuLo"}.get(nu)
        if nm and dim == "Two":
            reg(f"PlCeilTwoCell{nm}P", fr(e["p"]), f"per-cell/pair e_p at nu={nu} ({e['n']} cases)", "x3/2d")
            reg(f"PlCeilTwoCell{nm}U", fr(e["u"]), f"per-cell/pair e_u at nu={nu} ({e['n']} cases)", "x3/2d")
            reg(f"PlCeilTwoCell{nm}N", e["n"], f"cases at nu={nu}", "x3/2d")
    ns = sorted(D["percell_by_n"])
    if ns and dim == "Two":
        reg("PlCeilTwoCellByN", "; ".join(f"$n={n}$: {fr(D['percell_by_n'][n]['p'])} ({D['percell_by_n'][n]['n']})"
                                          for n in ns),
            "2D: GM e_p(per-cell)/e_p(pair) by mesh (cases)", "x3/2d")
    elif dim == "Two":
        reg("PlCeilTwoCellByN", PEND % "per-cell ceilings by mesh: no case complete yet", "2D by mesh", "x3/2d")
    # local optima: the two starts
    two = [c for c in good.values() if c["other_p"] is not None]
    spread = [abs(math.log(c["other_p"] / c["p"])) for c in two]
    reg(f"PlCeil{dim}StartSpread", num(max(spread) if spread else None, lambda x: fpc(math.expm1(x)),
                                       "both starts of a per-cell ceiling"),
        f"ceilings {lab}: largest relative difference in e_p between the optima from the two starts ({len(two)} cases)",
        f"x3/{which}")
    reg(f"PlCeil{dim}StartPairWins", sum(c["start"] == "pair" for c in good.values()),
        f"ceilings {lab}: per-cell ceilings reached from the pair start (lower F)", f"x3/{which}")
    lim = sum(any("LIMIT" in m for m in c["msgs"].values()) for c in good.values())
    reg(f"PlCeil{dim}AtLimit", lim, f"ceilings {lab}: per-cell ceilings with an optimization stopped at the iteration "
        "limit", f"x3/{which}")
    # wall layers of the per-cell fields (from the stored log multipliers)
    wl = []
    adir = res / "x3" / f"arrays_{which}"
    for k, c in good.items():
        f, nu, g = json.loads(k)
        try:
            z = np.load(adir / c["npz"])["logm"]
        except Exception:                                       # noqa: BLE001
            continue
        idx = np.array(np.unravel_index(np.arange(z.shape[0]), g)).T
        wall = np.any((idx == 0) | (idx == np.array(g) - 1), axis=1)
        lp = math.log(c["case"]["pair"][0])
        nb = []
        for ax in range(len(g)):
            zz = z[:, 0].reshape(g)
            nb.append(np.diff(zz, axis=ax).ravel())
        nb = np.concatenate(nb)
        wl.append(dict(case=ctext(f, nu, g), wall=float(np.exp(z[wall, 0].mean() - lp)),
                       interior=float(np.exp(z[~wall, 0].mean() - lp)) if (~wall).any() else None,
                       rms_jump=float(np.sqrt(np.mean(nb ** 2))), cC_bound=float(np.mean(z[:, 1] <= math.log(LOWER) + 1e-9))))
    D["percell_fields"] = wl
    reg(f"PlCeil{dim}WallCM", num(gm([w["wall"] for w in wl]) if wl else None,
                                  what="per-cell fields: first-layer momentum multiplier"),
        f"ceilings {lab}: GM over cases of exp(mean log c_M in the first cell layer)/c_M(pair) ({len(wl)} cases)",
        f"x3/{which}/arrays")
    reg(f"PlCeil{dim}IntCM", num(gm([w["interior"] for w in wl if w["interior"]]) if wl else None,
                                 what="per-cell fields: interior momentum multiplier"),
        f"ceilings {lab}: the same for the interior cells", f"x3/{which}/arrays")
    reg(f"PlCeil{dim}Jump", num(float(np.median([w["rms_jump"] for w in wl])) if wl else None, lambda x: f"{x:.2f}",
                                "per-cell fields: jumps"),
        f"ceilings {lab}: median over cases of the rms jump of log c_M between face neighbours", f"x3/{which}/arrays")
    reg(f"PlCeil{dim}CCBound", num(float(np.median([w["cC_bound"] for w in wl])) if wl else None, fpc,
                                   "per-cell fields: continuity multiplier on its bound"),
        f"ceilings {lab}: median share of cells with c_C on the lower bound", f"x3/{which}/arrays")
    # ---- b: smoothed ceilings
    B = defaultdict(dict)
    for r in recs:
        if r["item"] == "b":
            B[(json.dumps([r["flow"], r["nu"], r["grid"]]), r["lam"])][r["start"]] = r
    D["smoothed"] = {}
    for (k, lam), d in B.items():
        if not {"pair", "SH"} <= set(d):
            continue
        goodb = [r for r in d.values() if "failure" not in r and okd(entries(r, "end")[0]["scores"])]
        if not goodb:
            continue
        best = min(goodb, key=lambda r: entries(r, "end")[0]["scores"]["F_penalised"])
        e = entries(best, "end")[0]
        z = None
        try:
            zz = np.load(adir / best["npz"])["logm"][:, 0].reshape(json.loads(k)[2])
            z = float(np.sqrt(np.mean(np.concatenate([np.diff(zz, axis=a).ravel() for a in range(zz.ndim)]) ** 2)))
        except Exception:                                       # noqa: BLE001
            pass
        D["smoothed"].setdefault(f"{lam:g}", {})[k] = dict(p=ratio(e["scores"], e["case"], "p"),
                                                           u=ratio(e["scores"], e["case"], "u"), rms_jump=z,
                                                           vs_cell_p=(e["scores"]["p"] / good[k]["scores"]["p"]
                                                                      if k in good else None))
    LN = {"0.001": "Lthree", "0.01": "Ltwo", "0.1": "Lone"}
    for lam, nm in LN.items():
        S = D["smoothed"].get(lam, {})
        reg(f"PlCeil{dim}Smooth{nm}N", len(S), f"smoothed ceilings lambda={lam}: cases", f"x3/{which}")
        reg(f"PlCeil{dim}Smooth{nm}P", num(gm([s['p'] for s in S.values()]) if S else None,
                                            what=f"smoothed ceilings, lambda {lam}"),
            f"smoothed ceilings lambda={lam}: GM e_p/e_p(pair)", f"x3/{which}")
        vc = [s["vs_cell_p"] for s in S.values() if s["vs_cell_p"]]
        reg(f"PlCeil{dim}Smooth{nm}VsCell", num(gm(vc) if vc else None, what=f"smoothed vs per-cell, lambda {lam}"),
            f"smoothed ceilings lambda={lam}: GM e_p(smoothed)/e_p(per-cell ceiling) ({len(vc)} cases)", f"x3/{which}")
        jm = [s["rms_jump"] for s in S.values() if s["rms_jump"] is not None]
        reg(f"PlCeil{dim}Smooth{nm}Jump", num(float(np.median(jm)) if jm else None, lambda x: f"{x:.2f}",
                                               f"jumps of smoothed fields, lambda {lam}"),
            f"smoothed ceilings lambda={lam}: median rms jump of log c_M", f"x3/{which}")
    # ---- c: transfers of the per-cell ceiling to 2n
    D["transfer"] = {}
    for r in recs:
        if r["item"] != "c" or "failure" in r:
            continue
        src = json.loads(r["source"]) if isinstance(r.get("source"), str) else None
        if src is None or src[0] != "a":
            continue
        sk = json.dumps(src[1:4])
        if sk not in good or good[sk]["start"] != src[4]:
            continue
        t = entries(r, "transfer")[0]
        if not okd(t["scores"]):
            D["transfer"][sk] = dict(failed=True)
            continue
        D["transfer"][sk] = dict(p=ratio(t["scores"], t["case"], "p"), u=ratio(t["scores"], t["case"], "u"),
                                 to=t["case"]["grid"], src_p=good[sk]["p"])
    TR = {k: v for k, v in D["transfer"].items() if not v.get("failed")}
    for q, Q in (("p", "P"), ("u", "U")):
        reg(f"PlCeil{dim}Trans{Q}", num(gm([t[q] for t in TR.values()]) if TR else None,
                                        what="transfers of per-cell fields to the next mesh"),
            f"ceilings {lab}: GM e_{q}(per-cell field of mesh n on mesh 2n)/e_{q}(pair of mesh 2n) ({len(TR)} cases)",
            f"x3/{which}")
    reg(f"PlCeil{dim}TransN", len(TR), f"ceilings {lab}: transfers on record", f"x3/{which}")
    reg(f"PlCeil{dim}TransWorse", sum(t["p"] > 1 for t in TR.values()),
        f"ceilings {lab}: transfers with a larger pressure error than the pair of the finer mesh", f"x3/{which}")
    reg(f"PlCeil{dim}TransFail", sum(v.get("failed", False) for v in D["transfer"].values()),
        f"ceilings {lab}: transfers whose solve failed", f"x3/{which}")
    # ---- d: mesh-independent lattice fields (2D)
    D["lattice"] = {}
    if dim == "Two":
        L = defaultdict(dict)
        for r in recs:
            if r["item"] == "d":
                L[json.dumps([r["flow"], r["nu"]])][r["K"]] = r
        for k, d in L.items():
            for K, r in d.items():
                if "failure" in r:
                    continue
                sc = {tuple(e["case"]["grid"])[0]: dict(p=ratio(e["scores"], e["case"], "p"),
                                                         u=ratio(e["scores"], e["case"], "u"))
                      for e in entries(r, "end") if okd(e["scores"])}
                D["lattice"].setdefault(k, {})[K] = dict(objective=r["optimisation"]["objective_end"], scores=sc,
                                                         iterations=r["optimisation"]["iterations"],
                                                         message=r["optimisation"]["message"])
        full = {k: d for k, d in D["lattice"].items() if set(d) >= {3, 5, 9}}
        for K in (3, 5, 9, "best"):
            byn = defaultdict(list)
            for k, d in full.items():
                KK = min(d, key=lambda x: d[x]["objective"]) if K == "best" else K
                for n, s in d[KK]["scores"].items():
                    byn[n].append(s)
            nm = {3: "Kthree", 5: "Kfive", 9: "Knine", "best": "Kbest"}[K]
            for n in (16, 32, 48, 64):
                nn = {16: "Sixteen", 32: "Thirtytwo", 48: "Fortyeight", 64: "Sixtyfour"}[n]
                v = byn.get(n, [])
                reg(f"PlLat{nm}{nn}P", num(gm([s["p"] for s in v]) if v else None, what="lattice fields"),
                    f"lattice K={K}: GM e_p/e_p(pair) on n={n} ({len(v)} cases; in sample only on n=16)", "x3/2d")
                reg(f"PlLat{nm}{nn}U", num(gm([s["u"] for s in v]) if v else None, what="lattice fields"),
                    f"lattice K={K}: GM e_u/e_u(pair) on n={n} ({len(v)} cases)", "x3/2d")
        reg("PlLatN", len(full), "lattice: flow-viscosity combinations with all three K on record", "x3/2d")
        bestK = Counter(min(d, key=lambda x: d[x]["objective"]) for d in full.values())
        reg("PlLatBestK", ", ".join(f"$K={k}$ in {v}" for k, v in sorted(bestK.items())),
            "lattice: K with the lowest training objective, counts", "x3/2d")
        reg("PlLatAtLimit", sum("LIMIT" in x["message"] for d in full.values() for x in d.values()),
            "lattice: optimizations stopped at the iteration limit (of 3 per combination)", "x3/2d")
    # ---- e/f rule classes
    def cls(item, seeds=None):
        G = defaultdict(dict)
        for r in recs:
            if r["item"] == item:
                k = json.dumps([r.get("flow"), r.get("nu"), r.get("grid")])
                G[k][r.get("seed", 0)] = r
        out = {}
        for k, d in G.items():
            if seeds and set(d) != set(seeds):
                continue
            okr = [r for r in d.values() if "failure" not in r]
            if not okr:
                out[k] = dict(failed=True)
                continue
            r = min(okr, key=lambda r: r["optimisation"]["objective_end"])
            ent = {}
            for lab_ in ("train_end", "end"):
                for e in entries(r, lab_):
                    if okd(e["scores"]):
                        ent.setdefault(lab_, []).append(dict(grid=e["case"]["grid"], p=ratio(e["scores"], e["case"], "p"),
                                                             u=ratio(e["scores"], e["case"], "u"),
                                                             pf=ratio(e["scores"], e["case"], "p", "floor"),
                                                             uf=ratio(e["scores"], e["case"], "u", "floor"),
                                                             scores=e["scores"], case=e["case"]))
            out[k] = dict(seed=r.get("seed"), entries=ent, iterations=r["optimisation"]["iterations"],
                          message=r["optimisation"]["message"], dropped=r.get("dropped", []),
                          seeds_iter={s: x["optimisation"]["iterations"] for s, x in d.items() if "failure" not in x})
        return out
    seeds3 = (0, 1, 2)
    C = dict(e1=cls("e1"), f1=cls("f1", seeds3) if dim == "Two" else {}, e2=cls("e2"), f2=cls("f2", seeds3),
             e3=cls("e3"), f3=cls("f3", seeds3))
    D["classes"] = {k: {kk: {a: b for a, b in vv.items() if a != "entries"} | (
        {"entries": {lab_: [{x: y for x, y in e.items() if x not in ("scores", "case")} for e in es]
                     for lab_, es in vv.get("entries", {}).items()}}) for kk, vv in v.items()} for k, v in C.items()}
    CN = {"e1": "AffOne", "f1": "NetOne", "e2": "AffTwo", "f2": "NetTwo", "e3": "AffThree", "f3": "NetThree"}
    for it, nm in CN.items():
        lab_ = "end" if it in ("e2", "f2") else "train_end"
        v = [e for x in C[it].values() if not x.get("failed") for e in x["entries"].get(lab_, [])]
        for q, Q in (("p", "P"), ("u", "U")):
            reg(f"PlCls{dim}{nm}{Q}", num(gm([e[q] for e in v]) if v else None, what=f"rule-class optimization {it}"),
                f"class ceilings {lab} {it}: GM e_{q}/e_{q}(pair) over {len(v)} "
                f"{'held-out meshes (transfer)' if it in ('e2', 'f2') else 'cases in sample'}", f"x3/{which}")
        reg(f"PlCls{dim}{nm}N", len(v), f"class ceilings {lab} {it}: scored cases", f"x3/{which}")
        reg(f"PlCls{dim}{nm}Kept", sum(not x.get("failed") for x in C[it].values()),
            f"class ceilings {lab} {it}: kept optimizations (one per unit; networks: the best seed)", f"x3/{which}")
        reg(f"PlCls{dim}{nm}Lim", sum("LIMIT" in x.get("message", "") for x in C[it].values() if not x.get("failed")),
            f"class ceilings {lab} {it}: optimizations (best seed) stopped at the iteration limit", f"x3/{which}")
    V[f"x3_{which}"] = D
    return D, cell, C, pairs_


# ============================================================================================ perm3d
def perm3d(reg, V, res):
    recs, bad = read_jsonl(res / "x3" / "perm3d.jsonl")
    out = []
    for r in recs:
        if "failure" in r:
            out.append(dict(key=r["key"], failure=r["failure"][:200]))
            continue
        E = {e["label"]: e["scores"] for e in r["scored"]}
        perms = [v for k, v in E.items() if k.startswith("perm_") and okd(v)]
        x = dict(flow=r["flow"], nu=r["nu"], grid=r["grid"], perms=len(perms),
                 failed_perms=sum(k.startswith("perm_") and not okd(v) for k, v in E.items()))
        for q in Q4:
            lp = np.log([p[q] for p in perms])
            x[q] = dict(rank=1 + int(np.sum(lp < math.log(E["learned"][q]))),
                        z=float((math.log(E["learned"][q]) - lp.mean()) / lp.std(ddof=1)),
                        learned_gm=E["learned"][q] / E["gm"][q], learned_val=E["learned"][q] / E["pair_S53"][q],
                        gm_val=E["gm"][q] / E["pair_S53"][q], perm_val=float(np.exp(lp.mean())) / E["pair_S53"][q],
                        learned_perm=E["learned"][q] / float(np.exp(lp.mean())), learned_sh=E["learned"][q] / E["SH"][q],
                        learned_case=E["learned"][q] / E["pair"][q])
        out.append(x)
    ok = [x for x in out if "failure" not in x]
    D = dict(positions=out, n=len(ok), planned=24, truncated=bad)
    reg("PlPermN", len(ok), "earlier 3D rule (perm3d): positions on record (primary and doubled meshes)", "x3/perm3d")
    reg("PlPermPlanned", 24, "positions planned (12 primary, 12 doubled)", "design")
    reg("PlPermCount", ok[0]["perms"] if ok else "--", "permutations per position", "x3/perm3d")
    for grp, sel in (("Prim", lambda x: np.prod(x["grid"]) <= 200), ("Doub", lambda x: np.prod(x["grid"]) > 200),
                     ("All", lambda x: True)):
        S = [x for x in ok if sel(x)]
        reg(f"PlPerm{grp}N", len(S), f"perm3d {grp}: positions", "x3/perm3d")
        for q, Q in (("u", "U"), ("p", "P"), ("d", "D")):
            reg(f"PlPerm{grp}RankOne{Q}", sum(x[q]["rank"] == 1 for x in S),
                f"perm3d {grp}: positions on which the field has a lower e_{q} than all its permutations", "x3/perm3d")
            reg(f"PlPerm{grp}RankLast{Q}", sum(x[q]["rank"] == x["perms"] + 1 for x in S),
                f"perm3d {grp}: positions on which the field has a larger e_{q} than all its permutations", "x3/perm3d")
            reg(f"PlPerm{grp}RankMed{Q}", f"{np.median([x[q]['rank'] for x in S]):g}" if S else "--",
                f"perm3d {grp}: median rank (1 = best of 21) in e_{q}", "x3/perm3d")
            for k, nm in (("learned_gm", "Gm"), ("learned_val", "Val"), ("gm_val", "GmVal"), ("perm_val", "PermVal"),
                          ("learned_perm", "Perm")):
                reg(f"PlPerm{grp}{nm}{Q}", num(gm([x[q][k] for x in S]) if S else None, what="perm3d positions"),
                    f"perm3d {grp}: GM over positions of {k} in e_{q}", "x3/perm3d")
    V["perm3d"] = D
    return D


# ============================================================================================ ladder
X3FLOWS = [["planar", "S", 1.1, 1.75], ["planar", "S", 1.6, 2.25], ["planar", "P", 1.1, 1.75],
           ["planar", "P", 1.6, 2.25], ["layer", 4.0, 1.5]]                 # flows of the ceilings (design)
X3FLOWS3 = [["brick", "S", 1.1, 1.75], ["brick", "S", 1.6, 2.25], ["brick", "P", 1.1, 1.75], ["brick", "P", 1.6, 2.25]]
LADDER_2D = ("SH", "coth", "family_pair", "rule", "percase_pair", "class", "lattice", "percell", "floor")
RUNG_TEX = {"SH": "SH (L0)", "coth": "coth (L1)", "family_pair": "family pair (L2)", "rule": "rule (L3)",
            "percase_pair": "per-case pair (L4)", "class": "class ceiling (L5)", "lattice": "mesh-indep. field (L6)",
            "percell": "per-cell field (L7)", "floor": "floor (L8)"}


def ladder(reg, V, T2, T3, X3two, X3three, cell2, cls2, cell3, cls3, pr2, pr3):
    """Ladder on the cases on which every rung exists; affine class (R3, e1) and network class (R4, f1)."""
    out = {}
    idx2 = {ckey(r["flow"], r["nu"], r["grid"]): r for r in T2}
    idx3 = {ckey(r["flow"], r["nu"], r["grid"]): r for r in T3}
    lat = X3two["lattice"]

    def lattice_score(flow, nu, n):
        d = lat.get(json.dumps([flow, nu]))
        if not d or set(d) < {3, 5, 9}:
            return None
        K = min(d, key=lambda x: d[x]["objective"])
        return d[K]["scores"].get(n), K

    for dim, (T, cell, cls_, rules, prs) in {"Two": (idx2, cell2, cls2, (("aff", "R3", "e1"), ("net", "R4", "f1")), pr2),
                                             "Three": (idx3, cell3, cls3, (("aff", "R3p", "e1"),), pr3)}.items():
        for cname, rule, item in rules:
            rows, missing, allrows = [], Counter(), []
            x3flows = {json.dumps(json.loads(k)[0]) for k in cell} | ({json.dumps(f) for f in X3FLOWS} if dim == "Two"
                                                                      else {json.dumps(f) for f in X3FLOWS3})
            cand = [k for k in T if json.dumps(T[k]["flow"]) in x3flows and
                    (T[k]["grid"][0] in (16, 32) if dim == "Two" else T[k]["grid"] in ([5, 5, 5], [10, 10, 10]))]
            for k in cand:
                r = T[k]
                flow, nu, g = r["flow"], r["nu"], r["grid"]
                ck = json.dumps([flow, nu, g])
                e = {}
                for a in ("SH", "coth", "family_pair", rule):
                    if okd(r["arms"].get(a)):
                        e[a if a != rule else "rule"] = r["arms"][a]
                c = cell.get(ck)
                if c and not c.get("failed"):
                    e["percell"] = c["scores"]
                pc = prs.get(ck)
                if pc is not None:
                    e["percase_pair"] = pc["pair_scores"]
                    e["floor"] = pc["floors"]
                k1 = cls_.get(item, {}).get(json.dumps([flow, nu, g]))
                if k1 and not k1.get("failed") and k1["entries"].get("train_end"):
                    e["class"] = k1["entries"]["train_end"][0]["scores"]
                if dim == "Two":
                    ls = lattice_score(flow, nu, g[0])
                    if ls and ls[0] is not None:
                        # lattice ratios are stored relative to the pair; rebuild the error with the pair of the case
                        pr = pc["pair_scores"] if pc is not None else None
                        if pr is not None:
                            e["lattice"] = {q: ls[0][q] * pr[q] for q in ("u", "p")}
                need = LADDER_2D if dim == "Two" else tuple(x for x in LADDER_2D if x != "lattice")
                miss = [x for x in need if x not in e]
                allrows.append(e)
                for x in miss:
                    missing[x] += 1
                if not miss:
                    rows.append(dict(case=ctext(flow, nu, g), e={x: {q: e[x][q] for q in ("u", "p")} for x in need},
                                     in_sample_lattice=(g[0] == 16)))
            need = LADDER_2D if dim == "Two" else tuple(x for x in LADDER_2D if x != "lattice")
            res_ = dict(cases=[x["case"] for x in rows], n=len(rows), candidates=len(cand), missing=dict(missing),
                        rungs=list(need))
            for q in ("u", "p"):
                g = {x: gm([row["e"][x][q] / row["e"]["SH"][q] for row in rows]) if rows else None for x in need}
                res_[q] = dict(gm_over_SH=g)
                if rows:
                    tot = math.log(g["floor"])
                    sh = {}
                    for a, b in zip(need, need[1:]):
                        sh[b] = math.log(g[b] / g[a]) / tot
                    res_[q]["share"] = sh
            # partial ladder (while records are missing): the rungs present on every candidate case
            avail = [x for x in need if missing.get(x, 0) == 0]
            if not rows and len(avail) > 2 and allrows:
                P_ = dict(rungs=avail, n=len(allrows))
                for q in ("u", "p"):
                    g = {x: gm([e[x][q] / e["SH"][q] for e in allrows]) for x in avail}
                    tot = math.log(g["floor"]) if "floor" in g else float("nan")
                    P_[q] = dict(gm_over_SH=g, share={b: math.log(g[b] / g[a]) / tot for a, b in zip(avail, avail[1:])})
                res_["partial"] = P_
            out[f"{dim}|{cname}"] = res_
            tag = f"PlLad{dim}{'Aff' if cname == 'aff' else 'Net'}"
            if cname == "aff":
                fl = sorted({json.dumps(T[k]["flow"]) for k in cand})
                fam = sorted({json.loads(f)[1] for f in fl if json.loads(f)[0] != "layer"}, reverse=True)
                tup = sorted({tuple(json.loads(f)[2:4]) for f in fl if json.loads(f)[0] != "layer"})
                lay = [json.loads(f) for f in fl if json.loads(f)[0] == "layer"]
                nus_ = sorted({T[k]["nu"] for k in cand}, reverse=True)
                ms = sorted({tuple(T[k]["grid"]) for k in cand})
                txt = (" and ".join(fam) + " at $(m,k)=" + "$ and $".join(f"({m:g},{kk:g})" for m, kk in tup) + "$" +
                       ("".join(f" and L$({x[1]:g}\\nu,{x[2]:g})$" for x in lay)) +
                       (f", $\\nu={'$ and $'.join(f'{v:g}' for v in nus_)}$" if dim == "Two" else ", each with its viscosity,") +
                       f" on $n={'$ and $'.join(str(g[0]) for g in ms)}$" if dim == "Two" else
                       " and ".join(fam) + " at two parameter tuples, each with its viscosity, on $5^3$ and $10^3$ cells")
                reg(f"PlLad{dim}Set", txt, f"ladder {dim}: description of the candidate cases", "x3+x4")
            reg(f"{tag}N", len(rows), f"ladder {dim} ({cname} class): cases on which every rung exists",
                "x3+x4", res_["cases"])
            reg(f"{tag}Cand", len(cand), f"ladder {dim} ({cname}): candidate cases (test cases of the ceiling flows)",
                "x3+x4")
            for q, Q in (("u", "U"), ("p", "P")):
                for x in need[1:]:
                    nm = {"coth": "Coth", "family_pair": "Fam", "rule": "Rule", "percase_pair": "Case",
                          "class": "Class", "lattice": "Lat", "percell": "Cell", "floor": "Floor"}[x]
                    reg(f"{tag}{nm}{Q}", num(res_[q]["gm_over_SH"][x] if rows else None,
                                             what=f"ladder {dim}: {len(rows)} complete cases of {len(cand)}"),
                        f"ladder {dim} ({cname}): GM e_{q}({x})/e_{q}(SH) over the complete cases", "x3+x4")
                    reg(f"{tag}{nm}Share{Q}", num(res_[q]["share"][x] if rows else None, fsh,
                                                  what=f"ladder {dim}: shares"),
                        f"ladder {dim} ({cname}): share of the default-to-floor distance in e_{q} covered by rung {x}",
                        "x3+x4")
    V["ladder"] = out
    return out



# ============================================================================================ robustness and post hoc
def sign_p(k, n):
    """Two-sided exact sign test: k of n below one."""
    if n == 0:
        return float("nan")
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def binom_tail(k, n, p):
    """P(X >= k), X ~ Bin(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def fp(x):
    """p-value: two significant digits, scientific below 1e-3."""
    if x is None or not np.isfinite(x):
        return "--"
    if x < 1e-3:
        return fsci(x)
    return f"{x:.2g}" if x < 0.1 else f"{x:.3g}"


def robust(reg, V, groups):
    """Per-case statistics of the headline ratios to the family pair (F4-F6, F10)."""
    D = {}
    for g in ("i", "ii"):
        S = groups[g]
        G = G2[g]
        for rule in ("R1", "R2", "R3", "R4", "R3_quarter", "R3_half"):
            for q, Q in (("p", "P"), ("u", "U")):
                v = [r["arms"][rule][q] / r["arms"]["family_pair"][q] for r in S]
                below = sum(x < 1 for x in v)
                units = defaultdict(list)
                for r, x in zip(S, v):
                    units[json.dumps([r["flow"], r["nu"]])].append(x)
                ug = [gm(x) for x in units.values()]
                ub = sum(x < 1 for x in ug)
                byn = defaultdict(list)
                for r, x in zip(S, v):
                    byn[r["grid"][0]].append(x)
                E = dict(range=[min(v), max(v)], below=below, n=len(v), p=sign_p(below, len(v)), units=len(ug),
                         units_below=ub, p_units=sign_p(ub, len(ug)),
                         by_n={n: dict(gm=gm(x), n=len(x), below=sum(y < 1 for y in x)) for n, x in sorted(byn.items())})
                D[f"{g}|{rule}|{q}"] = E
                nm = f"PlRob{G}{RN[rule]}{Q}"
                reg(f"{nm}Range", frac_range(v), f"2D group {g}: range over cases of e_{q}({rule})/e_{q}(family pair)",
                    "x4/2d")
                reg(f"{nm}Below", below, f"2D group {g}: cases with e_{q}({rule}) < e_{q}(family pair) (of {len(v)})",
                    "x4/2d")
                reg(f"{nm}Above", len(v) - below, f"2D group {g}: cases with e_{q}({rule}) > e_{q}(family pair)", "x4/2d")
                reg(f"{nm}SignP", fp(E["p"]), f"2D group {g}: two-sided exact sign-test p of {rule}/family pair, e_{q}, "
                    "over cases", "x4/2d")
                reg(f"{nm}Units", len(ug), f"2D group {g}: flow-viscosity units", "x4/2d")
                reg(f"{nm}UnitsBelow", ub, f"2D group {g}: units whose GM over the meshes of e_{q}({rule})/e_{q}(family "
                    "pair) is below one", "x4/2d")
                reg(f"{nm}UnitsP", fp(E["p_units"]), f"2D group {g}: sign-test p over the units", "x4/2d")
                for n, e in E["by_n"].items():
                    nn = {16: "Sixteen", 32: "Thirtytwo", 48: "Fortyeight"}[n]
                    reg(f"{nm}N{nn}", fr(e["gm"]), f"2D group {g}: GM e_{q}({rule})/e_{q}(family pair) on n={n} "
                        f"({e['n']} cases)", "x4/2d")
    # the same against coth (pre-specified second comparator), R3 and R4, by mesh
    for g in ("i", "ii"):
        S = groups[g]
        for rule in ("R3", "R4"):
            for q, Q in (("p", "P"), ("u", "U")):
                v = [r["arms"][rule][q] / r["arms"]["coth"][q] for r in S]
                below = sum(x < 1 for x in v)
                byn = defaultdict(list)
                for r, x in zip(S, v):
                    byn[r["grid"][0]].append(x)
                E = dict(range=[min(v), max(v)], below=below, n=len(v), p=sign_p(below, len(v)),
                         by_n={n: dict(gm=gm(x), n=len(x), below=sum(y < 1 for y in x)) for n, x in sorted(byn.items())})
                D[f"{g}|{rule}|{q}|coth"] = E
                nm = f"PlRobCoth{G2[g]}{RN[rule]}{Q}"
                reg(f"{nm}Below", below, f"group {g}: cases with e_{q}({rule}) < e_{q}(coth) (of {len(v)})", "x4/2d")
                reg(f"{nm}SignP", fp(E["p"]), f"group {g}: sign-test p of {rule}/coth, e_{q}", "x4/2d")
                for n, e in E["by_n"].items():
                    nn = {16: "Sixteen", 32: "Thirtytwo", 48: "Fortyeight"}[n]
                    reg(f"{nm}N{nn}", fr(e["gm"]), f"group {g}: GM e_{q}({rule})/e_{q}(coth) on n={n} ({e['n']} cases)",
                        "x4/2d")
                    reg(f"{nm}N{nn}Below", e["below"], f"group {g}: cases on n={n} with e_{q}({rule}) < e_{q}(coth) "
                        f"(of {e['n']})", "x4/2d")
                    reg(f"{nm}N{nn}Of", e["n"], f"group {g}: cases on n={n}", "x4/2d")
    for g in ("i", "ii"):
        for rule in ("R3", "R4"):
            for q, Q in (("p", "P"),):
                for n in (16, 32, 48):
                    v = [r["arms"][rule][q] / r["arms"]["family_pair"][q] for r in groups[g] if r["grid"][0] == n]
                    nn = {16: "Sixteen", 32: "Thirtytwo", 48: "Fortyeight"}[n]
                    reg(f"PlRob{G2[g]}{RN[rule]}{Q}N{nn}Below", sum(x < 1 for x in v),
                        f"group {g}: cases on n={n} with e_{q}({rule}) < e_{q}(family pair) (of {len(v)})", "x4/2d")
                    reg(f"PlRob{G2[g]}{RN[rule]}{Q}N{nn}Of", len(v), f"group {g}: cases on n={n}", "x4/2d")
    reg("PlRobGroupsN", len(groups["i"]) + len(groups["ii"]), "square-cell test cases (groups i and ii)", "x4/2d")
    # velocity of R3 and R4 over groups i and ii together, per case
    for rule in ("R3", "R4"):
        v = [r["arms"][rule]["u"] / r["arms"]["family_pair"]["u"] for r in groups["i"] + groups["ii"]]
        reg(f"PlRobSq{RN[rule]}URange", frac_range(v), f"groups i+ii: range over cases of e_u({rule})/e_u(family pair)",
            "x4/2d")
    # R4 on group ii without the cases whose solves needed the interpolant (F12)
    for rule in ("R3", "R4"):
        S = [r for r in groups["ii"] if all(r["arms"][a].get("start") != "interpolant" for a in (rule, "family_pair"))]
        reg(f"PlRobGii{RN[rule]}NoInterpP", fr(gm([r["arms"][rule]["p"] / r["arms"]["family_pair"]["p"] for r in S])),
            f"group ii: GM e_p({rule})/e_p(family pair) without cases where either solve needed the interpolant "
            f"({len(S)} cases)", "x4/2d")
        reg(f"PlRobGii{RN[rule]}NoInterpN", len(S), "cases of that mean", "x4/2d")
    # FC-05: cases in which R4, the family pair or SH converged only from the interpolant, and ratios on the rest
    for g in ("i", "ii"):
        S = groups[g]
        bad = [r for r in S if any(r["arms"][a].get("start") == "interpolant" for a in ("R4", "family_pair", "SH"))]
        rest = [r for r in S if r not in bad]
        G = G2[g]
        reg(f"PlSt{G}InterpN", len(bad), f"group {g}: cases in which R4, the family pair or SH converged only from the "
            f"interpolant (of {len(S)})", "x4/2d", [ctext(r["flow"], r["nu"], r["grid"]) for r in bad])
        nus_ = sorted({r["nu"] for r in bad}, reverse=True)
        reg(f"PlSt{G}InterpNu", ", ".join(f"{x:g}" for x in nus_) if nus_ else "--", f"group {g}: their viscosities",
            "x4/2d")
        reg(f"PlSt{G}RestN", len(rest), f"group {g}: remaining cases", "x4/2d")
        for rule in ("R3", "R4"):
            for q, Q in (("p", "P"), ("u", "U")):
                reg(f"PlSt{G}{RN[rule]}Rest{Q}", fr(gm([r["arms"][rule][q] / r["arms"]["family_pair"][q] for r in rest]))
                    if rest else "--", f"group {g}: GM e_{q}({rule})/e_{q}(family pair) on the remaining cases", "x4/2d")
    # placement statistics: only c_M is placed (share of cells with c_C on the lower bound), within-case spread of c_M
    for rule in ("R3", "R4"):
        S = groups["i"] + groups["ii"]
        lowc = [1.0 if r["arms"][rule]["max"][1] <= LOWER * (1 + 1e-6) else r["arms"][rule]["at_bound"][1] for r in S]
        reg(f"PlSq{RN[rule]}CCBound", fpc(min(lowc)), f"groups i+ii: smallest share over the cases of cells with c_C of "
            f"{rule} on a bound", "x4/2d")
        reg(f"PlSq{RN[rule]}CCMax", mc.fm(max(r["arms"][rule]["max"][1] for r in S)),
            f"groups i+ii: largest c_C of {rule} in any cell", "x4/2d")
        spread = [r["arms"][rule]["max"][0] / r["arms"][rule]["min"][0] for r in S]
        reg(f"PlSq{RN[rule]}CMSpread", f"{np.median(spread):.1f}", f"groups i+ii: median over cases of max/min c_M of "
            f"{rule} within a case", "x4/2d")
        reg(f"PlSq{RN[rule]}CMLogStd", f"{np.median([r['arms'][rule]['log_std'][0] for r in S]):.2f}",
            f"groups i+ii: median within-case standard deviation of log c_M of {rule}", "x4/2d")
        rg = [r["arms"][f"{rule}/gm"]["p"] for r in S]
        k = sum(r["arms"][rule]["p"] < r["arms"][f"{rule}/gm"]["p"] for r in S)
        reg(f"PlSq{RN[rule]}BelowGm", k, f"groups i+ii: cases with e_p({rule}) below its replacement (of {len(S)})",
            "x4/2d")
        reg(f"PlSq{RN[rule]}BeatsPerms", sum(r["arms"][rule]["p"] < r["arms"][f"{rule}/perm{j}"]["p"]
                                            for r in S for j in range(5)),
            f"groups i+ii: rule-permutation pairs (of {5 * len(S)}) in which {rule} has the lower e_p", "x4/2d")
    reg("PlSqPermPairs", 5 * (len(groups["i"]) + len(groups["ii"])), "groups i+ii: rule-permutation pairs", "x4/2d")
    V["robust"] = {k: dict(v, by_n={str(a): b for a, b in v["by_n"].items()}) for k, v in D.items()}
    return D


def separation(reg, V, res, T2):
    """What separates test from training (F8, F9): share of test cells whose inputs lie in the training range."""
    tr = [json.loads(l) for l in open(res / "x4" / "2d" / "teachers.jsonl") if l.strip()]
    Xs = []
    for r in tr:
        if r.get("kind") == "train":
            Xs.append(np.load(res / "x4" / "2d" / "teachers" / f"train_{r['index']}.npz")["X"])
    Xa = np.vstack(Xs)
    lo, hi = Xa.min(0), Xa.max(0)
    sh = defaultdict(list)
    for r in T2:
        X = np.load(res / "x4" / "2d" / "test" / f"{r['tag']}.npz")["X"]
        inside = np.all((X >= lo - 1e-12) & (X <= hi + 1e-12), axis=1)
        sh[(r["group"], r["grid"][0] if r["group"] != "iii" else "str")].append(float(inside.mean()))
    out = {f"{g}|{n}": dict(min=min(v), max=max(v), n=len(v)) for (g, n), v in sh.items()}
    for (g, n), v in sh.items():
        nn = {16: "Sixteen", 32: "Thirtytwo", 48: "Fortyeight", "str": "Str"}[n]
        reg(f"PlSepG{g}{nn}", frac_range(v, fpc), f"group {g}, n={n}: range over cases of the share of cells whose 22 "
            "inputs all lie inside the range of the training cells", "x4/2d teachers+test")
    tm = sorted({tuple(r["grid"]) for r in tr if r.get("kind") == "train"})
    reg("PlSepTrainMeshes", ", ".join(str(g[0]) for g in tm), "training meshes of the 2D rules", "x4/2d")
    t3 = [json.loads(l) for l in open(res / "x4" / "3d" / "teachers.jsonl") if l.strip()]
    fams = sorted({r["flow"][1] for r in t3 if r.get("kind") == "train"})
    reg("PlSepThreeFamilies", " and ".join(fams), "families of the 3D training cases", "x4/3d")
    # leakage: no test case shares (flow, nu, mesh) with a training or validation case
    keys = {json.dumps([r["flow"], r["nu"], r["grid"]]) for r in tr}
    leak = [r for r in T2 if json.dumps([r["flow"], r["nu"], r["grid"]]) in keys]
    reg("PlSepLeak", len(leak), "2D test cases that share flow, viscosity and mesh with a training or validation case",
        "x4/2d")
    V["separation"] = dict(shares=out, leak=len(leak), train_meshes=tm, families3d=fams)


def posthoc(reg, V, res, groups):
    """Post hoc frozen-input control (PROTOCOL.md, post hoc controls, third item)."""
    P, bad = read_jsonl(res / "x4" / "2d" / "posthoc_frozen_input.jsonl")
    D = dict(records=len(P), truncated=bad)
    reg("PlPhRecords", len(P), "post hoc frozen-input control: test cases on record", "x4/2d/posthoc")
    idx = {r["key"]: r for r in groups["all"]}
    sq = [r for r in P if r["group"] in ("i", "ii")]
    ch = max((v for r in sq for v in r["field_change"].values()), default=float("nan"))
    reg("PlPhSquareChange", fsci(ch) if np.isfinite(ch) else "--", "largest change of the log multipliers of any rule "
        f"on the {len(sq)} square-cell cases when the degenerate input is held at its training mean", "x4/2d/posthoc")
    reg("PlPhSquareN", len(sq), "square-cell cases of the post hoc control", "x4/2d/posthoc")
    fr_ = sorted({i for r in P for v in r["frozen"].values() for i in v})
    reg("PlPhFrozenIdx", ", ".join(str(i + 1) for i in fr_), "inputs held at the training mean (1-based index of the 22)",
        "x4/2d/posthoc")
    st = [r for r in P if r["group"] == "iii" and r.get("arms")]
    reg("PlPhStrN", len(st), "stretched cases of the post hoc control with solves", "x4/2d/posthoc")
    D["rules"] = {}
    for rule in ("R1", "R2", "R3", "R3_half", "R3_quarter", "R4"):
        E = {}
        for q in ("u", "p", "d"):
            fz = [r["arms"][rule][q] / idx[r["key"]]["arms"]["family_pair"][q] for r in st if okd(r["arms"].get(rule))]
            cf = [idx[r["key"]]["arms"][rule][q] / idx[r["key"]]["arms"]["family_pair"][q] for r in st]
            vg = [r["arms"][rule][q] / r["arms"][f"{rule}/gm"][q] for r in st]
            vp = [r["arms"][rule][q] / r["arms"][f"{rule}/perm{j}"][q] for r in st for j in range(5)
                  if okd(r["arms"].get(f"{rule}/perm{j}"))]
            E[q] = dict(frozen=gm(fz), conf=gm(cf), vs_gm=gm(vg), vs_perm=gm(vp), below=sum(x < 1 for x in fz),
                        range=[min(fz), max(fz)] if fz else None, gm_below=sum(x < 1 for x in vg))
        D["rules"][rule] = E
        merged = [dict(arms={"x": r["arms"][rule], "family_pair": idx[r["key"]]["arms"]["family_pair"],
                             "coth": idx[r["key"]]["arms"]["coth"]}) for r in st]
        E["cmp"] = {"family_pair": cmp(merged, "x", "family_pair"), "coth": cmp(merged, "x", "coth")}
        reg(f"PlPh{RN[rule]}GmBelowP", E["p"]["gm_below"], f"post hoc: stretched cases with e_p({rule}, frozen) below "
            "its replacement", "x4/2d/posthoc")
        for q, Q in (("u", "U"), ("p", "P")):
            reg(f"PlPh{RN[rule]}Fam{Q}", fr(E[q]["frozen"]), f"post hoc, stretched cells: GM e_{q}({rule}, input frozen)"
                f"/e_{q}(family pair) ({len(st)} cases)", "x4/2d/posthoc")
            reg(f"PlPh{RN[rule]}Conf{Q}", fr(E[q]["conf"]), f"stretched cells: GM e_{q}({rule}, confirmatory)/e_{q}"
                "(family pair)", "x4/2d")
            reg(f"PlPh{RN[rule]}Gm{Q}", fr(E[q]["vs_gm"]), f"post hoc: GM e_{q}({rule}, frozen)/e_{q}(its replacement)",
                "x4/2d/posthoc")
            reg(f"PlPh{RN[rule]}Perm{Q}", fr(E[q]["vs_perm"]), f"post hoc: GM e_{q}({rule}, frozen)/e_{q}(its "
                "permutations), 5 per case", "x4/2d/posthoc")
            reg(f"PlPh{RN[rule]}Below{Q}", E[q]["below"], f"post hoc: stretched cases with e_{q}({rule}, frozen) below "
                "the family pair", "x4/2d/posthoc")
            reg(f"PlPh{RN[rule]}Range{Q}", frac_range(E[q]["range"] or []), f"post hoc: range of e_{q}({rule}, frozen)"
                "/e_{q}(family pair)", "x4/2d/posthoc")
    for a, nm in (("percase_pair", "Case"), ("coth", "Coth")):
        for q, Q in (("u", "U"), ("p", "P")):
            v = [idx[r["key"]]["arms"][a][q] / idx[r["key"]]["arms"]["family_pair"][q] for r in st]
            reg(f"PlPh{nm}Range{Q}", frac_range(v), f"stretched cells: range of e_{q}({a})/e_{q}(family pair)", "x4/2d")
    # confirmatory field statistics on stretched cells: which bound each channel sits on
    bnd = {}
    for rule in ("R3", "R3_half", "R3_quarter", "R4"):
        S = groups["iii"]
        out = []
        for j in (0, 1):
            lo_ = all(r["arms"][rule]["max"][j] <= LOWER * (1 + 1e-6) for r in S)
            hi_ = all(r["arms"][rule]["min"][j] >= UPPER * (1 - 1e-6) for r in S)
            out.append("lower bound $1/128$" if lo_ else "upper bound 4" if hi_ else "inside the box")
        bnd[rule] = out
        reg(f"PlStr{RN[rule]}BoundM", out[0], f"stretched cells, confirmatory {rule}: where c_M sits in every cell of "
            "every case", "x4/2d")
        reg(f"PlStr{RN[rule]}BoundC", out[1], f"stretched cells, confirmatory {rule}: where c_C sits", "x4/2d")
    D["bounds"] = bnd
    # size of the standardized degenerate input on stretched cells, and the weights of the rules on it
    M = res / "x4" / "2d" / "models"
    m3 = dict(np.load(M / "R3.npz"))
    J = fr_[0] if fr_ else 15
    zs = []
    for r in groups["iii"]:
        X = np.load(res / "x4" / "2d" / "test" / f"{r['tag']}.npz")["X"]
        zs.append(np.abs((X[:, J] - m3["mean"][J]) / m3["scale"][J]))
    zs = np.concatenate(zs)
    reg("PlStrInputScale", fsci(float(m3["scale"][J])), "training scale of the degenerate input (the clip)", "models/R3")
    reg("PlStrInputZ", f"{fsci(zs.min())}--{fsci(zs.max())}".replace("$--$", "$--$"),
        "range over the stretched cells of the standardized degenerate input", "x4/2d test npz + models")
    reg("PlStrInputValue", f"{m3['mean'][J]:.3f}", "training value of the degenerate input (equal on every square cell)",
        "models/R3")
    for rule in ("R1", "R2"):
        c = dict(np.load(M / f"{rule}.npz"))["coef"]
        reg(f"PlStr{RN[rule]}Coef", fsci(float(np.abs(c[J]).max()) + 1e-300), f"largest weight of {rule} on the standardized "
            "degenerate input", f"models/{rule}")
    for rule in ("R3", "R3_half", "R3_quarter"):
        th = dict(np.load(M / f"{rule}.npz"))["theta"]
        reg(f"PlStr{RN[rule]}Slope", fsci(float(np.abs(th[J + 1]).max())), f"largest slope of {rule} on the standardized "
            "degenerate input", f"models/{rule}")
    V["posthoc"] = D
    return D


def cavity_counts(reg, V, res):
    T, _ = read_jsonl(res / "x7" / "2d" / "test.jsonl")
    C = [r for r in T if r.get("kind") == "case"]
    ex = lambda r, a, ref, q: r["arms"][a]["vs"][ref]["exact"][q]
    D = {}
    for rule in RULES2:
        worse_both = sum(all(ex(r, rule, ref, q) > ex(r, "family_pair", ref, q) for ref in ("coth", "ST") for q in ("u", "p"))
                         for r in C)
        worse_gm_p = sum(ex(r, rule, "coth", "p") > ex(r, f"{rule}/gm", "coth", "p") for r in C)
        worse_gm_both = sum(all(ex(r, rule, "coth", q) > ex(r, f"{rule}/gm", "coth", q) for q in ("u", "p")) for r in C)
        below_p = sum(ex(r, rule, "coth", "p") < ex(r, "family_pair", "coth", "p") for r in C)
        D[rule] = dict(worse_both=worse_both, worse_gm_p=worse_gm_p, worse_gm_both=worse_gm_both, below_p=below_p,
                       p_sign=sign_p(below_p, len(C)))
        reg(f"PlCav{RN[rule]}WorseBoth", worse_both, f"cavity: cases in which {rule} has larger e_u AND e_p than the family "
            "pair against BOTH references", "x7/2d")
        reg(f"PlCav{RN[rule]}WorseGmP", worse_gm_p, f"cavity: cases with e_p({rule}) above that of its replacement",
            "x7/2d")
        reg(f"PlCav{RN[rule]}SignP", fp(D[rule]["p_sign"]), f"cavity: sign-test p of e_p({rule})/e_p(family pair)", "x7/2d")
    lawsbeat = sum(all(ex(r, lw, ref, q) < ex(r, "SH", ref, q) for ref in ("coth", "ST") for q in ("u", "p"))
                   for r in C for lw in ("ST", "metric", "coth"))
    reg("PlCavLawsBeatSH", lawsbeat, "cavity: (law, case) pairs in which ST, metric or coth beats SH in both errors "
        "against both references", "x7/2d")
    reg("PlCavLawsPairs", 3 * len(C), "cavity: (law, case) pairs", "x7/2d")
    V["cavity_counts"] = D


def perm_stats(reg, V, P):
    ok = [x for x in P["positions"] if "failure" not in x]
    for grp, sel in (("Prim", lambda x: np.prod(x["grid"]) <= 200), ("Doub", lambda x: np.prod(x["grid"]) > 200)):
        S = [x for x in ok if sel(x)]
        for q, Q in (("p", "P"), ("u", "U")):
            k = sum(x[q]["rank"] == 1 for x in S)
            # binomial tail probabilities removed (M1): positions share permutation arrays and flows
            reg(f"PlPerm{grp}MedRank{Q}", f"{np.median([x[q]['rank'] for x in S]):g}" if S else "--",
                f"perm3d {grp}: median rank in e_{q}", "x3/perm3d")



def convergence(reg, V, res):
    """Termination of every optimization of the ceilings, by item (NCP-02): converged or stopped at the limit."""
    D = {}
    for which, dim in (("2d", "Two"), ("3d", "Three")):
        recs, _ = read_jsonl(res / "x3" / f"{which}.jsonl")
        C = defaultdict(lambda: [0, 0, 0])                     # converged, at limit, other
        for r in recs:
            if r["item"] in ("pair", "c", "perm") or "failure" in r:
                continue
            it = r["item"] + (f"/{r['lam']:g}" if r["item"] == "b" else "")
            m = r.get("optimisation", {}).get("message", "")
            C[it][0 if m.startswith("CONVERGENCE") else 1 if "LIMIT" in m else 2] += 1
        D[which] = {k: dict(converged=v[0], limit=v[1], other=v[2]) for k, v in C.items()}
        nm = {"a": "Cell", "b/0.001": "SmoothLthree", "b/0.01": "SmoothLtwo", "b/0.1": "SmoothLone", "d": "Lat",
              "e1": "AffOne", "f1": "NetOne", "e2": "AffTwo", "f2": "NetTwo", "e3": "AffThree", "f3": "NetThree"}
        for k, v in C.items():
            reg(f"PlConv{dim}{nm[k]}Runs", sum(v), f"ceilings {which}: optimizations of item {k} (every start or seed)",
                f"x3/{which}")
            reg(f"PlConv{dim}{nm[k]}Conv", v[0], f"ceilings {which}: of these, converged (L-BFGS-B convergence message)",
                f"x3/{which}")
            reg(f"PlConv{dim}{nm[k]}Limit", v[1], f"ceilings {which}: of these, stopped at the iteration or evaluation "
                "limit", f"x3/{which}")
    V["convergence"] = D


def perm_sets(reg, V, res):
    """Randomization test that the perm3d design supports (M1): positions with equal cell count share their
    permutation arrays; per set, sum log e over the positions for the field and for each permutation and rank."""
    recs, _ = read_jsonl(res / "x3" / "perm3d.jsonl")
    sets = defaultdict(list)
    for r in recs:
        if "failure" in r:
            continue
        E = {e["label"]: e["scores"] for e in r["scored"]}
        sets[int(np.prod(r["grid"]))].append(E)
    out = {}
    for cells, S in sorted(sets.items()):
        npm = min(sum(k.startswith("perm_") for k in E) for E in S)
        res_ = {}
        for q in ("p", "u"):
            f = sum(math.log(E["learned"][q]) for E in S)
            ps = [sum(math.log(E[f"perm_{j}"][q]) for E in S) for j in range(npm)]
            rank = 1 + sum(x < f for x in ps)
            res_[q] = dict(rank=rank, p=rank / (npm + 1), positions=len(S))
        out[cells] = res_
    V["perm_sets"] = {str(k): v for k, v in out.items()}
    word = {125: "Onetwentyfive", 128: "Onetwentyeight", 1000: "Thousand", 1024: "Thousandtwentyfour"}
    for cells, r in out.items():
        for q, Q in (("p", "P"), ("u", "U")):
            reg(f"PlPermSet{word.get(cells, str(cells))}Rank{Q}", r[q]["rank"], f"perm3d, positions with {cells} cells "
                f"({r[q]['positions']} positions sharing one permutation set): rank of the field among 21 by the sum over "
                f"the positions of log e_{q}", "x3/perm3d")
            reg(f"PlPermSet{word.get(cells, str(cells))}Pval{Q}", f"{r[q]['p']:.3f}", f"that rank divided by 21 (smallest "
                "attainable p of the set)", "x3/perm3d")
    ranks = [r[q]["rank"] for r in out.values() for q in ("p",)]
    reg("PlPermSetsN", len(out), "perm3d: permutation sets (positions of equal cell count)", "x3/perm3d")
    reg("PlPermSetsRankOneP", sum(x == 1 for x in ranks), "perm3d: sets in which the field ranks first in summed log e_p",
        "x3/perm3d")
    reg("PlPermSetsMinP", f"{1 / 21:.3f}", "smallest p of one set (1/21)", "x3/perm3d")


def ladder_extras(reg, V, T2, cell2, C2, pr2, X3two):
    """NCP-03: F of R3/R4 against the per-case pair on the ladder cases; lattice over class optimum by mesh;
    negative shares per ladder. Lead's item: under-resolved coarsest case."""
    LD = V["ladder"]
    F = lambda sc: math.log(sc["u"]) + math.log(sc["p"]) + 0.2 * math.log(sc["d"])
    cases = [c.split(", ") for c in LD["Two|aff"]["cases"]]
    idx = {ctext(r["flow"], r["nu"], r["grid"]): r for r in T2}
    for rule, nm in (("R3", "Rthree"), ("R4", "Rfour")):
        k = n = 0
        for c in LD["Two|aff"]["cases"]:
            r = idx[c]
            pc = pr2.get(json.dumps([r["flow"], r["nu"], r["grid"]]))
            if pc is None:
                continue
            n += 1
            k += F(r["arms"][rule]) < F(pc["pair_scores"])
        reg(f"PlLad{nm}FBelowCase", k, f"ladder cases: F({rule}) < F(per-case pair) (of {n})", "x3+x4")
        reg(f"PlLad{nm}FCaseN", n, "ladder cases with both", "x3+x4")
    # lattice over affine class optimum, pressure, by mesh
    lat = X3two["lattice"]
    for n_, nn in ((16, "Sixteen"), (32, "Thirtytwo")):
        v = []
        for c in LD["Two|aff"]["cases"]:
            r = idx[c]
            if r["grid"][0] != n_:
                continue
            d = lat.get(json.dumps([r["flow"], r["nu"]]))
            K = min(d, key=lambda x: d[x]["objective"])
            e1 = C2["e1"].get(json.dumps([r["flow"], r["nu"], r["grid"]]))
            pc = pr2[json.dumps([r["flow"], r["nu"], r["grid"]])]
            lp = d[K]["scores"][n_]["p"] * pc["pair_scores"]["p"]
            v.append(lp / e1["entries"]["train_end"][0]["scores"]["p"])
        reg(f"PlLadLatClass{nn}P", fr(gm(v)), f"ladder cases on n={n_}: GM e_p(lattice field)/e_p(affine rule optimized on "
            f"the case) ({len(v)} cases; lattice in sample on n=16, a transfer on n=32)", "x3")
    for key, nm in (("Two|aff", "TwoAff"), ("Two|net", "TwoNet"), ("Three|aff", "ThreeAff")):
        E = LD[key]
        for q, Q in (("p", "P"), ("u", "U")):
            neg = sum(v < 0 for v in E[q]["share"].values()) if E["n"] else 0
            reg(f"PlLad{nm}Neg{Q}", neg, f"ladder {key}: negative shares in e_{q}", "x3+x4")


def underresolved(reg, V, res, X3two):
    recs, _ = read_jsonl(res / "x3" / "2d.jsonl")
    bad = []
    for r in recs:
        if r["item"] != "pair" or "failure" in r:
            continue
        nu_ = r["floors"]["norm_u"]
        rel = [r["SH"]["u"] / nu_] + [x["start_scores"]["u"] / nu_ for x in r["calibration"]["runs"] if "start_scores" in x]
        if max(rel) > 0.5:
            bad.append(dict(key=json.dumps([r["flow"], r["nu"], r["grid"]]), rel_SH=r["SH"]["u"] / nu_, rel_max=max(rel)))
    V["underresolved"] = bad
    reg("PlUnderN", len(bad), "ceiling cases whose SH solve or a calibration start has e_u above half the norm of the "
        "exact velocity", "x3/2d", [b["key"] for b in bad])
    if bad:
        f, nu, g = json.loads(bad[0]["key"])
        reg("PlUnderCase", f"{flow_tex(f)}, $\\nu={nu:g}$, $n={g[0]}$", "that case", "x3/2d")
        reg("PlUnderRelSH", f"{bad[0]['rel_SH']:.2f}", "its relative velocity error of SH", "x3/2d")
        reg("PlUnderRelMax", f"{max(b['rel_max'] for b in bad):.2f}", "largest relative velocity error of SH or a "
            "calibration start among them", "x3/2d")
    keys = {b["key"] for b in bad}
    v_all = [c["p"] for k, c in X3two["percell"].items() if not c.get("failed") and json.loads(k)[2][0] == 8]
    v_wo = [c["p"] for k, c in X3two["percell"].items() if not c.get("failed") and json.loads(k)[2][0] == 8
            and k not in keys]
    reg("PlCeilTwoCellEightP", fr(gm(v_all)), f"per-cell/pair e_p on n=8 ({len(v_all)} cases)", "x3/2d")
    reg("PlCeilTwoCellEightPWithout", fr(gm(v_wo)), f"the same without the under-resolved case(s) ({len(v_wo)} cases)",
        "x3/2d")



def ponly(reg, V, res, groups):
    """Post hoc pressure-pair control (PROTOCOL.md, post hoc controls, last item): (a) the uniform pair minimizing the
    mean log e_p over the training cases, (b) the per-case pressure-optimal pair (a ceiling), (c) the family pair
    with c_C = 0. Ratios over the cases of a group on which both arms converged; rules and comparators from the
    confirmatory records."""
    recs, bad = read_jsonl(res / "x4" / "2d" / "posthoc_pressure_pair.jsonl")
    fit = next((r for r in recs if r.get("key") == "pressure_pair"), None)
    P = {r["key"]: r for r in recs if r.get("key") != "pressure_pair"}
    D = dict(records=len(P), truncated=bad)
    if fit:
        reg("PlPonlyPairCM", f"{fit['pair'][0]:.3f}", "pressure pair: c_M (fitted on log e_p of the 216 training cases)",
            "x4/2d/posthoc_pressure_pair")
        reg("PlPonlyPairCC", mc.fm(fit["pair"][1]), "pressure pair: c_C", "x4/2d/posthoc_pressure_pair")
    def arms_of(r):
        a = dict(r["arms"])
        q = P.get(r["key"])
        if q:
            a.update({"ppair": q["arms"].get("pressure_pair"), "pceil": q["arms"].get("percase_pressure_pair"),
                      "fc0": q["arms"].get("family_pair_c0")})
        return a
    G = {}
    for g in ("i", "ii", "iii"):
        S = [r for r in groups[g] if r["key"] in P]
        GN = G2[g]
        E = G[g] = {"n": len(S)}
        for a, b in (("ppair", "family_pair"), ("pceil", "family_pair"), ("fc0", "family_pair"), ("R4", "ppair"),
                     ("R3", "ppair"), ("R4", "pceil"), ("R3", "pceil")):
            E[f"{a}|{b}"] = cmp(S, a, b, arms_of)
            E[f"{a}|{b}"]["below_p"] = sum(1 for r in S if okd(arms_of(r).get(a)) and okd(arms_of(r).get(b))
                                           and arms_of(r)[a]["p"] < arms_of(r)[b]["p"])
        if g != "iii":
            reg(f"PlPonly{GN}N", len(S), f"pressure-pair control: cases of group {g}", "x4/2d/posthoc_pressure_pair")
        for a, b, nm in (("ppair", "family_pair", "PairFam"), ("pceil", "family_pair", "CeilFam"),
                         ("R4", "ppair", "RfourPair"), ("R3", "ppair", "RthreePair"), ("R4", "pceil", "RfourCeil"),
                         ("R3", "pceil", "RthreeCeil")):
            if g == "iii" and a in ("R3", "R4"):
                continue
            c = E[f"{a}|{b}"]
            for q, Q in (("p", "P"), ("u", "U")):
                reg(f"PlPonly{GN}{nm}{Q}", fr(c[q]), f"pressure-pair control, group {g}: GM e_{q}({a})/e_{q}({b}) over "
                    f"{c['n']} cases (ppair: pressure pair; pceil: per-case pressure pair, a ceiling)",
                    "x4/2d/posthoc_pressure_pair + test")
            if nm in ("RfourCeil", "RthreeCeil"):
                reg(f"PlPonly{GN}{nm}Below", c["below_p"], f"group {g}: cases with e_p({a}) below e_p(per-case pressure "
                    f"pair) (of {c['n']})", "x4/2d/posthoc_pressure_pair + test")
    rng = lambda key, q, gs=("i", "ii"): frac_range([G[g][key][q] for g in gs])
    reg("PlPonlyPairFamPRange", rng("ppair|family_pair", "p"), "pressure pair / family pair, pressure, range over groups "
        "(i), (ii)", "x4/2d/posthoc_pressure_pair")
    reg("PlPonlyRfourPairPRange", rng("R4|ppair", "p"), "R4 / pressure pair, pressure, range over groups (i), (ii)",
        "x4/2d/posthoc_pressure_pair + test")
    reg("PlPonlyRfourCeilPRange", rng("R4|pceil", "p"), "R4 / per-case pressure pair, pressure, range over groups (i), "
        "(ii)", "x4/2d/posthoc_pressure_pair + test")
    reg("PlPonlyRthreePairPRange", rng("R3|ppair", "p"), "R3 / pressure pair, pressure, range over groups (i), (ii)",
        "x4/2d/posthoc_pressure_pair + test")
    reg("PlPonlyCzeroPRange", rng("fc0|family_pair", "p", ("i", "ii", "iii")), "family pair with c_C = 0 / family pair, "
        "pressure, range over the three groups", "x4/2d/posthoc_pressure_pair")
    reg("PlPonlyCzeroURange", rng("fc0|family_pair", "u", ("i", "ii", "iii")), "family pair with c_C = 0 / family pair, "
        "velocity, range over the three groups", "x4/2d/posthoc_pressure_pair")
    def interp(arm):
        cnt = Counter(r["group"] for r in P.values() if (r["arms"].get(arm) or {}).get("start") == "interpolant")
        n = sum(cnt.values())
        return f"{n} (group {', '.join(sorted(cnt))})" if n else "0", n
    for arm, nm in (("pressure_pair", "Pair"), ("family_pair_c0", "Czero"), ("percase_pressure_pair", "Ceil")):
        t, n = interp(arm)
        reg(f"PlPonlyInterp{nm}", t, f"pressure-pair control: solves of {arm} that needed the interpolant start, with their "
            "group", "x4/2d/posthoc_pressure_pair")
    fails = sum(1 for r in P.values() for v in r["arms"].values() if not okd(v))
    reg("PlPonlyFail", fails, "pressure-pair control: failed solves", "x4/2d/posthoc_pressure_pair")
    V["ponly"] = {g: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()}) for k, v in E.items()}
                  for g, E in G.items()}
    return G


def tab_ponly(G):
    rows = [("ppair|family_pair", "pressure pair / family pair"),
            ("pceil|family_pair", r"per-case pressure pair$^{\ast}$ / family pair"),
            ("fc0|family_pair", r"family pair with $c_C=0$ / family pair"),
            ("R4|ppair", "R4 / pressure pair"), ("R3|ppair", "R3 / pressure pair"),
            ("R4|pceil", r"R4 / per-case pressure pair$^{\ast}$"), ("R3|pceil", r"R3 / per-case pressure pair$^{\ast}$")]
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l ccc ccc ccc@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{group ({g}), {G[g]['n']} cases}}" for g in ("i", "ii", "iii")) + r"\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
         r"ratio & $r_p$ & $r_u$ & $e_p$ lower & $r_p$ & $r_u$ & $e_p$ lower & $r_p$ & $r_u$ & $e_p$ lower\\", r"\midrule"]
    for key, lab in rows:
        cells = [lab]
        for g in ("i", "ii", "iii"):
            c = G[g][key]
            cells += [fr(c["p"]), fr(c["u"]), f"{c['below_p']}/{c['n']}"]
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


# ============================================================================================ tables
def tab_main(D2, D3, PH=None):
    """Pre-specified endpoints first: ratios to the family pair and to coth (u, p, div, H1), joint wins both directions,
    strict and with 5% margin; per-case pair marked as a ceiling; post hoc rows labelled."""
    def cells(c):
        if c is None or not c.get("n"):
            return ["", "", "", "", "", ""]
        return [fr(c["u"]), fr(c["p"]), fr(c["d"]), fr(c["H1"]), f"{c['strict'][0]}/{c['strict'][1]}",
                f"{c['margin'][0]}/{c['margin'][1]}"]
    L = [r"\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{@{}l l cccccc@{\hspace{1.2em}}cccccc@{}}", r"\toprule",
         r" & & \multicolumn{6}{c}{relative to the family pair} & \multicolumn{6}{c}{relative to coth}\\",
         r"\cmidrule(lr){3-8}\cmidrule(l){9-14}",
         r"group & arm & $r_u$ & $r_p$ & $r_{\mathrm{div}}$ & $r_1$ & strict & 5\% & $r_u$ & $r_p$ & "
         r"$r_{\mathrm{div}}$ & $r_1$ & strict & 5\%\\", r"\midrule"]
    g = D2["groups"]
    lab = {"i": "(i) smooth", "ii": "(ii) wall layer", "iii": "(iii) stretched"}
    for gg in ("i", "ii", "iii"):
        rows = [("coth", "coth"), ("percase_pair", r"per-case pair$^{\ast}$"), ("R1", "R1"), ("R2", "R2"),
                ("R3", "R3"), ("R3/gm", "R3, uniform"), ("R4", "R4"), ("R4/gm", "R4, uniform")]
        first = True
        for a, nm in rows:
            if "/gm" in a:
                rule = a.split("/")[0]
                cf = g[gg]["controls"][rule]["gm_vs_family"]
                cc = g[gg]["controls"][rule]["gm_vs_coth"]
            else:
                cf = g[gg]["cmp"].get(f"{a}|family_pair")
                cc = g[gg]["cmp"].get(f"{a}|coth")
            gl = f"{lab[gg]} ({g[gg]['n']})" if first else ""
            L.append(" & ".join([gl, nm] + cells(cf) + cells(cc)) + r"\\")
            first = False
        if gg == "iii" and PH:
            for rule in ("R3", "R4"):
                E = PH["rules"][rule]["cmp"]
                L.append(" & ".join(["", f"{rule}, input frozen$^{{\\dagger}}$"] + cells(E["family_pair"]) +
                                    cells(E["coth"])) + r"\\")
        L.append(r"\addlinespace")
    g3 = D3["groups"]
    lab3 = {"primary": "3D primary", "doubled": "3D doubled", "centred": "3D centred"}
    for gg in ("primary", "doubled", "centred"):
        first = True
        for a, nm in (("R1p", "R1$'$"), ("R3p", "R3$'$")):
            gl = f"{lab3[gg]} ({g3[gg]['n']})" if first else ""
            L.append(" & ".join([gl, nm] + cells(g3[gg]["cmp"].get(f"{a}|family_pair")) +
                                cells(g3[gg]["cmp"].get(f"{a}|coth"))) + r"\\")
            first = False
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_groups(D2):
    arms = ["SH", "coth", "percase_pair", *RULES2, "R3_half", "R3_quarter", "R4_s1", "R4_s2"]
    lab = dict(NAME, R4_s1="R4, seed 1", R4_s2="R4, seed 2")
    L = [r"{\small\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}l l r cccc cc cc@{}}", r"\toprule",
         r"group & arm & cases & $r_u$ & $r_p$ & $r_1$ & $r_{\mathrm{div}}$ & strict & 5\% & $r_u^{\mathrm{coth}}$ & "
         r"$r_p^{\mathrm{coth}}$\\", r"\midrule\endhead", r"\bottomrule\multicolumn{11}{r}{continued}\\\endfoot",
         r"\bottomrule\endlastfoot"]
    for g in ("i", "ii", "iii", "all"):
        E = D2["groups"][g]
        first = True
        for a in arms:
            c = E["cmp"][f"{a}|family_pair"]
            cc = E["cmp"].get(f"{a}|coth")
            L.append(" & ".join([g if first else "", lab[a], str(c["n"]), fr(c["u"]), fr(c["p"]), fr(c["H1"]),
                                 fr(c["d"]), f"{c['strict'][0]}/{c['strict'][1]}",
                                 f"{c['margin'][0]}/{c['margin'][1]}",
                                 fr(cc["u"]) if cc else "", fr(cc["p"]) if cc else ""]) + r"\\")
            first = False
        L.append(r"\addlinespace")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_controls(D2):
    L = [r"{\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}l l cc c cc c cc cc@{}}", r"\toprule",
         r" & & \multicolumn{3}{c}{rule / replacement} & \multicolumn{3}{c}{rule / permutations} & "
         r"\multicolumn{2}{c}{repl.\ / pair} & \multicolumn{2}{c}{perm.\ / pair}\\",
         r"group & rule & $r_u$ & $r_p$ & wins & $r_u$ & $r_p$ & wins & $r_u$ & $r_p$ & $r_u$ & $r_p$\\",
         r"\midrule\endhead", r"\bottomrule\multicolumn{12}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for g in ("i", "ii", "iii", "all"):
        first = True
        for rule in (*RULES2, "R3_half", "R3_quarter"):
            C = D2["groups"][g]["controls"][rule]
            L.append(" & ".join([g if first else "", NAME[rule], fr(C["vs_gm"]["u"]), fr(C["vs_gm"]["p"]),
                                 f"{C['vs_gm']['strict'][0]}/{C['vs_gm']['strict'][1]}", fr(C["vs_perm"]["u"]),
                                 fr(C["vs_perm"]["p"]), f"{C['vs_perm']['strict'][0]}/{C['vs_perm']['strict'][1]}",
                                 fr(C["gm_vs_family"]["u"]), fr(C["gm_vs_family"]["p"]),
                                 fr(C["perm_vs_family"]["u"]), fr(C["perm_vs_family"]["p"])]) + r"\\")
            first = False
        L.append(r"\addlinespace")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_cases2d(T2):
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.4pt}", r"\begin{longtable}{@{}l l r l cc cc cc cc cc cc@{}}", r"\toprule",
         r" & & & & \multicolumn{2}{c}{SH} & \multicolumn{2}{c}{coth} & \multicolumn{2}{c}{per-case pair} & "
         r"\multicolumn{2}{c}{R3} & \multicolumn{2}{c}{R4} & \multicolumn{2}{c}{R4, uniform}\\",
         r"group & flow & $\nu$ & mesh & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ "
         r"& $r_u$ & $r_p$\\", r"\midrule\endhead", r"\bottomrule\multicolumn{16}{r}{continued}\\\endfoot",
         r"\bottomrule\endlastfoot"]
    for r in sorted(T2, key=lambda r: (r["group"], r["flow"][0] == "layer", r["flow"][1:], -r["nu"], r["grid"])):
        f = r["arms"]["family_pair"]
        cells = [r["group"], flow_tex(r["flow"]), fnu(r["nu"]), grid_tex(r["grid"])]
        for a in ("SH", "coth", "percase_pair", "R3", "R4", "R4/gm"):
            v = r["arms"][a]
            cells += [fr(v["u"] / f["u"]), fr(v["p"] / f["p"])] if okd(v) else ["F", "F"]
        L.append(" & ".join(cells) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_cases2d_r12(T2):
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.4pt}", r"\begin{longtable}{@{}l l r l cc cc cc cc cc cc@{}}", r"\toprule",
         r" & & & & \multicolumn{2}{c}{R1} & \multicolumn{2}{c}{R2} & \multicolumn{2}{c}{R3, half} & "
         r"\multicolumn{2}{c}{R3, quarter} & \multicolumn{2}{c}{R4, seed 1} & \multicolumn{2}{c}{R4, seed 2}\\",
         r"group & flow & $\nu$ & mesh & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ "
         r"& $r_u$ & $r_p$\\", r"\midrule\endhead", r"\bottomrule\multicolumn{16}{r}{continued}\\\endfoot",
         r"\bottomrule\endlastfoot"]
    for r in sorted(T2, key=lambda r: (r["group"], r["flow"][0] == "layer", r["flow"][1:], -r["nu"], r["grid"])):
        f = r["arms"]["family_pair"]
        cells = [r["group"], flow_tex(r["flow"]), fnu(r["nu"]), grid_tex(r["grid"])]
        for a in ("R1", "R2", "R3_half", "R3_quarter", "R4_s1", "R4_s2"):
            v = r["arms"][a]
            cells += [fr(v["u"] / f["u"]), fr(v["p"] / f["p"])] if okd(v) else ["F", "F"]
        L.append(" & ".join(cells) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_learning(D2):
    L = [r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}l r r r l cc cc cc@{}}", r"\toprule",
         r" & flows & cases & iterations & termination & \multicolumn{2}{c}{(i)} & \multicolumn{2}{c}{(ii)} & "
         r"\multicolumn{2}{c}{(iii)}\\", r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}",
         r"rule & & & & & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$\\", r"\midrule"]
    for rule in ("R3_quarter", "R3_half", "R3"):
        e = D2["learning"][rule]
        L.append(" & ".join([NAME[rule], str(e["flows"]), str(e["cases"]), str(e["iterations"]),
                             "converged" if e["message"].startswith("CONV") else "limit"] +
                            [fr(e["by_group"][g][q]) for g in ("i", "ii", "iii") for q in ("u", "p")]) + r"\\")
    L.append(r"\midrule")
    for k, e in D2["seeds"].items():
        L.append(" & ".join([f"R4, seed {k.split('_s')[1]}", "72", "216", str(e["iterations"]),
                             "converged" if e["message"].startswith("CONV") else "limit"] +
                            [fr(e[g][q]) for g in ("i", "ii", "iii") for q in ("u", "p")]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_starts(D2, D3, D7):
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l l r r r r@{}}", r"\toprule",
         r"experiment & arm & solves & zero start & interpolant & continuation\\", r"\midrule"]
    for lab, D, arms in (("rules, 2D", D2, ["SH", "coth", "family_pair", "percase_pair", *RULES2, "R3_half",
                                            "R3_quarter", "R4_s1", "R4_s2"]),
                         ("rules, 3D", D3, ["SH", "ST", "coth", "family_pair", "S53_pair", "percase_pair", "R1p", "R3p"]),
                         ("cavity", D7, ["SH", "ST", "metric", "coth", "family_pair", *RULES2, "percase_pair@coth"])):
        first = True
        for a in arms:
            s = D["starts"].get(a, {})
            cont = sum(v for k, v in s.items() if k.startswith("continuation"))
            tot = sum(v for k, v in s.items() if k != "failed")
            nm = NAME.get(a, a).replace("percase_pair@coth", "per-case pair")
            if a == "percase_pair@coth":
                nm = "per-case pair"
            L.append(" & ".join([lab if first else "", nm, str(tot), str(s.get("given", 0)), str(s.get("interpolant", 0)),
                                 str(cont)]) + r"\\")
            first = False
        ctl = {k: v for k, v in D["starts"].items() if "/" in k}
        if ctl:
            tot = sum(v for s in ctl.values() for k, v in s.items() if k != "failed")
            L.append(" & ".join(["", "controls", str(tot), str(sum(s.get("given", 0) for s in ctl.values())),
                                 str(sum(s.get("interpolant", 0) for s in ctl.values())),
                                 str(sum(v for s in ctl.values() for k, v in s.items() if k.startswith("continuation")))])
                     + r"\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_3d(D3):
    L = [r"{\small\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}l l r cccc cc cc@{}}", r"\toprule",
         r"group & arm & cases & $r_u$ & $r_p$ & $r_1$ & $r_{\mathrm{div}}$ & strict & 5\% & $r_u^{\mathrm{cont}}$ & "
         r"$r_p^{\mathrm{cont}}$\\", r"\midrule\endhead", r"\bottomrule\multicolumn{11}{r}{continued}\\\endfoot",
         r"\bottomrule\endlastfoot"]
    for g in ("primary", "doubled", "centred", "all"):
        E = D3["groups"][g]
        first = True
        for a in ("SH", "ST", "coth", "S53_pair", "percase_pair", "R1p", "R3p"):
            c = E["cmp"][f"{a}|family_pair"]
            if not c["n"]:
                continue
            cv = E["cmp"].get(f"{a}|S53_pair")
            L.append(" & ".join([g if first else "", NAME[a], str(c["n"]), fr(c["u"]), fr(c["p"]), fr(c["H1"]), fr(c["d"]),
                                 f"{c['strict'][0]}/{c['strict'][1]}", f"{c['margin'][0]}/{c['margin'][1]}",
                                 fr(cv["u"]) if cv and cv["n"] else "", fr(cv["p"]) if cv and cv["n"] else ""]) + r"\\")
            first = False
        for rule in ("R1p", "R3p"):
            C = E["controls"][rule]
            L.append(" & ".join(["", NAME[rule] + ", uniform", str(C["gm_vs_family"]["n"]), fr(C["gm_vs_family"]["u"]),
                                 fr(C["gm_vs_family"]["p"]), fr(C["gm_vs_family"]["H1"]), fr(C["gm_vs_family"]["d"]),
                                 f"{C['gm_vs_family']['strict'][0]}/{C['gm_vs_family']['strict'][1]}",
                                 f"{C['gm_vs_family']['margin'][0]}/{C['gm_vs_family']['margin'][1]}", "", ""]) + r"\\")
        L.append(r"\addlinespace")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_cavity_gm(D7):
    arms = [("SH", "SH"), ("ST", "ST"), ("metric", "metric"), ("coth", "coth"), ("percase_pair@coth", "per-case pair"),
            ("R1", "R1"), ("R1/gm", "R1, uniform"), ("R2", "R2"), ("R2/gm", "R2, uniform"), ("R3", "R3"),
            ("R3/gm", "R3, uniform"), ("R4", "R4"), ("R4/gm", "R4, uniform")]
    L = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l cc cc cc c ccc c@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{$r_u$} & \multicolumn{2}{c}{$r_p$} & $r_1$ & $r_{\mathrm{div}}$ & wins & lid force & "
         r"profiles & wall $p$ & wall share\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"arm & coth ref. & ST ref. & coth ref. & ST ref. & & & & \multicolumn{3}{c}{relative error (GM)} & of $e_p^2$\\",
         r"\midrule"]
    for a, lab in [("family_pair", "family pair")] + arms:
        o = D7["obs"][a]
        if a == "family_pair":
            L.append(" & ".join([lab, "1", "1", "1", "1", "1", "1", "", fr(o["lid_force_rel"]), fr(o["profiles_rel"]),
                                 fr(o["wall_p_rel"]), fpc(o["wall_share_p"])]) + r"\\")
            continue
        c, s = D7["gm"][f"{a}|family_pair|coth"], D7["gm"][f"{a}|family_pair|ST"]
        L.append(" & ".join([lab, fr(c["u"]), fr(s["u"]), fr(c["p"]), fr(s["p"]), fr(c["H1"]), fr(c["d"]),
                             f"{c['strict'][0]}/{c['strict'][1]}", fr(o["lid_force_rel"]), fr(o["profiles_rel"]),
                             fr(o["wall_p_rel"]), fpc(o["wall_share_p"])]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_cavity_cases(cases, arms_of):
    af = arms_of("coth")
    arms = ["SH", "ST", "metric", "coth", "percase_pair@coth", "R1", "R2", "R3", "R3/gm", "R4", "R4/gm"]
    lab = {"percase_pair@coth": "case", "R3/gm": "R3u", "R4/gm": "R4u"}
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.2pt}", r"\begin{longtable}{@{}r r l " + "c" * len(arms) + r"@{}}",
         r"\toprule", r"$\nu$ & $n$ & & " + " & ".join(lab.get(a, a) for a in arms) + r"\\", r"\midrule\endhead",
         r"\bottomrule\multicolumn{" + str(len(arms) + 3) + r"}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for r in sorted(cases, key=lambda r: (-r["nu"], r["n"])):
        A = af(r)
        f = A["family_pair"]
        for q, ql in (("u", "$r_u$"), ("p", "$r_p$")):
            L.append(" & ".join([f"1/{round(1 / r['nu'])}" if q == "u" else "", str(r["n"]) if q == "u" else "", ql] +
                                [fr(A[a][q] / f[q]) if okd(A[a]) else "F" for a in arms]) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_cavity_refs(refs_rec, rd):
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}r l r l r r r@{}}", r"\toprule",
         r"$\nu$ & law & Newton its. & final residual & \multicolumn{3}{c}{relative difference of the references}\\",
         r"\cmidrule(l){5-7}", r" & & & & $u$ & $p$ & $H^1$\\", r"\midrule"]
    R = {(r["law"], r["nu"]): r for r in refs_rec if r.get("kind") == "reference"}
    for x in sorted(rd, key=lambda r: -r["nu"]):
        nu = x["nu"]
        for i, lw in enumerate(("coth", "ST")):
            r = R.get((lw, nu), {})
            L.append(" & ".join([f"1/{round(1 / nu)}" if i == 0 else "", lw, str(r.get("iterations", "--")),
                                 fsci(r.get('final_residual', float('nan')))] +
                                ([fsci(x['rel'][q]) for q in ("u", "p", "H1")] if i == 0 else ["", "", ""])) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_percell(cell, X3):
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.6pt}", r"\begin{longtable}{@{}l r r cc cc c r r r l@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{ceiling/pair} & \multicolumn{2}{c}{ceiling/floor} & from & \multicolumn{2}{c}{its.} "
         r"& on bound & \\",
         r"flow & $\nu$ & $n$ & $r_u$ & $r_p$ & $u$ & $p$ & & pair & SH & $c_M$/$c_C$ & other start, $r_p$\\",
         r"\midrule\endhead", r"\bottomrule\multicolumn{12}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for k in sorted(cell, key=lambda k: (json.loads(k)[0][0] == "layer", json.loads(k)[0][1:], -json.loads(k)[1],
                                         json.loads(k)[2])):
        c = cell[k]
        f, nu, g = json.loads(k)
        if c.get("failed"):
            L.append(" & ".join([flow_tex(f), fnu(nu), str(g[0])] + ["F"] * 9) + r"\\")
            continue
        it = c["iters"]
        lim = {s: ("*" if "LIMIT" in m else "") for s, m in c["msgs"].items()}
        L.append(" & ".join([flow_tex(f), fnu(nu), str(g[0]), fr(c["u"]), fr(c["p"]), fr(c["uf"]), fr(c["pf"]),
                             "pair" if c["start"] == "pair" else "SH",
                             f"{it.get('pair', 'F')}{lim.get('pair', '')}", f"{it.get('SH', 'F')}{lim.get('SH', '')}",
                             f"{100 * c['at_bound'][0]:.0f}/{100 * c['at_bound'][1]:.0f}\\%",
                             fr(c["other_p"]) if c["other_p"] else "--"]) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_ceil_summary(X3two, X3three, C2, C3):
    L = [r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}l l r cc cc@{}}", r"\toprule",
         r"item & setting & cases & $r_u$ & $r_p$ & $e_u/\underline e_u$ & $e_p/\underline e_p$\\", r"\midrule"]

    def row(item, setting, v):
        if not v:
            return " & ".join([item, setting, "0", "--", "--", "--", "--"]) + r"\\"
        return " & ".join([item, setting, str(len(v)), fr(gm([x["u"] for x in v])), fr(gm([x["p"] for x in v])),
                           fr(gm([x["uf"] for x in v])) if "uf" in v[0] else "--",
                           fr(gm([x["pf"] for x in v])) if "pf" in v[0] else "--"]) + r"\\"
    for dim, X, C in (("2D", X3two, C2), ("3D", X3three, C3)):
        good = [v for v in X["percell"].values() if not v.get("failed")]
        L.append(row("per-cell field", f"{dim}, in sample", good))
        if dim == "2D":
            for lam in ("0.001", "0.01", "0.1"):
                S = list(X["smoothed"].get(lam, {}).values())
                L.append(row("smoothed field", f"$\\lambda={lam}$", S))
        TR = [t for t in X["transfer"].values() if not t.get("failed")]
        L.append(row("per-cell field", f"{dim}, to mesh $2n$", TR))
        if dim == "2D":
            full = {k: d for k, d in X["lattice"].items() if set(d) >= {3, 5, 9}}
            for n in (16, 32, 48, 64):
                v = []
                for d in full.values():
                    K = min(d, key=lambda x: d[x]["objective"])
                    if n in d[K]["scores"]:
                        v.append(d[K]["scores"][n])
                L.append(row("lattice field", f"$n={n}$" + (", in sample" if n == 16 else ", transfer"), v))
        for it, lab in (("e1", "affine rule, one case"), ("f1", "network, one case"),
                        ("e3", "affine rule, jointly"), ("f3", "network, jointly"),
                        ("e2", "affine rule, to $n=32,48$"), ("f2", "network, to $n=32,48$")):
            if it not in C or (dim == "3D" and it not in ("e1", "e3")):
                continue
            labx = "end" if it in ("e2", "f2") else "train_end"
            v = [e for x in C[it].values() if not x.get("failed") for e in x["entries"].get(labx, [])]
            L.append(row(lab, dim, v))
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_ladder(LD):
    L = [r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}l cc cc cc cc cc cc@{}}", r"\toprule"]
    keys = [("Two|aff", "2D, affine"), ("Two|net", "2D, network"), ("Three|aff", "3D, affine")]
    L.append(" & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{lab} ({LD[k]['n']} cases)}}" for k, lab in keys) + r"\\")
    L.append(r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}")
    L.append(r"rung & $e_u/e_u^{\mathrm{SH}}$ & share & $e_p/e_p^{\mathrm{SH}}$ & share" * 1 + " & " +
             " & ".join([r"$e_u/e_u^{\mathrm{SH}}$ & share & $e_p/e_p^{\mathrm{SH}}$ & share"] * 2) + r"\\")
    L[-1] = L[-1].replace("rung & $e_u/e_u^{\\mathrm{SH}}$ & share & $e_p/e_p^{\\mathrm{SH}}$ & share & ",
                          "rung & $r_u$ & share & $r_p$ & share & ").replace(
        "$e_u/e_u^{\\mathrm{SH}}$ & share & $e_p/e_p^{\\mathrm{SH}}$ & share", "$r_u$ & share & $r_p$ & share")
    L.append(r"\midrule")
    for x in LADDER_2D:
        cells = [RUNG_TEX[x]]
        for k, _ in keys:
            E = LD[k]
            if x not in E["rungs"] or not E["n"]:
                cells += ["--"] * 4
                continue
            for q in ("u", "p"):
                cells.append(fr(E[q]["gm_over_SH"][x]))
                cells.append(fsh(E[q]["share"][x]) if x != "SH" else "")
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_perm3d(P):
    L = [r"{\small\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}l l c ccc ccc cc@{}}", r"\toprule",
         r" & & & \multicolumn{3}{c}{rank among 21} & \multicolumn{3}{c}{$e_p$ ratios} & \multicolumn{2}{c}{$e_u$ ratios}\\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}",
         r"flow & mesh & perms & $u$ & $p$ & div & field/unif. & unif./pair & field/perm. & field/unif. & field/pair\\",
         r"\midrule\endhead", r"\bottomrule\multicolumn{11}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    for x in sorted([x for x in P["positions"] if "failure" not in x],
                    key=lambda x: (x["grid"][0] * x["grid"][1] * x["grid"][2], x["flow"][1:], x["grid"])):
        f = x["flow"]
        L.append(" & ".join([f"{f[1]}$({f[2]:g},{f[3]:g})$", grid_tex(x["grid"]), str(x["perms"]), str(x["u"]["rank"]),
                             str(x["p"]["rank"]), str(x["d"]["rank"]), fr(x["p"]["learned_gm"]), fr(x["p"]["gm_val"]),
                             fr(x["p"]["learned_perm"]), fr(x["u"]["learned_gm"]), fr(x["u"]["learned_val"])]) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_classes(C2, C3):
    L = [r"{\scriptsize\setlength{\tabcolsep}{2.6pt}", r"\begin{longtable}{@{}l l l r l cc r l@{}}", r"\toprule",
         r"item & flow & $\nu$ & mesh & scored on & $r_u$ & $r_p$ & its. & termination\\", r"\midrule\endhead",
         r"\bottomrule\multicolumn{9}{r}{continued}\\\endfoot", r"\bottomrule\endlastfoot"]
    lab = {"e1": "affine, case", "f1": "network, case", "e2": "affine, 3 meshes", "f2": "network, 3 meshes",
           "e3": "affine, joint", "f3": "network, joint"}
    for dim, C in (("2D", C2), ("3D", C3)):
        for it in ("e1", "f1", "e2", "f2", "e3", "f3"):
            for k in sorted(C.get(it, {})):
                x = C[it][k]
                f, nu, g = json.loads(k)
                if x.get("failed"):
                    L.append(" & ".join([f"{dim} {lab[it]}", flow_tex(f) if f else "all", fnu(nu) if nu else "",
                                         grid_tex(g) if g else "", "F", "", "", "", ""]) + r"\\")
                    continue
                labx = "end" if it in ("e2", "f2") else "train_end"
                for e in x["entries"].get(labx, []):
                    seed = f", seed {x['seed']}" if x.get("seed") is not None and it[0] == "f" else ""
                    L.append(" & ".join([f"{dim} {lab[it]}{seed}", flow_tex(e['case']['flow']), fnu(e["case"]["nu"]),
                                         grid_tex(g) if g else "", grid_tex(e["grid"]) + ("" if it in ("e2", "f2") else ""),
                                         fr(e["u"]), fr(e["p"]), str(x["iterations"]),
                                         "limit" if "LIMIT" in x["message"] else "converged"]) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_lattice(X):
    L = [r"{\small\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}l r r cc cc cc cc r@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{$n=16$ (in sample)} & \multicolumn{2}{c}{$n=32$} & \multicolumn{2}{c}{$n=48$} & "
         r"\multicolumn{2}{c}{$n=64$} & \\", r"flow & $\nu$ & $K$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ & "
         r"$r_u$ & $r_p$ & its.\\", r"\midrule\endhead", r"\bottomrule\multicolumn{12}{r}{continued}\\\endfoot",
         r"\bottomrule\endlastfoot"]
    for k in sorted(X["lattice"], key=lambda k: (json.loads(k)[0][0] == "layer", json.loads(k)[0][1:], -json.loads(k)[1])):
        f, nu = json.loads(k)
        d = X["lattice"][k]
        best = min(d, key=lambda x: d[x]["objective"]) if set(d) >= {3, 5, 9} else None
        for i, K in enumerate(sorted(d)):
            s = d[K]["scores"]
            cells = [flow_tex(f) if i == 0 else "", fnu(nu) if i == 0 else "", f"{K}" + ("$^\\ast$" if K == best else "")]
            for n in (16, 32, 48, 64):
                cells += [fr(s[n]["u"]), fr(s[n]["p"])] if n in s else ["--", "--"]
            cells.append(str(d[K]["iterations"]) + ("*" if "LIMIT" in d[K]["message"] else ""))
            L.append(" & ".join(cells) + r"\\")
    L.append(r"\end{longtable}}")
    return "\n".join(L) + "\n"


def tab_failures(X3two, X3three, P):
    L = [r"\begin{tabular}{@{}l r r p{0.55\textwidth}@{}}", r"\toprule", r"set & units & failed & failed units\\",
         r"\midrule"]
    for lab, X in (("ceilings, 2D", X3two), ("ceilings, 3D", X3three)):
        L.append(" & ".join([lab, str(X["units"]), str(len(X["failed"])),
                             "; ".join(f"\\texttt{{{f['key'][:60]}}}" for f in X["failed"]) or "none"]) + r"\\")
    pf = [x for x in P["positions"] if "failure" in x]
    L.append(" & ".join(["permutations, 3D", str(len(P["positions"])), str(len(pf)), "none" if not pf else
                         "; ".join(x["key"][:60] for x in pf)]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L).replace("_", r"\_").replace(r"\texttt{", r"\texttt{") + "\n"


def tab_posthoc(PH):
    L = [r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}l cc cc cc cc c l@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{confirmatory} & \multicolumn{2}{c}{input frozen} & \multicolumn{2}{c}{frozen / uniform} "
         r"& \multicolumn{2}{c}{frozen / perm.} & $e_p$ below & confirmatory field \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"rule & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ & $r_u$ & $r_p$ & pair & $c_M$ / $c_C$\\", r"\midrule"]
    short = {"lower bound $1/128$": "$1/128$", "upper bound 4": "4", "inside the box": "inside"}
    for rule in ("R1", "R2", "R3", "R3_half", "R3_quarter", "R4"):
        E = PH["rules"][rule]
        b = PH["bounds"].get(rule)
        L.append(" & ".join([NAME[rule], fr(E["u"]["conf"]), fr(E["p"]["conf"]), fr(E["u"]["frozen"]),
                             fr(E["p"]["frozen"]), fr(E["u"]["vs_gm"]), fr(E["p"]["vs_gm"]), fr(E["u"]["vs_perm"]),
                             fr(E["p"]["vs_perm"]), str(E["p"]["below"]),
                             (short[b[0]] + " / " + short[b[1]]) if b else "inside / inside"]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_convergence(V):
    C = V["convergence"]
    lab = [("a", "per-cell field (two starts)"), ("b/0.001", r"smoothed, $\lambda=10^{-3}$"),
           ("b/0.01", r"smoothed, $\lambda=10^{-2}$"), ("b/0.1", r"smoothed, $\lambda=10^{-1}$"),
           ("d", "lattice field"), ("e1", "affine rule, one case"), ("f1", "network, one case (three seeds)"),
           ("e2", "affine rule, three meshes"), ("f2", "network, three meshes (three seeds)"),
           ("e3", "affine rule, jointly"), ("f3", "network, jointly (three seeds)")]
    L = [r"\begin{tabular}{@{}l rrr rrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{square cells} & \multicolumn{3}{c}{cubic cells}\\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"optimization & runs & converged & at limit & runs & converged & at limit\\", r"\midrule"]
    for k, t in lab:
        cells = [t]
        for w in ("2d", "3d"):
            e = C[w].get(k)
            cells += ([str(e["converged"] + e["limit"] + e["other"]), str(e["converged"]), str(e["limit"])] if e
                      else ["--", "--", "--"])
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_trend(RB):
    L = [r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}l l l ccc ccc@{}}", r"\toprule",
         r" & & & \multicolumn{3}{c}{relative to the family pair} & \multicolumn{3}{c}{relative to coth}\\",
         r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
         r"group & rule & error & $n=16$ & $n=32$ & $n=48$ & $n=16$ & $n=32$ & $n=48$\\", r"\midrule"]
    for g in ("i", "ii"):
        for rule in ("R3", "R4"):
            for q in ("p", "u"):
                cells = [g, rule, f"$e_{q}$"]
                for key in (f"{g}|{rule}|{q}", f"{g}|{rule}|{q}|coth"):
                    E = RB[key]
                    for n, v in E["by_n"].items():
                        b = v.get("below")
                        cells.append(fr(v["gm"]) + (f" ({b}/{v['n']})" if b is not None else ""))
                L.append(" & ".join(cells) + r"\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_robust(RB):
    L = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l l l c c c c c c c@{}}", r"\toprule",
         r" & & & & \multicolumn{2}{c}{cases} & \multicolumn{2}{c}{flow--$\nu$ units} & & \\",
         r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"group & rule & error & range & below 1 & $p$ & below 1 & $p$ & $n=16$, 32, 48 & \\", r"\midrule"]
    for g in ("i", "ii"):
        for rule in ("R1", "R2", "R3", "R3_half", "R3_quarter", "R4"):
            for q in ("p", "u"):
                E = RB[f"{g}|{rule}|{q}"]
                L.append(" & ".join([g, NAME[rule], f"$e_{q}$", f"{fr(E['range'][0])}--{fr(E['range'][1])}",
                                     f"{E['below']}/{E['n']}", fp(E["p"]), f"{E['units_below']}/{E['units']}",
                                     fp(E["p_units"]), ", ".join(fr(v["gm"]) for v in E["by_n"].values()), ""]) + r"\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


# ======================================================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=H / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "elev_20261213")
    ap.add_argument("--values", type=Path, default=H / "results" / "placement_values.json")
    a = ap.parse_args()
    reg, V = Reg(), {}
    D2, T2, G2s = x4_two(reg, V, a.res)
    D3, T3, G3s = x4_three(reg, V, a.res)
    RB = robust(reg, V, G2s)
    separation(reg, V, a.res, T2)
    PH = posthoc(reg, V, a.res, G2s)
    PO = ponly(reg, V, a.res, G2s)
    cavity_counts(reg, V, a.res)
    D7, cases7, arms_of = x7(reg, V, a.res)
    X2, cell2, C2, pr2 = x3_two(reg, V, a.res, "Two")
    X3, cell3, C3, pr3 = x3_two(reg, V, a.res, "Three")
    for k, v in reg.m.items():                                  # items that the 3D design does not contain
        if k.startswith(("PlCeilThreeSmooth", "PlClsThreeNet", "PlClsThreeAffTwo")) and "pending" in v["value"]:
            v["value"] = "--"
            v["definition"] += " (not in the three-dimensional design)"
    P = perm3d(reg, V, a.res)
    perm_stats(reg, V, P)
    perm_sets(reg, V, a.res)
    convergence(reg, V, a.res)
    underresolved(reg, V, a.res, X2)
    LD = ladder(reg, V, T2, T3, X2, X3, cell2, C2, cell3, C3, pr2, pr3)
    ladder_extras(reg, V, T2, cell2, C2, pr2, X2)
    # deployed rule against the joint class optimum on the same cases (ladder cases = e3/f3 training cases)
    for cname, it, nm in (("aff", "e3", "Aff"), ("net", "f3", "Net")):
        E = LD.get(f"Two|{cname}", {})
        v = [e for x in C2[it].values() if not x.get("failed") for e in x["entries"].get("train_end", [])]
        if E.get("n") and v:
            dep = E["p"]["gm_over_SH"]["rule"] / E["p"]["gm_over_SH"]["percase_pair"]
            jnt = gm([e["p"] for e in v])
            reg(f"PlDep{nm}CaseP", fr(dep), f"ladder cases: GM e_p(deployed {'R3' if cname == 'aff' else 'R4'})/e_p(per-case "
                f"pair) ({E['n']} cases)", "x3+x4")
            reg(f"PlDep{nm}JointShare", fpc(math.log(dep) / math.log(jnt)), "share of the log pressure gain over the "
                f"per-case pair of the joint class optimum ({it}) realized by the deployed rule on the same cases",
                "x3+x4")
            reg(f"PlDep{nm}JointN", len(v), f"cases of the joint optimum {it}", "x3")
    # numbers of the field figure (written by plot_placement_fields.py), if present
    fj = a.res / "placement_fields_values.json"
    if fj.exists():
        FJ = json.load(open(fj))
        V["fields_figure"] = FJ
        reg("PlFieldCase", FJ["case_tex"], "case of the field figure", "placement_fields_values.json")
        reg("PlFieldWhy", FJ["why"], "selection rule of the field figure case", "placement_fields_values.json")
        reg("PlFieldCellCCBound", fpc(FJ["cell_cC_on_bound"]), "field figure: share of cells with c_C of the per-cell "
            "field on its lower bound", "placement_fields_values.json")
        reg("PlFieldRuleWallCM", fr(FJ["rule_cM_wall1"]), "field figure: geometric mean of c_M of R3 in the first cell "
            "layer", "placement_fields_values.json")
        reg("PlFieldRuleIntCM", fr(FJ["rule_cM_int"]), "field figure: geometric mean of c_M of R3 inside",
            "placement_fields_values.json")
        if "rule_cM_ratio" in FJ:
            reg("PlFieldRuleSpread", f"{FJ['rule_cM_ratio']:.1f}", "field figure: max/min of c_M of R3 within the case",
                "placement_fields_values.json")
            reg("PlFieldRuleLogStd", f"{FJ['rule_cM_logstd']:.2f}", "field figure: std of log c_M of R3 within the case",
                "placement_fields_values.json")
        for k, v in FJ["wall_share"].items():
            reg(f"PlFieldWall{k}", fpc(v), f"field figure: share of the squared pressure error in the two wall layers, {k}",
                "placement_fields_values.json")
        for k, v in FJ.get("ratios", {}).items():
            reg(f"PlFieldRatio{k}", fr(v), f"field figure: e_p({k})/e_p(per-case pair)", "placement_fields_values.json")
    else:
        for k in ("Case", "Why", "RuleSpread", "RuleLogStd", "CellCCBound", "RuleWallCM", "RuleIntCM"):
            reg(f"PlField{k}", PEND % "field figure not drawn yet", "field figure", "plot_placement_fields.py")
    # deployed-rung starts (F20), all experiments together
    tot = sum(int(reg.m[k]["value"]) for k in ("PlTwoDepSolves", "PlThreeDepSolves", "PlCavDepSolves"))
    itp = sum(int(reg.m[k]["value"]) for k in ("PlTwoDepInterp", "PlThreeDepInterp", "PlCavDepInterp"))
    reg("PlDepSolves", tot, "converged solves of deployable arms in the rule tests (2D, 3D) and the cavity", "x4+x7")
    reg("PlDepInterp", itp, "of these, solves that converged only from the interpolant of the exact (cavity: "
        "reference) solution", "x4+x7")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "placement_numbers.tex").write_text(reg.tex())
    hdr = "% generated by scripts/make_placement_tex.py; do not edit\n"
    cap = mc.captionize
    (out / "placement_table.tex").write_text(hdr + tab_main(D2, D3, PH))
    fit = lambda t: ("\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
                     + t.rstrip("\n") + "%\n}\n")                # shrink to the text width only if wider
    (out / "placement_s16_posthoc.tex").write_text(hdr + fit(tab_posthoc(PH)))
    (out / "placement_s16_ponly.tex").write_text(hdr + fit(tab_ponly(PO)))
    (out / "placement_s16_robust.tex").write_text(hdr + fit(tab_robust(RB)))
    (out / "placement_s16_trend.tex").write_text(hdr + tab_trend(RB))
    (out / "placement_s15_convergence.tex").write_text(hdr + tab_convergence(V))
    (out / "placement_s16_groups.tex").write_text(hdr + cap(tab_groups(D2), "PlCapGroups", "tab:s16-groups"))
    (out / "placement_s16_controls.tex").write_text(hdr + cap(tab_controls(D2), "PlCapControls", "tab:s16-controls"))
    (out / "placement_s16_cases.tex").write_text(hdr + cap(tab_cases2d(T2), "PlCapCases", "tab:s16-cases"))
    (out / "placement_s16_cases_more.tex").write_text(hdr + cap(tab_cases2d_r12(T2), "PlCapCasesMore",
                                                                "tab:s16-cases-more"))
    (out / "placement_s16_learning.tex").write_text(hdr + tab_learning(D2))
    (out / "placement_s16_starts.tex").write_text(hdr + tab_starts(D2, D3, D7))
    (out / "placement_s16_3d.tex").write_text(hdr + cap(tab_3d(D3), "PlCapThree", "tab:s16-3d"))
    (out / "placement_s16_cavity.tex").write_text(hdr + tab_cavity_gm(D7))
    (out / "placement_s16_cavity_cases.tex").write_text(hdr + cap(tab_cavity_cases(cases7, arms_of), "PlCapCavCases",
                                                                  "tab:s16-cavity-cases"))
    refs_rec, _ = read_jsonl(a.res / "x7" / "2d" / "reference.jsonl")
    (out / "placement_s16_cavity_refs.tex").write_text(hdr + tab_cavity_refs(refs_rec, V["x7"]["refdiff"]))
    (out / "placement_s15_summary.tex").write_text(hdr + tab_ceil_summary(X2, X3, C2, C3))
    (out / "placement_s15_ladder.tex").write_text(hdr + fit(tab_ladder(LD)))
    (out / "placement_s15_percell.tex").write_text(hdr + cap(tab_percell(cell2, X2), "PlCapPercell", "tab:s15-percell"))
    (out / "placement_s15_percell3d.tex").write_text(hdr + cap(tab_percell(cell3, X3), "PlCapPercellThree",
                                                                "tab:s15-percell3d"))
    (out / "placement_s15_lattice.tex").write_text(hdr + cap(tab_lattice(X2), "PlCapLattice", "tab:s15-lattice"))
    (out / "placement_s15_classes.tex").write_text(hdr + cap(tab_classes(C2, C3), "PlCapClasses", "tab:s15-classes"))
    (out / "placement_s15_perm3d.tex").write_text(hdr + cap(tab_perm3d(P), "PlCapPerm", "tab:s15-perm3d"))
    (out / "placement_s15_failures.tex").write_text(hdr + tab_failures(X2, X3, P))
    V["macros"] = reg.m
    a.values.write_text(json.dumps(V, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
    for k, v in reg.m.items():
        print(f"{k:36s} {v['value']}")


if __name__ == "__main__":
    main()
