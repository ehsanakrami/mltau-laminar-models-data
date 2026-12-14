"""Numbers and tables of Section 7 ("Price") and Supplement S21 ("Time to accuracy").

Every number printed in article/price.tex and article/supp/s21_time_to_accuracy.tex comes from this script
(article/prod_price.tex and its table keep the numbers of the production-solver cost study, which S21 restates
through macros written here from the same data files).

Inputs (under --res, default verification/headroom/results)
  timing            x5/x5_2d.jsonl, x5/x5_3d.jsonl (one record per unit), x5/summary.json (cross-check only),
                    x5/load.log (load average of the machine, one line per minute during the timing runs)
  rule tests        x4/2d/test.jsonl, x4/3d/test.jsonl; placement_values.json (Section 6; cross-check of every
                    same-mesh ratio recomputed here, asserted equal)
  protocol          verification/headroom/PROTOCOL.md (number of logical processors, deviation D4)
  production solver --cost DIR (default verification/cost_study/data): price_groups.csv,
                    cost_model_fits.csv, workprecision_pergrid.csv (the cost study of the earlier revision pass)

Outputs
  data/elev_20261213/price_numbers.tex       one \\newcommand per number (letters-only names, prefix Pr), each
                                             preceded by a comment with its definition and source
  data/elev_20261213/price_s21_*.tex          tables of Supplement S21
  verification/headroom/results/price_values.json   every value with its definition

Definitions
  unit              one procedure x one mesh x one repetition of the timing experiment; procedures: a = one solve
                    with a uniform pair from the zero start; b = rule pipeline (SH solve from zero, 22 cell
                    diagnostics, rule evaluation, corrected solve started from the SH solution: "warm"); c = the
                    same with the corrected solve started from zero ("cold"); coth = one solve with the coth law
                    (one repetition, auxiliary). Units enter only if every timed solve converged from its stated
                    start (protocol clarification X5); excluded units are counted.
  time              wall-clock seconds of the timed section (time.perf_counter: problem set-up, solves,
                    diagnostics, rule); median over the five repetitions; spread = min and max over repetitions.
  gamma             least-squares slope of log(median time of a) against log(free unknowns N): over all timed
                    meshes ("all"), between successive meshes ("local"), and over the 2D meshes n = 16, 32, 64
                    that bracket the rule tests ("BE": the exponent used in the break-even ratio; 3D: all meshes).
  kappa(n)          median time of b (warm) or c (cold) over median time of a on mesh n; per-repetition range =
                    min/max of the ratios of the same repetition index (same timing run).
                    For the rule-test mesh n = 48 (not timed) every procedure time is interpolated log-log between
                    the timed meshes n = 32 and 64 (the cost law fitted to the two neighbouring timed meshes).
  same-mesh ratio   rho = paired geometric mean over the cases of a rule-test group on mesh n of e_R/e_B, B = the
                    family pair or coth (definition of make_placement_tex.py; asserted equal to its values file).
  observed order p  of comparator B, group g, quantity q: log(GM e_B(16)/GM e_B(48))/log 3 over the units of g
                    (= mean of the per-unit orders); rule-test ladder n = 16, 32, 48.
  break-even ratio  rho*(n) = kappa(n)^(-p/(gamma_BE d)) (Proposition att-breakeven), warm and cold.
  time to accuracy  per unit (flow, viscosity) of rule-test groups i and ii: work-precision curve of the rule
                    = errors at n = 16, 32, 48 against the pipeline time T_b(n) or T_c(n) of the timing ladder;
                    of the comparator = its error at n_B against T_a(n_B). Equal-error time ratio: time at which
                    the rule curve (log e linear in log T) reaches e_B(n_B), over T_a(n_B); equal-time error ratio:
                    rule error interpolated at T_a(n_B), over e_B(n_B). Only interpolation (contrast skipped when
                    the target lies outside the rule's ladder); rule ladders that are not monotone are skipped and
                    counted. Summaries: geometric mean, min, max, number of contrasts (dependent: up to three per
                    unit). Errors are measured; times are the cost model "one solve = a, pipeline = b or c" of the
                    timing flow, not times of the rule-test cases.
  iteration proxy   per rule-test case solved from zero by SH, the rule and the comparator:
                    (it_SH + it_R)/it_B, the cold pipeline cost in units of one solve if every Newton iteration
                    costs the same; and the iteration-weighted variant of the cold time to accuracy
                    (T_a(n) scaled by the case's iteration counts over the four iterations of the timed solve).
  3D timed rule     the frozen earlier ridge R1' on the timing flow (brick S(1.1, 1.75), nu = 0.06); its errors and
                    times, and those of the uniform pair (a) and coth, are all measured on the timing ladder.

Usage: python3 scripts/make_price_tex.py [--res DIR] [--out DIR] [--values FILE] [--cost DIR]
"""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]                     # work/paper
H = ROOT / "verification" / "headroom"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_calibration_tex as mc                              # noqa: E402  (formatting, registry)

fr = mc.fr
WORD = {6: "Six", 8: "Eight", 12: "Twelve", 16: "Sixteen", 32: "Thirtytwo", 48: "Fortyeight", 64: "Sixtyfour",
        128: "Onetwentyeight", 256: "Twofiftysix"}
GR = {"i": "Gi", "ii": "Gii"}
CMP = {"family_pair": "Fam", "coth": "Coth"}
RULES2 = ("R1", "R2", "R3", "R4")
RN = {"R1": "Rone", "R2": "Rtwo", "R3": "Rthree", "R4": "Rfour", "R1p": "Ronep", "R3p": "Rthreep"}
ST = {"b": "Warm", "c": "Cold"}
Q = {"u": "U", "p": "P"}
MESH2 = (16, 32, 48)


# ======================================================================================================= helpers

def thou(x):
    """Integer with the thousands style of the edition: four digits unseparated, five or more with thin spaces."""
    t = f"{x:,.0f}"
    return t.replace(",", "") if abs(x) < 10000 else t.replace(",", "\\,")


def gm(v):
    v = [x for x in v if x is not None and np.isfinite(x) and x > 0]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def ft(x):
    """Time in seconds, three significant digits."""
    if x is None or not np.isfinite(x):
        return "--"
    return f"{x:#.3g}".rstrip(".") if x < 1000 else f"{x:.0f}"


def fe(x):
    """Error value, three significant digits (trailing zeros kept), powers of ten in LaTeX."""
    t = f"{x:#.3g}".rstrip(".")
    if "e" in t:
        m, e = t.split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return t


def fx(x):
    """Exponent, two decimals."""
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"


def fk(x):
    """Cost ratio kappa, two decimals."""
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"


def fpct(x):
    """Share as a percentage with two significant digits."""
    if x is None or not np.isfinite(x):
        return "--"
    v = 100 * x
    return (f"{v:.2g}" if v < 10 else f"{v:.0f}") + r"\%"


def frng(lo, hi, f=fr):
    a, b = f(lo), f(hi)
    return a if a == b else f"{a}--{b}"


def fint(x):
    return str(int(round(x)))


def fits(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def read_jsonl(p):
    out, bad = [], 0
    for line in open(p):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return out, bad


def ok(a):
    return isinstance(a, dict) and "failure" not in a and "u" in a and "p" in a


def unknowns2d(n):
    """Free unknowns of the 2D Q1/Q1 problem on n x n cells (velocity Dirichlet, pressure mean fixed)."""
    return 2 * (n - 1) ** 2 + (n + 1) ** 2 - 1


class Reg(mc.Reg):
    def tex(self):
        out = ["% generated by scripts/make_price_tex.py; do not edit. One macro per number of Section 7 and S21.",
               "% Each macro is preceded by its definition and its source records."]
        for k, v in self.m.items():
            out.append(f"% {k}: {v['definition']} [{v['source']}]")
            out.append(f"\\newcommand{{\\{k}}}{{{v['value']}}}")
        return "\n".join(out) + "\n"


# ======================================================================================================== timing
def timing(reg, V, res):
    T = {}
    recs = {}
    for s in ("2d", "3d"):
        rs, bad = read_jsonl(res / "x5" / f"x5_{s}.jsonl")
        recs[s] = rs
        fail = [r for r in rs if "failure" in r or "error" in r]
        good = [r for r in rs if r not in fail]
        stated = [r for r in good if all(v.get("start", "given") == "given" for v in r["newton"].values())]
        excl = len(good) - len(stated)
        by = defaultdict(list)
        for r in stated:
            by[(r["proc"], r["n"])].append(r)
        meshes = sorted({r["n"] for r in stated})
        D = dict(units=len(rs), bad_lines=bad, failures=len(fail), excluded=excl, meshes=meshes, med={})
        for (p, n), u in sorted(by.items()):
            tot = [x["times"]["total"] for x in u]
            st = {k: float(np.median([x["times"].get(k, 0.0) for x in u]))
                  for k in ("setup", "solve", "solve_SH", "diagnostics_rule", "solve_corrected", "total")}
            its = {k: sorted({x["newton"][k]["iterations"] for x in u}) for k in u[0]["newton"]}
            D["med"][(p, n)] = dict(reps=len(u), N=u[0]["unknowns"], t=float(np.median(tot)), lo=min(tot),
                                    hi=max(tot), stages=st, its=its,
                                    cont=sum(1 for x in u for v in x["newton"].values() if v.get("continuation")),
                                    rss=float(np.median([x["rss_peak_mb"] for x in u])),
                                    byrep={x["rep"]: x["times"]["total"] for x in u},
                                    scores=next((x.get("scores") for x in u if x["rep"] == 0), None))
        T[s] = D
        tag = "Two" if s == "2d" else "Three"
        src = f"x5/x5_{s}.jsonl"
        reg(f"Pr{tag}Units", len(rs), f"{s}: timed units on record", src)
        reg(f"Pr{tag}Failures", len(fail), f"{s}: units with a failed solve or an exception", src)
        reg(f"Pr{tag}Excluded", excl, f"{s}: units excluded because a timed solve did not converge from its stated "
            "start", src)
        reg(f"Pr{tag}Meshes", ", ".join(map(str, meshes)), f"{s}: timed meshes n", src)
        reg(f"Pr{tag}Reps", fint(statistics.median([v["reps"] for (p, _), v in D["med"].items() if p != "coth"])),
            f"{s}: repetitions per mesh and procedure (median over meshes)", src)
        N = {n: D["med"][("a", n)]["N"] for n in meshes}
        ta = {n: D["med"][("a", n)]["t"] for n in meshes}
        reg(f"Pr{tag}NMin", thou(N[meshes[0]]), f"{s}: free unknowns on the coarsest mesh", src)
        reg(f"Pr{tag}NMax", thou(N[meshes[-1]]), f"{s}: free unknowns on the finest mesh", src)
        reg(f"Pr{tag}TOneMin", ft(ta[meshes[0]]), f"{s}: median time (s) of one solve on the coarsest mesh", src)
        reg(f"Pr{tag}TOneMax", ft(ta[meshes[-1]]), f"{s}: median time (s) of one solve on the finest mesh", src)
        g_all = fits([N[n] for n in meshes], [ta[n] for n in meshes])
        loc = [np.log(ta[b] / ta[a]) / np.log(N[b] / N[a]) for a, b in zip(meshes, meshes[1:])]
        D["gamma_all"], D["gamma_local"] = g_all, loc
        reg(f"Pr{tag}GammaAll", fx(g_all), f"{s}: exponent gamma of one solve, fit over all timed meshes", src)
        reg(f"Pr{tag}GammaLocal", frng(min(loc), max(loc), fx), f"{s}: local exponents between successive meshes",
            src)
        for p in ("b", "c"):
            g = fits([N[n] for n in meshes], [D["med"][(p, n)]["t"] for n in meshes])
            D[f"gamma_{p}"] = g
            reg(f"Pr{tag}Gamma{ST[p]}", fx(g), f"{s}: exponent of the {ST[p].lower()} pipeline time, all meshes", src)
        if s == "2d":
            be = [n for n in meshes if n <= 64]
            D["gamma_be"] = fits([N[n] for n in be], [ta[n] for n in be])
            reg("PrTwoGammaBE", fx(D["gamma_be"]), "2D: gamma fitted on n = 16, 32, 64 (the timed meshes that "
                "bracket the rule tests); used in the break-even ratios", src)
            reg("PrTwoGammaFinest", fx(fits([N[n] for n in meshes[-3:]], [ta[n] for n in meshes[-3:]])),
                "2D: gamma fitted on the three finest meshes", src)
        else:
            D["gamma_be"] = g_all
        # kappa
        K = {}
        for n in meshes:
            K[n] = {}
            for p in ("b", "c"):
                mb, ma = D["med"][(p, n)], D["med"][("a", n)]
                pr = [mb["byrep"][i] / ma["byrep"][i] for i in ma["byrep"] if i in mb["byrep"]]
                K[n][p] = dict(k=mb["t"] / ma["t"], lo=min(pr), hi=max(pr))
            b = D["med"][("b", n)]
            K[n]["share"] = b["stages"]["diagnostics_rule"] / b["t"]
            K[n]["corr_b"] = b["stages"]["solve_corrected"] / b["t"]
        D["kappa"] = K
        for n in meshes:
            for p in ("b", "c"):
                reg(f"Pr{tag}Kappa{ST[p]}{WORD[n]}", fk(K[n][p]["k"]),
                    f"{s}: kappa = median {p} / median a on n={n}", src)
        shares = [K[n]["share"] for n in meshes]
        reg(f"Pr{tag}DiagShareMax", fpct(max(shares)), f"{s}: largest share of diagnostics plus rule evaluation in "
            "the warm pipeline time (over meshes)", src)
        reg(f"Pr{tag}DiagShareMin", fpct(min(shares)), f"{s}: smallest share of diagnostics plus rule evaluation", src)
        # Newton iterations of the timed procedures
        def its(p, k):
            v = sorted({i for n in meshes for i in D["med"][(p, n)]["its"][k]})
            return v
        one = its("a", "solve")
        reg(f"Pr{tag}ItsOne", frng(min(one), max(one), fint), f"{s}: Newton iterations of one solve (a)", src)
        sh = its("b", "solve_SH") + its("c", "solve_SH")
        reg(f"Pr{tag}ItsSH", frng(min(sh), max(sh), fint), f"{s}: Newton iterations of the SH solve of the pipeline",
            src)
        wb = its("b", "solve_corrected")
        reg(f"Pr{tag}ItsWarm", frng(min(wb), max(wb), fint), f"{s}: Newton iterations of the warm corrected solve", src)
        cc = its("c", "solve_corrected")
        reg(f"Pr{tag}ItsCold", frng(min(cc), max(cc), fint), f"{s}: Newton iterations of the cold corrected solve", src)
        reg(f"Pr{tag}Continuation", sum(v["cont"] for v in D["med"].values()),
            f"{s}: timed solves that used the continuation fallback", src)
        rr = [D["med"][(p, n)]["rss"] / D["med"][("a", n)]["rss"] for n in meshes for p in ("b", "c")]
        reg(f"Pr{tag}RssRatio", frng(min(rr), max(rr), fr), f"{s}: peak memory of a pipeline over that of one solve "
            "(median over repetitions), range over meshes and starts", src)
        reg(f"Pr{tag}RssMax", ft(D["med"][("a", meshes[-1])]["rss"] / 1024), f"{s}: peak memory (GiB, 1024^3 bytes) of one solve "
            "on the finest mesh", src)
        D["N"], D["ta"] = N, ta
    # 2D kappa summaries used in the prose: middle meshes 32..128, coarsest, finest
    K, mid = T["2d"]["kappa"], [32, 64, 128]
    for p in ("b", "c"):
        v = [K[n][p]["k"] for n in mid]
        reg(f"PrTwoKappa{ST[p]}Mid", frng(min(v), max(v), fk), f"2D: kappa ({ST[p].lower()}) on n = 32, 64, 128",
            "x5/x5_2d.jsonl")
        lo = min(K[n][p]["lo"] for n in K)
        hi = max(K[n][p]["hi"] for n in K)
        reg(f"PrTwoKappa{ST[p]}RepRange", frng(lo, hi, fk), f"2D: range of the per-repetition ratios "
            f"({ST[p].lower()}) over all meshes", "x5/x5_2d.jsonl")
    K3 = T["3d"]["kappa"]
    for p in ("b", "c"):
        v = [K3[n][p]["k"] for n in K3]
        reg(f"PrThreeKappa{ST[p]}Range", frng(min(v), max(v), fk), f"3D: kappa ({ST[p].lower()}), range over meshes",
            "x5/x5_3d.jsonl")
        lo = min(K3[n][p]["lo"] for n in K3)
        hi = max(K3[n][p]["hi"] for n in K3)
        reg(f"PrThreeKappa{ST[p]}RepRange", frng(lo, hi, fk), f"3D: range of the per-repetition ratios "
            f"({ST[p].lower()}) over all meshes", "x5/x5_3d.jsonl")
    # spread of single-solve times
    for s, tag in (("2d", "Two"), ("3d", "Three")):
        D = T[s]
        sp = [D["med"][(p, n)]["hi"] / D["med"][(p, n)]["lo"] for (p, n) in D["med"] if p != "coth"]
        reg(f"Pr{tag}SpreadMax", fr(max(sp)), f"{s}: largest max/min ratio of the five repetition times of one "
            "procedure on one mesh", f"x5/x5_{s}.jsonl")
        reg(f"Pr{tag}SpreadMed", fr(float(np.median(sp))), f"{s}: median max/min ratio of the repetition times",
            f"x5/x5_{s}.jsonl")
    # cross-check with the summary written by analyze_x5.py
    S = json.load(open(res / "x5" / "summary.json"))
    for s in ("2d", "3d"):
        for key, v in S[s]["medians"].items():
            p, n = key.split("/")
            mine = T[s]["med"][(p, int(n))]["t"]
            assert abs(mine / v["times"]["total"] - 1) < 1e-12, (s, key)
    V["timing"] = {s: dict(units=D["units"], failures=D["failures"], excluded=D["excluded"],
                           gamma_all=D["gamma_all"], gamma_local=D["gamma_local"], gamma_be=D["gamma_be"],
                           kappa={str(n): k for n, k in D["kappa"].items()},
                           medians={f"{p}/{n}": {k: v[k] for k in ("reps", "N", "t", "lo", "hi", "stages", "its",
                                                                   "rss", "cont")}
                                    for (p, n), v in D["med"].items()}) for s, D in T.items()}
    return T


def load_avg(reg, V, res, proto):
    rows = []
    for line in open(res / "x5" / "load.log"):
        f = line.split()
        if len(f) >= 4:
            rows.append((f[0], float(f[1])))
    l1 = [r[1] for r in rows]
    m = re.search(r"on (\d+) logical processors", proto.read_text())
    procs = int(m.group(1))
    reg("PrLoadMin", f"{min(l1):.0f}", "one-minute load average of the machine during the timing runs: minimum",
        "x5/load.log")
    reg("PrLoadMax", f"{max(l1):.0f}", "one-minute load average during the timing runs: maximum", "x5/load.log")
    reg("PrLoadMedian", f"{np.median(l1):.0f}", "one-minute load average during the timing runs: median",
        "x5/load.log")
    reg("PrLoadSamples", len(l1), "minutes logged", "x5/load.log")
    reg("PrLoadProcs", procs, "logical processors of the machine", "PROTOCOL.md, deviation D4")
    reg("PrLoadRange", f"{min(l1):.0f}--{max(l1):.0f}", "range of the one-minute load average during the timing "
        "runs (for the deviation paragraph of the protocol section)", "x5/load.log")
    V["load"] = dict(first=rows[0][0], last=rows[-1][0], samples=len(l1), min=min(l1), max=max(l1),
                     median=float(np.median(l1)), processors=procs)


# ================================================================================================ timing ladder
def ladder(reg, V, T):
    """Errors on the timing ladders (repetition 0) of the uniform pair, coth, SH and the timed rule."""
    out = {}
    for s, tag in (("2d", "Two"), ("3d", "Three")):
        D = T[s]
        L = defaultdict(dict)
        for n in D["meshes"]:
            sa = D["med"][("a", n)]["scores"]["a"]
            sc = D["med"][("coth", n)]["scores"]["coth"]
            sb = D["med"][("b", n)]["scores"]
            scc = D["med"][("c", n)]["scores"]
            L["pair"][n] = dict(t=D["med"][("a", n)]["t"], **sa)
            L["coth"][n] = dict(t=D["med"][("coth", n)]["t"], **sc)
            L["SH"][n] = dict(t=D["med"][("b", n)]["stages"]["setup"] + D["med"][("b", n)]["stages"]["solve_SH"],
                              **sb["SH"])
            L["warm"][n] = dict(t=D["med"][("b", n)]["t"], **sb["rule"])
            L["cold"][n] = dict(t=D["med"][("c", n)]["t"], **scc["rule"])
            for q in "up":                                                # same corrected solution
                dwc = abs(sb["rule"][q] / scc["rule"][q] - 1)
                assert dwc < 1e-5, (s, n, q, dwc)
                L["_dwc"][n] = max(L["_dwc"].get(n, 0.0), dwc)
        dwc = L.pop("_dwc")
        out[s] = L
        src = f"x5/x5_{s}.jsonl"
        reg(f"Pr{tag}WarmColdDiff", "${}\\times10^{{{}}}$".format(*[int(x) for x in f"{max(dwc.values()):.0e}".split("e")]), f"{s}: largest relative "
            "difference between the errors of the warm and the cold corrected solutions", src)
        ms = D["meshes"]
        # pressure of the uniform pair relative to coth
        for n in ms:
            reg(f"Pr{tag}LadPairCothP{WORD[n]}", fr(L["pair"][n]["p"] / L["coth"][n]["p"]),
                f"{s} timing ladder: e_p(uniform pair)/e_p(coth) on n={n}", src)
        r = [L["pair"][n]["p"] / L["coth"][n]["p"] for n in ms]
        reg(f"Pr{tag}LadPairCothPRange", frng(r[0], r[-1]), f"{s} timing ladder: e_p(pair)/e_p(coth), coarsest to "
            "finest mesh", src)
        for m in ("pair", "coth", "SH", "warm"):
            c = L[m]
            for q in "up":
                o = np.log(c[ms[-2]][q] / c[ms[-1]][q]) / np.log(ms[-1] / ms[-2])
                reg(f"Pr{tag}LadOrder{m.capitalize()}{Q[q]}", fx(o), f"{s} timing ladder: observed order of e_{q} of "
                    f"{m} between the two finest meshes", src)
        if s == "3d":
            for B, bt in (("pair", "Pair"), ("coth", "Coth")):
                for q in "up":
                    r = [L["warm"][n][q] / L[B][n][q] for n in ms]
                    reg(f"PrThreeRidge{bt}{Q[q]}Range", frng(min(r), max(r)), f"3D timing ladder: e_{q}(timed ridge "
                        f"R1')/e_{q}({B}), range over meshes", src)
            # fully measured time to accuracy of the timed ridge against the uniform pair and coth
            TTA = {}
            for B, bt in (("pair", "Pair"), ("coth", "Coth")):
                for st in ("warm", "cold"):
                    for q in "up":
                        lt = np.log([L[st][n]["t"] for n in ms])
                        le = np.log([L[st][n][q] for n in ms])
                        mono = bool(np.all(np.diff(le) < 0))
                        ee, et = [], []
                        for n in ms:
                            eb, tb = L[B][n][q], L[B][n]["t"]
                            if mono and le[-1] <= np.log(eb) <= le[0]:
                                ee.append(float(np.exp(np.interp(-np.log(eb), -le, lt))) / tb)
                            if lt[0] <= np.log(tb) <= lt[-1]:
                                et.append(float(np.exp(np.interp(np.log(tb), lt, le))) / eb)
                        TTA[(B, st, q)] = dict(ee=ee, et=et)
                        k = f"PrThreeRidge{bt}{ST['b' if st == 'warm' else 'c']}{Q[q]}"
                        reg(k + "Tta", frng(min(ee), max(ee)) if ee else "--", f"3D timing ladder: equal-error time "
                            f"ratio of the {st} ridge pipeline to {B} (e_{q}), range over the comparator's meshes "
                            f"({len(ee)} interpolable)", src)
                        reg(k + "Eqt", frng(min(et), max(et)) if et else "--", f"3D timing ladder: equal-time error "
                            f"ratio e_{q} of the {st} ridge pipeline to {B}, range ({len(et)} interpolable)", src)
            for q in "up":
                v = [x for (B, st, qq), d in TTA.items() if qq == q for x in d["ee"]]
                w = [x for (B, st, qq), d in TTA.items() if qq == q for x in d["et"]]
                reg(f"PrThreeRidgeTta{Q[q]}Range", frng(min(v), max(v)), f"3D timed ridge: equal-error time ratios "
                    f"for e_{q}, range over comparators (pair, coth), starts and meshes", src)
                reg(f"PrThreeRidgeEqt{Q[q]}Range", frng(min(w), max(w)), f"3D timed ridge: equal-time e_{q} ratios, "
                    "range over comparators, starts and meshes", src)
            V["ridge3d_tta"] = {"|".join(k): v for k, v in TTA.items()}
    V["ladder"] = {s: {m: {str(n): v for n, v in c.items()} for m, c in L.items()} for s, L in out.items()}
    return out


# =================================================================================================== rule tests
def rule_tests(reg, V, res, T, place):
    recs, bad = read_jsonl(res / "x4" / "2d" / "test.jsonl")
    src = "x4/2d/test.jsonl"
    D2 = T["2d"]
    N = dict(D2["N"])
    for n in D2["meshes"]:
        assert unknowns2d(n) == N[n]
    N[48] = unknowns2d(48)
    # times of the cost model on the rule-test meshes (48: log-log interpolation between 32 and 64)
    TM = {}
    for p in ("a", "b", "c"):
        t = {n: D2["med"][(p, n)]["t"] for n in D2["meshes"]}
        g = np.log(t[64] / t[32]) / np.log(N[64] / N[32])
        TM[p] = {16: t[16], 32: t[32], 48: float(t[32] * (N[48] / N[32]) ** g)}
    kap = {n: {p: TM[p][n] / TM["a"][n] for p in ("b", "c")} for n in MESH2}
    for p in ("b", "c"):
        reg(f"PrTwoKappa{ST[p]}Fortyeight", fk(kap[48][p]), f"2D: kappa ({ST[p].lower()}) on n=48, times "
            "interpolated log-log between the timed meshes 32 and 64", "x5/x5_2d.jsonl")
    reg("PrTwoNFortyeight", thou(N[48]), "free unknowns of the 2D mesh n=48", "formula")
    gam = D2["gamma_be"]
    cases = [r for r in recs if r.get("group") in ("i", "ii")]
    # same-mesh ratios (paired GM by group and mesh)
    def ratio(g, n, A, B, q):
        cs = [r for r in cases if r["group"] == g and r["grid"][0] == n and ok(r["arms"].get(A)) and ok(r["arms"].get(B))]
        return gm([r["arms"][A][q] / r["arms"][B][q] for r in cs]), len(cs)
    RHO = {}
    for g in ("i", "ii"):
        for B in ("family_pair", "coth"):
            for A in RULES2 + (("coth",) if B == "family_pair" else ()):
                for q in "up":
                    for n in MESH2:
                        RHO[(g, A, B, q, n)] = ratio(g, n, A, B, q)
    # cross-check with Section 6 (placement_values.json, robust by_n)
    checked = 0
    for (g, A, B, q, n), (v, k) in RHO.items():
        key = f"{g}|{A}|{q}" + ("|coth" if B == "coth" else "")
        if A in RULES2 and key in place["robust"]:
            ref = place["robust"][key]["by_n"][str(n)]
            assert abs(ref["gm"] / v - 1) < 1e-12 and ref["n"] == k, (key, n, ref, v)
            checked += 1
    V["rule_ratio_crosscheck"] = checked
    reg("PrRhoChecked", checked, "same-mesh ratios recomputed here and found equal to Section 6", src)
    for g in ("i", "ii"):
        for n in MESH2:
            for q in "up":
                v, k = RHO[(g, "coth", "family_pair", q, n)]
                reg(f"PrCothFam{GR[g]}{Q[q]}{WORD[n]}", fr(v), f"group {g}: GM e_{q}(coth)/e_{q}(family pair) on "
                    f"n={n} ({k} cases)", src)
            for R in ("R3", "R4"):
                for B in ("family_pair", "coth"):
                    for q in "up":
                        v, k = RHO[(g, R, B, q, n)]
                        reg(f"PrRho{GR[g]}{RN[R]}{CMP[B]}{Q[q]}{WORD[n]}", fr(v), f"group {g}: GM e_{q}({R})/"
                            f"e_{q}({B}) on n={n} ({k} cases; Section 6)", src)
    # observed orders of the comparators on the rule-test ladder
    units = defaultdict(dict)
    for r in cases:
        units[(r["group"], json.dumps(r["flow"]), r["nu"])][r["grid"][0]] = r
    P = {}
    for g in ("i", "ii"):
        for B in ("family_pair", "coth", "R3", "R4"):
            for q in "up":
                us = [u for (gg, *_), u in units.items() if gg == g and all(ok(u[n]["arms"].get(B)) for n in (16, 48))]
                P[(g, B, q)] = float(np.mean([np.log(u[16]["arms"][B][q] / u[48]["arms"][B][q]) / np.log(3)
                                              for u in us]))
                if B in CMP:
                    reg(f"PrOrder{GR[g]}{CMP[B]}{Q[q]}", fx(P[(g, B, q)]), f"group {g}: observed order of e_{q} of {B}, "
                        "n = 16 to 48 (mean over units)", src)
    # break-even ratios by mesh
    BE = {}
    for g in ("i", "ii"):
        for B in ("family_pair", "coth"):
            for q in "up":
                s_ = P[(g, B, q)] / (gam * 2)
                for n in MESH2:
                    for p in ("b", "c"):
                        BE[(g, B, q, n, p)] = kap[n][p] ** (-s_)
                        reg(f"PrBE{GR[g]}{CMP[B]}{Q[q]}{WORD[n]}{ST[p]}", fr(BE[(g, B, q, n, p)]),
                            f"group {g}: break-even ratio kappa^(-p/(gamma d)) against {B}, e_{q}, n={n}, "
                            f"{ST[p].lower()} kappa", "x5 + x4")
    # verdict counts: rule ratio below the cold / warm break-even
    verdict = {}
    for R in ("R3", "R4"):
        for q in "up":
            below_c = below_w = tot = 0
            for g in ("i", "ii"):
                for B in ("family_pair", "coth"):
                    for n in MESH2:
                        rho = RHO[(g, R, B, q, n)][0]
                        tot += 1
                        below_c += rho < BE[(g, B, q, n, "c")]
                        below_w += rho < BE[(g, B, q, n, "b")]
            verdict[(R, q)] = (below_c, below_w, tot)
            reg(f"PrPays{RN[R]}{Q[q]}Cold", below_c, f"{R}, e_{q}: group-mesh-comparator combinations (of {tot}) with "
                "same-mesh ratio below the cold break-even ratio", "x5 + x4")
            reg(f"PrPays{RN[R]}{Q[q]}Warm", below_w, f"{R}, e_{q}: combinations with ratio below the warm break-even "
                "ratio", "x5 + x4")
            reg(f"PrPays{RN[R]}{Q[q]}Of", tot, "group-mesh-comparator combinations (2 groups x 2 comparators x 3 meshes)",
                "x5 + x4")
    # list of the R4 pressure combinations that pay (for the text)
    def combos(R, q, p):
        return [(g, B, n) for g in ("i", "ii") for B in ("family_pair", "coth") for n in MESH2
                if RHO[(g, R, B, q, n)][0] < BE[(g, B, q, n, p)]]
    V["pays"] = {f"{R}|{q}|{p}": combos(R, q, p) for R in ("R3", "R4") for q in "up" for p in ("b", "c")}

    # time to accuracy along the measured error ladders (times: cost model of the timing ladder)
    TTA = {}
    nonmono = defaultdict(int)
    for g in ("i", "ii"):
        for R in ("R3", "R4"):
            for B in ("family_pair", "coth"):
                for p in ("b", "c"):
                    for q in "up":
                        ee, et, een, etn = [], [], defaultdict(list), defaultdict(list)
                        for (gg, *_), u in units.items():
                            if gg != g or not all(ok(u[n]["arms"].get(R)) and ok(u[n]["arms"].get(B)) for n in MESH2):
                                continue
                            lt = np.log([TM[p][n] for n in MESH2])
                            le = np.log([u[n]["arms"][R][q] for n in MESH2])
                            mono = bool(np.all(np.diff(le) < 0))
                            if not mono:
                                nonmono[(g, R, q)] += 1
                            for nb in MESH2:
                                eb, tb = u[nb]["arms"][B][q], TM["a"][nb]
                                if mono and le[-1] <= np.log(eb) <= le[0]:
                                    x = float(np.exp(np.interp(-np.log(eb), -le, lt))) / tb
                                    ee.append(x)
                                    een[nb].append(x)
                                if lt[0] <= np.log(tb) <= lt[-1]:
                                    x = float(np.exp(np.interp(np.log(tb), lt, le))) / eb
                                    et.append(x)
                                    etn[nb].append(x)
                        TTA[(g, R, B, p, q)] = dict(ee=ee, et=et, ee_n={k: v for k, v in een.items()},
                                                    et_n={k: v for k, v in etn.items()})
                        k = f"PrTta{GR[g]}{RN[R]}{CMP[B]}{Q[q]}{ST[p]}"
                        reg(k, fr(gm(ee)), f"group {g}: equal-error time ratio of the {ST[p].lower()} {R} pipeline to "
                            f"{B} for e_{q}, GM over {len(ee)} interpolable contrasts", "x4 errors + x5 times")
                        reg(k + "Range", frng(min(ee), max(ee)) if ee else "--", "its range", "x4 + x5")
                        reg(k + "N", len(ee), "its number of contrasts", "x4 + x5")
                        reg(k + "Below", sum(1 for x in ee if x < 1), "contrasts with ratio below one", "x4 + x5")
                        k = f"PrEqt{GR[g]}{RN[R]}{CMP[B]}{Q[q]}{ST[p]}"
                        reg(k, fr(gm(et)), f"group {g}: equal-time error ratio e_{q} of the {ST[p].lower()} {R} "
                            f"pipeline to {B}, GM over {len(et)} contrasts", "x4 errors + x5 times")
                        reg(k + "Range", frng(min(et), max(et)) if et else "--", "its range", "x4 + x5")
                        reg(k + "N", len(et), "its number of contrasts", "x4 + x5")
    # ranges of the velocity time ratios over groups, rules, comparators (prose)
    for p in ("b", "c"):
        v = [gm(TTA[(g, R, B, p, "u")]["ee"]) for g in ("i", "ii") for R in ("R3", "R4") for B in ("family_pair", "coth")]
        reg(f"PrTtaU{ST[p]}Range", frng(min(v), max(v)), f"equal-error time ratio for e_u, {ST[p].lower()}: range of the "
            "geometric means over groups, rules R3/R4 and comparators", "x4 + x5")
    # summaries over groups and comparators used in the prose
    for R in ("R3", "R4"):
        for p in ("b", "c"):
            for q in "up":
                v = [gm(TTA[(g, R, B, p, q)]["ee"]) for g in ("i", "ii") for B in ("family_pair", "coth")]
                w = [gm(TTA[(g, R, B, p, q)]["et"]) for g in ("i", "ii") for B in ("family_pair", "coth")]
                reg(f"PrTta{RN[R]}{Q[q]}{ST[p]}Range", frng(min(v), max(v)), f"{R}, e_{q}, {ST[p].lower()}: range of "
                    "the geometric-mean equal-error time ratios over groups i, ii and both comparators", "x4 + x5")
                reg(f"PrEqt{RN[R]}{Q[q]}{ST[p]}Range", frng(min(w), max(w)), f"{R}, e_{q}, {ST[p].lower()}: range of "
                    "the geometric-mean equal-time error ratios over groups and comparators", "x4 + x5")
        v = [gm(TTA[(g, R, B, p, "p")]["ee"]) for g in ("i", "ii") for B in ("family_pair", "coth") for p in ("b", "c")]
        reg(f"PrTta{RN[R]}PRange", frng(min(v), max(v)), f"{R}, e_p: range of the geometric-mean equal-error time "
            "ratios over groups, comparators and starts", "x4 + x5")
    for nn, ms in (("Mid", (32, 48)), ("Sixteen", (16,))):
        for p in ("b", "c"):
            v = [BE[(g, B, q, n, p)] for g in ("i", "ii") for B in ("family_pair", "coth") for q in "up" for n in ms]
            reg(f"PrBE{nn}{ST[p]}Range", frng(min(v), max(v)), f"break-even ratios ({ST[p].lower()} kappa) on n in {ms}: "
                "range over groups, comparators and quantities", "x5 + x4")
    v = [gm(TTA[(g, R, B, p, "u")]["ee"]) for g in ("i", "ii") for R in ("R3", "R4") for B in ("family_pair", "coth")
         for p in ("b", "c")]
    reg("PrTtaUAllRange", frng(min(v), max(v)), "e_u: range of the geometric-mean equal-error time ratios over groups, "
        "rules R3/R4, comparators and starts", "x4 + x5")
    v = [P[(g, B, q)] for g in ("i", "ii") for B in ("family_pair", "coth") for q in "up"]
    reg("PrOrderRange", frng(min(v), max(v), fx), "observed orders of the comparators on the rule-test ladder: range",
        src)
    reg("PrNonMonotone", sum(nonmono.values()), "rule error ladders (unit, rule, quantity) not monotone in n, skipped",
        src)
    reg("PrUnitsGi", sum(1 for k in units if k[0] == "i"), "flow-viscosity units of group i", src)
    reg("PrUnitsGii", sum(1 for k in units if k[0] == "ii"), "flow-viscosity units of group ii", src)

    # Newton iterations of the rule-test solves from zero, and the iteration proxy of the cold pipeline
    ITS = {}
    for g in ("i", "ii"):
        for A in ("SH", "family_pair", "coth") + RULES2:
            v = [r["arms"][A]["iterations"] for r in cases if r["group"] == g and ok(r["arms"].get(A))
                 and r["arms"][A].get("start") == "given"]
            nz = sum(1 for r in cases if r["group"] == g and ok(r["arms"].get(A)) and r["arms"][A].get("start") != "given")
            ITS[(g, A)] = dict(median=float(np.median(v)), mean=float(np.mean(v)), max=max(v), n=len(v), other=nz)
            nm = {"family_pair": "Fam", "coth": "Coth", "SH": "SH"}.get(A, RN.get(A))
            reg(f"PrIts{GR[g]}{nm}Med", f"{ITS[(g, A)]['median']:g}", f"group {g}: median Newton iterations of {A} "
                "from the zero start", src)
            reg(f"PrIts{GR[g]}{nm}Mean", f"{ITS[(g, A)]['mean']:.1f}", f"group {g}: mean Newton iterations of {A} "
                "from the zero start", src)
            reg(f"PrIts{GR[g]}{nm}Max", ITS[(g, A)]["max"], f"group {g}: largest Newton iteration count of {A}", src)
            reg(f"PrIts{GR[g]}{nm}Other", nz, f"group {g}: cases in which {A} converged only from another start", src)
        for R in ("R3", "R4"):
            for B in ("family_pair", "coth"):
                k = [(r["arms"]["SH"]["iterations"] + r["arms"][R]["iterations"]) / r["arms"][B]["iterations"]
                     for r in cases if r["group"] == g
                     and all(ok(r["arms"].get(a)) and r["arms"][a].get("start") == "given" for a in ("SH", R, B))]
                ITS[(g, R, B, "proxy")] = dict(gm=gm(k), lo=min(k), hi=max(k), n=len(k))
                reg(f"PrProxy{GR[g]}{RN[R]}{CMP[B]}", fr(gm(k)), f"group {g}: GM over cases of (it_SH + it_{R})/it_{B}, "
                    f"solves from zero ({len(k)} cases)", src)
                reg(f"PrProxy{GR[g]}{RN[R]}{CMP[B]}Range", frng(min(k), max(k)), "its range", src)
    allk = [(r["arms"]["SH"]["iterations"] + r["arms"][R]["iterations"]) / r["arms"]["family_pair"]["iterations"]
            for R in ("R3", "R4") for r in cases
            if all(ok(r["arms"].get(a)) and r["arms"][a].get("start") == "given" for a in ("SH", R, "family_pair"))]
    reg("PrProxyAll", fr(gm(allk)), "groups i and ii, R3 and R4: GM of (it_SH + it_R)/it_family pair", src)
    reg("PrProxyAllMax", fr(max(allk)), "its largest value", src)
    # iteration-weighted cold time to accuracy (sensitivity)
    ita = statistics.median([i for n in D2["meshes"] for i in D2["med"][("a", n)]["its"]["solve"]])
    IW = {}
    for g in ("i", "ii"):
        for R in ("R3", "R4"):
            for B in ("family_pair", "coth"):
                for q in "up":
                    ee = []
                    for (gg, *_), u in units.items():
                        if gg != g:
                            continue
                        arms = [u[n]["arms"] for n in MESH2]
                        if not all(ok(a.get(x)) and a[x].get("start") == "given" for a in arms for x in ("SH", R, B)):
                            continue
                        lt = np.log([TM["a"][n] * (u[n]["arms"]["SH"]["iterations"] + u[n]["arms"][R]["iterations"])
                                     / ita for n in MESH2])
                        le = np.log([u[n]["arms"][R][q] for n in MESH2])
                        if not (np.all(np.diff(le) < 0) and np.all(np.diff(lt) > 0)):
                            continue
                        for nb in MESH2:
                            eb = u[nb]["arms"][B][q]
                            tb = TM["a"][nb] * u[nb]["arms"][B]["iterations"] / ita
                            if le[-1] <= np.log(eb) <= le[0]:
                                ee.append(float(np.exp(np.interp(-np.log(eb), -le, lt))) / tb)
                    IW[(g, R, B, q)] = ee
                    reg(f"PrTtaIt{GR[g]}{RN[R]}{CMP[B]}{Q[q]}", fr(gm(ee)), f"group {g}: iteration-weighted cold "
                        f"equal-error time ratio of {R} to {B}, e_{q} ({len(ee)} contrasts)", "x4 + x5")
                    reg(f"PrTtaIt{GR[g]}{RN[R]}{CMP[B]}{Q[q]}N", len(ee), "its number of contrasts", "x4 + x5")
    v = [gm(IW[(g, "R4", B, "p")]) for g in ("i", "ii") for B in ("family_pair", "coth")]
    reg("PrTtaItRfourPRange", frng(min(v), max(v)), "R4, e_p: range of the iteration-weighted cold equal-error time "
        "ratios over groups and comparators", "x4 + x5")
    reg("PrItsTimed", f"{ita:g}", "Newton iterations of the timed one-solve procedure (2D, median)", "x5/x5_2d.jsonl")

    curves = {g: {A: {str(n): {q: gm([u[n]["arms"][A][q] for (gg, *_), u in units.items()
                                       if gg == g and all(ok(u[m]["arms"].get(A)) for m in MESH2)])
                               for q in "up"} for n in MESH2}
                  for A in ("SH", "coth", "family_pair", "R3", "R4")} for g in ("i", "ii")}
    V["rule_tests"] = dict(
        times_model={p: {str(n): t for n, t in TM[p].items()} for p in TM},
        kappa_model={str(n): k for n, k in kap.items()},
        rho={"|".join(map(str, k)): dict(gm=v[0], n=v[1]) for k, v in RHO.items()},
        orders={"|".join(k): v for k, v in P.items()},
        breakeven={"|".join(map(str, k)): v for k, v in BE.items()},
        verdict={"|".join(k): v for k, v in verdict.items()},
        tta={"|".join(k): dict(ee=v["ee"], et=v["et"], ee_n={str(a): b for a, b in v["ee_n"].items()},
                               et_n={str(a): b for a, b in v["et_n"].items()}) for k, v in TTA.items()},
        iterations={"|".join(k): v for k, v in ITS.items()},
        iteration_weighted={"|".join(k): v for k, v in IW.items()},
        nonmonotone={"|".join(k): v for k, v in nonmono.items()},
        units=len(units), curves=curves)
    return dict(RHO=RHO, BE=BE, TTA=TTA, TM=TM, kap=kap, P=P, ITS=ITS, IW=IW, units=units, gam=gam, cases=cases)


def rule_tests_3d(reg, V, res):
    recs, bad = read_jsonl(res / "x4" / "3d" / "test.jsonl")
    out = {}
    for R in ("R1p", "R3p"):
        for B in ("family_pair", "coth"):
            for q in "up":
                cs = [r for r in recs if ok(r["arms"].get(R)) and ok(r["arms"].get(B))]
                v = gm([r["arms"][R][q] / r["arms"][B][q] for r in cs])
                out[(R, B, q)] = (v, len(cs))
                reg(f"PrThreeTest{RN[R]}{CMP[B]}{Q[q]}", fr(v), f"3D rule tests, all positions: GM e_{q}({R})/"
                    f"e_{q}({B}) ({len(cs)} cases)", "x4/3d/test.jsonl")
    reg("PrThreeTestN", len(recs), "3D rule-test cases", "x4/3d/test.jsonl")
    pair = recs[0]["arms"]["family_pair"]["pair"]
    reg("PrThreeFamCM", f"{pair[0]:.3f}", "3D family pair: c_M", "x4/3d/test.jsonl")
    V["rule_tests_3d"] = {"|".join(k): v for k, v in out.items()}
    return out


# ===================================================================================== round 2: checks of the price
def tta_units(units, TM, R, B, p, q, keep):
    """Equal-error time ratios and equal-time error ratios over the units accepted by keep(unit)."""
    ee, et = [], []
    for k, u in units.items():
        if not keep(k, u) or not all(ok(u[n]["arms"].get(R)) and ok(u[n]["arms"].get(B)) for n in MESH2):
            continue
        lt = np.log([TM[p][n] for n in MESH2])
        le = np.log([u[n]["arms"][R][q] for n in MESH2])
        if not np.all(np.diff(le) < 0):
            continue
        for nb in MESH2:
            eb, tb = u[nb]["arms"][B][q], TM["a"][nb]
            if le[-1] <= np.log(eb) <= le[0]:
                ee.append(float(np.exp(np.interp(-np.log(eb), -le, lt))) / tb)
            if lt[0] <= np.log(tb) <= lt[-1]:
                et.append(float(np.exp(np.interp(np.log(tb), lt, le))) / eb)
    return ee, et


ARMS_ALL = ("SH", "family_pair", "coth", "R3", "R4")


def clean_unit(u):
    return all(ok(u[n]["arms"].get(a)) and u[n]["arms"][a].get("start") == "given" for n in MESH2 for a in ARMS_ALL)


def round2(reg, V, T, Ld, M):
    units, TM, kap, P, RHO = M["units"], M["TM"], M["kap"], M["P"], M["RHO"]
    src = "x4/2d/test.jsonl"
    cases = M["cases"]
    # ---- NCP-04: wall-layer cases solved only from the interpolant of the exact solution
    gii = [r for r in cases if r["group"] == "ii"]
    shbad = [r for r in gii if r["arms"]["SH"].get("start") != "given"]
    anybad = [r for r in gii if any(r["arms"][a].get("start") != "given" for a in ARMS_ALL)]
    reg("PrGiiCases", len(gii), "group ii: rule-test cases", src)
    reg("PrGiiSHInterp", len(shbad), "group ii: cases whose SH solve (the input of the pipeline) converged only from "
        "the interpolant of the exact solution", src)
    reg("PrGiiAnyInterp", len(anybad), "group ii: cases in which SH, family pair, coth, R3 or R4 converged only from "
        "another start", src)
    reg("PrGiiInterpNus", ", ".join(sorted({f"{r['nu']:g}" for r in anybad})), "viscosities of those cases", src)
    cl = [k for k, u in units.items() if k[0] == "ii" and clean_unit(u)]
    reg("PrGiiCleanUnits", len(cl), "group ii: flow-viscosity units in which every arm converged from zero on every "
        "mesh", src)
    reg("PrGiiCleanNus", ", ".join(sorted({f"{k[2]:g}" for k in cl})), "their viscosities", src)
    keep_clean = lambda k, u: k[0] == "ii" and clean_unit(u)                       # noqa: E731
    TC = {}
    for R in ("R3", "R4"):
        for B in ("family_pair", "coth"):
            for p in ("b", "c"):
                for q in "up":
                    ee, et = tta_units(units, TM, R, B, p, q, keep_clean)
                    TC[(R, B, p, q)] = dict(ee=ee, et=et)
                    k = f"PrTtaGiiClean{RN[R]}{CMP[B]}{Q[q]}{ST[p]}"
                    reg(k, fr(gm(ee)) if ee else "--", f"group ii, units solved from zero only: equal-error time ratio "
                        f"of the {ST[p].lower()} {R} pipeline to {B}, e_{q} ({len(ee)} contrasts)", "x4 + x5")
                    reg(k + "N", len(ee), "its number of contrasts", "x4 + x5")
                    reg(f"PrEqtGiiClean{RN[R]}{CMP[B]}{Q[q]}{ST[p]}", fr(gm(et)) if et else "--",
                        f"group ii, units from zero only: equal-time error ratio, {R}, {B}, e_{q}, {ST[p].lower()}",
                        "x4 + x5")
    # clean same-mesh ratios and break-even of group ii
    RC = {}
    for R in ("R3", "R4"):
        for B in ("family_pair", "coth"):
            for q in "up":
                for n in MESH2:
                    v = [units[k][n]["arms"][R][q] / units[k][n]["arms"][B][q] for k in cl]
                    RC[(R, B, q, n)] = gm(v)
                    reg(f"PrRhoGiiClean{RN[R]}{CMP[B]}{Q[q]}{WORD[n]}", fr(gm(v)), f"group ii, units from zero only: GM "
                        f"e_{q}({R})/e_{q}({B}) on n={n} ({len(v)} cases)", src)
    PC = {}
    for B in ("family_pair", "coth"):
        for q in "up":
            PC[(B, q)] = float(np.mean([np.log(units[k][16]["arms"][B][q] / units[k][48]["arms"][B][q]) / np.log(3)
                                        for k in cl]))

    # ---- NCP-14 / M4: sensitivity of the break-even counts to gamma and p
    D2 = T["2d"]
    gam = {"BE": D2["gamma_be"], "All": D2["gamma_all"],
           "Finest": fits([D2["N"][n] for n in D2["meshes"][-3:]], [D2["ta"][n] for n in D2["meshes"][-3:]])}

    def counts(R, q, p, g_, porder, clean_ii=False):
        c = 0
        for g in ("i", "ii"):
            for B in ("family_pair", "coth"):
                for n in MESH2:
                    if clean_ii and g == "ii":
                        rho, pp = RC[(R, B, q, n)], PC[(B, q)]
                    else:
                        rho, pp = RHO[(g, R, B, q, n)][0], P[(g, B, q)]
                    pp = pp if porder == "obs" else 2.0
                    c += rho < kap[n][p] ** (-pp / (g_ * 2))
        return c
    SENS = {}
    for R in ("R3", "R4"):
        for q in "up":
            for p in ("b", "c"):
                vals = {}
                for gk, gv in gam.items():
                    for po in ("obs", "two"):
                        vals[(gk, po)] = counts(R, q, p, gv, po)
                SENS[(R, q, p)] = vals
                v = list(vals.values())
                reg(f"PrSens{RN[R]}{Q[q]}{ST[p]}Range", frng(min(v), max(v), fint), f"{R}, e_{q}: combinations (of 12) "
                    f"below the {ST[p].lower()} break-even ratio, range over gamma in (n=16-64 fit, all meshes, three "
                    "finest) and p in (observed, 2)", "x5 + x4")
            reg(f"PrPaysClean{RN[R]}{Q[q]}Warm", counts(R, q, "b", gam["BE"], "obs", True), f"{R}, e_{q}: combinations "
                "below the warm break-even ratio with group ii restricted to the units solved from zero", "x5 + x4")
            reg(f"PrPaysClean{RN[R]}{Q[q]}Cold", counts(R, q, "c", gam["BE"], "obs", True), f"{R}, e_{q}: the same, cold",
                "x5 + x4")
    reg("PrTwoGammaFinestThree", fx(gam["Finest"]), "2D: gamma of the three finest meshes of the timing "
        "experiment, specified in the analysis notes before the runs)", "x5/x5_2d.jsonl")

    # ---- NCP-13: kappa against the ratio of Newton iterations
    dev = {}
    for s in ("2d", "3d"):
        D = T[s]
        dv = {}
        for n in D["meshes"]:
            ia = statistics.median(D["med"][("a", n)]["its"]["solve"])
            for p in ("b", "c"):
                its = D["med"][(p, n)]["its"]
                ir = (statistics.median(its["solve_SH"]) + statistics.median(its["solve_corrected"])) / ia
                dv[(n, p)] = D["kappa"][n][p]["k"] / ir - 1
        dev[s] = dv
    tag2 = {"2d": "Two", "3d": "Three"}
    mid = [v for (n, p), v in dev["2d"].items() if n >= 32]
    reg("PrTwoKappaItsDevMid", fpct(max(abs(x) for x in mid)), "2D, n >= 32: largest |kappa / iteration ratio - 1|",
        "x5/x5_2d.jsonl")
    reg("PrTwoKappaItsDevSixteen", fpct(max(abs(dev["2d"][(16, p)]) for p in ("b", "c"))), "2D, n = 16: largest "
        "|kappa / iteration ratio - 1|", "x5/x5_2d.jsonl")
    reg("PrThreeKappaItsDev", fpct(max(abs(x) for x in dev["3d"].values())), "3D: largest |kappa / iteration ratio - 1|",
        "x5/x5_3d.jsonl")
    reg("PrThreeKappaItsDevMin", fpct(min(abs(x) for x in dev["3d"].values())), "3D: smallest |kappa / iteration "
        "ratio - 1|", "x5/x5_3d.jsonl")
    D3 = T["3d"]
    reg("PrThreeWarmTwelve", ft(D3["med"][("b", 12)]["t"]), "3D n=12: median warm pipeline time (s)", "x5/x5_3d.jsonl")
    reg("PrThreeColdTwelve", ft(D3["med"][("c", 12)]["t"]), "3D n=12: median cold pipeline time (s)", "x5/x5_3d.jsonl")

    # ---- NCP-15: velocity contrasts below one; 3D by comparator
    allu = [x for (g, R, B, p, q), d in M["TTA"].items() if q == "u" for x in d["ee"]]
    reg("PrTtaUBelow", sum(1 for x in allu if x < 1), "R3/R4 velocity equal-error contrasts below one (all groups, "
        "comparators, starts)", "x4 + x5")
    reg("PrTtaUTotal", len(allu), "their number", "x4 + x5")
    rt = V["ridge3d_tta"]
    for B, bt in (("pair", "Pair"), ("coth", "Coth")):
        for q in "up":
            v = rt[f"{B}|warm|{q}"]["ee"] + rt[f"{B}|cold|{q}"]["ee"]
            reg(f"PrThreeRidge{bt}Tta{Q[q]}", frng(min(v), max(v)), f"3D timed ridge: equal-error time ratio to {B}, "
                f"e_{q}, range over starts and meshes", "x5/x5_3d.jsonl")
    reg("PrThreeCothTSix", ft(Ld["3d"]["coth"][6]["t"]), "3D n=6: time of the single coth solve (s)", "x5/x5_3d.jsonl")
    reg("PrThreeOneTSix", ft(Ld["3d"]["pair"][6]["t"]), "3D n=6: median time of one solve (s)", "x5/x5_3d.jsonl")
    V["round2"] = dict(clean_units=[list(k) for k in cl], clean_tta={"|".join(k): v for k, v in TC.items()},
                       clean_rho={"|".join(map(str, k)): v for k, v in RC.items()},
                       clean_orders={"|".join(k): v for k, v in PC.items()}, gammas=gam,
                       sensitivity={"|".join(k): {f"{a}|{b}": c for (a, b), c in v.items()} for k, v in SENS.items()},
                       kappa_vs_iterations={s: {f"{n}|{p}": x for (n, p), x in d.items()} for s, d in dev.items()})
    return dict(SENS=SENS, gam=gam, TC=TC, RC=RC, cl=cl)


def prod_overheads(reg, V, cost):
    """Same-grid overheads of R_D/R_S against the matched constants (C-*) and the descriptor-only ridges (L-*)."""
    src = "verification/cost_study/data/workprecision_pergrid.csv"
    r = [x for x in csv.DictReader(open(cost / "workprecision_pergrid.csv")) if x["study"] == "matched_timing"]
    idx = {(x["variant"], x["family"], x["n"], x["arm"]): x for x in r}
    out = {}
    for ctrl, cn in (("C", "Const"), ("L", "Ridge")):
        for v in ("warm", "cold"):
            for tm in ("wall_s", "cpu_s"):
                vals, grids = [], []
                for net in ("R_D", "R_S"):
                    for s_ in "ABC":
                        w = []
                        for (vv, f, n, a), x in idx.items():
                            if vv == v and a == f"{net}-{s_}" and x["complete"] == "1":
                                y = idx.get((vv, f, n, f"{ctrl}-{s_}"))
                                if y and y["complete"] == "1":
                                    w.append(float(x[tm]) / float(y[tm]))
                        vals.append(gm(w))
                        grids.append(len(w))
                out[(ctrl, v, tm)] = (vals, grids)
    # cross-check with same_grid_overheads.csv (constants only)
    for x in csv.DictReader(open(cost / "same_grid_overheads.csv")):
        if x["study"] == "matched_timing" and x["control"].startswith("C-"):
            vals, _ = out[("C", x["start"], "wall_s")]
            assert any(abs(float(x["wall_gm"]) / v - 1) < 1e-9 for v in vals), x
    pc = lambda v: f"{100 * (v - 1):.2f}" if 100 * (v - 1) < 10 else f"{100 * (v - 1):.2f}"   # noqa: E731
    pc1 = lambda v: f"{100 * (v - 1):.1f}"                                                       # noqa: E731
    for v, vt in (("warm", "Warm"), ("cold", "Cold")):
        for tm, tt, f in (("wall_s", "Wall", pc), ("cpu_s", "Cpu", pc1)):
            both = out[("C", v, tm)][0] + out[("L", v, tm)][0]
            reg(f"PrProdOv{tt}{vt}Both", f"{f(min(both))}--{f(max(both))}", f"R_D/R_S same-grid {tt.lower()}-time "
                f"overhead (%), {v} start, against matched constants and descriptor-only ridges: range over the 12 "
                "network-control GMs (commonly completed grids)", src)
            c = out[("C", v, tm)][0]
            reg(f"PrProdOv{tt}{vt}Const", f"{f(min(c))}--{f(max(c))}", f"the same against the matched constants only "
                "(= same_grid_overheads.csv, the cost table)", src)
        g = out[("C", v, "wall_s")][1]
        if v == "cold":
            allc = out[("C", "warm", "wall_s")][0] + out[("C", "cold", "wall_s")][0]
            reg("PrProdOvWallInt", f"{100 * (min(allc) - 1):.0f}--{100 * (max(allc) - 1):.0f}", "R_D/R_S same-grid "
                "wall-time overhead (%) against the matched constants, warm and cold starts together, whole percent",
                src)
        reg(f"PrProdGrids{vt}", frng(min(g), max(g), fint), f"grids completed by the networks and their controls "
            f"({v}), of 15", src)
    V["prod_overheads"] = {"|".join(k): v for k, v in out.items()}


# ================================================================================ round 3: training cost and repayment
def training(reg, V, res, M, T, ledger):
    """Cost of the fits of the two-dimensional rules and the number of deployments that repay R4's training.

    Fit times are the wall times recorded by the fit stage of the rule study (x4/2d/fit.jsonl); the teachers of
    R1 and R2 (x4/2d/teachers.jsonl) record the wall time of each case, solved in one process each. The fit stage
    ran with several worker processes on a loaded machine (number from the run ledger of the study), so core time
    is at most wall time times workers; none of these is a measurement under the conditions of the timing
    experiment.
    Repayment (definition): for each group g, comparator B and comparator mesh n_B, the geometric mean r over the
    flow-viscosity units of the equal-error time ratio of the R4 pipeline (timed cost model) gives a saving per
    solve of T_a(n_B) (1 - r) when r < 1; the number of deployments that repays the training is the R4 fit time
    divided by that saving. The macro gives the smallest number over the combinations with r < 1, using the wall
    time of the fits (the smallest admissible training cost), rounded down to one significant figure."""
    src = "x4/2d/fit.jsonl"
    fit = {r["key"]: r for r in read_jsonl(res / "x4" / "2d" / "fit.jsonl")[0]}
    teach = read_jsonl(res / "x4" / "2d" / "teachers.jsonl")[0]
    workers = int(json.loads(ledger.read_text())["2d"]["workers"])
    r4 = [fit[f"R4_s{i}"] for i in range(3)]
    w4 = sum(x["seconds"] for x in r4)
    its = {int(x["iterations"]) for x in r4}
    lim = all("LIMIT" in x["message"] for x in r4)
    fmt = thou                                   # noqa: E731
    reg("PrTrainWorkers", workers, "worker processes of the fit stage of the 2D rule study (launch record)",
        "x4/launch.json")
    reg("PrTrainRfourWall", fmt(w4), "R4: wall time (s) of the three seed fits, summed", src)
    reg("PrTrainRfourCoreH", f"{math.ceil(w4 * workers / 360) / 10:.1f}", "R4: upper bound of the core time (h, rounded up), wall time times "
        "worker processes", src)
    reg("PrTrainRfourWallH", f"{w4 / 3600:.1f}", "R4: wall time (h) of the three seed fits", src)
    reg("PrTrainRfourIts", "/".join(map(str, sorted(its))), "R4: iterations of each seed fit", src)
    reg("PrTrainRfourAtLimit", "all three" if lim else "not all", "R4: whether every seed fit stopped at its iteration "
        "limit", src)
    reg("PrTrainRthreeWall", fmt(fit["R3"]["seconds"]), "R3: wall time (s) of the fit", src)
    reg("PrTrainRthreeIts", fit["R3"]["iterations"], "R3: iterations (converged)", src)
    reg("PrTrainFamWall", fmt(fit["family_pair"]["seconds"]), "family pair: wall time (s) of the fit", src)
    tsum = sum(x["seconds"] for x in teach)
    reg("PrTrainTeachers", fmt(round(tsum, -2)), "per-cell teachers of R1 and R2: wall time (s) summed over the "
        f"{len(teach)} cases, each solved in one process", "x4/2d/teachers.jsonl")
    reg("PrTrainTeachersN", len(teach), "number of teacher cases", "x4/2d/teachers.jsonl")
    TM, TTA = M["TM"], M["TTA"]
    out = {}
    for p in ("b", "c"):
        best = None
        rows = []
        for g in ("i", "ii"):
            for B in ("family_pair", "coth"):
                for nb, v in TTA[(g, "R4", B, p, "p")]["ee_n"].items():
                    r = gm(v)
                    if r < 1:
                        save = TM["a"][nb] * (1 - r)
                        n_rep = w4 / save
                        rows.append(dict(g=g, B=B, n=nb, r=r, save=save, n_rep=n_rep))
                        best = n_rep if best is None else min(best, n_rep)
        out[p] = rows
        if best is not None:
            mag = 10 ** int(np.floor(np.log10(best)))
            val = int(best // mag) * mag
            reg(f"PrRepay{ST[p]}Min", fmt(val), f"smallest number of deployments that repays R4's training (wall time) "
                f"at the {ST[p].lower()} price, over the group-comparator-mesh combinations in which R4 saves time in "
                "the geometric mean; rounded down to one significant figure", "x4 + x5")
        reg(f"PrRepay{ST[p]}Combos", len(rows), f"group-comparator-mesh combinations with a saving at the "
            f"{ST[p].lower()} price (of the combinations with contrasts)", "x4 + x5")
        tot = len([1 for g in ("i", "ii") for B in ("family_pair", "coth")
                   for nb in TTA[(g, "R4", B, p, "p")]["ee_n"]])
        reg(f"PrRepay{ST[p]}CombosOf", tot, "combinations with interpolable contrasts", "x4 + x5")
    V["training"] = dict(workers=workers, r4_wall=w4, teachers=tsum, repay=out)


def lsb17(reg, M, T):
    """Warm break-even ratio for group i, family pair, pressure, n=48 with gamma of the three finest meshes, p=2."""
    D2 = T["2d"]
    g = fits([D2["N"][n] for n in D2["meshes"][-3:]], [D2["ta"][n] for n in D2["meshes"][-3:]])
    v = M["kap"][48]["b"] ** (-2.0 / (g * 2))
    reg("PrBEGiFamPFortyeightWarmFinestTwo", fr(v), "group i, family pair, e_p, n=48: warm break-even ratio with gamma "
        "of the three finest meshes and p=2", "x5 + x4")
    reg("PrPaysGiFamPFortyeightFinestTwo", "pays" if M["RHO"][("i", "R4", "family_pair", "p", 48)][0] < v else
        "does not pay", "whether R4 passes that threshold", "x5 + x4")


# ============================================================================================ production solver
def production(reg, V, cost):
    if not (cost / "price_groups.csv").exists():
        for k in ("PrProdContrasts", "PrProdTtaU", "PrProdTtaURange"):
            reg(k, r"\pending{production-solver cost data}", "missing", str(cost))
        return
    G = {(r["group"], r["timer"], r["component"]): r for r in csv.DictReader(open(cost / "price_groups.csv"))}
    f3 = lambda x: f"{float(x):.3f}"                                              # noqa: E731
    f2 = lambda x: f"{float(x):.2f}"                                              # noqa: E731
    src = "verification/cost_study/data/price_groups.csv"
    g = G[("R_D,R_S / matched constant", "wall_s", "e_u")]
    reg("PrProdContrasts", g["contrasts"], "R_D/R_S vs matched constant: network/control/start/grid contrasts", src)
    reg("PrProdTtaUN", g["eq_error_time_n"], "interpolable equal-error contrasts, e_u, wall", src)
    reg("PrProdTtaU", f3(g["eq_error_time_gm"]), "R_D/R_S vs matched constant: equal-error wall-time ratio, e_u, GM", src)
    reg("PrProdTtaURange", f"{f3(g['eq_error_time_min'])}--{f3(g['eq_error_time_max'])}", "its range", src)
    reg("PrProdEqtU", f2(g["eq_time_error_gm"]), "equal-time e_u ratio, GM", src)
    reg("PrProdEqtUN", g["eq_time_error_n"], "its number of contrasts", src)
    reg("PrProdEqtURange", f"{f2(g['eq_time_error_min'])}--{f2(g['eq_time_error_max'])}", "its range", src)
    reg("PrProdSameT", f3(g["same_grid_time_gm"]), "same-grid wall-time ratio, GM", src)
    reg("PrProdSameU", f3(g["same_grid_error_gm"]), "same-grid e_u ratio, GM", src)
    gp = G[("R_D,R_S / matched constant", "wall_s", "e_p")]
    reg("PrProdTtaP", f3(gp["eq_error_time_gm"]), "equal-error wall-time ratio, e_p, GM", src)
    reg("PrProdTtaPN", gp["eq_error_time_n"], "its number of contrasts", src)
    reg("PrProdTtaPRange", f"{f3(gp['eq_error_time_min'])}--{f3(gp['eq_error_time_max'])}", "its range", src)
    gc = G[("R_D,R_S / matched constant", "cpu_s", "e_u")]
    reg("PrProdTtaUCpu", f3(gc["eq_error_time_gm"]), "equal-error CPU-time ratio, e_u, GM", src)
    gd = G[("R_D,R_S / descriptor ridge", "wall_s", "e_u")]
    reg("PrProdTtaRidgeU", f3(gd["eq_error_time_gm"]), "R_D/R_S vs descriptor ridge: equal-error wall ratio e_u", src)
    gd = G[("R_D,R_S / descriptor ridge", "wall_s", "e_p")]
    reg("PrProdTtaRidgeP", f3(gd["eq_error_time_gm"]), "R_D/R_S vs descriptor ridge: equal-error wall ratio e_p", src)
    for key, nm in (("ML-F / tuned pair (physical time)", "MLF"), ("ML-C / tuned pair (physical time)", "MLC"),
                    ("ML-M, prior ML-M/MF/MW / tuned pair", "MLM"), ("ML-E / tuned pair", "MLE"),
                    ("Pressure ridge (shared runtime) / matched constant", "RidgeShared"),
                    ("Pressure ridge (separate start-ups) / matched constant", "RidgeSeparate")):
        r = G[(key, "wall_s", "e_u")]
        reg(f"PrProdTta{nm}", f2(r["eq_error_time_gm"]), f"{key}: equal-error wall-time ratio, e_u, GM "
            f"({r['eq_error_time_n']} contrasts)", src)
        reg(f"PrProdTta{nm}Range", f"{f2(r['eq_error_time_min'])}--{f2(r['eq_error_time_max'])}", "its range", src)
    fits_ = list(csv.DictReader(open(cost / "cost_model_fits.csv")))
    w = [r for r in fits_ if r["study"] == "matched_timing" and r["timer"] == "wall_s"]
    fx_ = [float(r["fixed_s"]) for r in w]
    reg("PrProdFixed", f"{statistics.median(fx_):.1f}", "matched-timing study: fixed cost per call (s), intercept of "
        "t = a + bN, median over arms/families/starts", "verification/cost_study/data/cost_model_fits.csv")
    reg("PrProdFixedRange", f"{min(fx_):.1f}--{max(fx_):.1f}", "its range", "cost_model_fits.csv")
    reg("PrProdFixedN", len(fx_), "number of fits", "cost_model_fits.csv")
    c = [float(r["loglog_time_vs_nodes_slope"]) for r in w if r["arm"].startswith("C-")]
    reg("PrProdGamma", f"{statistics.median(c):.2f}", "matched constants: log-log slope of wall time against nodes, "
        "median", "cost_model_fits.csv")
    reg("PrProdGammaRange", f"{min(c):.2f}--{max(c):.2f}", "its range", "cost_model_fits.csv")
    wp = defaultdict(list)
    for r in csv.DictReader(open(cost / "workprecision_pergrid.csv")):
        if r["study"] == "matched_timing" and r["arm"].startswith("C-") and r["complete"] == "1":
            wp[(r["variant"], r["family"], r["arm"])].append(r)
    orders = []
    for v in wp.values():
        Nn = np.array([float(x["nodes"]) for x in v])
        e = np.array([float(x["e_u"]) for x in v])
        orders.append(-2 * np.polyfit(np.log(Nn), np.log(e), 1)[0])
    reg("PrProdOrder", f"{statistics.median(orders):.1f}", "matched constants: observed velocity order (-2 x slope of "
        "log e_u against log nodes), median", "workprecision_pergrid.csv")
    reg("PrProdOrderRange", f"{min(orders):.2f}--{max(orders):.2f}", "its range", "workprecision_pergrid.csv")
    # prediction of the proposition from the same-grid ratios
    kap, rho = float(g["same_grid_time_gm"]), float(g["same_grid_error_gm"])
    gam, p = statistics.median(c), statistics.median(orders)
    reg("PrProdPredTta", f2(kap * rho ** (gam * 2 / p)), "prediction kappa rho^(gamma d/p) of the equal-error time "
        "ratio, d = 2", "price_groups.csv + fits")
    reg("PrProdPredEqt", f2(rho * kap ** (p / (gam * 2))), "prediction rho kappa^(p/(gamma d)) of the equal-time "
        "error ratio", "price_groups.csv + fits")
    V["production"] = dict(source="verification/cost_study/data", fixed=fx_, gamma_matched=c, orders=orders)


# ======================================================================================================= tables
def tab_timing(T):
    L = [r"\begin{tabular}{@{}rrlrrrlr@{}}", r"\toprule",
         r"$n$ & $N$ & procedure & time (s) & min--max (s) & corrected solve (s) & Newton & memory (MiB)\\",
         r"\midrule"]
    names = {"a": "one solve", "b": "pipeline, warm", "c": "pipeline, cold", "coth": "coth (1 rep.)"}
    for s, lab in (("2d", "two dimensions"), ("3d", "three dimensions")):
        D = T[s]
        L.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{lab}}}}}\\")
        for n in D["meshes"]:
            for i, p in enumerate(("a", "b", "c", "coth")):
                v = D["med"][(p, n)]
                its = v["its"]
                if p in ("a", "coth"):
                    nt = "/".join(map(str, its["solve"]))
                    cs = "--"
                else:
                    nt = f"{'/'.join(map(str, its['solve_SH']))}\\,+\\,{'/'.join(map(str, its['solve_corrected']))}"
                    cs = ft(v["stages"]["solve_corrected"])
                mm = "--" if v["reps"] == 1 else f"{ft(v['lo'])}--{ft(v['hi'])}"
                L.append(f"{n if i == 0 else ''} & {thou(v[chr(78)]) if i == 0 else ''} & "
                         f"{names[p]} & {ft(v['t'])} & {mm} & {cs} & {nt} & {v['rss']:.0f}\\\\")
            L.append(r"\addlinespace[2pt]")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_kappa(T, M):
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & $n$ & $\kappa$ warm & per repetition & $\kappa$ cold & per repetition & diagnostics and rule\\",
         r"\midrule"]
    for s, lab in (("2d", "2D"), ("3d", "3D")):
        K = T[s]["kappa"]
        for i, n in enumerate(sorted(K)):
            k = K[n]
            L.append(f"{lab if i == 0 else ''} & {n} & {fk(k['b']['k'])} & {fk(k['b']['lo'])}--{fk(k['b']['hi'])} & "
                     f"{fk(k['c']['k'])} & {fk(k['c']['lo'])}--{fk(k['c']['hi'])} & {fpct(k['share'])}\\\\")
            if s == "2d" and n == 32:
                km = M["kap"][48]
                L.append(f" & 48$^{{a}}$ & {fk(km['b'])} & -- & {fk(km['c'])} & -- & --\\\\")
        L.append(r"\addlinespace[2pt]")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_ladder(Ld):
    L = [r"\begin{tabular}{@{}rlrrrrr@{}}", r"\toprule",
         r"$n$ & method & time (s) & $e_u$ & $e_p$ & $e_1$ & $e_p/e_p^{\mathrm{coth}}$\\", r"\midrule"]
    nm = {"SH": "SH", "coth": "coth", "pair": "uniform pair", "warm": "rule, warm", "cold": "rule, cold"}
    for s, lab in (("2d", "two dimensions, timed rule: uniform shift"), ("3d", r"three dimensions, timed rule: R1$'$")):
        C = Ld[s]
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{lab}}}}}\\")
        for n in sorted(C["pair"]):
            for i, m in enumerate(("SH", "coth", "pair", "warm", "cold")):
                e = C[m][n]
                L.append(f"{n if i == 0 else ''} & {nm[m]} & {ft(e['t'])} & {fe(e['u'])} & {fe(e['p'])} & "
                         f"{fe(e['H1'])} & {fr(e['p'] / C['coth'][n]['p'])}\\\\")
            L.append(r"\addlinespace[2pt]")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_breakeven(M, S2):
    RHO, BE, RC = M["RHO"], M["BE"], S2["RC"]
    L = [r"\begin{tabular}{@{}llr" + "r" * 6 + "c" + "r" * 4 + r"@{}}", r"\toprule",
         r" & & & \multicolumn{6}{c}{pressure, $e_p$} & & \multicolumn{4}{c}{velocity, $e_u$}\\",
         r"\cmidrule(lr){4-9}\cmidrule(lr){11-14}",
         r"group & comparator & $n$ & R3 & R4 & R3$^{\dagger}$ & R4$^{\dagger}$ & $\rho^\ast$ warm & $\rho^\ast$ cold & & R3 & R4 & "
         r"$\rho^\ast$ warm & $\rho^\ast$ cold\\", r"\midrule"]
    gname = {"i": "(i) smooth", "ii": "(ii) wall layer"}
    for g in ("i", "ii"):
        for B, bn in (("family_pair", "family pair"), ("coth", "coth")):
            for j, n in enumerate(MESH2):
                cells = []
                for q in "pu":
                    cells += [fr(RHO[(g, "R3", B, q, n)][0]), fr(RHO[(g, "R4", B, q, n)][0])]
                    if q == "p":
                        cells += ([fr(RC[(R, B, q, n)]) for R in ("R3", "R4")] if g == "ii" else ["", ""])
                    cells += [fr(BE[(g, B, q, n, "b")]), fr(BE[(g, B, q, n, "c")])]
                    if q == "p":
                        cells.append("")
                L.append(f"{gname[g] if (B == 'family_pair' and j == 0) else ''} & {bn if j == 0 else ''} & {n} & "
                         + " & ".join(cells) + r"\\")
            L.append(r"\addlinespace[2pt]")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_tta(M, S2, q):
    """Time to equal accuracy, one quantity per table: GM (number of contrasts) and range in separate columns."""
    TTA, TC = M["TTA"], S2["TC"]
    def c(v):
        return (f"{fr(gm(v))} ({len(v)})", frng(min(v), max(v))) if v else ("--", "--")
    zero = q == "p"
    cols = "@{}llrlrl" + ("rl" if zero else "") + "@{}"
    L = [r"\begin{tabular}{" + cols + "}", r"\toprule",
         r" & & \multicolumn{2}{c}{equal error: time ratio} & \multicolumn{2}{c}{equal time: error ratio}"
         + (r" & \multicolumn{2}{c}{equal error, from zero$^{\dagger}$}" if zero else "") + r"\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" + (r"\cmidrule(lr){7-8}" if zero else ""),
         r"rule, group & comparator, start & GM ($k$) & range & GM ($k$) & range"
         + (r" & GM ($k$) & range" if zero else "") + r"\\", r"\midrule"]
    gname = {"i": "(i)", "ii": "(ii)"}
    for R in ("R4", "R3"):
        for g in ("i", "ii"):
            for j, (B, bn) in enumerate((("family_pair", "family pair"), ("coth", "coth"))):
                for k, p in enumerate(("b", "c")):
                    lab = f"{R}, {gname[g]}" if (j == 0 and k == 0) else ""
                    a, b = c(TTA[(g, R, B, p, q)]["ee"])
                    e, f = c(TTA[(g, R, B, p, q)]["et"])
                    row = f"{lab} & {bn}, {ST[p].lower()} & {a} & {b} & {e} & {f}"
                    if zero:
                        z1, z2 = c(TC[(R, B, p, q)]["ee"]) if g == "ii" else ("", "")
                        row += f" & {z1} & {z2}"
                    L.append(row + r"\\")
            L.append(r"\addlinespace[2pt]")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def tab_sens(S2):
    SENS, gam = S2["SENS"], S2["gam"]
    cols = [(gk, po) for gk in ("BE", "All", "Finest") for po in ("obs", "two")]
    L = [r"\begin{tabular}{@{}ll" + "c" * len(cols) + r"@{}}", r"\toprule",
         r" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$\gamma={gam[gk]:.2f}$}}" for gk in ("BE", "All", "Finest"))
         + r"\\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"rule, quantity & threshold & " + " & ".join("observed $p$" if po == "obs" else "$p=2$" for _, po in cols)
         + r"\\", r"\midrule"]
    for R in ("R4", "R3"):
        for q, qn in (("p", "$e_p$"), ("u", "$e_u$")):
            for k, p in enumerate(("b", "c")):
                lab = f"{R}, {qn}" if k == 0 else ""
                L.append(f"{lab} & {ST[p].lower()} & " + " & ".join(str(SENS[(R, q, p)][c_]) for c_ in cols) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tab_newton(M):
    ITS = M["ITS"]
    arms = (("SH", "SH"), ("family_pair", "family pair"), ("coth", "coth"), ("R1", "R1"), ("R2", "R2"),
            ("R3", "R3"), ("R4", "R4"))
    L = [r"\begin{tabular}{@{}l" + "r" * 4 + "c" + "r" * 4 + r"@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{(i) smooth flows} & & \multicolumn{4}{c}{(ii) wall-layer flows}\\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){7-10}",
         r"arm & median & mean & max & other start & & median & mean & max & other start\\", r"\midrule"]
    for A, an in arms:
        c = []
        for g in ("i", "ii"):
            v = ITS[(g, A)]
            c += [f"{v['median']:g}", f"{v['mean']:.1f}", str(v["max"]), str(v["other"])]
            if g == "i":
                c.append("")
        L.append(f"{an} & " + " & ".join(c) + r"\\")
    L.append(r"\midrule")
    for R in ("R3", "R4"):
        c = []
        for g in ("i", "ii"):
            for B in ("family_pair", "coth"):
                v = ITS[(g, R, B, "proxy")]
                c.append(f"{fr(v['gm'])} ({frng(v['lo'], v['hi'])})")
        L.append(rf"SH\,+\,{R}, $B$ = family pair & \multicolumn{{4}}{{l}}{{{c[0]}}} & & \multicolumn{{4}}{{l}}{{{c[2]}}}\\")
        L.append(rf"SH\,+\,{R}, $B$ = coth & \multicolumn{{4}}{{l}}{{{c[1]}}} & & \multicolumn{{4}}{{l}}{{{c[3]}}}\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


# ========================================================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=H / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "elev_20261213")
    ap.add_argument("--values", type=Path, default=H / "results" / "price_values.json")
    ap.add_argument("--cost", type=Path, default=ROOT / "verification" / "cost_study" / "data")
    a = ap.parse_args()
    reg, V = Reg(), {}
    place = json.load(open(a.res / "placement_values.json"))
    T = timing(reg, V, a.res)
    m = re.search(r"^PAIR = \(([0-9.]+), 1 / 128\)", (H / "run_x5.py").read_text(), re.M)
    reg("PrTimedPairCM", f"{float(m.group(1)):.3f}", "c_M of the uniform pair of the timing runs (c_C = 1/128)",
        "run_x5.py")

    load_avg(reg, V, a.res, H / "PROTOCOL.md")
    Ld = ladder(reg, V, T)
    M = rule_tests(reg, V, a.res, T, place)
    rule_tests_3d(reg, V, a.res)
    production(reg, V, a.cost)
    prod_overheads(reg, V, a.cost)
    S2 = round2(reg, V, T, Ld, M)
    training(reg, V, a.res, M, T, a.res / "x4" / "launch.json")
    lsb17(reg, M, T)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "price_numbers.tex").write_text(reg.tex())
    hdr = "% generated by scripts/make_price_tex.py; do not edit\n"
    (out / "price_s21_timing.tex").write_text(hdr + tab_timing(T))
    (out / "price_s21_kappa.tex").write_text(hdr + tab_kappa(T, M))
    (out / "price_s21_ladder.tex").write_text(hdr + tab_ladder(Ld))
    (out / "price_s21_breakeven.tex").write_text(hdr + tab_breakeven(M, S2))
    (out / "price_s21_tta.tex").write_text(hdr + tab_tta(M, S2, "p"))
    (out / "price_s21_tta_u.tex").write_text(hdr + tab_tta(M, S2, "u"))
    (out / "price_s21_sensitivity.tex").write_text(hdr + tab_sens(S2))
    (out / "price_s21_newton.tex").write_text(hdr + tab_newton(M))
    V["macros"] = reg.m
    a.values.write_text(json.dumps(V, indent=1, default=float))
    for k, v in reg.m.items():
        print(f"{k:40s} {v['value']}")


if __name__ == "__main__":
    main()
