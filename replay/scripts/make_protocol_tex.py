#!/usr/bin/env python3
"""Numbers of the protocol section of the supplement that come from records (run from the paper directory):

  python3 scripts/make_protocol_tex.py

Reads verification/headroom/results/x1_compare/{2d,stretched,3d}/agreement.json (written by
verification/headroom/compare_runs.py: the superseded first run of the regime map against the final-code records)
and writes data/elev_20261213/protocol_numbers.tex (one macro per number, each preceded by a comment that defines
it) and verification/headroom/results/protocol_values.json.
"""
import json
from collections import Counter
from pathlib import Path

P = Path(__file__).resolve().parent.parent
RES = P / "verification" / "headroom" / "results"
OUT = P / "data" / "elev_20261213"
UNTUNED = ("SH", "ST", "metric")
Q = ("u", "p", "d", "H1")
MAC, VAL = [], {}


def sci(x):
    if x == 0:
        return "0"
    e = int(f"{x:e}".split("e")[1])
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.1f}\\times10^{{{e}}}$"


def reg(name, value, text):
    assert name.isalpha()
    MAC.append(f"% {name}: {text}\n\\newcommand{{\\{name}}}{{{value}}}")
    VAL[name] = dict(value=str(value), definition=text)


def worst(rel, arms):
    return max(rel[f"{a}/{q}"]["max"] for a in arms for q in Q if f"{a}/{q}" in rel)


def main():
    A = {s: json.loads((RES / "x1_compare" / s / "agreement.json").read_text()) for s in ("2d", "stretched", "3d")}
    two, st, th = A["2d"], A["stretched"], A["3d"]
    src = "x1_compare/2d/agreement.json"
    reg("PtCmpTwoFirst", two["cases_first"], f"square cells: cases of the superseded first run [{src}]")
    reg("PtCmpTwoFinal", two["cases_second"], f"square cells: cases of the final-code records [{src}]")
    reg("PtCmpTwoCommon", two["common"], f"square cells: cases present in both runs [{src}]")
    rel = two["relative_difference"]
    reg("PtCmpTwoUntunedMax", sci(worst(rel, UNTUNED)),
        f"square cells: largest relative difference of an error of SH, ST or metric between the runs [{src}]")
    reg("PtCmpTwoCothMax", sci(worst(rel, ("coth",))),
        f"square cells: largest relative difference of an error of coth between the runs [{src}]")
    reg("PtCmpTwoCalSHMax", sci(worst(rel, ("cal_SH",))),
        f"square cells: largest relative difference of an error of the per-case pair on SH [{src}]")
    reg("PtCmpTwoCalSHPair", sci(two["pairs"]["cal_SH"]["max_log_cM"]),
        f"square cells: largest difference of log c_M of the per-case pair on SH between the runs [{src}]")
    reg("PtCmpTwoCalSHN", two["pairs"]["cal_SH"]["n"],
        f"square cells: cases in which the per-case pair on SH converged in both runs [{src}]")
    n_coth = max(rel[f"cal_coth/{q}"]["above_1e_6"] for q in Q)
    reg("PtCmpTwoCalCothChanged", n_coth,
        f"square cells: cases in which an error of the per-case pair on coth differs by more than 1e-6 (relative) "
        f"between the runs [{src}]")
    reg("PtCmpTwoCalCothN", two["pairs"]["cal_coth"]["n"],
        f"square cells: cases in which the per-case pair on coth converged in both runs [{src}]")
    ch = two["status_changes"]
    up = [c for c in ch if c["first"] == "failed" and c["second"] == "ok"]
    down = [c for c in ch if c["first"] == "ok" and c["second"] == "failed"]
    reg("PtCmpTwoNewlyConverged", len(up),
        f"square cells: arm solves that failed in the first run and converged in the final-code records [{src}]")
    reg("PtCmpTwoNewlyConvergedCases", len({c["key"] for c in up}),
        f"square cells: cases with such an arm solve [{src}]")
    reg("PtCmpTwoNewlyFailed", len(down),
        f"square cells: arm solves that converged in the first run and failed in the final-code records [{src}]")
    by = Counter(c["arm"] for c in up)
    reg("PtCmpTwoNewlyConvergedSH", by.get("SH", 0), f"square cells: of these, solves of SH [{src}]")
    for tag, a, name in (("Str", st, "stretched"), ("Three", th, "3d")):
        s2 = f"x1_compare/{name}/agreement.json"
        reg(f"PtCmp{tag}Common", a["common"], f"{name}: cases present in both runs [{s2}]")
        arms = sorted({k.split("/")[0] for k in a["relative_difference"]})
        reg(f"PtCmp{tag}Max", sci(worst(a["relative_difference"], arms)),
            f"{name}: largest relative difference of an error of any arm between the runs [{s2}]")
        ident = [x for x in arms if worst(a["relative_difference"], (x,)) == 0]
        reg(f"PtCmp{tag}Identical", len(ident), f"{name}: arms whose errors are identical in both runs "
            f"({', '.join(ident)}) [{s2}]")
        reg(f"PtCmp{tag}Arms", len(arms), f"{name}: arms compared [{s2}]")
        reg(f"PtCmp{tag}StatusChanges", len(a["status_changes"]),
            f"{name}: arm solves that converged in one run only [{s2}]")
    # machine load during the two timing attempts (one reading per minute: time, 1-, 5-, 15-minute load averages)
    def loads(path):
        return [float(l.split()[1]) for l in path.read_text().splitlines() if len(l.split()) > 1]
    first, kept = loads(RES / "x5" / "first_attempt_load.log"), loads(RES / "x5" / "load.log")
    reg("PtLoadFirstRange", f"{min(first):.0f}--{max(first):.0f}",
        "one-minute load average during the first timing attempt, which was set aside: smallest and largest reading "
        "[x5/first_attempt_load.log]")
    reg("PtLoadFirstN", len(first), "readings of that log [x5/first_attempt_load.log]")
    reg("PtLoadFirstAboveForty", sum(v > 40 for v in first), "readings above 40 in that log [x5/first_attempt_load.log]")
    reg("PtLoadKeptRange", f"{min(kept):.0f}--{max(kept):.0f}",
        "one-minute load average during the reported timing runs: smallest and largest reading [x5/load.log]")
    reg("PtLoadKeptN", len(kept), "readings of that log [x5/load.log]")
    # time of one case of the two-dimensional level n = 128 with the default factorisation
    def seconds(files, cond):
        out = {}
        for f in files:
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if "seconds" in r and cond(r):
                        out[json.dumps(r["key"])] = r["seconds"] / 60
        return sorted(out.values())
    big = lambda r: max(r["grid"]) == 128 and len(set(r["grid"])) == 1
    t1 = seconds(sorted((RES / "x1_first_run").glob("x1_2d*.jsonl")), big)
    t2 = seconds([RES / "x1" / "x1_2d_n128_a.jsonl"], big)
    t3 = seconds([RES / "x1" / "x1_2d_n128_b.jsonl", RES / "x1" / "x1_2d_n128_c.jsonl"], big)
    reg("PtBigDefaultFirstMin", f"{t1[0]:.0f}--{t1[-1]:.0f}", f"minutes per case, level n = 128, default "
        f"factorisation, first run ({len(t1)} cases at viscosity 0.2) [x1_first_run/x1_2d*.jsonl]")
    reg("PtBigDefaultFinalMin", f"{t2[0]:.0f}--{t2[-1]:.0f}", f"minutes per case, level n = 128, default "
        f"factorisation, final records ({len(t2)} cases at viscosity 0.2 and 0.1, four at a time on a loaded "
        f"machine) [x1/x1_2d_n128_a.jsonl]")
    reg("PtBigNestedFinalMin", f"{t3[0]:.0f}--{t3[-1]:.0f}", f"minutes per case, level n = 128, nested-dissection "
        f"order, final records ({len(t3)} cases at viscosity 0.05 and below) [x1/x1_2d_n128_b.jsonl, _c.jsonl]")
    # first launch of the post hoc factorial (before its entry in the checksum log)
    first_line = (RES / "factorial" / "run_2d.log").read_text().splitlines()[0]
    reg("PtFacFirstLaunch", int(first_line.split()[0]), "cases of the first launch of the two-constant factorial "
        "(meshes n = 8 and 16), which was started before its design was entered in the checksum log "
        "[factorial/run_2d.log, first line]")
    # agreement of the nested-dissection factorisation with the default one (outputs of run_x1_nd.py --check)
    import re
    t3d = (RES / "x1" / "nd_check_3d_n8.log").read_text()
    t2d = (RES / "x1" / "nd_check_2d_n32.log").read_text()
    reg("PtNdThree", sci(float(re.search(r"two factorisations: ([0-9.e+-]+);", t3d).group(1))),
        "three dimensions, n = 8, one flow: largest relative difference of the errors of the six arms between the "
        "default and the nested-dissection factorisation [x1/nd_check_3d_n8.log]")
    m = re.search(r"untuned arms ([0-9.e+-]+), calibrated arms ([0-9.e+-]+); pairs (\{.*\}); seconds", t2d)
    reg("PtNdTwoUntuned", sci(float(m.group(1))), "two dimensions, n = 32, one flow: the same for the untuned arms "
        "[x1/nd_check_2d_n32.log]")
    reg("PtNdTwoCal", sci(float(m.group(2))), "two dimensions, n = 32: the same for the two calibrated arms "
        "[x1/nd_check_2d_n32.log]")
    pairs = eval(m.group(3), {"__builtins__": {}})
    dp = max(abs(a - b) / abs(a) for x, y in pairs.values() for a, b in zip(x, y))
    reg("PtNdTwoPair", sci(dp), "two dimensions, n = 32: largest relative difference of a multiplier of the two "
        "calibrated pairs between the factorisations [x1/nd_check_2d_n32.log]")
    # time and fill of one factorisation of the level n = 128 (13 December 2026, loaded machine)
    rows = []
    for line in (RES / "x1" / "factorisation_times_2d_n128.log").read_text().splitlines():
        mm = re.match(r"nu ([0-9.]+) pair \(([0-9.]+),([0-9.]+)\): default ([0-9.]+) s nnz ([0-9.]+)M \| ND thresh 0.1: "
                      r"([0-9.]+) s nnz ([0-9.]+)M", line)
        if mm:
            rows.append(tuple(float(v) for v in mm.groups()))
    hi = [r for r in rows if r[0] == 0.2]
    slow = [r for r in hi if r[5] > r[3]]
    fast = [r for r in hi if r[5] <= r[3]]
    src = "x1/factorisation_times_2d_n128.log"
    reg("PtFacTimePairs", len(hi), f"uniform pairs timed at viscosity 0.2, n = 128 [{src}]")
    reg("PtFacTimeSlowPairs", len(slow), f"of these, pairs for which the nested-dissection order was slower [{src}]")
    reg("PtFacTimeDefault", f"{min(r[3] for r in hi):.1f}--{max(r[3] for r in hi):.1f}",
        f"seconds of one factorisation in the default order, viscosity 0.2, range over the pairs [{src}]")
    reg("PtFacFillDefault", f"{min(r[4] for r in hi):.0f}--{max(r[4] for r in hi):.0f}",
        f"million entries of the factors in the default order, viscosity 0.2, range over the pairs [{src}]")
    reg("PtFacTimeNested", f"{min(r[5] for r in slow):.0f}--{max(r[5] for r in slow):.0f}",
        f"seconds in nested-dissection order (pivot threshold 0.1), viscosity 0.2, the pairs for which it was "
        f"slower [{src}]")
    reg("PtFacFillNested", f"{min(r[6] for r in slow):.0f}--{max(r[6] for r in slow):.0f}",
        f"million entries of the factors in nested-dissection order for these pairs [{src}]")
    reg("PtFacFastPair", "; ".join(f"$({r[1]:g},{r[2]:g})$" for r in fast) or "none",
        f"pairs at viscosity 0.2 for which the nested-dissection order was faster [{src}]")
    lo = [r for r in rows if r[0] == 0.05][0]
    reg("PtFacTimeLowDefault", f"{lo[3]:.1f}", f"seconds in the default order, viscosity 0.05, unit multipliers [{src}]")
    reg("PtFacTimeLowNested", f"{lo[5]:.1f}", f"seconds in nested-dissection order, same case [{src}]")
    # branch indicator in the experiments that were not repeated: velocity error over the norm of the exact
    # (cavity: reference) velocity, every converged arm solve
    def rel_u(path):
        out = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "arms" in r and "floors" in r:
                nrm = r["floors"]["norm_u"]
                out.append((r, [v["u"] / nrm for v in r["arms"].values() if isinstance(v, dict) and "u" in v]))
        return out
    two = rel_u(RES / "x4" / "2d" / "test.jsonl")
    reg("PtIndRulesTwoMax", f"{max(max(v) for _, v in two):.2f}", "two-dimensional rule tests: largest velocity error "
        "of an arm solve relative to the norm of the exact velocity [x4/2d/test.jsonl]")
    gr = rel_u(RES / "x8" / "x8.jsonl")
    reg("PtIndGradedMax", f"{max(max(v) for _, v in gr):.2f}", "wall-graded test: the same [x8/x8.jsonl]")
    cav = [json.loads(l) for l in (RES / "x7" / "2d" / "test.jsonl").read_text().splitlines() if l.strip()]
    norms = {r["nu"]: r["norms"]["coth"]["u"] for r in cav if r.get("kind") == "refdiff"}
    cmax = max((v["vs"]["coth"].get("exact", v["vs"]["coth"])["u"]) / norms[r["nu"]]
               for r in cav if r.get("kind") == "case" for v in r["arms"].values() if "vs" in v)
    reg("PtIndCavityMax", f"{cmax:.2f}", "cavity: largest velocity error of an arm solve relative to the norm of the "
        "reference velocity (coth reference, exact integrals) [x7/2d/test.jsonl]")
    three = rel_u(RES / "x4" / "3d" / "test.jsonl")
    allv = [x for _, v in three for x in v]
    hot = [(r, v) for r, v in three if max(v) > 0.5]
    reg("PtIndRulesThreeAbove", sum(x > 0.5 for x in allv), "three-dimensional rule tests: arm solves with velocity "
        "error above half the norm of the exact velocity [x4/3d/test.jsonl]")
    reg("PtIndRulesThreeSolves", len(allv), "three-dimensional rule tests: converged arm solves [x4/3d/test.jsonl]")
    reg("PtIndRulesThreeMax", f"{max(allv):.2f}", "three-dimensional rule tests: largest such error [x4/3d/test.jsonl]")
    reg("PtIndRulesThreeCases", len(hot), "three-dimensional rule tests: cases with such a solve [x4/3d/test.jsonl]")
    reg("PtIndRulesThreeArmRange", f"{min(min(v) for _, v in hot):.2f}--{max(max(v) for _, v in hot):.2f}",
        "in these cases: range of the relative velocity error over all arms [x4/3d/test.jsonl]")
    fl = [r["floors"]["u"] / r["floors"]["norm_u"] for r, _ in hot]
    reg("PtIndRulesThreeFloorRange", f"{min(fl):.2f}--{max(fl):.2f}", "in these cases: best-approximation error of the "
        "velocity relative to its norm [x4/3d/test.jsonl]")
    reg("PtIndRulesThreeMinCells", min(min(r["grid"]) for r, _ in hot), "in these cases: smallest number of cells "
        "in a direction [x4/3d/test.jsonl]")
    # scorecards of the stored rules written by score_rule.py with its default, deployable starts
    for tag, name in (("Rthree", "R3"), ("Rfour", "R4")):
        sc = json.loads((RES / "score_deployable" / name / "scorecard.json").read_text())
        src = f"[score_deployable/{name}/scorecard.json]"
        assert sc["meta"]["starts"] == "deployable"
        if tag == "Rfour":
            reg("PtScoreCases", sc["meta"]["cases"], "scoring program, deployable starts: test cases with at most 48 "
                "cells per side (groups i, ii and cavity) " + src)
            reg("PtScoreFailed", sc["meta"]["failed_cases"], "scoring program, deployable starts: cases in which the "
                "rule could not be applied because the default solve did not converge without the exact solution " + src)
            reg("PtScoreGiiN", sc["scopes"]["ii"]["converged_cases"], "scoring program, deployable starts: wall-layer "
                "cases (group ii) that converged " + src)
            reg("PtScoreGiiOf", sc["scopes"]["ii"]["cases"], "scoring program: wall-layer cases with at most 48 cells "
                "per side " + src)
        row = sc["scopes"]["ii"]["rows"]["rule vs family_pair"]
        assert row["n"] == sc["scopes"]["ii"]["converged_cases"]
        reg(f"PtScoreGii{tag}FamP", f"{row['gm']['p']:.3f}", f"scoring program, deployable starts: GM e_p({name})/"
            f"e_p(family pair) over the {row['n']} converged wall-layer cases " + src)
        reg(f"PtScoreGii{tag}FamU", f"{row['gm']['u']:.3f}", f"scoring program, deployable starts: GM e_u({name})/"
            f"e_u(family pair) over the {row['n']} converged wall-layer cases " + src)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "protocol_numbers.tex").write_text(
        "% generated by scripts/make_protocol_tex.py; do not edit\n" + "\n".join(MAC) + "\n")
    (RES / "protocol_values.json").write_text(json.dumps(VAL, indent=1) + "\n")
    print(f"wrote {len(MAC)} macros")


if __name__ == "__main__":
    main()
