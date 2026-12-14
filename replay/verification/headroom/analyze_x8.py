"""Analysis of X8 (PROTOCOL.md): wall-graded meshes, predictions P1-P4 of the wall-row condition.

Reads the JSON-lines file of run_x8.py and writes summary.json and summary.md next to it:
  * A_w (largest over smallest spacing) per (beta, n), with h_min and h_max;
  * per (flow, nu, beta): every arm on every n: e_u, e_p, H1, d, e_u / floor_u, e_p / floor_p, wall share of the
    squared pressure error, and the observed pressure orders between successive n;
  * the predictions P1-P4, evaluated mechanically as worded in the protocol (thresholds below are copied from the
    frozen text and are not to be edited): counts, the cases that go against each, verdict. A case whose needed arm
    failed counts against the prediction and is listed. While cases are missing the verdict is INCOMPLETE and the
    counts are provisional;
  * calibrated multipliers; recovered fraction of the SH -> per-case pair on ST log gain (definition of
    analyze_x1.py: frac q = sum log(e_SH/e_arm) / sum log(e_SH/e_pair) over the cases where SH, the arm and the pair
    succeeded), all cases and per beta.
A truncated last line (file being written) is skipped and counted.

  python3 analyze_x8.py X8.jsonl          (output in the directory of the file)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from run_x8 import cases, FLOWS, NUS, BETAS, LAWS

Q = ("u", "p", "H1", "d")
PAIR = "cal_ST"
# thresholds of the frozen protocol text (X8, predictions) -- not to be changed
P1_ORDER, P1_NEED = 1.8, 9            # of 12 (flow, nu, beta)
P2_NEED_GROW, P2_N = 5, 64            # of 6 (flow, nu); and ratio > 1 in all 6 at beta = 2.0
P3_NEED = 18                          # of 24 cases with n in {64, 128}
P4_ST_BELOW, P4_WN_LO, P4_WN_HI, P4_NEED = .5, .5, 2., 10      # of 12 cases beta = 2.0, n in {32, 64}


def load(path):
    recs, bad = {}, 0
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            recs[r["key"]] = r
    return recs, bad


def flow_label(f):
    return f"L(delta={f[1]:g}nu,k={f[2]:g})" if f[0] == "layer" else f"{f[1]}({f[2]:g},{f[3]:g})"


def ok(a):
    return a is not None and "failure" not in a


def arm(recs, flow, nu, beta, n, name):
    """(status, arm record): status 'missing' (case not run), 'error' (whole case failed), 'failed', 'ok'."""
    r = recs.get(json.dumps([list(flow), nu, beta, n]))
    if r is None:
        return "missing", None
    if "error" in r:
        return "error", dict(failure=r["error"])
    a = r["arms"].get(name)
    if a is None:
        return "missing", None
    return ("ok" if ok(a) else "failed"), a


def order(e1, e2, n1, n2):
    return float(np.log(e1 / e2) / np.log(n2 / n1))


def cid(flow, nu, beta, n=None):
    s = f"{flow_label(flow)}, nu={nu:g}, beta={beta:g}"
    return s if n is None else s + f", n={n}"


def verdict(counts_ok, missing):
    if missing:
        return f"INCOMPLETE ({missing} needed values missing; counts provisional)"
    return "CONFIRMED" if counts_ok else "REFUTED"


# ============================================================================ predictions
def p1(recs):
    wn_hits, sh_hits, against_wn, against_sh, missing, values = 0, 0, [], [], 0, []
    for fl in FLOWS:
        for nu in NUS:
            for b in BETAS:
                c = cid(fl, nu, b)
                row = dict(combo=c)
                for name in ("WN", "SH"):
                    s1, a1 = arm(recs, fl, nu, b, 64, name)
                    s2, a2 = arm(recs, fl, nu, b, 128, name)
                    if "missing" in (s1, s2):
                        missing += 1
                        row[name] = None
                        continue
                    if s1 != "ok" or s2 != "ok":
                        row[name] = "failed"
                        (against_wn if name == "WN" else against_sh).append(c + f" ({name} solve failed)")
                        continue
                    o = order(a1["p"], a2["p"], 64, 128)
                    row[name] = o
                    if name == "WN":
                        if o >= P1_ORDER:
                            wn_hits += 1
                        else:
                            against_wn.append(c + f" (WN order {o:.3f})")
                    else:
                        if o < P1_ORDER:
                            sh_hits += 1
                        else:
                            against_sh.append(c + f" (SH order {o:.3f})")
                values.append(row)
    good = wn_hits >= P1_NEED and sh_hits >= P1_NEED
    return dict(text="Between n = 64 and n = 128 the observed pressure order of WN is at least 1.8 in at least 9 of "
                     "the 12 (flow, nu, beta) combinations, and that of SH is below 1.8 in at least 9 of the 12.",
                counts=dict(WN_order_at_least_1_8=wn_hits, SH_order_below_1_8=sh_hits, of=12, need=P1_NEED),
                against=dict(WN=against_wn, SH=against_sh), values=values, verdict=verdict(good, missing))


def p2(recs):
    grow, above, against_grow, against_above, missing, values = 0, 0, [], [], 0, []
    for fl in FLOWS:
        for nu in NUS:
            c = f"{flow_label(fl)}, nu={nu:g}"
            ratio, bad = {}, False
            for b in BETAS:
                s1, a1 = arm(recs, fl, nu, b, P2_N, "ST")
                s2, a2 = arm(recs, fl, nu, b, P2_N, "WN")
                if "missing" in (s1, s2):
                    ratio[b] = None
                    continue
                if s1 != "ok" or s2 != "ok":
                    ratio[b] = "failed"
                    bad = True
                    continue
                ratio[b] = a1["p"] / a2["p"]
            values.append(dict(combo=c, ratio_ST_over_WN={f"{b:g}": ratio[b] for b in BETAS}))
            if any(v is None for v in ratio.values()):
                missing += 1
                continue
            if bad:
                against_grow.append(c + " (solve failed)")
                if ratio[2.] == "failed":
                    against_above.append(c + " (solve failed at beta=2)")
                elif ratio[2.] > 1:
                    above += 1
                else:
                    against_above.append(c + f" (ratio {ratio[2.]:.3f})")
                continue
            if ratio[2.] > ratio[1.5]:
                grow += 1
            else:
                against_grow.append(c + f" (ratio {ratio[1.5]:.3f} at beta=1.5, {ratio[2.]:.3f} at beta=2)")
            if ratio[2.] > 1:
                above += 1
            else:
                against_above.append(c + f" (ratio {ratio[2.]:.3f} at beta=2)")
    good = grow >= P2_NEED_GROW and above == 6
    return dict(text="At n = 64 the ratio e_p(ST) / e_p(WN) is larger at beta = 2.0 than at beta = 1.5 in at least 5 "
                     "of the 6 (flow, nu) combinations and exceeds 1 in all 6 at beta = 2.0.",
                counts=dict(larger_at_beta_2=grow, need_larger=P2_NEED_GROW, above_1_at_beta_2=above, need_above=6, of=6),
                against=dict(grading=against_grow, above_1=against_above), values=values, verdict=verdict(good, missing))


def p3(recs):
    wn_best, sh_worst, against_wn, against_sh, missing, values = 0, 0, [], [], 0, []
    for fl in FLOWS:
        for nu in NUS:
            for b in BETAS:
                for n in (64, 128):
                    c = cid(fl, nu, b, n)
                    st = {name: arm(recs, fl, nu, b, n, name) for name in LAWS}
                    if any(s == "missing" for s, _ in st.values()):
                        missing += 1
                        continue
                    failed = [name for name, (s, _) in st.items() if s != "ok"]
                    if failed:
                        against_wn.append(c + f" (failed: {', '.join(failed)})")
                        against_sh.append(c + f" (failed: {', '.join(failed)})")
                        values.append(dict(case=c, failed=failed))
                        continue
                    ep = {name: a["p"] for name, (_, a) in st.items()}
                    best, worst = min(ep, key=ep.get), max(ep, key=ep.get)
                    values.append(dict(case=c, smallest=best, largest=worst,
                                       ranking=sorted(ep, key=ep.get)))
                    if best == "WN":
                        wn_best += 1
                    else:
                        against_wn.append(c + f" (smallest: {best}, e_p(WN)/e_p({best}) = {ep['WN'] / ep[best]:.3f})")
                    if worst == "SH":
                        sh_worst += 1
                    else:
                        against_sh.append(c + f" (largest: {worst}, e_p(SH)/e_p({worst}) = {ep['SH'] / ep[worst]:.3f})")
    good = wn_best >= P3_NEED and sh_worst >= P3_NEED
    return dict(text="Over the 24 cases with n = 64 or 128, WN has the smallest pressure error of the six untuned laws "
                     "in at least 18 and SH the largest in at least 18.",
                counts=dict(WN_smallest=wn_best, SH_largest=sh_worst, of=24, need=P3_NEED),
                against=dict(WN=against_wn, SH=against_sh), values=values, verdict=verdict(good, missing))


def p4(recs):
    st_hits, wn_hits, against_st, against_wn, missing, values = 0, 0, [], [], 0, []
    for fl in FLOWS:
        for nu in NUS:
            for n in (32, 64):
                c = cid(fl, nu, 2., n)
                row = dict(case=c)
                for label in ("cal_ST", "cal_WN"):
                    s, a = arm(recs, fl, nu, 2., n, label)
                    if s == "missing":
                        missing += 1
                        row[label] = None
                        continue
                    if s != "ok":
                        row[label] = "failed"
                        (against_st if label == "cal_ST" else against_wn).append(c + " (calibration failed)")
                        continue
                    cm = a["pair"][0]
                    row[label] = a["pair"]
                    if label == "cal_ST":
                        if cm < P4_ST_BELOW:
                            st_hits += 1
                        else:
                            against_st.append(c + f" (c_M = {cm:.4g})")
                    else:
                        if P4_WN_LO <= cm <= P4_WN_HI:
                            wn_hits += 1
                        else:
                            against_wn.append(c + f" (c_M = {cm:.4g})")
                values.append(row)
    good = st_hits >= P4_NEED and wn_hits >= P4_NEED
    return dict(text="At beta = 2.0 and n = 32, 64 (12 cases) the per-case momentum multiplier on ST is below 0.5 in "
                     "at least 10, and that on WN lies in [0.5, 2] in at least 10.",
                counts=dict(ST_below_0_5=st_hits, WN_in_0_5_2=wn_hits, of=12, need=P4_NEED),
                against=dict(ST=against_st, WN=against_wn), values=values, verdict=verdict(good, missing))


# ============================================================================ descriptive tables
def mesh_table(recs):
    out = {}
    for r in recs.values():
        if "mesh" in r:
            out[f"beta={r['beta']:g}, n={r['n']}"] = dict(beta=r["beta"], n=r["n"], A_w=r["mesh"]["A_w"][0],
                                                         h_min=r["mesh"]["h_min"], h_max=r["mesh"]["h_max"])
    return dict(sorted(out.items(), key=lambda kv: (kv[1]["beta"], kv[1]["n"])))


def ladders(recs):
    groups = defaultdict(list)
    for r in recs.values():
        groups[(json.dumps(r["flow"]), r["nu"], r["beta"])].append(r)
    out = []
    for (fl, nu, b), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], -kv[0][1], kv[0][2])):
        rs.sort(key=lambda r: r["n"])
        names = sorted({a for r in rs for a in r.get("arms", {})}, key=lambda a: (a.startswith("cal"), a))
        rows = []
        for r in rs:
            row = dict(n=r["n"], error=r.get("error"))
            if "error" not in r:
                fl_ = r["floors"]
                row.update(floor_u=fl_["u"], floor_p=fl_["p"], peclet=r["peclet"], A_w=r["mesh"]["A_w"][0], arms={})
                for name in names:
                    a = r["arms"].get(name)
                    if a is None:
                        continue
                    if not ok(a):
                        row["arms"][name] = dict(failure=a["failure"])
                        continue
                    e = {q: a[q] for q in Q}
                    e.update(F=a["F"], u_over_floor=a["u"] / fl_["u"], p_over_floor=a["p"] / fl_["p"],
                             wall_p=a.get("wall", {}).get("p"), wall_u=a.get("wall", {}).get("u"),
                             iterations=a.get("iterations"), start=a.get("start"), seconds=a.get("seconds"))
                    if "pair" in a:
                        e["pair"] = a["pair"]
                    row["arms"][name] = e
            rows.append(row)
        ords = {}
        for name in names:
            st = []
            for r1, r2 in zip(rs, rs[1:]):
                a1 = r1.get("arms", {}).get(name)
                a2 = r2.get("arms", {}).get(name)
                if ok(a1) and ok(a2):
                    st.append(dict(n=[r1["n"], r2["n"]], **{q: order(a1[q], a2[q], r1["n"], r2["n"]) for q in ("u", "p", "H1")}))
            ords[name] = st
        fs = [dict(n=[r1["n"], r2["n"]], **{q: order(r1["floors"][q], r2["floors"][q], r1["n"], r2["n"]) for q in ("u", "p")})
              for r1, r2 in zip(rs, rs[1:]) if "floors" in r1 and "floors" in r2]
        out.append(dict(flow=flow_label(json.loads(fl)), nu=nu, beta=b, arms=names, rows=rows, orders=ords, floor_orders=fs))
    return out


def recovered(recs):
    """Fractions of the SH -> per-case pair on ST log gain recovered by each untuned law (and the pair on WN)."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in recs.values():
        if "error" in r:
            continue
        A = r["arms"]
        sh, pair = A.get("SH"), A.get(PAIR)
        if not (ok(sh) and ok(pair)):
            continue
        for name, a in A.items():
            if name in ("SH", PAIR) or not ok(a):
                continue
            num = [np.log(sh[q] / a[q]) for q in Q] + [sh["F"] - a["F"]]
            den = [np.log(sh[q] / pair[q]) for q in Q] + [sh["F"] - pair["F"]]
            for g in ("all", f"beta={r['beta']:g}", f"n={r['n']}"):
                acc[g][name].append(num + den)
    out = {}
    for g in sorted(acc, key=lambda g: (g != "all", g)):
        out[g] = {}
        for name, v in sorted(acc[g].items()):
            f = np.array(v)
            k = len(Q) + 1
            out[g][name] = dict(n=len(f), **{q: float(f[:, i].sum() / f[:, k + i].sum()) for i, q in enumerate(Q + ("F",))},
                                median_casewise_F=float(np.median(f[:, k - 1] / np.where(abs(f[:, -1]) > 1e-12, f[:, -1], np.nan))))
    return out


def calibrated(recs):
    rows = []
    for r in sorted(recs.values(), key=lambda r: (json.dumps(r["flow"]), -r["nu"], r["beta"], r["n"])):
        if "error" in r:
            continue
        row = dict(case=cid(r["flow"], r["nu"], r["beta"], r["n"]), peclet_rms=r["peclet"]["rms"])
        for label in ("cal_ST", "cal_WN"):
            a = r["arms"].get(label)
            if a is not None:
                row[label] = a.get("pair") if ok(a) else "failed"
                row[label + "_starts"] = [(s["pair"], s["objective"], s["iterations"], s["message"]) for s in a.get("starts", [])]
        if "cal_ST" in row:
            rows.append(row)
    return rows


def failures(recs):
    out, starts = [], defaultdict(int)
    for r in recs.values():
        if "error" in r:
            out.append(dict(key=r["key"], arm=None, message=r["error"]))
            continue
        for name, a in r["arms"].items():
            if "failure" in a:
                out.append(dict(key=r["key"], arm=name, message=a["failure"]))
            else:
                starts[a.get("start", "?")] += 1
    return out, dict(starts)


# ============================================================================ output
def fmt(x, p=3):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    return f"{x:.{p}g}"


def markdown(S):
    L = [f"# X8 summary (generated by analyze_x8.py from {S['source']})", "",
         f"Cases: {S['cases_seen']} of {S['cases_expected']} expected ({S['truncated_lines']} truncated lines skipped). "
         f"Arm starts that converged: {S['starts']}. Failures: {len(S['failures'])}.", "",
         "## Predictions (evaluated mechanically; thresholds from the frozen protocol)", ""]
    for name in ("P1", "P2", "P3", "P4"):
        P = S["predictions"][name]
        L += [f"### {name}: {P['verdict']}", "", P["text"], "", "Counts: " + json.dumps(P["counts"]), ""]
        for part, lst in P["against"].items():
            L.append(f"Against ({part}): " + ("none" if not lst else ""))
            L += [f"- {x}" for x in lst]
        L.append("")
    L += ["### Values behind the predictions", "", "P1 (pressure order 64 -> 128):", "",
          "| combination | WN | SH |", "|---|---|---|"]
    for v in S["predictions"]["P1"]["values"]:
        L.append(f"| {v['combo']} | {fmt(v.get('WN'))} | {fmt(v.get('SH'))} |")
    L += ["", "P2 (e_p(ST)/e_p(WN) at n = 64):", "", "| combination | beta=1.5 | beta=2 |", "|---|---|---|"]
    for v in S["predictions"]["P2"]["values"]:
        L.append(f"| {v['combo']} | {fmt(v['ratio_ST_over_WN']['1.5'])} | {fmt(v['ratio_ST_over_WN']['2'])} |")
    L += ["", "P3 (pressure-error ranking of the six untuned laws, smallest first):", "", "| case | ranking |", "|---|---|"]
    for v in S["predictions"]["P3"]["values"]:
        L.append(f"| {v['case']} | {', '.join(v['ranking']) if 'ranking' in v else 'failed: ' + ', '.join(v['failed'])} |")
    L += ["", "P4 (per-case pairs (c_M, c_C) at beta = 2):", "", "| case | ST | WN |", "|---|---|---|"]
    for v in S["predictions"]["P4"]["values"]:
        f = lambda x: "-" if x is None else x if isinstance(x, str) else f"({x[0]:.4g}, {x[1]:.4g})"
        L.append(f"| {v['case']} | {f(v.get('cal_ST'))} | {f(v.get('cal_WN'))} |")
    L += ["", "## Meshes", "", "| beta | n | A_w | h_min | h_max |", "|---|---|---|---|---|"]
    for m in S["meshes"].values():
        L.append(f"| {m['beta']:g} | {m['n']} | {m['A_w']:.4f} | {m['h_min']:.4g} | {m['h_max']:.4g} |")
    L += ["", "## Per (flow, nu, beta): errors, ratios to the floors and wall shares", "",
          "Columns per arm: e_u, e_p, H1, d, e_u/floor_u, e_p/floor_p, wall share of the squared pressure error "
          "(two cell layers next to the walls).", ""]
    for g in S["ladders"]:
        L += [f"### {g['flow']}, nu = {g['nu']:g}, beta = {g['beta']:g}", "",
              "| n | arm | e_u | e_p | H1 | d | u/floor | p/floor | wall p | Newton it | start | pair |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in g["rows"]:
            if row.get("error"):
                L.append(f"| {row['n']} | (case failed) | {row['error']} |" + " |" * 9)
                continue
            L.append(f"| {row['n']} | floor | {fmt(row['floor_u'])} | {fmt(row['floor_p'])} | | | | | | | "
                     f"Pe_rms {fmt(row['peclet']['rms'])}, A_w {fmt(row['A_w'])} | |")
            for name, e in row["arms"].items():
                if "failure" in e:
                    L.append(f"| {row['n']} | {name} | FAILED: {e['failure']} |" + " |" * 9)
                    continue
                pr = "-" if "pair" not in e else f"({e['pair'][0]:.4g}, {e['pair'][1]:.4g})"
                L.append(f"| {row['n']} | {name} | {fmt(e['u'])} | {fmt(e['p'])} | {fmt(e['H1'])} | {fmt(e['d'])} | "
                         f"{fmt(e['u_over_floor'])} | {fmt(e['p_over_floor'])} | {fmt(e['wall_p'])} | "
                         f"{e['iterations']} | {e['start']} | {pr} |")
        L += ["", "Observed orders (u / p / H1) between successive n:", ""]
        for name, st in g["orders"].items():
            if st:
                L.append(f"- {name}: " + "; ".join(f"{s['n'][0]}->{s['n'][1]}: {s['u']:.2f}/{s['p']:.2f}/{s['H1']:.2f}" for s in st))
        if g["floor_orders"]:
            L.append("- floors (u / p): " + "; ".join(f"{s['n'][0]}->{s['n'][1]}: {s['u']:.2f}/{s['p']:.2f}" for s in g["floor_orders"]))
        L.append("")
    L += ["## Calibrated multipliers (c_M, c_C) and starts", "", "| case | Pe_rms | ST | WN |", "|---|---|---|---|"]
    for r in S["calibrated"]:
        f = lambda x: "-" if x is None else x if isinstance(x, str) else f"({x[0]:.4g}, {x[1]:.4g})"
        L.append(f"| {r['case']} | {fmt(r['peclet_rms'])} | {f(r.get('cal_ST'))} | {f(r.get('cal_WN'))} |")
    L += ["", "## Recovered fraction of the SH -> per-case pair on ST log gain", "",
          "frac q = sum log(e_SH/e_arm) / sum log(e_SH/e_pair) over the cases where SH, the arm and the pair succeeded; "
          "the pair minimises F, so frac d is not meaningful.", "",
          "| group | arm | n | u | p | H1 | d | F | median casewise F |", "|---|---|---|---|---|---|---|---|---|"]
    for g, arms in S["recovered_fraction"].items():
        for name, e in arms.items():
            L.append(f"| {g} | {name} | {e['n']} | " + " | ".join(fmt(e[q]) for q in Q + ("F", "median_casewise_F")) + " |")
    L += ["", f"## Failures: {len(S['failures'])}", ""]
    L += [f"- {f['key']} {f['arm'] or '(whole case)'}: {f['message']}" for f in S["failures"]]
    L.append("")
    return "\n".join(L)


def main(path):
    recs, bad = load(path)
    expected = cases(quick="smoke" in path.name)
    fails, starts = failures(recs)
    S = dict(source=str(path), cases_seen=len(recs), cases_expected=len(expected), truncated_lines=bad, starts=starts,
             predictions=dict(P1=p1(recs), P2=p2(recs), P3=p3(recs), P4=p4(recs)), meshes=mesh_table(recs),
             ladders=ladders(recs), calibrated=calibrated(recs), recovered_fraction=recovered(recs), failures=fails)
    (path.parent / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    (path.parent / "summary.md").write_text(markdown(S))
    print({k: S["predictions"][k]["verdict"] for k in S["predictions"]}, S["cases_seen"], "of", S["cases_expected"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
