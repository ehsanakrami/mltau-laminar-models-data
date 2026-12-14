"""Analysis of the post hoc start control (run_x1_start.py) against the registered regime-map and factorial records.

  python3 analyze_x1_start.py [--registered results/x1] [--factorial results/factorial] [--control results/x1_start]

Writes CONTROL/summary.json and CONTROL/summary.md. For every set (2d, stretched, 3d, factorial2d, factorial3d):
* classification of every arm solve: same (both converged, the four errors agree to 1e-6 relative), changed (both
  converged, an error differs by more), only the registered or only the control solve converged, both failed;
  counts by arm, viscosity, mesh and flow family; the changed solves are listed with both pairs of errors relative to
  the norms of the exact fields and the starts that converged;
* converged solves with a velocity error above half the norm of the exact velocity, in each record set;
* the pooled statistics of the regime map on each record set with one definition: common set (cases on which SH,
  ST, metric, coth and the per-case pair on SH all converged), paired geometric means of the error ratios to SH,
  recovered fractions sum log(e_SH/e_arm) / sum log(e_SH/e_pair), by viscosity as well; the same on the registered
  records without the cases that have a changed arm;
* factorial: paired geometric means of the ratios to the default pair (1, 1), pooled and by viscosity.
Later records replace earlier ones with the same key (a key written twice holds identical values).
"""
import argparse, glob, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
Q = ("u", "p", "d", "H1")
TOL = 1.e-6
SETS = {"2d": (["x1_2d*.jsonl"], ["x1_2d*.jsonl"]), "stretched": (["x1_stretched.jsonl"], ["x1_stretched.jsonl"]),
        "3d": (["x1_3d*.jsonl"], ["x1_3d*.jsonl"])}


def load(directory, patterns):
    out = {}
    for pat in patterns:
        for f in sorted(glob.glob(str(Path(directory) / pat))):
            for line in open(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "arms" in r:
                    out[json.dumps(r["key"]) if not isinstance(r["key"], str) else r["key"]] = r
    return out


def ok(v):
    return isinstance(v, dict) and all(q in v for q in Q)


def family(flow):
    return "L" if flow[0] == "layer" else flow[1]


def gm(x):
    x = np.asarray(x, float)
    return float(np.exp(np.log(x).mean())) if len(x) else None


def classify(reg, con):
    """-> rows (one per case and arm present in both record sets) and counters."""
    rows = []
    for k in sorted(set(reg) & set(con)):
        a, b = reg[k], con[k]
        nu_, np_ = a["floors"]["norm_u"], a["floors"]["norm_p"]
        for arm in a["arms"]:
            x, y = a["arms"][arm], b["arms"].get(arm)
            if y is None:
                continue
            row = dict(key=k, flow=a["flow"], family=family(a["flow"]), nu=a["nu"], n=max(a["grid"]),
                       grid=a["grid"], arm=arm)
            if ok(x) and ok(y):
                diff = max(abs(x[q] - y[q]) / abs(x[q]) for q in Q)
                row.update(cls="same" if diff <= TOL else "changed", diff=diff)
                if "pair" in x and "pair" in y:
                    row["pair_diff"] = float(np.abs(np.log(x["pair"]) - np.log(y["pair"])).max())
            elif ok(x):
                row["cls"] = "only registered"
            elif ok(y):
                row["cls"] = "only control"
            else:
                row["cls"] = "both failed"
            for tag, v in (("reg", x), ("con", y)):
                if ok(v):
                    row[tag] = dict(u=v["u"] / nu_, p=v["p"] / np_, start=v.get("start"),
                                    iterations=v.get("iterations"), pair=v.get("pair"))
            rows.append(row)
    return rows


def large(recs, thr=.5):
    n = tot = 0
    for r in recs.values():
        for v in r["arms"].values():
            if ok(v):
                tot += 1
                n += v["u"] / r["floors"]["norm_u"] > thr
    return dict(converged=tot, above_half_norm=int(n))


def pooled(recs, laws=("ST", "metric", "coth"), pair="cal_SH", keys=None):
    """Regime-map statistics on one record set (cases restricted to `keys` if given)."""
    use = [r for k, r in recs.items() if (keys is None or k in keys)]
    common = [r for r in use if all(ok(r["arms"].get(a)) for a in ("SH", pair) + tuple(laws))]
    out = dict(cases=len(use), common=len(common))
    if not common:
        return out
    L = lambda r, a, q: np.log(r["arms"][a][q])
    for q in ("u", "p"):
        den = sum(L(r, "SH", q) - L(r, pair, q) for r in common)
        out[f"pair_{q}"] = float(np.exp(-den / len(common)))
        for a in laws:
            num = sum(L(r, "SH", q) - L(r, a, q) for r in common)
            out[f"{a}_{q}"] = float(np.exp(-num / len(common)))
            out[f"frac_{a}_{q}"] = float(num / den)
    byv = {}
    for nu in sorted({r["nu"] for r in common}, reverse=True):
        c = [r for r in common if r["nu"] == nu]
        den = sum(L(r, "SH", "p") - L(r, pair, "p") for r in c)
        byv[str(nu)] = dict(cases=len(c), pair_p=float(np.exp(-den / len(c))),
                            pair_u=gm([r["arms"][pair]["u"] / r["arms"]["SH"]["u"] for r in c]),
                            coth_p=gm([r["arms"]["coth"]["p"] / r["arms"]["SH"]["p"] for r in c]),
                            frac_coth_p=float(sum(L(r, "SH", "p") - L(r, "coth", "p") for r in c) / den),
                            cM=[float(np.min([r["arms"][pair]["pair"][0] for r in c])),
                                float(np.max([r["arms"][pair]["pair"][0] for r in c]))])
    out["by_viscosity"] = byv
    return out


def factorial(recs, keys=None):
    use = [r for k, r in recs.items() if keys is None or k in keys]
    out = dict(cases=len(use))
    for arm in ("c3_1", "c1_b", "c3_b"):
        c = [r for r in use if ok(r["arms"].get(arm)) and ok(r["arms"].get("c1_1"))]
        out[arm] = dict(cases=len(c), u=gm([r["arms"][arm]["u"] / r["arms"]["c1_1"]["u"] for r in c]),
                        p=gm([r["arms"][arm]["p"] / r["arms"]["c1_1"]["p"] for r in c]))
        byv = {}
        for nu in sorted({r["nu"] for r in c}, reverse=True):
            cc = [r for r in c if r["nu"] == nu]
            byv[str(nu)] = dict(cases=len(cc), u=gm([r["arms"][arm]["u"] / r["arms"]["c1_1"]["u"] for r in cc]),
                                p=gm([r["arms"][arm]["p"] / r["arms"]["c1_1"]["p"] for r in cc]))
        out[arm]["by_viscosity"] = byv
    return out


def tally(rows):
    t = dict(total=len(rows), classes=dict(Counter(r["cls"] for r in rows)))
    # of the changed solves, those whose errors differ by more than one percent (the others differ at the level
    # of the solver tolerance: the two starts reach the same solution)
    t["changed_above_1e-2"] = sum(1 for r in rows if r["cls"] == "changed" and r["diff"] > 1.e-2)
    t["changed_largest_below_1e-2"] = max([r["diff"] for r in rows if r["cls"] == "changed" and r["diff"] <= 1.e-2],
                                          default=None)
    ch = [r for r in rows if r["cls"] != "same"]
    for field in ("arm", "nu", "n", "family"):
        t[f"not_same_by_{field}"] = {str(k): v for k, v in sorted(Counter(r[field] for r in ch).items(),
                                                                key=lambda kv: str(kv[0]))}
    t["cases_with_not_same"] = len({r["key"] for r in ch})
    t["cases"] = len({r["key"] for r in rows})
    return t


def fmt(x, nd=3):
    return "--" if x is None else f"{x:.{nd}g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registered", type=Path, default=HERE / "results" / "x1")
    ap.add_argument("--factorial", type=Path, default=HERE / "results" / "factorial")
    ap.add_argument("--control", type=Path, default=HERE / "results" / "x1_start")
    a = ap.parse_args()
    S, md = {}, ["# Start control of the regime map and the factorial (generated by analyze_x1_start.py)", "",
                 "Registered records: zero start first. Control: nodal interpolant first; everything else unchanged.",
                 f"An arm solve is 'changed' if both solves converged and an error differs by more than {TOL:g} "
                 "(relative).", ""]
    for name, (rp, cp) in SETS.items():
        reg, con = load(a.registered, rp), load(a.control, cp)
        if not con:
            continue
        rows = classify(reg, con)
        t = tally(rows)
        affected = {r["key"] for r in rows if r["cls"] != "same"}
        both = set(reg) & set(con)
        laws = ("ST", "metric", "coth")
        sub = {k: v for k, v in reg.items() if k in both}
        S[name] = dict(registered_cases=len(reg), control_cases=len(con), tally=t,
                       large_registered=large(sub), large_control=large({k: con[k] for k in both}),
                       pooled_registered=pooled(sub, laws), pooled_control=pooled({k: con[k] for k in both}, laws),
                       pooled_registered_unaffected=pooled(sub, laws, keys=both - affected),
                       pooled_control_unaffected=pooled({k: con[k] for k in both}, laws, keys=both - affected),
                       changed=[r for r in rows if r["cls"] != "same"])
        md += [f"## Set {name}: {len(both)} cases in both record sets (registered {len(reg)}, control {len(con)})", "",
               f"Arm solves compared: {t['total']}; classes: {t['classes']}; cases with a solve that is not 'same': "
               f"{t['cases_with_not_same']} of {t['cases']}. Changed solves whose errors differ by more than 1e-2: "
               f"{t['changed_above_1e-2']} (largest difference among the others: {t['changed_largest_below_1e-2']}).",
               "", f"Not 'same' by arm: {t['not_same_by_arm']}; by viscosity: {t['not_same_by_nu']}; by mesh: "
               f"{t['not_same_by_n']}; by flow family: {t['not_same_by_family']}.", "",
               f"Converged solves with velocity error above half the norm of the exact velocity: registered "
               f"{S[name]['large_registered']}, control {S[name]['large_control']}.", ""]
        md += ["| record set | cases | common set | pair e_p/SH | pair e_u/SH | coth e_p/SH | recovered coth p | "
               "recovered coth u | recovered ST p | recovered metric p |", "|---|---|---|---|---|---|---|---|---|---|"]
        for lab, key in (("registered", "pooled_registered"), ("control", "pooled_control"),
                         ("registered, unaffected cases", "pooled_registered_unaffected"),
                         ("control, unaffected cases", "pooled_control_unaffected")):
            p = S[name][key]
            md.append(f"| {lab} | {p['cases']} | {p['common']} | {fmt(p.get('pair_p'))} | {fmt(p.get('pair_u'))} | "
                      f"{fmt(p.get('coth_p'))} | {fmt(p.get('frac_coth_p'))} | {fmt(p.get('frac_coth_u'))} | "
                      f"{fmt(p.get('frac_ST_p'))} | {fmt(p.get('frac_metric_p'))} |")
        md += ["", "By viscosity (common set of each record set): cases, pair e_p/SH, coth e_p/SH, recovered fraction of "
               "coth in pressure, range of the per-case c_M", "",
               "| viscosity | registered | control |", "|---|---|---|"]
        vr = S[name]["pooled_registered"].get("by_viscosity", {})
        vc = S[name]["pooled_control"].get("by_viscosity", {})
        for nu in sorted(set(vr) | set(vc), key=float, reverse=True):
            cell = lambda v: "--" if v is None else (f"{v['cases']}; {fmt(v['pair_p'])}; {fmt(v['coth_p'])}; "
                                                     f"{fmt(v['frac_coth_p'])}; {fmt(v['cM'][0])}-{fmt(v['cM'][1])}")
            md.append(f"| {nu} | {cell(vr.get(nu))} | {cell(vc.get(nu))} |")
        md += ["", "Solves that are not 'same' (errors relative to the norms of the exact fields; start that converged):",
               "", "| flow | viscosity | n | arm | class | registered e_u, e_p (start) | control e_u, e_p (start) | pair "
               "registered -> control |", "|---|---|---|---|---|---|---|---|"]
        for r in S[name]["changed"]:
            c = lambda v: "--" if v is None else f"{v['u']:.3g}, {v['p']:.3g} ({v['start']})"
            pr = ""
            if r.get("reg", {}).get("pair") or r.get("con", {}).get("pair"):
                pp = lambda v: "--" if not v or not v.get("pair") else f"({v['pair'][0]:.3g}, {v['pair'][1]:.3g})"
                pr = f"{pp(r.get('reg'))} -> {pp(r.get('con'))}"
            md.append(f"| {r['flow']} | {r['nu']} | {r['grid']} | {r['arm']} | {r['cls']} | {c(r.get('reg'))} | "
                      f"{c(r.get('con'))} | {pr} |")
        md.append("")
    for name, pat in (("factorial2d", "factorial_2d.jsonl"), ("factorial3d", "factorial_3d.jsonl")):
        reg, con = load(a.factorial, [pat]), load(a.control, [pat])
        if not con:
            continue
        rows = classify(reg, con)
        t = tally(rows)
        both = set(reg) & set(con)
        affected = {r["key"] for r in rows if r["cls"] != "same"}
        S[name] = dict(registered_cases=len(reg), control_cases=len(con), tally=t,
                       large_registered=large({k: reg[k] for k in both}),
                       large_control=large({k: con[k] for k in both}),
                       registered=factorial({k: reg[k] for k in both}), control=factorial({k: con[k] for k in both}),
                       registered_unaffected=factorial(reg, keys=both - affected),
                       changed=[r for r in rows if r["cls"] != "same"])
        md += [f"## Set {name}: {len(both)} cases in both record sets", "",
               f"Arm solves compared: {t['total']}; classes: {t['classes']}; cases with a solve that is not 'same': "
               f"{t['cases_with_not_same']} of {t['cases']}; by arm {t['not_same_by_arm']}; by viscosity "
               f"{t['not_same_by_nu']}; by mesh {t['not_same_by_n']}; by flow family {t['not_same_by_family']}. "
               f"Changed solves whose errors differ by more than 1e-2: {t['changed_above_1e-2']} (largest difference "
               f"among the others: {t['changed_largest_below_1e-2']}).", "",
               f"Velocity error above half the norm: registered {S[name]['large_registered']}, control "
               f"{S[name]['large_control']}.", "",
               "| arm | record set | cases | e_u ratio to (1,1) | e_p ratio to (1,1) | e_p ratio by viscosity |",
               "|---|---|---|---|---|---|"]
        for arm in ("c3_1", "c1_b", "c3_b"):
            for lab, key in (("registered", "registered"), ("control", "control"),
                             ("registered, unaffected cases", "registered_unaffected")):
                f = S[name][key][arm]
                bv = ", ".join(f"{nu}: {fmt(v['p'])} ({v['cases']})" for nu, v in f["by_viscosity"].items())
                md.append(f"| {arm} | {lab} | {f['cases']} | {fmt(f['u'])} | {fmt(f['p'])} | {bv} |")
        md.append("")
    a.control.mkdir(parents=True, exist_ok=True)
    (a.control / "summary.json").write_text(json.dumps(S, indent=1, default=float) + "\n")
    (a.control / "summary.md").write_text("\n".join(md) + "\n")
    print("wrote", a.control / "summary.json", "and summary.md for", list(S))


if __name__ == "__main__":
    main()
