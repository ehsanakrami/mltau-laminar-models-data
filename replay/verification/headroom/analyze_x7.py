"""Summary of X7 (run_x7.py output): python3 analyze_x7.py OUTDIR  ->  OUTDIR/summary.json, OUTDIR/summary.md

Per set (2d, 3d), viscosity and mesh: for every arm the ratios of the four errors (u, p, H1, d) to SH and to the
family pair (3d: to the S53 validation pair), against each reference, with the error integrals of the protocol
(Gauss points of the test mesh, order 8) and the exact composite integrals (H1x, px, ux); the wall share of the
squared pressure error; the relative errors of the three observables; and next to every case the difference of
the two references in the same norms and observables. A ratio is marked '*' when it lies on the same side of 1
against both references (the protocol reports a conclusion only then). Geometric means over the cases of a set
(paired: a case enters only when both arms converged) close each set."""
import json, sys
from pathlib import Path
import numpy as np

Q = ("u", "p", "H1", "d")


def records(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def vals(arm, lw, exact=False):
    if arm is None or "failure" in arm or "vs" not in arm:
        return None
    v = arm["vs"][lw]
    src = v["exact"] if exact else v
    return {k: src[k] for k in Q}


def ratio(a, b):
    if a is None or b is None:
        return None
    return {k: a[k] / b[k] for k in Q}


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}g}"


def both_sides(r1, r2):
    return r1 is not None and r2 is not None and (r1 - 1) * (r2 - 1) > 0


def analyse_set(sub, d):
    tests = [r for r in records(sub / "test.jsonl")]
    refs = [r for r in records(sub / "reference.jsonl")]
    cases = sorted([r for r in tests if r.get("kind") == "case"], key=lambda r: (r["nu"], r["n"]))
    refdiff = {r["nu"]: r for r in tests if r.get("kind") == "refdiff" and r.get("status") == "ok"}
    lws = ("coth", "ST")
    base = "family_pair" if d == 2 else "S53_pair"
    out = dict(cases=[], failures=[], references=[], refdiff={}, geomean={})
    for r in refs:
        if r.get("kind") in ("reference", "estimate", "chain_failure", "skip3d"):
            out["references"].append({k: r.get(k) for k in ("key", "kind", "law", "nu", "n", "status", "iterations",
                                                               "final_residual", "cpu_s", "maxrss_gb", "continuation",
                                                               "maxrss_gb_step", "step_s", "admitted", "error",
                                                               "reason")})
    for nu, r in refdiff.items():
        out["refdiff"][str(nu)] = dict(diff=r["diff"], rel=r["rel"], observable_diff=r["observable_diff"])
    acc = {}                                  # (arm, ref, base, measure) -> list of ratio dicts
    for c in cases:
        if c.get("status") != "ok":
            out["failures"].append(dict(key=c["key"], status=c.get("status"), error=c.get("error")))
            continue
        arms = c["arms"]
        rd = refdiff.get(c["nu"])
        row = dict(key=c["key"], nu=c["nu"], n=c["n"], floors=c["floors"], floors_exact=c.get("floors_exact"),
                   refdiff=rd["diff"] if rd else None, arms={})
        for name, a in arms.items():
            if "failure" in a:
                out["failures"].append(dict(key=c["key"], arm=name, failure=a["failure"]))
                row["arms"][name] = dict(failure=a["failure"])
                continue
            e = dict(iterations=a.get("iterations"), start=a.get("start"), vs={})
            for lw in lws:
                v, vx = vals(a, lw), vals(a, lw, True)
                rs = dict(SH=ratio(v, vals(arms.get("SH"), lw)), base=ratio(v, vals(arms.get(base), lw)),
                          SHx=ratio(vx, vals(arms.get("SH"), lw, True)), basex=ratio(vx, vals(arms.get(base), lw, True)))
                fl = c["floors"][lw]
                ob = a["vs"][lw]["obs"]
                e["vs"][lw] = dict(errors=v, errors_exact=vx, ratios=rs,
                                   to_floor=dict(u=v["u"] / fl["u"], p=v["p"] / fl["p"]),
                                   wall_share_p=a["vs"][lw]["wall"]["p"]["all"],
                                   wall_share_p_exact=a["vs"][lw]["exact"]["wall"]["p"]["all"],
                                   obs=dict(lid_force_rel=ob["lid_force_rel"], profiles_rel=ob["profiles_rel"],
                                            wall_p_rel=ob["wall_p_rel"]),
                                   refdiff_over_error={k: rd["diff"][k] / v[k] for k in Q} if rd else None)
                for bn in ("SH", "base", "SHx", "basex"):
                    if rs[bn] is not None:
                        acc.setdefault((name, lw, bn), []).append(rs[bn])
            for bn in ("SH", "base", "SHx", "basex"):
                r1, r2 = e["vs"]["coth"]["ratios"][bn], e["vs"]["ST"]["ratios"][bn]
                e[f"same_side_{bn}"] = {k: both_sides(r1[k], r2[k]) for k in Q} if r1 and r2 else None
            row["arms"][name] = e
        out["cases"].append(row)
    for (name, lw, bn), lst in acc.items():
        out["geomean"].setdefault(name, {}).setdefault(lw, {})[bn] = dict(
            n=len(lst), **{k: float(np.exp(np.mean([np.log(r[k]) for r in lst]))) for k in Q})
    # largest relative difference between the protocol integrals and the exact composite integrals
    dev = {k: 0. for k in Q}
    for c in cases:
        for a in c.get("arms", {}).values():
            if "vs" not in a:
                continue
            for lw in lws:
                for k in Q:
                    x, y = a["vs"][lw][k], a["vs"][lw]["exact"][k]
                    dev[k] = max(dev[k], abs(x - y) / y)
    out["order8_vs_exact_max_rel"] = dev
    out["base"] = base
    return out


def md_set(name, s):
    L = [f"## {name}", ""]
    L.append(f"Paired ratios use the arm SH and the {s['base']} ('base'); 'x' = exact composite error integrals. "
             "Each cell reads 'against coth reference / against ST reference'; '*' = same side of 1 against both.")
    L.append("")
    L.append("Largest relative difference between the protocol integrals (order-8 Gauss points of the test mesh) and "
             "the exact composite integrals, over all arms and cases: " +
             ", ".join(f"{k} {v:.2e}" for k, v in s["order8_vs_exact_max_rel"].items()))
    L.append("")
    if s["references"]:
        L += ["### References", "", "| key | status | Newton its | final residual | CPU s | peak GB | continuation |",
              "|---|---|---|---|---|---|---|"]
        for r in s["references"]:
            if r["kind"] == "reference":
                cont = " ".join(f"{c['nu']:.4g}:{c['status']}({c['iterations']})" for c in (r.get("continuation") or []))
                L.append(f"| {r['key']} | {r['status']} | {r.get('iterations')} | {fmt(r.get('final_residual'))} | "
                         f"{fmt(r.get('cpu_s'), 4)} | {fmt(r.get('maxrss_gb'))} | {cont} |")
            else:
                L.append(f"| {r['key']} | {r.get('status')} | | | | {fmt(r.get('maxrss_gb'))} | "
                         f"{r['kind']} admitted={r.get('admitted')} {r.get('error') or r.get('reason') or ''} |")
        L.append("")
    for nu, rd in s["refdiff"].items():
        L.append(f"Two-reference difference at nu = {float(nu):.4g} (coth - ST on the reference mesh): " +
                 ", ".join(f"{k} {v:.3e}" for k, v in rd["diff"].items()) + "; relative " +
                 ", ".join(f"{k} {v:.2e}" for k, v in rd["rel"].items()) + "; observables: lid force " +
                 f"{rd['observable_diff']['lid_force_rel']:.2e}, profiles {rd['observable_diff']['profiles_rel']:.2e}, "
                 f"wall pressure {rd['observable_diff']['wall_p_rel']:.2e}")
    L.append("")
    for c in s["cases"]:
        rd = c["refdiff"]
        L.append(f"### nu = {c['nu']:.4g}, n = {c['n']}")
        L.append("")
        fl = c["floors"]
        L.append("Floors (order 8) u " + " / ".join(fmt(fl[lw]["u"]) for lw in ("coth", "ST")) + ", p " +
                 " / ".join(fmt(fl[lw]["p"]) for lw in ("coth", "ST")) +
                 (f"; two-reference difference u {rd['u']:.2e} p {rd['p']:.2e} H1 {rd['H1']:.2e} d {rd['d']:.2e}"
                  if rd else "; two-reference difference: not available"))
        L.append("")
        L.append("| arm | u/SH | p/SH | H1/SH | H1x/SH | d/SH | u/base | p/base | H1x/base | d/base | e_u/floor | "
                 "e_p/floor | wall share p | lid F rel | profiles rel | wall p rel | refdiff/e (u, p) |")
        L.append("|" + "---|" * 17)
        for name, a in c["arms"].items():
            if "failure" in a:
                L.append(f"| {name} | FAILED: {a['failure'][:60]} |" + " |" * 15)
                continue
            vc, vs = a["vs"]["coth"], a["vs"]["ST"]

            def pair(bn, k):
                r1, r2 = vc["ratios"][bn], vs["ratios"][bn]
                if r1 is None or r2 is None:
                    return "-"
                star = "*" if a[f"same_side_{bn}"][k] else ""
                return f"{r1[k]:.3f}/{r2[k]:.3f}{star}"
            two = lambda f: f"{f(vc):.3g}/{f(vs):.3g}"
            rdo = (f"{vc['refdiff_over_error']['u']:.1e}, {vc['refdiff_over_error']['p']:.1e}"
                   if vc["refdiff_over_error"] else "-")
            L.append(f"| {name} | {pair('SH', 'u')} | {pair('SH', 'p')} | {pair('SH', 'H1')} | {pair('SHx', 'H1')} | "
                     f"{pair('SH', 'd')} | {pair('base', 'u')} | {pair('base', 'p')} | {pair('basex', 'H1')} | "
                     f"{pair('base', 'd')} | {two(lambda v: v['to_floor']['u'])} | {two(lambda v: v['to_floor']['p'])} | "
                     f"{two(lambda v: v['wall_share_p'])} | {two(lambda v: v['obs']['lid_force_rel'])} | "
                     f"{two(lambda v: v['obs']['profiles_rel'])} | {two(lambda v: v['obs']['wall_p_rel'])} | {rdo} |")
        L.append("")
    if s["geomean"]:
        L += ["### Geometric means over the cases (paired)", "",
              "| arm | ref | n | u/SH | p/SH | H1x/SH | d/SH | u/base | p/base | H1x/base | d/base |", "|" + "---|" * 11]
        for name, g in s["geomean"].items():
            for lw, x in g.items():
                f = lambda bn, k: fmt(x[bn][k], 4) if bn in x else "-"
                L.append(f"| {name} | {lw} | {x.get('SH', x.get('base', {})).get('n')} | {f('SH', 'u')} | {f('SH', 'p')} | "
                         f"{f('SHx', 'H1')} | {f('SH', 'd')} | {f('base', 'u')} | {f('base', 'p')} | {f('basex', 'H1')} | "
                         f"{f('base', 'd')} |")
        L.append("")
    if s["failures"]:
        L += ["### Failures", ""] + [f"- {json.dumps(f)}" for f in s["failures"]] + [""]
    return L


def main(out):
    out = Path(out)
    summary, md = {}, ["# X7 regularised lid-driven cavity: summary", "",
                       "Generated by analyze_x7.py from run_x7.py records. Errors against the coth reference / the ST "
                       "reference. Observables: relative errors (lid force signed; profiles and bottom-wall pressure: "
                       "L2(line) norm of the difference over that of the reference).", ""]
    for d in (2, 3):
        sub = out / f"{d}d"
        if not sub.exists():
            continue
        s = analyse_set(sub, d)
        summary[f"{d}d"] = s
        md += md_set(f"{d}d", s)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("wrote", out / "summary.json", out / "summary.md")


if __name__ == "__main__":
    main(sys.argv[1])
