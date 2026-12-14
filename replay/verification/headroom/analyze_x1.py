"""Analysis of X1 (PROTOCOL.md): regime map and convergence ladders of the untuned laws and per-case pairs.

Reads the (possibly still growing) JSON-lines files of run_x1.py and writes summary.json and summary.md:
  * per case and arm: errors / floor (velocity, pressure) and errors / SH arm (velocity, pressure, H1, divergence);
  * observed orders between successive meshes of one flow, viscosity and aspect ratio, every arm (u, p, H1) and
    the floors (u, p);
  * per-case optimal pairs against the rms cell Peclet number P, next to R(P) = xi(P) sqrt(1 + 1/P^2), the
    ratio tau_M(coth)/tau_M(SH) (and R_C = xi(P) / (2 sqrt(1 + 1/P^2)) = tau_C(coth)/tau_C(SH));
  * paired geometric means of every arm relative to SH, by family (smooth S/P versus wall layer L), viscosity, mesh;
  * fraction of the SH-to-per-case-pair log gain recovered by each arm, per quantity and on F;
  * failures (whole cases and single arms) and continuation fallbacks.
A truncated last line (file being written) is skipped and counted.

  python3 analyze_x1.py [DIR]          (DIR defaults to R/compute/x1; output goes to DIR)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from fem import xi_and_slope
from run_x1 import cases

DEFAULT = Path(__file__).resolve().parent / "results" / "x1"
SETS = ("2d", "stretched", "3d")
Q = ("u", "p", "H1", "d")
LAWS = ("SH", "ST", "metric", "coth", "coth_dir")
PAIR = "cal_SH"                                   # the per-case optimal uniform pair on SH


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
            recs[r["key"]] = r                     # a rerun line replaces an older one with the same key
    return list(recs.values()), bad


def family(r):
    return "L" if r["flow"][0] == "layer" else r["flow"][1]


def flow_label(r):
    f = r["flow"]
    return f"L(delta={f[1]:g}nu,k={f[2]:g})" if f[0] == "layer" else f"{f[1]}({f[2]:g},{f[3]:g})"


def mesh_label(r):
    g = r["grid"]
    return str(g[0]) if len(set(g)) == 1 else f"{g[0] // g[1]}n x n, n={g[1]}"


def ok(arm):
    return arm is not None and "failure" not in arm


def coth_ratio(P):
    xi = xi_and_slope(P)[0]
    s = np.sqrt(1 + 1 / P ** 2)
    return float(xi * s), float(xi / (2 * s))


def gm(x):
    return float(np.exp(np.mean(np.log(x)))) if len(x) else None


def per_case(recs):
    rows = []
    for r in sorted(recs, key=lambda r: (flow_label(r), r["nu"], r["grid"][::-1])):
        if "error" in r:
            continue
        sh, fl = r["arms"].get("SH"), r["floors"]
        row = dict(key=r["key"], flow=flow_label(r), family=family(r), nu=r["nu"], grid=r["grid"],
                   peclet_rms=r["peclet"]["rms"], peclet_max=r["peclet"]["max"], unknowns=r["unknowns"], arms={})
        for name, a in r["arms"].items():
            if not ok(a):
                row["arms"][name] = dict(failure=a["failure"])
                continue
            e = dict(over_floor={q: a[q] / fl[q] for q in ("u", "p")},
                     over_SH={q: a[q] / sh[q] for q in Q} if ok(sh) else None, F=a["F"],
                     iterations=a.get("iterations"), continuation=a.get("continuation"))
            if "pair" in a:
                e["pair"] = a["pair"]
            row["arms"][name] = e
        rows.append(row)
    return rows


def orders(recs):
    ladders = defaultdict(list)
    for r in recs:
        if "error" not in r:
            ladders[(flow_label(r), r["nu"], r["grid"][0] // r["grid"][-1])].append(r)
    out = []
    for (fl, nu, aspect), lad in sorted(ladders.items()):
        lad.sort(key=lambda r: r["grid"][-1])
        arms = sorted({a for r in lad for a in r["arms"]}) + ["floor"]
        for arm in arms:
            steps = []
            for r1, r2 in zip(lad, lad[1:]):
                n1, n2 = r1["grid"][-1], r2["grid"][-1]
                a1, a2 = (r1["floors"], r2["floors"]) if arm == "floor" else (r1["arms"].get(arm), r2["arms"].get(arm))
                if not (ok(a1) and ok(a2)):
                    continue
                steps.append(dict(n=[n1, n2], **{q: float(np.log(a1[q] / a2[q]) / np.log(n2 / n1))
                                                 for q in ("u", "p", "H1") if q in a1}))
            if steps:
                out.append(dict(flow=fl, nu=nu, aspect=aspect, arm=arm, steps=steps))
    return out


def pairs_vs_peclet(rows):
    out = []
    for row in sorted(rows, key=lambda r: r["peclet_rms"]):
        P = row["peclet_rms"]
        RM, RC = coth_ratio(P)
        e = dict(flow=row["flow"], nu=row["nu"], grid=row["grid"], peclet_rms=P, R_M=RM, R_C=RC)
        for arm in ("cal_SH", "cal_coth"):
            a = row["arms"].get(arm)
            if a and "pair" in a:
                e[arm] = a["pair"]
        if "cal_SH" in e:
            e["cM_SH_over_R_M"] = e["cal_SH"][0] / RM
            out.append(e)
    x = np.array([[np.log(e["cal_SH"][0]), np.log(e["R_M"])] for e in out])
    stats = dict(n=len(out))
    if len(out) > 2:
        stats.update(corr_log_cM_log_RM=float(np.corrcoef(x.T)[0, 1]),
                     gm_cM_over_RM=gm([e["cM_SH_over_R_M"] for e in out]),
                     frac_cC_at_lower_bound=float(np.mean([e["cal_SH"][1] <= 1 / 128 * (1 + 1e-6) for e in out])))
        bins = (0, .25, .5, 1, 2, 4, 8, 1e9)
        stats["by_peclet_bin"] = [
            dict(bin=[lo, hi], n=len(sel), gm_cM=gm([e["cal_SH"][0] for e in sel]), gm_R_M=gm([e["R_M"] for e in sel]),
                 gm_cC=gm([e["cal_SH"][1] for e in sel]))
            for lo, hi in zip(bins, bins[1:]) for sel in [[e for e in out if lo <= e["peclet_rms"] < hi]] if sel]
    return out, stats


def groups(row):
    yield "all"
    yield "family=" + row["family"]
    if row["family"] != "L":
        yield "family=smooth S/P"
    yield f"nu={row['nu']:g}"
    yield "mesh=" + (str(row["grid"][0]) if len(set(row["grid"])) == 1 else f"{row['grid'][0]}x{row['grid'][1]}")


def common(rows):
    """Cases on which SH, every untuned law and the per-case pair on SH all succeeded."""
    need = [a for a in LAWS + (PAIR,) if any(a in r["arms"] for r in rows)]
    return [r for r in rows if all(a in r["arms"] and "failure" not in r["arms"][a] for a in need)]


def group_order(g):
    k, _, v = g.partition("=")
    return (["all", "family", "nu", "mesh"].index(k), -float(v) if k == "nu" else
            (float(v.split("x")[0]) if k == "mesh" else v))


def paired(rows):
    """Geometric means of arm/SH per quantity and recovered fractions of the SH -> per-case pair log gain."""
    gmr, frac = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for row in rows:
        sh = row["arms"].get("SH")
        if not sh or "failure" in sh:
            continue
        pair = row["arms"].get(PAIR)
        pair = pair if pair and "failure" not in pair else None
        for arm, a in row["arms"].items():
            if arm == "SH" or "failure" in a:
                continue
            for g in groups(row):
                gmr[g][arm].append([a["over_SH"][q] for q in Q])
                if pair and arm != PAIR:
                    num = [-np.log(a["over_SH"][q]) for q in Q] + [sh["F"] - a["F"]]
                    den = [-np.log(pair["over_SH"][q]) for q in Q] + [sh["F"] - pair["F"]]
                    frac[g][arm].append(num + den)
    out = {}
    for g in sorted(gmr, key=group_order):
        out[g] = {}
        for arm, v in sorted(gmr[g].items()):
            v = np.array(v)
            e = dict(n=len(v), gm_over_SH={q: float(np.exp(np.log(v[:, i]).mean())) for i, q in enumerate(Q)})
            if frac[g][arm]:
                f = np.array(frac[g][arm])
                k = len(Q) + 1
                e["recovered_fraction"] = dict(
                    n=len(f), **{q: float(f[:, i].sum() / f[:, k + i].sum()) for i, q in enumerate(Q + ("F",))},
                    median_casewise_F=float(np.median(f[:, k - 1] / np.where(abs(f[:, -1]) > 1e-12, f[:, -1], np.nan))))
            out[g][arm] = e
    return out


def failures(recs):
    out = []
    for r in recs:
        if "error" in r:
            out.append(dict(key=r["key"], arm=None, message=r["error"]))
            continue
        for arm, a in r["arms"].items():
            if "failure" in a:
                out.append(dict(key=r["key"], arm=arm, message=a["failure"]))
    cont = [dict(key=r["key"], arm=arm, steps=a["continuation"]) for r in recs if "arms" in r
            for arm, a in r["arms"].items() if a.get("continuation")]
    return out, cont


def fmt(x, p=3):
    return "-" if x is None else (f"{x:.{p}g}" if isinstance(x, float) else str(x))


def markdown(S):
    L = ["# X1 summary (generated by analyze_x1.py; partial while run_x1.py is running)", ""]
    for name, s in S.items():
        L += [f"## Set {name}: {s['cases_seen']} of {s['cases_expected']} cases "
              f"({s['truncated_lines']} truncated lines skipped)", ""]
        if not s["cases_seen"]:
            continue
        L += ["### Paired geometric means relative to SH (u, p, H1, div) and recovered fraction of the SH -> "
              "per-case-pair log gain (u, p, H1, div, F)", "",
              f"Common set: the {s['common_cases']} cases on which SH, every untuned law and the per-case pair all "
              "succeeded; the last rows ('all, available') use every case on which the arm and SH succeeded. "
              "frac q = sum log(e_SH/e_arm) / sum log(e_SH/e_pair); the pair minimises F, so the divergence "
              "denominator is near zero and frac div is not meaningful.", "",
              "| group | arm | n | u | p | H1 | div | frac u | frac p | frac H1 | frac div | frac F | median frac F |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        tab = [(g, a, e) for g, arms in s["paired_common"].items() for a, e in arms.items()]
        tab += [("all, available", a, e) for a, e in s["paired"].get("all", {}).items()]
        for g, arm, e in tab:
            fr = e.get("recovered_fraction", {})
            L.append(f"| {g} | {arm} | {e['n']} | " + " | ".join(fmt(e["gm_over_SH"][q]) for q in Q) + " | " +
                     " | ".join(fmt(fr.get(q)) for q in Q + ("F", "median_casewise_F")) + " |")
        ps = s["pairs_vs_peclet"]
        L += ["", f"### Per-case pair on SH versus rms cell Peclet number (n = {ps['stats']['n']})", "",
              "Statistics: " + json.dumps({k: v for k, v in ps["stats"].items() if k != "by_peclet_bin"}), "",
              "| Pe bin | n | gm c_M | gm R_M(P) | gm c_C |", "|---|---|---|---|---|"]
        for b in ps["stats"].get("by_peclet_bin", []):
            L.append(f"| [{b['bin'][0]:g}, {b['bin'][1]:g}) | {b['n']} | {fmt(b['gm_cM'])} | {fmt(b['gm_R_M'])} | "
                     f"{fmt(b['gm_cC'])} |")
        L += ["", "| flow | nu | mesh | Pe_rms | R_M | R_C | c_M (SH) | c_C (SH) | c_M/R_M | c_M (coth) | c_C (coth) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in ps["rows"]:
            cc = e.get("cal_coth", [None, None])
            L.append(f"| {e['flow']} | {e['nu']:g} | {'x'.join(map(str, e['grid']))} | {fmt(e['peclet_rms'])} | "
                     f"{fmt(e['R_M'])} | {fmt(e['R_C'])} | {fmt(e['cal_SH'][0])} | {fmt(e['cal_SH'][1])} | "
                     f"{fmt(e['cM_SH_over_R_M'])} | {fmt(cc[0])} | {fmt(cc[1])} |")
        L += ["", "### Observed orders between successive meshes (u / p / H1)", "",
              "| flow | nu | aspect | arm | " + " | ".join(["steps"]) + " |", "|---|---|---|---|---|"]
        for o in s["orders"]:
            st = "; ".join(f"{a['n'][0]}->{a['n'][1]}: " + "/".join(fmt(a[q], 2) for q in ("u", "p", "H1") if q in a)
                           for a in o["steps"])
            L.append(f"| {o['flow']} | {o['nu']:g} | {o['aspect']} | {o['arm']} | {st} |")
        arms = sorted({a for row in s["cases"] for a in row["arms"]})
        L += ["", "### Per case: SH / floor (u, p); every other arm / SH (u, p)", "",
              "| flow | nu | mesh | Pe_rms | SH u/fl | SH p/fl | " + " | ".join(f"{a} u, p" for a in arms if a != "SH") + " |",
              "|---" * (6 + len(arms) - 1) + "|"]
        for row in s["cases"]:
            sh = row["arms"].get("SH", {})
            cells = []
            for a in arms:
                if a == "SH":
                    continue
                e = row["arms"].get(a)
                cells.append("-" if e is None else "FAIL" if "failure" in e else "(SH failed)" if not e["over_SH"] else
                             f"{e['over_SH']['u']:.3f}, {e['over_SH']['p']:.3f}")
            of = sh.get("over_floor", dict(u="FAIL", p="FAIL") if "failure" in sh else {})
            L.append(f"| {row['flow']} | {row['nu']:g} | {'x'.join(map(str, row['grid']))} | {fmt(row['peclet_rms'])} | "
                     f"{fmt(of.get('u'))} | {fmt(of.get('p'))} | " + " | ".join(cells) + " |")
        L += ["", f"### Failures: {len(s['failures'])}; continuation fallbacks: {len(s['continuation'])}", ""]
        L += [f"- {f['key']} {f['arm'] or '(whole case)'}: {f['message']}" for f in s["failures"]]
        L += [f"- continuation {c['steps']} steps: {c['key']} {c['arm']}" for c in s["continuation"]]
        L.append("")
    return "\n".join(L)


def main(root):
    S = {}
    for name in SETS:
        recs, bad = load(root / f"x1_{name}.jsonl")
        rows = per_case(recs)
        fails, cont = failures(recs)
        pv, stats = pairs_vs_peclet(rows)
        S[name] = dict(cases_seen=len(recs), cases_expected=len(cases(name)), truncated_lines=bad,
                       common_cases=len(common(rows)), paired_common=paired(common(rows)), paired=paired(rows),
                       pairs_vs_peclet=dict(stats=stats, rows=pv), orders=orders(recs),
                       failures=fails, continuation=cont, cases=rows)
    (root / "summary.json").write_text(json.dumps(S, indent=1))
    (root / "summary.md").write_text(markdown(S))
    print({k: (v["cases_seen"], v["cases_expected"]) for k, v in S.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
