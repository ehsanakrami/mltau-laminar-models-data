"""Summary of the X3 ceilings written by run_x3.py.

  python3 analyze_x3.py OUTDIR

Reads OUTDIR/{2d,3d,perm3d}.jsonl (whichever exist) and writes OUTDIR/summary.json and OUTDIR/summary.md:
per item and case the ratios of each ceiling to the per-case pair (velocity, pressure, divergence, H1) and to the
best-approximation floor (velocity, pressure; the floors exist only in L2), paired geometric means of these ratios
by mesh and by viscosity, and for perm3d the rank and z-score (of the log error) of the S53 ridge field within its
cell permutations. Derived variants: 'a/ceiling' and 'b/lam=../ceiling' take, per case, the start with the lower
(penalised) objective; 'c/<source>/ceiling' is the transfer of that field; 'f*/best' takes, per unit group, the
seed with the lowest training objective. Failed units are counted and listed."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

Q, QF = ("u", "p", "d", "H1"), ("u", "p")
FINAL = {"end", "train_end", "transfer"}


def flow_label(flow, nu):
    if flow[0] == "layer":
        return f"L({flow[1]:g}nu,{flow[2]:g})"
    return f"{flow[1]}{2 if flow[0] == 'planar' else 3}({flow[2]:g},{flow[3]:g})"


def base(r):
    it = r["item"]
    if it == "a":
        return f"a/{r['start']}"
    if it == "b":
        return f"b/lam={r['lam']:g}/{r['start']}"
    if it == "d":
        return f"d/K={r['K']}"
    if it in ("f1", "f2", "f3"):
        return f"{it}/seed={r['seed']}"
    if it == "c":
        k = json.loads(r["source"])
        return "c/" + base(dict(item=k[0], start=k[4], lam=k[5] if k[0] == "b" else None))
    return it


def ratios(scores, case):
    if "failure" in scores:
        return None
    return dict(pair={q: scores[q] / case["pair_scores"][q] for q in Q},
                floor={q: scores[q] / case["floors"][q] for q in QF})


def row(which, variant, e, rec):
    c = e["case"]
    opt = rec.get("optimisation", {})
    return dict(set=which, variant=variant, label=e["label"], flow=flow_label(c["flow"], c["nu"]), nu=c["nu"],
                n="x".join(map(str, c["grid"])), F=e["scores"].get("F"), ratios=ratios(e["scores"], c),
                failure=e["scores"].get("failure"), iterations=opt.get("iterations", opt.get("iterations_opt")),
                message=opt.get("message"), key=rec["key"])


def derived(rows, recs):
    """Ceilings over starts (a, b), their transfers (c), and the best seed of the network (f)."""
    out = []
    best = {}
    for r in recs:
        if r["item"] in ("a", "b") and "failure" not in r:
            end = r["scored"][1]["scores"]
            obj = end.get("F_penalised", end.get("F"))
            group = (r["item"], r.get("lam"), json.dumps([r["flow"], r["nu"], r["grid"]]))
            if obj is not None and (group not in best or obj < best[group][0]):
                best[group] = (obj, r["key"])
    winners = {k: g for g, (_, k) in best.items()}
    for x in rows:
        src = x["key"] if x["variant"][0] in "ab" else (json.dumps(json.loads(x["key"])[1:]) if x["variant"][0] == "c"
                                                         else None)
        if src in winners and x["label"] in ("end", "transfer"):
            g = winners[src]
            v = "a/ceiling" if g[0] == "a" else f"b/lam={g[1]:g}/ceiling"
            out.append(dict(x, variant=("c/" + v) if x["variant"][0] == "c" else v))
    seeds = {}
    for r in recs:
        if r["item"] in ("f1", "f2", "f3") and "failure" not in r:
            group = (r["item"], json.dumps([r.get("flow"), r.get("nu"), r.get("grid")]))
            obj = r["optimisation"]["objective_end"]
            if group not in seeds or obj < seeds[group][0]:
                seeds[group] = (obj, r["key"])
    chosen = {k for _, k in seeds.values()}
    out += [dict(x, variant=x["variant"].split("/")[0] + "/best") for x in rows if x["key"] in chosen]
    return out


def gmeans(rows, by):
    acc = defaultdict(list)
    for x in rows:
        if x["ratios"] is not None and x["label"] in FINAL | {"learned", "gm"}:
            acc[(x["set"], x["variant"], x["label"], x[by])].append(x["ratios"])
    out = []
    order = (lambda v: tuple(map(int, v.split("x")))) if by == "n" else float
    for (s, v, lab, val), rs in sorted(acc.items(), key=lambda t: (t[0][0], t[0][1], t[0][2], order(t[0][3]))):
        g = lambda kind, q: float(np.exp(np.mean([np.log(r[kind][q]) for r in rs])))
        out.append({"set": s, "variant": v, "label": lab, by: val, "cases": len(rs),
                     "pair": {q: g("pair", q) for q in Q}, "floor": {q: g("floor", q) for q in QF}})
    return out


def permutation(recs):
    out = []
    for r in recs:
        if "failure" in r:
            continue
        E = {e["label"]: e["scores"] for e in r["scored"]}
        perms = [v for k, v in E.items() if k.startswith("perm_") and "failure" not in v]
        lrn = E["learned"]
        res = dict(flow=flow_label(r["flow"], r["nu"]), n="x".join(map(str, r["grid"])), permutations=len(perms),
                   failed_permutations=sum(k.startswith("perm_") and "failure" in v for k, v in E.items()))
        if "failure" in lrn or not perms:
            out.append(dict(res, failure="learned field or all permutations failed"))
            continue
        for q in Q:
            lp = np.log([p[q] for p in perms])
            res[q] = dict(rank=1 + int(np.sum(lp < np.log(lrn[q]))),
                          z=float((np.log(lrn[q]) - lp.mean()) / lp.std(ddof=1)) if len(lp) > 1 else None,
                          learned_over_perm_gm=float(lrn[q] / np.exp(lp.mean())),
                          **{f"{a}_over_{b}": (E[a][q] / E[b][q] if "failure" not in E[a] and "failure" not in E[b]
                                               else None)
                             for a, b in (("learned", "pair_S53"), ("learned", "SH"), ("gm", "pair_S53"),
                                          ("learned", "gm"), ("learned", "pair"))})
        out.append(res)
    return out


def fmt(v):
    return "-" if v is None else f"{v:.3f}"


def markdown(summary):
    L = ["# X3 ceilings: summary", "",
         "Ratios are ceiling / per-case pair (u, p, d, H1) and ceiling / L2 floor (u, p); geometric means are paired",
         "over the cases of each group. Failed units: " + str(summary["failures"]), ""]
    for by in ("n", "nu"):
        L += [f"## Geometric means by {'mesh' if by == 'n' else 'viscosity'}", "",
              f"| set | variant | label | {by} | cases | u/pair | p/pair | d/pair | H1/pair | u/floor | p/floor |",
              "|" + "---|" * 11]
        L += [f"| {g['set']} | {g['variant']} | {g['label']} | {g[by]} | {g['cases']} | " +
              " | ".join(fmt(g["pair"][q]) for q in Q) + " | " + " | ".join(fmt(g["floor"][q]) for q in QF) + " |"
              for g in summary["by_" + by]]
        L.append("")
    L += ["## Per case", "", "| set | variant | label | flow | nu | mesh | u/pair | p/pair | d/pair | H1/pair | "
                             "u/floor | p/floor | iterations | message |", "|" + "---|" * 14]
    for x in summary["rows"]:
        if x["label"] not in FINAL | {"learned", "gm"}:
            continue
        if x["ratios"] is None:
            L.append(f"| {x['set']} | {x['variant']} | {x['label']} | {x['flow']} | {x['nu']} | {x['n']} | failed: "
                     f"{x['failure']} |" + " |" * 7)
            continue
        R = x["ratios"]
        L.append(f"| {x['set']} | {x['variant']} | {x['label']} | {x['flow']} | {x['nu']} | {x['n']} | " +
                 " | ".join(fmt(R["pair"][q]) for q in Q) + " | " + " | ".join(fmt(R["floor"][q]) for q in QF) +
                 f" | {x['iterations'] if x['iterations'] is not None else '-'} | {(x['message'] or '-')[:40]} |")
    if summary["perm3d"]:
        L += ["", "## perm3d: the S53 ridge field among its cell permutations", "",
              "rank 1 = lower error than every permutation; z of the log error against the permutation distribution.",
              "", "| flow | mesh | perms | q | rank | z | learned/perm gm | learned/S53 pair | learned/SH | gm/S53 pair |"
                  " learned/gm | learned/pair |", "|" + "---|" * 12]
        for p in summary["perm3d"]:
            if "failure" in p:
                L.append(f"| {p['flow']} | {p['n']} | {p['permutations']} | failed: {p['failure']} |" + " |" * 8)
                continue
            for q in Q:
                s = p[q]
                L.append(f"| {p['flow']} | {p['n']} | {p['permutations']} | {q} | {s['rank']} | {fmt(s['z'])} | " +
                         " | ".join(fmt(s[k]) for k in ("learned_over_perm_gm", "learned_over_pair_S53",
                                                        "learned_over_SH", "gm_over_pair_S53", "learned_over_gm",
                                                        "learned_over_pair")) + " |")
    return "\n".join(L) + "\n"


def main(out):
    rows, failures, perm = [], [], []
    for which in ("2d", "3d", "perm3d"):
        path = out / f"{which}.jsonl"
        if not path.exists():
            continue
        recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        failures += [dict(set=which, key=r["key"], failure=r["failure"]) for r in recs if "failure" in r]
        ok = [r for r in recs if "failure" not in r and "scored" in r]
        if which == "perm3d":
            perm = permutation(recs)
            rows += [row(which, "perm", e, r) for r in ok for e in r["scored"] if e["label"] in ("learned", "gm")]
            continue
        mine = [row(which, base(r), e, r) for r in ok for e in r["scored"]]
        rows += mine + derived(mine, recs)
    summary = dict(failures=len(failures), failed_units=failures, by_n=gmeans(rows, "n"), by_nu=gmeans(rows, "nu"),
                   perm3d=perm, rows=rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "summary.md").write_text(markdown(summary))
    print(f"{len(rows)} rows, {len(failures)} failed units, {len(perm)} permutation positions -> {out}/summary.*")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
