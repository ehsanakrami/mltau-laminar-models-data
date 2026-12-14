"""LaTeX tables of the wall-row checks from the records (written to data/elev_20261213 of the manuscript tree).

  wall_rows.tex        continuity rows of the interpolant against the leading term (complete; supplement)
  wall_orders.tex      pressure convergence with the grad-div term off (complete longtable; supplement)
  wall_orders_main.tex compact selection for the article

usage: python tables.py [OUTDIR]       (default: ../../../data/elev_20261213 relative to this directory)
"""
import json
import math
import pathlib
import sys

import numpy as np

from common import HERE, RECORDS

OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[2] / "data" / "elev_20261213"
SHORT = {"S2": "S", "P2": "P", "S3": "S", "P3": "P", "T2": "T", "K2": "K"}
FLOW = {"S2": "S", "P2": "P", "S3": "S", "P3": "P", "T2": "sinusoidal through-flow", "K2": "Kovasznay"}


def load(name):
    return [json.loads(l) for l in open(RECORDS / name) if l.strip() and '"failure"' not in l]


def frac(c):
    for num, den in ((1, 3), (1, 12), (4, 3), (16, 3), (1, 48), (1, 4), (1, 16)):
        if abs(c - num / den) < 1e-5:
            return r"\tfrac{%d}{%d}" % (num, den)
    return "%g" % c


def order(v, n):
    return math.log(v[-2] / v[-1]) / math.log(n[-1] / n[-2])


def sci(x, digits=1):
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return r"$%.*f\times10^{%d}$" % (digits, m, e)


# --------------------------------------------------------------------------------------------- rows table
def rows_table():
    recs = load("rows_noslip2d.jsonl") + load("rows_stretch2d.jsonl") + load("rows_through2d.jsonl") + load("rows_3d.jsonl")
    groups = {}
    for r in recs:
        k = (r["flow"], r["nu"], r["setting"], round(r["c"], 6), r.get("consistent", False),
             round(r["grid"][0] / r["grid"][-1], 6))
        groups.setdefault(k, []).append(r)
    order_keys = []
    for k in groups:
        flow, nu, setting, c, cons, ar = k
        d = 3 if flow.endswith("3") else 2
        order_keys.append((d, ar != 1, flow in ("T2", "K2"), ["S2", "P2", "T2", "K2", "S3", "P3"].index(flow), -nu,
                           setting != "frozen", cons, c, k))        # the records call the fixed parameter "frozen"
    lines = []
    last_head = None
    for *_, k in sorted(order_keys):
        flow, nu, setting, c, cons, ar = k
        g = sorted(groups[k], key=lambda r: r["grid"][-1])
        n = [r["grid"][-1] for r in g]
        d = len(g[0]["grid"])
        head = (d, ar != 1, flow in ("T2", "K2"))
        if head != last_head:
            title = {(2, False, False): "two dimensions, square cells, no-slip walls, $n=16$--$128$",
                     (2, True, False): r"two dimensions, cells of aspect ratio 4, no-slip walls, "
                                       r"$32\times8$--$128\times32$",
                     (2, False, True): "two dimensions, square cells, through-flow data, $n=16$--$128$",
                     (3, False, False): "three dimensions, cubic cells, no-slip walls, $n=8$--$24$"}[head]
            if lines:
                lines.append(r"\midrule")
            lines.append(r"\multicolumn{8}{@{}l}{\emph{%s}}\\" % title)
            last_head = head
        a = g[-1]["alpha_range"]
        if abs(a[1] - a[0]) < 5e-4:
            alpha = "$%.3f$" % a[0]
        elif ar != 1:
            alpha = "$%.3f$, $%.3f$" % (a[1], a[0])          # walls normal to x, to y
        else:
            alpha = "$%.3f$--$%.3f$" % (a[0], a[1])
        law = ("fixed" if setting == "frozen" else "SH") + (", visc." if cons else "")
        lead = [r["max_lead"] for r in g]
        zero = max(lead) < 1e-12
        o_lead = "--" if zero else "%.2f" % order(lead, n)
        o_dev = "%.2f" % order([r["abs_max"] for r in g], n)
        rel = "--" if zero else sci(g[-1]["rel_max"])
        o_int = "%.2f" % order([r["interior_max"] for r in g], n)
        o_ec = "%.2f" % order([r["edge_corner_max"] for r in g], n)
        lines.append("%s & %g & %s & %s & %s & %s & %s & %s & %s\\\\" % (
            SHORT[flow], nu, law, alpha, o_lead, o_dev, rel, o_int, o_ec))
    lines = [l.replace(r"\multicolumn{8}", r"\multicolumn{9}") for l in lines]
    body = "\n".join(lines)
    return (r"""\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llllccccc@{}}
\toprule
flow & $\nu$ & law & $\alpha$ & \makecell{order of\\ $\max\lvert\rho_W\rvert$} & \makecell{order of wall\\ deviation} &
\makecell{relative\\ deviation} & \makecell{interior\\ order} & \makecell{edge/corner\\ order}\\
\midrule
""" + body + "\n" + r"""\bottomrule
\end{tabular}
""")


# --------------------------------------------------------------------------------------------- orders table
def summary(g):
    g = sorted(g, key=lambda r: r["grid"][-1])
    n = [r["grid"][-1] for r in g]
    ep = [r["e_p"] for r in g]
    eu = [r["e_u"] for r in g]
    return dict(op=order(ep, n), ratio=ep[-1] / g[-1]["floor_p"], wall=g[-1]["wall_share"], ou=order(eu, n),
                n=n, grid=g[-1]["grid"])


def tensor_summary(g):
    g = sorted(g, key=lambda r: r["grid"][-1])
    n = [r["grid"][-1] for r in g]
    eu = [r["e_u"] for r in g]
    return dict(op=g[-1]["order"], ratio=g[-1]["ratio"], wall=g[-1]["wall_share"], ou=order(eu, n), n=n,
                grid=g[-1]["grid"])


def conv_groups(*files):
    out = {}
    for f in files:
        for r in load(f):
            k = (r["flow"], r["nu"], r["spec"], json.dumps(r["law"], sort_keys=True), round(r["c"], 6),
                 round(r["grid"][0] / r["grid"][-1], 6))
            out.setdefault(k, []).append(r)
    return out


def alpha_scalar(c, grid, directional=False):
    """Wall coefficients (alpha on the walls normal to x, alpha on the walls normal to y) of the SH law in its
    diffusive limit with multiplier c on the unit square."""
    h = np.array([1 / g for g in grid])
    gg = h ** -2. if directional else np.full(len(h), np.prod(h) ** (-2 / len(h)))
    T = 1 / (4 * np.sqrt(np.mean(gg * gg)))            # nu = 1
    return [c * T / hi ** 2 for hi in h]


def fmt_alpha(a):
    f = lambda v: ("%.3f" % v) if v >= 0.01 else ("%.2g" % v)
    if abs(a[0] - a[-1]) < 5e-4 * max(a):
        return f(a[0])
    return "%s, %s" % (f(a[0]), f(a[1]))


def row(case, param, alpha, s, fmt="%.2f"):
    ratio = ("%.1f" % s["ratio"]) if s["ratio"] >= 10 else ("%.2f" % s["ratio"])
    wall = "%.2f" % s["wall"]
    return "%s & %s & %s & %.2f & %s & %s & %.2f\\\\" % (case, param, alpha, s["op"], ratio, wall, s["ou"])


ORD_HEAD = r"""case & parameter & $\alpha$ & \makecell{order\\ of $e_p$} & $e_p/\underline{e}_p$ & \makecell{wall\\ share} & \makecell{order\\ of $e_u$}\\"""


def orders_full():
    G = conv_groups("convergence_S2.jsonl", "convergence_P2.jsonl", "convergence_3d.jsonl", "convergence_A4.jsonl",
                    "convergence_A16.jsonl", "convergence_T.jsonl", "convergence_Tfix.jsonl", "convergence_Kfix.jsonl")
    T = {}
    for f in ("tensor_stretch.jsonl", "tensor_through.jsonl"):
        for r in load(f):
            T.setdefault((r["flow"], r["setting"]), []).append(r)
    L = []

    def section(title):
        if L:
            L.append(r"\midrule")
        L.append(r"\multicolumn{7}{@{}l}{\emph{%s}}\\" % title)

    section(r"square cells, no-slip walls, uniform multiplier $c_M$ (SH law)")
    for flow in ("S2", "P2", "S3", "P3"):
        nus = sorted({k[1] for k in G if k[0] == flow}, reverse=True)
        for nu in nus:
            ks = sorted((k for k in G if k[0] == flow and k[1] == nu and k[2] == "uniform" and k[3] == "{}"
                         and k[5] == 1.0), key=lambda k: k[4])
            for k in ks:
                c = k[4]
                s = summary(G[k])
                d = len(s["grid"])
                case = "%dD %s, $\\nu=%g$, $n=%d$" % (d, FLOW[flow], nu, s["grid"][0])
                L.append(row(case, "$c_M=%s$" % frac(c), "%.3f" % (c / 4), s))
    section(r"stretched cells, no-slip walls ($\alpha$ on the walls normal to $x$ and to $y$)")
    for flow in ("S2", "P2"):
        for ar in (4.0, 16.0):
            A = int(round(ar))
            for spec, law, lab in (("uniform", "{}", "SH, scalar length"), ("uniform", '{"directional": true}',
                                                                              "SH, directional lengths"),
                                   ("wallnormal", "{}", r"first layer $\alpha=\tfrac1{12}$")):
                ks = sorted([k for k in G if k[0] == flow and k[2] == spec and k[3] == law and k[5] == ar],
                            key=lambda k: k[4])
                for k in ks:
                    s = summary(G[k])
                    case = "2D %s, %d:1, %d$\\times$%d" % (FLOW[flow], A, s["grid"][0], s["grid"][1])
                    if spec == "wallnormal":
                        alpha = "0.083"
                        param = lab + (", inside $c_M=%s$" % frac(k[4]))
                    else:
                        alpha = fmt_alpha(alpha_scalar(k[4], s["grid"], law != "{}"))
                        param = lab + ", $c_M=%s$" % frac(k[4])
                    L.append(row(case, param, alpha, s))
            key = (flow, "diagonal tensor, aspect %d" % A)
            if key in T:
                s = tensor_summary(T[key])
                case = "2D %s, %d:1, %d$\\times$%d" % (FLOW[flow], A, s["grid"][0], s["grid"][1])
                L.append(row(case, r"diagonal tensor $\tau_{ii}=h_i^2/(12\nu)$", "0.083", s))
    section("through-flow data")
    for flow, nu in (("T2", 0.2), ("K2", 0.1)):
        # the discrete boundary flux of the interpolated Kovasznay data vanishes: its corrected runs are identical
        specs = ("uniform", "alphastar") + (("uniform+fixflux", "alphastar+fixflux") if flow == "T2" else ())
        for spec in specs:
            ks = sorted([k for k in G if k[0] == flow and k[2] == spec], key=lambda k: k[4])
            for k in ks:
                s = summary(G[k])
                data = "zero flux" if "fixflux" in spec else "interpolated"
                case = "%s, $\\nu=%g$, %s, $n=%d$" % ({"T2": "T", "K2": "K"}[flow], nu, data, s["grid"][0])
                if spec.startswith("alphastar"):
                    param = r"first layer $\alpha^\star(\bm{x})$, inside $c_M=%s$" % frac(k[4])
                    alpha = r"$\alpha^\star$"
                else:
                    param = "$c_M=%s$" % frac(k[4])
                    alpha = "%.3f" % (k[4] / 4)
                L.append(row(case, param, alpha, s))
        if flow == "T2":
            key = ("T2", "per-wall tensor, zero flux")
            s = tensor_summary(T[key])
            case = "T, $\\nu=0.2$, zero flux, $n=%d$" % s["grid"][0]
            L.append(row(case, r"diagonal tensor $\tau_{ii}=\alpha^\star_ih^2/\nu$", "0.051, 0.033", s))
    body = "\n".join(L)
    return body


def orders_main():
    G = conv_groups("convergence_S2.jsonl", "convergence_P2.jsonl", "convergence_3d.jsonl", "convergence_A4.jsonl",
                    "convergence_Tfix.jsonl", "convergence_T.jsonl")
    T = {}
    for f in ("tensor_stretch.jsonl", "tensor_through.jsonl"):
        for r in load(f):
            T.setdefault((r["flow"], r["setting"]), []).append(r)

    def get(flow, nu, spec, c, ar=1.0, law="{}"):
        k = next(k for k in G if k[0] == flow and k[1] == nu and k[2] == spec and abs(k[4] - c) < 1e-6
                 and k[5] == ar and k[3] == law)
        return summary(G[k])

    def mrow(case, param, alpha, s):
        ratio = ("%.1f" % s["ratio"]) if s["ratio"] >= 10 else ("%.2f" % s["ratio"])
        return "%s & %s & %s & %.2f & %s & %.2f\\\\" % (case, param, alpha, s["op"], ratio, s["wall"])

    L = []
    for flow, nu, lab in (("S2", 0.2, "2D S, $\\nu=0.2$"), ("P2", 0.2, "2D P, $\\nu=0.2$"),
                          ("S2", 0.01, "2D S, $\\nu=0.01$"), ("S3", 0.16, "3D S, $\\nu=0.16$")):
        for c, p in ((1 / 3, r"$c_M=\tfrac13$"), (1.0, "$c_M=1$ (SH)")):
            L.append(mrow(lab, p, "%.3f" % (c / 4), get(flow, nu, "uniform", c)))
    # stretched 4:1, scalar law: best tested multiplier on the finest mesh
    best = min((get("S2", 0.2, "uniform", c, 4.0) | dict(c=c) for c in (1 / 12, 1 / 3, 1.0, 4 / 3)),
               key=lambda s: s["ratio"])
    L.append(r"\midrule")
    L.append(mrow("2D S, cells 4:1", r"SH, best $c_M$ tested ($%s$)" % frac(best["c"]),
                  fmt_alpha(alpha_scalar(best["c"], best["grid"])), best))
    L.append(mrow("2D S, cells 4:1", r"diagonal tensor", "0.083", tensor_summary(T[("S2", "diagonal tensor, aspect 4")])))
    L.append(r"\midrule")
    L.append(mrow("through-flow, interpolated", r"$c_M=\tfrac13$", "0.083", get("T2", 0.2, "uniform", 1 / 3)))
    bestT = min((get("T2", 0.2, "uniform+fixflux", c) | dict(c=c) for c in (0.13, 0.2, 1 / 3, 1.0)),
                key=lambda s: s["ratio"])
    L.append(mrow("through-flow, zero flux", r"best uniform $c_M$ ($%s$)" % frac(bestT["c"]),
                  "%.3f" % (bestT["c"] / 4), bestT))
    L.append(mrow("through-flow, zero flux", r"per-wall tensor ($\alpha^\star_i$)", "0.051, 0.033",
                  tensor_summary(T[("T2", "per-wall tensor, zero flux")])))
    return "\n".join(L)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hdr = "%% Generated by verification/headroom/lemma/tables.py from the records in verification/headroom/lemma/records.\n"
    (OUT / "wall_rows.tex").write_text(hdr + rows_table())
    full = orders_full()
    (OUT / "wall_orders.tex").write_text(hdr + r"""\setlength{\tabcolsep}{3.5pt}
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{4.0cm}>{\raggedright\arraybackslash}p{4.55cm}cccccc@{}}
\caption{Mean-free pressure error with the grad-div term off, every multiplier field computed. Order: between the two
finest meshes; $e_p/\underline{e}_p$: ratio to the best-approximation error and wall share: share of the squared
pressure error in the two cell layers next to the walls, both on the finest mesh (given in the first column);
order of $e_u$: velocity error between the two finest meshes. $\alpha$: wall coefficient in the diffusive limit.}
\label{tab:sup-wall-orders}\\
\toprule
""".replace("cccccc", "ccccc") + ORD_HEAD + r"""
\midrule
\endfirsthead
\toprule
""" + ORD_HEAD + r"""
\midrule
\endhead
\bottomrule
\endfoot
""" + full + "\n" + r"""\end{longtable}
""")
    (OUT / "wall_orders_main.tex").write_text(hdr + r"""\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llcccc@{}}
\toprule
case & parameter & $\alpha$ & \makecell{order\\ of $e_p$} & $e_p/\underline{e}_p$ & \makecell{wall\\ share}\\
\midrule
""" + orders_main() + "\n" + r"""\bottomrule
\end{tabular}
""")
    print("written to", OUT)
