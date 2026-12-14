"""Figure of Section 7 ("Price"): cost of one solve and of the rule pipeline, work-precision curves and the
break-even comparison.

Data: verification/headroom/results/price_values.json written by scripts/make_price_tex.py (run it first), so that
the figure and the text use the same numbers.
  (a) median wall time of one solve (uniform pair, procedure a) and of the warm (b) and cold (c) rule pipelines
      against the number of free unknowns, two dimensions (solid) and three dimensions (dashed); bars: min-max over
      the five repetitions; labels: exponent gamma fitted over all timed meshes of one solve;
  (b) pressure error against time on smooth flows (rule-test group i): geometric means over the flow-viscosity
      units of e_p at n = 16, 32, 48 for SH, coth, the family pair and R4 (warm and cold pipeline); times are the
      cost model of the timing ladder (one solve: a; R4: b or c; n = 48 interpolated); dotted: the equal-error and
      equal-time constructions at the SH point of n = 48;
  (c) pressure only: same-mesh error ratio (paired geometric mean by group and mesh) of R3 and R4 to the family
      pair (solid bars) and to coth (dashed) against the break-even ratio rho* (marker at the warm value, bar to the
      cold value; large markers group i, small group ii); pay counts printed in the panel.
Usage: python3 scripts/plot_price.py [--values FILE] [--png preview.png]
Output: figures/elev_20261213/price.pdf
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "figures" / "elev_20261213" / "price.pdf"
PROC = {"a": dict(marker="o", mfc=fs.DARK_GREY, label="one solve"),
        "b": dict(marker="^", mfc=fs.DARK_GREY, label="pipeline, warm"),
        "c": dict(marker="^", mfc="white", label="pipeline, cold")}
DIM_LS = {"2d": "-", "3d": (0, (4, 2))}
VEL = dict(color=fs.GREY, mec=fs.DARK_GREY, mfc="white")


def logfmt(ax, axis, ticks):
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def panel_a(ax, V):
    for s in ("2d", "3d"):
        M = V["timing"][s]["medians"]
        for p in ("a", "b", "c"):
            ks = sorted((k for k in M if k.startswith(p + "/")), key=lambda k: int(k.split("/")[1]))
            N = np.array([M[k]["N"] for k in ks], float)
            t = np.array([M[k]["t"] for k in ks])
            lo = np.array([M[k]["lo"] for k in ks])
            hi = np.array([M[k]["hi"] for k in ks])
            st = PROC[p]
            ax.errorbar(N, t, yerr=[t - lo, hi - t], color=fs.DARK_GREY, ls=DIM_LS[s], lw=0.9, marker=st["marker"],
                        ms=3.6, mfc=st["mfc"], mec=fs.DARK_GREY, mew=0.8, elinewidth=0.6, capsize=0, zorder=3)
        g = V["timing"][s]["gamma_all"]
        lab = ("2D" if s == "2d" else "3D") + rf": $\gamma={g:.2f}$"
        if s == "3d":
            fs.tag(ax, lab, x=0.04, y=0.93, ha="left", va="top")
        else:
            fs.tag(ax, lab, x=0.96, y=0.05, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    logfmt(ax, "x", [1e3, 1e4, 1e5])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e3: "$10^3$", 1e4: "$10^4$", 1e5: "$10^5$"}.get(v, "")))
    logfmt(ax, "y", [0.1, 1, 10, 100])
    ax.set_xlabel("free unknowns $N$")
    ax.set_ylabel("wall time (s)")


def panel_b(ax, V):
    R = V["rule_tests"]
    C = R["curves"]["i"]
    T = {p: {int(n): t for n, t in R["times_model"][p].items()} for p in ("a", "b", "c")}
    ns = (16, 32, 48)
    for A, nm in (("SH", "SH"), ("coth", "coth"), ("family_pair", "family pair")):
        ax.plot([T["a"][n] for n in ns], [C[A][str(n)]["p"] for n in ns], **fs.line(nm, ms=3.8), zorder=4)
    ax.plot([T["b"][n] for n in ns], [C["R4"][str(n)]["p"] for n in ns], **fs.line("R4", ms=3.8), zorder=5)
    ax.plot([T["c"][n] for n in ns], [C["R4"][str(n)]["p"] for n in ns],
            **fs.line("R4", ms=3.0, ls=(0, (5, 2)), lw=0.9), zorder=5)
    # constructions at the SH point of n = 48 against the warm R4 curve (both inside the R4 ladder)
    tb, eb = T["a"][48], C["SH"]["48"]["p"]
    lt = np.log([T["b"][n] for n in ns])
    le = np.log([C["R4"][str(n)]["p"] for n in ns])
    assert le[-1] <= np.log(eb) <= le[0] and lt[0] <= np.log(tb) <= lt[-1]
    t_eq = float(np.exp(np.interp(-np.log(eb), -le, lt)))
    e_eq = float(np.exp(np.interp(np.log(tb), lt, le)))
    kw = dict(color=fs.DARK_GREY, lw=0.8, ls=(0, (2, 1.5)), zorder=2)
    ax.plot([tb, t_eq], [eb, eb], **kw)
    ax.plot([tb, tb], [eb, e_eq], **kw)
    fs.annotate(ax, np.sqrt(tb * t_eq), eb, "equal error", dx_pt=0, dy_pt=5, ha="center", va="bottom")
    fs.annotate(ax, tb, np.sqrt(eb * e_eq), "equal\ntime", dx_pt=3, dy_pt=0, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    logfmt(ax, "x", [0.1, 0.3, 1, 3])
    ax.set_xlabel("wall time (s)")
    ax.set_ylabel(r"$e_p$ (smooth flows)")
    yt = [t for t in (2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2)]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def panel_c(ax, V):
    """Pressure only (no velocity contrast passes either threshold). Marker: warm ratio, bar to the cold one;
    large markers group (i), small group (ii); solid bars against the family pair, dashed against coth."""
    R = V["rule_tests"]
    rho, be = R["rho"], R["breakeven"]
    q = "p"
    for rule in ("R3", "R4"):
        col = fs.METHODS[rule]["color"]
        for g, ms in (("i", 4.4), ("ii", 3.0)):
            for B, ls in (("family_pair", "-"), ("coth", (0, (2.5, 1.5)))):
                for n in (16, 32, 48):
                    y = rho[f"{g}|{rule}|{B}|{q}|{n}"]["gm"]
                    xw = be[f"{g}|{B}|{q}|{n}|b"]
                    xc = be[f"{g}|{B}|{q}|{n}|c"]
                    ax.plot([xc, xw], [y, y], color=col, lw=0.8, ls=ls, zorder=2)
                    ax.plot([xw], [y], **fs.marker(rule, ms=ms), zorder=4)
    lo, hi = 0.33, 1.3
    ax.plot([lo, hi], [lo, hi], color=fs.PARITY_GREY, ls=(0, (1, 1.5)), lw=0.8, zorder=0.5)
    fs.parity(ax, 1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, 0.85)
    ax.set_ylim(0.40, 1.75)
    logfmt(ax, "x", [0.4, 0.5, 0.6, 0.8])
    logfmt(ax, "y", [0.5, 0.6, 0.8, 1])
    ax.set_xlabel(r"break-even ratio $\rho^\ast$")
    ax.set_ylabel(r"same-mesh ratio $\rho$, pressure")
    m = V["macros"]
    txt = (f"below the threshold, of {m['PrPaysRfourPOf']['value']}:\n"
           f"R4 {m['PrPaysRfourPWarm']['value']} warm, {m['PrPaysRfourPCold']['value']} cold\n"
           f"R3 {m['PrPaysRthreePWarm']['value']} warm, {m['PrPaysRthreePCold']['value']} cold")
    fs.tag(ax, txt, x=0.04, y=0.96, ha="left", va="top")
    fs.tag(ax, "pays", x=0.97, y=0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", type=pathlib.Path,
                    default=ROOT / "verification" / "headroom" / "results" / "price_values.json")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--png", type=pathlib.Path)
    a = ap.parse_args()
    V = json.load(open(a.values))
    fig, axs = plt.subplots(1, 3, figsize=(fs.FULL, 2.55))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.78, wspace=0.42)
    panel_a(axs[0], V)
    panel_b(axs[1], V)
    panel_c(axs[2], V)
    for ax, l in zip(axs, "abc"):
        fs.panel_label(ax, l)
    h1 = [fs.handle("SH", with_line=True), fs.handle("coth", with_line=True),
          fs.handle("family pair", with_line=True), fs.handle("R3"),
          fs.handle("R4", label="R4, warm", with_line=True),
          Line2D([], [], label="R4, cold", **fs.line("R4", ms=3.0, ls=(0, (5, 2)), lw=0.9))]
    h2 = [Line2D([], [], color=fs.DARK_GREY, lw=0.9, marker=PROC[p]["marker"], ms=3.6, mfc=PROC[p]["mfc"],
                 mec=fs.DARK_GREY, label=PROC[p]["label"]) for p in ("a", "b", "c")]
    h2 += [Line2D([], [], color=fs.DARK_GREY, lw=0.9, ls=DIM_LS["2d"], label="2D"),
           Line2D([], [], color=fs.DARK_GREY, lw=0.9, ls=DIM_LS["3d"], label="3D")]
    fs.top_legend(fig, h1, y=1.0)
    fs.top_legend(fig, h2, y=0.925)
    fs.save(fig, a.out)
    if a.png:
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(a.out), str(a.png.with_suffix(""))],
                       check=True)
    print(a.out)


if __name__ == "__main__":
    main()
