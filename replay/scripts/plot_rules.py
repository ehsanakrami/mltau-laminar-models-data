"""Figure of Section 6.3: deployed rules on flows they were not fitted on, their controls, learning curve and cavity.

Data (the records read by scripts/make_placement_tex.py):
  (a), (b) two-dimensional rule tests: per test case the ratio of the pressure (a) and velocity (b) error of each rule
      R1-R4 to that of the family pair, by test group (i smooth flows, ii wall-layer flows, iii stretched cells); next
      to each rule its casewise geometric-mean replacement (open squares) and the geometric mean over the five
      permutations of its field on the same case (crosses); the per-case pair (open diamonds) first in each group;
      bars: paired geometric means over the group;
  (c) learning curve of R3: paired geometric mean of e_p (filled, full lines) and e_u (open, dashed) relative to the
      family pair against the number of training flows (quarter, half, all), one line per test group;
  (d) cavity (two dimensions, nothing fitted on it): paired geometric means over the nine cases of e_p (filled) and
      e_u (open) relative to the family pair, against the coth reference (the ST reference gives the same values to
      the digits shown, see the generated table of Supplement S16).
Usage: python3 scripts/plot_rules.py [--res DIR] [--png preview.png]
Output: figures/elev_20261213/rules_test.pdf
"""
import argparse
import math
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
import make_placement_tex as mp  # noqa: E402

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "figures" / "elev_20261213" / "rules_test.pdf"
RULES = ("R1", "R2", "R3", "R4")
UNIF = fs.marker("casewise-uniform", ms=3.4)
PERM = fs.marker("permutation control", ms=3.0, mew=0.7)
CASE = fs.marker("per-case pair", ms=3.4)
FROZEN = fs.marker("rule, input frozen", ms=3.6)


def logaxis(ax, ticks):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def strip(ax, T, q, rng, PH=None):
    x0 = 0
    centers = []
    for g in ("i", "ii", "iii"):
        S = [r for r in T if r["group"] == g]
        fam = [r["arms"]["family_pair"][q] for r in S]
        # per-case pair
        v = [r["arms"]["percase_pair"][q] / f for r, f in zip(S, fam)]
        jit = rng.uniform(-0.08, 0.08, len(v))
        ax.plot(x0 + jit, v, **CASE, alpha=0.9, zorder=3)
        fs.gm_marker(ax, x0, mp.gm(v), "per-case pair", orientation="h", size=11)
        pos = [x0]
        for k, rule in enumerate(RULES):
            x = x0 + 1 + k
            pos.append(x)
            v = [r["arms"][rule][q] / f for r, f in zip(S, fam)]
            vg = [r["arms"][f"{rule}/gm"][q] / f for r, f in zip(S, fam)]
            vp = [mp.gm([r["arms"][f"{rule}/perm{j}"][q] for j in range(5)]) / f for r, f in zip(S, fam)]
            jit = rng.uniform(-0.06, 0.06, len(v))
            ax.plot(x - 0.27 + jit, vp, **PERM, zorder=2)
            ax.plot(x + jit, v, **fs.marker(rule, ms=3.6), zorder=4)
            ax.plot(x + 0.27 + jit, vg, **UNIF, zorder=3)
            fs.gm_marker(ax, x, mp.gm(v), rule, orientation="h", size=11)
            if g == "iii" and PH:
                vf = [PH[r["key"]]["arms"][rule][q] / f for r, f in zip(S, fam) if r["key"] in PH]
                ax.plot(x + 0.13 + jit[:len(vf)], vf, **FROZEN, zorder=5)
                fs.gm_marker(ax, x + 0.13, mp.gm(vf), None, orientation="h", size=8, color=fs.DARK_GREY)
            fs.gm_marker(ax, x + 0.27, mp.gm(vg), "casewise-uniform", orientation="h", size=8)
            fs.gm_marker(ax, x - 0.27, mp.gm(vp), "permutation control", orientation="h", size=8)
        centers.append((np.mean(pos), g, len(S)))
        if g != "iii":
            ax.axvline(x0 + 4.65, color=fs.LIGHT_GREY, lw=0.8, zorder=0)
        x0 += 5.3
    fs.parity(ax)
    ticks, labs = [], []
    x0 = 0
    for g in ("i", "ii", "iii"):
        ticks += [x0 + k for k in range(5)]
        labs += ["pair", *RULES]
        x0 += 5.3
    ax.set_xticks(ticks)
    ax.set_xticklabels(labs, fontsize=7)
    ax.tick_params(axis="x", pad=1.5, length=2)
    for c, g, n in centers:
        ax.text(c, 1.0, f"({g}), {n} cases", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
    ax.set_xlim(-0.6, x0 - 0.7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=pathlib.Path, default=ROOT / "verification" / "headroom" / "results")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--png", type=pathlib.Path)
    a = ap.parse_args()
    T, _ = mp.read_jsonl(a.res / "x4" / "2d" / "test.jsonl")
    fit = {r["key"]: r for r in mp.read_jsonl(a.res / "x4" / "2d" / "fit.jsonl")[0]}
    C7 = [r for r in mp.read_jsonl(a.res / "x7" / "2d" / "test.jsonl")[0] if r.get("kind") == "case"]
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=fs.size(1.0, 4.75))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.15, 1], left=0.075, right=0.99, bottom=0.085, top=0.875,
                          wspace=0.27, hspace=0.42)
    axp, axu = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    axl, axc = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    PH = {r["key"]: r for r in mp.read_jsonl(a.res / "x4" / "2d" / "posthoc_frozen_input.jsonl")[0] if r.get("arms")}
    strip(axp, T, "p", rng, PH)
    logaxis(axp, [0.2, 0.3, 0.5, 0.7, 1, 2, 3, 5, 10, 20])
    axp.set_ylabel("pressure error / family pair")
    axp.set_ylim(top=32)
    strip(axu, T, "u", rng, PH)
    logaxis(axu, [0.5, 0.7, 1, 1.5, 2, 3, 5])
    axu.set_ylabel("velocity error / family pair")
    # (c) learning curve of R3
    sub = [("R3_quarter", fit["R3_quarter"]["flows"]), ("R3_half", fit["R3_half"]["flows"]), ("R3", fit["R3"]["flows"])]
    R3C = fs.METHODS["R3"]["color"]                     # the curve is R3's: its colour; groups by marker
    gst = {"i": dict(color=R3C, marker="o"), "ii": dict(color=R3C, marker="s"), "iii": dict(color=R3C, marker="^")}
    for g, st in gst.items():
        S = [r for r in T if r["group"] == g]
        xs = [f for _, f in sub]
        yp = [mp.gm([r["arms"][k]["p"] / r["arms"]["family_pair"]["p"] for r in S]) for k, _ in sub]
        yu = [mp.gm([r["arms"][k]["u"] / r["arms"]["family_pair"]["u"] for r in S]) for k, _ in sub]
        axl.plot(xs, yp, color=st["color"], marker=st["marker"], ms=4, lw=1.0, mfc=st["color"], mec=st["color"])
        axl.plot(xs, yu, color=st["color"], marker=st["marker"], ms=4, lw=0.9, ls=(0, (3, 1.5)), mfc="white",
                 mec=st["color"])
    axl.set_xscale("log", base=2)
    axl.set_xticks([f for _, f in sub])
    axl.set_xticklabels([str(f) for _, f in sub])
    axl.set_xlim(14, 90)
    axl.set_ylim(top=15)
    logaxis(axl, [0.5, 0.7, 1, 1.5, 2, 3, 5, 10])
    fs.parity(axl)
    axl.set_xlabel("training flows of R3", labelpad=1)
    axl.set_ylabel("error / family pair")
    # key in the caption: circles, squares, triangles = groups (i), (ii), (iii); solid filled = pressure, dashed open = velocity
    # (d) cavity
    arms = [("SH", "SH"), ("ST", "ST"), ("metric", "metric"), ("coth", "coth"), ("percase_pair@coth", "per-case pair"),
            ("R1", "R1"), ("R2", "R2"), ("R3", "R3"), ("R4", "R4")]
    style = {"percase_pair@coth": "per-case pair"}

    def ex(r, a, q):
        return r["arms"][a]["vs"]["coth"]["exact"][q]
    for i, (arm, lab) in enumerate(arms):
        nm = style.get(arm, arm)
        for q, dx, fill in (("p", -0.14, True), ("u", 0.14, False)):
            v = [ex(r, arm, q) / ex(r, "family_pair", q) for r in C7]
            kw = fs.marker(nm, ms=4.2)
            axc.plot(i + dx, mp.gm(v), **kw, zorder=3)
        if arm in RULES:
            for q, dx in (("p", -0.14), ("u", 0.14)):
                vg = [ex(r, f"{arm}/gm", q) / ex(r, "family_pair", q) for r in C7]
                axc.plot(i + dx, mp.gm(vg), **dict(UNIF, ms=3.0), zorder=2)
    fs.parity(axc)
    logaxis(axc, [0.3, 0.5, 0.7, 1, 1.5, 2, 3])
    axc.set_xticks(range(len(arms)))
    axc.set_xticklabels([("" if i % 2 == 0 else "\n") + lab.replace("per-case pair", "pair")
                         for i, (_, lab) in enumerate(arms)], fontsize=7)
    axc.tick_params(axis="x", pad=1.5, length=2)
    axc.set_xlim(-0.6, len(arms) - 0.4)
    axc.set_ylabel("error / family pair")
    axc.set_ylim(0.65, 3.6)
    axc.text(0.98, 0.97, f"cavity, {len(C7)} cases", transform=axc.transAxes, ha="right", va="top", fontsize=7)
    for ax, let in zip((axp, axl, axu, axc), "acbd"):
        fs.panel_label(ax, let)
    hs = [Line2D([], [], label="rule (R1--R4)", **fs.marker("R3", ms=3.6)),
          Line2D([], [], label="uniform replacement", **UNIF),
          Line2D([], [], label="permutations (mean of 5)", **PERM),
          Line2D([], [], label="per-case pair (ceiling)", **CASE),
          Line2D([], [], label="input frozen (post hoc)", **FROZEN),
          fs.gm_handle("geometric mean", orientation="h")]
    fs.top_legend(fig, hs[:4], y=1.0)
    fs.top_legend(fig, hs[4:], y=0.965)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fs.save(fig, a.out)
    if a.png:
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(a.out), str(a.png.with_suffix(""))],
                       check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
