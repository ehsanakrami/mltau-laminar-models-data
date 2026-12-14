"""Figure of Section 5.2: anisotropic cells (uniformly stretched and wall-graded meshes of the open study).

Data: the same record files as scripts/make_calibration_tex.py (its loader and file lists are reused):
  (a) per-case momentum multiplier c_M of the per-case pair on SH against the cell aspect ratio A on uniformly
      stretched meshes (one open diamond per case, edge orange: larger viscosity, grey: smaller), with the lines A/3
      (tau = h_max^2/(12 nu) in the diffusive limit), 1/(3A) (tau = h_min^2/(12 nu)) and the upper bound 4 of the box;
  (b) wall-graded meshes: pressure error of each untuned law relative to ST, geometric mean over the three flows and
      the four meshes of each (viscosity, grading) group, bars from the smallest to the largest case; open markers:
      the post hoc control arms (momentum parameter of a law with the continuity parameter of coth, or without
      grad-div term), geometric mean over the cases of the group present in the post hoc records;
  (c) wall-graded meshes: pressure error over the best-approximation error against cells per side, geometric mean
      over flows and gradings; filled markers and full lines: larger viscosity; open markers, thin lines: smaller one.
Usage: python3 scripts/plot_anisotropic.py [--res DIR] [--png preview.png]
Output: figures/elev_20261213/anisotropic.pdf and a value log verification/headroom/results/anisotropic_values.json
"""
import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
import make_calibration_tex as mc  # noqa: E402

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "figures" / "elev_20261213" / "anisotropic.pdf"
EDGE_COTH = fs.POSTHOC_EDGE["tau_C of coth"]
EDGE_ZERO = fs.POSTHOC_EDGE["tau_C = 0"]
VEDGE = (fs.METHODS["per-case pair"]["color"], fs.DARK_GREY)   # (a): open diamonds, edge by viscosity
DIRCOTH_FACE = "white"        # directional coth drawn hollow here, to tell it from coth without colour
LAWNAME = {"SH": "SH", "ST": "ST", "metric": "metric", "coth": "coth", "coth_dir": "directional coth", "WN": "WN"}


def style(name, line=False, ms=4.2, lw=1.1, **kw):
    """Method style of figstyle.METHODS (every law of this figure has an entry there)."""
    out = fs.line(name, ms=ms, lw=lw) if line else fs.marker(name, ms=ms)
    if name == "directional coth":
        out.update(mfc=DIRCOTH_FACE, mec=fs.METHODS["directional coth"]["edge"], mew=1.0)
    out.update(kw)
    return out


# post hoc arms: marker shape of the law that gives the momentum parameter, open, edge by continuity parameter
PH = {"ST_c": (fs.METHODS["ST"]["marker"], EDGE_COTH, r"ST, $\tau_{\mathrm{C}}$ of coth"),
      "WN_c": (fs.METHODS["WN"]["marker"], EDGE_COTH, r"WN, $\tau_{\mathrm{C}}$ of coth"),
      "ST_0": (fs.METHODS["ST"]["marker"], EDGE_ZERO, r"ST, $\tau_{\mathrm{C}}=0$"),
      "WN_0": (fs.METHODS["WN"]["marker"], EDGE_ZERO, r"WN, $\tau_{\mathrm{C}}=0$"),
      "coth_0": (fs.METHODS["coth"]["marker"], EDGE_ZERO, r"coth, $\tau_{\mathrm{C}}=0$")}


def ph_style(k, ms=4.6):
    m, e, _ = PH[k]
    return dict(marker=m, ls="none", ms=ms, mfc="white", mec=e, mew=0.9, color=e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=pathlib.Path, default=mc.H / "results")
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    files = {k: mc.find_files(a.res, v) for k, v in mc.CANDIDATES.items()}
    xs, _, _ = mc.load(files["x1_str"])
    x8, _, _ = mc.load(files["x8"])
    ph, _, _ = mc.load(files["x8ph"])
    log = {}

    fig = plt.figure(figsize=(fs.FULL, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.75, 1.05], wspace=0.42, left=0.07, right=0.99, bottom=0.165,
                          top=0.775)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # ---------------------------------------------------------------- (a) stretched cells
    rows = []
    for r in xs:
        c = mc.arm(r, "cal_SH")
        if c and "pair" in c:
            rows.append((r["grid"][0] / r["grid"][1], r["nu"], c["pair"][0], r["flow"][0] == "layer", r["grid"][1]))
    nus = sorted({x[1] for x in rows}, reverse=True)
    As = sorted({x[0] for x in rows})
    AA = np.geomspace(As[0] / 1.6, As[-1] * 1.6, 50)
    ax_a.plot(AA, AA / 3, color=fs.DARK_GREY, lw=0.9, zorder=1)
    ax_a.plot(AA, 1 / (3 * AA), color=fs.DARK_GREY, lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax_a.axhline(mc.UPPER, color=fs.PARITY_GREY, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    base = fs.METHODS["per-case pair"]
    for A in As:
        for j, nu in enumerate(nus):
            pts = sorted([x for x in rows if x[0] == A and x[1] == nu], key=lambda x: (x[4], x[3]))
            k = len(pts)
            off = np.exp(np.linspace(-0.16, 0.16, k)) if k > 1 else [1.0]
            xx = [A * o * (1.0 if j == 0 else 1.0) for o in off]
            ax_a.plot(xx, [x[2] for x in pts], ls="none", marker=base["marker"], ms=4.2 if j == 0 else 3.6,
                      mfc="white", mec=VEDGE[j], mew=1.0 if j == 0 else 0.8, zorder=3 + j)
    log["a"] = [dict(A=x[0], nu=x[1], cM=x[2]) for x in rows]
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(As[0] / 1.7, As[-1] * 1.7)
    ax_a.set_ylim(0.012, 12)
    ax_a.set_xticks(As)
    ax_a.set_xticklabels([f"{A:g}" for A in As])
    ax_a.set_yticks([0.03, 0.1, 0.3, 1, 4])
    ax_a.set_yticklabels(["0.03", "0.1", "0.3", "1", "4"])
    ax_a.minorticks_off()
    ax_a.set_xlabel(r"cell aspect ratio $A$")
    ax_a.set_ylabel(r"per-case $c_M$ on SH")
    ax_a.text(As[-1] * 1.45, As[-1] / 3 * 1.25, r"$A/3$", ha="right", va="bottom", fontsize=7.5, color=fs.DARK_GREY)
    ax_a.text(As[-1] * 1.45, 1 / (3 * As[-1]) * 1.3, r"$1/(3A)$", ha="right", va="bottom", fontsize=7.5,
              color=fs.DARK_GREY)
    ax_a.text(As[0] / 1.6, mc.UPPER * 1.15, "upper bound", ha="left", va="bottom", fontsize=7, color=fs.PARITY_GREY)
    ha = [Line2D([], [], ls="none", marker=base["marker"], ms=4.2, mfc="white", mec=VEDGE[0], mew=1.0,
                 label=rf"$\nu={nus[0]:g}$"),
          Line2D([], [], ls="none", marker=base["marker"], ms=3.6, mfc="white", mec=VEDGE[1], mew=0.8,
                 label=rf"$\nu={nus[-1]:g}$")]
    # no in-panel legend (the narrow panel has no empty region): the caption gives the edge colours

    # ---------------------------------------------------------------- (b) graded meshes, e_p relative to ST
    PHd = {r["key"]: r for r in ph}
    gnus = sorted({r["nu"] for r in x8}, reverse=True)
    betas = sorted({r["beta"] for r in x8})
    groups = [(nu, b) for nu in gnus for b in betas]
    laws = ["SH", "metric", "coth", "coth_dir", "WN"]
    nslots = len(laws) + len(PH)
    width = 0.84
    offs = np.linspace(-width / 2, width / 2, nslots)
    fs.parity(ax_b, 1.0, "h")
    log["b"] = {}
    for gi, (nu, b) in enumerate(groups):
        S = [r for r in x8 if r["nu"] == nu and r["beta"] == b and all(mc.arm(r, x) for x in mc.GLAWS)]
        e = {}
        for li, law in enumerate(laws):
            v = [mc.arm(r, law)["p"] / mc.arm(r, "ST")["p"] for r in S]
            g = mc.gm(v)
            x = gi + offs[li]
            ax_b.plot([x, x], [min(v), max(v)], color=style(LAWNAME[law])["color"], lw=0.8, zorder=2)
            ax_b.plot([x], [g], **style(LAWNAME[law], ms=4.4), zorder=3)
            e[law] = dict(gm=g, lo=min(v), hi=max(v), n=len(v))
        for pi, k in enumerate(PH):
            T = [(r, PHd[r["key"]]) for r in S if r["key"] in PHd and mc.arm(PHd[r["key"]], k)]
            if not T:
                continue
            v = [mc.arm(q, k)["p"] / mc.arm(r, "ST")["p"] for r, q in T]
            x = gi + offs[len(laws) + pi]
            ax_b.plot([x, x], [min(v), max(v)], color=PH[k][1], lw=0.6, zorder=2)
            ax_b.plot([x], [mc.gm(v)], **ph_style(k), zorder=3)
            e[k] = dict(gm=mc.gm(v), lo=min(v), hi=max(v), n=len(v))
        log["b"][f"nu={nu:g}, beta={b:g}"] = e
        if gi:
            ax_b.axvline(gi - 0.5, color=fs.LIGHT_GREY, lw=0.6, zorder=0)
    ax_b.set_yscale("log")
    ax_b.set_xlim(-0.55, len(groups) - 0.45)
    ax_b.set_xticks(range(len(groups)))
    ax_b.set_xticklabels([rf"$\beta={b:g}$" for nu, b in groups])
    ax_b.tick_params(axis="x", length=0, pad=2)
    for j, nu in enumerate(gnus):
        sel = [i for i, g in enumerate(groups) if g[0] == nu]
        ax_b.text((sel[0] + sel[-1]) / 2, -0.115, rf"$\nu={nu:g}$", transform=ax_b.get_xaxis_transform(),
                  ha="center", va="top", fontsize=8)
    ax_b.set_yticks([0.4, 0.6, 1, 1.5, 2])
    ax_b.set_yticklabels(["0.4", "0.6", "1", "1.5", "2"])
    ax_b.minorticks_off()
    ax_b.set_ylabel(r"$e_p/e_p^{\mathrm{ST}}$")

    # ---------------------------------------------------------------- (c) graded meshes, e_p over floor
    log["c"] = {}
    for j, nu in enumerate(gnus):
        for law in ("SH", "ST", "coth", "WN"):
            byn = defaultdict(list)
            for r in x8:
                if r["nu"] == nu and mc.arm(r, law):
                    byn[r["n"]].append(mc.arm(r, law)["p"] / r["floors"]["p"])
            ns = sorted(byn)
            y = [mc.gm(byn[n]) for n in ns]
            kw = style(LAWNAME[law], line=True, ms=4.0 if j == 0 else 3.6, lw=1.1 if j == 0 else 0.7)
            if j:
                kw.update(mfc="white", alpha=0.95)
            ax_c.plot(ns, y, **kw, zorder=3 - j)
            log["c"][f"nu={nu:g}, {law}"] = dict(n=ns, ratio=y, cases=[len(byn[n]) for n in ns])
    ax_c.set_xscale("log", base=2)
    ax_c.set_yscale("log")
    nsall = sorted({r["n"] for r in x8})
    ax_c.set_xticks(nsall)
    ax_c.set_xticklabels([str(n) for n in nsall])
    ax_c.set_yticks([2, 3, 5, 10, 20])
    ax_c.set_yticklabels(["2", "3", "5", "10", "20"])
    ax_c.minorticks_off()
    ax_c.set_xlabel(r"cells per side $n$")
    ax_c.set_ylabel(r"$e_p/\underline{e}_p$")
    for ax, lab in zip((ax_a, ax_b, ax_c), "abc"):
        fs.panel_label(ax, lab, dx_pt=-14.0 if lab == "c" else -2.0)     # (c): clear of the top tick label

    # one row for the laws, one row for the post hoc control (marker shape: law of the momentum parameter)
    from matplotlib.legend_handler import HandlerTuple
    hs = [Line2D([], [], label=LAWNAME[x], **style(LAWNAME[x], line=True)) for x in ("SH", "ST", "metric", "coth",
                                                                                      "coth_dir", "WN")]
    fs.top_legend(fig, hs, y=1.0, x=0.53)
    hp = [tuple(Line2D([], [], **ph_style(k)) for k in ("ST_c", "WN_c")),
          tuple(Line2D([], [], **ph_style(k)) for k in ("ST_0", "WN_0", "coth_0"))]
    fs.top_legend(fig, hp, y=0.915, x=0.53, labels=[r"post hoc: $\tau_{\mathrm{M}}$ of ST or WN, $\tau_{\mathrm{C}}$ of coth",
                                                   r"post hoc: $\tau_{\mathrm{M}}$ of ST, WN or coth, $\tau_{\mathrm{C}}=0$"],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)}, handlelength=3.2, columnspacing=2.0)
    fs.save(fig, OUT)
    (mc.H / "results" / "anisotropic_values.json").write_text(json.dumps(log, indent=1))
    if a.png:
        import subprocess
        subprocess.run(["pdftoppm", "-png", "-r", "170", "-singlefile", str(OUT), str(pathlib.Path(a.png).with_suffix(""))],
                       check=True)
    print("written", OUT)


if __name__ == "__main__":
    main()
