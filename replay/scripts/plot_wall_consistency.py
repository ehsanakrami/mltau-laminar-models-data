"""Figure of Section 3: pressure error, wall share and wall-layer excess against the momentum multiplier.

Data: the records of verification/headroom/lemma (convergence.py S2 and P2; scaling.py writes collapse.jsonl).
  (a) e_p / (best-approximation error) against cells per side, flow S, nu = 0.2, every multiplier c_M (alpha = c_M/4);
      guides: order 2 (horizontal) and order 3/2 (slope 1/2 in this normalisation).
  (b) share of the squared pressure error in the two cell layers next to the walls, same runs; dotted: area share of
      those layers.
  (c) wall part of ||p_h(c_M) - p_h(1/3)|| against |1/12 - alpha| alpha^(-1/4) nu h^(3/2) ||d_n^2 u_n||, flows S and
      P at nu = 0.2 and 0.01, all multipliers and meshes; line: geometric-mean constant.
  (d), (e) mean-free pressure error on 32 x 32 cells for the default (c_M = 1) and for c_M = 1/3, relative to the
      norm of the exact pressure, same colour scale (records/fields_S2.npz, written by lemma/fields.py).
  (f) root-mean-square pressure error of each cell layer against its distance from the nearest wall, same runs.
Output: figures/elev_20261213/wall_consistency.pdf (and a PNG preview next to it with --png).

The shared style module figstyle.py (same directory) is used when present; otherwise the same conventions
(Latin Modern through LaTeX, 9/8 pt, Okabe-Ito colours, vector PDF without metadata) are applied here.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
REC = ROOT / "verification" / "headroom" / "lemma" / "records"
OUT = ROOT / "figures" / "elev_20261213" / "wall_consistency.pdf"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
try:
    import figstyle as fs
except ImportError:                                    # same conventions without the shared module
    fs = None
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

if fs is not None:
    fs.use()
    WIDTH = fs.FULL
    GREY, DARK = fs.GREY, fs.DARK_GREY
    OI = fs.OKABE_ITO
else:
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    WIDTH = 468.0 / 72.27
    GREY, DARK = "#8C8C8C", "#4D4D4D"
    OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
          "vermilion": "#D55E00", "purple": "#CC79A7"}

# one style per multiplier (figstyle.CM_SWEEP): below the consistent value blue shades, above it
# vermilion-brown shades, darker with the distance from 1/3; the consistent value black, the default SH grey
if fs is not None:
    STYLE = {k: dict(v, lab=v["tex"], mec=v.get("edge", v["color"])) for k, v in fs.CM_SWEEP.items()}
else:
    STYLE = {
        0.1: dict(color="#004A74", marker="v", ls=(0, (4, 1.5)), lab=r"$0.1$"),
        0.2: dict(color="#4F9FCC", marker="<", ls=(0, (4, 1.5)), lab=r"$0.2$"),
        1 / 3: dict(color=OI["black"], marker="D", ls="-", lab=r"$\tfrac13$ ($\alpha=\tfrac1{12}$)", lw=1.6),
        0.5: dict(color="#E38743", marker=">", ls=(0, (1, 1.2)), lab=r"$0.5$"),
        1.0: dict(color=GREY, marker="o", ls="-", lab=r"$1$ (SH)", lw=1.6, mec="#5E5E5E"),
        2.0: dict(color="#893C00", marker="s", ls=(0, (1, 1.2)), lab=r"$2$"),
    }


def style(c):
    for k, v in STYLE.items():
        if abs(k - c) < 1e-9:
            return v
    raise KeyError(c)


def load(name):
    return [json.loads(l) for l in open(REC / name) if l.strip() and '"failure"' not in l]


def main(png=False):
    S = [r for r in load("convergence_S2.jsonl") if r["nu"] == 0.2]
    col = load("collapse.jsonl")
    F = np.load(REC / "fields_S2.npz")
    fig = plt.figure(figsize=(WIDTH, 4.6))
    top = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.585, top=0.9, wspace=0.42)
    a, b, c = (fig.add_subplot(top[0, i]) for i in range(3))
    ns = np.array(sorted({r["grid"][0] for r in S}))
    for cm in sorted(STYLE):
        g = sorted([r for r in S if abs(r["c"] - cm) < 1e-9], key=lambda r: r["grid"][0])
        n = np.array([r["grid"][0] for r in g])
        st = style(cm)
        kw = dict(color=st["color"], marker=st["marker"], ls=st["ls"], lw=st.get("lw", 1.0), ms=3.8,
                  mfc=st["color"], mec=st.get("mec", st["color"]), mew=0.7)
        a.plot(n, [r["e_p"] / r["floor_p"] for r in g], **kw)
        b.plot(n, [r["wall_share"] for r in g], **kw)
    # guides in (a): order 2 is a constant ratio, order 3/2 a slope 1/2 in this normalisation
    x0, x1 = 20, 110
    a.plot([x0, x1], [1.75, 1.75], color=DARK, lw=0.7)
    a.text(x1 * 1.06, 1.75, r"order 2", va="center", ha="left", fontsize=8, color=DARK)
    y0 = 50.
    a.plot([x0, x1], [y0, y0 * (x1 / x0) ** 0.5], color=DARK, lw=0.7)
    a.text(x1 * 1.06, y0 * (x1 / x0) ** 0.5, r"order $\tfrac32$", va="center", ha="left", fontsize=8, color=DARK)
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xlim(13, 200)
    a.set_ylim(1.3, 180)
    a.set_xticks(ns)
    a.set_xticklabels([str(v) for v in ns])
    a.set_xlabel(r"cells per side $n$")
    a.set_ylabel(r"$e_p/\underline{e}_p$")
    # (b) wall share and the area share of the two layers
    nn = np.geomspace(14, 150, 60)
    b.plot(nn, 1 - (1 - 4 / nn) ** 2, color=DARK, lw=0.8, ls=(0, (1, 1.5)))
    b.text(30, 1 - (1 - 4 / 30) ** 2 + 0.05, "area of the\ntwo layers", fontsize=8, color=DARK, ha="left", va="bottom",
           linespacing=0.95)
    b.set_xscale("log", base=2)
    b.set_xlim(13, 160)
    b.set_xticks(ns)
    b.set_xticklabels([str(v) for v in ns])
    b.set_ylim(0, 1.02)
    b.set_xlabel(r"cells per side $n$")
    b.set_ylabel("wall share of $e_p^2$")
    # (c) collapse
    K = np.exp(np.mean([np.log(r["K"]) for r in col]))
    xs = np.array([r["x"] for r in col])
    xx = np.geomspace(xs.min() / 1.5, xs.max() * 1.5, 10)
    c.plot(xx, K * xx, color=DARK, lw=0.8, zorder=1)
    for r in col:
        st = style(r["c"])
        filled = r["nu"] == 0.2
        mk = "o" if r["flow"] == "S2" else "^"
        c.plot(r["x"], r["y"], ls="none", marker=mk, ms=3.6, mew=0.7, mec=st["color"],
               mfc=st["color"] if filled else "white", zorder=2)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlabel(r"$\lvert\tfrac1{12}-\alpha\rvert\,\alpha^{-1/4}\,\nu\,h^{3/2}\,\lVert\partial_n^2u_n\rVert$")
    c.set_ylabel(r"wall-layer excess $E$")
    c.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.6, mfc=DARK, mec=DARK, label=r"S, $\nu=0.2$"),
                      Line2D([], [], ls="none", marker="o", ms=3.6, mfc="white", mec=DARK, label=r"S, $\nu=0.01$"),
                      Line2D([], [], ls="none", marker="^", ms=3.6, mfc=DARK, mec=DARK, label=r"P, $\nu=0.2$"),
                      Line2D([], [], ls="none", marker="^", ms=3.6, mfc="white", mec=DARK, label=r"P, $\nu=0.01$")],
             loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25, fontsize=7.5)
    # one-row legend of the multipliers above the panels
    hs = [Line2D([], [], color=st["color"], marker=st["marker"], ls=st["ls"], lw=st.get("lw", 1.0), ms=3.8,
                 mec=st.get("mec", st["color"]), label=st["lab"]) for _, st in sorted(STYLE.items())]
    fig.legend(handles=hs, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.53, 1.0),
               title=None, columnspacing=1.3, handlelength=2.4, handletextpad=0.5)
    fig.text(0.045, 0.977, r"$c_M$:", fontsize=8, ha="left", va="center")

    # ---- second row: where the error sits (flow S, nu = 0.2, 32 x 32 cells)
    from matplotlib.colors import LogNorm
    cs = list(F["cs"])
    k1, k3 = cs.index(1.0), int(np.argmin(abs(F["cs"] - 1 / 3)))
    norm = LogNorm(vmin=2e-3, vmax=0.2)
    cmap = fs.SEQUENTIAL if fs is not None else "cividis"
    bot = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.135, top=0.455, wspace=0.42)
    d, e, f = (fig.add_subplot(bot[0, i]) for i in range(3))
    for ax, k, lab in ((d, k1, r"$c_M=1$ (SH), $\alpha=\tfrac14$"), (e, k3, r"$c_M=\tfrac13$, $\alpha=\tfrac1{12}$")):
        im = ax.imshow(F["cell"][k], origin="lower", extent=(0, 1, 0, 1), cmap=cmap, norm=norm,
                       interpolation="nearest", rasterized=True)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel(r"$x$", labelpad=1)
        ax.set_ylabel(r"$y$", labelpad=2.5)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(True)
        ax.text(0.13, 1.035, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
    # one horizontal colour bar under both maps
    pd_, pe_ = d.get_position(), e.get_position()
    cax = fig.add_axes([pd_.x0 + 0.17, 0.05, pe_.x1 - pd_.x0 - 0.19, 0.013])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    fig.text(pd_.x0 + 0.155, 0.056, r"cell rms of $(p_h-p^\star)/\lVert p^\star\rVert$", ha="right", va="center",
             fontsize=8)
    # (f) error of each cell layer against distance from the nearest wall
    j = np.arange(F["layer"].shape[1]) + 1
    f.axvspan(0.5, 2.5, color="#D9D9D9", alpha=0.6, lw=0, zorder=0)
    for cm in sorted(STYLE):
        kk = [i for i, v in enumerate(cs) if abs(v - cm) < 1e-9]
        if not kk:
            continue
        st = style(cm)
        f.plot(j, F["layer"][kk[0]], color=st["color"], marker=st["marker"], ls=st["ls"], lw=st.get("lw", 1.0), ms=3.4,
               mfc=st["color"], mec=st.get("mec", st["color"]), mew=0.7)
    f.set_yscale("log")
    f.set_xlim(-1.2, 16.5)                             # room left of layer 1 for the ratio arrow and its label
    lo_f = min(float(np.min(F["layer"][i])) for i in range(len(cs)) if any(abs(cs[i] - v) < 1e-9 for v in STYLE))
    hi_f = max(float(np.max(F["layer"][i])) for i in range(len(cs)) if any(abs(cs[i] - v) < 1e-9 for v in STYLE))
    f.set_ylim(lo_f / 1.6, hi_f * 2.6)                 # headroom above the data for the label of the band
    f.text(0.55, 0.985, "two wall layers", transform=f.get_xaxis_transform(), ha="left", va="top", fontsize=7,
           color=DARK)
    first = F["layer"][k1][0] / F["layer"][k3][0]
    f.annotate("", xy=(0.15, F["layer"][k3][0]), xytext=(0.15, F["layer"][k1][0]),
               arrowprops=dict(arrowstyle="<->", color="black", lw=0.8, shrinkA=0, shrinkB=0,
                               mutation_scale=6), zorder=4)
    f.text(-0.55, (F["layer"][k3][0] * F["layer"][k1][0]) ** 0.5, r"$\times%.1f$" % first, ha="center", va="center",
           rotation=90, fontsize=7, color=DARK, zorder=4)
    f.set_xticks([1, 2, 4, 8, 12, 16])
    f.set_xlabel("cell layer from the nearest wall")
    f.set_ylabel(r"rms of $(p_h-p^\star)/\lVert p^\star\rVert$")
    for ax, lab in zip((a, b, c, d, e, f), "abcdef"):
        if fs is not None:
            fs.panel_label(ax, lab)
        else:
            ax.text(-0.02, 1.03, "(%s)" % lab, transform=ax.transAxes, ha="right", va="bottom", fontsize=9)
    if fs is not None:
        fs.save(fig, OUT)
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    if png:                                            # preview through poppler (usetex PNGs would need dvipng)
        import subprocess
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(OUT), str(pathlib.Path(png).with_suffix(""))],
                       check=True)
    print("K (geometric mean) =", K, "spread", np.exp(np.std([np.log(r["K"]) for r in col])))
    print("largest cell rms error, default and consistent:", float(F["cell"][k1].max()), float(F["cell"][k3].max()))
    print("first-layer error, default over consistent:", float(F["layer"][k1][0] / F["layer"][k3][0]))


if __name__ == "__main__":
    main(png=sys.argv[1] if len(sys.argv) > 1 else False)
