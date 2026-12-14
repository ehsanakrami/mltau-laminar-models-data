"""Figure of Section 6.1: the measured ladder (rungs L0-L8 of Section 4) in two and three dimensions.

Data: verification/headroom/results/placement_values.json, written by scripts/make_placement_tex.py ("ladder"):
paired geometric means over the cases on which every rung exists of e/e(SH) for velocity and pressure, and the share
of the default-to-floor distance covered by each rung. Rungs: L0 SH, L1 coth, L2 family pair, L3 the deployed rule of
the affine class (R3; R3' on cubic cells), L4 per-case pair, L5 the affine rule optimized on the case, L6 the
mesh-independent (lattice) field (square cells only; in sample on n = 16, a transfer on n = 32, hatched), L7 the
per-cell field, L8 the best-approximation floor. On square cells the network class is drawn as a second marker at
L3 (R4) and L5 (network optimized on the case).
Layout: (a) square cells, (b) cubic cells, each at full text width; pressure as a solid line, velocity as a dashed
line, both labelled at their right end; the ceilings band (L4-L7) shaded as in the schematic of Fig. 2; the shares
(percent) in two rows at the top of each panel, labelled at the right.
Usage: python3 scripts/plot_ladder.py [--values FILE] [--png preview.png]
Output: figures/elev_20261213/ladder_measured.pdf
"""
import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402

fs.use()
import matplotlib.pyplot as plt  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "figures" / "elev_20261213" / "ladder_measured.pdf"
RUNGS = ["SH", "coth", "family_pair", "rule", "percase_pair", "class", "lattice", "percell", "floor"]
METHOD = {"SH": "SH", "coth": "coth", "family_pair": "family pair", "rule": "R3", "percase_pair": "per-case pair",
          "class": "class ceiling", "lattice": "mesh-independent field", "percell": "per-cell field", "floor": "floor"}
NAMES = {"SH": "SH", "coth": "coth", "family_pair": "family\npair", "rule": "R3", "percase_pair": "per-case\npair",
         "class": "best\naffine", "lattice": "lattice\nfield\\textdagger", "percell": "per-cell\nfield", "floor": "floor"}
NET = {"rule": "R4", "class": "network ceiling"}
LS = {"p": "-", "u": (0, (4, 2))}
QNAME = {"p": "pressure", "u": "velocity"}


def get(L, key):
    E = L[key]
    if E["n"]:
        return E["n"], E, False
    P = E.get("partial")
    if P:
        return P["n"], P, True
    return 0, None, True


def panel(ax, L, key, three=False):
    n, E, partial = get(L, key)
    allr = [r for r in RUNGS if r in L[key]["rungs"]]
    xs = {r: i for i, r in enumerate(allr)}
    ax.axvspan(xs["percase_pair"] - 0.5, xs["percell"] + 0.5, color=fs.LIGHT_GREY, alpha=0.45, lw=0, zorder=0.1)
    if "lattice" in xs:
        ax.axvspan(xs["lattice"] - 0.5, xs["lattice"] + 0.5, facecolor="white", hatch="////", edgecolor=fs.LIGHT_GREY,
                   lw=0, zorder=0.15)
    ax.text(xs["percell"] + 0.45, 0.03, "ceilings", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
            fontsize=7, color=fs.DARK_GREY)
    right = len(allr) - 0.5
    if E is not None:
        for row, q in enumerate(("p", "u")):
            g = E[q]["gm_over_SH"]
            pres = [r for r in allr if r in g]
            ax.plot([xs[r] for r in pres], [g[r] for r in pres], color=fs.DARK_GREY, lw=0.8, ls=LS[q], zorder=1)
            for r in pres:
                ax.plot(xs[r], g[r], zorder=3, **fs.marker(METHOD[r], ms=4.6))
            ax.text(xs[pres[-1]] + 0.3, g[pres[-1]], QNAME[q], fontsize=8, ha="left", va="center",
                    color=fs.DARK_GREY)
            sh = E[q].get("share", {})
            y = 0.965 - 0.085 * row
            for a, b in zip(pres, pres[1:]):
                if b in sh:
                    v = round(100 * sh[b])
                    ax.text((xs[a] + xs[b]) / 2, y, (r"$-$" if v < 0 else "") + f"{abs(v)}", fontsize=7, ha="center",
                            va="top", color=fs.DARK_GREY, transform=ax.get_xaxis_transform(), zorder=4,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
            ax.text(right + 0.15, y, QNAME[q], fontsize=7, ha="left", va="top",
                    color=fs.DARK_GREY, transform=ax.get_xaxis_transform())
            if not three:
                n2, E2, _ = get(L, "Two|net")
                for r in ("rule", "class"):
                    if E2 and r in E2[q]["gm_over_SH"]:
                        ax.plot(xs[r] + 0.25, E2[q]["gm_over_SH"][r], zorder=3, **fs.marker(NET[r], ms=4.6))
    ax.set_yscale("log")
    ax.set_xticks(range(len(allr)))
    ax.set_xticklabels([f"L{RUNGS.index(r)}\n" + NAMES[r].replace("R3", "R3'" if three else "R3") for r in allr],
                       fontsize=7.5, linespacing=0.95)
    ax.tick_params(axis="x", pad=2, length=2)
    ax.set_xlim(-0.5, right + 1.6)
    ax.spines["bottom"].set_bounds(-0.5, right)
    fs.tag(ax, ("cubic cells" if three else "square cells") + f", {n} cases" + (" (partial)" if partial else ""),
           x=0.01, y=0.04, ha="left")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", type=pathlib.Path,
                    default=ROOT / "verification" / "headroom" / "results" / "placement_values.json")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--png", type=pathlib.Path)
    a = ap.parse_args()
    L = json.load(open(a.values))["ladder"]
    fig, axs = plt.subplots(2, 1, figsize=fs.size(1.0, 4.9))
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.085, top=0.92, hspace=0.62)
    for ax, (key, three) in zip(axs, (("Two|aff", False), ("Three|aff", True))):
        panel(ax, L, key, three)
        ax.set_ylabel("error relative to SH", labelpad=2)
    lo = min(ax.get_ylim()[0] for ax in axs)
    for ax in axs:
        ax.set_ylim(lo / 2.2, 2.6)
        fs.log_ticks(ax, [0.1, 0.2, 0.3, 0.5, 0.7, 1.0], max_labels=6)
    for ax, let in zip(axs, "ab"):
        fs.panel_label(ax, let)
    hs = [fs.handle("SH", "deployable (L0--L3)"),
          fs.handle("class ceiling", "ceiling (L4--L7)"),
          fs.handle("floor", "floor (L8)"),
          fs.handle("R4", "R4 (L3)"),
          fs.handle("network ceiling", "network on the case (L5)")]
    fs.top_legend(fig, hs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fs.save(fig, a.out)
    if a.png:
        subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(a.out), str(a.png.with_suffix(""))],
                       check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
