#!/usr/bin/env python3
"""Two-norm pressure frontier of the certified Oseen load (supplement), common style.

pressure_frontier.pdf  (same file name as the first version; restyled only)
    (a) factors on the reduced radii (projection floors removed), with an
    inset enlarging the corner; (b) factors on the total error norms.
    Shaded: attainable error pairs; solid line: frontier traced by weighted
    least-squares minimizers; cross: corner where both budgets hold; open
    circle: smallest common factor on the dotted diagonal (r_* and s_*);
    open square and triangle: the Galerkin 0.25 and C4 GLS pressures;
    dashed lines: the two budgets.

Data: verification/supp_figure_data/frontier/{frontier_curve.csv,
frontier_results.json}, unchanged copies of the output of the frontier
computation (compute_frontier.py; README there); ``--extract --archive DIR``
re-copies them from the authors' archive.  The script
asserts the values printed in the supplement (r_* = 1.0186, s_* - 1 = 0.065%,
control factors (1.038, 1), (1, 3.999), (1.0245, 1), (1, 1.0153)).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

import figstyle as fs
import elev_supp_linetools as lt
import elev_archive as ea

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification" / "supp_figure_data" / "frontier"
OUT = ROOT / "figures" / "elev_20261213"
#: authors' archive (read only; --extract only): the directory of the frontier computation,
#: listed in archive_sources.json next to the stored data
ARCHIVE_SOURCES = {"frontier": None}
BLUE, VERM = fs.OKABE_ITO["blue"], fs.OKABE_ITO["vermilion"]
SHADE = "#E6E6E6"


def extract(archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    src = sources["frontier"]
    DATA.mkdir(parents=True, exist_ok=True)
    lines = ["# Two-norm pressure frontier of the certified Oseen load", ""]
    for name in ("frontier_curve.csv", "frontier_results.json"):
        shutil.copyfile(src / name, DATA / name)
        lines.append(f"* `{name}`: unchanged copy of the file of that name in the authors' archive "
                     f"(SHA-256 `{lt.sha256(src / name)}`), written by compute_frontier.py in the "
                     "same directory")
    (DATA / "README.md").write_text("\n".join(lines) + "\n")


def draw(ax, x, y, xlim, ylim, star, controls, inset=False):
    order = np.argsort(x)
    x, y = x[order], y[order]
    x, y = np.append(x, xlim[1]), np.append(y, y[-1])  # flat beyond the gradient-optimal end
    ax.fill_between(x, y, ylim[1], color=SHADE, lw=0, zorder=0)
    ax.plot(x, y, color=BLUE, lw=1.2, zorder=2)
    d = np.linspace(min(xlim[0], ylim[0]), max(xlim[1], ylim[1]), 50)
    ax.plot(d, d, color=fs.PARITY_GREY, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    ax.axvline(1, color=fs.DARK_GREY, lw=0.6, ls=(0, (4, 2)), zorder=1)
    ax.axhline(1, color=fs.DARK_GREY, lw=0.6, ls=(0, (4, 2)), zorder=1)
    ax.plot([1], [1], marker="x", color=VERM, mew=1.4, ms=6.0 if not inset else 5.0, ls="none", zorder=4)
    ax.plot([star], [star], marker="o", mfc="white", mec=BLUE, mew=1.0, ms=4.4, ls="none", zorder=4)
    for (px, py), mk in zip(controls, ("s", "^")):
        ax.plot([px], [py], marker=mk, mfc="white", mec="black", mew=0.9, ms=4.6, ls="none", zorder=4,
                clip_on=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored data from the authors' archive")
    ea.add_option(ap)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--log", type=Path, default=None, help="write the value log here (default: stdout)")
    args = ap.parse_args()
    if args.extract:
        extract(args.archive)
    log = lt.Log([f"font backend: {fs.BACKEND}"])
    with (DATA / "frontier_curve.csv").open() as f:
        rows = list(csv.DictReader(f))
    v = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    res = json.loads((DATA / "frontier_results.json").read_text())
    rstar, sstar = res["frontier"]["r_star"], res["physical"]["s_star"]
    ctl, pctl = res["controls"], res["physical"]["physical_controls"]
    assert round(rstar, 4) == 1.0186 and round(100 * (sstar - 1), 3) == 0.065
    assert round(ctl["C4GLS"][0], 3) == 1.038 and ctl["C4GLS"][1] == 1.0
    assert ctl["Galerkin025"][0] == 1.0 and round(ctl["Galerkin025"][1], 3) == 3.999
    assert round(pctl["C4GLS"][0], 4) == 1.0245 and round(pctl["Galerkin025"][1], 4) == 1.0153
    log.append(f"curve points {len(rows)}; r_p range {v['r_p'].min():.6g}-{v['r_p'].max():.6g}; "
               f"r_g range {v['r_g'].min():.6g}-{v['r_g'].max():.6g}")
    log.append(f"s_p range {v['s_p'].min():.6g}-{v['s_p'].max():.6g}; s_g range "
               f"{v['s_g'].min():.6g}-{v['s_g'].max():.6g}")
    log.append(f"r_* = {rstar:.13f}; s_* = {sstar:.13f} (s_*-1 = {100 * (sstar - 1):.4f}%)")
    log.append(f"controls reduced: C4 GLS {ctl['C4GLS']}, Galerkin 0.25 {ctl['Galerkin025']}")
    log.append(f"controls total: C4 GLS {pctl['C4GLS']}, Galerkin 0.25 {pctl['Galerkin025']}")
    # frontier passes through the diagonal at r_*: check by interpolation
    i = np.argmin(np.abs(v["r_p"] - v["r_g"]))
    log.append(f"closest curve point to the diagonal: r_p={v['r_p'][i]:.8f}, r_g={v['r_g'][i]:.8f}")
    assert abs(v["r_p"][i] - rstar) < 2e-3 and abs(v["r_g"][i] - rstar) < 2e-3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fs.size(1.0, 2.6, supplement=True))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.94, bottom=0.30, wspace=0.28)
    draw(ax1, v["r_p"], v["r_g"], (0.85, 1.6), (0.0, 4.5), rstar,
         [ctl["Galerkin025"], ctl["C4GLS"]])
    ins = ax1.inset_axes([0.47, 0.40, 0.5, 0.55])
    draw(ins, v["r_p"], v["r_g"], (0.99, 1.05), (0.97, 1.08), rstar,
         [ctl["Galerkin025"], ctl["C4GLS"]], inset=True)
    ins.set_xticks([1.0, 1.02, 1.04], ["1", "1.02", "1.04"])
    ins.set_yticks([1.0, 1.04, 1.08], ["1", "1.04", "1.08"])
    ins.tick_params(labelsize=7, length=2, pad=1.5)
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    ins.set_facecolor("white")
    ax1.indicate_inset_zoom(ins, edgecolor=fs.DARK_GREY, lw=0.5)
    fs.annotate(ins, rstar, rstar, rf"$r_*={rstar:.4f}$", dx_pt=5, dy_pt=3, va="bottom",
                color=BLUE)
    ax1.set_xticks([0.9, 1.0, 1.2, 1.4, 1.6], ["0.9", "1", "1.2", "1.4", "1.6"])
    ax1.set_yticks([0, 1, 2, 3, 4])
    ax1.set_xlabel(r"pressure factor $r_p$")
    ax1.set_ylabel(r"gradient factor $r_g$")
    draw(ax2, v["s_p"], v["s_g"], (0.996, 1.03), (0.9996, 1.0165), sstar,
         [pctl["Galerkin025"], pctl["C4GLS"]])
    pct = r"\%" if fs.BACKEND == "usetex" else "%"
    ax2.annotate(rf"$s_*-1={100 * (sstar - 1):.3f}{pct}$", (sstar, sstar),
                 xytext=(sstar + 0.18 * 0.034, sstar + 0.22 * 0.0169), arrowprops=dict(
                     arrowstyle="-", lw=0.6, color=fs.DARK_GREY), fontsize=fs.TICK_PT, color=BLUE)
    ax2.set_xticks([1.0, 1.01, 1.02, 1.03], ["1", "1.01", "1.02", "1.03"])
    ax2.set_yticks([1.0, 1.005, 1.01, 1.015], ["1", "1.005", "1.01", "1.015"])
    ax2.set_xlabel(r"pressure factor $s_p$")
    ax2.set_ylabel(r"gradient factor $s_g$")
    fs.panel_label(ax1, "a")
    fs.panel_label(ax2, "b")
    ax1.text(0.03, 0.03, "reduced radii", transform=ax1.transAxes, fontsize=fs.TICK_PT,
             color=fs.DARK_GREY, ha="left", va="bottom")
    ax2.text(0.97, 0.97, "total error norms", transform=ax2.transAxes, fontsize=fs.TICK_PT,
             color=fs.DARK_GREY, ha="right", va="top")
    handles = [Patch(color=SHADE, lw=0, label="attainable"),
               Line2D([], [], color=BLUE, lw=1.2, label="frontier"),
               Line2D([], [], marker="x", color=VERM, mew=1.4, ms=6, ls="none", label="both budgets"),
               Line2D([], [], marker="o", mfc="white", mec=BLUE, mew=1.0, ms=4.4, ls="none",
                      label="smallest common factor"),
               Line2D([], [], marker="s", mfc="white", mec="black", mew=0.9, ms=4.6, ls="none",
                      label="Galerkin 0.25"),
               Line2D([], [], marker="^", mfc="white", mec="black", mew=0.9, ms=4.6, ls="none",
                      label="C4 GLS")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.53, -0.01),
               columnspacing=1.6)
    lt.save_subset(fig, args.out / "pressure_frontier.pdf")
    log.write(args.log)


if __name__ == "__main__":
    main()
