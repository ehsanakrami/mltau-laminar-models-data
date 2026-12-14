#!/usr/bin/env python3
"""Work-precision figure for the two-dimensional cost studies.

(a)-(c) Velocity error against median complete-call wall time along each method's grid ladder
         (matched-timing study, warm start, corpus A shown; the other corpora are in the dataset).
(d)      Time needed by each learned model to reach the error of its strongest one-solve control,
         divided by the control's time, by log-log interpolation along the learned model's own
         ladder (no extrapolation); velocity and pressure, all grids, starts and corpora.

Usage: plot_work_precision.py DATA_DIR OUT.pdf
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#5A5F66"
GREEN, PURPLE = "#009E73", "#CC79A7"
serif = "Latin Modern Roman" if any("Latin Modern Roman" in f.name for f in font_manager.fontManager.ttflist) \
    else "DejaVu Serif"
STYLE = {
    "font.family": "serif", "font.serif": [serif],
    "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=9.4, pad=6)
    ax.grid(which="major", color="#dce1e4")
    ax.set_axisbelow(True)


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main(data_dir, out):
    data_dir = Path(data_dir)
    plt.rcParams.update(STYLE)
    rows = load(data_dir / "workprecision_pergrid.csv")
    comps = load(data_dir / "equal_time_ratios.csv")

    fig = plt.figure(figsize=(6.55, 4.75), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.08])
    arms = [("C-A", "Matched constant", ORANGE, "s", "-"),
            ("L-A", "Descriptor ridge", GREEN, "^", "-"),
            ("R_D-A", r"$R_D$ network", BLUE, "o", "-"),
            ("R_S-A", r"$R_S$ network", BLUE, "o", "--"),
            ("SH", "SH", GRAY, "x", ":")]
    for j, fam in enumerate(["MMS", "Kovasznay", "Stretched MMS"]):
        ax = fig.add_subplot(gs[0, j])
        panel(ax, f"({'abc'[j]}) {fam}")
        for arm, lab, col, mk, ls in arms:
            L = sorted((float(r["wall_s"]), float(r["e_u"])) for r in rows
                       if r["study"] == "matched_timing" and r["variant"] == "warm" and r["family"] == fam
                       and r["arm"] == arm and r["complete"] == "1")
            if not L:
                continue
            t, e = zip(*L)
            ax.loglog(t, e, ls=ls, marker=mk, color=col, ms=3.4, lw=0.9,
                      mfc="white" if arm.startswith("R_S") else col, mew=0.7, label=lab)
        ax.set_xlabel("Median wall time (s)")
        if j == 0:
            ax.set_ylabel("Velocity error")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([2.5, 3, 4, 5], ["2.5", "3", "4", "5"])
    handles, labels = fig.axes[0].get_legend_handles_labels()

    ax = fig.add_subplot(gs[1, :])
    panel(ax, "(d) Time to reach the control's error, learned / control")
    groups = [
        (r"$R_D,R_S$ / matched constant", "matched_timing", lambda c: c["control"].startswith("C-")),
        (r"$R_D,R_S$ / descriptor ridge", "matched_timing", lambda c: c["control"].startswith("L-")),
        ("ML-F / tuned pair", "feedback_timing", lambda c: c["learned"] == "ML-F" and c["control"].startswith("Tuned")),
        ("ML-C / tuned pair", "feedback_timing", lambda c: c["learned"] == "ML-C" and c["control"].startswith("Tuned")),
        ("ML-M family / tuned pair", "corpora_timing", lambda c: "ML-M" in c["learned"] or "ML-MF" in c["learned"]
         or "ML-MW" in c["learned"]) ,
        ("ML-E / tuned pair", "corpora_timing", lambda c: c["learned"].startswith("ML-E")),
        ("Pressure ridge / matched constant", "pressure_optimized", lambda c: c["control"] == "Matched constant"),
    ]
    ax.axvline(1, color=GRAY, ls=":", lw=0.9)
    rng = np.random.default_rng(15508)
    ylabels = []
    for i, (lab, study, sel) in enumerate(groups):
        for k, (comp, col, dy) in enumerate([("e_u", BLUE, -0.17), ("e_p", ORANGE, 0.17)]):
            v = [float(c["equal_error_time_ratio"]) for c in comps
                 if c["study"] == study and c["timer"] == "wall_s" and c["component"] == comp
                 and c["equal_error_time_ratio"] and sel(c)
                 and (study != "corpora_timing" or c["control"] == "Tuned pair")]
            if not v:
                continue
            ax.scatter(v, i + dy + rng.uniform(-0.07, 0.07, len(v)), s=5, color=col, alpha=0.45, lw=0,
                       label=("Velocity" if comp == "e_u" else "Pressure") if i == 0 else None)
            ax.plot(np.exp(np.mean(np.log(v))), i + dy, "D", color=col, ms=4.6, mfc="white", mew=1.0,
                    label=("Geometric mean" if comp == "e_u" else None) if i == 0 else None)
        ylabels.append(lab)
    ax.set_yticks(range(len(groups)), ylabels)
    ax.set_ylim(len(groups) - 0.45, -0.55)
    ax.set_xscale("log")
    ax.set_xticks([0.8, 0.9, 1, 1.2, 1.5, 2], ["0.8", "0.9", "1", "1.2", "1.5", "2"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Ratio of wall times at equal error (above 1: the control is faster)")
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, ncol=4, frameon=False, loc="outside lower center")
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    if str(out).endswith(".pdf"):
        fig.savefig(str(out)[:-4] + ".png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
