#!/usr/bin/env python3
"""Export vector verification and deployment figures from curated records."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification"
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#5A5F66"
STYLE = {
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def save(fig, target):
    fig.savefig(target, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=9.4, pad=6)
    ax.grid(which="major", color="#dce1e4", axis="y")
    ax.set_axisbelow(True)


def taylor_green(target):
    d = json.loads((DATA / "native_tgv_results.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(6.55, 2.45), layout="constrained")
    a, b, c = axes
    panel(a, "(a) Spatial refinement")
    rows = [d["cases"][f"space_tm_{n}"] for n in d["admitted_spatial_grids"]]
    h = np.array([1/r["n"] for r in rows])
    for metric, color, marker, power, label in [
        ("velocity_l2", BLUE, "o", 2, r"$L^2$"),
        ("velocity_h1_seminorm", ORANGE, "s", 1, r"$H^1$ seminorm"),
    ]:
        e = np.array([r[metric] for r in rows])
        a.loglog(h, e, marker=marker, color=color, ms=4, label=label)
        a.loglog(h, 1.28*e[-1]*(h/h[-1])**power, ":", color=color, lw=0.8)
    a.set_xticks([1/16, 1/24, 1/32], ["1/16", "1/24", "1/32"])
    a.xaxis.set_minor_locator(FixedLocator([]))
    a.invert_xaxis()
    a.set_xlabel(r"Cell width $h$")
    a.set_ylabel("Velocity error")
    a.legend(frameon=False, loc="center right", handlelength=1.2)
    a.text(.03, .03, r"$8^2$ stopped (16/80)", transform=a.transAxes,
           fontsize=8.2, color=GRAY)

    panel(b, "(b) Time refinement")
    dt = [d["cases"][f"time_tm_{i}"]["dt"] for i in range(3)]
    for model, color, marker, label in [
        ("tm", BLUE, "o", "TM"), ("sh", ORANGE, "s", "SH"),
    ]:
        diffs = d["temporal"][model]["adjacent_deltas"]
        b.loglog(dt, diffs, marker=marker, ms=4, color=color, label=label)
    b.set_xticks(dt, ["0.01", "0.005", "0.0025"])
    b.xaxis.set_minor_locator(FixedLocator([]))
    b.invert_xaxis()
    b.set_xlabel(r"Coarser step $\Delta t$")
    b.set_ylabel(r"Adjacent $L^2$ difference")
    b.legend(frameon=False, loc="center right", handlelength=1.2)

    panel(c, "(c) Kinetic energy")
    t = np.linspace(0, 1.6, 201)
    c.semilogy(t, np.exp(-4*(2*np.pi)**2*0.01*t)/4, color=GRAY, ls="--", label="Exact")
    for name, color, marker, label in [("long_tm", BLUE, "o", "TM"), ("long_sh", ORANGE, "s", "SH")]:
        r = d["long"][name]
        c.semilogy([x["time"] for x in r], [x["energy"] for x in r], color=color,
                   marker=marker, markevery=4, ms=3, label=label)
    c.set_yticks([.02, .05, .1, .2], ["0.02", "0.05", "0.10", "0.20"])
    c.set_xticks([0, .4, .8, 1.2, 1.6], ["0", "0.4", "0.8", "1.2", "1.6"])
    c.yaxis.set_minor_locator(FixedLocator([]))
    c.set_xlabel("Time")
    c.set_ylabel("Mean kinetic energy")
    c.legend(frameon=False, loc="upper right", handlelength=1.4)
    save(fig, target)


def residual_factorial(target):
    d = json.loads((DATA / "oseen_q1_factorial_results.json").read_text())
    rows = {(r["n"], r["residual"], r["multiplier"]): r["cases"]["mms"] for r in d["cases"]}
    grids = sorted({n for n, _, _ in rows})
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.35), layout="constrained")
    for ax, title, metric in zip(
        axes, ("(a) Velocity error", "(b) Pressure error"), ("velocity_l2", "pressure_l2")
    ):
        panel(ax, title)
        ax.axhline(1, ls=":", lw=0.9, color=GRAY)
        for residual, color, marker, label in [
            ("vector", BLUE, "o", "Vector Laplacian"),
            ("full", ORANGE, "s", "Full strong stress"),
        ]:
            ratios = [rows[n, residual, .249][metric]/rows[n, residual, 1.][metric] for n in grids]
            ax.plot(grids, ratios, marker=marker, ms=4, color=color, label=label)
        ax.set_xticks(grids)
        ax.set_xlabel(r"Cells per side $n$")
    axes[0].set_ylabel(r"$c=0.249$ error / $c=1$ error")
    axes[1].legend(frameon=False, loc="lower left", handlelength=1.4)
    save(fig, target)


def deployment_cost(target):
    with (DATA / "deployment_plot_data.csv").open(newline="") as stream:
        rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.9), sharey=True, layout="constrained")
    for ax, start, tag in zip(axes, ("warm", "cold"), ("(a)", "(b)")):
        panel(ax, f"{tag} {start.capitalize()} start")
        ax.axvline(1, ls=":", color=GRAY, lw=0.9)
        for control, color, marker in [("matched constant", BLUE, "s"), ("descriptor ridge", ORANGE, "D")]:
            group = [r for r in rows if r["start"] == start and r["comparator"] == control]
            values = np.array([float(r["gm_wall_ratio_point"]) for r in group])
            lo, hi = [np.array([float(r[key]) for r in group])
                      for key in ("ci95_lower_q0025", "ci95_upper_q0975")]
            ax.errorbar(values, [float(r["y_position"]) for r in group],
                        xerr=[values-lo, hi-values], fmt=marker, ms=3.5,
                        color=color, capsize=2, lw=0.9, label=control)
        ax.set_xlim(.995, 1.16)
        ax.set_xticks([1, 1.05, 1.10, 1.15], ["1.00", "1.05", "1.10", "1.15"])
        ax.set_xlabel("Network / control wall time")
    axes[0].set_yticks(range(6), [r"$R_D$-A", r"$R_S$-A", r"$R_D$-B",
                                  r"$R_S$-B", r"$R_D$-C", r"$R_S$-C"])
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="outside lower center")
    save(fig, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures"/"cmame_20261211")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        taylor_green(args.out/"taylor_green.pdf")
        residual_factorial(args.out/"residual_factorial.pdf")
        deployment_cost(args.out/"deployment_cost.pdf")


if __name__ == "__main__":
    main()
