#!/usr/bin/env python3
"""Centred (mean-preserving) pressure ridge at fixed amplitudes (supplement).

supp_mean_preserving_frontier.pdf
    Geometric-mean ratios to the same-target constant of the mean-free
    pressure error (x) and of the divergence norm e_div (y) on the twelve
    common SH--constant--target pairs, for the constant (beta = 0), the
    centred ridge at beta = 0.25, 0.5, 1 and the uncentred ridge (control).
    The limits 0.95 (pressure) and 1.02 (divergence) of the criterion are
    drawn; the corner where both hold is shaded.

Data: verification/supp_figure_data/mean_preserving/{AGGREGATES_FE24.json,
ALL16_FE24.csv} (unchanged copies; README there).  ``--extract --archive DIR``
re-copies them from the authors' archive after checking their SHA-256.

Checks: the aggregate ratios are recomputed from the per-configuration
errors (common pairs = SH, constant and arm all accepted) to 1e-12, and the
pair count (12) and the four-decimal values of the summary table are
asserted.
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
DATA = ROOT / "verification" / "supp_figure_data" / "mean_preserving"
OUT = ROOT / "figures" / "elev_20261213"
#: authors' archive (read only; --extract only): path relative to the archive directory
ARCHIVE_SOURCES = {"result_audit": "runs/2026-10-20_mltau_visual_novelty_audit/"
                                   "calibration_preserving_20261020/result_audit"}
FILES = {"AGGREGATES_FE24.json": "4285f0a5097201100f815569d21039e72590d4ceeb975937df8ae5e96ac774f6", "ALL16_FE24.csv": "fc1f7605d0ee605f7ec62b9396813e63e745514755b5be63ad31e0366d4e52d7"}
# values printed in the supplement table (G_u, G_p, G_D), four decimals
TABLE = {"old_ridge": (0.9289, 0.8300, 1.0138), "a025": (0.9861, 0.9776, 1.0064),
         "a050": (0.9707, 0.9526, 1.0129), "a100": (0.9239, 0.8773, 1.0254)}
BETA = {"constant": 0.0, "a025": 0.25, "a050": 0.5, "a100": 1.0}
NORMS = ("velocity_L2", "p_L2", "div_L2")


def extract(archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    ARCH = sources["result_audit"]
    DATA.mkdir(parents=True, exist_ok=True)
    lines = ["# Mean-preserving (centred) pressure ridge: aggregate and per-configuration errors", "",
             "Unchanged copies of the result audit of the centred-ridge test (sixteen development",
             "configurations, quadrature order 24).", ""]
    for name, pin in FILES.items():
        digest = lt.sha256(ARCH / name)
        assert digest == pin, (name, digest)
        shutil.copyfile(ARCH / name, DATA / name)
        lines.append(f"* `{name}`: authors' archive, `{sources.relative('result_audit')}/{name}`, "
                     f"SHA-256 `{digest}`")
    (DATA / "README.md").write_text("\n".join(lines) + "\n")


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
    agg = {a["arm"]: a for a in json.loads((DATA / "AGGREGATES_FE24.json").read_text())}
    with (DATA / "ALL16_FE24.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16
    for arm in ("old_ridge", "a025", "a050", "a100"):
        common = [r for r in rows if r["sh_admitted"] == "True" and r["constant_admitted"] == "True"
                  and r[f"{arm}_admitted"] == "True"]
        assert len(common) == 12 == agg[arm]["common_pairs"], arm
        for k, norm in enumerate(NORMS):
            g = lt.gm([float(r[f"{arm}_{norm}"]) / float(r[f"constant_{norm}"]) for r in common])
            assert abs(g - agg[arm]["ratios"][norm]) < 1e-12, (arm, norm, g)
            assert round(g, 4) == TABLE[arm][k] or abs(g - TABLE[arm][k]) < 5.01e-5, (arm, norm, g)
        log.append(f"{arm}: G_u={agg[arm]['ratios']['velocity_L2']:.10f} "
                   f"G_p={agg[arm]['ratios']['p_L2']:.10f} G_div={agg[arm]['ratios']['div_L2']:.10f} "
                   f"(recomputed from 12 common pairs, |diff|<1e-12)")

    fig, ax = plt.subplots(figsize=fs.size(0.72, 2.55, supplement=True))
    fig.subplots_adjust(left=0.135, right=0.975, top=0.955, bottom=0.30)
    xlim, ylim = (0.805, 1.02), (0.996, 1.031)
    ax.fill_between([xlim[0], 0.95], ylim[0], 1.02, color="#EBEBEB", lw=0, zorder=0)
    ax.axvline(0.95, color=fs.DARK_GREY, ls=(0, (4, 2)), lw=0.8, zorder=1)
    ax.axhline(1.02, color=fs.DARK_GREY, ls=(0, (4, 2)), lw=0.8, zorder=1)
    ax.text(0.947, 0.9975, r"$G_p\le0.95$", ha="right", va="bottom", fontsize=fs.TICK_PT,
            color=fs.DARK_GREY)
    ax.text(0.81, 1.0207, r"$G_{\mathrm{div}}\le1.02$", ha="left", va="bottom",
            fontsize=fs.TICK_PT, color=fs.DARK_GREY)
    path = ["constant", "a025", "a050", "a100"]
    xs = [agg[a]["ratios"]["p_L2"] for a in path]
    ys = [agg[a]["ratios"]["div_L2"] for a in path]
    ax.plot(xs, ys, color=fs.OKABE_ITO["blue"], lw=0.9, ls=(0, (5, 2)), zorder=2)
    ax.plot(xs[1:], ys[1:], ls="none", marker="o", ms=4.6, mfc=fs.OKABE_ITO["blue"],
            mec=fs.OKABE_ITO["blue"], zorder=3)
    ax.plot([xs[0]], [ys[0]], **fs.marker("same-target constant", ms=5.2, zorder=4))
    offs = {"constant": (-5, -3, "right", "top"), "a025": (5, -1, "left", "top"),
            "a050": (5, -1, "left", "top"), "a100": (5, 0, "left", "center")}
    for a, x, y in zip(path, xs, ys):
        dx, dy, ha, va = offs[a]
        fs.annotate(ax, x, y, rf"$\beta={BETA[a]:g}$", dx_pt=dx, dy_pt=dy, ha=ha, va=va,
                    color="black")
    xo, yo = agg["old_ridge"]["ratios"]["p_L2"], agg["old_ridge"]["ratios"]["div_L2"]
    ax.plot([xo], [yo], **fs.marker("pressure ridge", ms=5.2, mfc="white", zorder=4))
    fs.annotate(ax, xo, yo, "uncentred ridge", dx_pt=5, dy_pt=0, color="black")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([0.85, 0.90, 0.95, 1.00])
    ax.set_yticks([1.00, 1.01, 1.02, 1.03])
    ax.set_xlabel(r"$G_p$, GM ratio of $e_p$ to the constant")
    ax.set_ylabel(r"$G_{\mathrm{div}}$, GM ratio of $e_{\mathrm{div}}$")
    handles = [fs.handle("same-target constant", label=r"same-target constant ($\beta=0$)"),
               Line2D([], [], color=fs.OKABE_ITO["blue"], lw=0.9, ls=(0, (5, 2)), marker="o",
                      ms=4.6, label=r"centred ridge, amplitude $\beta$"),
               fs.handle("pressure ridge", label="uncentred ridge (control)", mfc="white"),
               Patch(color="#EBEBEB", lw=0, label="both aggregate limits met")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.01),
               columnspacing=1.2)
    lt.save_subset(fig, args.out / "supp_mean_preserving_frontier.pdf")
    log.write(args.log)


if __name__ == "__main__":
    main()
