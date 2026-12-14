#!/usr/bin/env python3
"""Steady DFG, vector-Laplacian viscous form: discrepancies relative to SH (supplement).

supp_dfg_vector_ratios.pdf
    (a) velocity and (b) raw-pressure discrepancy relative to same-form SH on
    the three meshes, for the metric law with the physical time scale
    ("metric (phys.)"; archive arm mrss), the tuned pair and the
    fits B_8, R_D and R_S.  Fit 1 of each kind: marker and line at the
    finest reference and quadrature order six, with a bar spanning the two
    reference meshes and quadrature orders four and six; fits 2 and 3 of
    R_D and R_S: small markers.  Arm styles as in the article's cylinder
    figure; B_8 as in the symmetric-stress companion figure.  Fits of
    corpus A: line, marker and bar; corpora B and C: small markers.

Data: verification/supp_figure_data/dfg_contract/scores_vector_laplacian.json
(the vector-Laplacian score rows of the two archived analysis records; README
there; ``--extract --archive DIR`` rebuilds it from the authors' archive).  Checks: the ranges quoted in the text for the six R_D/R_S fits
(velocity 0.17-0.37 and raw pressure 0.20-0.29 times SH over the three
meshes, finest reference, order six) are recomputed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import figstyle as fs
import elev_supp_linetools as lt
import elev_archive as ea

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification" / "supp_figure_data" / "dfg_contract"
OUT = ROOT / "figures" / "elev_20261213"
#: authors' archive (read only; --extract only): paths relative to the archive directory
ARCHIVE_SOURCES = {"contract_analysis": "runs/2026-09-20_mltau_dfg_contract/receipts/analysis.json",
                   "completion_audit": "runs/2026-09-21_mltau_dfg_completion/receipts/extra_audit.json"}
ARMS = (("mrss", "metric"), ("fixed", "tuned pair"), ("blind8_0", "B_8"),
        ("rdeploy_0", "R_D"), ("rsecant_0", "R_S"))
EXTRA = (("blind8_1", "B_8"), ("blind8_2", "B_8"), ("rdeploy_1", "R_D"), ("rdeploy_2", "R_D"), ("rsecant_1", "R_S"), ("rsecant_2", "R_S"))
LEVELS = ("coarse", "medium", "fine")
#: legend text where it differs from figstyle.METHODS (the metric arm uses the physical time scale)
LEGEND = {"metric": "metric (phys.)", "B_8": r"$B_8$"}
B8 = dict(color=fs.DARK_GREY, marker="s", ls=(0, (3, 1, 1, 1)), mfc="white", mec=fs.DARK_GREY)


def arm_style(name, **kw):
    if name == "B_8":
        out = dict(B8, ms=4.0, mew=0.8, lw=1.0)
        out.update(kw)
        return out
    return fs.line(name, ms=4.2, lw=1.0, **kw)


def extract(archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    DATA.mkdir(parents=True, exist_ok=True)
    rows, lines = [], ["# Steady DFG (vector-Laplacian form): discrepancy scores", ""]
    for name in ARCHIVE_SOURCES:
        src = sources[name]
        sc = json.loads(src.read_text())["scores"]
        keep = [r for r in sc if r["form"] == "vector_laplacian"]
        rows += keep
        lines.append(f"* {len(keep)} rows (form = vector_laplacian) of the `scores` list of "
                     f"`{sources.relative(name)}` in the authors' archive (SHA-256 `{lt.sha256(src)}`)")
    (DATA / "scores_vector_laplacian.json").write_text(json.dumps(rows, indent=1) + "\n")
    lines.append("\n`scores_vector_laplacian.json` holds these rows unchanged.")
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
    scores = json.loads((DATA / "scores_vector_laplacian.json").read_text())

    def rows(arm, level):
        rr = [r for r in scores if r["mesh"] == level and r["arm"] == arm]
        assert len(rr) == 4, (arm, level, len(rr))      # 2 references x 2 quadrature orders
        return rr

    fig, axes = plt.subplots(1, 2, figsize=fs.size(1.0, 2.55, supplement=True), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.93, bottom=0.33, wspace=0.08)
    offs = np.linspace(-0.16, 0.16, len(ARMS))
    allv = {}
    for ax, (key, what), letter in zip(axes, (("velocity_L2_over_SH", "velocity"),
                                              ("pressure_raw_L2_over_SH", "raw pressure")), "ab"):
        fs.parity(ax, 1.0, "h")
        for (arm, name), off in zip(ARMS, offs):
            c, lo, hi = [], [], []
            for lv in LEVELS:
                rr = rows(arm, lv)
                c.append(next(r[key] for r in rr if r["reference"] == "fine" and r["quadrature"] == 6))
                lo.append(min(r[key] for r in rr))
                hi.append(max(r[key] for r in rr))
                log.append(f"({letter}) {what} {arm} ({name}) {lv}: ratio={c[-1]:.6f} "
                           f"range=[{lo[-1]:.6f}, {hi[-1]:.6f}]")
                allv.setdefault((key, arm), []).append(c[-1])
            x = np.arange(3) + off
            st = arm_style(name)
            ax.vlines(x, lo, hi, color=st["color"], lw=1.6, alpha=0.55, zorder=2)
            ax.plot(x, c, zorder=3, **st)
        for arm, name in EXTRA:
            off = offs[[n for _, n in ARMS].index(name)]
            c = []
            for lv in LEVELS:
                c.append(next(r[key] for r in rows(arm, lv) if r["reference"] == "fine"
                              and r["quadrature"] == 6))
                log.append(f"({letter}) {what} {arm} ({name}) {lv}: ratio={c[-1]:.6f}")
                allv.setdefault((key, arm), []).append(c[-1])
            st = arm_style(name)
            ax.plot(np.arange(3) + off, c, ls="none", marker=st["marker"], ms=2.6, mfc=st["mfc"],
                    mec=st["mec"], mew=0.6, zorder=2.5)
        ax.set_yscale("log")
        ax.set_ylim(0.13, 1.15)
        ax.set_yticks([0.15, 0.2, 0.3, 0.5, 0.7, 1.0], ["0.15", "0.2", "0.3", "0.5", "0.7", "1"])
        ax.minorticks_off()
        ax.set_xlim(-0.4, 2.4)
        ax.set_xticks(range(3), [r"$2160$", r"$8250$", r"$33\,000$"])
        ax.set_xlabel(r"$Q_1$ cells")
        ax.text(0.03, 0.04, what, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=fs.TICK_PT, color=fs.DARK_GREY)
        fs.panel_label(ax, letter)
    axes[0].set_ylabel("discrepancy / SH")
    fits = [a for a, _ in ARMS + EXTRA if a.startswith(("rdeploy", "rsecant"))]
    for key, lo, hi in (("velocity_L2_over_SH", 0.17, 0.37), ("pressure_raw_L2_over_SH", 0.20, 0.29)):
        v = [x for a in fits for x in allv[(key, a)]]
        log.append(f"text check {key}: R_D/R_S fits over all meshes {min(v):.4f}-{max(v):.4f} (text {lo}-{hi})")
        assert (round(min(v), 2), round(max(v), 2)) == (lo, hi)
    handles = [Line2D([], [], label=LEGEND.get(n, fs.METHODS.get(n, {}).get("tex"))
                      + ("-A" if n in ("B_8", "R_D", "R_S") else ""), **arm_style(n))
               for _, n in ARMS]
    handles.append(Line2D([], [], ls="none", marker="p", ms=2.6, mfc="white", mec="black", mew=0.6,
                          label="corpora B, C"))
    handles.append(Line2D([], [], color="black", lw=1.6, alpha=0.55, label="reference/order range"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.54, -0.01),
               columnspacing=1.3)
    lt.save_subset(fig, args.out / "supp_dfg_vector_ratios.pdf")
    log.write(args.log)


if __name__ == "__main__":
    main()
