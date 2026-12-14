#!/usr/bin/env python3
"""Expanded Oseen response model: criteria fixed before fitting and mixture tests (supplement).

supp_oseen_mixture.pdf
    Error-norm ratios (not squared) of the main fit to the controls at the
    thirteen fitting viscosities, divided by their bounds: tests added after
    fitting (filled markers, solid lines: complete-mixture pressure, bound 1;
    complete-mixture velocity, limit 1.02) and criteria fixed before fitting
    (open markers, dashed lines: pressure gradient relative to C4 GLS, bound
    1; complete-mixture divergence, limit 1.02; RMS of the profile pressure
    ratios to Galerkin 0.25, target 0.9).  Pressure, velocity and divergence
    use the larger ratio to the two controls.  Direct labels name the series.

Data: verification/supp_figure_data/oseen_mixture/ (unchanged copy of the
archived figure record RESULT.json and of the audited value table; README
there; ``--extract --archive DIR`` re-copies them from the authors' archive).
Checks: every plotted value equals the audited table to 1e-12, and the
caption ranges (pressure 1.20-1.53, velocity exceedance 9-22%, divergence
1.011-1.019, RMS 0.721-0.899, gradient margins 1.1e-6 to 5.8e-5) are
recomputed.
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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification" / "supp_figure_data" / "oseen_mixture"
OUT = ROOT / "figures" / "elev_20261213"
#: authors' archive (read only; --extract only): stored file name -> archive file, listed in
#: archive_sources.json next to the stored data
ARCHIVE_SOURCES = {"RESULT.json": None, "audited_values.csv": None, "audited_controls.csv": None}
VERM, BLUE = fs.OKABE_ITO["vermilion"], fs.OKABE_ITO["blue"]
# key, label, bound, style
SERIES = (
    ("P_mixture_norm", "pressure, bound 1", 1.0,
     dict(color=VERM, marker="o", ls="-", mfc=VERM, mec=VERM)),
    ("U_mixture_normalized", "velocity, limit 1.02", 1.02,
     dict(color=VERM, marker="s", ls="-", mfc=VERM, mec=VERM)),
    ("H1_norm", "gradient vs C4 GLS, bound 1", 1.0,
     dict(color=BLUE, marker="D", ls=(0, (4, 2)), mfc="white", mec=BLUE)),
    ("D_normalized", "divergence, limit 1.02", 1.02,
     dict(color=BLUE, marker="^", ls=(0, (4, 2)), mfc="white", mec=BLUE)),
    ("named_RMS_normalized", "pressure RMS, target 0.9", 0.9,
     dict(color=BLUE, marker="v", ls=(0, (1, 1.2)), mfc="white", mec=BLUE)),
)


def extract(archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    DATA.mkdir(parents=True, exist_ok=True)
    lines = ["# Expanded Oseen response model: mixture audit values", ""]
    for name in ARCHIVE_SOURCES:
        src = sources[name]
        shutil.copyfile(src, DATA / name)
        lines.append(f"* `{name}`: unchanged copy of `{sources.relative(name)}` in the authors' "
                     f"archive (SHA-256 `{lt.sha256(src)}`)")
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
    res = json.loads((DATA / "RESULT.json").read_text())
    rows = sorted(res["rows"], key=lambda r: r["viscosity"])
    assert len(rows) == 13
    with (DATA / "audited_values.csv").open() as f:
        audited = {(r["series_key"], int(r["case_index"])): r
                   for r in csv.DictReader(line for line in f if not line.startswith("#"))}
    with (DATA / "audited_controls.csv").open() as f:
        controls = {int(r["case_index"]): r
                    for r in csv.DictReader(line for line in f if not line.startswith("#"))}
    nu = np.array([r["viscosity"] for r in rows])
    fig, ax = plt.subplots(figsize=fs.size(1.0, 2.45, supplement=True))
    fig.subplots_adjust(left=0.085, right=0.765, top=0.96, bottom=0.27)
    fs.band(ax, 1.0, 1.6, color="#F2F2F2")
    fs.parity(ax, 1.0, "h", color=fs.DARK_GREY, ls=(0, (4, 2)), lw=0.8)
    nchk = 0
    vals = {}
    for key, label, bound, sty in SERIES:
        y = np.array([r[key] for r in rows])
        for r, v in zip(rows, y):
            a = audited[(key, r["index"])]
            assert abs(float(a["plotted_ratio_to_bound"]) - v) < 1e-12
            assert abs(float(a["error_ratio"]) - v * bound) < 1e-12
            nchk += 1
            log.append(f"{key} nu={r['viscosity']:.6g}: ratio/bound={v:.10f} ratio={v * bound:.10f}")
        vals[key] = y
        ax.plot(nu, y, lw=1.0, ms=4.0, mew=0.8, zorder=3, **sty)
        dy = {"H1_norm": 5, "D_normalized": -6}.get(key, 0)
        ax.annotate(label, (nu[-1], y[-1]), xytext=(6, dy),
                    textcoords="offset points", ha="left", va="center", fontsize=fs.TICK_PT,
                    color=sty["color"], annotation_clip=False, linespacing=1.0)
    log.append(f"{nchk} plotted values equal the audited table (|diff| < 1e-12)")
    # caption numbers
    p = vals["P_mixture_norm"]
    u = vals["U_mixture_normalized"] * 1.02
    d = vals["D_normalized"] * 1.02
    rms = vals["named_RMS_normalized"] * 0.9
    margin = 1 - vals["H1_norm"]
    pmin_both = min(min(float(controls[r["index"]]["pressure_ratio_C4GLS"]),
                        float(controls[r["index"]]["pressure_ratio_Galerkin025"])) for r in rows)
    log.append(f"pressure (larger ratio) {p.min():.4f}-{p.max():.4f}; smaller of the two ratios >= {pmin_both:.4f}")
    log.append(f"velocity exceedance of 1.02: {100 * (u / 1.02 - 1).min():.2f}-{100 * (u / 1.02 - 1).max():.2f}%")
    log.append(f"divergence ratio {d.min():.4f}-{d.max():.4f}; RMS {rms.min():.4f}-{rms.max():.4f}")
    log.append(f"gradient margin {margin.min():.3e}-{margin.max():.3e}")
    assert (round(p.min(), 2), round(p.max(), 2)) == (1.20, 1.53) and round(pmin_both, 2) >= 1.19
    assert (round(100 * (u / 1.02 - 1).min()), round(100 * (u / 1.02 - 1).max())) == (9, 22)
    assert (round(d.min(), 3), round(d.max(), 3)) == (1.011, 1.019)
    assert (round(rms.min(), 3), round(rms.max(), 3)) == (0.721, 0.899)
    assert (float(f"{margin.min():.1e}"), float(f"{margin.max():.1e}")) == (1.1e-6, 5.8e-5)
    ax.set_xscale("log")
    ax.set_xlim(0.00088, 0.034)
    ax.set_xticks([0.001, 0.003, 0.01, 0.03], ["0.001", "0.003", "0.01", "0.03"])
    ax.set_xticks([], minor=True)
    ax.set_ylim(0.76, 1.58)
    ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    ax.set_xlabel(r"viscosity $\nu$")
    ax.set_ylabel("ratio / bound")
    ax.text(0.012, 1.555, "above the bound: test failed", ha="center", va="top",
            fontsize=fs.TICK_PT, color=fs.DARK_GREY)
    handles = [Line2D([], [], color=VERM, marker="o", ls="-", mfc=VERM, mec=VERM, lw=1.0, ms=4.0,
                      label="test added after fitting (filled, solid)"),
               Line2D([], [], color=BLUE, marker="D", ls=(0, (4, 2)), mfc="white", mec=BLUE, lw=1.0,
                      ms=4.0, label="criterion fixed before fitting (open, dashed)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.45, -0.01),
               columnspacing=1.6)
    lt.save_subset(fig, args.out / "supp_oseen_mixture.pdf")
    log.write(args.log)


if __name__ == "__main__":
    main()
