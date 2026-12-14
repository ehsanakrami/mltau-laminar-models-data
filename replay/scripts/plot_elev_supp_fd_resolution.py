#!/usr/bin/env python3
"""Finite-difference resolution of the fixed-history derivative (supplement).

supp_fd_resolution.pdf
    (a) absolute and (b) relative discrepancy between the fixed-history
    adjoint derivative g_H and the central difference d_h, against the
    log-coefficient step h, for the original (1e-12/1e-11) and the tighter
    (1e-14/1e-13) Newton tolerances.  Lines: quadrature order 19; bands: the
    spread between orders 19 and 39.  (a) carries an h^2 guide anchored at the
    coarsest original-tolerance point, (b) the relative limit 1e-3.

Data: verification/supp_figure_data/fd_resolution/resolution_readback.json
(copy of the archived independent readback; see the README there).
``--extract --archive DIR`` re-copies it from the authors' archive after checking its SHA-256.

Every plotted value is written to the log; the script stops if the stored
relative discrepancy differs from |g - d_h| / max(|g|, |d_h|, 1e-12).
"""

from __future__ import annotations

import argparse
import hashlib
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
DATA = ROOT / "verification" / "supp_figure_data" / "fd_resolution"
OUT = ROOT / "figures" / "elev_20261213"
#: authors' archive (read only; --extract only): path relative to the archive directory
ARCHIVE_SOURCES = {"readback": "runs/2026-10-15_mltau_pressure_wsl_diagnostic_v1/"
                               "RESOLUTION_INDEPENDENT_READBACK.json"}
SHA = "d5e605bd9586e70e6c998844bc2eddd4dbed54c36f0ca95792fd7ff7d87879d1"

SETTINGS = (("original", r"Newton tolerances $10^{-12}/10^{-11}$",
             dict(color=fs.OKABE_ITO["blue"], marker="o", ls="-", mfc=fs.OKABE_ITO["blue"])),
            ("tight", r"Newton tolerances $10^{-14}/10^{-13}$",
             dict(color=fs.OKABE_ITO["vermilion"], marker="s", ls=(0, (5, 2)), mfc="white")))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    src = sources["readback"]
    DATA.mkdir(parents=True, exist_ok=True)
    digest = sha256(src)
    assert digest == SHA, digest
    shutil.copyfile(src, DATA / "resolution_readback.json")
    (DATA / "README.md").write_text(
        "# Finite-difference resolution data\n\n"
        "`resolution_readback.json` is an unchanged copy of the independent readback of the\n"
        "finite-difference resolution diagnostic (seven steps h, both signs combined in a central\n"
        "difference, quadrature orders 19 and 39, two pairs of Newton tolerances).\n\n"
        f"Source: authors' archive, `{sources.relative('readback')}`\n\nSHA-256: `{digest}`\n")
    return digest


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
        print("copied, sha256", extract(args.archive))
    fd = json.loads((DATA / "resolution_readback.json").read_text())
    assert fd["passed"] and fd["raw_native_calls"] == 60
    log = [f"font backend: {fs.BACKEND}"]

    fig, axes = plt.subplots(1, 2, figsize=fs.size(1.0, 2.45, supplement=True))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.28, wspace=0.30)
    for setting, label, sty in SETTINGS:
        groups = sorted([g for g in fd["groups"] if g["setting"] == setting], key=lambda g: g["q"])
        assert [g["q"] for g in groups] == [19, 39]
        for g in groups:
            for c in g["checks"]:
                rel = c["absolute_mismatch"] / max(abs(c["adjoint"]), abs(c["finite_difference"]), 1e-12)
                assert abs(rel - c["relative_mismatch"]) <= 1e-12 * rel, c
                assert abs(abs(c["adjoint"] - c["finite_difference"]) - c["absolute_mismatch"]) \
                    <= 1e-6 * c["absolute_mismatch"], c
        order = np.argsort([c["h"] for c in groups[0]["checks"]])
        h = np.array([c["h"] for c in groups[0]["checks"]])[order]
        assert np.all(h == np.array([c["h"] for c in groups[1]["checks"]])[order])
        for ax, key in zip(axes, ("absolute_mismatch", "relative_mismatch")):
            y = np.array([[c[key] for c in g["checks"]] for g in groups])[:, order]
            ax.fill_between(h, y.min(0), y.max(0), color=sty["color"], alpha=0.25, lw=0, zorder=2)
            ax.plot(h, y[0], lw=1.1, ms=4.2, mew=0.8, mec=sty["color"], zorder=3, **sty)
            for hh, a, b in zip(h, y[0], y[1]):
                log.append(f"{key} {setting} h={hh:.6g}: q19={a:.6e} q39={b:.6e}")
    coarse = next(g for g in fd["groups"] if g["setting"] == "original" and g["q"] == 19)
    coarse = max(coarse["checks"], key=lambda c: c["h"])
    hg = np.geomspace(5.6e-5, 4.0e-3, 50)
    axes[0].plot(hg, coarse["absolute_mismatch"] * (hg / coarse["h"]) ** 2, color=fs.PARITY_GREY,
                 ls=(0, (1, 1.5)), lw=0.9, zorder=1)
    fs.annotate(axes[0], 1.6e-4, coarse["absolute_mismatch"] * (1.6e-4 / coarse["h"]) ** 2,
                r"$h^2$", dx_pt=4, dy_pt=-4, va="top")
    axes[1].axhline(1e-3, color=fs.DARK_GREY, ls=(0, (4, 2)), lw=0.8, zorder=1)
    axes[1].text(6.6e-5, 1.12e-3, r"limit $10^{-3}$", fontsize=fs.TICK_PT, color=fs.DARK_GREY,
                 ha="left", va="bottom")
    log.append(f"h^2 guide anchored at h={coarse['h']}, |g-d_h|={coarse['absolute_mismatch']:.6e}")
    for ax, ylab in zip(axes, (r"$|g_H-d_h|$",
                               r"$|g_H-d_h|\,/\max(|g_H|,|d_h|)$")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(5.2e-5, 4.8e-3)
        ax.set_xticks([6.25e-5, 2.5e-4, 1e-3, 4e-3],
                      [r"$6.25\cdot10^{-5}$", r"$2.5\cdot10^{-4}$", r"$10^{-3}$", r"$4\cdot10^{-3}$"])
        ax.minorticks_off()
        ax.set_xlabel(r"log-multiplier step $h$")
        ax.set_ylabel(ylab)
    axes[0].set_ylim(1e-12, 2.5e-8)
    axes[1].set_ylim(2e-5, 0.07)
    for ax, letter in zip(axes, "ab"):
        fs.panel_label(ax, letter)
    handles = [Line2D([], [], lw=1.1, ms=4.2, mew=0.8, mec=s["color"], label=lab, **s)
               for _, lab, s in SETTINGS]
    handles.append(Patch(color=fs.DARK_GREY, alpha=0.25, lw=0, label="spread, orders 19/39"))
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.53, -0.005),
               columnspacing=1.0)
    lt.save_subset(fig, args.out / "supp_fd_resolution.pdf")
    text = "\n".join(log) + "\n"
    if args.log:
        args.log.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
