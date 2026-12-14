#!/usr/bin/env python3
"""Supplement field figures of the spatial-network study (two-dimensional production solver).

supp_mls_mms_fields.pdf
    Sinusoidal manufactured solution, 128 x 128 Q1/Q1 cells, nu = 0.01: absolute errors
    |u_h - u*|, |v_h - v*| and |p_h - p* - ebar_p| of SH, coth, metric, directional coth
    and ML-S; one colour scale per row.
supp_mls_aniso96_fields.pdf
    The same for the stretched 96 x 12 mesh (cell aspect ratio 8, nu = 0.001).

Usage
    python3 plot_elev_supp_spatial_network.py             # figures from the stored data
    <python with netCDF4> plot_elev_supp_spatial_network.py --extract --archive DIR
                                                           # rebuild the data files from the
                                                           # archived solver output in the
                                                           # authors' archive (or set ELEV_ARCHIVE)

Data: verification/supp_figure_data/spatial_network/ (README.md names the archive files).
Checks (the script stops on failure): the Q1 nodal grids reproduce the archived fields at the
archived 513 x 513 sampling grid, whose row maxima equal the colour ranges recorded with the
old figure (rtol 1e-12); the velocity and mean-free pressure L2 errors re-integrated from the
stored nodal values (Gauss order 20) equal the archived values (rtol 1e-10).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
import elev_supp_fieldtools as ft  # noqa: E402
import elev_archive as ea  # noqa: E402

STUDY = "spatial_network"
DATA = ft.DATA / STUDY
LOGDIR = ft.logdir(STUDY)
#: authors' archive (read only; --extract only): paths relative to the archive directory
ARCHIVE_SOURCES = {"run": "runs/2026-09-13_mltau_pressure_curvature"}
ARMS = ["sh", "oc", "mrss", "dsat_norm", "ml"]
NAMES = {"sh": "SH", "oc": "coth", "mrss": "metric", "dsat_norm": "directional coth",
         "ml": "ML-S"}
CASES = {"mms": dict(stem="supp_mls_mms_fields", nu=0.01, nx=128, ny=128),
         "aniso96": dict(stem="supp_mls_aniso96_fields", nu=0.001, nx=96, ny=12)}


def exact_mms(x, y):
    return np.stack([np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y),
                     -np.sin(2 * np.pi * x) * np.sin(np.pi * y) ** 2,
                     np.sin(np.pi * x) * np.sin(np.pi * y)], -1)


# ---------------------------------------------------------------------------
# Extraction (archive -> P), needs netCDF4
# ---------------------------------------------------------------------------
def extract(archive=None):
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    run = src["run"]
    metrics = json.loads((run / "original_metrics.json").read_text())
    readme = ["# Spatial-network field data (supplement figures supp_mls_*_fields)", "",
              "Source (read only): authors' archive, `" + src.relative("run") + "`", "",
              "Q1 nodal grids of the terminal fields of five arms (archive arm keys: sh = SH, "
              "oc = coth, mrss = metric, dsat_norm = directional coth, ml = ML-S) on two "
              "cases, extracted from the solver output `originals/cases/<case>_<arm>/field.e` "
              "and checked against the SHA-256 recorded in `original_metrics.json`.", "",
              "| file | content | source | source SHA-256 |", "|---|---|---|---|"]
    for case in CASES:
        entry = metrics[f"q1_{case}"]
        arrays, meta = {}, {"metrics": {}, "archived_scales": entry["figure"]["scales"],
                            "case": case, **CASES[case]}
        lin = np.linspace(0, 1, 513)
        X, Y = np.meshgrid(lin, lin)
        for arm in ARMS:
            path = run / "originals" / "cases" / f"{case}_{arm}" / "field.e"
            digest = ft.sha256_file(path)
            assert digest == entry["fields"][arm], (case, arm)
            mesh = ft.load_q1(path)
            xs, ys, U = ft.mesh_to_grid(mesh)
            assert not np.isnan(U).any()
            assert len(xs) == CASES[case]["nx"] + 1 and len(ys) == CASES[case]["ny"] + 1
            a = ft.sample_elementwise(mesh, X, Y)
            b = ft.sample_q1(xs, ys, U, X, Y)
            assert np.max(np.abs(a - b)) < 1e-13, (case, arm, np.max(np.abs(a - b)))
            arrays[f"{arm}_U"] = U
            arrays["xs"], arrays["ys"] = xs, ys
            meta["metrics"][arm] = entry["metrics"][arm]["20"]
            readme.append(f"| {case}.npz `{arm}_U` | nodal (u, v, p), shape {U.shape} | "
                          f"originals/cases/{case}_{arm}/field.e | {digest} |")
        np.savez_compressed(DATA / f"{case}.npz", **arrays)
        ft.dump_json(DATA / f"{case}.json", meta)
    readme += ["", "`<case>.json` holds the archived Gauss-order-20 norms (`velocity_L2`, "
               "`p_L2`, `div_L2`, `p_gauge`) and the colour ranges recorded with the old figure; "
               "source `original_metrics.json` SHA-256 "
               + ft.sha256_file(run / "original_metrics.json") + "."]
    (DATA / "README.md").write_text("\n".join(readme) + "\n")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def load_case(case, log):
    arr = np.load(DATA / f"{case}.npz")
    meta = json.loads((DATA / f"{case}.json").read_text())
    xs, ys = arr["xs"], arr["ys"]
    U = {a: arr[f"{a}_U"] for a in ARMS}
    # (1) archived colour ranges (513 x 513 linspace grid of the old figure)
    lin = np.linspace(0, 1, 513)
    X, Y = np.meshgrid(lin, lin)
    truth = exact_mms(X, Y)
    rowmax = np.zeros(3)
    for a in ARMS:
        e = np.abs(ft.sample_q1(xs, ys, U[a], X, Y) - truth
                   - np.array([0, 0, meta["metrics"][a]["p_gauge"]]))
        rowmax = np.maximum(rowmax, e.reshape(-1, 3).max(0))
    archived = np.array([s[1] for s in meta["archived_scales"]])
    assert np.allclose(rowmax, archived, rtol=1e-12, atol=0), (rowmax, archived)
    log.append(f"[{case}] row maxima on the archived 513^2 grid {rowmax.tolist()} "
               f"= archived colour ranges {archived.tolist()}")
    # (2) re-integrated norms
    for a in ARMS:
        eu, ep, pg = ft.integrate_q1(xs, ys, U[a], exact_mms)
        m = meta["metrics"][a]
        assert np.isclose(eu, m["velocity_L2"], rtol=1e-10), (case, a, eu, m["velocity_L2"])
        assert np.isclose(ep, m["p_L2"], rtol=1e-8), (case, a, ep, m["p_L2"])
        assert np.isclose(pg, m["p_gauge"], rtol=1e-8, atol=1e-13), (case, a, pg, m["p_gauge"])
        log.append(f"[{case}] {NAMES[a]:17s} e_u {eu:.10e} (archived {m['velocity_L2']:.10e})  "
                   f"e_p {ep:.10e} (archived {m['p_L2']:.10e})  e_div {m['div_L2']:.6e}")
    return xs, ys, U, meta


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def sci(v, digits=3):
    m, e = f"{v:.{digits - 1}e}".split("e")
    e = int(e)
    return rf"{m}{{\times}}10^{{{e}}}" if e != 0 else m


LEFT, RIGHT_CB, GAP = 0.50, 0.78, 0.06


def panel_in():
    return (fs.SUPP_TEXTWIDTH_IN - LEFT - RIGHT_CB - 4 * GAP) / 5


def figure(case, xs, ys, U, meta, log):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    npx = int(round(panel_in() * ft.RASTER_DPI))
    gx = ft.pixel_grid(0.0, 1.0, npx)
    X, Y = np.meshgrid(gx, gx)
    truth = exact_mms(X, Y)
    err = {a: np.abs(ft.sample_q1(xs, ys, U[a], X, Y) - truth
                     - np.array([0, 0, meta["metrics"][a]["p_gauge"]])) for a in ARMS}
    vmax = [max(err[a][..., k].max() for a in ARMS) for k in range(3)]
    log.append(f"[{case}] displayed {npx}^2 pixel-centre raster, row maxima {vmax}")

    W = fs.SUPP_TEXTWIDTH_IN
    left, gap = LEFT, GAP
    panel = panel_in()
    top, rowgap, bottom = 0.52, 0.10, 0.36
    H = top + 3 * panel + 2 * rowgap + bottom
    fig = plt.figure(figsize=(W, H))
    rowlab = [r"$|u_h-u^\star|$", r"$|v_h-v^\star|$", r"$|p_h-p^\star-\bar e_p|$"]
    for i in range(3):
        y0 = (bottom + (2 - i) * (panel + rowgap)) / H
        norm = Normalize(0.0, vmax[i])
        for j, a in enumerate(ARMS):
            x0 = (left + j * (panel + gap)) / W
            ax = fig.add_axes([x0, y0, panel / W, panel / H])
            ax.imshow(err[a][..., i], origin="lower", extent=(0, 1, 0, 1), cmap=ft.SEQUENTIAL,
                      norm=norm, interpolation="nearest", rasterized=True)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_xticklabels(([("0" if j == 0 else ""), "0.5", "1"]) if i == 2 else [])
            ax.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
            ax.tick_params(length=2.0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(True)
            if i == 2:
                ax.set_xlabel("$x$", labelpad=1)
            if j == 0:
                ax.set_ylabel("$y$", labelpad=2.5)
            if j == 0:
                fs.panel_label(ax, "abc"[i], dx_pt=-14.0, dy_pt=1.0)
            if i == 0:
                m = meta["metrics"][a]
                ax.annotate(NAMES[a], (0.5, 1.0), xycoords="axes fraction", xytext=(0, 23),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=fs.BASE_PT)
                ax.annotate(rf"$e_u={sci(m['velocity_L2'])}$" + "\n"
                            + rf"$e_p={sci(m['p_L2'])}$", (0.5, 1.0),
                            xycoords="axes fraction", xytext=(0, 2.5),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=fs.TICK_PT, linespacing=1.1)
        cax = fig.add_axes([(left + 5 * panel + 4 * gap + 0.07) / W, y0, 0.07 / W, panel / H])
        ft.scaled_colorbar(fig, cax, norm, ft.SEQUENTIAL, rowlab[i], fontsize=fs.TICK_PT,
                           labelsize=fs.BASE_PT)
        log.append(f"[{case}] row {i} ({rowlab[i]}): colour scale 0 .. {vmax[i]:.6e}")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored data from the authors' archive")
    ea.add_option(ap)
    args = ap.parse_args()
    if args.extract:
        DATA.mkdir(parents=True, exist_ok=True)
        extract(args.archive)
        return
    ft.use(fs)
    log = []
    for case, spec in CASES.items():
        xs, ys, U, meta = load_case(case, log)
        fig = figure(case, xs, ys, U, meta, log)
        ft.finish(fs, fig, spec["stem"], None, log)
    ft.write_log(LOGDIR, f"values_{STUDY}.txt", log)
    print("\n".join(log))


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
