#!/usr/bin/env python3
"""Supplement field figure of the pressure ridge on its most favourable mesh/aspect case.

supp_ridge_mms_fields.pdf
    Sinusoidal MMS, nu = 0.014, uniform 20 x 12 Q1/Q1 cells on the unit square: exact u*, v*
    and p* - pbar* (left column) and absolute errors of SH, the same-target constant
    (c = 0.249) and the pressure ridge (rows u, v, mean-free p).

Usage
    python3 plot_elev_supp_pressure_ridge_mms.py         # figure from the stored data
    <python with netCDF4> plot_elev_supp_pressure_ridge_mms.py --extract --archive DIR
                                                         # rebuild the stored data from the
                                                         # authors' archive (or set ELEV_ARCHIVE)

Checks (the script stops on failure): velocity and mean-free pressure L2 errors re-integrated
from the stored nodal values equal the archived run rows (rtol 1e-10); the sampled error maxima
on the 641 x 641 pixel-centre grid of the former figure equal its recorded colour ranges
(0.061980, 0.056952, 0.081935; rtol 1e-6); ratios ridge/constant 0.753 (e_u), 0.618 (e_p)
and the divergence change +0.9 % quoted in the caption.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
import elev_supp_fieldtools as ft  # noqa: E402
import elev_archive as ea  # noqa: E402

STUDY = "pressure_ridge_mms"
DATA = ft.DATA / STUDY
LOGDIR = ft.logdir(STUDY)
#: authors' archive (read only; --extract only): paths relative to the archive directory
ARCHIVE_SOURCES = {"run": "runs/2026-10-18_mltau_pressure_learning_v10"}
CASE = "fresh_geometry_test_mms_n20x12_nu0p014_k1"
ARMS = [("sh", "SH", None, "fresh_controls"),
        ("const", "same-target constant", "continuous_constant", "heldout_accuracy"),
        ("ridge", "pressure ridge", "continuous_affine_ridge", "heldout_accuracy")]
OLD_MAX = [0.061980338065, 0.0569518159052, 0.0819345024728]   # former figure's colour ranges


def exact_mms(x, y, k=1.0):
    return np.stack([np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y),
                     -np.sin(2 * np.pi * x) * np.sin(np.pi * y) ** 2,
                     np.sin(k * np.pi * x) * np.sin(k * np.pi * y)], -1)


def read_member(root: Path, row: dict, member: str) -> bytes:
    name = row["archive_prefix"] + member
    with zipfile.ZipFile(root / row["archive"]) as z:
        raw = z.read(name)
    assert ft.sha256_bytes(raw) == row["archive_members"][member]["sha256"], name
    return raw


def extract(archive=None):
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    run = src["run"]
    DATA.mkdir(parents=True, exist_ok=True)
    tests = json.loads((run / "TEST_INPUTS.json").read_bytes())
    rows_all = json.loads((run / "heldout_accuracy" / "ROWS.json").read_bytes())
    case = next(v for v in tests if v["case"]["name"] == CASE)
    assert case is next(v for v in tests if v["case"]["split"] == "geometry_test")
    rows = {"sh": next(v for v in case["rows"] if v["task"]["id"] == case["neutral"])}
    for key, _, model, _ in ARMS[1:]:
        rows[key] = next(r for r in rows_all if r["task"]["model"] == model
                         and r["task"]["case"]["name"] == CASE)
    arrays, meta = {}, {"case": case["case"], "arms": {}}
    readme = ["# Pressure-ridge MMS field data (supplement figure supp_ridge_mms_fields)", "",
              "Source (read only): authors' archive, `" + src.relative("run") + "`", "",
              "Case: first mesh/aspect test case (sinusoidal MMS, nu = 0.014, 20 x 12 Q1/Q1 "
              "cells, k = 1). Q1 nodal grids of the terminal fields of SH, the same-target "
              "constant (`continuous_constant`) and the pressure ridge (`continuous_affine_ridge`), "
              "read from the zip archives of the run rows and checked against the SHA-256 pinned "
              "in each row; `ridge_mms.json` holds the archived Gauss-order-20 norms and the "
              "cell multipliers c_K of each run.", "",
              "| array | archive member | member SHA-256 |", "|---|---|---|"]
    for key, _, _, sub in ARMS:
        r = rows[key]
        assert r["passed"] and r["gate"]["passed"]
        raw = read_member(run / sub, r, "field.e")
        mesh = ft.load_q1(raw)
        xs, ys, U = ft.mesh_to_grid(mesh)
        assert len(xs) == 21 and len(ys) == 13 and not np.isnan(U).any()
        arrays[f"{key}_U"] = U
        arrays["xs"], arrays["ys"] = xs, ys
        meta["arms"][key] = {"quadrature20": r["quadrature"]["20"],
                             "c_K_min": float(np.min(r["task"]["values"])),
                             "c_K_max": float(np.max(r["task"]["values"]))}
        readme.append(f"| `{key}_U` | {sub}/{r['archive']}:{r['archive_prefix']}field.e | "
                      f"{r['archive_members']['field.e']['sha256']} |")
    np.savez_compressed(DATA / "ridge_mms.npz", **arrays)
    ft.dump_json(DATA / "ridge_mms.json", meta)
    readme += ["", "Run rows: `TEST_INPUTS.json` (SH, SHA-256 "
               + ft.sha256_file(run / "TEST_INPUTS.json") + ") and "
               "`heldout_accuracy/ROWS.json` (models, SHA-256 "
               + ft.sha256_file(run / "heldout_accuracy" / "ROWS.json") + ")."]
    (DATA / "README.md").write_text("\n".join(readme) + "\n")


def exact_mean_pressure(order=40):
    z, w = np.polynomial.legendre.leggauss(order)
    xx, yy = np.meshgrid((z + 1) / 2, (z + 1) / 2)
    return float(np.einsum("i,j,ij->", w / 2, w / 2, exact_mms(xx, yy)[..., 2]))


def errors_on(xs, ys, U, meta, X, Y):
    truth = exact_mms(X, Y)
    out = {}
    for key, *_ in ARMS:
        d = ft.sample_q1(xs, ys, U[key], X, Y) - truth
        d[..., 2] -= meta["arms"][key]["quadrature20"]["p_gauge"]
        out[key] = np.abs(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored data from the authors' archive")
    ea.add_option(ap)
    args = ap.parse_args()
    if args.extract:
        extract(args.archive)
        return
    ft.use(fs)
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    log = []
    arr = np.load(DATA / "ridge_mms.npz")
    meta = json.loads((DATA / "ridge_mms.json").read_text())
    xs, ys = arr["xs"], arr["ys"]
    U = {k: arr[f"{k}_U"] for k, *_ in ARMS}
    q = {k: meta["arms"][k]["quadrature20"] for k, *_ in ARMS}
    for key, name, *_ in ARMS:
        eu, ep, pg = ft.integrate_q1(xs, ys, U[key], exact_mms)
        assert np.isclose(eu, q[key]["velocity_L2"], rtol=1e-10), (key, eu)
        assert np.isclose(ep, q[key]["p_L2"], rtol=1e-10), (key, ep)
        log.append(f"{name:22s} e_u {eu:.12e} (archived {q[key]['velocity_L2']:.12e}) "
                   f"e_p {ep:.12e} (archived {q[key]['p_L2']:.12e}) e_div {q[key]['div_L2']:.6e}")
    r_u = q["ridge"]["velocity_L2"] / q["const"]["velocity_L2"]
    r_p = q["ridge"]["p_L2"] / q["const"]["p_L2"]
    r_d = q["ridge"]["div_L2"] / q["const"]["div_L2"]
    r_dsh = q["ridge"]["div_L2"] / q["sh"]["div_L2"]
    log.append(f"ridge/constant: e_u {r_u:.4f} e_p {r_p:.4f} e_div {r_d:.4f}; ridge/SH e_div {r_dsh:.4f}")
    assert abs(r_p - 0.6182) < 1e-4 and abs(1 - r_u - 0.247) < 1e-3 and abs(r_d - 1.009) < 1e-3
    # former figure: 641 x 641 pixel centres
    g641 = ft.pixel_grid(0.0, 1.0, 641)
    X, Y = np.meshgrid(g641, g641)
    e641 = errors_on(xs, ys, U, meta, X, Y)
    m641 = [max(e641[k][..., c].max() for k, *_ in ARMS) for c in range(3)]
    assert np.allclose(m641, OLD_MAX, rtol=1e-6), (m641, OLD_MAX)
    log.append(f"error maxima on the former 641^2 grid {m641} = former colour ranges {OLD_MAX}")

    W = fs.SUPP_TEXTWIDTH_IN
    left, gapc, cbw = 0.36, 0.05, 0.07
    P = (W - left - 0.07 - cbw - 0.62 - 2 * gapc - 0.08 - cbw - 0.62) / 4
    top, rowgap, bottom = 0.42, 0.20, 0.36
    H = top + 3 * P + 2 * rowgap + bottom
    npx = int(round(P * ft.RASTER_DPI))
    g = ft.pixel_grid(0.0, 1.0, npx)
    X, Y = np.meshgrid(g, g)
    err = errors_on(xs, ys, U, meta, X, Y)
    pm = exact_mean_pressure()
    ex = exact_mms(X, Y)
    ex[..., 2] -= pm
    log.append(f"exact pressure mean {pm:.12f} (4/pi^2 = {4 / np.pi ** 2:.12f})")
    fig = plt.figure(figsize=(W, H))
    x_ex = left
    x_cb0 = x_ex + P + 0.07
    x_err = [x_cb0 + cbw + 0.62 + j * (P + gapc) for j in range(3)]
    x_cb1 = x_err[2] + P + 0.08
    lim = [1.0, 1.0, 0.6]
    exlab = [r"$u^\star$", r"$v^\star$", r"$p^\star-\bar p^\star$"]
    errlab = [r"$|u_h-u^\star|$", r"$|v_h-v^\star|$", r"$|p_h-p^\star-\bar e_p|$"]
    for i in range(3):
        y0 = (bottom + (2 - i) * (P + rowgap)) / H
        vmax = max(err[k][..., i].max() for k, *_ in ARMS)
        log.append(f"row {i}: exact range [{ex[..., i].min():.6f}, {ex[..., i].max():.6f}] "
                   f"shown on +-{lim[i]}; error scale 0..{vmax:.6e}; per arm max "
                   + ", ".join(f"{k} {err[k][..., i].max():.6e}" for k, *_ in ARMS))
        panels = [(x_ex, ex[..., i], Normalize(-lim[i], lim[i]), ft.DIVERGING, "exact")]
        norm = Normalize(0, vmax)
        panels += [(x_err[j], err[k][..., i], norm, ft.SEQUENTIAL, name)
                   for j, (k, name, *_) in enumerate(ARMS)]
        for n, (x0, z, nm, cm, name) in enumerate(panels):
            ax = fig.add_axes([x0 / W, y0, P / W, P / H])
            ax.imshow(z, origin="lower", extent=(0, 1, 0, 1), cmap=cm, norm=nm,
                      interpolation="nearest", rasterized=True)
            if n:   # short inner ticks at the cell edges of the 20 x 12 mesh
                ax.set_xticks(xs, minor=True)
                ax.set_yticks(ys, minor=True)
                ax.tick_params(which="minor", length=1.5, direction="in", color="white",
                               width=0.4)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_xticklabels([("" if n > 1 else "0"), "0.5", "1"] if i == 2 else [])
            ax.set_yticklabels(["0", "0.5", "1"] if n == 0 else [])
            ax.tick_params(length=2.0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(True)
            if i == 2:
                ax.set_xlabel("$x$", labelpad=1)
            if n == 0:
                ax.set_ylabel("$y$", labelpad=2.5)
            if n == 0:
                fs.panel_label(ax, "abc"[i], dx_pt=-14.0, dy_pt=1.0)
            if i == 0:
                ax.annotate(name, (0.5, 1), xycoords="axes fraction",
                            xytext=(0, 13), textcoords="offset points",
                            ha="center", va="bottom", fontsize=fs.BASE_PT)
                if n:
                    k = ARMS[n - 1][0]
                    ax.annotate(rf"$e_u={q[k]['velocity_L2']:.3g}$", (0.5, 1),
                                xycoords="axes fraction", xytext=(0, 2),
                                textcoords="offset points", ha="center", va="bottom",
                                fontsize=fs.TICK_PT)
            if i == 2 and n:
                k = ARMS[n - 1][0]
                ax.annotate(rf"$e_p={q[k]['p_L2']:.3g}$", (0.5, 1), xycoords="axes fraction",
                            xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=fs.TICK_PT)
        cax = fig.add_axes([x_cb0 / W, y0, cbw / W, P / H])
        ft.scaled_colorbar(fig, cax, panels[0][2], ft.DIVERGING, exlab[i], fontsize=fs.TICK_PT,
                           labelsize=fs.BASE_PT, exponent=0,
                           ticks=[-lim[i], -lim[i] / 2, 0, lim[i] / 2, lim[i]])
        cax = fig.add_axes([x_cb1 / W, y0, cbw / W, P / H])
        ft.scaled_colorbar(fig, cax, norm, ft.SEQUENTIAL, errlab[i], fontsize=fs.TICK_PT,
                           labelsize=fs.BASE_PT, exponent=0)
    ft.finish(fs, fig, "supp_ridge_mms_fields", None, log)
    ft.write_log(LOGDIR, f"values_{STUDY}.txt", log)
    print("\n".join(log))


if __name__ == "__main__":
    main()
