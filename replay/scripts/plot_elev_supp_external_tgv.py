#!/usr/bin/env python3
"""Supplement figure of the external Taylor-Green test of ML-S (two-dimensional production solver).

supp_external_tgv_errors.pdf
    Terminal (t = 0.1) velocity-error magnitude |u_h - u*| of SH and ML-S on the four
    Taylor-Green configurations (nu = 0.01, 0.05; 24^2 and 48^2 cells; dt = 0.001) and the
    signed difference |u_h - u*|_SH - |u_h - u*|_ML-S (positive favours ML-S).

Usage
    python3 plot_elev_supp_external_tgv.py              # figure from the stored data
    <python with netCDF4> plot_elev_supp_external_tgv.py --extract --archive DIR
                                                        # rebuild the stored data from the
                                                        # authors' archive (or set ELEV_ARCHIVE)

Checks (the script stops on failure): the velocity-vector L2 errors re-integrated from the
stored Q1 nodal values (Gauss order 20) equal the archived values (rtol 1e-10), and the n = 48
ML-S/SH ratios equal the 1.646 and 1.053 quoted in the supplement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
import elev_supp_fieldtools as ft  # noqa: E402
import elev_archive as ea  # noqa: E402

STUDY = "external_tgv"
DATA = ft.DATA / STUDY
LOGDIR = ft.logdir(STUDY)
#: authors' archive (read only; --extract only): paths relative to the archive directory
ARCHIVE_SOURCES = {"run": "runs/2026-09-13_mltau_external_cost"}
CASES = ["tgv_nu0.01_n24", "tgv_nu0.01_n48", "tgv_nu0.05_n24", "tgv_nu0.05_n48"]
ARMS = ["sh", "ml"]
T_END = 0.1


def exact_tgv(nu, t):
    def f(x, y):
        k = 2 * np.pi
        a = np.exp(-2 * k * k * nu * t)
        return np.stack([a * np.sin(k * x) * np.cos(k * y), -a * np.cos(k * x) * np.sin(k * y),
                         a * a * (np.cos(2 * k * x) + np.cos(2 * k * y)) / 4], -1)
    return f


def extract(archive=None):
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    run = src["run"]
    DATA.mkdir(parents=True, exist_ok=True)
    rows = json.loads((run / "external_results.json").read_text())
    roster = {c["name"]: c for c in json.loads((run / "roster.json").read_text())["cases"]}
    lookup = {(r["case"], r["arm"], r["refined"]): r for r in rows}
    arrays, meta = {}, {"cases": {}}
    readme = ["# External Taylor-Green field data (supplement figure supp_external_tgv_errors)", "",
              "Source (read only): authors' archive, `" + src.relative("run") + "`", "",
              "Q1 nodal grids (u, v, p) of the terminal fields (t = 0.1, dt = 0.001, unrefined) of "
              "SH (archive arm `sh`) and ML-S (archive arm `ml`; the run selected by the guard, "
              "damping 0.5 on nu = 0.01, 24^2) on the four Taylor-Green cases. `tgv.json` holds "
              "the archived Gauss-order-20 norms of each run.", "",
              "| array | source | source SHA-256 |", "|---|---|---|"]
    for name in CASES:
        c = roster[name]
        meta["cases"][name] = {"nu": c["nu"], "nx": c["nx"], "ny": c["ny"], "arms": {}}
        for arm in ARMS:
            r = lookup[(name, arm, False)]
            path = run / r["source"] / "field.e"
            mesh = ft.load_q1(path)
            assert abs(mesh["time"] - T_END) < 1e-12, mesh["time"]
            xs, ys, U = ft.mesh_to_grid(mesh)
            assert not np.isnan(U).any() and len(xs) == c["nx"] + 1
            key = f"{name}_{arm}".replace(".", "p")
            arrays[f"{key}_U"] = U
            arrays[f"{key}_xs"], arrays[f"{key}_ys"] = xs, ys
            meta["cases"][name]["arms"][arm] = {"source": r["source"], "alpha": r.get("alpha"),
                                                "quadrature20": r["quadrature"]["20"],
                                                "time": mesh["time"]}
            readme.append(f"| `{key}_U` | {r['source']}/field.e | {ft.sha256_file(path)} |")
    np.savez_compressed(DATA / "tgv.npz", **arrays)
    ft.dump_json(DATA / "tgv.json", meta)
    readme += ["", "Norms from `external_results.json`, SHA-256 "
               + ft.sha256_file(run / "external_results.json") + "."]
    (DATA / "README.md").write_text("\n".join(readme) + "\n")


def sci(v, digits=3):
    m, e = f"{v:.{digits - 1}e}".split("e")
    return rf"{m}{{\times}}10^{{{int(e)}}}"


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
    arr = np.load(DATA / "tgv.npz")
    meta = json.loads((DATA / "tgv.json").read_text())

    W = fs.SUPP_TEXTWIDTH_IN
    P = 1.22
    left, gap, cbw = 0.62, 0.07, 0.07
    top, rowgap, bottom = 0.32, 0.20, 0.36
    H = top + 4 * P + 3 * rowgap + bottom
    fig = plt.figure(figsize=(W, H))
    npx = int(round(P * ft.RASTER_DPI))
    g = ft.pixel_grid(0.0, 1.0, npx)
    X, Y = np.meshgrid(g, g)
    x_sh = left
    x_ml = left + P + gap
    x_cb1 = x_ml + P + 0.08
    x_d = x_cb1 + cbw + 0.78
    x_cb2 = x_d + P + 0.08
    ratios = {}
    for i, name in enumerate(CASES):
        c = meta["cases"][name]
        ex = exact_tgv(c["nu"], T_END)
        err, eu = {}, {}
        for arm in ARMS:
            key = f"{name}_{arm}".replace(".", "p")
            xs, ys, U = arr[f"{key}_xs"], arr[f"{key}_ys"], arr[f"{key}_U"]
            v, ep, _ = ft.integrate_q1(xs, ys, U, ex)
            q = c["arms"][arm]["quadrature20"]
            assert np.isclose(v, q["velocity_L2"], rtol=1e-10), (name, arm, v, q["velocity_L2"])
            assert np.isclose(ep, q["p_L2"], rtol=1e-8), (name, arm, ep, q["p_L2"])
            eu[arm] = v
            f = ft.sample_q1(xs, ys, U, X, Y)
            err[arm] = np.linalg.norm(f[..., :2] - ex(X, Y)[..., :2], axis=-1)
            log.append(f"{name} {arm}: e_u {v:.10e} (archived {q['velocity_L2']:.10e}), "
                       f"e_p {ep:.6e} (archived {q['p_L2']:.6e}), e_div {q['div_L2']:.6e}, "
                       f"raster max {err[arm].max():.6e}")
        ratios[name] = eu["ml"] / eu["sh"]
        log.append(f"{name}: ML-S/SH velocity ratio {ratios[name]:.6f}")
        vmax = max(err["sh"].max(), err["ml"].max())
        delta = err["sh"] - err["ml"]
        dmax = float(np.abs(delta).max())
        log.append(f"{name}: shared magnitude scale 0..{vmax:.6e}; difference scale "
                   f"+-{dmax:.6e} (min {delta.min():.6e}, max {delta.max():.6e})")
        y0 = (bottom + (3 - i) * (P + rowgap)) / H
        norm = Normalize(0.0, vmax)
        dnorm = Normalize(-dmax, dmax)
        axes = []
        for x0, z, nm, cm in ((x_sh, err["sh"], norm, ft.SEQUENTIAL),
                              (x_ml, err["ml"], norm, ft.SEQUENTIAL),
                              (x_d, delta, dnorm, ft.DIVERGING)):
            ax = fig.add_axes([x0 / W, y0, P / W, P / H])
            ax.imshow(z, origin="lower", extent=(0, 1, 0, 1), cmap=cm, norm=nm,
                      interpolation="nearest", rasterized=True)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_xticklabels([("" if x0 == x_ml else "0"), "0.5", "1"] if i == 3 else [])
            ax.set_yticklabels(["0", "0.5", "1"] if x0 in (x_sh, x_d) else [])
            ax.tick_params(length=2.0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(True)
            if i == 3:
                ax.set_xlabel("$x$", labelpad=1)
            if x0 in (x_sh, x_d):
                ax.set_ylabel("$y$", labelpad=2.5)
            axes.append(ax)
        fs.panel_label(axes[0], "abcd"[i], dx_pt=-30.0, dy_pt=1.0)
        axes[0].annotate(rf"$\nu={c['nu']:g}$, ${c['nx']}^2$ cells", (0, 0.5),
                         xycoords="axes fraction", xytext=(-28, 0), textcoords="offset points",
                         rotation=90, ha="right", va="center", fontsize=fs.BASE_PT)
        axes[0].annotate(rf"$e_u={sci(eu['sh'])}$", (0.5, 1), xycoords="axes fraction",
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                         fontsize=fs.TICK_PT)
        axes[1].annotate(rf"$e_u/e_u^{{\mathrm{{SH}}}}={ratios[name]:.3f}$", (0.5, 1),
                         xycoords="axes fraction", xytext=(0, 2), textcoords="offset points",
                         ha="center", va="bottom", fontsize=fs.TICK_PT)
        if i == 0:
            for ax, t in zip(axes, ("SH", "ML-S", "SH minus ML-S")):
                ax.annotate(t, (0.5, 1), xycoords="axes fraction", xytext=(0, 13),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=fs.BASE_PT)
        cax = fig.add_axes([x_cb1 / W, y0, cbw / W, P / H])
        ft.scaled_colorbar(fig, cax, norm, ft.SEQUENTIAL, r"$|\boldsymbol u_h-\boldsymbol u^\star|$",
                           fontsize=fs.TICK_PT, labelsize=fs.BASE_PT)
        cax = fig.add_axes([x_cb2 / W, y0, cbw / W, P / H])
        ft.scaled_colorbar(fig, cax, dnorm, ft.DIVERGING, r"$\Delta|\boldsymbol u_h-\boldsymbol u^\star|$", fontsize=fs.TICK_PT,
                           labelsize=fs.BASE_PT)
    assert abs(ratios["tgv_nu0.01_n48"] - 1.646) < 5e-4 and abs(ratios["tgv_nu0.05_n48"] - 1.053) < 5e-4
    ft.finish(fs, fig, "supp_external_tgv_errors", None, log, jpeg_quality=85)
    ft.write_log(LOGDIR, f"values_{STUDY}.txt", log)
    print("\n".join(log))


if __name__ == "__main__":
    main()
