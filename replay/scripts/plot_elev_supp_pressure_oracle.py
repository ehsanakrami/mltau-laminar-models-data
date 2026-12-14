#!/usr/bin/env python3
"""Supplement field figure of the pressure-headroom pilot (offline teacher fields).

supp_pressure_oracle_mms_errors.pdf
    Sinusoidal MMS, 24 x 24 Q1/Q1 cells, nu = 0.02, cold start: exact speed and mean-free
    pressure (left), and velocity-error magnitude and mean-free pressure error of SH, the
    uniform multiplier selected for the composite objective (c = 0.310464), the
    velocity-objective teacher field and the composite-objective teacher field.

Usage
    python3 plot_elev_supp_pressure_oracle.py           # figure from the stored data
    <python with netCDF4> plot_elev_supp_pressure_oracle.py --extract --archive DIR
                                                        # rebuild the stored data from the
                                                        # authors' archive (or set ELEV_ARCHIVE)

Checks (the script stops on failure): velocity and mean-free pressure L2 errors re-integrated
from the stored nodal values equal the archived run rows (rtol 1e-10); on the 300 x 300 grid of
the former figures the speed and pressure colour ranges and the velocity-error maximum equal the
recorded ranges (rtol 1e-12).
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

STUDY = "pressure_oracle"
DATA = ft.DATA / STUDY
LOGDIR = ft.logdir(STUDY)
#: authors' archive (read only; --extract only): paths relative to the archive directory
ARCHIVE_SOURCES = {
    "pilot": "runs/2026-10-10_mltau_research_audit/pressure_harvest_5325867_v4/study/pressure_pilot",
    "atlas": "runs/2026-10-10_mltau_research_audit/pressure_oracle_atlas_5325867_v5",
}
CASE = "train2_00_mms"
ARMS = [("sh", "sh", "SH"),
        ("global_pressure", "global_pressure_r6", "uniform\n$c=0.310$"),
        ("teacher_velocity", "local_velocity_i5_b0", "velocity\nteacher"),
        ("teacher_pressure", "local_pressure_i24_b1", "composite\nteacher")]


def exact_mms(x, y):
    return np.stack([np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y),
                     -np.sin(2 * np.pi * x) * np.sin(np.pi * y) ** 2,
                     np.sin(np.pi * x) * np.sin(np.pi * y)], -1)


def extract(archive=None):
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    PILOT, ATLAS = src["pilot"], src["atlas"]
    DATA.mkdir(parents=True, exist_ok=True)
    rows = {r["arm"]: r for r in json.loads((PILOT / f"{CASE}_results.json").read_text())}
    records = {r["method"]: r for r in json.loads((ATLAS / "records.json").read_text())
               if r["case"] == CASE}
    ranges = json.loads((ATLAS / f"{CASE}_ranges.json").read_text())
    arrays, meta = {}, {"arms": {}, "former_ranges": ranges}
    readme = ["# Pressure-headroom pilot field data (supplement figure "
              "supp_pressure_oracle_mms_errors)", "",
              "Source (read only): authors' archive, `" + src.relative("pilot")
              + "` (run directories) and `" + src.relative("atlas")
              + "` (records and colour ranges of the former figures).", "",
              "Case `train2_00_mms`: sinusoidal MMS, 24 x 24 Q1/Q1 cells, nu = 0.02, cold start. "
              "Q1 nodal grids of the terminal fields of the four displayed runs, checked against "
              "the field SHA-256 of the run rows; `oracle.json` holds the archived Gauss-order-20 "
              "norms, the cell multipliers (minimum, maximum) and the former colour ranges.", "",
              "| array | run | field.e SHA-256 |", "|---|---|---|"]
    for method, arm, _ in ARMS:
        r = rows[arm]
        assert records[method]["arm"] == arm and r["gate"]["passed"] and r["objective_gate"]
        path = PILOT / r["directory"] / "field.e"
        assert ft.sha256_file(path) == r["field_sha256"]
        mesh = ft.load_q1(path)
        xs, ys, U = ft.mesh_to_grid(mesh)
        assert len(xs) == 25 and not np.isnan(U).any()
        arrays[f"{method}_U"] = U
        arrays["xs"], arrays["ys"] = xs, ys
        vals = r["task"]["values"]
        meta["arms"][method] = {"arm": arm, "mode": r["task"]["mode"],
                                "quadrature20": r["quadrature"]["20"],
                                "native_pressure_mean": records[method]["native_pressure_mean"],
                                "c_min": None if vals is None else float(np.min(vals)),
                                "c_max": None if vals is None else float(np.max(vals))}
        readme.append(f"| `{method}_U` | {r['directory']} | {r['field_sha256']} |")
    np.savez_compressed(DATA / "oracle.npz", **arrays)
    ft.dump_json(DATA / "oracle.json", meta)
    readme += ["", f"Run rows `{CASE}_results.json` SHA-256 "
               + ft.sha256_file(PILOT / f"{CASE}_results.json") + "; former records "
               "`records.json` SHA-256 " + ft.sha256_file(ATLAS / "records.json") + "."]
    (DATA / "README.md").write_text("\n".join(readme) + "\n")


def exact_mean_p(order=20, n=24):
    z, w = np.polynomial.legendre.leggauss(order)
    z = (z + 1) / 2
    w = w / 2
    h = 1.0 / n
    tot = 0.0
    for a, wa in zip(z, w):
        for b, wb in zip(z, w):
            X, Y = np.meshgrid((np.arange(n) + a) * h, (np.arange(n) + b) * h)
            tot += wa * wb * h * h * exact_mms(X, Y)[..., 2].sum()
    return float(tot)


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
    d = np.load(DATA / "oracle.npz")
    meta = json.loads((DATA / "oracle.json").read_text())
    xs, ys = d["xs"], d["ys"]
    U = {m: d[f"{m}_U"] for m, *_ in ARMS}
    q = {m: meta["arms"][m]["quadrature20"] for m, *_ in ARMS}
    for m, arm, name in ARMS:
        eu, ep, pg = ft.integrate_q1(xs, ys, U[m], exact_mms)
        assert np.isclose(eu, q[m]["velocity_L2"], rtol=1e-10), (m, eu)
        assert np.isclose(ep, q[m]["p_L2"], rtol=1e-10), (m, ep)
        a = meta["arms"][m]
        log.append(f"{arm:22s} e_u {eu:.10e} (archived {q[m]['velocity_L2']:.10e}) "
                   f"e_p {ep:.10e} (archived {q[m]['p_L2']:.10e}) e_div {q[m]['div_L2']:.6e} "
                   f"c range {a['c_min']}..{a['c_max']}")
    # former figures: 300 x 300 linspace grid, pressure gauge = cell-centre mean
    lin = np.linspace(0, 1, 300)
    X, Y = np.meshgrid(lin, lin)
    ex = exact_mms(X, Y)
    pm_ex = exact_mean_p()
    fr = meta["former_ranges"]
    sp_max, p_lo, p_hi, ve_max = np.linalg.norm(ex[..., :2], axis=-1).max(), np.inf, -np.inf, 0.0
    p_lo, p_hi = (ex[..., 2] - pm_ex).min(), (ex[..., 2] - pm_ex).max()
    for m, *_ in ARMS:
        f = ft.sample_q1(xs, ys, U[m], X, Y)
        mc = meta["arms"][m]["native_pressure_mean"]
        sp_max = max(sp_max, np.linalg.norm(f[..., :2], axis=-1).max(),
                     np.linalg.norm(U[m][..., :2], axis=-1).max())
        p_lo = min(p_lo, (f[..., 2] - mc).min(), (U[m][..., 2] - mc).min())
        p_hi = max(p_hi, (f[..., 2] - mc).max(), (U[m][..., 2] - mc).max())
        ve_max = max(ve_max, np.linalg.norm(f[..., :2] - ex[..., :2], axis=-1).max())
    assert np.isclose(sp_max, fr["speed"]["data_max"], rtol=1e-12)
    assert np.isclose(p_lo, fr["pressure"]["data_min"], rtol=1e-12)
    assert np.isclose(p_hi, fr["pressure"]["data_max"], rtol=1e-12)
    assert np.isclose(ve_max, fr["velocity_error"]["data_max"], rtol=1e-12)
    log.append(f"former 300^2 ranges reproduced: speed max {sp_max:.12f}, pressure "
               f"[{p_lo:.12f}, {p_hi:.12f}], velocity-error max {ve_max:.12e}")
    ratio_u = {m: q[m]["velocity_L2"] / q["sh"]["velocity_L2"] for m, *_ in ARMS}
    ratio_p = {m: q[m]["p_L2"] / q["sh"]["p_L2"] for m, *_ in ARMS}
    log.append("ratios to SH (e_u, e_p): " + "; ".join(
        f"{arm} {ratio_u[m]:.4f}, {ratio_p[m]:.4f}" for m, arm, _ in ARMS))

    W = fs.SUPP_TEXTWIDTH_IN
    left, gapc, cbw = 0.40, 0.05, 0.07
    P = (W - left - 0.07 - cbw - 0.62 - 3 * gapc - 0.08 - cbw - 0.66) / 5
    top, rowgap, bottom = 0.56, 0.30, 0.36
    H = top + 2 * P + rowgap + bottom
    npx = int(round(P * ft.RASTER_DPI))
    g = ft.pixel_grid(0.0, 1.0, npx)
    X, Y = np.meshgrid(g, g)
    ex = exact_mms(X, Y)
    errs = {}
    for m, *_ in ARMS:
        dlt = ft.sample_q1(xs, ys, U[m], X, Y) - ex
        errs[m] = (np.linalg.norm(dlt[..., :2], axis=-1),
                   np.abs(dlt[..., 2] - q[m]["p_gauge"]))
    fig = plt.figure(figsize=(W, H))
    x_ex = left
    x_cb0 = x_ex + P + 0.07
    x_err = [x_cb0 + cbw + 0.62 + j * (P + gapc) for j in range(4)]
    x_cb1 = x_err[3] + P + 0.08
    pex = ex[..., 2] - pm_ex
    plim = float(np.abs(pex).max())
    rows = [(np.linalg.norm(ex[..., :2], axis=-1), Normalize(0, 1.0), ft.SEQUENTIAL,
             r"$|\boldsymbol u^\star|$", 0, r"$|\boldsymbol u_h-\boldsymbol u^\star|$", "u",
             ratio_u, "velocity_L2"),
            (pex, Normalize(-plim, plim), ft.DIVERGING, r"$p^\star-\bar p^\star$", 1,
             r"$|p_h-p^\star-\bar e_p|$", "p", ratio_p, "p_L2")]
    for i, (zex, nex, cex, lex, k, lerr, qq, ratio, key) in enumerate(rows):
        y0 = (bottom + (1 - i) * (P + rowgap)) / H
        vmax = max(errs[m][k].max() for m, *_ in ARMS)
        log.append(f"row {qq}: exact range [{zex.min():.6f}, {zex.max():.6f}]; error scale "
                   f"0..{vmax:.6e}; per arm max " + ", ".join(
                       f"{arm} {errs[m][k].max():.6e}" for m, arm, _ in ARMS))
        norm = Normalize(0, vmax)
        panels = [(x_ex, zex, nex, cex, "exact", None)]
        panels += [(x_err[j], errs[m][k], norm, ft.SEQUENTIAL, name, m)
                   for j, (m, _, name) in enumerate(ARMS)]
        for n, (x0, z, nm, cm, name, m) in enumerate(panels):
            ax = fig.add_axes([x0 / W, y0, P / W, P / H])
            ax.imshow(z, origin="lower", extent=(0, 1, 0, 1), cmap=cm, norm=nm,
                      interpolation="nearest", rasterized=True)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_xticklabels([("" if n > 1 else "0"), "0.5", "1"] if i == 1 else [])
            ax.set_yticklabels(["0", "0.5", "1"] if n == 0 else [])
            ax.tick_params(length=2.0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(True)
            if i == 1:
                ax.set_xlabel("$x$", labelpad=1)
            if n == 0:
                ax.set_ylabel("$y$", labelpad=2.5)
                fs.panel_label(ax, "ab"[i], dx_pt=-14.0, dy_pt=1.0)
            if i == 0:
                ax.annotate(name, (0.5, 1), xycoords="axes fraction", xytext=(0, 13),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=fs.BASE_PT, linespacing=1.0)
            if m is not None:
                if m == "sh":
                    txt = rf"$e_{qq}^{{\mathrm{{SH}}}}={q['sh'][key]:.3g}$"
                else:
                    txt = rf"$e_{qq}/e_{qq}^{{\mathrm{{SH}}}}={ratio[m]:.3f}$"
                ax.annotate(txt, (0.5, 1), xycoords="axes fraction", xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=fs.TICK_PT)
        cax = fig.add_axes([x_cb0 / W, y0, cbw / W, P / H])
        ft.scaled_colorbar(fig, cax, nex, cex, lex, fontsize=fs.TICK_PT, labelsize=fs.BASE_PT,
                           exponent=0, ticks=[0, 0.5, 1] if i == 0 else [-0.4, -0.2, 0, 0.2, 0.4])
        cax = fig.add_axes([x_cb1 / W, y0, cbw / W, P / H])
        ft.scaled_colorbar(fig, cax, norm, ft.SEQUENTIAL, lerr, fontsize=fs.TICK_PT,
                           labelsize=fs.BASE_PT)
    log.append(f"exact pressure mean {pm_ex:.12f}; |p* - pbar*| max on display grid {plim:.6f}")
    ft.finish(fs, fig, "supp_pressure_oracle_mms_errors", None, log)
    ft.write_log(LOGDIR, f"values_{STUDY}.txt", log)
    print("\n".join(log))


if __name__ == "__main__":
    main()
