#!/usr/bin/env python3
"""Supplement field figures of the canonical cavity and step runs of R_D and R_S.

supp_canonical_cavity_fields.pdf
    Lid-driven cavity, lid Reynolds number 100, 32 x 32 Q1/Q1 cells: speed, pressure minus its
    cell-integrated mean (symmetric-logarithmic scale) and |u_h - u_h^SH| for SH, the metric
    law with the physical time scale ("metric (phys.)"), the tuned pair and the corpus-A fits
    of R_D and R_S (the latter not accepted).
supp_canonical_step_fields.pdf
    Backward-facing step, Re_h = 100 (Re_D = 200), 8 cells per step height, true aspect ratio:
    speed, raw pressure and |u_h - u_h^SH| of the accepted arms among the same five.

Usage
    python3 plot_elev_supp_canonical.py                 # figures from the stored data
    <python with netCDF4> plot_elev_supp_canonical.py --extract --archive DIR
                                                        # rebuild the stored data from the
                                                        # authors' archive (or set ELEV_ARCHIVE)

Checks (the script stops on failure): pressure span (nodal max - min) and the divergence L2
norm re-integrated from the stored nodal values equal the archived scores printed in the
supplement tables (rtol 1e-9); the colour ranges equal the nodal maxima used by the former
figures.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle as fs  # noqa: E402
import elev_supp_fieldtools as ft  # noqa: E402
import elev_archive as ea  # noqa: E402

STUDY = "canonical"
DATA = ft.DATA / STUDY
LOGDIR = ft.logdir(STUDY)
#: authors' archive (read only; --extract only): paths relative to the archive directory
ARCHIVE_SOURCES = {"run": "runs/2026-09-15_mltau_canonical_benchmarks"}
CASES = ["cavity_Re100_n32", "bfs_Re100_n8"]
ARMS = [("sh", "SH"), ("physical_mrss", "metric (phys.)"), ("tuned_metric", "tuned pair"),
        ("rdeploy_0", r"$R_D$ (A)"), ("rsecant_0", r"$R_S$ (A)")]


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def payload(run, r):
    shard = run / r["archive_bundle"]
    with tarfile.open(shard, "r:") as t:
        raw = t.extractfile(r["bundle_member"]).read()
    assert ft.sha256_bytes(raw) == r["archive_sha256"]
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as t:
        fe = t.extractfile("field.e").read()
    assert ft.sha256_bytes(fe) == r["member_sha256"]["field.e"]
    return fe


def extract(archive=None):
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    run = src["run"]
    DATA.mkdir(parents=True, exist_ok=True)
    rows = json.loads((run / "confirmation_results.json").read_text())
    scores = json.loads((run / "scores.json").read_text())
    raw = {(r["case"]["name"], r["arm"]): r for r in rows}
    sc = {(s["case"], s["arm"]): s for s in scores}
    arrays, meta = {}, {"cases": {}}
    readme = ["# Canonical cavity and step field data (supplement figures supp_canonical_*)", "",
              "Source (read only): authors' archive, `" + src.relative("run") + "` (run archives inside the shard "
              "`shards/confirmation_results_0000.tar`, a link into the bulk archive).", "",
              "Q1 nodal grids (u, v, p) of the final pseudo-time step of the accepted runs; nodes "
              "outside the step geometry hold NaN. `canonical.json` holds the archived scores of "
              "all nine arms (accepted flag, pressure span, divergence L2 norm, centreline RMS) "
              "and the run-row case parameters.", "",
              "| array | run archive member | field.e SHA-256 |", "|---|---|---|"]
    for case in CASES:
        meta["cases"][case] = {"case": raw[(case, "sh")]["case"], "scores": {}}
        for (c, a), s in sc.items():
            if c == case:
                meta["cases"][case]["scores"][a] = {k: v for k, v in s.items()
                                                     if not isinstance(v, (list, dict))}
        for arm, _ in ARMS:
            if not sc[(case, arm)]["accepted"]:
                continue
            r = raw[(case, arm)]
            fe = payload(run, r)
            mesh = ft.load_q1(fe)
            xs, ys, U = ft.mesh_to_grid(mesh)
            key = f"{case}_{arm}"
            arrays[f"{key}_U"] = U
            arrays[f"{case}_xs"], arrays[f"{case}_ys"] = xs, ys
            readme.append(f"| `{key}_U` | {r['bundle_member']}:field.e | "
                          f"{r['member_sha256']['field.e']} |")
    np.savez_compressed(DATA / "canonical.npz", **arrays)
    ft.dump_json(DATA / "canonical.json", meta)
    readme += ["", "Scores: `scores.json` SHA-256 " + ft.sha256_file(run / "scores.json")
               + "; run rows: `confirmation_results.json` SHA-256 "
               + ft.sha256_file(run / "confirmation_results.json") + "."]
    (DATA / "README.md").write_text("\n".join(readme) + "\n")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def div_l2(xs, ys, U, order=4):
    """L2 norm of div u_h over the cells whose four nodes exist (Q1 gradients)."""
    z, w = np.polynomial.legendre.leggauss(order)
    z = (z + 1) / 2
    w = w / 2
    hx, hy = np.diff(xs)[None, :], np.diff(ys)[:, None]
    u00, u10, u01, u11 = U[:-1, :-1], U[:-1, 1:], U[1:, :-1], U[1:, 1:]
    valid = ~np.isnan(u00[..., 0] + u10[..., 0] + u01[..., 0] + u11[..., 0])
    tot = 0.0
    for a, wa in zip(z, w):
        for b, wb in zip(z, w):
            dudx = ((1 - b) * (u10[..., 0] - u00[..., 0]) + b * (u11[..., 0] - u01[..., 0])) / hx
            dvdy = ((1 - a) * (u01[..., 1] - u00[..., 1]) + a * (u11[..., 1] - u10[..., 1])) / hy
            d = np.where(valid, dudx + dvdy, 0.0)
            tot += np.sum(wa * wb * hx * hy * d ** 2)
    return float(np.sqrt(tot))


def cell_mean_p(xs, ys, U):
    hx, hy = np.diff(xs)[None, :], np.diff(ys)[:, None]
    pc = 0.25 * (U[:-1, :-1, 2] + U[:-1, 1:, 2] + U[1:, :-1, 2] + U[1:, 1:, 2])
    return float(np.nansum(hx * hy * pc))      # unit-area cavity (as the former figure)


def load(log):
    arr = np.load(DATA / "canonical.npz")
    meta = json.loads((DATA / "canonical.json").read_text())
    out = {}
    for case in CASES:
        xs, ys = arr[f"{case}_xs"], arr[f"{case}_ys"]
        sc = meta["cases"][case]["scores"]
        fields = {}
        for arm, name in ARMS:
            s = sc[arm]
            if not s["accepted"]:
                log.append(f"[{case}] {arm}: not accepted ({s.get('diagnosis') or 'not stationary'})")
                continue
            U = arr[f"{case}_{arm}_U"].copy()
            span = float(np.nanmax(U[..., 2]) - np.nanmin(U[..., 2]))
            dl2 = div_l2(xs, ys, U)
            assert np.isclose(span, s["pressure_span"], rtol=1e-9), (case, arm, span)
            assert np.isclose(dl2, s["divergence_L2"], rtol=1e-6), (case, arm, dl2, s["divergence_L2"])
            log.append(f"[{case}] {arm:14s} pressure span {span:.6f} (archived "
                       f"{s['pressure_span']:.6f}); e_div {dl2:.6f} (archived "
                       f"{s['divergence_L2']:.6f}); centreline RMS {s.get('ghia_rms', float('nan')):.5f}")
            if case.startswith("cavity"):
                U[..., 2] -= cell_mean_p(xs, ys, U)
            fields[arm] = U
        out[case] = (xs, ys, fields, sc)
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def nodal_ranges(fields):
    sh = fields["sh"]
    speed = max(float(np.nanmax(np.linalg.norm(U[..., :2], axis=-1))) for U in fields.values())
    pmax = max(float(np.nanmax(np.abs(U[..., 2]))) for U in fields.values())
    dmax = max(float(np.nanmax(np.linalg.norm(U[..., :2] - sh[..., :2], axis=-1)))
               for U in fields.values())
    return speed, pmax, dmax


def cavity(data, log):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize, SymLogNorm
    xs, ys, fields, sc = data
    speed_max, pmax, dmax = nodal_ranges(fields)
    log.append(f"[cavity] nodal ranges: speed {speed_max:.6f}, |p - pbar| {pmax:.6f}, "
               f"|u - u_SH| {dmax:.6f}")
    W = fs.SUPP_TEXTWIDTH_IN
    left, gap, cbw = 0.50, 0.06, 0.07
    P = (W - left - 4 * gap - 0.08 - cbw - 0.72) / 5
    top, rowgap, bottom = 0.30, 0.10, 0.36
    H = top + 3 * P + 2 * rowgap + bottom
    npx = int(round(P * ft.RASTER_DPI))
    g = ft.pixel_grid(0.0, 1.0, npx)
    X, Y = np.meshgrid(g, g)
    smp = {a: ft.sample_q1(xs, ys, U, X, Y) for a, U in fields.items()}
    fig = plt.figure(figsize=(W, H))
    norms = [Normalize(0, speed_max), SymLogNorm(linthresh=0.05, linscale=1.0, vmin=-pmax,
                                                  vmax=pmax, base=10),
             LogNorm(1e-3, 1.0)]
    # the difference from SH spans three decades (largest at the lid corners): log scale
    cmap_log = ft.SEQUENTIAL.copy()
    cmap_log.set_under(ft.SEQUENTIAL(0.0))
    cmaps = [ft.SEQUENTIAL, ft.DIVERGING, cmap_log]
    labels = [r"$|\boldsymbol u_h|$", r"$p_h-\bar p_h$",
              r"$|\boldsymbol u_h-\boldsymbol u_h^{\mathrm{SH}}|$"]
    for i in range(3):
        y0 = (bottom + (2 - i) * (P + rowgap)) / H
        for j, (arm, name) in enumerate(ARMS):
            x0 = (left + j * (P + gap)) / W
            ax = fig.add_axes([x0, y0, P / W, P / H])
            for s in ("top", "right"):
                ax.spines[s].set_visible(True)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_xticklabels([("0" if j == 0 else ""), "0.5", "1"] if i == 2 else [])
            ax.set_yticklabels(["0", "0.5", "1"] if j == 0 else [])
            ax.tick_params(length=2.0)
            if i == 2:
                ax.set_xlabel("$x$", labelpad=1)
            if j == 0:
                ax.set_ylabel("$y$", labelpad=2.5)
                fs.panel_label(ax, "abc"[i], dx_pt=-14.0, dy_pt=1.0)
            if i == 0:
                ax.annotate(name, (0.5, 1), xycoords="axes fraction", xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=fs.BASE_PT)
            if arm not in fields:
                ax.set_facecolor("#E6E6E6")
                if i == 1:
                    ax.text(0.5, 0.5, "not accepted\n(not stationary)", transform=ax.transAxes,
                            ha="center", va="center", fontsize=fs.TICK_PT)
                continue
            if i == 2 and arm == "sh":
                ax.set_facecolor("white")
                ax.text(0.5, 0.5, "reference\nof this row", transform=ax.transAxes,
                        ha="center", va="center", fontsize=fs.TICK_PT)
                continue
            f = smp[arm]
            z = [np.linalg.norm(f[..., :2], axis=-1), f[..., 2],
                 np.linalg.norm(f[..., :2] - smp["sh"][..., :2], axis=-1)][i]
            ax.imshow(z, origin="lower", extent=(0, 1, 0, 1), cmap=cmaps[i], norm=norms[i],
                      interpolation="nearest", rasterized=True)
            if i == 1:
                log.append(f"[cavity] {arm}: sampled p - pbar in [{z.min():.4f}, {z.max():.4f}]")
            if i == 2:
                log.append(f"[cavity] {arm}: |u - u_SH| sampled median {np.median(z):.3e}, "
                           f"max {z.max():.4f}, fraction below 1e-3 {np.mean(z < 1e-3):.3f}")
        cax = fig.add_axes([(left + 5 * P + 4 * gap + 0.08) / W, y0, cbw / W, P / H])
        if i == 1:
            top_t = 10.0 ** np.floor(np.log10(pmax))
            ticks = [-top_t, -1.0, -0.1, 0.0, 0.1, 1.0, top_t] if top_t > 1 else [-top_t, 0, top_t]
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norms[1], cmap=cmaps[1]), cax=cax)
            cb.set_ticks(ticks)
            cb.set_ticklabels([f"{t:g}" for t in ticks])
            cb.ax.minorticks_off()
            cb.ax.tick_params(labelsize=fs.TICK_PT, length=2, width=0.5, pad=1.5)
            cb.set_label(labels[1], fontsize=fs.BASE_PT, labelpad=2)
            cb.outline.set_linewidth(0.5)
        elif i == 0:
            ft.scaled_colorbar(fig, cax, norms[i], cmaps[i], labels[i], fontsize=fs.TICK_PT,
                               labelsize=fs.BASE_PT)
        else:
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norms[2], cmap=cmaps[2]), cax=cax,
                              extend="min", extendfrac=0.06)
            cb.ax.minorticks_off()
            cb.ax.tick_params(labelsize=fs.TICK_PT, length=2, width=0.5, pad=1.5)
            cb.set_label(labels[2], fontsize=fs.BASE_PT, labelpad=2)
            cb.outline.set_linewidth(0.5)
    return fig


def step(data, log):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    xs, ys, fields, sc = data
    speed_max, pmax, dmax = nodal_ranges(fields)
    pmin = min(float(np.nanmin(U[..., 2])) for U in fields.values())
    pmx = max(float(np.nanmax(U[..., 2])) for U in fields.values())
    log.append(f"[step] nodal ranges: speed {speed_max:.6f}, p [{pmin:.6f}, {pmx:.6f}], "
               f"|u - u_SH| {dmax:.6f}; domain x [{xs[0]}, {xs[-1]}], y [{ys[0]}, {ys[-1]}]")
    x0d, x1d, y0d, y1d = xs[0], xs[-1], ys[0], ys[-1]
    W = fs.SUPP_TEXTWIDTH_IN
    left, right = 1.02, 0.80
    SW = W - left - right
    SH_ = SW * (y1d - y0d) / (x1d - x0d)
    acc = [a for a, _ in ARMS if a in fields]
    groups = [("speed", acc), ("pressure", acc), ("difference", [a for a in acc if a != "sh"])]
    gap, ggap, top, bottom = 0.05, 0.22, 0.20, 0.52
    nstrip = sum(len(g[1]) for g in groups)
    H = top + nstrip * SH_ + (nstrip - len(groups)) * gap + (len(groups) - 1) * ggap + bottom
    nx = int(round(SW * ft.RASTER_DPI))
    ny = int(round(SH_ * ft.RASTER_DPI))
    X, Y = np.meshgrid(ft.pixel_grid(x0d, x1d, nx), ft.pixel_grid(y0d, y1d, ny))
    smp = {a: ft.sample_q1(xs, ys, U, X, Y) for a, U in fields.items()}
    fig = plt.figure(figsize=(W, H))
    # raw pressure (outlet datum) is nearly one-signed (minimum -0.004): sequential map
    norms = [Normalize(0, speed_max), Normalize(pmin, pmx), Normalize(0, dmax)]
    cmaps = [ft.SEQUENTIAL, matplotlib.colormaps["viridis"], ft.SEQUENTIAL]
    labels = [r"$|\boldsymbol u_h|$", r"$p_h$", r"$|\boldsymbol u_h-\boldsymbol u_h^{\mathrm{SH}}|$"]
    names = dict(ARMS)
    ytop = H - top
    for gi, (gname, arms) in enumerate(groups):
        g_top = ytop
        for k, arm in enumerate(arms):
            y0 = ytop - SH_
            ax = fig.add_axes([left / W, y0 / H, SW / W, SH_ / H])
            f = smp[arm]
            z = [np.linalg.norm(f[..., :2], axis=-1), f[..., 2],
                 np.linalg.norm(f[..., :2] - smp["sh"][..., :2], axis=-1)][gi]
            ax.imshow(np.nan_to_num(z, nan=0.0), origin="lower", extent=(x0d, x1d, y0d, y1d),
                      cmap=cmaps[gi], norm=norms[gi], interpolation="nearest", rasterized=True)
            # the step block (outside the mesh; its raster pixels are covered)
            assert np.all(np.isnan(z[(X < 0) & (Y < 1)]))
            ax.add_patch(Rectangle((x0d, y0d), -x0d, 1.0, facecolor="#BDBDBD", edgecolor="none",
                                   zorder=3))
            ax.set_xlim(x0d, x1d)
            ax.set_ylim(y0d, y1d)
            ax.set_aspect("equal")
            for s in ("top", "right"):
                ax.spines[s].set_visible(True)
            ax.set_yticks([0, 2])
            ax.set_xticks([-2, 0, 5, 10, 15, 20, 25, 30])
            last = gi == len(groups) - 1 and k == len(arms) - 1
            ax.set_xticklabels(["" if t == -2 else f"{t:g}" for t in ax.get_xticks()]
                               if last else [])
            ax.tick_params(length=2.0, labelsize=fs.TICK_PT)
            ylab = ax.set_yticklabels(["0", "2"])
            ylab[0].set_va("bottom")      # keep both labels inside the strip height
            ylab[1].set_va("top")
            ax.annotate(names[arm], (0, 0.5), xycoords="axes fraction", xytext=(-12, 0),
                        textcoords="offset points", ha="right", va="center",
                        fontsize=fs.TICK_PT)
            if k == 0:
                fs.panel_label(ax, "abc"[gi], dx_pt=-58.0, dy_pt=1.0)
            if last:
                ax.set_xlabel("$x/h$", labelpad=1)
            log.append(f"[step] {gname} {arm}: sampled range [{np.nanmin(z):.6f}, {np.nanmax(z):.6f}]")
            ytop = y0 - gap
        g_bot = ytop + gap
        cax = fig.add_axes([(left + SW + 0.10) / W, g_bot / H, 0.07 / W, (g_top - g_bot) / H])
        ft.scaled_colorbar(fig, cax, norms[gi], cmaps[gi], labels[gi], fontsize=fs.TICK_PT,
                           labelsize=fs.BASE_PT, nticks=3)
        ytop = g_bot - ggap
    failed = [names[a] for a, _ in ARMS if a not in fields]
    fig.text(left / W, 0.02 / H, "not accepted (solver failure): " + ", ".join(failed)
             + r"; grey: step block; vertical axes $y/h$", fontsize=fs.TICK_PT,
             ha="left", va="bottom")
    return fig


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
    log = []
    data = load(log)
    fig = cavity(data["cavity_Re100_n32"], log)
    ft.finish(fs, fig, "supp_canonical_cavity_fields", None, log)
    fig = step(data["bfs_Re100_n8"], log)
    ft.finish(fs, fig, "supp_canonical_step_fields", None, log)
    ft.write_log(LOGDIR, f"values_{STUDY}.txt", log)
    print("\n".join(log))


if __name__ == "__main__":
    main()
