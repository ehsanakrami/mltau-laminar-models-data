#!/usr/bin/env python3
"""Supplement field figure: transfer of the pressure ridge to the smooth-lid cavity.

supp_cavity_transfer_fields.pdf
    First of the six smooth-lid cavity cases (nu = 0.08, 8 x 8 Q1/Q1 cells): reference speed
    with streamlines and reference mean-free pressure (computed Q2/Q1 solution, n = 384), and
    the velocity-error magnitude and mean-free pressure error of SH, the same-target constant
    and the pressure ridge on shared logarithmic scales.

Usage
    python3 plot_elev_supp_cavity_transfer.py           # figure from the stored data
    python3 plot_elev_supp_cavity_transfer.py --extract --archive DIR
                                                        # rebuild the data file from the authors'
                                                        # archive (or set ELEV_ARCHIVE)

Checks (the script stops on failure): the stored coarse nodal grids reproduce every archived
display sample (velocity on 129^2, pressure on 385^2 points; 1e-12); the archived absolute
pressure errors are reproduced; the plotted norm ratios equal 0.477/0.685 (velocity) and
0.094/0.361 (pressure) quoted in the supplement.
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

STUDY = "cavity_transfer"
DATA = ft.DATA / STUDY
LOGDIR = ft.logdir(STUDY)
#: authors' archive (read only; --extract and --archive-check only): paths relative to the
#: archive directory
ARCHIVE_SOURCES = {"figure": "runs/2026-10-20_mltau_visual_novelty_audit/local_release_QA55_extension/"
                             "physical_v3/figure"}
ARMS = [("sh", "SH"), ("constant", "same-target constant"), ("ridge", "pressure ridge")]
SEEDS = np.column_stack([np.full(8, 0.5), [0.12, 0.22, 0.34, 0.46, 0.58, 0.70, 0.82, 0.90]])


def extract(archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    DATA.mkdir(parents=True, exist_ok=True)
    src = sources["figure"] / "cavity_plot_data.npz"
    rec = sources["figure"] / "PLOT_DATA_RECEIPT.json"
    a = np.load(src)
    receipt = json.loads(rec.read_text())
    fg, pg = a["flow_grid"], a["pressure_grid"]
    out = {"flow_grid": fg, "pressure_grid": pg, "ref_flow": a["flow"][0],
           "ref_p": a["mean_free_pressure"][0]}
    n = 8
    sf, sp = (len(fg) - 1) // n, (len(pg) - 1) // n
    xs = np.linspace(0, 1, n + 1)
    assert np.allclose(fg[::sf], xs, atol=1e-15) and np.allclose(pg[::sp], xs, atol=1e-15)
    for k, (key, _) in enumerate(ARMS, start=1):
        U = np.zeros((n + 1, n + 1, 3))
        U[..., :2] = a["flow"][k][::sf, ::sf]
        U[..., 2] = a["mean_free_pressure"][k][::sp, ::sp]
        out[f"{key}_U"] = U
    out["xs"] = xs
    np.savez_compressed(DATA / "cavity_transfer.npz", **out)
    scores = {s["arm"]: s["errors"] for s in receipt["full_FE_error_scores"]}
    ft.dump_json(DATA / "cavity_transfer.json",
                 {"case": receipt["case"], "reference": receipt["reference"],
                  "errors": scores, "selection": receipt["selection"]})
    (DATA / "README.md").write_text("\n".join([
        "# Smooth-lid cavity transfer data (supplement figure supp_cavity_transfer_fields)", "",
        "Source (read only): authors' archive, `" + sources.relative("figure") + "`", "",
        "| file | content | source | source SHA-256 |", "|---|---|---|---|",
        "| cavity_transfer.npz `ref_flow`, `ref_p` | computed Q2/Q1 reference (n = 384): (u, v) on "
        "the 129^2 display grid, mean-free pressure on all 385^2 reference pressure vertices | "
        "cavity_plot_data.npz | " + ft.sha256_file(src) + " |",
        "| cavity_transfer.npz `<arm>_U` | Q1 nodal values (u, v, mean-free p) of the 8 x 8 runs "
        "(SH, same-target constant, pressure ridge), taken at the coarse nodes of the display "
        "grids; the plotting script re-samples them and checks every archived sample | "
        "cavity_plot_data.npz | " + ft.sha256_file(src) + " |",
        "| cavity_transfer.json | finite-element error norms against the reference | "
        "PLOT_DATA_RECEIPT.json | " + ft.sha256_file(rec) + " |", ""]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored data from the authors' archive")
    ap.add_argument("--archive-check", action="store_true",
                    help="also compare with the archived display arrays (needs the archive)")
    ea.add_option(ap)
    args = ap.parse_args()
    if args.extract:
        extract(args.archive)
        return
    ft.use(fs)
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    log = []
    d = np.load(DATA / "cavity_transfer.npz")
    meta = json.loads((DATA / "cavity_transfer.json").read_text())
    fg, pg, xs = d["flow_grid"], d["pressure_grid"], d["xs"]
    FX, FY = np.meshgrid(fg, fg)
    PX, PY = np.meshgrid(pg, pg)
    ref_flow, ref_p = d["ref_flow"], d["ref_p"]
    verr, perr, flows, press = {}, {}, {}, {}
    for key, _ in ARMS:
        U = d[f"{key}_U"]
        flows[key] = ft.sample_q1(xs, xs, U, FX, FY)[..., :2]
        press[key] = ft.sample_q1(xs, xs, U, PX, PY)[..., 2]
        verr[key] = np.linalg.norm(flows[key] - ref_flow, axis=-1)
        perr[key] = np.abs(press[key] - ref_p)
    if args.archive_check:
        a = np.load(ea.Sources(ARCHIVE_SOURCES, DATA, args.archive)["figure"] / "cavity_plot_data.npz")
        for k, (key, _) in enumerate(ARMS, start=1):
            assert np.max(np.abs(flows[key] - a["flow"][k])) < 1e-12, key
            assert np.max(np.abs(press[key] - a["mean_free_pressure"][k])) < 1e-12, key
            assert np.max(np.abs(perr[key] - a["absolute_pressure_error"][k - 1])) < 1e-12, key
        log.append("archive check: re-sampled coarse fields equal all archived display samples "
                   "(<1e-12)")
    err = meta["errors"]
    ru = {k: err[k]["velocity_L2"] / err["sh"]["velocity_L2"] for k, _ in ARMS}
    rp = {k: err[k]["p_L2"] / err["sh"]["p_L2"] for k, _ in ARMS}
    for k, name in ARMS:
        log.append(f"{name:22s} e_u {err[k]['velocity_L2']:.10e} ratio {ru[k]:.6f}; "
                   f"e_p {err[k]['p_L2']:.10e} ratio {rp[k]:.6f}; sample max |e_u| "
                   f"{verr[k].max():.6e}, |e_p| {perr[k].max():.6e}")
    assert round(ru["constant"], 3) == 0.477 and round(ru["ridge"], 3) == 0.685
    assert round(rp["constant"], 3) == 0.094 and round(rp["ridge"], 3) == 0.361
    assert abs(max(perr[k].max() for k, _ in ARMS) - 0.33780550591024133) < 1e-12
    speed = np.linalg.norm(ref_flow, axis=-1)
    pmax = float(np.abs(ref_p).max())
    log.append(f"reference speed max {speed.max():.6f}; |p_ref - pbar_ref| max {pmax:.10f}")
    for k, _ in ARMS:
        log.append(f"{k}: fraction of velocity samples below 1e-4 {np.mean(verr[k] < 1e-4):.4f}; "
                   f"pressure {np.mean(perr[k] < 1e-4):.4f}")

    W = fs.SUPP_TEXTWIDTH_IN
    left, gapc, cbw = 0.40, 0.06, 0.07
    P = (W - left - 0.07 - cbw - 0.66 - 2 * gapc - 0.08 - cbw - 0.66) / 4
    top, rowgap, bottom = 0.42, 0.30, 0.36
    H = top + 2 * P + rowgap + bottom
    fig = plt.figure(figsize=(W, H))
    x_ref = left
    x_cb0 = x_ref + P + 0.07
    x_err = [x_cb0 + cbw + 0.66 + j * (P + gapc) for j in range(3)]
    x_cb1 = x_err[2] + P + 0.08
    cmap_log = ft.SEQUENTIAL.copy()
    cmap_log.set_under(ft.SEQUENTIAL(0.0))
    rows = [(speed, Normalize(0, 1), ft.SEQUENTIAL, r"$|\boldsymbol u_{\mathrm{ref}}|$",
             verr, LogNorm(1e-4, 1e-1), r"$|\boldsymbol u_h-\boldsymbol u_{\mathrm{ref}}|$",
             fg, ru, "u"),
            (ref_p, Normalize(-pmax, pmax), ft.DIVERGING,
             r"$p_{\mathrm{ref}}-\bar p_{\mathrm{ref}}$", perr, LogNorm(1e-4, 1e0),
             r"$|p_h-p_{\mathrm{ref}}-\bar e_p|$", pg, rp, "p")]
    for i, (ref, rnorm, rcmap, rlab, errs, enorm, elab, grid, ratio, q) in enumerate(rows):
        y0 = (bottom + (1 - i) * (P + rowgap)) / H
        h = 0.5 * (grid[1] - grid[0])
        ext = (-h, 1 + h, -h, 1 + h)
        panels = [(x_ref, ref, rnorm, rcmap, "reference", None)]
        panels += [(x_err[j], errs[k], enorm, cmap_log, name, k) for j, (k, name) in enumerate(ARMS)]
        for n, (x0, z, nm, cm, name, k) in enumerate(panels):
            ax = fig.add_axes([x0 / W, y0, P / W, P / H])
            ax.imshow(z, origin="lower", extent=ext, cmap=cm, norm=nm, interpolation="nearest",
                      rasterized=True)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            if i == 0 and n == 0:
                sp = ax.streamplot(fg, fg, ref_flow[..., 0], ref_flow[..., 1], start_points=SEEDS,
                                   color="white", linewidth=0.5, density=1.2, arrowsize=0.5,
                                   maxlength=2.0, minlength=0.05, integration_direction="both",
                                   broken_streamlines=True)
                sp.lines.set_rasterized(False)
                n_vert = sum(len(p) for p in sp.lines.get_segments())
                log.append(f"streamlines: 8 seeds at x = 0.5, {n_vert} segments drawn")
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
                            fontsize=fs.BASE_PT)
            if k is not None:
                if k == "sh":
                    txt = rf"$e_{q}^{{\mathrm{{SH}}}}={err['sh']['velocity_L2' if q == 'u' else 'p_L2']:.3g}$"
                else:
                    txt = rf"$e_{q}/e_{q}^{{\mathrm{{SH}}}}={ratio[k]:.3f}$"
                ax.annotate(txt, (0.5, 1), xycoords="axes fraction", xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=fs.TICK_PT)
        cax = fig.add_axes([x_cb0 / W, y0, cbw / W, P / H])
        if i == 0:
            ft.scaled_colorbar(fig, cax, rnorm, rcmap, rlab, fontsize=fs.TICK_PT,
                               labelsize=fs.BASE_PT, exponent=0, ticks=[0, 0.5, 1])
        else:
            ft.scaled_colorbar(fig, cax, rnorm, rcmap, rlab, fontsize=fs.TICK_PT,
                               labelsize=fs.BASE_PT, exponent=0, ticks=[-0.8, -0.4, 0, 0.4, 0.8])
        cax = fig.add_axes([x_cb1 / W, y0, cbw / W, P / H])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=enorm, cmap=cmap_log), cax=cax,
                          extend="min", extendfrac=0.06)
        cb.ax.tick_params(labelsize=fs.TICK_PT, length=2, width=0.5, pad=1.5)
        cb.ax.minorticks_off()
        cb.set_label(elab, fontsize=fs.BASE_PT, labelpad=2)
        cb.outline.set_linewidth(0.5)
    ft.finish(fs, fig, "supp_cavity_transfer_fields", None, log)
    ft.write_log(LOGDIR, f"values_{STUDY}.txt", log)
    print("\n".join(log))


if __name__ == "__main__":
    main()
