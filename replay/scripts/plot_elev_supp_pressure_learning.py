#!/usr/bin/env python3
"""Pressure-ridge study figures of the supplement (production solver).

supp_ridge_fields.pdf
    Signed mean-free pressure error of SH and of the pressure ridge, and the
    ridge's multiplier field c_K, on the first mesh/aspect MMS test case
    (20 x 12 cells, nu = 0.014) and the first changed-pressure MMS test case
    (k = 1.5, 12 x 12 cells, nu = 0.01).  Error scale shared within a row
    (symmetric about zero, full range); multiplier scale logarithmic and
    fixed to the admissible range [0.004, 30].  Colour layers rasterised at
    300 dpi.
supp_ridge_refinement.pdf
    Ratio of the pressure ridge's error to that of the same-target constant
    (mean-free pressure and velocity) on uniform n x n grids, n = 8, 12, 18,
    24, for the eight parameter combinations of the refinement ladder; grey
    band: cell sizes of the training grids.
supp_ridge_work_precision.pdf
    Mean-free pressure error against complete-pipeline wall time (median of
    ten repetitions) with one solver process per deployment, for SH, the
    same-target constant and the ridge with cold and SH-seeded target starts,
    on the two MMS cases of the cost study.

Data (all inside verification/supp_figure_data/pressure_learning, README
there): ladder_results.json (refinement ladder, separate processes),
deployment_results.json (one solver process), fields.npz and
fields_meta.json (sampled error maps and multiplier fields, produced by
``--extract`` from the archived solution files; requires scipy).  ``--extract``
reads the authors' archive (``--archive DIR`` or the environment variable
ELEV_ARCHIVE); when the archive is given, the refinement ratios are also
compared with the data file of the former refinement figure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import numpy as np

import figstyle as fs
import elev_supp_linetools as lt
import elev_archive as ea

fs.use()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification" / "supp_figure_data" / "pressure_learning"
OUT = ROOT / "figures" / "elev_20261213"
#: authors' archive (read only): paths relative to the archive directory; the data file of the
#: former refinement figure (optional check) is listed in archive_sources.json next to the data
ARCHIVE_SOURCES = {"heldout_study": "runs/2026-10-18_mltau_pressure_learning_v10",
                   "ladder": "runs/2026-10-18_mltau_pressure_learning_v12/RESULTS.json",
                   "deployment": "runs/2026-10-18_mltau_pressure_learning_v14/RESULTS.json",
                   "former_refinement_csv": None}
#: stored copy -> (archive source, SHA-256)
COPIES = {"ladder_results.json": ("ladder", "005cb5f6db3d73cb1fa1a35082bdffbb3ff3a475aed1db300d2d9ca888ee6329"),
          "deployment_results.json": ("deployment", "6bd91692608b3cdaf7252e8b2b2b3337e28f9bb7e84807d24fa064efe267d282")}

# blue-white-orange diverging map (blue half of RdBu, orange half of PuOr)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_orange", ["#053061", "#2166AC", "#4393C3", "#92C5DE", "#F7F7F7",
                    "#FDB863", "#E08214", "#B35806", "#7F3B08"])


# ---------------------------------------------------------------------------
# extraction (archive -> P)
# ---------------------------------------------------------------------------
def _netcdf_shim():
    """Minimal netCDF4.Dataset on top of scipy (the files are CDF-2)."""
    from scipy.io import netcdf_file

    class Dataset:
        def __init__(self, path):
            self._f = netcdf_file(str(path), "r", mmap=False)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._f.close()

        def __getitem__(self, key):
            data = np.array(self._f.variables[key].data)

            class _W:
                def __getitem__(self, idx):
                    return data[idx]
            return _W()
    mod = types.ModuleType("netCDF4")
    mod.Dataset = Dataset
    sys.modules["netCDF4"] = mod


def extract_fields(log, V10):
    """Re-run the archived sampling of plot_fields.py ('main' subset) and store arrays."""
    _netcdf_shim()
    sys.path.insert(0, str(V10 / "vendor"))
    import common as V  # archived reader and exact solutions

    def load(root, row):
        with zipfile.ZipFile(root / row["archive"]) as z:
            raw = z.read(row["archive_prefix"] + "field.e")
        assert hashlib.sha256(raw).hexdigest() == row["archive_members"]["field.e"]["sha256"]
        with tempfile.TemporaryDirectory(prefix="ridge_fields_") as tmp:
            p = Path(tmp) / "field.e"
            p.write_bytes(raw)
            return V.R.load(p), hashlib.sha256(raw).hexdigest()

    result = json.loads((V10 / "RESULTS.json").read_bytes())
    data = json.loads((V10 / "TEST_INPUTS.json").read_bytes())
    rows = json.loads((V10 / "heldout_accuracy/ROWS.json").read_bytes())
    receipt = json.loads((V10 / "PRESSURE_FIGURE_RECEIPT.json").read_bytes())
    arrays, meta = {}, []
    for i, (fam, split) in enumerate([("mms", "geometry_test"), ("mms", "pressure_test")]):
        c = next(c for c in data if c["case"]["split"] == split and c["case"]["family"] == fam)
        spec = c["case"]
        base = next(r for r in c["rows"] if r["task"]["id"] == c.get("neutral"))
        ml = next(r for r in rows if r["task"]["case"] == spec and r["task"]["model"] == result["selected"])
        assert ml["passed"]
        sh, sh_sha = load(V10 / "fresh_controls", base)
        ridge, ml_sha = load(V10 / "heldout_accuracy", ml)
        lo = np.asarray(sh["lo"]).min(0)
        hi = np.asarray(sh["lo"] + sh["size"]).max(0)
        xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 161), np.linspace(lo[1], hi[1], 161))
        maps = []
        for m in (sh, ridge):
            truth = V.exact(spec, xx, yy, m["time"])
            f = V.R.sample(m, xx, yy)
            gauge = V.R.integrate(m, lambda x, y: V.exact(spec, x, y, m["time"]), 24)["p_gauge"]
            maps.append(f[:, :, 2] - truth[:, :, 2] - gauge)
        limit = max(float(np.max(abs(z))) for z in maps)
        rec = receipt["cases"][i]
        assert rec["case"] == spec and rec["SH_field"] == sh_sha and rec["ML_field"] == ml_sha
        assert abs(limit / rec["shared_full_error_limit"] - 1) < 1e-12, (limit, rec["shared_full_error_limit"])
        centers = np.asarray(sh["lo"] + sh["size"] / 2)
        cx, cy = np.unique(centers[:, 0]), np.unique(centers[:, 1])
        coeff = np.full((len(cy), len(cx)), np.nan)
        coeff[np.searchsorted(cy, centers[:, 1]), np.searchsorted(cx, centers[:, 0])] = \
            np.asarray(ml["task"]["values"])[sh["ids"]]
        assert np.isfinite(coeff).all()
        # cell edges of the tensor mesh
        ex = np.unique(np.r_[sh["lo"][:, 0], sh["lo"][:, 0] + sh["size"][:, 0]])
        ey = np.unique(np.r_[sh["lo"][:, 1], sh["lo"][:, 1] + sh["size"][:, 1]])
        arrays.update({f"r{i}_x": xx[0], f"r{i}_y": yy[:, 0], f"r{i}_err_sh": maps[0],
                       f"r{i}_err_ridge": maps[1], f"r{i}_coeff": coeff,
                       f"r{i}_edges_x": ex, f"r{i}_edges_y": ey})
        meta.append(dict(case=spec, SH_field_sha256=sh_sha, ridge_field_sha256=ml_sha,
                         shared_full_error_limit=limit,
                         max_abs_error_SH=float(np.max(abs(maps[0]))),
                         max_abs_error_ridge=float(np.max(abs(maps[1]))),
                         coeff_min=float(coeff.min()), coeff_max=float(coeff.max())))
        log.append(f"extract row {i}: {spec['name']} limit={limit:.12g} (receipt agrees to 1e-12 rel.); "
                   f"coeff range {coeff.min():.6g}-{coeff.max():.6g}")
    np.savez_compressed(DATA / "fields.npz", **arrays)
    (DATA / "fields_meta.json").write_text(json.dumps(dict(
        source="archived solution files of the held-out accuracy study and its fresh SH controls; "
               "sampling as in the archived field-figure script (161 x 161 points, mean-free "
               "pressure error with the quadrature-24 gauge)",
        receipt_sha256=lt.sha256(V10 / "PRESSURE_FIGURE_RECEIPT.json"), rows=meta), indent=2) + "\n")


def extract(log, archive=None):
    sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    V10 = sources["heldout_study"]
    rel = sources.relative("heldout_study")
    DATA.mkdir(parents=True, exist_ok=True)
    lines = ["# Pressure-ridge study: figure data", ""]
    for name, (key, pin) in COPIES.items():
        src = sources[key]
        digest = lt.sha256(src)
        assert digest == pin, (name, digest)
        shutil.copyfile(src, DATA / name)
        lines.append(f"* `{name}`: unchanged copy of `{sources.relative(key)}` in the authors' archive "
                     f"(SHA-256 `{digest}`)")
    extract_fields(log, V10)
    lines += ["* `fields.npz`, `fields_meta.json`: sampled pressure-error maps (SH and pressure ridge)",
              "  and ridge multiplier fields of two MMS test cases, computed by `--extract` from the",
              f"  zipped solution files under `{rel}/fresh_controls/raw` and `heldout_accuracy/raw`",
              "  (SHA-256 of each solution file in fields_meta.json; the maxima equal the archived",
              f"  figure receipt `{rel}/PRESSURE_FIGURE_RECEIPT.json`, SHA-256",
              f"  `{lt.sha256(V10 / 'PRESSURE_FIGURE_RECEIPT.json')}`)."]
    (DATA / "README.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# fields
# ---------------------------------------------------------------------------
def fields(out, log):
    z = np.load(DATA / "fields.npz")
    meta = json.loads((DATA / "fields_meta.json").read_text())["rows"]
    sq, top, rowh = 1.62, 0.22, 2.70
    W = fs.size(1.0, top + 2 * rowh - 0.12, supplement=True)
    fig = plt.figure(figsize=W)
    xs = [0.55, 0.55 + sq + 0.30, 0.55 + 2 * sq + 0.30 + 0.45]
    rows_top = [W[1] - top, W[1] - top - rowh]
    descr = [r"MMS, $20\times12$ cells, $\nu=0.014$", r"MMS, $k=1.5$, $12\times12$ cells, $\nu=0.01$"]
    cnorm = LogNorm(0.004, 30)
    letters = iter("abcdef")
    for i in range(2):
        x, y = z[f"r{i}_x"], z[f"r{i}_y"]
        lim = meta[i]["shared_full_error_limit"]
        enorm = Normalize(-lim, lim)
        axes = []
        for j in range(3):
            ax = fig.add_axes([xs[j] / W[0], (rows_top[i] - sq) / W[1], sq / W[0], sq / W[1]])
            axes.append(ax)
            if j < 2:
                f = z[f"r{i}_err_sh"] if j == 0 else z[f"r{i}_err_ridge"]
                im = ax.pcolormesh(x, y, f, cmap=DIVERGING, norm=enorm, shading="nearest",
                                   rasterized=True)
                log.append(f"fields row {i} {'SH' if j == 0 else 'ridge'}: min={f.min():.6g} "
                           f"max={f.max():.6g} max|e|={np.abs(f).max():.12g} "
                           f"(archived shared limit {lim:.12g})")
            else:
                c = z[f"r{i}_coeff"]
                cm = ax.pcolormesh(z[f"r{i}_edges_x"], z[f"r{i}_edges_y"], c, cmap="cividis",
                                   norm=cnorm, shading="flat", rasterized=True)
                log.append(f"fields row {i} multiplier: min={c.min():.6g} max={c.max():.6g} "
                           f"GM={lt.gm(c):.6g} cells={c.size}")
            ax.set_aspect("equal")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0", "", "1"])
            ax.set_yticks([0, 0.5, 1], ["0", "", "1"])
            ax.set_xlabel("$x$", labelpad=-6)
            if j == 0:
                ax.set_ylabel("$y$", labelpad=-4)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(True)
            fs.panel_label(ax, next(letters))
            ax.text(1.0, 1.0, ["SH", "pressure ridge", "ridge multiplier"][j],
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=fs.TICK_PT,
                    color=fs.DARK_GREY)
        fig.text(0.08 / W[0], (rows_top[i] - sq / 2) / W[1], descr[i], rotation=90,
                 ha="center", va="center", fontsize=fs.TICK_PT)
        # colour bars under the row
        cb_y = (rows_top[i] - sq - 0.43) / W[1]
        cax = fig.add_axes([xs[0] / W[0], cb_y, (xs[1] + sq - xs[0]) / W[0], 0.075 / W[1]])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_ticks([-lim, -lim / 2, 0, lim / 2, lim])
        cb.set_ticklabels([("$-$" if t < 0 else "") + f"{abs(t):.3f}" for t in
                           (-lim, -lim / 2, 0, lim / 2, lim)])
        cb.set_label(r"signed mean-free pressure error $p_h-p$", labelpad=1)
        cb.outline.set_linewidth(0.5)
        cax2 = fig.add_axes([xs[2] / W[0], cb_y, sq / W[0], 0.075 / W[1]])
        cb2 = fig.colorbar(cm, cax=cax2, orientation="horizontal")
        cb2.set_ticks([0.004, 0.03, 0.3, 3, 30], labels=["0.004", "0.03", "0.3", "3", "30"])
        cb2.minorticks_off()
        cb2.set_label(r"$c_K$", labelpad=1)
        cb2.outline.set_linewidth(0.5)
        for cbar in (cb, cb2):
            cbar.solids.set_rasterized(True)
    with plt.rc_context({"savefig.dpi": 300}):      # colour layers at 300 dpi
        lt.save_subset(fig, out / "supp_ridge_fields.pdf")


# ---------------------------------------------------------------------------
# refinement ladder
# ---------------------------------------------------------------------------
LADDER = (("mms", 0.014, 1, r"MMS, $k=1$, $\nu=0.014$"),
          ("mms", 0.028, 1, r"MMS, $k=1$, $\nu=0.028$"),
          ("mms", 0.01, 1.5, r"MMS, $k=1.5$, $\nu=0.01$"),
          ("mms", 0.03, 3.5, r"MMS, $k=3.5$, $\nu=0.03$"),
          ("kov", 0.014, 1, r"Kovasznay, $\nu=0.014$"),
          ("poly", 0.014, 1, r"polynomial, $\nu=0.014$"),
          ("gaussian", 0.045, 1, r"Gaussian vortex, $\nu=0.045$"),
          ("linke", 0.006, 1, r"pressure gradient, $\nu=0.006$"))
NS = (8, 12, 18, 24)


def refinement(out, log, archive=None):
    a = json.loads((DATA / "ladder_results.json").read_text())
    groups = {(g["case"]["family"], g["case"]["nu"], g["case"].get("k", 1), g["case"]["nx"], g["arm"]): g
              for g in a["groups"]}
    old = {}
    former = None
    if ea.given(archive):
        sources = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
        if sources.has("former_refinement_csv"):
            former = sources["former_refinement_csv"]
    if former is not None:
        import csv
        with former.open() as f:
            for r in csv.DictReader(line for line in f if not line.startswith("#")):
                if r["element"] == "point" and r["plotted_y"] not in ("", "nan"):
                    old[(r["panel"], r["quantity"], int(r["n"]))] = float(r["plotted_y"])
    fig, axes = plt.subplots(2, 4, figsize=fs.size(1.0, 3.75, supplement=True))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.20, wspace=0.12, hspace=0.30)
    blue = fs.OKABE_ITO["blue"]
    stys = {"pressure": dict(color=blue, marker="h", ls="-", mfc=blue, mec=blue),
            "velocity": dict(color=blue, marker="h", ls=(0, (4, 2)), mfc="white", mec=blue)}
    nchk = 0
    for ax, (fam, nu, k, desc), letter in zip(axes.ravel(), LADDER, "abcdefgh"):
        fs.band(ax, 8, 12, orientation="v")
        fs.parity(ax, 1.0, "h")
        failed = []
        for qi, q in ((1, "pressure"), (0, "velocity")):
            xs, ys = [], []
            for n in NS:
                r, c = groups.get((fam, nu, k, n, "ridge_cold")), groups[(fam, nu, k, n, "constant")]
                assert c["eligible"]
                if r is None or not r["eligible"]:
                    failed.append(n)
                    continue
                w = groups[(fam, nu, k, n, "ridge_warm")]
                assert abs(w["errors"][qi] / r["errors"][qi] - 1) < 1e-9
                v = r["errors"][qi] / c["errors"][qi]
                xs.append(n)
                ys.append(v)
                key = (letter, q, n)
                if key in old:
                    assert abs(old[key] - v) < 1e-12, (key, old[key], v)
                    nchk += 1
                log.append(f"refinement ({letter}) {fam} nu={nu} k={k} n={n} {q}: "
                           f"ridge/constant={v:.6f} (ridge {r['errors'][qi]:.6e}, "
                           f"constant {c['errors'][qi]:.6e})")
            ax.plot(xs, ys, lw=1.0, ms=4.0, mew=0.8, zorder=3, **stys[q])
        for n in sorted(set(failed)):
            sh = groups[(fam, nu, k, n, "SH")]
            assert not sh["eligible"]
            log.append(f"refinement ({letter}) n={n}: SH solve failed, no ridge result")
        ax.set_yscale("log")
        if letter == "h":
            ax.set_ylim(0.035, 1.25)
            ax.set_yticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
        else:
            ax.set_ylim(0.47, 1.2)
            ax.set_yticks([0.6, 0.8, 1.0, 1.2], ["0.6", "0.8", "1", "1.2"])
            if letter not in "ae":
                ax.set_yticklabels([])
        ax.minorticks_off()
        ax.set_xscale("log")
        ax.set_xlim(7, 27)
        ax.set_xticks(NS, [str(n) for n in NS])
        ax.minorticks_off()
        if letter in "efgh":
            ax.set_xlabel(r"$n=L/h$")
        fs.panel_label(ax, letter)
        right = letter != "h"
        ax.text(0.96 if right else 0.04, 0.04, desc.replace(", $\\nu", "\n$\\nu"),
                transform=ax.transAxes, ha="right" if right else "left", va="bottom", fontsize=7.5, color=fs.DARK_GREY, linespacing=1.1)
        if failed:
            ax.text(0.40, 0.55, "SH failed at\n" + rf"$n={','.join(map(str, sorted(set(failed))))}$",
                    transform=ax.transAxes, fontsize=7.5, color=fs.DARK_GREY, ha="left",
                    va="center")
    axes[0, 0].set_ylabel("ridge / same-target\nconstant")
    axes[1, 0].set_ylabel("ridge / same-target\nconstant")
    if former is None:
        log.append("refinement: comparison with the data file of the former figure skipped "
                   "(authors' archive not given)")
    else:
        log.append(f"refinement: {nchk} plotted ratios equal the archived figure CSV (|diff| < 1e-12)")
    handles = [Line2D([], [], lw=1.0, ms=4.0, mew=0.8, label=r"mean-free pressure $e_p$",
                      **stys["pressure"]),
               Line2D([], [], lw=1.0, ms=4.0, mew=0.8, label=r"velocity $e_u$", **stys["velocity"]),
               Patch(color=fs.LIGHT_GREY, lw=0, label="cell sizes of the training grids")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.54, -0.005),
               columnspacing=1.6)
    lt.save_subset(fig, out / "supp_ridge_refinement.pdf")


# ---------------------------------------------------------------------------
# work-precision
# ---------------------------------------------------------------------------
ARMS = (("SH", "SH", None), ("constant", "same-target constant", None),
        ("ridge_cold", "pressure ridge", "pressure ridge, cold target start"),
        ("ridge_warm", "pressure ridge", "pressure ridge, SH-seeded start"))


def work_precision(out, log):
    a = json.loads((DATA / "deployment_results.json").read_text())
    assert a["passed"]
    groups = a["groups"]
    # text check: ridge / constant median wall time, GM over the common grids
    by = {(g["case"]["name"], g["arm"]): g for g in groups}
    for arm, stated in (("ridge_warm", 1.438), ("ridge_cold", 1.495)):
        names = sorted({n for n, ar in by if ar == arm and by[n, arm]["eligible"]
                        and by[n, "constant"]["eligible"]})
        g = lt.gm([by[n, arm]["wall_median"] / by[n, "constant"]["wall_median"] for n in names])
        log.append(f"work-precision text check: {arm}/constant wall GM over {len(names)} grids "
                   f"= {g:.4f} (text {stated})")
        assert len(names) == 29 and round(g, 3) == stated, (arm, g)
    names = sorted({n for n, ar in by if ar == "SH" and by[n, "SH"]["eligible"]
                    and by[n, "constant"]["eligible"]})
    g = lt.gm([by[n, "SH"]["wall_median"] / by[n, "constant"]["wall_median"] for n in names])
    log.append(f"work-precision text check: SH/constant wall GM over {len(names)} grids = {g:.4f} "
               "(text 1.024)")
    assert round(g, 3) == 1.024

    cases = [("mms", 0.014, 1, r"MMS, $k=1$, $\nu=0.014$"),
             ("mms", 0.03, 3.5, r"MMS, $k=3.5$, $\nu=0.03$")]
    fig, axes = plt.subplots(1, 2, figsize=fs.size(1.0, 2.55, supplement=True))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.30, wspace=0.22)
    for ax, (fam, nu, k, desc), letter in zip(axes, cases, "ab"):
        for arm, name, lab in ARMS:
            grp = sorted([g for g in groups if g["case"]["family"] == fam and g["case"]["nu"] == nu
                          and g["case"].get("k", 1) == k and g["arm"] == arm],
                         key=lambda g: g["case"]["nx"])
            assert len(grp) == 4 and all(g["eligible"] for g in grp)
            x = [g["wall_median"] for g in grp]
            y = [g["errors"][1] for g in grp]
            kw = fs.line(name, ms=4.2, lw=1.0)
            if arm == "ridge_warm":
                kw.update(mfc="white", ls=(0, (1, 1.2)))
            ax.plot(x, y, zorder=3, **kw)
            for g in grp:
                log.append(f"work-precision ({letter}) {arm} n={g['case']['nx']}: "
                           f"wall={g['wall_median']:.6f} s e_p={g['errors'][1]:.6e}")
            if arm == "constant":
                for xx, yy, g in zip(x, y, grp):
                    fs.annotate(ax, xx, yy, rf"${g['case']['nx']}^2$", dx_pt=-4, dy_pt=0,
                                ha="right", va="center", color=fs.DARK_GREY)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.8], ["0.3", "0.4", "0.5", "0.6", "0.8"])
        ax.set_xticks([], minor=True)
        ax.set_xlim(0.27, 0.92)
        ax.set_yticks([0.003, 0.005, 0.01, 0.02, 0.05, 0.1],
                      ["0.003", "0.005", "0.01", "0.02", "0.05", "0.1"])
        ax.set_yticks([], minor=True)
        ax.set_xlabel("complete-pipeline wall time (s)")
        ax.text(0.98, 0.98, desc, transform=ax.transAxes, ha="right", va="top",
                fontsize=fs.TICK_PT, color=fs.DARK_GREY)
        fs.panel_label(ax, letter)
    axes[0].set_ylabel(r"mean-free pressure error $e_p$")
    handles = [fs.handle("SH", with_line=True), fs.handle("same-target constant", with_line=True),
               fs.handle("pressure ridge", "pressure ridge, cold target start", with_line=True),
               Line2D([], [], label="pressure ridge, SH-seeded start",
                      **dict(fs.line("pressure ridge"), mfc="white", ls=(0, (1, 1.2))))]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.54, -0.01),
               columnspacing=1.6)
    lt.save_subset(fig, out / "supp_ridge_work_precision.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored data from the authors' archive")
    ea.add_option(ap)
    ap.add_argument("--only", choices=["fields", "refinement", "work"], default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--log", type=Path, default=None, help="write the value log here (default: stdout)")
    args = ap.parse_args()
    log = lt.Log([f"font backend: {fs.BACKEND}"])
    if args.extract:
        extract(log, args.archive)
    if args.only in (None, "work"):
        work_precision(args.out, log)
    if args.only in (None, "refinement"):
        refinement(args.out, log, args.archive)
    if args.only in (None, "fields"):
        fields(args.out, log)
    log.write(args.log)


if __name__ == "__main__":
    main()
