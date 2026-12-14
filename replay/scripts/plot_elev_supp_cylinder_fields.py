#!/usr/bin/env python3
"""Fine-mesh speed and kinematic pressure on the cylinder channel (supplement, cylinder section).

supp_cylinder_fields.pdf replaces the former fine-mesh field figure: steady
vector-Laplacian solutions on the 33,000-cell mesh of the same-form Q2 reference
(order 2 on the same mesh), SH, metric (phys.) (unit multipliers on the metric law with
the physical time scale; "mrss" in the archived records), the tuned pair (c_M, c_C) = (2, 0.5), and the corpus-A fits B_8,
R_D and R_S.  Left column speed |u|, right column kinematic pressure p; each column
shares one colour scale over all seven rows (full sampled range, no clipping).

Two modes
---------
``--extract``  (needs ``--archive DIR`` or the environment variable ELEV_ARCHIVE)
               evaluates the archived finite-element fields (isoparametric Q1/Q2 maps)
               on the pixel grid of the former figure (1650 x 308 pixel centres),
               checks the shared colour limits against the receipt of the former figure
               and the velocity/pressure discrepancies against independently replayed
               arrays, then stores the display arrays (825 x 154
               pixel centres, float32) in verification/supp_figure_data/cylinder_fields/.
default        renders from verification/supp_figure_data/cylinder_fields/ only and writes
               the value log to verification/supp_figure_data/cylinder_fields/logs/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
DATA = ROOT / "verification" / "supp_figure_data" / "cylinder_fields"
LOGDIR = DATA / "logs"

#: authors' archive (read only; --extract only): paths relative to the archive directory; the
#: independent replay arrays (check only) are listed in archive_sources.json next to the data
ARCHIVE_SOURCES = {"completion": "runs/2026-09-21_mltau_dfg_completion",
                   "contract": "runs/2026-09-20_mltau_dfg_contract",
                   "replay_display": None}
RUN = CONTRACT = REPLAY = None

ARMS = ["reference", "sh", "mrss", "fixed", "blind8_0", "rdeploy_0", "rsecant_0"]
LABELS = {"reference": "$Q_2$\nreference", "sh": "SH", "mrss": "metric\n(phys.)", "fixed": "tuned pair",
          "blind8_0": "$B_8$", "rdeploy_0": "$R_D$", "rsecant_0": "$R_S$"}
#: iso-lines drawn over the colour layer (same levels in every row)
LEVELS = [[0.1, 0.2, 0.3], [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]]
NX, NY = 1650, 308          # pixel grid of the former figure (check)
DX, DY = 825, 154           # stored display grid


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==================================================================================
# Extraction
# ==================================================================================
def field_path(arm):
    if arm == "reference":
        name = "vector_laplacian__fine__2__sh.npz"
        return RUN / "parent_audit/fields" / name, json.loads((RUN / "parent_audit/receipt.json").read_text())["cached_fields"][name]
    if arm.startswith("blind8"):
        name = f"vector_laplacian__fine__{arm}.npz"
        return RUN / "extra_fields" / name, json.loads((RUN / "receipts/extra_audit.json").read_text())["cached_fields"][name]
    name = f"vector_laplacian__fine__1__{arm}.npz"
    return RUN / "parent_audit/fields" / name, json.loads((RUN / "parent_audit/receipt.json").read_text())["cached_fields"][name]


def grid(nx, ny):
    x = (np.arange(nx) + .5) * 2.2 / nx
    y = (np.arange(ny) + .5) * .41 / ny
    X, Y = np.meshgrid(x, y)
    mask = (X - .2) ** 2 + (Y - .2) ** 2 > (.05 + 1e-6) ** 2
    return x, y, X, Y, mask


def extract(log, archive=None):
    global RUN, CONTRACT, REPLAY
    import elev_archive as ea
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    RUN, CONTRACT, REPLAY = src["completion"], src["contract"], src["replay_display"]

    def name(path):                     # path inside the authors' archive
        return str(path.relative_to(src.root)) if path.is_relative_to(src.root) else path.name

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CONTRACT))
    import isoparametric as I  # archived sampler of the former figure (read-only)
    receipt = json.loads((RUN / "receipts/plot_contract.json").read_text())
    replay = np.load(REPLAY)
    sources = {}
    samplers = {}
    for arm in ARMS:
        p, expected = field_path(arm)
        got = sha256_file(p)
        assert got == expected, (arm, got, expected)
        sources[name(p)] = dict(label=f"field {arm}", sha256=got)
        with np.load(p) as f:
            samplers[arm] = (I.Sampler(f["x"], f["q"]), f["v"].copy())
    out = {}
    for (nx, ny, store) in ((NX, NY, False), (DX, DY, True)):
        x, y, X, Y, mask = grid(nx, ny)
        pts = np.column_stack([X[mask], Y[mask]])
        vals = {}
        for arm in ARMS:
            s, v = samplers[arm]
            vals[arm] = s.values(v, s.locate(pts))
        if not store:
            speed = [np.linalg.norm(vals[a][:, :2], axis=1) for a in ARMS]
            pres = [vals[a][:, 2] for a in ARMS]
            lim = [[min(float(v.min()) for v in speed), max(float(v.max()) for v in speed)],
                   [min(float(v.min()) for v in pres), max(float(v.max()) for v in pres)]]
            arch = receipt["fields"]["shared_limits"]
            for i, nm in enumerate(("speed", "pressure")):
                for j in range(2):
                    rel = abs(lim[i][j] - arch[i][j]) / abs(arch[i][j])
                    log.append(f"[extract] shared {nm} limit {j}: {lim[i][j]:.15e} archived {arch[i][j]:.15e} rel {rel:.1e}")
                    assert rel <= 1e-12
            assert receipt["fields"]["sample_count"] == int(mask.sum())
            # discrepancies against the independently replayed arrays (same grid)
            ref = vals["reference"]
            for arm in ARMS[1:]:
                eu = np.linalg.norm(vals[arm][:, :2] - ref[:, :2], axis=1)
                ep = np.abs(vals[arm][:, 2] - ref[:, 2])
                for q, mine in (("eu", eu), ("ep", ep)):
                    theirs = replay[f"{arm}__{q}__full"][mask]
                    d = float(np.max(np.abs(mine - theirs)))
                    log.append(f"[extract] replay check {arm:10s} {q}: max|diff| {d:.3e} (max {theirs.max():.4e})")
                    assert d <= 1e-12 * max(1.0, float(theirs.max())) or d <= 1e-15
            out["check_limits"] = lim
        else:
            payload_s = dict(x=x, y=y, mask=mask)
            payload_p = dict(x=x, y=y, mask=mask)
            for arm in ARMS:
                sp = np.full(X.shape, np.nan, np.float32)
                pr = np.full(X.shape, np.nan, np.float32)
                sp[mask] = np.linalg.norm(vals[arm][:, :2], axis=1)
                pr[mask] = vals[arm][:, 2]
                payload_s[arm] = sp
                payload_p[arm] = pr
            DATA.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(DATA / "speed.npz", **payload_s)
            np.savez_compressed(DATA / "pressure.npz", **payload_p)
    sources[name(RUN / "receipts/plot_contract.json")] = dict(label="receipt of the former figure (shared limits)",
                                                             sha256=sha256_file(RUN / "receipts/plot_contract.json"))
    sources[name(REPLAY)] = dict(label="independent replay arrays (check only)", sha256=sha256_file(REPLAY))
    sources[name(CONTRACT / "isoparametric.py")] = dict(label="archived isoparametric sampler",
                                                       sha256=sha256_file(CONTRACT / "isoparametric.py"))
    meta = dict(full_grid=[NX, NY], display_grid=[DX, DY], shared_limits_full_grid=out["check_limits"],
                shared_limits_archived=receipt["fields"]["shared_limits"], rows=ARMS)
    (DATA / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    (DATA / "SOURCES.json").write_text(json.dumps(sources, indent=1) + "\n")


# ==================================================================================
# Rendering
# ==================================================================================
def render(log):
    import figstyle as fs
    fs.use()
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Circle
    sys.path.insert(0, str(HERE))
    from plot_elev_supp_atlas import finish  # same output path, compaction and checks

    DIV = LinearSegmentedColormap.from_list(
        "blue_orange", ["#053061", "#2166AC", "#6BAED6", "#C6DBEF", "#F7F7F7",
                        "#FDD0A2", "#FD8D3C", "#D94801", "#7F2704"], N=511)
    S = dict(np.load(DATA / "speed.npz"))
    Pp = dict(np.load(DATA / "pressure.npz"))
    meta = json.loads((DATA / "meta.json").read_text())
    lim = meta["shared_limits_full_grid"]          # full sampled range of the former figure
    smax = lim[0][1]
    pmax = max(abs(lim[1][0]), abs(lim[1][1]))
    norms = [Normalize(0.0, smax), Normalize(-pmax, pmax)]
    cmaps = [matplotlib.colormaps["viridis"].copy(), DIV.copy()]
    for c in cmaps:
        c.set_bad("white")
    W = fs.size(1.0, 1.0, supplement=True)[0]
    labw, gap, right = 0.74, 0.16, 0.04
    pw = (W - labw - gap - right) / 2
    ph = pw * 0.41 / 2.2
    top, rowgap, xlab, cbh, cbgap, cblab = 0.22, 0.045, 0.30, 0.07, 0.10, 0.30
    H = top + 7 * ph + 6 * rowgap + xlab + cbgap + cbh + cblab
    fig = plt.figure(figsize=(W, H))
    xe = np.linspace(0, 2.2, DX + 1)
    ye = np.linspace(0, .41, DY + 1)
    im = [None, None]
    for r, arm in enumerate(ARMS):
        y0 = H - top - (r + 1) * ph - r * rowgap
        for c, data in enumerate((S, Pp)):
            x0 = labw + c * (pw + gap)
            ax = fig.add_axes([x0 / W, y0 / H, pw / W, ph / H])
            im[c] = ax.pcolormesh(xe, ye, data[arm], cmap=cmaps[c], norm=norms[c], shading="flat", rasterized=True)
            xc = (xe[:-1] + xe[1:]) / 2
            yc = (ye[:-1] + ye[1:]) / 2
            ax.contour(xc, yc, data[arm], levels=LEVELS[c], colors="black", linewidths=0.35, alpha=0.75,
                       linestyles="solid", zorder=2)
            ax.add_patch(Circle((.2, .2), .05, facecolor="white", edgecolor="black", lw=0.4, zorder=3))
            ax.set_xlim(0, 2.2)
            ax.set_ylim(0, .41)
            ax.set_aspect("equal")
            ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.2])
            ax.set_yticks([0, .41])
            ax.tick_params(labelsize=7, length=2, pad=1.5)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.5)
            if r < 6:
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels(["0", "0.5", "1", "1.5", "2", ""])
                ax.set_xlabel(r"$x$ (m)", fontsize=7.5, labelpad=1)
            if c == 1:
                ax.set_yticklabels([])
            else:
                ax.set_yticklabels(["0", "0.41"])
                tl = ax.get_yticklabels()
                tl[0].set_verticalalignment("bottom")
                tl[-1].set_verticalalignment("top")
            if r == 0:
                ax.set_title([r"speed $|\boldsymbol{u}|$", r"kinematic pressure $p$"][c], fontsize=8, pad=3)
            v = data[arm][np.isfinite(data[arm])]
            log.append(f"[cylinder] {arm:10s} {['speed', 'pressure'][c]:8s} min {float(v.min()):+.6e} max {float(v.max()):+.6e}")
        fig.text(0.02 / W, (y0 + ph / 2) / H, LABELS[arm], ha="left", va="center", fontsize=8, linespacing=1.0)
    yb = H - top - 7 * ph - 6 * rowgap - xlab - cbgap - cbh
    labels = [r"speed (m\,s$^{-1}$)", r"kinematic pressure (m$^2$\,s$^{-2}$)"]
    for c in range(2):
        x0 = labw + c * (pw + gap)
        cax = fig.add_axes([(x0 + 0.1 * pw) / W, yb / H, 0.8 * pw / W, cbh / H])
        cb = fig.colorbar(im[c], cax=cax, orientation="horizontal")
        t = [0, 0.1, 0.2, 0.3, 0.4] if c == 0 else [-0.1, -0.05, 0, 0.05, 0.1]
        cb.set_ticks(t)
        cb.set_ticklabels([f"{v:g}" for v in t])
        cb.ax.tick_params(labelsize=7, length=2, pad=1.5, width=0.5)
        cb.outline.set_linewidth(0.5)
        cb.set_label(labels[c], fontsize=7.5, labelpad=2)
    log.append(f"[cylinder] colour scales: speed [0, {smax:.15e}] (archived max {meta['shared_limits_archived'][0][1]:.15e}); "
               f"pressure +-{pmax:.15e} (archived range {meta['shared_limits_archived'][1]})")
    finish(fig, "supp_cylinder_fields", log, jpeg_quality=84)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored data from the authors' archive")
    ap.add_argument("--log", default=str(LOGDIR / "values_cylinder_fields.txt"))
    import elev_archive as ea
    ea.add_option(ap)
    args = ap.parse_args()
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log = []
    if args.extract:
        extract(log, args.archive)
        Path(args.log.replace(".txt", "_extract.txt")).write_text("\n".join(log) + "\n")
        log = []
    render(log)
    Path(args.log).write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
