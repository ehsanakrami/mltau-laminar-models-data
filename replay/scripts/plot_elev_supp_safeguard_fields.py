#!/usr/bin/env python3
"""Fields of the feedback-safeguard study (supplement, feedback section).

supp_safeguard_cavity.pdf   smooth-lid cavity, nu = 0.08, n = 8   (former smooth_cavity_v0_n8_fields_transposed)
supp_safeguard_outlet.pdf   split outlet,      nu = 0.04, n = 16  (former split_outlet_v1_n16_fields_transposed)

Methods (rows or columns): SH, metric (phys.) (unit multipliers on the metric law with the
physical time scale; "physical MRSS" in the archive), tuned pair, R_D (corpus A) with unrelaxed feedback and with
safeguarded-Aitken feedback.  Quantities: speed |u_h|, velocity error |u_h - u_ref| and the
signed gauge-free pressure error (p_h - pbar_h) - (p_ref - pbar_ref), all against the
n = 384 Q2/Q1 reference; one colour scale per quantity over the five methods.

``--extract`` (needs ``--archive DIR`` or the environment variable ELEV_ARCHIVE) reads the
archived Exodus fields of the authors' archive (hash-checked), samples them on the pixel
grid of the former figure (192 x 192 / 360 x 192 pixel centres), recomputes the
integrated L2 errors with the study's own common-mesh Gauss rule and checks them against
the archived analysis record, then writes the plotted arrays to
verification/supp_figure_data/safeguard/.  The default mode renders from those files only and
writes the value log to verification/supp_figure_data/safeguard/logs/.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
DATA = ROOT / "verification" / "supp_figure_data" / "safeguard"
LOGDIR = DATA / "logs"
#: authors' archive (read only; --extract only): paths relative to the archive directory
ARCHIVE_SOURCES = {"study": "runs/2026-09-15_mltau_feedback_safeguard"}
RUN = None

ARMS = ["sh", "physical_mrss", "tuned_metric", "rdeploy_0_none", "rdeploy_0_aitken"]
LABELS = {"sh": "SH", "physical_mrss": "metric (phys.)", "tuned_metric": "tuned pair",
          "rdeploy_0_none": "$R_D$,\nunrelaxed", "rdeploy_0_aitken": "$R_D$,\nAitken"}
CASES = {"cavity": dict(name="smooth_cavity_v0_n8", geometry="smooth_cavity", length=1, nx=192, ny=192,
                        stem="supp_safeguard_cavity"),
         "outlet": dict(name="split_outlet_v1_n16", geometry="split_outlet", length=3, nx=360, ny=192,
                        stem="supp_safeguard_outlet")}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inside(geometry, x, y):
    """Fluid predicate (copy of the study's vendor/geometry.inside)."""
    if geometry == "smooth_cavity":
        return np.ones(np.broadcast(x, y).shape, dtype=bool)
    if geometry == "split_outlet":
        return ~((x > 1) & (y > .375) & (y < .625))
    raise ValueError(geometry)


# ==================================================================================
# Extraction
# ==================================================================================
def load_row(R, row, scratch):
    with tarfile.open(RUN / row["archive_bundle"], "r:") as bundle:
        payload = bundle.extractfile(bundle.getmember(row["bundle_member"])).read()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as inner:
        raw = inner.extractfile("field.e").read()
    assert hashlib.sha256(raw).hexdigest() == row["field_sha256"], row["directory"]
    p = scratch / f"{row['field_sha256'][:16]}.e"
    p.write_bytes(raw)
    m = R.load(p)
    xs, ys = np.unique(m["lo"][:, 0]), np.unique(m["lo"][:, 1])
    table = np.full((len(ys), len(xs)), -1, int)
    table[np.searchsorted(ys, m["lo"][:, 1]), np.searchsorted(xs, m["lo"][:, 0])] = np.arange(len(m["lo"]))
    m.update(xs=xs, ys=ys, table=table)
    return m


def sample(R, m, pts):
    """FE values and divergence at points (copy of the study's physical.sample)."""
    ix = np.clip(np.searchsorted(m["xs"], pts[:, 0], side="right") - 1, 0, len(m["xs"]) - 1)
    iy = np.clip(np.searchsorted(m["ys"], pts[:, 1], side="right") - 1, 0, len(m["ys"]) - 1)
    idx = m["table"][iy, ix]
    assert np.all(idx >= 0)
    a = (pts[:, 0] - m["lo"][idx, 0]) / m["size"][idx, 0]
    b = (pts[:, 1] - m["lo"][idx, 1]) / m["size"][idx, 1]
    assert min(a.min(), b.min()) >= -1e-10 and max(a.max(), b.max()) <= 1 + 1e-10
    px, _ = R.basis(m["p"], a)
    py, _ = R.basis(m["p"], b)
    return np.einsum("ni,nj,njik->nk", px, py, m["values"][idx])


def difference(R, a, b, geom, n, length, q=6):
    """Common-mesh Gauss integration of a - b on the cells of the n-reference (copy of physical.difference)."""
    ix, iy = np.meshgrid(np.arange(length * n), np.arange(n))
    lo = np.column_stack([ix.ravel(), iy.ravel()]) / n
    lo = lo[inside(geom, lo[:, 0] + .5 / n, lo[:, 1] + .5 / n)]
    volume = len(lo) / n ** 2
    z, w = np.polynomial.legendre.leggauss(q)
    z = (z + 1) / 2
    w = w / 2
    sums = np.zeros(2)
    psum = 0.
    pdata = []
    for x, wx in zip(z, w):
        for y, wy in zip(z, w):
            pts = lo + np.array([x, y]) / n
            v = sample(R, a, pts) - sample(R, b, pts)
            wt = wx * wy / n ** 2
            sums[0] += wt * np.sum(v[:, :2] ** 2)
            sums[1] += wt * np.sum(v[:, 2] ** 2)
            psum += wt * v[:, 2].sum()
            pdata.append((wt, v[:, 2]))
    mean = psum / volume
    p2 = sum(wt * np.sum((p - mean) ** 2) for wt, p in pdata)
    return dict(velocity_L2=float(np.sqrt(sums[0])), p_raw_L2=float(np.sqrt(sums[1])), p_L2=float(np.sqrt(p2)))


def mean_pressure(R, m):
    """Integral mean of the FE pressure (3-point Gauss, as in the former figure)."""
    z, w = np.polynomial.legendre.leggauss(3)
    z = (z + 1) / 2
    w = w / 2
    area = np.prod(m["size"], axis=1)
    s = 0.
    for a, wa in zip(z, w):
        for b, wb in zip(z, w):
            s += wa * wb * np.dot(area, R.value_gradient(m, a, b)[0][:, 2])
    return s / area.sum()


def extract(log, archive=None):
    global RUN
    import elev_archive as ea
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    RUN = src["study"]
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(RUN / "vendor"))
    import rect_fe as R  # archived reader (read-only)
    rows = json.loads((RUN / "confirmation_results.json").read_text())
    refs = json.loads((RUN / "reference_results.json").read_text()) + json.loads((RUN / "reference384_results.json").read_text())
    analysis = json.loads((RUN / "physical_analysis.json").read_text())
    DATA.mkdir(parents=True, exist_ok=True)
    sources = {}
    for p, lab in ((RUN / "confirmation_results.json", "field records"), (RUN / "reference384_results.json", "reference records"),
                   (RUN / "physical_analysis.json", "archived error norms"), (RUN / "figures.py", "former figure generator")):
        sources[str(p.relative_to(src.root))] = dict(label=lab, sha256=sha256_file(p))
    with tempfile.TemporaryDirectory(prefix="safeguard_fields_") as tmp:
        scratch = Path(tmp)
        for key, spec in CASES.items():
            group = next(g for g in analysis["groups"] if g["case"]["name"] == spec["name"])
            c = group["case"]
            ref = max([r for r in refs if r["case"]["geometry"] == c["geometry"] and r["case"]["nu"] == c["nu"]],
                      key=lambda r: r["case"]["n"])
            assert ref["case"]["n"] == group["reference_n"] == 384
            bm = load_row(R, ref, scratch)
            L, nx, ny = spec["length"], spec["nx"], spec["ny"]
            x = (np.arange(nx) + .5) * L / nx
            y = (np.arange(ny) + .5) / ny
            xx, yy = np.meshgrid(x, y)
            mask = inside(c["geometry"], xx, yy)
            pts = np.column_stack([xx[mask], yy[mask]])
            bf = sample(R, bm, pts)
            pref = mean_pressure(R, bm)
            payload = dict(x_edges=np.linspace(0, L, nx + 1), y_edges=np.linspace(0, 1, ny + 1), mask=mask)
            meta = dict(case=c, reference=dict(n=384, field_sha256=ref["field_sha256"]), arms={},
                        reference_qualified=group["qualified"], reference_fractions=group.get("reference_fractions"))
            for arm in ARMS:
                row = next(r for r in rows if r["case"]["name"] == c["name"] and r["arm"] == arm)
                m = load_row(R, row, scratch)
                comp = next(e for e in group["comparisons"] if e["arm"] == arm)
                err = difference(R, m, bm, c["geometry"], 384, L)
                for k in ("velocity_L2", "p_raw_L2", "p_L2"):
                    rel = abs(err[k] - comp["errors"][k]) / comp["errors"][k]
                    log.append(f"[extract {key}] {arm:18s} {k:12s} recomputed {err[k]:.15e} archived {comp['errors'][k]:.15e} rel {rel:.1e}")
                    assert rel <= 1e-9, (arm, k, rel)
                f = sample(R, m, pts)
                pm = mean_pressure(R, m)
                fields = dict(speed=np.linalg.norm(f[:, :2], axis=1),
                              e_u=np.linalg.norm(f[:, :2] - bf[:, :2], axis=1),
                              e_p=(f[:, 2] - pm) - (bf[:, 2] - pref))
                for q, v in fields.items():
                    a = np.full(xx.shape, np.nan, np.float32)
                    a[mask] = v
                    payload[f"{arm}__{q}"] = a
                meta["arms"][arm] = dict(errors=comp["errors"], ratios_sh=comp["ratios"]["sh"],
                                         divergence_ratio_sh=comp.get("divergence_ratio_sh"),
                                         field_sha256=row["field_sha256"],
                                         extrema={q: [float(v.min()), float(v.max())] for q, v in fields.items()})
                log.append(f"[extract {key}] {arm:18s} ratios to SH: u {comp['ratios']['sh']['velocity_L2']:.4f} "
                           f"p_g {comp['ratios']['sh']['p_L2']:.4f} p_raw {comp['ratios']['sh']['p_raw_L2']:.4f} "
                           f"D {comp.get('divergence_ratio_sh')}")
            np.savez_compressed(DATA / f"{key}.npz", **payload)
            (DATA / f"{key}.json").write_text(json.dumps(meta, indent=1) + "\n")
    (DATA / "SOURCES.json").write_text(json.dumps(sources, indent=1) + "\n")


# ==================================================================================
# Rendering
# ==================================================================================
def fmt(v):
    if 1e-3 <= abs(v) < 1e3:
        return f"{v:#.3g}".rstrip(".")
    m, e = f"{v:.2e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def render(log, only=None):
    import figstyle as fs
    fs.use()
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    from plot_elev_supp_atlas import finish, nice_ticks

    DIV = LinearSegmentedColormap.from_list(
        "blue_orange", ["#053061", "#2166AC", "#6BAED6", "#C6DBEF", "#F7F7F7",
                        "#FDD0A2", "#FD8D3C", "#D94801", "#7F2704"], N=511)
    cm = {"speed": matplotlib.colormaps["viridis"].copy(), "e_u": matplotlib.colormaps["cividis"].copy(), "e_p": DIV.copy()}
    for c in cm.values():
        c.set_bad("white")
    qlab = {"speed": r"speed $|\boldsymbol{u}_h|$", "e_u": r"$|\boldsymbol{u}_h-\boldsymbol{u}_{\mathrm{ref}}|$",
            "e_p": r"$\tilde p_h-\tilde p_{\mathrm{ref}}$"}
    W = fs.size(1.0, 1.0, supplement=True)[0]
    for key, spec in CASES.items():
        if only and key not in only:
            continue
        d = dict(np.load(DATA / f"{key}.npz"))
        meta = json.loads((DATA / f"{key}.json").read_text())
        mask = d["mask"]
        xe, ye = d["x_edges"], d["y_edges"]
        L = spec["length"]
        norms = {}
        for q in ("speed", "e_u", "e_p"):
            vals = [d[f"{a}__{q}"][mask] for a in ARMS]
            if q == "e_p":
                m = max(float(np.max(np.abs(v))) for v in vals)
                norms[q] = Normalize(-m, m)
            else:
                norms[q] = Normalize(0.0, max(float(v.max()) for v in vals))
            log.append(f"[{key}] {q}: colour scale [{norms[q].vmin:.6e}, {norms[q].vmax:.6e}]")
            for a, v in zip(ARMS, vals):
                log.append(f"[{key}]   {q:6s} {a:18s} min {float(v.min()):+.6e} max {float(v.max()):+.6e}")

        def style(ax, show_x, show_y):
            ax.set_xlim(0, L)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.set_xticks(list(range(L + 1)))
            ax.set_yticks([0, 1])
            ax.tick_params(labelsize=7, length=2, pad=1.5)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.5)
            if not show_x:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("$x$", fontsize=7.5, labelpad=0)
                tl = ax.get_xticklabels()
                tl[0].set_horizontalalignment("left")
                tl[-1].set_horizontalalignment("right")
            if not show_y:
                ax.set_yticklabels([])
            else:
                tl = ax.get_yticklabels()
                tl[0].set_verticalalignment("bottom")
                tl[-1].set_verticalalignment("top")
            if spec["geometry"] == "split_outlet":
                ax.add_patch(Rectangle((1, .375), 2, .25, facecolor="white", edgecolor="black", lw=0.5, zorder=3))

        def draw(ax, a, q):
            return ax.pcolormesh(xe, ye, d[f"{a}__{q}"], cmap=cm[q], norm=norms[q], shading="flat", rasterized=True)

        def cbar(fig, im, cax, q, horizontal=False):
            t = nice_ticks(norms[q].vmin, norms[q].vmax, 4 if q == "e_p" else 3)
            cb = fig.colorbar(im, cax=cax, orientation="horizontal" if horizontal else "vertical")
            cb.set_ticks(t)
            cb.set_ticklabels([f"{v:g}" for v in t])
            cb.ax.tick_params(labelsize=7, length=2, pad=1.5, width=0.5)
            cb.outline.set_linewidth(0.5)

        if key == "cavity":       # rows = quantities, columns = methods
            left, right, gap = 0.50, 0.50, 0.06
            pw = (W - left - right - 4 * gap) / 5
            top, rowgap, normgap, bottom = 0.40, 0.10, 0.20, 0.30
            qs = ["speed", "e_u", "e_p"]
            H = top + 3 * pw + rowgap + 2 * normgap + bottom
            fig = plt.figure(figsize=(W, H))
            y = H - top
            for r, q in enumerate(qs):
                y -= pw
                for c, a in enumerate(ARMS):
                    ax = fig.add_axes([(left + c * (pw + gap)) / W, y / H, pw / W, pw / H])
                    im = draw(ax, a, q)
                    style(ax, r == 2, c == 0)
                    if c == 0:
                        ax.set_ylabel("$y$", fontsize=7.5, labelpad=0)
                        fig.text((left - 0.30) / W, (y + pw / 2) / H, qlab[q], rotation=90, ha="center", va="center", fontsize=8)
                    if r == 0:
                        ax.set_title(LABELS[a], fontsize=8, pad=3, linespacing=0.95)
                    if q in ("e_u", "e_p"):
                        nk, sym = ("velocity_L2", "e_u") if q == "e_u" else ("p_L2", "e_p")
                        val = meta["arms"][a]["errors"][nk]
                        ax.text(0.5, -0.09 if r < 2 else -0.30, rf"${sym}={fmt(val)}$", transform=ax.transAxes,
                                ha="center", va="top", fontsize=7.5)
                        log.append(f"[{key}] printed {sym} {a:18s} {val:.15e} -> {fmt(val)}")
                cax = fig.add_axes([(W - right + 0.06) / W, y / H, 0.07 / W, pw / H])
                cbar(fig, im, cax, q)
                y -= rowgap if q == "speed" else normgap
        else:                     # rows = methods, columns = quantities
            labw, gap, right = 0.98, 0.12, 0.02
            pw = (W - labw - 2 * gap - right) / 3
            ph = pw / 3
            top, rowgap, xlab, cbgap, cbh, bottom = 0.22, 0.07, 0.26, 0.06, 0.07, 0.22
            H = top + 5 * ph + 4 * rowgap + xlab + cbgap + cbh + bottom
            fig = plt.figure(figsize=(W, H))
            for r, a in enumerate(ARMS):
                y = H - top - (r + 1) * ph - r * rowgap
                for c, q in enumerate(("speed", "e_u", "e_p")):
                    ax = fig.add_axes([(labw + c * (pw + gap)) / W, y / H, pw / W, ph / H])
                    im = draw(ax, a, q)
                    style(ax, r == 4, c == 0)
                    if r == 0:
                        ax.set_title(qlab[q], fontsize=8, pad=3)
                    if r == 4:
                        yb = H - top - 5 * ph - 4 * rowgap - xlab - cbgap - cbh
                        cax = fig.add_axes([(labw + c * (pw + gap) + 0.1 * pw) / W, yb / H, 0.8 * pw / W, cbh / H])
                        cbar(fig, im, cax, q, horizontal=True)
                e = meta["arms"][a]["errors"]
                txt = LABELS[a].replace("\n", " ") if a in ("sh", "physical_mrss", "tuned_metric") else LABELS[a]
                txt += "\n" + rf"$e_u={fmt(e['velocity_L2'])}$" + "\n" + rf"$e_p={fmt(e['p_L2'])}$"
                log.append(f"[{key}] printed {a:18s} e_u {e['velocity_L2']:.15e} -> {fmt(e['velocity_L2'])}; "
                           f"e_p {e['p_L2']:.15e} -> {fmt(e['p_L2'])}")
                fig.text(0.02 / W, (y + ph / 2) / H, txt, ha="left", va="center", fontsize=7.5, linespacing=1.1)
        finish(fig, spec["stem"], log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true",
                    help="rebuild the stored data from the authors' archive")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--log", default=str(LOGDIR / "values_safeguard_fields.txt"))
    import elev_archive as ea
    ea.add_option(ap)
    args = ap.parse_args()
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log = []
    if args.extract:
        extract(log, args.archive)
        Path(args.log.replace(".txt", "_extract.txt")).write_text("\n".join(log) + "\n")
        log = []
    render(log, args.only)
    Path(args.log).write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
