#!/usr/bin/env python3
"""Field atlas of the matched production-solver study (supplement, field atlas section).

Four cases, one figure each, drawn by one function (``atlas_figure``):

* supp_atlas_mms.pdf          sinusoidal manufactured solution, 20 x 20 cells, warm start
* supp_atlas_linke.pdf        pressure-gradient problem (exact velocity zero), 20 x 20, warm start
* supp_atlas_contraction.pdf  contraction, first case, 24 x 8 cells, cold start
* supp_atlas_obstacle.pdf     offset obstacle, first case, 24 x 8 cells, cold start

Each figure merges the former pair "<case>_fields.pdf" / "<case>_errors.pdf".
Methods: SH, same-target constant (corpus A), descriptor ridge (corpus A), R_D and
R_S (corpus A).

Analytical cases: rows speed |u_h|, mean-aligned pressure p_h - pbar, velocity error
|u_h - u| and signed mean-free pressure error; columns are the five methods.
Physical cases: the computed Q2/Q1 reference (n = 384) is drawn once (speed and raw
pressure), then one row per method with |u_h - u_ref| and the signed raw-pressure
discrepancy p_h - p_ref; a method without an accepted solve keeps an empty row.

Two modes
---------
``--extract``  (authors' archive -> stored data; needs netCDF4 and ``--archive DIR`` or the
               environment variable ELEV_ARCHIVE) reads the archived native
               Exodus fields, evaluates the finite-element fields on pixel grids,
               checks every integrated norm against the archived atlas receipts and the
               physical display arrays against the independent replay arrays, and writes
               the plotted arrays to verification/supp_figure_data/atlas/.
default        renders the figures from verification/supp_figure_data/atlas/ only and
               writes the value log (verification/supp_figure_data/atlas/logs/).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
DATA = ROOT / "verification" / "supp_figure_data" / "atlas"
FIGOUT = ROOT / "figures" / "elev_20261213"
LOGDIR = DATA / "logs"
RASTER_DPI = 300

# ----------------------------------------------------------------------------------
# Authors' archive (read only; used by --extract only).  Paths relative to the archive
# directory; the independent replay arrays (check only) are listed in archive_sources.json
# next to the stored data.
# ----------------------------------------------------------------------------------
ARCHIVE_SOURCES = {
    "audit": "runs/2026-10-10_mltau_research_audit",            # native evaluations and atlas receipts
    "study": "runs/2026-09-15_mltau_adaptivity_reliability",    # study records, run archives, reader
    "replay_physical": None,                                    # independent replay arrays (check only)
}
AUDIT = SOURCE = EVAL_ANALYTIC = EVAL_PHYSICAL = ATLAS_A = ATLAS_P = REPLAY_P = None


def bind_archive(archive=None):
    """Resolve the archive paths used by the extraction."""
    global AUDIT, SOURCE, EVAL_ANALYTIC, EVAL_PHYSICAL, ATLAS_A, ATLAS_P, REPLAY_P
    import elev_archive as ea
    src = ea.Sources(ARCHIVE_SOURCES, DATA, archive)
    AUDIT, SOURCE, REPLAY_P = src["audit"], src["study"], src["replay_physical"]
    EVAL_ANALYTIC = AUDIT / "native_pilot_download"                 # native evaluation (analytical atlas)
    EVAL_PHYSICAL = AUDIT / "job_5325618_unpacked" / "matched" / "native"  # native evaluation (physical atlas)
    ATLAS_A = AUDIT / "code_data" / "matched_pilot_atlas_v4"         # analytical atlas receipts
    ATLAS_P = AUDIT / "job_5325618_physical_atlas_v3"                 # physical atlas receipts
    return src

ARMS = ("sh", "analytic_constant_0", "ridge_affine_0", "historical::rdeploy_0", "historical::rsecant_0")
LABELS = {"sh": "SH", "analytic_constant_0": "same-target\nconstant",
          "ridge_affine_0": "descriptor\nridge", "historical::rdeploy_0": r"$R_D$",
          "historical::rsecant_0": r"$R_S$"}
LABELS_ONE_LINE = {k: v.replace("\n", " ") for k, v in LABELS.items()}
CASES = {
    "mms": dict(name="confirmation_mms_00_warm", kind="analytic", stem="supp_atlas_mms"),
    "linke": dict(name="confirmation_linke_00_warm", kind="analytic", stem="supp_atlas_linke"),
    "contraction": dict(name="physical_contraction_0_cold", kind="physical", geometry="contraction",
                        stem="supp_atlas_contraction"),
    "obstacle": dict(name="physical_offset_obstacle_0_cold", kind="physical",
                     geometry="offset_obstacle", stem="supp_atlas_obstacle"),
}
PIX_A = 240      # samples per axis, analytical cases (as in the archived atlas)
PIX_P_CHECK = 256  # samples per unit, physical replay arrays (check only)
PIX_P = 128      # samples per unit, physical display arrays (stored)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ==================================================================================
# Extraction
# ==================================================================================
def _reader():
    """Archived rectangular Q1/Q2 reader and exact solutions (vendor of the study)."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SOURCE / "vendor"))
    import rect_fe  # noqa: E402  (archived, read-only)
    return rect_fe


def exact(case, x, y, t):
    """Exact solutions of the analytical families (copy of the study's vendor/common.exact)."""
    fam = case["family"]
    z = np.zeros_like(x)
    p = np.sin(np.pi * x) * np.sin(np.pi * y)
    if fam == "linke":
        return np.stack([z, z, p], -1)
    if fam == "mms":
        return np.stack([np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y),
                         -np.sin(2 * np.pi * x) * np.sin(np.pi * y) ** 2, p], -1)
    raise ValueError(fam)


def inside(geometry, x, y):
    """Fluid predicate of the two physical geometries (copy of vendor/geometry.inside)."""
    if geometry == "contraction":
        return ~((x > 1) & (x < 1.5) & ((y < .25) | (y > .75)))
    if geometry == "offset_obstacle":
        return ~((x > 1) & (x < 1.25) & (y > .125) & (y < .375))
    raise ValueError(geometry)


def field_file(row, scratch: Path, eval_root: Path | None) -> Path:
    """Copy (and hash-check) field.e of a native or archived record into scratch."""
    expected = row.get("field_sha256") or row["files"]["field.e"]
    target = scratch / f"field_{expected[:16]}.e"
    if target.exists():
        return target
    if not row.get("archive_bundle") and not row.get("archive"):
        src = eval_root / row["directory"] / "field.e"
        shutil.copyfile(src, target)
    else:
        if row.get("archive_bundle"):
            with tarfile.open(SOURCE / row["archive_bundle"], "r:") as bundle:
                member = bundle.getmember(row["bundle_member"])
                payload = bundle.extractfile(member).read()
        else:
            payload = (SOURCE / row["archive"]).read_bytes()
        if "archive_sha256" in row:
            assert hashlib.sha256(payload).hexdigest() == row["archive_sha256"], "archive hash"
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as inner:
            raw = inner.extractfile("field.e").read()
        target.write_bytes(raw)
    got = sha256_file(target)
    assert got == expected, ("field hash differs", row.get("directory"), got, expected)
    return target


def lookup(mesh):
    xs, ys = np.unique(mesh["lo"][:, 0]), np.unique(mesh["lo"][:, 1])
    table = np.full((len(ys), len(xs)), -1, int)
    table[np.searchsorted(ys, mesh["lo"][:, 1]), np.searchsorted(xs, mesh["lo"][:, 0])] = np.arange(len(mesh["lo"]))
    mesh.update(xs=xs, ys=ys, table=table)
    return mesh


def sample_masked(R, mesh, xx, yy):
    """FE values at the pixel centres that lie in an element; NaN elsewhere."""
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    ix = np.clip(np.searchsorted(mesh["xs"], pts[:, 0], side="right") - 1, 0, len(mesh["xs"]) - 1)
    iy = np.clip(np.searchsorted(mesh["ys"], pts[:, 1], side="right") - 1, 0, len(mesh["ys"]) - 1)
    idx = mesh["table"][iy, ix]
    valid = idx >= 0
    out = np.full((len(pts), 3), np.nan)
    i = idx[valid]
    a = (pts[valid, 0] - mesh["lo"][i, 0]) / mesh["size"][i, 0]
    b = (pts[valid, 1] - mesh["lo"][i, 1]) / mesh["size"][i, 1]
    assert min(a.min(), b.min()) >= -1e-10 and max(a.max(), b.max()) <= 1 + 1e-10
    px, _ = R.basis(mesh["p"], a)
    py, _ = R.basis(mesh["p"], b)
    out[valid] = np.einsum("ni,nj,njik->nk", px, py, mesh["values"][i])
    return out.reshape(xx.shape + (3,)), valid.reshape(xx.shape)


def extract_analytic(key, R, scratch, log):
    spec = CASES[key]
    request = json.loads((ATLAS_A / "field_request.json").read_text())
    completed = json.loads((ATLAS_A / "atlas_completed.json").read_text())
    out = next(o for o in completed["outputs"] if o["case"]["name"] == spec["name"])
    case = out["case"]
    rows = {r["arm"]: r for r in request["actual_field_records"] if r["case"] == spec["name"]}
    fields = {f["arm"]: f for f in out["fields"]}
    n = PIX_A
    edges = np.linspace(0.0, 1.0, n + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    xx, yy = np.meshgrid(centres, centres)
    payload = dict(x_edges=edges, y_edges=edges)
    meta = dict(case=case, pixels_per_axis=n, arms={}, family_scales_receipt=out["shared_family_scales"])
    for arm in ARMS:
        row = rows[arm]
        assert row["admitted"] and fields[arm]["admitted"]
        eval_root = EVAL_ANALYTIC if not row["historical"] else None
        mesh = R.load(field_file(row, scratch, eval_root))
        norms = R.integrate(mesh, lambda x, y: exact(case, x, y, mesh["time"]), 20)
        for k in ("velocity_L2", "p_L2", "div_L2", "p_gauge"):
            ref = fields[arm]["norms"][k]
            rel = abs(norms[k] - ref) / abs(ref)
            log.append(f"[extract {key}] {arm:24s} {k:12s} recomputed {norms[k]:.15e} receipt {ref:.15e} rel {rel:.1e}")
            assert rel <= 1e-10, (arm, k, rel)
        comp = R.sample(mesh, xx, yy)
        ex = exact(case, xx, yy, mesh["time"])
        aligned = comp[..., 2] - norms["p_gauge"]
        speed = np.linalg.norm(comp[..., :2], axis=-1)
        e_u = np.linalg.norm(comp[..., :2] - ex[..., :2], axis=-1)
        e_p = aligned - ex[..., 2]
        nodal = mesh["values"].reshape(-1, 3)
        ext = dict(speed=[0.0, max(float(speed.max()), float(np.linalg.norm(nodal[:, :2], axis=1).max()))],
                   pressure=[min(float(aligned.min()), float(nodal[:, 2].min() - norms["p_gauge"])),
                             max(float(aligned.max()), float(nodal[:, 2].max() - norms["p_gauge"]))],
                   e_u=[float(e_u.min()), float(e_u.max())], abs_e_p=[float(np.abs(e_p).min()), float(np.abs(e_p).max())],
                   e_p=[float(e_p.min()), float(e_p.max())])
        a = arm.replace("historical::", "")
        payload[f"{a}__speed"] = speed.astype(np.float32)
        payload[f"{a}__pressure"] = aligned.astype(np.float32)
        payload[f"{a}__e_u"] = e_u.astype(np.float32)
        payload[f"{a}__e_p"] = e_p.astype(np.float32)
        meta["arms"][a] = dict(arm=arm, admitted=True, norms=norms, extrema=ext,
                               field_sha256=fields[arm]["field_sha256"], time=mesh["time"])
    # colour-scale consistency with the archived (warm + cold) family scales
    sc = out["shared_family_scales"]
    mx = lambda q, i: max(meta["arms"][a][ "extrema"][q][i] for a in meta["arms"])  # noqa: E731
    mn = lambda q, i: min(meta["arms"][a][ "extrema"][q][i] for a in meta["arms"])  # noqa: E731
    pairs = [("speed max", mx("speed", 1), sc[0][1]), ("pressure min", mn("pressure", 0), sc[1][0]),
             ("pressure max", mx("pressure", 1), sc[1][1]), ("|e_u| min", mn("e_u", 0), sc[2][0]),
             ("|e_u| max", mx("e_u", 1), sc[2][1]), ("|e_p| min", mn("abs_e_p", 0), sc[3][0]),
             ("|e_p| max", mx("abs_e_p", 1), sc[3][1])]
    for name, mine, theirs in pairs:
        rel = abs(mine - theirs) / max(abs(theirs), 1e-300)
        log.append(f"[extract {key}] scale {name:13s} this case {mine:.12e} archived warm+cold {theirs:.12e} rel {rel:.2e}")
        meta.setdefault("scale_check", []).append(dict(quantity=name, this_case=mine, archived=theirs, rel=rel))
    return payload, meta


def extract_physical(key, R, scratch, log):
    spec = CASES[key]
    geom = spec["geometry"]
    completed = json.loads((ATLAS_P / "atlas_completed.json").read_text())
    out = next(o for o in completed["outputs"] if o["case"]["name"] == spec["name"])
    case = out["case"]
    receipt = {f["arm"]: f for f in out["fields"]}
    refs = (json.loads((SOURCE / "reference_results.json").read_text())
            + json.loads((SOURCE / "reference384_results.json").read_text()))
    ref_row = [r for r in refs if r["case"]["geometry"] == geom and r["case"]["nu"] == case["nu"]
               and r["case"]["n"] == 384]
    assert len(ref_row) == 1 and ref_row[0]["field_sha256"] == receipt["reference"]["raw_field_sha256"]
    new = {(r["case"]["name"], r["arm"]): r for r in json.loads((EVAL_PHYSICAL / "evaluation_results.json").read_text())}
    old = {(r["case"]["name"], r["arm"]): r for r in json.loads((SOURCE / "confirmation_results.json").read_text())}
    replay = np.load(REPLAY_P)
    rmeta = json.loads(str(replay["metadata_json"]))["cases"][geom]
    assert rmeta["name"] == spec["name"]

    meshes = {"reference": lookup(R.load(field_file(ref_row[0], scratch, None)))}
    assert meshes["reference"]["p"] == 2
    meta = dict(case=case, reference=dict(n=384, order=2, mesh=[1152, 384],
                                          field_sha256=ref_row[0]["field_sha256"]),
                pixels_per_unit=PIX_P, arms={}, geometry_scales_receipt=out["shared_geometry_scales"])
    for arm in ARMS:
        hist = arm.startswith("historical::")
        a = arm.replace("historical::", "")
        r = receipt[arm]
        if not r["admitted"]:
            fail = next(f for f in completed["failures"] if f["case"] == spec["name"] and f["arm"] == arm)
            meta["arms"][a] = dict(arm=arm, admitted=False, failure=fail.get("failure"))
            log.append(f"[extract {key}] {arm}: not admitted ({json.dumps(fail.get('failure'))[:160]})")
            continue
        row = old[(case["source_case_name"], a)] if hist else new[(spec["name"], arm)]
        assert row["field_sha256"] == r["raw_field_sha256"]
        mesh = lookup(R.load(field_file(row, scratch, None if hist else EVAL_PHYSICAL)))
        meshes[a] = mesh
        meta["arms"][a] = dict(arm=arm, admitted=True, norms=r["norms"], field_sha256=r["raw_field_sha256"])

    payload = {}
    for pix, store in ((PIX_P_CHECK, False), (PIX_P, True)):
        xe, ye = np.linspace(0, 3, 3 * pix + 1), np.linspace(0, 1, pix + 1)
        xx, yy = np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2)
        expect = inside(geom, xx, yy)
        ref, mask = sample_masked(R, meshes["reference"], xx, yy)
        assert np.array_equal(mask, expect)
        arrays = {"reference__speed": np.linalg.norm(ref[..., :2], axis=-1), "reference__pressure": ref[..., 2]}
        for a, mesh in meshes.items():
            if a == "reference":
                continue
            val, m2 = sample_masked(R, mesh, xx, yy)
            assert np.array_equal(m2, expect)
            arrays[f"{a}__e_u"] = np.linalg.norm(val[..., :2] - ref[..., :2], axis=-1)
            arrays[f"{a}__e_p"] = val[..., 2] - ref[..., 2]
            if store:
                meta["arms"][a]["display_extrema"] = dict(
                    e_u=[float(np.nanmin(arrays[f"{a}__e_u"])), float(np.nanmax(arrays[f"{a}__e_u"]))],
                    e_p=[float(np.nanmin(arrays[f"{a}__e_p"])), float(np.nanmax(arrays[f"{a}__e_p"]))])
                # midpoint-rule L2 over the fluid pixels (cross-check of the archived exact norms)
                area = 1.0 / pix ** 2
                meta["arms"][a]["pixel_L2"] = dict(
                    velocity=float(np.sqrt(np.nansum(arrays[f"{a}__e_u"] ** 2) * area)),
                    p_raw=float(np.sqrt(np.nansum(arrays[f"{a}__e_p"] ** 2) * area)))
        if not store:
            # check against the independently replayed arrays (256 per unit)
            assert np.array_equal(replay[f"{geom}__mask"], expect)
            pairs = [("reference__speed", f"{geom}__reference__speed"),
                     ("reference__pressure", f"{geom}__reference__pressure")]
            for a in meshes:
                if a != "reference":
                    pairs += [(f"{a}__e_u", f"{geom}__{a}__velocity_error_magnitude"),
                              (f"{a}__e_p", f"{geom}__{a}__pressure_error_signed")]
            for mine, theirs in pairs:
                A, B = arrays[mine][expect], replay[theirs][expect]
                d = float(np.max(np.abs(A - B)))
                log.append(f"[extract {key}] replay check {mine:28s} max|diff| {d:.3e} (max|value| {np.max(np.abs(B)):.4e})")
                assert d <= 1e-12 * max(1.0, float(np.max(np.abs(B)))), (mine, d)
                meta.setdefault("replay_check", []).append(dict(array=mine, max_abs_diff=d))
        else:
            payload["x_edges"], payload["y_edges"] = xe, ye
            payload["mask"] = expect
            for k, v in arrays.items():
                payload[k] = v.astype(np.float32)
            meta["reference"]["display_extrema"] = dict(
                speed=[float(np.nanmin(arrays["reference__speed"][expect])), float(np.nanmax(arrays["reference__speed"][expect]))],
                pressure=[float(np.nanmin(arrays["reference__pressure"][expect])), float(np.nanmax(arrays["reference__pressure"][expect]))])
    for a, info in meta["arms"].items():
        if info["admitted"]:
            log.append(f"[extract {key}] {a:20s} archived e_u {info['norms']['velocity_L2']:.10f} pixel {info['pixel_L2']['velocity']:.10f}; "
                       f"archived p_raw {info['norms']['p_raw_L2']:.10f} pixel {info['pixel_L2']['p_raw']:.10f}")
    return payload, meta


def extract(log, archive=None):
    src = bind_archive(archive)
    R = _reader()
    DATA.mkdir(parents=True, exist_ok=True)
    sources = {}
    with tempfile.TemporaryDirectory(prefix="atlas_fields_") as tmp:
        scratch = Path(tmp)
        for key, spec in CASES.items():
            fn = extract_analytic if spec["kind"] == "analytic" else extract_physical
            payload, meta = fn(key, R, scratch, log)
            np.savez_compressed(DATA / f"{key}.npz", **payload)
            (DATA / f"{key}.json").write_text(json.dumps(meta, indent=1, default=float) + "\n")
    for path, label in ((ATLAS_A / "atlas_completed.json", "analytical atlas receipt"),
                        (ATLAS_A / "field_request.json", "analytical atlas field records"),
                        (ATLAS_P / "atlas_completed.json", "physical atlas receipt"),
                        (EVAL_PHYSICAL / "evaluation_results.json", "physical native evaluation records"),
                        (SOURCE / "confirmation_results.json", "historical R_D/R_S records"),
                        (SOURCE / "reference384_results.json", "n = 384 reference records"),
                        (REPLAY_P, "independent replay arrays (check only)")):
        name = (str(path.relative_to(src.root)) if path.is_relative_to(src.root)
                else path.name)                                     # path inside the authors' archive
        sources[name] = dict(label=label, sha256=sha256_file(path))
    (DATA / "SOURCES.json").write_text(json.dumps(sources, indent=1) + "\n")


# ==================================================================================
# Rendering
# ==================================================================================
def _style():
    import figstyle as fs
    fs.use()
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap
    div = LinearSegmentedColormap.from_list(
        "blue_orange", ["#053061", "#2166AC", "#6BAED6", "#C6DBEF", "#F7F7F7",
                        "#FDD0A2", "#FD8D3C", "#D94801", "#7F2704"], N=511)
    return fs, matplotlib, div


def fmt(v):
    """Three significant digits; powers of ten written out."""
    if v == 0:
        return "0"
    if 1e-3 <= abs(v) < 1e3:
        return f"{v:#.3g}".rstrip(".")
    m, e = f"{v:.2e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def _cbar(fig, ax_img, cax, label, ticks, ticklabels=None):
    cb = fig.colorbar(ax_img, cax=cax)
    cb.set_ticks(ticks)
    if ticklabels is not None:
        cb.set_ticklabels(ticklabels)
    cb.ax.tick_params(labelsize=7, length=2, pad=1.5, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label(label, fontsize=7.5, labelpad=2)
    return cb


def nice_ticks(lo, hi, n=3):
    import matplotlib.ticker as mt
    loc = mt.MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10])
    t = [v for v in loc.tick_values(lo, hi) if lo - 1e-12 * abs(hi - lo) <= v <= hi + 1e-12 * abs(hi - lo)]
    return t


def atlas_figure(key, data, meta, log):
    """One function for all four atlas figures (layout follows the domain aspect)."""
    fs, matplotlib, DIV = _style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LogNorm
    from matplotlib.patches import Rectangle

    arms = [a.replace("historical::", "") for a in ARMS]
    lab = {a.replace("historical::", ""): v for a, v in LABELS.items()}
    lab1 = {a.replace("historical::", ""): v for a, v in LABELS_ONE_LINE.items()}
    W = fs.size(1.0, 1.0, supplement=True)[0]
    seq_field = matplotlib.colormaps["viridis"]
    seq_err = matplotlib.colormaps["cividis"]
    spec = CASES[key]

    if spec["kind"] == "analytic":
        xe, ye = data["x_edges"], data["y_edges"]
        linke = meta["case"]["family"] == "linke"
        if linke:   # exact velocity is zero: |u_h| is the velocity error, drawn once
            q = [("pressure", r"pressure $p_h-\bar p_h$", DIV),
                 ("e_u", r"$|\boldsymbol{u}_h|=|\boldsymbol{u}_h-\boldsymbol{u}|$", seq_err),
                 ("e_p", r"$p_h-\bar p_h-p$", DIV)]
        else:
            q = [("speed", r"speed $|\boldsymbol{u}_h|$", seq_field),
                 ("pressure", r"pressure $p_h-\bar p_h$", DIV),
                 ("e_u", r"$|\boldsymbol{u}_h-\boldsymbol{u}|$", seq_err),
                 ("e_p", r"$p_h-\bar p_h-p$", DIV)]
        nr = len(q)
        left, right, cbw, cbgap = 0.50, 0.66, 0.07, 0.06
        gap = 0.06
        pw = (W - left - right - 4 * gap) / 5
        top, rowgap, normgap, bottom = 0.40, 0.10, 0.20, 0.30
        H = top + nr * pw + (nr - 2) * rowgap + 2 * normgap + bottom
        fig = plt.figure(figsize=(W, H))
        ys = []
        y = H - top
        for r in range(nr):
            y -= pw
            ys.append(y)
            y -= (normgap if q[r][0] in ("e_u", "e_p") else rowgap)
        for r, (qk, qlab, cmap) in enumerate(q):
            vals = [data[f"{a}__{qk}"] for a in arms]
            if qk in ("pressure", "e_p"):
                m = max(float(np.max(np.abs(v))) for v in vals)
                if qk == "pressure":
                    lo = min(meta["arms"][a]["extrema"]["pressure"][0] for a in arms)
                    hi = max(meta["arms"][a]["extrema"]["pressure"][1] for a in arms)
                    m = max(m, abs(lo), abs(hi))
                norm = Normalize(-m, m)
            else:
                hi = max(float(np.max(v)) for v in vals)
                if qk == "speed":
                    hi = max(hi, max(meta["arms"][a]["extrema"]["speed"][1] for a in arms))
                norm = Normalize(0.0, hi)
                if linke:   # contamination spans 1.5 decades between SH and the others
                    p1 = min(float(np.percentile(v, 1)) for v in vals)
                    floor = 10 ** np.floor(np.log10(p1))
                    norm = LogNorm(floor, hi)
                    below = [float(np.mean(v < floor)) for v in vals]
                    log.append(f"[{key}] log floor {floor:g}: area fraction below the floor per method {below}")
            for c, a in enumerate(arms):
                ax = fig.add_axes([(left + c * (pw + gap)) / W, ys[r] / H, pw / W, pw / H])
                v = data[f"{a}__{qk}"]
                if isinstance(norm, LogNorm):
                    v = np.maximum(v, norm.vmin)
                im = ax.pcolormesh(xe, ye, v, cmap=cmap, norm=norm, shading="flat", rasterized=True)
                ax.set_aspect("equal")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_xticks([0, 1])
                ax.set_yticks([0, 1])
                ax.tick_params(labelsize=7, length=2, pad=1.5)
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_linewidth(0.5)
                if c > 0:
                    ax.set_yticklabels([])
                if r < nr - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel("$x$", fontsize=7.5, labelpad=0)
                    tl = ax.get_xticklabels()
                    tl[0].set_horizontalalignment("left")
                    tl[-1].set_horizontalalignment("right")
                if c == 0:
                    ax.set_ylabel("$y$", fontsize=7.5, labelpad=0)
                    fig.text((left - 0.30) / W, (ys[r] + pw / 2) / H, qlab, rotation=90, ha="center",
                             va="center", fontsize=8)
                if r == 0:
                    ax.set_title(lab[a], fontsize=8, pad=3, linespacing=0.95)
                if qk in ("e_u", "e_p"):
                    nk = "velocity_L2" if qk == "e_u" else "p_L2"
                    sym = r"e_u" if qk == "e_u" else r"e_p"
                    val = meta["arms"][a]["norms"][nk]
                    ax.text(0.5, -0.09 if r < nr - 1 else -0.30, rf"${sym}={fmt(val)}$", transform=ax.transAxes,
                            ha="center", va="top", fontsize=7.5)
                    log.append(f"[{key}] printed {sym} {a:20s} {val:.15e} -> {fmt(val)}")
            cax = fig.add_axes([(W - right + cbgap) / W, ys[r] / H, cbw / W, pw / H])
            if isinstance(norm, LogNorm):
                t = [10.0 ** k for k in range(int(np.log10(norm.vmin)), int(np.floor(np.log10(norm.vmax))) + 1)]
                tl = [rf"$10^{{{int(np.log10(v))}}}$" for v in t]
            else:
                t = nice_ticks(norm.vmin, norm.vmax)
                tl = [f"{v:g}" for v in t]
            _cbar(fig, im, cax, "", t, tl)
            log.append(f"[{key}] row {qk}: colour scale {type(norm).__name__} [{norm.vmin:.6e}, {norm.vmax:.6e}]")
            for a in arms:
                v = data[f"{a}__{qk}"]
                log.append(f"[{key}]   {qk:8s} {a:20s} min {float(np.min(v)):+.6e} max {float(np.max(v)):+.6e}")
        return fig

    # ---------------- physical cases ----------------
    xe, ye, mask = data["x_edges"], data["y_edges"], data["mask"]
    geom = spec["geometry"]
    left, labw = 0.0, 0.86
    cbw, cbpad, cbtext = 0.06, 0.05, 0.36
    colgap = 0.12
    pw = (W - labw - 2 * (cbpad + cbw + cbtext) - colgap) / 2
    ph = pw / 3.0
    top, refgap, rowgap, bottom = 0.20, 0.34, 0.08, 0.32
    rows = ["reference"] + arms
    H = top + 6 * ph + refgap + 4 * rowgap + bottom
    fig = plt.figure(figsize=(W, H))
    ys = []
    y = H - top
    for r in range(6):
        y -= ph
        ys.append(y)
        y -= refgap if r == 0 else rowgap
    xcol = [labw, labw + pw + cbpad + cbw + cbtext + colgap]

    def solid(ax):
        if geom == "contraction":
            rects = [(1.0, 0.0, 0.5, 0.25), (1.0, 0.75, 0.5, 0.25)]
        else:
            rects = [(1.0, 0.125, 0.25, 0.25)]
        for (x0, y0, w, h) in rects:
            ax.add_patch(Rectangle((x0, y0), w, h, facecolor="white", edgecolor="black", lw=0.5, zorder=3))

    ref_s = data["reference__speed"]
    ref_p = data["reference__pressure"]
    admitted = [a for a in arms if meta["arms"][a]["admitted"]]
    norms = {}
    smax = float(np.nanmax(ref_s[mask]))
    pm = float(np.nanmax(np.abs(ref_p[mask])))
    norms["ref_s"] = Normalize(0, smax)
    norms["ref_p"] = Normalize(-pm, pm)
    eu_max = max(float(np.nanmax(data[f"{a}__e_u"][mask])) for a in admitted)
    ep_max = max(float(np.nanmax(np.abs(data[f"{a}__e_p"][mask]))) for a in admitted)
    eu_floor = 1e-3
    norms["e_u"] = LogNorm(eu_floor, eu_max)
    norms["e_p"] = Normalize(-ep_max, ep_max)
    log.append(f"[{key}] reference speed scale [0, {smax:.6e}]; raw pressure scale +-{pm:.6e}")
    log.append(f"[{key}] |e_u| scale LogNorm [{eu_floor:g}, {eu_max:.6e}] (values below the floor take the lowest colour); "
               f"e_p scale +-{ep_max:.6e}")
    images = {}
    for r, who in enumerate(rows):
        for c in range(2):
            ax = fig.add_axes([xcol[c] / W, ys[r] / H, pw / W, ph / H])
            ax.set_xlim(0, 3)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.set_xticks([0, 1, 2, 3])
            ax.set_yticks([0, 1])
            ax.tick_params(labelsize=7, length=2, pad=1.5)
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.5)
            if c == 1:
                ax.set_yticklabels([])
            else:
                tl = ax.get_yticklabels()
                tl[0].set_verticalalignment("bottom")
                tl[-1].set_verticalalignment("top")
            if r < 5:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("$x$", fontsize=7.5, labelpad=0)
            if who == "reference":
                v = ref_s if c == 0 else ref_p
                nk = "ref_s" if c == 0 else "ref_p"
                cmap = seq_field if c == 0 else DIV
            elif not meta["arms"][who]["admitted"]:
                ax.add_patch(Rectangle((0, 0), 3, 1, facecolor="white", edgecolor="#9E9E9E",
                                       hatch="////", lw=0.0, zorder=1))
                ax.text(1.5, 0.5, "no accepted solve (no stationary state)", ha="center", va="center",
                        fontsize=7, bbox=dict(facecolor="white", edgecolor="none", pad=1.2), zorder=4)
                solid(ax)
                continue
            else:
                v = data[f"{who}__e_u"] if c == 0 else data[f"{who}__e_p"]
                nk = "e_u" if c == 0 else "e_p"
                cmap = seq_err if c == 0 else DIV
            vv = np.where(mask, v, np.nan)
            if nk == "e_u":
                vv = np.where(mask, np.maximum(v, eu_floor), np.nan)
            cm = cmap.copy() if hasattr(cmap, "copy") else cmap
            cm.set_bad("white")
            im = ax.pcolormesh(xe, ye, vv, cmap=cm, norm=norms[nk], shading="flat", rasterized=True)
            images[nk] = im
            solid(ax)
        # row label
        yl = ys[r] + ph / 2
        if who == "reference":
            txt = "$Q_2/Q_1$\nreference"
        else:
            txt = lab[who]
            if meta["arms"][who]["admitted"]:
                n_ = meta["arms"][who]["norms"]
                txt += "\n" + rf"$e_u={fmt(n_['velocity_L2'])}$" + "\n" + rf"$e_p={fmt(n_['p_raw_L2'])}$"
                log.append(f"[{key}] printed {who:20s} e_u {n_['velocity_L2']:.15e} -> {fmt(n_['velocity_L2'])}; "
                           f"e_p(raw) {n_['p_raw_L2']:.15e} -> {fmt(n_['p_raw_L2'])}")
        fig.text(0.02 / W, yl / H, txt, ha="left", va="center", fontsize=7.5, linespacing=1.15)
    # column headings: above the reference row and above the first method row
    heads = [(r"speed $|\boldsymbol{u}_{\mathrm{ref}}|$", r"raw pressure $p_{\mathrm{ref}}$"),
             (r"velocity discrepancy $|\boldsymbol{u}_h-\boldsymbol{u}_{\mathrm{ref}}|$",
              r"raw-pressure discrepancy $p_h-p_{\mathrm{ref}}$")]
    for c in range(2):
        fig.text((xcol[c] + pw / 2) / W, (ys[0] + ph + 0.05) / H, heads[0][c], ha="center", va="bottom", fontsize=8)
        fig.text((xcol[c] + pw / 2) / W, (ys[1] + ph + 0.05) / H, heads[1][c], ha="center", va="bottom", fontsize=8)
    # colour bars: reference row and method rows, one pair per column
    for c, (nk_ref, nk_err) in enumerate((("ref_s", "e_u"), ("ref_p", "e_p"))):
        x0 = xcol[c] + pw + cbpad
        cax = fig.add_axes([x0 / W, ys[0] / H, cbw / W, ph / H])
        t = nice_ticks(norms[nk_ref].vmin, norms[nk_ref].vmax, 2)
        _cbar(fig, images[nk_ref], cax, "", t, [f"{v:g}" for v in t])
        cax = fig.add_axes([x0 / W, ys[5] / H, cbw / W, (ys[1] + ph - ys[5]) / H])
        if nk_err == "e_u":
            t = [10.0 ** k for k in range(-3, int(np.floor(np.log10(eu_max))) + 1)]
            _cbar(fig, images[nk_err], cax, "", t, [rf"$10^{{{int(np.log10(v))}}}$" for v in t])
        else:
            t = nice_ticks(-ep_max, ep_max, 4)
            _cbar(fig, images[nk_err], cax, "", t, [f"{v:g}" for v in t])
    for a in rows:
        if a == "reference":
            for nm in ("speed", "pressure"):
                v = data[f"reference__{nm}"][mask]
                log.append(f"[{key}]   reference {nm:8s} min {float(v.min()):+.6e} max {float(v.max()):+.6e}")
        elif meta["arms"][a]["admitted"]:
            for nm in ("e_u", "e_p"):
                v = data[f"{a}__{nm}"][mask]
                log.append(f"[{key}]   {nm:8s} {a:20s} min {float(v.min()):+.6e} max {float(v.max()):+.6e} "
                           f"(full-resolution extract: {meta['arms'][a]['display_extrema'][nm]})")
    return fig


def compact_pdf(pdf: Path, log: list, jpeg_quality: int = 88, min_pixels: int = 120 * 120):
    """Subset fonts (ghostscript), JPEG-encode the field rasters, strip metadata.

    Skipped (with a note in the log) when ghostscript or pikepdf is unavailable; the figure is
    then kept as written (lossless rasters, larger file).
    """
    try:
        import pikepdf
        from pikepdf import PdfImage
    except ImportError:
        log.append(f"[{pdf.name}] compaction skipped: pikepdf not available")
        return
    if shutil.which("gs") is None:
        log.append(f"[{pdf.name}] compaction skipped: ghostscript not available")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.pdf"
        mid = Path(tmp) / "gs.pdf"
        shutil.copyfile(pdf, src)
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
                        "-dCompatibilityLevel=1.6", "-dSubsetFonts=true", "-dCompressFonts=true",
                        "-dEmbedAllFonts=true", "-dAutoFilterColorImages=false",
                        "-dColorImageFilter=/FlateEncode", "-dDownsampleColorImages=false",
                        "-dAutoFilterGrayImages=false", "-dGrayImageFilter=/FlateEncode",
                        "-dDownsampleGrayImages=false", f"-sOutputFile={mid.name}", src.name],
                       cwd=tmp, check=True)
        doc = pikepdf.open(mid)
        n = 0
        for obj in doc.objects:
            if not (isinstance(obj, pikepdf.Stream) and obj.get("/Subtype") == "/Image"):
                continue
            if int(obj.Width) * int(obj.Height) < min_pixels or "/SMask" in obj:
                continue
            im = PdfImage(obj).as_pil_image().convert("RGB")
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=jpeg_quality, subsampling=0, optimize=True)
            obj.write(buf.getvalue(), filter=pikepdf.Name.DCTDecode)
            obj.ColorSpace = pikepdf.Name.DeviceRGB
            obj.BitsPerComponent = 8
            if "/DecodeParms" in obj:
                del obj["/DecodeParms"]
            n += 1
        if "/Metadata" in doc.Root:
            del doc.Root["/Metadata"]
        for k in list(doc.docinfo.keys()):
            del doc.docinfo[k]
        doc.save(pdf, deterministic_id=True, compress_streams=True,
                 object_stream_mode=pikepdf.ObjectStreamMode.generate)
    log.append(f"[{pdf.name}] compacted: fonts subset, {n} field rasters JPEG q{jpeg_quality}, metadata removed")


def finish(fig, stem, log, compact=True, jpeg_quality=88, png_dir=None):
    """Save, compact (files above 300 kB), optionally render a 110 dpi PNG, log fonts and size."""
    import matplotlib
    import figstyle as fs
    matplotlib.rcParams["savefig.dpi"] = RASTER_DPI
    pdf = fs.save(fig, FIGOUT / f"{stem}.pdf")
    raw_kb = pdf.stat().st_size / 1024
    if compact and raw_kb > 300:
        compact_pdf(pdf, log, jpeg_quality=jpeg_quality)
    if png_dir is not None:
        Path(png_dir).mkdir(parents=True, exist_ok=True)
        subprocess.run(["pdftoppm", "-r", "110", "-png", "-singlefile", str(pdf), str(Path(png_dir) / stem)],
                       check=True)
    fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True, check=True).stdout
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    size = [l for l in info.splitlines() if l.startswith("Page size")]
    log.append(f"[{stem}] {pdf.relative_to(ROOT)} {pdf.stat().st_size / 1024:.1f} kB (before compaction {raw_kb:.1f} kB) "
               f"{size[0] if size else ''} sha256 {sha256_file(pdf)}")
    log.append(f"[{stem}] pdffonts:\n{fonts}")
    assert "Type 3" not in fonts


def render(log, only=None):
    for key, spec in CASES.items():
        if only and key not in only:
            continue
        data = dict(np.load(DATA / f"{key}.npz"))
        meta = json.loads((DATA / f"{key}.json").read_text())
        fig = atlas_figure(key, data, meta, log)
        finish(fig, spec["stem"], log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true", help="rebuild the data files from the authors' archive")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--log", default=str(LOGDIR / "values_atlas.txt"))
    import elev_archive as ea
    ea.add_option(ap)
    args = ap.parse_args()
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log = []
    if args.extract:
        extract(log, args.archive)
        Path(str(args.log).replace(".txt", "_extract.txt")).write_text("\n".join(log) + "\n")
        log = []
    render(log, args.only)
    Path(args.log).write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
