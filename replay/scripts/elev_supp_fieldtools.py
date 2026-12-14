"""Helpers shared by the field figures of the supplement (plot_elev_supp_*.py).

* Q1 fields on tensor meshes are stored as nodal grids: node coordinates
  ``xs`` (nx+1), ``ys`` (ny+1) and values ``U`` of shape (ny+1, nx+1, k); a
  node grid that does not belong to the mesh (backward-facing step) holds NaN.
  ``sample_q1`` evaluates the bilinear (Q1) interpolant, i.e. the finite-element
  field itself, at arbitrary points.
* ``mesh_to_grid`` converts the element-wise representation of the archived
  readers (``lo``, ``size``, ``values[n, j, i, k]``) to a nodal grid and checks
  that shared nodes carry identical values (used only by the extraction steps).
* Colour maps: perceptually uniform sequential maps for magnitudes (cividis,
  viridis) and a blue-orange diverging map centred at zero for signed fields.
* ``finish`` writes the PDF through figstyle (metadata stripped), optionally renders a
  PNG for inspection and returns the font list and file size for the value log.
* ``logdir``: value logs go to ``logs/`` next to the stored data of a figure.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import matplotlib
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "verification" / "supp_figure_data"
FIGOUT = ROOT / "figures" / "elev_20261213"
RASTER_DPI = 300

#: Blue-orange diverging map, white at the centre (ColorBrewer RdBu blue arm and
#: PuOr orange arm); both ends dark, so the magnitude survives grey-scale print.
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_orange",
    ["#053061", "#2166AC", "#6BAED6", "#C6DBEF", "#F7F7F7",
     "#FDD0A2", "#FD8D3C", "#D94801", "#7F2704"], N=511)
SEQUENTIAL = matplotlib.colormaps["cividis"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Q1 nodal grids
# ---------------------------------------------------------------------------
def mesh_to_grid(mesh: dict, tol: float = 0.0):
    """Element-wise Q1 mesh dict -> (xs, ys, U) nodal grid (NaN where no element)."""
    assert mesh["p"] == 1
    lo = np.asarray(mesh["lo"])
    size = np.asarray(mesh["size"])
    vals = np.asarray(mesh["values"])            # [n, j(y), i(x), k]
    xs = np.unique(np.concatenate([lo[:, 0], lo[:, 0] + size[:, 0]]))
    ys = np.unique(np.concatenate([lo[:, 1], lo[:, 1] + size[:, 1]]))
    # merge coordinates that differ by round-off
    xs = xs[np.concatenate([[True], np.diff(xs) > 1e-12])]
    ys = ys[np.concatenate([[True], np.diff(ys) > 1e-12])]
    k = vals.shape[-1]
    U = np.full((len(ys), len(xs), k), np.nan)
    for e in range(len(lo)):
        i0 = int(np.argmin(np.abs(xs - lo[e, 0])))
        j0 = int(np.argmin(np.abs(ys - lo[e, 1])))
        i1 = int(np.argmin(np.abs(xs - (lo[e, 0] + size[e, 0]))))
        j1 = int(np.argmin(np.abs(ys - (lo[e, 1] + size[e, 1]))))
        assert i1 == i0 + 1 and j1 == j0 + 1, "not a tensor mesh"
        for jj, j in enumerate((j0, j1)):
            for ii, i in enumerate((i0, i1)):
                v = vals[e, jj, ii]
                if np.isnan(U[j, i, 0]):
                    U[j, i] = v
                else:
                    assert np.max(np.abs(U[j, i] - v)) <= tol, "discontinuous nodal value"
    return xs, ys, U


def sample_q1(xs, ys, U, x, y):
    """Bilinear interpolant of the nodal grid at points (x, y); NaN outside."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    shape = x.shape
    x = x.ravel()
    y = y.ravel()
    ix = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2)
    iy = np.clip(np.searchsorted(ys, y, side="right") - 1, 0, len(ys) - 2)
    a = (x - xs[ix]) / (xs[ix + 1] - xs[ix])
    b = (y - ys[iy]) / (ys[iy + 1] - ys[iy])
    out = ((1 - a)[:, None] * (1 - b)[:, None] * U[iy, ix]
           + a[:, None] * (1 - b)[:, None] * U[iy, ix + 1]
           + (1 - a)[:, None] * b[:, None] * U[iy + 1, ix]
           + a[:, None] * b[:, None] * U[iy + 1, ix + 1])
    outside = (a < -1e-10) | (a > 1 + 1e-10) | (b < -1e-10) | (b > 1 + 1e-10)
    out[outside] = np.nan
    return out.reshape(*shape, U.shape[-1])


def pixel_grid(lo, hi, n):
    """Pixel-centre coordinates of an n-sample raster over [lo, hi]."""
    return lo + (np.arange(n) + 0.5) * (hi - lo) / n


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def compact_pdf(pdf: Path, log: list, jpeg_quality: int = 90, min_pixels: int = 120 * 120):
    """Shrink a saved figure without touching its vector layer.

    1. Ghostscript rewrites the file with subset fonts (Type 1 -> Type 1C, i.e. CFF);
       images pass through losslessly.
    2. pikepdf re-encodes the field rasters (images of at least ``min_pixels``; colour
       bars stay lossless) as JPEG (quality ``jpeg_quality``, no chroma subsampling),
       removes the document information dictionary and XMP metadata and writes a
       content-derived file identifier.
    Skipped (with a note in the log) when ghostscript or pikepdf is unavailable.
    """
    import io
    import shutil
    import tempfile
    try:
        import pikepdf
        from pikepdf import PdfImage
        from PIL import Image  # noqa: F401
    except ImportError:
        log.append(f"[{pdf.name}] compaction skipped: pikepdf/Pillow not available")
        return
    gs = shutil.which("gs")
    if gs is None:
        log.append(f"[{pdf.name}] compaction skipped: ghostscript not available")
        return
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.pdf"
        mid = Path(tmp) / "gs.pdf"
        shutil.copyfile(pdf, src)
        subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite",
                        "-dCompatibilityLevel=1.6", "-dSubsetFonts=true", "-dCompressFonts=true",
                        "-dEmbedAllFonts=true", "-dAutoFilterColorImages=false",
                        "-dColorImageFilter=/FlateEncode", "-dDownsampleColorImages=false",
                        "-dAutoFilterGrayImages=false", "-dGrayImageFilter=/FlateEncode",
                        "-dDownsampleGrayImages=false", f"-sOutputFile={mid.name}", src.name],
                       cwd=tmp, check=True)
        doc = pikepdf.open(mid)
        n_jpeg = 0
        masks = {o.SMask.objgen for o in doc.objects
                 if isinstance(o, pikepdf.Stream) and "/SMask" in o}
        for obj in doc.objects:
            if not (isinstance(obj, pikepdf.Stream) and obj.get("/Subtype") == "/Image"):
                continue
            if (int(obj.Width) * int(obj.Height) < min_pixels or "/SMask" in obj
                    or obj.objgen in masks or obj.get("/ImageMask", False)):
                continue
            im = PdfImage(obj).as_pil_image().convert("RGB")
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=jpeg_quality, subsampling=0, optimize=True)
            obj.write(buf.getvalue(), filter=pikepdf.Name.DCTDecode)
            obj.ColorSpace = pikepdf.Name.DeviceRGB
            obj.BitsPerComponent = 8
            if "/DecodeParms" in obj:
                del obj["/DecodeParms"]
            n_jpeg += 1
        if "/Metadata" in doc.Root:
            del doc.Root["/Metadata"]
        for key in list(doc.docinfo.keys()):
            del doc.docinfo[key]
        doc.save(pdf, deterministic_id=True, compress_streams=True,
                 object_stream_mode=pikepdf.ObjectStreamMode.generate)
    log.append(f"[{pdf.name}] compacted: fonts subset (CFF), {n_jpeg} field rasters JPEG "
               f"q{jpeg_quality}, metadata removed")


def logdir(study: str) -> Path:
    """Directory of the value logs of a study: ``logs/`` next to its stored data."""
    return DATA / study / "logs"


def finish(fs, fig, stem: str, png_dir, log: list, compact: bool = True,
           jpeg_quality: int = 90):
    """Save through figstyle at RASTER_DPI, compact, record fonts and size.

    If ``png_dir`` is given, a 110 dpi PNG of the page is written there for inspection.
    """
    matplotlib.rcParams["savefig.dpi"] = RASTER_DPI
    pdf = fs.save(fig, FIGOUT / f"{stem}.pdf")
    if compact:
        compact_pdf(pdf, log, jpeg_quality=jpeg_quality)
    if png_dir is not None:
        Path(png_dir).mkdir(parents=True, exist_ok=True)
        subprocess.run(["pdftoppm", "-r", "110", "-png", "-singlefile", str(pdf),
                        str(Path(png_dir) / stem)], check=True)
    fonts = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True,
                           check=True).stdout
    size_kb = pdf.stat().st_size / 1024
    log.append(f"[{stem}] file {pdf.relative_to(ROOT)} size {size_kb:.1f} kB "
               f"sha256 {sha256_file(pdf)}")
    log.append(f"[{stem}] pdffonts:\n{fonts}")
    assert "Type 3" not in fonts, "Type 3 font found"
    return pdf, size_kb, fonts


def write_log(outdir: Path, name: str, log: list):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / name).write_text("\n".join(log) + "\n")


def dump_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Colour bars with the power of ten in the label (no offset text)
# ---------------------------------------------------------------------------
def scaled_colorbar(fig, cax, norm, cmap, label, orientation="vertical", nticks=4,
                    fontsize=8.0, labelsize=9.0, exponent=None, ticks=None, extend="neither"):
    """Colour bar whose tick values are divided by 10**e; the label carries '/10^e'."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    lo, hi = float(norm.vmin), float(norm.vmax)
    big = max(abs(lo), abs(hi))
    if exponent is None:
        exponent = int(np.floor(np.log10(big))) if (big < 0.1 or big >= 100) else 0
    scale = 10.0 ** exponent
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation=orientation, extend=extend)
    if ticks is None:
        t = MaxNLocator(nticks, steps=[1, 2, 2.5, 5, 10]).tick_values(lo / scale, hi / scale)
        t = t[(t >= lo / scale - 1e-9) & (t <= hi / scale + 1e-9)]
        ticks = t * scale
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{v / scale:g}" for v in ticks])
    cb.ax.tick_params(labelsize=fontsize, length=2, width=0.5, pad=1.5)
    text = label if exponent == 0 else label + rf"$\;/\,10^{{{exponent}}}$"
    cb.set_label(text, fontsize=labelsize, labelpad=2)
    cb.outline.set_linewidth(0.5)
    return cb


# ---------------------------------------------------------------------------
# Archive readers (extraction steps only; need netCDF4) and Q1 quadrature
# ---------------------------------------------------------------------------
def read_exodus(path):
    """Exodus II reader (path or raw bytes)."""
    from netCDF4 import Dataset
    if isinstance(path, (bytes, bytearray)):
        ds = Dataset("field.e", mode="r", memory=bytes(path))
    else:
        ds = Dataset(str(path))
    with ds as d:
        names = [np.ma.filled(r, b"\0").tobytes().split(b"\0", 1)[0].decode()
                 for r in d["name_nod_var"][:]]
        fields = {n: np.asarray(d[f"vals_nod_var{i + 1}"][:]) for i, n in enumerate(names)}
        xy = np.column_stack((d["coordx"][:], d["coordy"][:]))
        conn = np.asarray(d["connect1"][:], dtype=int) - 1
        t = np.asarray(d["time_whole"][:])
    return xy, conn, t, fields


def load_q1(path) -> dict:
    """Element-wise Q1 mesh (logic of the study's rect_fe.load, Q1 only)."""
    xy, conn, t, fields = read_exodus(path)
    assert conn.shape[1] == 4
    values = np.column_stack([fields[k][-1] for k in ("u", "v", "p")])
    pts = xy[conn]
    lo = pts.min(1)
    size = pts.max(1) - lo
    q = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)      # (i,j) order: y-major
    expected = lo[:, None, :] + q[None] * size[:, None, :]
    dist = np.linalg.norm(expected[:, :, None, :] - pts[:, None, :, :], axis=-1)
    order = dist.argmin(-1)
    assert np.take_along_axis(dist, order[:, :, None], 2).max() < 1e-10
    nodev = values[conn[np.arange(len(conn))[:, None], order]].reshape(len(conn), 2, 2, 3)
    return dict(lo=lo, size=size, p=1, values=nodev, time=float(t[-1]))


def sample_elementwise(mesh, x, y):
    """The study's rect_fe.sample for Q1 (independent of the nodal-grid sampler)."""
    shape = x.shape
    x = x.ravel()
    y = y.ravel()
    lo, size = mesh["lo"], mesh["size"]
    xs, ys = np.unique(lo[:, 0]), np.unique(lo[:, 1])
    table = np.full((len(ys), len(xs)), -1, int)
    table[np.searchsorted(ys, lo[:, 1]), np.searchsorted(xs, lo[:, 0])] = np.arange(len(lo))
    ix = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 1)
    iy = np.clip(np.searchsorted(ys, y, side="right") - 1, 0, len(ys) - 1)
    idx = table[iy, ix]
    a = (x - lo[idx, 0]) / size[idx, 0]
    b = (y - lo[idx, 1]) / size[idx, 1]
    px = np.stack([1 - a, a], -1)
    py = np.stack([1 - b, b], -1)
    return np.einsum("ni,nj,njik->nk", px, py, mesh["values"][idx]).reshape(*shape, 3)


def integrate_q1(xs, ys, U, exact, order=20):
    """Velocity-vector and mean-free pressure L2 errors of a Q1 nodal grid."""
    z, w = np.polynomial.legendre.leggauss(order)
    z = (z + 1) / 2
    w = w / 2
    hx, hy = np.diff(xs), np.diff(ys)
    area = hy[:, None] * hx[None, :]
    ev = 0.0
    sums = []
    for a, wa in zip(z, w):
        for b, wb in zip(z, w):
            X = xs[:-1][None, :] + a * hx[None, :]
            Y = ys[:-1][:, None] + b * hy[:, None]
            X, Y = np.broadcast_arrays(X, Y)
            f = ((1 - a) * (1 - b) * U[:-1, :-1] + a * (1 - b) * U[:-1, 1:]
                 + (1 - a) * b * U[1:, :-1] + a * b * U[1:, 1:])
            d = f - exact(X, Y)
            wt = wa * wb * area
            ev += np.sum(wt * (d[..., 0] ** 2 + d[..., 1] ** 2))
            sums.append((wt, d[..., 2]))
    vol = area.sum()
    pmean = sum(np.sum(wt * dp) for wt, dp in sums) / vol
    ep = np.sqrt(sum(np.sum(wt * (dp - pmean) ** 2) for wt, dp in sums))
    return float(np.sqrt(ev)), float(ep), float(pmean)




def use(fs):
    """figstyle.use() plus first-level sub/superscripts of 8 and 9 pt text at 7 pt.

    LaTeX sets the scripts of 8-9 pt text at 6 pt; the supplement figures keep every glyph at
    7 pt or more, so the script sizes are raised for these figures only.
    """
    backend = fs.use()
    if backend == "usetex":
        matplotlib.rcParams["text.latex.preamble"] = (
            fs.LATEX_PREAMBLE + r"\DeclareMathSizes{8}{8}{7}{7}\DeclareMathSizes{9}{9}{7}{7}")
    return backend
