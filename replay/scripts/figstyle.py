"""Shared figure style for the article and its supplement.

Import this module in every figure script and call ``use()`` before the first
figure is created::

    import figstyle as fs
    fs.use()                                   # fonts, sizes, rcParams
    fig, ax = plt.subplots(figsize=fs.size(1.0, 2.4))
    ax.plot(x, y, **fs.line('SH'))             # fixed style per method
    fs.panel_label(ax, 'a')
    fs.save(fig, out / 'name.pdf')

Contract
--------
* Fonts are those of the document: Latin Modern through LaTeX (``lmodern``,
  T1 encoding, ``amsmath``).  If no LaTeX installation is found, the module
  falls back to mathtext with the Computer Modern set; ``BACKEND`` records
  which of the two was used ('usetex' or 'mathtext-cm').
* Base font 9 pt, tick labels 8 pt, legend 8 pt, at final size.  Figures are
  drawn at the width at which they are included (``\\includegraphics`` with
  ``width=\\textwidth`` or ``0.7\\textwidth``), never scaled in LaTeX.
* Widths: ``TEXTWIDTH_PT`` is \\textwidth of the article (elsarticle,
  review, 3p), measured with LaTeX; ``SUPP_TEXTWIDTH_PT`` that of the
  supplement (article class, 11 pt, a4paper, 25 mm margins).
* Every method label used in the paper has one fixed colour, marker, line
  style and marker fill (``METHODS``).  Colours are the Okabe-Ito set
  (plus neutral greys and two shades of its green); classes follow the
  paper's convention: SH grey, literature laws green, calibrated pairs and
  constants orange/vermilion, learned models blue, oracle and floor black,
  permutation control reddish purple.  Within a class the marker, fill and
  line style separate the members, so figures stay readable in grey scale.
  Ceilings of the ladder are open black markers, the floor an open black
  square.  Sweeps of the SH momentum multiplier c_M are not methods and use
  ``CM_SWEEP`` (blue shades below 1/3, vermilion-brown above, 1/3 black,
  c_M = 1 the SH style); the reference line c_M = 1/3 is ``CONSISTENT``.
* No titles inside figures; panel labels (a), (b), ... in a fixed place and
  size (``panel_label``); no grid; parity lines dotted grey
  (``parity``); geometric means drawn with ``gm_marker``.  A figure-wide
  legend sits in one row above the panels (``top_legend``); short grey
  identifiers inside a panel use ``tag``; logarithmic axes carry plain
  labels without exponents where the range allows (``log_ticks``).
* Output: vector PDF, fonts embedded (Type 1 from LaTeX, otherwise
  TrueType, never Type 3), metadata stripped (no creator, producer or
  dates), deterministic bytes for identical input (``save``).  When
  Ghostscript is installed, ``save`` subsets the embedded fonts (subset
  Type 1C); without it the full Type 1 fonts are kept.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402

# --------------------------------------------------------------------------
# Sizes
# --------------------------------------------------------------------------
PT_PER_INCH = 72.27
#: \textwidth of the article (elsarticle [review,3p]), measured with LaTeX.
TEXTWIDTH_PT = 468.0
#: \textwidth of the supplement (article, 11pt, a4paper, 25 mm margins).
SUPP_TEXTWIDTH_PT = 455.24411
TEXTWIDTH_IN = TEXTWIDTH_PT / PT_PER_INCH            # 6.476 in
SUPP_TEXTWIDTH_IN = SUPP_TEXTWIDTH_PT / PT_PER_INCH  # 6.299 in
#: Full-width and 0.7-width figure widths (inches) for the article.
FULL = TEXTWIDTH_IN
NARROW = 0.7 * TEXTWIDTH_IN

BASE_PT = 9.0
TICK_PT = 8.0
LEGEND_PT = 8.0
PANEL_PT = 9.0


def size(fraction: float = 1.0, height: float = 2.4, supplement: bool = False):
    """Figure size (inches) for a figure included at ``fraction`` of the text width."""
    width = SUPP_TEXTWIDTH_IN if supplement else TEXTWIDTH_IN
    return (fraction * width, height)


# --------------------------------------------------------------------------
# Colours and the method dictionary
# --------------------------------------------------------------------------
#: Okabe-Ito colours.
OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9",
    "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
    "vermilion": "#D55E00", "purple": "#CC79A7",
}
GREY = "#8C8C8C"          # SH
DARK_GREY = "#4D4D4D"     # axes annotations, reference lines
LIGHT_GREY = "#D9D9D9"    # bands
PARITY_GREY = "#7F7F7F"
DARK_GREEN = "#00573F"    # shade of Okabe-Ito green (ST)
LIGHT_GREEN = "#7DCDB4"   # shade of Okabe-Ito green (coth)


def _m(color, marker, ls, fill="full", tex=None, edge=None):
    return {"color": color, "marker": marker, "ls": ls, "fill": fill,
            "tex": tex, "edge": edge or color}


#: Fixed appearance of every method label.  Keys are the labels used in the
#: text; ``tex`` is the legend text.  ``fill`` is 'full' or 'none' (open).
METHODS = {
    # default and literature laws
    "SH": _m(GREY, "o", "-", tex="SH", edge="#5E5E5E"),
    "ST": _m(DARK_GREEN, "v", (0, (5, 2)), tex="ST"),
    "metric": _m(OKABE_ITO["green"], "^", "-.", tex="metric"),
    "coth": _m(LIGHT_GREEN, "<", (0, (1, 1.2)), tex="coth", edge="#2E8A6C"),
    # laws of the anisotropic study: directional coth mirrors the coth marker, WN shares the dark green of ST
    "directional coth": _m(LIGHT_GREEN, ">", (0, (3, 1, 1, 1)), tex="directional coth", edge="#2E8A6C"),
    "WN": _m(DARK_GREEN, "s", "-", tex="WN"),
    # calibrated uniform pairs and constants
    "family pair": _m(OKABE_ITO["orange"], "s", (0, (5, 2)), tex="family pair"),
    "per-case pair": _m(OKABE_ITO["orange"], "D", "-", fill="none", tex="per-case pair"),
    "tuned pair": _m(OKABE_ITO["orange"], "P", "-.", tex="tuned pair"),
    "same-target constant": _m(OKABE_ITO["vermilion"], "d", (0, (5, 2)),
                               tex="same-target constant"),
    "casewise-uniform": _m(OKABE_ITO["vermilion"], "s", "-.", fill="none",
                           tex="casewise-uniform field"),
    # oracle, floor, permutation control
    # ceilings of the ladder (open black markers) and the floor (open black square)
    "class ceiling": _m(OKABE_ITO["black"], "D", "-", fill="none", tex="best rule of its class"),
    "mesh-independent field": _m(OKABE_ITO["black"], "h", "-", fill="none", tex="mesh-independent field"),
    "per-cell field": _m(OKABE_ITO["black"], "*", "-", fill="none", tex="per-cell field"),
    "floor": _m(OKABE_ITO["black"], "s", (0, (3, 1, 1, 1)), fill="none", tex="floor"),
    "network ceiling": _m(OKABE_ITO["sky"], "D", (0, (5, 2)), fill="none", tex="network optimized on the case"),
    "rule, input frozen": _m(OKABE_ITO["black"], "o", "-", fill="none", tex="rule, degenerate input frozen"),
    "permutation control": _m(OKABE_ITO["purple"], "X", (0, (1, 1.2)),
                              tex="permutation control"),
    # learned rules of the open solver
    "R1": _m(OKABE_ITO["blue"], ">", "-", tex="R1"),
    "R2": _m(OKABE_ITO["sky"], "H", (0, (5, 2)), tex="R2"),
    "R3": _m(OKABE_ITO["blue"], "D", "-.", tex="R3"),
    "R4": _m(OKABE_ITO["sky"], ">", (0, (1, 1.2)), fill="none", tex="R4"),
    # production-solver learned models
    "ML-S": _m(OKABE_ITO["blue"], "X", "-", tex="ML-S"),
    "pressure ridge": _m(OKABE_ITO["blue"], "h", "-", tex="pressure ridge"),
    "R_D": _m(OKABE_ITO["sky"], "p", "-", tex=r"$R_D$"),
    "R_S": _m(OKABE_ITO["blue"], "p", (0, (5, 2)), fill="none", tex=r"$R_S$"),
    "descriptor ridge": _m(OKABE_ITO["sky"], "h", (0, (5, 2)), fill="none",
                           tex="descriptor-only ridge"),
    "dimensionless refit": _m(OKABE_ITO["sky"], "v", (0, (5, 2)), fill="none",
                              tex="dimensionless refit"),
    "ten-input refit": _m(OKABE_ITO["blue"], "v", (0, (1, 1.2)), fill="none",
                          tex="ten-input refit"),
}

_seen = set()
for _k, _v in METHODS.items():
    _sig = (_v["color"], _v["marker"], _v["fill"])
    assert _sig not in _seen, f"duplicate appearance for {_k}"
    _seen.add(_sig)
del _seen, _k, _v, _sig
#: aliases (same appearance under the names used in older scripts)
METHODS["per-cell oracle"] = METHODS["per-cell field"]


#: Post hoc control arms of the anisotropic study: the momentum parameter of a law (marker shape of that law)
#: with the continuity parameter of coth (open marker, coth-green edge) or without grad-div term (open marker,
#: black edge).
POSTHOC_EDGE = {"tau_C of coth": "#2E8A6C", "tau_C = 0": OKABE_ITO["black"]}

#: Sweeps of the momentum multiplier c_M of SH (Section 3).  The sweep is an ordinal parameter, not a set of
#: methods, so it does not borrow the method colours: values below the wall-consistent 1/3 take blue shades,
#: values above it vermilion-brown shades of the diverging field map, darker with the distance from 1/3; the
#: consistent value is black (as the reference line c_M = 1/3 in every figure) and c_M = 1 is SH (its method
#: style).  Marker and line style separate the values without colour.
CM_SWEEP = {
    0.1: dict(color="#004A74", marker="v", ls=(0, (4, 1.5)), lw=1.0, tex=r"$0.1$"),
    0.2: dict(color="#4F9FCC", marker="<", ls=(0, (4, 1.5)), lw=1.0, tex=r"$0.2$"),
    1 / 3: dict(color=OKABE_ITO["black"], marker="D", ls="-", lw=1.6, tex=r"$\tfrac13$ ($\alpha=\tfrac1{12}$)"),
    0.5: dict(color="#E38743", marker=">", ls=(0, (1, 1.2)), lw=1.0, tex=r"$0.5$"),
    1.0: dict(color=GREY, marker="o", ls="-", lw=1.6, tex=r"$1$ (SH)", edge="#5E5E5E"),
    2.0: dict(color="#893C00", marker="s", ls=(0, (1, 1.2)), lw=1.0, tex=r"$2$"),
}
#: Reference line of the wall-consistent multiplier c_M = 1/3 (alpha = 1/12).
CONSISTENT = dict(color=OKABE_ITO["black"], lw=0.8, ls="-")


def cm_style(c: float, ms: float = 3.8, **kw):
    """Keyword arguments for a line with markers of the sweep value ``c`` of ``CM_SWEEP``."""
    for k, s in CM_SWEEP.items():
        if abs(k - c) < 1e-9:
            out = dict(color=s["color"], marker=s["marker"], ls=s["ls"], lw=s["lw"], ms=ms, mfc=s["color"],
                       mec=s.get("edge", s["color"]), mew=0.7)
            out.update(kw)
            return out
    raise KeyError(c)


def _face(spec):
    return "white" if spec["fill"] == "none" else spec["color"]


def marker(name: str, ms: float = 4.2, **kw):
    """Keyword arguments for a marker-only artist of method ``name``."""
    s = METHODS[name]
    out = dict(color=s["color"], marker=s["marker"], ls="none", ms=ms,
               mfc=_face(s), mec=s["edge"], mew=0.8)
    out.update(kw)
    return out


def line(name: str, ms: float = 4.2, lw: float = 1.1, **kw):
    """Keyword arguments for a line with markers of method ``name``."""
    s = METHODS[name]
    out = dict(color=s["color"], marker=s["marker"], ls=s["ls"], lw=lw, ms=ms,
               mfc=_face(s), mec=s["edge"], mew=0.8)
    out.update(kw)
    return out


def scatter(name: str, s: float = 16, **kw):
    """Keyword arguments for ``ax.scatter`` of method ``name``."""
    spec = METHODS[name]
    out = dict(marker=spec["marker"], s=s, linewidths=0.7,
               facecolors=_face(spec), edgecolors=spec["edge"])
    out.update(kw)
    return out


def handle(name: str, label: str | None = None, with_line: bool = False, **kw):
    """Legend handle for method ``name``."""
    kws = line(name, **kw) if with_line else marker(name, **kw)
    return Line2D([], [], label=label or METHODS[name]["tex"], **kws)


# --------------------------------------------------------------------------
# Fonts and rcParams
# --------------------------------------------------------------------------
BACKEND = None
LATEX_PREAMBLE = r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}"


def _latex_available() -> bool:
    if shutil.which("latex") is None:
        return False
    src = (r"\documentclass{article}" + LATEX_PREAMBLE +
           r"\begin{document}$x$\end{document}")
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "t.tex").write_text(src)
        try:
            r = subprocess.run(["latex", "-interaction=batchmode", "t.tex"], cwd=tmp,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return r.returncode == 0


def use(force_mathtext: bool = False) -> str:
    """Apply the style; return the font backend used."""
    global BACKEND
    usetex = (not force_mathtext) and _latex_available()
    rc = {
        "font.size": BASE_PT, "axes.labelsize": BASE_PT, "axes.titlesize": BASE_PT,
        "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT,
        "legend.fontsize": LEGEND_PT, "legend.frameon": False,
        "legend.handlelength": 1.6, "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0, "legend.borderaxespad": 0.2,
        "axes.linewidth": 0.6, "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelpad": 2.5, "axes.edgecolor": "black",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.1, "lines.markersize": 4.2,
        "savefig.dpi": 600, "figure.dpi": 100,
        "savefig.bbox": "standard", "savefig.pad_inches": 0.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 6,
        "path.simplify": False, "svg.hashsalt": "figstyle",
        "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03,
    }
    if usetex:
        rc.update({"text.usetex": True, "text.latex.preamble": LATEX_PREAMBLE,
                   "font.family": "serif", "font.serif": ["Latin Modern Roman"]})
        BACKEND = "usetex"
    else:
        rc.update({"text.usetex": False, "mathtext.fontset": "cm",
                   "font.family": "serif",
                   "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
                   "axes.formatter.use_mathtext": True})
        BACKEND = "mathtext-cm"
    matplotlib.rcParams.update(rc)
    # deterministic output: no time stamps in any backend
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1000000000")
    return BACKEND


def tex(s: str) -> str:
    """Escape text for the active backend (percent signs etc.)."""
    if BACKEND == "usetex":
        return s.replace("%", r"\%").replace("&", r"\&")
    return s


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def panel_label(ax, letter: str, dx_pt: float = -2.0, dy_pt: float = 3.0):
    """Panel label '(a)' just above the top-left corner of the axes frame.

    The same offsets in points are used in every figure, so labels sit in the
    same place and size whatever the panel's data limits.
    """
    fig = ax.figure
    tr = ax.transAxes + ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
    return ax.text(0.0, 1.0, f"({letter})", transform=tr, ha="right", va="bottom",
                   fontsize=PANEL_PT, clip_on=False)


def parity(ax, value: float = 1.0, orientation: str = "h", **kw):
    """Dotted grey parity line: 'h' (y = value), 'v' (x = value) or 'diag' (y = x)."""
    style = dict(color=PARITY_GREY, ls=(0, (1, 1.5)), lw=0.8, zorder=0.5)
    style.update(kw)
    if orientation == "h":
        return ax.axhline(value, **style)
    if orientation == "v":
        return ax.axvline(value, **style)
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    return ax.plot([lo, hi], [lo, hi], **style)[0]


def gm_marker(ax, x, y, name: str | None = None, orientation: str = "v", size: float = 9, **kw):
    """Geometric-mean marker: a short bar across the data direction.

    ``orientation='v'`` draws a vertical bar (for values along x);
    ``'h'`` a horizontal bar (values along y).  Colour of method ``name``
    or black.
    """
    color = METHODS[name]["color"] if name else "black"
    style = dict(marker="|" if orientation == "v" else "_", ms=size, mew=1.7,
                 color=color, ls="none", zorder=5)
    style.update(kw)
    return ax.plot([x], [y], **style)[0]


def gm_handle(label: str = "geometric mean", name: str | None = None, orientation: str = "v"):
    color = METHODS[name]["color"] if name else "black"
    return Line2D([], [], marker="|" if orientation == "v" else "_", ms=8, mew=1.7,
                  color=color, ls="none", label=label)


def slope_triangle(ax, x0: float, y0: float, slope: float, decades: float = 0.3,
                   label: str | None = None, below: bool = True, color: str = DARK_GREY):
    """Slope triangle on log-log axes anchored at (x0, y0), spanning ``decades`` in x."""
    x1 = x0 * 10 ** decades
    y1 = y0 * 10 ** (slope * decades)
    if below:
        pts = [(x0, y0), (x1, y0), (x1, y1)] if slope > 0 else [(x0, y0), (x0, y1), (x1, y1)]
    else:
        pts = [(x0, y0), (x0, y1), (x1, y1)] if slope > 0 else [(x0, y0), (x1, y0), (x1, y1)]
    xs, ys = zip(*(pts + [pts[0]]))
    ax.plot(xs, ys, color=color, lw=0.7, zorder=3)
    if label is None:
        label = f"{slope:g}"
    xm = (x0 * x1) ** 0.5
    ax.text(x1 * 10 ** 0.03, (y0 * y1) ** 0.5, label, ha="left", va="center",
            fontsize=TICK_PT, color=color)
    return xm


def annotate(ax, x, y, text: str, dx_pt: float = 3.0, dy_pt: float = 0.0,
             color: str = DARK_GREY, ha: str = "left", va: str = "center", **kw):
    """Direct label next to a data point, offset in points."""
    return ax.annotate(text, (x, y), xytext=(dx_pt, dy_pt), textcoords="offset points",
                       ha=ha, va=va, fontsize=TICK_PT, color=color, **kw)


def band(ax, lo, hi, orientation: str = "h", **kw):
    """Light grey band between ``lo`` and ``hi``."""
    style = dict(color=LIGHT_GREY, lw=0, zorder=0.2)
    style.update(kw)
    return (ax.axhspan if orientation == "h" else ax.axvspan)(lo, hi, **style)


_GS_SUBSET_ARGS = (
    "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
    # fonts: keep only the glyphs used (Type 1 -> subset Type 1C/CFF)
    "-dSubsetFonts=true", "-dEmbedAllFonts=true", "-dCompressFonts=true",
    # drawing: no page rotation, no colour conversion, images kept lossless at full resolution
    "-dAutoRotatePages=/None", "-dColorConversionStrategy=/LeaveColorUnchanged",
    "-dDownsampleColorImages=false", "-dDownsampleGrayImages=false", "-dDownsampleMonoImages=false",
    "-dAutoFilterColorImages=false", "-dAutoFilterGrayImages=false",
    "-dColorImageFilter=/FlateEncode", "-dGrayImageFilter=/FlateEncode",
    # PDF 1.4 (as matplotlib writes): plain cross-reference table, so the Info entry can be blanked below
    "-dCompatibilityLevel=1.4",
    # coordinates kept at 1/7200 in (the default 1/720 in can move a hairline by one device pixel)
    "-r7200",
    # reproducible output: no dates, no XMP stream, no file identifier
    "-dOmitInfoDate", "-dOmitXMP", "-dOmitID",
)


def _subset_fonts(path: Path) -> bool:
    """Subset the embedded fonts of ``path`` in place with Ghostscript.

    With ``text.usetex`` matplotlib embeds every Latin Modern Type 1 font in
    full (40-120 kB each).  Ghostscript's pdfwrite device rewrites the file
    with subset Type 1C (CFF) fonts; vectors stay vectors and images are kept
    lossless at full resolution.  Ghostscript adds only a /Producer entry to
    the Info dictionary (dates, XMP and /ID are suppressed); that entry is
    overwritten with spaces of equal length, so the cross-reference offsets
    stay valid.  The output is byte-identical for identical input.

    Returns False (file untouched) if Ghostscript is not installed, if it
    fails, or if the environment variable FIGSTYLE_SUBSET is set to 0.
    """
    import re
    gs = shutil.which("gs")
    if gs is None or os.environ.get("FIGSTYLE_SUBSET", "1") == "0":
        return False
    with tempfile.TemporaryDirectory(prefix="figstyle_") as tmp:
        src, dst = Path(tmp) / "in.pdf", Path(tmp) / "out.pdf"
        shutil.copyfile(path, src)
        try:
            subprocess.run([gs, *_GS_SUBSET_ARGS, "-o", str(dst), str(src)], check=True, cwd=tmp,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            return False
        data = dst.read_bytes()
    data = re.sub(rb"/Producer\s*\((?:[^()\\]|\\.)*\)", lambda m: b" " * len(m.group(0)), data)
    path.write_bytes(data)
    return True


def save(fig, target, subset: bool = True) -> Path:
    """Write a vector PDF with stripped metadata (deterministic bytes).

    If ``subset`` is true (default) and Ghostscript is available, the
    embedded fonts are subset afterwards (``_subset_fonts``); otherwise the
    matplotlib file is kept as written.  The drawing is not changed.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = {"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None,
            "Author": None, "Title": None, "Subject": None, "Keywords": None}
    fig.savefig(target, format="pdf", metadata=meta)
    plt.close(fig)
    if subset:
        _subset_fonts(target)
    return target


# ---------------------------------------------------------------------------------- colour maps for fields
SEQUENTIAL = "cividis"      # magnitudes (perceptually uniform, safe for colour-vision deficiencies)


def diverging_cmap():
    """Blue-white-vermilion map for signed fields, centred at zero (Okabe-Ito blue and vermilion as end colours)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "blue_white_vermilion",
        ["#003A5C", OKABE_ITO["blue"], "#9CCBE6", "#FFFFFF", "#F2B38A", OKABE_ITO["vermilion"], "#6B2E00"], N=256)


# ---------------------------------------------------------------------------------- layout helpers
def top_legend(fig, handles, y: float = 1.0, x: float = 0.5, ncol: int | None = None, **kw):
    """Figure-wide legend in one row centred above the panels (the place used in every figure)."""
    style = dict(loc="upper center", ncol=ncol or len(handles), frameon=False, bbox_to_anchor=(x, y),
                 columnspacing=1.1, handlelength=2.1, handletextpad=0.45, borderaxespad=0.0)
    style.update(kw)
    return fig.legend(handles=handles, **style)


def tag(ax, text: str, x: float = 0.97, y: float = 0.05, ha: str = "right", va: str = "bottom", **kw):
    """Short grey identifier inside a panel (a row, a group or a start condition), never a title."""
    style = dict(transform=ax.transAxes, ha=ha, va=va, fontsize=TICK_PT, color=DARK_GREY)
    style.update(kw)
    return ax.text(x, y, text, **style)


def log_ticks(ax, candidates, axis: str = "y", max_labels: int = 6):
    """Major ticks of a logarithmic axis at the candidate values inside the axis range, labelled without
    exponents ('0.3', '5', '20'); if more than ``max_labels`` fall in the range every other one is kept
    (the largest is always labelled).  Minor ticks are switched off."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
    lo, hi = min(lo, hi), max(lo, hi)
    vals = sorted(v for v in candidates if lo <= v <= hi)
    while len(vals) > max_labels:
        vals = vals[(len(vals) - 1) % 2::2]          # every other value, the largest always kept
    axis_obj = ax.yaxis if axis == "y" else ax.xaxis
    axis_obj.set_major_locator(FixedLocator(vals))
    axis_obj.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis_obj.set_minor_locator(NullLocator())
    return vals
