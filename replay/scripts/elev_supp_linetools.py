"""Helpers shared by the plot_elev_supp_* line, scatter and bar figures.

save_subset(fig, target)
    Writes the figure with ``figstyle.save`` (metadata stripped) and then
    subsets the embedded Latin Modern Type 1 fonts (Ghostscript pdfwrite,
    which stores them as subset Type 1C/CFF).  matplotlib embeds every Type 1
    font of a usetex figure in full (about 40-60 kB per font), which puts
    a line figure at 0.4-0.6 MB; the subset file is 20-60 kB.  The
    Ghostscript Info entries and the XMP stream are removed afterwards and the
    file identifier is replaced by an MD5 of the file body, so two runs on
    identical input give identical bytes.  If Ghostscript or mutool is
    missing, the unsubset figstyle file is kept.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import figstyle as fs

_STRIP_JS = r"""
var doc = new PDFDocument(scriptArgs[0]);
var t = doc.getTrailer();
var info = t.get("Info");
if (info) { ["Producer","Creator","CreationDate","ModDate","Title","Author","Subject","Keywords"].forEach(function(k){ info.delete(k); }); }
var root = t.get("Root");
if (root.get("Metadata").isIndirect()) root.delete("Metadata");
doc.save(scriptArgs[1], "garbage=4,compress");
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gm(values) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(values, dtype=float)))))


def _fix_id(data: bytes) -> bytes:
    m = re.search(rb"/ID \[ ?<([0-9A-Fa-f]{32})> ?<([0-9A-Fa-f]{32})> ?\]", data)
    if not m:
        return data
    body = data[:m.start()] + data[m.end():]
    h = hashlib.md5(body).hexdigest().upper().encode()
    return data[:m.start(1)] + h + data[m.end(1):m.start(2)] + h + data[m.end(2):]


def save_subset(fig, target) -> Path:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    gs, mutool = shutil.which("gs"), shutil.which("mutool")
    with tempfile.TemporaryDirectory(prefix="figsub_") as tmp:
        tmp = Path(tmp)
        fs.save(fig, tmp / "in.pdf")
        if not (gs and mutool):
            shutil.copyfile(tmp / "in.pdf", target)
            return target
        subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
                        "-dSubsetFonts=true", "-dEmbedAllFonts=true", "-dCompressFonts=true",
                        "-dAutoRotatePages=/None", "-dCompatibilityLevel=1.5",
                        "-dDetectDuplicateImages=true", "-dColorConversionStrategy=/LeaveColorUnchanged",
                        "-dDownsampleColorImages=false", "-dAutoFilterColorImages=false",
                        "-dColorImageFilter=/FlateEncode",
                        "-o", str(tmp / "gs.pdf"), str(tmp / "in.pdf")],
                       check=True, cwd=tmp)
        (tmp / "strip.js").write_text(_STRIP_JS)
        subprocess.run([mutool, "run", str(tmp / "strip.js"), str(tmp / "gs.pdf"),
                        str(tmp / "out.pdf")], check=True, cwd=tmp)
        target.write_bytes(_fix_id((tmp / "out.pdf").read_bytes()))
    return target


class Log(list):
    """List of text lines with a writer."""

    def write(self, path):
        text = "\n".join(self) + "\n"
        if path:
            Path(path).write_text(text)
        print(text)
