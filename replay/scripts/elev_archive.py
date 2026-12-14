"""Location of the authors' archive for the optional data-extraction steps.

The figure scripts render from the data stored under
``verification/supp_figure_data/<study>/`` and need nothing else.  Their
``--extract`` step rebuilds those data from the authors' archive, which is not
part of this package.  The archive directory is given by ``--archive DIR`` or,
if that option is absent, by the environment variable ``ELEV_ARCHIVE``.

Each script lists the archive files it reads in one dictionary
(``ARCHIVE_SOURCES``: name -> path relative to the archive directory).  An
entry whose relative path is not given in the script (value ``None``) is read
from ``archive_sources.json`` next to the stored data of the figure; that file
may also replace a path given in the script.  A path in that file is taken
relative to the archive directory unless it is absolute.  The README next to
the stored data names the source files and their SHA-256.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ENV = "ELEV_ARCHIVE"
MAP_FILE = "archive_sources.json"


def add_option(parser) -> None:
    """Add ``--archive DIR`` to an argument parser."""
    parser.add_argument("--archive", type=Path, metavar="DIR", default=None,
                        help=f"directory of the authors' archive (default: environment variable "
                             f"{ENV}); needed only to rebuild the stored data")


def given(value=None) -> bool:
    """True if an archive directory was given on the command line or in the environment."""
    return bool(value) or bool(os.environ.get(ENV))


def root(value=None) -> Path:
    """Archive directory from ``--archive`` or ``ELEV_ARCHIVE``; stop with a message if neither is set."""
    value = value or os.environ.get(ENV)
    if not value:
        sys.exit(f"error: this step reads the authors' archive, which is not part of the package. "
                 f"Give its directory with --archive DIR or the environment variable {ENV}. "
                 f"Without it, run the script without --extract to render from the stored data.")
    path = Path(value).expanduser()
    if not path.is_dir():
        sys.exit(f"error: archive directory {path} does not exist")
    return path


class Sources:
    """Resolve the named archive sources of one script against the archive directory."""

    def __init__(self, sources: dict, data_dir: Path, archive=None):
        self.root = root(archive)
        self.paths = dict(sources)
        self.mapping = Path(data_dir) / MAP_FILE
        if self.mapping.exists():
            extra = json.loads(self.mapping.read_text())
            self.paths.update({k: v for k, v in extra.items() if not k.startswith("_")})

    def has(self, name: str) -> bool:
        """True if a path is known for this source."""
        return bool(self.paths.get(name))

    def __getitem__(self, name: str) -> Path:
        if not self.has(name):
            sys.exit(f"error: no archive path for '{name}'; list it in {self.mapping} "
                     f"(name -> path relative to the archive directory)")
        return self.root / self.paths[name]

    def relative(self, name: str) -> str:
        """Path of a source as written in the README (relative to the archive directory;
        for a path given as absolute in ``archive_sources.json``, its file name only)."""
        path = Path(self.paths[name])
        return path.name if path.is_absolute() else str(path)
