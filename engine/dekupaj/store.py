"""project.json on disk: written whole to a temporary file, then renamed over the old one, so a reader never sees half a file.

Windows refuses to replace or open a file while another program holds it open without delete sharing: the server
reading project.json for the bench's once-a-second poll, an antivirus scanning the file that was just written.
That lasts milliseconds, so wait and try again instead of failing the split. Elsewhere a rename never fails this way.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

WAITS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)  # seconds between tries, about 1.6 s in all


def _patient(fn):
    for wait in WAITS:
        try:
            return fn()
        except PermissionError:
            time.sleep(wait)
    return fn()


def load(pdir: Path) -> dict:
    """NaN and Infinity are read as null: Python writes them, but they are not JSON, and the bench could not open the project."""
    return json.loads(_patient(lambda: (pdir / "project.json").read_text("utf-8")), parse_constant=lambda _: None)


def save(pdir: Path, p: dict) -> None:
    tmp = pdir / "project.json.tmp"
    tmp.write_text(json.dumps(p, indent=1), "utf-8")
    _patient(lambda: tmp.replace(pdir / "project.json"))
