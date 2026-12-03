"""Every place a release writes its version says the same thing. A bump touches all of these:
engine/VERSION, desktop/package.json, desktop/package-lock.json (two fields) and the ?v= on the bench's own files."""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VERSION = (REPO / "engine" / "VERSION").read_text("utf-8").strip()


def test_version_is_a_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", VERSION)


def test_desktop_app_has_the_engine_version():
    assert json.loads((REPO / "desktop" / "package.json").read_text("utf-8"))["version"] == VERSION


def test_lock_file_has_the_engine_version():
    lock = json.loads((REPO / "desktop" / "package-lock.json").read_text("utf-8"))
    assert (lock["version"], lock["packages"][""]["version"]) == (VERSION, VERSION)


def test_bench_asks_for_its_files_by_this_version():
    """index.html loads style and scripts with ?v=<version> so an updated engine is not shown from the browser's cache."""
    html = (REPO / "engine" / "web" / "index.html").read_text("utf-8")
    stamps = re.findall(r'(?:src|href)="([\w.-]+\.(?:js|css))\?v=([^"]+)"', html)
    assert stamps and {v for _, v in stamps} == {VERSION}
    unstamped = [f for f in re.findall(r'(?:src|href)="([\w.-]+\.(?:js|css))"', html)]
    assert unstamped == []
