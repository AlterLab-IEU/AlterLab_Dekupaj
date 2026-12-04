"""Release text that engine/tests/test_versions.py does not cover: the notes' headline, the download page, the bench's file list."""
import json
import re

from conftest import ENGINE

REPO = ENGINE.parent
VERSION = (ENGINE / "VERSION").read_text("utf-8").strip()


def test_release_notes_are_for_this_version():
    assert f"DEKUPAJ {VERSION}" in (REPO / ".github" / "release-notes.md").read_text("utf-8").splitlines()[0]


def test_download_page_fallback_version():
    m = re.search(r'id="relVer">([^<]+)<', (REPO / "docs" / "index.html").read_text("utf-8"))
    assert m and m.group(1) == VERSION


def test_every_local_file_the_website_asks_for_exists():
    docs = REPO / "docs"
    page = (docs / "index.html").read_text("utf-8")
    refs = re.findall(r'(?:src|href)="([^"#:]+?)(?:\?[^"]*)?"', page) + re.findall(r"url\(['\"]?([^'\"):]+)['\"]?\)", (docs / "site.css").read_text("utf-8"))
    assert "site.css" in refs and "site.js" in refs
    for ref in refs:
        assert (docs / ref).is_file(), ref
    demo = json.loads(re.search(r'<script type="application/json" id="demoData">(.*?)</script>', page, re.S).group(1))
    files = [row["file"] for mode in demo.values() for row in mode["rows"]]
    assert files and sorted(files) == sorted(f.name for f in (docs / "demo").iterdir())  # every stem is played, and none is missing


def test_every_picture_in_the_readme_exists():
    pictures = re.findall(r'<img src="([^":]+)"', (REPO / "README.md").read_text("utf-8"))
    assert pictures
    for ref in pictures:
        assert (REPO / ref).is_file(), ref


def test_every_local_file_the_bench_asks_for_exists():
    web = ENGINE / "web"
    for ref in re.findall(r'(?:src|href)="([^"#:]+?)(?:\?[^"]*)?"', (web / "index.html").read_text("utf-8")):
        assert (web / ref.lstrip("/")).exists(), ref
    for js, name in (("fx.js", "fx-worklet.js"), ("tools.js", "SignalsmithStretch.mjs")):  # loaded from script, without ?v=
        assert name in (web / js).read_text("utf-8") and (web / name).exists(), name
