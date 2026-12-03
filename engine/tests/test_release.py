"""Release text that engine/tests/test_versions.py does not cover: the notes' headline, the download page, the bench's file list."""
import re

import pytest

from conftest import ENGINE

REPO = ENGINE.parent
VERSION = (ENGINE / "VERSION").read_text("utf-8").strip()


def test_release_notes_are_for_this_version():
    assert f"DEKUPAJ {VERSION}" in (REPO / ".github" / "release-notes.md").read_text("utf-8").splitlines()[0]


@pytest.mark.xfail(strict=True, reason="docs/index.html:43 shows 3.3.0 until (and unless) the GitHub API answers")
def test_download_page_fallback_version():
    m = re.search(r'id="relVer">([^<]+)<', (REPO / "docs" / "index.html").read_text("utf-8"))
    assert m and m.group(1) == VERSION


def test_every_local_file_the_bench_asks_for_exists():
    web = ENGINE / "web"
    for ref in re.findall(r'(?:src|href)="([^"#:]+?)(?:\?[^"]*)?"', (web / "index.html").read_text("utf-8")):
        assert (web / ref.lstrip("/")).exists(), ref
    for js, name in (("fx.js", "fx-worklet.js"), ("tools.js", "SignalsmithStretch.mjs")):  # loaded from script, without ?v=
        assert name in (web / js).read_text("utf-8") and (web / name).exists(), name
