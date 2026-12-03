"""The bench in Chromium against the real engine API (no models, no worker): row layout and the library list."""
import os

import pytest

from conftest import make_project
from dekupaj import pipeline

pytest.importorskip("playwright.sync_api")

OVERLAPS = """
() => [...document.querySelectorAll('.row')].filter((row) => row.querySelector('.ctl') && row.querySelector('.wavewrap')).map((row) => {
  const cell = row.querySelector('.ctl').getBoundingClientRect(), wave = row.querySelector('.wavewrap').getBoundingClientRect();
  let right = cell.right;
  for (const el of row.querySelector('.ctl').querySelectorAll('*')) { const r = el.getBoundingClientRect(); if (r.width && r.height) right = Math.max(right, r.right); }
  return { name: row.querySelector('.name input[type=text]').value, over: Math.round(right - wave.left) };
}).filter((r) => r.over > 0)
"""


def set_project(pdir, **change):
    p = pipeline.load(pdir)
    p.update(change)
    pipeline.save(pdir, p)
    return pdir


@pytest.mark.parametrize("width", [900, 800, 1280, 1728])
@pytest.mark.parametrize("mode", ["film", "song"])
def test_row_controls_stay_beside_the_waveform(browser, live, width, mode):
    """900 px is the desktop window's minimum width. The name field used to widen the control cell over the waveform there."""
    server, url = live
    pdir = make_project(server.PROJECTS, mode=mode)
    page = browser.new_page(viewport={"width": width, "height": 900})
    page.goto(f"{url}#/p/{pdir.name}")
    page.wait_for_selector(".row .wavewrap")
    rows, over = page.locator(".row .ctl").count(), page.evaluate(OVERLAPS)
    page.close()
    assert rows == 4 and over == []


def library(server):
    failed = set_project(make_project(server.PROJECTS, pid="20260101-000001-aaaaaa", name="Failed Film.mov", status="error"),
                         error="Traceback (most recent call last):\n  File x\nRuntimeError: boom", stage="Separating")
    busy = set_project(make_project(server.PROJECTS, pid="20260101-000002-bbbbbb", name="Busy Film.mov", status="processing"),
                       pid=os.getpid(), stage="Separating", progress=0.25)
    ready = make_project(server.PROJECTS, pid="20260101-000003-cccccc", name="Ready Film.mov")
    return failed, busy, ready


STATE = """
() => ({
  tags: [...document.querySelectorAll('#plist li.prow')].map((li) => `${li.dataset.id.slice(-6)}:${li._tag}`).sort(),
  open: document.querySelector('#plist li.k-failed details').open,
  focus: document.activeElement.textContent,
  filter: document.querySelector('#libQ').value,
  busy: (document.querySelector('#plist li.k-busy .meta') || {}).textContent,
  bar: (document.querySelector('#plist li.k-busy .bar i') || { style: {} }).style.width,
})
"""


def test_the_library_list_is_updated_in_place_while_a_job_runs(browser, live):
    """The list is polled once a second while a job runs. It used to be rebuilt each time: focus was lost, an open error
    closed, and the filter keys were replaced under the pointer."""
    server, url = live
    failed, busy, ready = library(server)
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.goto(url)
    page.wait_for_selector("#plist li.k-busy")
    page.fill("#libQ", "film")
    page.click("#plist li.k-failed details summary")
    page.focus("#plist li.k-failed button.orange")  # retry
    page.evaluate("() => { document.querySelectorAll('#plist li.prow').forEach((li, i) => { li._tag = i; }); document.querySelector('#libBar button[data-k=all]')._tag = 'all'; }")
    before = page.evaluate(STATE)
    assert before["open"] and before["focus"] == "retry" and "25%" in before["busy"]

    set_project(busy, progress=0.5, stage="Naming sounds")
    page.wait_for_function("() => document.querySelector('#plist li.k-busy .meta').textContent.includes('50%')")
    page.wait_for_timeout(1300)  # one more poll
    after = page.evaluate(STATE)
    assert after == before | {"busy": after["busy"], "bar": "50%"} and "Naming sounds" in after["busy"]
    assert page.evaluate("() => document.querySelector('#libBar button[data-k=all]')._tag") == "all"

    set_project(busy, status="ready", stage="Ready", progress=1.0)  # the job ends: that row is redrawn, the others stay
    page.wait_for_selector("#plist li.k-busy", state="detached")
    done = page.evaluate("() => ({ tags: [...document.querySelectorAll('#plist li.prow')].map((li) => `${li.dataset.id.slice(-6)}:${li._tag}`).sort(),"
                         " open: document.querySelector('#plist li.k-failed details').open, focus: document.activeElement.textContent })")
    page.close()
    assert done["open"] and done["focus"] == "retry"
    assert done["tags"] == sorted(t if not t.startswith("bbbbbb") else "bbbbbb:undefined" for t in before["tags"])


def test_an_upload_stays_on_screen_while_another_job_runs(browser, live):
    """The once-a-second redraw used to wipe the row of a file that was still uploading."""
    server, url = live
    library(server)
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    held = []
    page.route("**/api/projects?*", lambda route: held.append(route) if route.request.method == "POST" else route.continue_())
    page.goto(url)
    page.wait_for_selector("#plist li.k-busy")
    page.set_input_files("#file", {"name": "A long take.wav", "mimeType": "audio/wav", "buffer": b"RIFF" + bytes(2000)})
    page.wait_for_selector("#plist li.uploading")
    page.wait_for_timeout(2300)  # two polls
    row = page.locator("#plist li.uploading")
    assert row.count() == 1 and "A long take.wav" in row.inner_text() and page.locator("#plist li.prow").count() == 3
    assert len(held) == 1
    held[0].fulfill(status=500, body="{}", content_type="application/json")
    page.wait_for_function("() => document.querySelector('#plist li.uploading .meta').textContent.includes('Upload failed')")
    page.close()
    assert list(server.PROJECTS.iterdir()).__len__() == 3  # nothing reached the engine
