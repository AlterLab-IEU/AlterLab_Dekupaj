"""The timecode the bench shows is the timecode the exports write: web/app.js against dekupaj/bwf.py, in Chromium."""
import pytest

from dekupaj import bwf

pytest.importorskip("playwright.sync_api")

STARTS = ["00:00:00:00", "01:00:00:00", "00:59:59:23", "10:00:00:00", "01:00:00;00", "00:09:59;28"]
RATES = [23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0]
TIMES = [0.0, 0.02, 0.5, 1.0, 59.94, 60.0, 60.06, 599.99, 600.0, 3599.97, 3600.0, 3603.6, 5400.5, 7200.123, 10800.0]

SHOW = """
(cases) => cases.map(([fps, start, t]) => {
  FPS = fps; TC0 = tcToSec(start, fps); DROP = isDrop(start, fps);
  return [TC0, tc(t)];
})
"""


def test_the_bench_and_the_exports_agree_on_timecode(browser, url):
    page = browser.new_page()
    page.goto(url)
    page.wait_for_function("typeof tcToSec === 'function'")
    cases = [(fps, start, t) for fps in RATES for start in STARTS for t in TIMES]
    shown = page.evaluate(SHOW, cases)
    page.close()
    wrong = []
    for (fps, start, t), (tc0, text) in zip(cases, shown):
        s0 = bwf.tc_to_seconds(start, fps)
        want = bwf.seconds_to_tc(s0 + t, fps, bwf.is_drop(start, fps))
        if abs(tc0 - s0) > 1e-9 or text != want:
            wrong.append((fps, start, t, text, want))
    assert wrong == []


def test_the_bench_reads_a_23_976_hour_as_an_hour(browser, url):
    page = browser.new_page()
    page.goto(url)
    page.wait_for_function("typeof tcToSec === 'function'")
    out = page.evaluate("() => { FPS = 23.976; TC0 = tcToSec('01:00:00:00', FPS); DROP = false; return [tc(0), tc(3603.6)]; }")
    page.close()
    assert out == ["01:00:00:00", "02:00:00:00"]
