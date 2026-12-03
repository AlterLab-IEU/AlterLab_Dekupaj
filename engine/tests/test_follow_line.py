"""The playing transcript line is followed inside the side panel and the page never moves.

Runs the real bench page from engine/web in Chromium with no engine behind it (the `url` and `browser` fixtures in conftest.py).
"""
import pytest

pytest.importorskip("playwright.sync_api")

LINES = 80
SIZES = [(2560, 1300), (1728, 1084), (1440, 860), (1280, 720), (800, 700)]

SETUP = """
({ video, lines }) => {
  document.querySelector('#projects').hidden = true;
  document.querySelector('#bench').hidden = false;
  if (video) { const v = document.querySelector('#pic'); v.hidden = false; v.style.aspectRatio = '16 / 9'; }
  document.querySelector('#transcript').innerHTML = Array.from({ length: lines }, (_, i) =>
    `<li data-line="${i}"><button><span class="who">A</span><span class="when">0:${i}</span>line ${i} of the transcript</button></li>`).join('');
  document.querySelector('#groups').innerHTML = '<div style="height:2400px"></div>';
  window.scrollTo(0, 0);
}
"""

STEP = """
async (lines) => {
  const frame = () => new Promise((r) => requestAnimationFrame(r));
  const out = [];
  for (let i = 0; i < lines; i++) {
    const li = document.querySelector(`#transcript li[data-line="${i}"]`);
    followLine(li); await frame();
    const r = li.getBoundingClientRect();
    const box = [li.closest('.transcript'), li.closest('.side')].find((el) => el.scrollHeight > el.clientHeight + 1);
    out.push({ i, pageY: scrollY, shown: r.top >= 0 && r.bottom <= innerHeight,
               atEnd: !box || box.scrollTop >= box.scrollHeight - box.clientHeight - 1 });
  }
  return out;
}
"""


def bench(browser, url, size, video):
    # reduced motion: followLine then scrolls at once, so each step can be measured on the next frame
    ctx = browser.new_context(viewport={"width": size[0], "height": size[1]}, reduced_motion="reduce")
    page = ctx.new_page()
    page.goto(url)
    page.wait_for_function("typeof followLine === 'function'")
    page.evaluate(SETUP, {"video": video, "lines": LINES})
    return ctx, page


@pytest.mark.parametrize("video", [True, False], ids=["video", "audio"])
@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_line_is_followed_without_moving_the_page(browser, url, size, video):
    ctx, page = bench(browser, url, size, video)
    steps = page.evaluate(STEP, LINES)
    ctx.close()
    assert [s["i"] for s in steps if s["pageY"] != 0] == [], "the page scrolled"
    # a line may be out of the window only when the list cannot scroll any further
    assert [s["i"] for s in steps if not s["shown"] and not s["atEnd"]] == [], "the playing line left the window"


def test_a_wheel_in_the_panel_pauses_following(browser, url):
    ctx, page = bench(browser, url, (1728, 1084), True)
    moved = page.evaluate("""() => {
      const box = document.querySelector('#transcript');
      document.querySelector('.side').dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: 40 }));
      const before = box.scrollTop;
      followLine(document.querySelector('#transcript li[data-line="60"]'));
      return box.scrollTop - before;
    }""")
    ctx.close()
    assert moved == 0
