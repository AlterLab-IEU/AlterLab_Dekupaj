"""v3.3 library checks. .venv-cap python -I bench/test_v33_ui.py"""
import json
import sys
import urllib.request

from playwright.sync_api import sync_playwright

API = json.loads(urllib.request.urlopen("http://127.0.0.1:8790/api/projects").read())
res, errs = [], []


def ok(name, cond, info=""):
    res.append((name, bool(cond), info))


with sync_playwright() as pw:
    br = pw.chromium.launch(channel="msedge", headless=True)
    pg = br.new_page(viewport={"width": 1440, "height": 1000})
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto("http://127.0.0.1:8790/#/"); pg.wait_for_timeout(2500)
    n = pg.locator("#plist li.prow").count()
    ok("all rows drawn", n == len(API), f"{n}/{len(API)}")
    ok("no old-style rows", pg.locator("#plist > li:not([class])").count() == 0)
    ok("api has mode+peaks", all("mode" in p and "peaks" in p for p in API))
    ok("numbered 01", pg.locator("#plist li.prow .pn").first.inner_text() == "01")
    waves = pg.evaluate("[...document.querySelectorAll('#plist .pwave')].filter(c => { const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data; for (let i=3;i<d.length;i+=4) if (d[i]) return true; return false; }).length")
    ready = sum(1 for p in API if p.get("peaks"))
    ok("peak strips drawn", waves >= ready, f"{waves}/{ready}")
    songs = sum(1 for p in API if p.get("status") == "ready" and p.get("mode") == "song")
    pg.click("#libBar button:has-text('song')"); pg.wait_for_timeout(200)
    ok("song filter", pg.locator("#plist li.prow").count() == songs, f"{pg.locator('#plist li.prow').count()}/{songs}")
    ok("song key pressed", pg.get_attribute("#libBar button:has-text('song')", "aria-pressed") == "true")
    pg.click("#libBar button:has-text('all')"); pg.wait_for_timeout(200)
    name = next(p["name"] for p in API if p.get("status") == "ready")
    pg.fill("#libQ", name[:6]); pg.wait_for_timeout(200)
    shown = pg.locator("#plist li.prow").count()
    ok("name filter", 0 < shown <= sum(1 for p in API if name[:6].lower() in p["name"].lower()), str(shown))
    ok("filter keeps focus", pg.evaluate("document.activeElement.id") == "libQ")
    pg.fill("#libQ", "zzzz-none"); pg.wait_for_timeout(200)
    ok("no-match message", "No project matches" in pg.inner_text("#plist"))
    pg.fill("#libQ", ""); pg.wait_for_timeout(200)
    failed = [p for p in API if p.get("status") == "error"]
    if failed:
        d = pg.locator("#plist details.perr").first
        ok("error folded", d.get_attribute("open") is None and d.locator("pre").is_visible() is False)
        d.locator("summary").click(); pg.wait_for_timeout(150)
        ok("error opens", d.locator("pre").is_visible())
        ok("error summary short", len(d.locator("summary").inner_text()) < 200)
    pg.click("#plist li.prow a >> nth=0"); pg.wait_for_timeout(1500)
    ok("row opens bench", "#/p/" in pg.url and not pg.is_visible("#projects"))
    pg.go_back(); pg.wait_for_timeout(1500)
    ok("back redraws list", pg.locator("#plist li.prow").count() == len(API))
    pg.set_viewport_size({"width": 820, "height": 1000}); pg.wait_for_timeout(300)
    ok("narrow hides strips", not pg.locator("#plist .pwave").first.is_visible())
    ok("narrow no h-scroll", pg.evaluate("document.documentElement.scrollWidth <= innerWidth"))
    br.close()
ok("no page errors", not errs, "; ".join(errs[:3]))
for name, good, info in res:
    print(("PASS" if good else "FAIL"), name, info)
print(f"{sum(g for _, g, _ in res)}/{len(res)}")
sys.exit(0 if all(g for _, g, _ in res) else 1)
