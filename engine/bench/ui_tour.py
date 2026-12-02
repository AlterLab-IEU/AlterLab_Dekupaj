"""UI tour: every screen and state, screenshot + WCAG audit (contrast, 24 px targets) of what is visible.
.venv-cap python -I bench/ui_tour.py <song pid> <film pid> <shot dir> [tag]"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

SONG, FILM, SHOTS = sys.argv[1], sys.argv[2], Path(sys.argv[3]); SHOTS.mkdir(parents=True, exist_ok=True)
TAG = sys.argv[4] if len(sys.argv) > 4 else "a"
AUDIT = (Path(__file__).parent / "ui_audit.py").read_text("utf-8").split('JS = r"""')[1].split('"""')[0]
AUDIT = AUDIT.replace('if (el.closest("[hidden]") || el.closest("#transcript")) continue;',
                      'if (el.closest("[hidden]") || el.closest("#transcript")) continue; { const rr = el.getBoundingClientRect(); if (rr.bottom < 0 || rr.top > innerHeight) continue; }')
out, errs, cons = {}, [], []
READY = "(() => { try { return !!(P && A.mixBuf && Object.keys(A.bufs).length === P.rows.length) } catch (e) { return false } })()"
with sync_playwright() as pw:
    br = pw.chromium.launch(channel="msedge", headless=True)
    pg = br.new_page(viewport={"width": 1920, "height": 1080})
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: cons.append(m.text) if m.type == "error" else None)

    def shot(name, full=False, el=None):
        res = pg.evaluate(AUDIT)
        out[name] = {"contrast": res["contrast"], "targets": res["targets"]}
        if el:
            pg.locator(el).first.screenshot(path=str(SHOTS / f"{TAG}_{name}.png"))
        else:
            pg.screenshot(path=str(SHOTS / f"{TAG}_{name}.png"), full_page=full)

    pg.goto("http://127.0.0.1:8790/#/"); pg.wait_for_timeout(1500)
    shot("home", full=True)
    pg.set_viewport_size({"width": 820, "height": 1100}); pg.wait_for_timeout(400); shot("home_820", full=True)
    pg.set_viewport_size({"width": 1920, "height": 1080})
    pg.goto(f"http://127.0.0.1:8790/#/p/{SONG}"); pg.wait_for_function(READY, timeout=240000, polling=400); pg.wait_for_timeout(1200)
    pg.evaluate("() => { for (const r of P.rows) if (r.group === 'vocals') r.items = []; redraw(); }")
    shot("bench_song")
    pg.click("#exportBtn"); pg.wait_for_timeout(500); shot("export_dialog"); pg.keyboard.press("Escape"); pg.wait_for_timeout(300)
    pg.evaluate("document.querySelector('.row[data-row=\"v_lead\"]').scrollIntoView({block: 'start'})"); pg.wait_for_timeout(300)
    pg.click('.row[data-row="v_lead"] button.fxk'); pg.wait_for_timeout(500); shot("fx_strip")
    pg.click('.row[data-row="v_lead"] button.fxk'); pg.wait_for_timeout(300)
    pg.evaluate("document.querySelector('.row[data-row=\"i_synth\"]').scrollIntoView({block: 'start'})"); pg.wait_for_timeout(300)
    b = pg.evaluate("(() => { const r = document.querySelector('canvas.wave[data-row=\"i_synth\"]').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
    pg.keyboard.down("Shift"); pg.mouse.move(b[0] + b[2] * 0.4, b[1] + 10); pg.mouse.down(); pg.mouse.move(b[0] + b[2] * 0.55, b[1] + b[3] - 10, steps=8); pg.mouse.up(); pg.keyboard.up("Shift")
    pg.wait_for_timeout(400); shot("move_menu"); pg.keyboard.press("Escape"); pg.wait_for_timeout(300)
    pg.click("#specBtn"); pg.wait_for_timeout(4000); shot("spec_view"); pg.click("#specBtn"); pg.wait_for_timeout(300)
    pg.evaluate("() => scrollTo(0, 0)")
    pg.fill("#q", "snare"); pg.wait_for_timeout(1200); shot("search_hits"); pg.keyboard.press("Escape"); pg.fill("#q", "")
    boxes = pg.locator(".ctl .name input[type=checkbox]")
    boxes.nth(3).check(); boxes.nth(4).check(); pg.wait_for_timeout(300)
    pg.evaluate("() => scrollTo(0, 0)"); shot("merge_ready")
    boxes.nth(3).uncheck(); boxes.nth(4).uncheck()
    pg.set_viewport_size({"width": 820, "height": 1100}); pg.wait_for_timeout(600); pg.evaluate("() => scrollTo(0, 0)"); shot("bench_820", full=True)
    pg.set_viewport_size({"width": 1920, "height": 1080})
    pg.goto(f"http://127.0.0.1:8790/#/p/{FILM}"); pg.wait_for_function(READY, timeout=240000, polling=400); pg.wait_for_timeout(1500)
    shot("bench_film")
    br.close()
summary = {k: [len(v["contrast"]), len(v["targets"])] for k, v in out.items()}
(SHOTS / f"{TAG}_tour.json").write_text(json.dumps({"summary": summary, "states": out, "errors": errs[:10], "console": cons[:10]}, indent=1, ensure_ascii=False), "utf-8")
print(json.dumps({"summary": summary, "errors": errs[:5], "console": cons[:5]}, indent=1))
for k, v in out.items():
    for c in v["contrast"][:8]:
        print(f"{k:14s} contrast {c['ratio']}/{c['need']} {c['size']}px {c['sel'][:50]} {c['text'][:30]}")
    for t in v["targets"][:8]:
        print(f"{k:14s} target {t['w']}x{t['h']} {t['sel'][:50]} {t['label'][:30]}")
