"""UI audit in Edge: text contrast (WCAG 1.4.3), target size (2.5.8, 24 px), full-page shots.
.venv-cap python -I bench/ui_audit.py <song pid> <shot dir> [tag]"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

PID, SHOTS = sys.argv[1], Path(sys.argv[2]); SHOTS.mkdir(parents=True, exist_ok=True)
TAG = sys.argv[3] if len(sys.argv) > 3 else "before"
JS = r"""
() => {
  const parse = (c) => { const m = c.match(/rgba?\(([^)]+)\)/); if (!m) return null; const v = m[1].split(/[ ,\/]+/).filter(Boolean).map(Number); return [v[0], v[1], v[2], v.length > 3 ? v[3] : 1]; };
  const lum = ([r, g, b]) => { const f = (x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4); }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
  const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
  const bgOf = (el) => {
    for (let e = el; e; e = e.parentElement) {
      const cs = getComputedStyle(e);
      const c = parse(cs.backgroundColor); if (c && c[3] > 0.5) return c.slice(0, 3);
      const g = cs.backgroundImage.match(/rgba?\([^)]+\)/g);
      if (g && g.length) { const cs2 = g.map(parse); return [0, 1, 2].map((i) => cs2.reduce((s, c) => s + c[i], 0) / cs2.length); }
    }
    return [10, 10, 10];
  };
  const out = { contrast: [], targets: [] };
  const seen = new Set();
  for (const el of document.querySelectorAll("body *")) {
    if (el.closest("[hidden]") || el.closest("#transcript")) continue;
    const r = el.getBoundingClientRect(); if (r.width < 2 || r.height < 2) continue;
    const cs = getComputedStyle(el); if (cs.visibility === "hidden" || +cs.opacity === 0) continue;
    const own = [...el.childNodes].filter((n) => n.nodeType === 3 && n.textContent.trim()).map((n) => n.textContent.trim()).join(" ");
    if (own) {
      const fg = parse(cs.color); const bg = bgOf(el);
      const size = parseFloat(cs.fontSize), bold = +cs.fontWeight >= 600;
      const large = size >= 24 || (bold && size >= 18.66);
      const cr = ratio(fg.slice(0, 3).map((v, i) => v * fg[3] + bg[i] * (1 - fg[3])), bg);
      const need = large ? 3 : 4.5;
      const key = `${cs.color}|${bg.map(Math.round)}|${size}`;
      if (cr < need && !seen.has(key)) { seen.add(key); out.contrast.push({ text: own.slice(0, 40), sel: el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.className && typeof el.className === "string" ? "." + el.className.split(" ").join(".") : ""), ratio: +cr.toFixed(2), need, size, fg: cs.color, bg: bg.map(Math.round) }); }
    }
    if (el.matches("button, select, input, [role=slider], a[href]")) {
      if ((r.width < 24 || r.height < 24) && !el.closest(".wavewrap")) out.targets.push({ sel: el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + "." + String(el.className).split(" ").join("."), w: Math.round(r.width), h: Math.round(r.height), label: (el.getAttribute("aria-label") || el.textContent || "").trim().slice(0, 30) });
    }
  }
  return out;
}
"""
with sync_playwright() as pw:
    br = pw.chromium.launch(channel="msedge", headless=True)
    pg = br.new_page(viewport={"width": 1920, "height": 1080})
    pg.goto(f"http://127.0.0.1:8790/#/p/{PID}")
    pg.wait_for_function("(() => { try { return !!(P && A.mixBuf && Object.keys(A.bufs).length === P.rows.length && V3.pads) } catch (e) { return false } })()", timeout=240000, polling=400)
    pg.wait_for_timeout(800)
    res = pg.evaluate(JS)
    pg.screenshot(path=str(SHOTS / f"full_{TAG}.png"), full_page=False)
    pg.evaluate("() => scrollTo(0, 0)")
    pg.screenshot(path=str(SHOTS / f"page_{TAG}.png"), full_page=True)
    br.close()
(SHOTS / f"audit_{TAG}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
print(json.dumps({"contrast_fail": len(res["contrast"]), "small_targets": len(res["targets"])}))
for c in sorted(res["contrast"], key=lambda c: c["ratio"])[:40]:
    print(f"  {c['ratio']:>5}/{c['need']}  {c['size']:>5}px  {c['sel'][:60]:60s} {c['text']}")
for t in res["targets"][:30]:
    print(f"  target {t['w']}x{t['h']}  {t['sel'][:60]:60s} {t['label']}")
