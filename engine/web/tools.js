/* DEKUPAJ tools deck (loaded before app.js; everything here is called once app.js has loaded):
   ISOLATE — type a sound or point at an example, it becomes its own row (AudioSep; SAM Audio when access is granted)
   VIEW    — waveform / spectrogram; Shift-drag on a spectrogram draws a time x frequency box to move
   PRACTICE (songs) — chord + bar LCDs, chord lane, click, A–B loop, speed and key (Signalsmith Stretch, live) */
const PR = { rate: 1, key: 0, loop: false, a: 0, b: 0, click: false, info: null, nextClick: 0 };
const F_LO = 30, F_HI = 20000;
const yToHz = (y) => F_LO * Math.pow(F_HI / F_LO, 1 - y);
const hzTxt = (f) => (f >= 1000 ? `${(f / 1000).toFixed(f >= 10000 ? 0 : 1)}k` : `${Math.round(f)}`);
const toolMsg = (t) => { const m = $("#toolMsg"); if (m) m.textContent = t || ""; };

/* ---------------- open / refresh ---------------- */
function toolsOpen(p) {
  A.specVer = (A.specVer || 0) + 1; A.specImgs = {};
  if (A.toolsPid !== p.id) { A.toolsPid = p.id; toolMsg(""); PR.a = PR.b = 0; PR.loop = false; }
  $("#groups").classList.toggle("specmode", !!S.spec);
  $("#specBtn").setAttribute("aria-pressed", String(!!S.spec));
  const sel = $("#isoRow"), keep = sel.value;
  sel.replaceChildren(...GROUPS.map(([g, label]) => { const rs = p.rows.filter((r) => r.group === g); return rs.length ? h("optgroup", { label }, ...rs.map((r) => h("option", { value: r.id }, r.name))) : null; }));
  const pref = p.rows.find((r) => r.id === keep) || p.rows.find((r) => /UNSURE|BED|OTHER/.test(r.name)) || p.rows[0];
  if (pref) sel.value = pref.id;
  const song = p.mode === "song";
  $("#practiceMod").hidden = !song; $("#chordlane").hidden = !song;
  if (song) practiceLoad(p); else { PR.info = null; PR.rate = 1; PR.key = 0; PR.loop = false; routeMaster(); }
}

/* ---------------- isolate ---------------- */
async function isolate(body, label) {
  const go = $("#isoGo"); go.disabled = true; toolMsg(`isolating ${label}…`);
  try {
    const np = await api(`/api/projects/${P.id}/extract`, { method: "POST", body: JSON.stringify(body) });
    const added = np.undo && np.undo.added;
    await reloadKeepingView(np);
    toolMsg(added ? `new row: ${np.rows.find((r) => r.id === added).name} — undo puts it back` : "done");
  } catch (e) { toolMsg(e.message); }
  go.disabled = false;
}
$("#isoGo").addEventListener("click", () => { const t = $("#isoText").value.trim(); if (!t) { $("#isoText").focus(); return; } isolate({ text: t, row: $("#isoRow").value }, `“${t}”`); });
$("#isoText").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); $("#isoGo").click(); } e.stopPropagation(); });

/* ---------------- spectral view ---------------- */
$("#specBtn").addEventListener("click", (e) => {
  S.spec = !S.spec; e.currentTarget.setAttribute("aria-pressed", String(S.spec)); saveState();
  $("#groups").classList.toggle("specmode", S.spec); redraw();
});
let specRedraw = 0;
function specImg(r) {
  A.specImgs ||= {};
  let im = A.specImgs[r.id];
  if (!im) {
    im = new Image(); im.decoding = "async";
    im.onload = () => { cancelAnimationFrame(specRedraw); specRedraw = requestAnimationFrame(redraw); };
    im.src = `/api/projects/${P.id}/spec/${r.id}.png?v=${A.specVer}-${r.level}`;
    A.specImgs[r.id] = im;
  }
  return im.complete && im.naturalWidth ? im : null;
}
/** Spectrogram in place of the waveform: grey picture tinted with the group colour, added over the screen. */
function drawSpec(ctx, w, hh, dpr, r, col) {
  if (!S.spec) return false;
  const im = specImg(r); if (!im) return false;
  const off = (A.specOff ||= document.createElement("canvas"));
  if (off.width !== w || off.height !== hh) { off.width = w; off.height = hh; }
  const o = off.getContext("2d");
  o.globalCompositeOperation = "source-over"; o.imageSmoothingEnabled = true; o.clearRect(0, 0, w, hh);
  const sx = (V.t0 / P.duration) * im.naturalWidth, sw = Math.max(1, (V.dur / P.duration) * im.naturalWidth);
  o.drawImage(im, sx, 0, sw, im.naturalHeight, 0, 0, w, hh);
  o.globalCompositeOperation = "multiply"; o.fillStyle = col; o.fillRect(0, 0, w, hh);
  ctx.globalCompositeOperation = "lighter"; ctx.drawImage(off, 0, 0); ctx.globalCompositeOperation = "source-over";
  ctx.font = `${9 * dpr}px JBM, monospace`;
  for (const f of [100, 1000, 10000]) {
    const y = Math.round((1 - Math.log(f / F_LO) / Math.log(F_HI / F_LO)) * hh);
    ctx.fillStyle = "rgba(255,255,255,.09)"; ctx.fillRect(0, y, w, 1);
    ctx.fillStyle = "rgba(255,255,255,.38)"; ctx.fillText(hzTxt(f), 4 * dpr, y - 3 * dpr);
  }
  return true;
}

/* ---------------- Shift-drag: region (waveform) or box (spectrogram) ---------------- */
function paintRegion(e, canvas, r) {
  e.preventDefault();
  const wrap = canvas.parentElement, b = canvas.getBoundingClientRect(), spec = !!(S.spec && specImg(r));
  const tAt = (x) => V.t0 + ((Math.min(b.right, Math.max(b.left, x)) - b.left) / b.width) * V.dur;
  const yAt = (y) => Math.min(1, Math.max(0, (y - b.top) / b.height));
  const reg = h("div", { class: spec ? "selreg box" : "selreg" }); wrap.append(reg);
  const t0 = tAt(e.clientX), y0 = yAt(e.clientY); let t1 = t0, y1 = y0;
  const draw = () => {
    const a = Math.min(t0, t1), z = Math.max(t0, t1);
    reg.style.left = `${((a - V.t0) / V.dur) * 100}%`; reg.style.width = `${((z - a) / V.dur) * 100}%`;
    if (spec) { reg.style.top = `${Math.min(y0, y1) * 100}%`; reg.style.height = `${Math.abs(y1 - y0) * 100}%`; }
  };
  const mv = (ev) => { t1 = tAt(ev.clientX); y1 = yAt(ev.clientY); draw(); };
  const up = (ev) => {
    window.removeEventListener("mousemove", mv); window.removeEventListener("mouseup", up);
    canvas.dataset.painted = "1";
    const a = Math.min(t0, t1), z = Math.max(t0, t1);
    const fHi = yToHz(Math.min(y0, y1)), fLo = yToHz(Math.max(y0, y1));
    if (z - a < 0.02 || (spec && fHi / fLo < 1.05)) { reg.remove(); return; }
    const others = P.rows.filter((x) => x.id !== r.id);
    const sel = h("select", { class: "screen-input", "aria-label": "Move to row" },
      ...GROUPS.map(([g, label]) => { const rs = others.filter((x) => x.group === g); return rs.length ? h("optgroup", { label }, ...rs.map((x) => h("option", { value: x.id }, x.name))) : null; }));
    const close = () => { menu.remove(); reg.remove(); document.removeEventListener("keydown", esc); };
    const esc = (k) => { if (k.key === "Escape") close(); };
    const call = async (path, body) => { try { const np = await api(`/api/projects/${P.id}/${path}`, { method: "POST", body: JSON.stringify(body) }); close(); await reloadKeepingView(np); } catch (err) { alert(err.message); } };
    const go = () => call(spec ? "specmove" : "move", spec ? { from: r.id, to: sel.value, t0: a, t1: z, f0: fLo, f1: fHi } : { from: r.id, to: sel.value, t0: a, t1: z });
    const like = () => { close(); isolate({ row: r.id, example: { row: r.id, t0: a, t1: z } }, `sounds like ${tc(a)}`); };
    const loop = () => { close(); PR.a = a; PR.b = z; PR.loop = true; practiceUI(); play(a); };
    const what = spec ? `${hzTxt(fLo)}–${hzTxt(fHi)} Hz · ` : "";
    const menu = h("div", { class: "movemenu", role: "dialog", "aria-label": "Region" },
      h("span", { class: "engrave" }, `${what}${tc(a)} – ${tc(z)} of ${r.name}`),
      h("div", { class: "mm-row" }, h("span", { class: "mm-k" }, "move to"), sel),
      h("menu", {},
        h("button", { class: "key", onclick: close }, h("span", {}, "cancel")),
        P.mode === "song" ? h("button", { class: "key", onclick: loop, title: "Loop this region" }, h("i", { class: "led" }), h("span", {}, "loop")) : null,
        z - a >= 0.2 ? h("button", { class: "key", onclick: like, title: "Find every sound like this one in the row and give it its own row" }, h("i", { class: "led" }), h("span", {}, "like this")) : null,
        h("button", { class: "key orange", onclick: go }, h("i", { class: "led" }), h("span", {}, "move"))));
    menu.style.left = `${Math.min(window.innerWidth - 380, ev.clientX)}px`; menu.style.top = `${Math.min(window.innerHeight - 180, ev.clientY + 12)}px`;
    document.body.append(menu); sel.focus(); document.addEventListener("keydown", esc);
  };
  window.addEventListener("mousemove", mv); window.addEventListener("mouseup", up); draw();
}

/* ---------------- practice deck ---------------- */
async function practiceLoad(p) {
  PR.info = null; practiceUI();
  try { PR.info = await api(`/api/projects/${p.id}/practice`); } catch (e) { toolMsg(e.message); }
  if (P && P.id === p.id) { practiceUI(); redraw(); }
}
function practiceUI() {
  const k = $("#prKnobs");
  if (k && !k.childElementCount) {
    k.append(
      knob({ min: 50, max: 150, step: 5, value: Math.round(PR.rate * 100), label: "Speed (keeps the key)", lbl: "speed", cap: "orange", small: true, fmt: (v) => `${v}%`,
        onChange: (v) => { PR.rate = v / 100; practiceChanged(); } }),
      knob({ min: -6, max: 6, step: 1, value: PR.key, label: "Key (semitones)", lbl: "key", cap: "dark", small: true, fmt: (v) => `${v > 0 ? "+" : ""}${v} st`,
        onChange: (v) => { PR.key = v; practiceChanged(); } }));
  }
  $("#prClick").setAttribute("aria-pressed", String(PR.click));
  $("#prLoop").setAttribute("aria-pressed", String(PR.loop));
  $("#prLoopInfo").textContent = PR.b > PR.a ? `${tc(PR.a)} → ${tc(PR.b)}` : "set A and B";
  const bpm = PR.info && PR.info.bpm;
  $("#prBpm").textContent = bpm ? `${(bpm * PR.rate).toFixed(1)} bpm` : "– bpm";
}
async function practiceChanged() {
  const live = A.playing; await routeMaster(); practiceUI();
  if (live) play(pos());
}
$("#prClick").addEventListener("click", () => { PR.click = !PR.click; practiceUI(); });
$("#prLoop").addEventListener("click", () => { PR.loop = !PR.loop && PR.b > PR.a; practiceUI(); });
$("#prA").addEventListener("click", () => { PR.a = pos(); if (PR.b <= PR.a) PR.b = Math.min(P.duration, PR.a + 4); practiceUI(); redraw(); });
$("#prB").addEventListener("click", () => { PR.b = pos(); if (PR.b > PR.a) PR.loop = true; practiceUI(); redraw(); });

/** Live tempo without a key change: sources play at the speed (tape), a Signalsmith Stretch node on the master moves
    the pitch back (−12·log2 speed) plus the chosen key. Neutral settings take the node out of the path. */
async function routeMaster() {
  if (!A.ctx) return;
  const active = Math.abs(PR.rate - 1) > 1e-3 || PR.key !== 0;
  if (active && !A.stretch) {
    try { const mod = await import("./SignalsmithStretch.mjs"); A.stretch = await mod.default(A.ctx); A.stretch.start(); }
    catch (e) { toolMsg(`speed/key preview unavailable: ${e.message}`); return; }
  }
  try { A.master.disconnect(A.ctx.destination); } catch { /* not connected */ }
  if (A.stretch) { try { A.master.disconnect(A.stretch); } catch { /* not connected */ } }
  if (active) {
    A.master.connect(A.stretch); A.stretch.connect(A.ctx.destination);
    A.stretch.schedule({ semitones: PR.key - 12 * Math.log2(PR.rate), tonalityHz: 8000 });
  } else A.master.connect(A.ctx.destination);
}
function blip(when, accent) {
  const o = A.ctx.createOscillator(), g = A.ctx.createGain();
  o.frequency.value = accent ? 1760 : 1175; o.type = "square";
  g.gain.setValueAtTime(0, when); g.gain.linearRampToValueAtTime(accent ? 0.22 : 0.13, when + 0.002); g.gain.exponentialRampToValueAtTime(0.0001, when + 0.05);
  o.connect(g).connect(A.ctx.destination); o.start(when); o.stop(when + 0.06);
}
/** Called every frame while playing: loop, click look-ahead, chord / bar readouts. Returns true when it restarted playback. */
function toolsTick(t) {
  if (P.mode !== "song") return false;
  if (PR.loop && PR.b > PR.a && t >= PR.b) { play(PR.a); return true; }
  const info = PR.info; if (!info || !info.beats.length) return false;
  if (PR.click) {
    if (PR.nextClick > t + 1 || PR.nextClick < t - 0.1) PR.nextClick = t;
    const ahead = t + 0.15 * PR.rate, down = new Set(info.downbeats);
    for (const bt of info.beats) if (bt >= PR.nextClick && bt < ahead) { blip(A.ctx.currentTime + (bt - t) / PR.rate, down.has(bt)); PR.nextClick = bt + 1e-3; }
  }
  const ch = info.chords.findIndex((c) => c.t0 <= t && t < c.t1);
  if (ch >= 0) { $("#chordNow").textContent = info.chords[ch].name; $("#chordNext").textContent = info.chords[ch + 1] ? `next ${info.chords[ch + 1].name}` : ""; }
  let bar = 0; for (const d of info.downbeats) { if (d <= t + 1e-3) bar++; else break; }
  const lastDown = info.downbeats[Math.max(0, bar - 1)] ?? 0;
  const beat = info.beats.filter((b) => b >= lastDown - 1e-3 && b <= t + 1e-3).length;
  $("#barNow").textContent = `${String(Math.max(1, bar)).padStart(3, " ")}.${Math.max(1, beat)}`;
  return false;
}
/** Chord lane under the ruler + bar lines and the loop on every row. */
function drawPractice() {
  const lane = $("#chordlane"); if (!lane || lane.hidden || !P) return;
  const ru = $("#ruler"); lane.style.marginLeft = ru.style.marginLeft; lane.style.width = ru.style.width;  // over the waveform column
  const [ctx, w, hh, dpr] = fit(lane);
  ctx.fillStyle = "#060606"; ctx.fillRect(0, 0, w, hh);
  const info = PR.info; if (!info) return;
  ctx.font = `600 ${11 * dpr}px JBM, monospace`; ctx.textBaseline = "middle";
  for (const c of info.chords) {
    if (c.t1 < V.t0 || c.t0 > V.t0 + V.dur || c.name === "N") continue;
    const x0 = tx(c.t0, w), x1 = tx(c.t1, w);
    ctx.fillStyle = "rgba(255,176,32,.10)"; ctx.fillRect(x0 + 1, 2 * dpr, Math.max(1, x1 - x0 - 2), hh - 4 * dpr);
    ctx.fillStyle = "#FFB020"; ctx.fillRect(Math.round(x0), 2 * dpr, 1, hh - 4 * dpr);
    if (x1 - x0 > 26 * dpr) ctx.fillText(c.name, Math.max(x0, 0) + 5 * dpr, hh / 2);
  }
  if (PR.b > PR.a) { ctx.fillStyle = "rgba(255,90,31,.35)"; ctx.fillRect(tx(PR.a, w), 0, tx(PR.b, w) - tx(PR.a, w), 2 * dpr); }
}
function drawBars(ctx, w, hh) {
  const info = PR.info; if (!info || P.mode !== "song") return;
  ctx.fillStyle = "rgba(255,176,32,.16)";
  for (const d of info.downbeats) if (d >= V.t0 && d <= V.t0 + V.dur) ctx.fillRect(Math.round(tx(d, w)), 0, 1, hh);
  if (PR.loop && PR.b > PR.a) { ctx.fillStyle = "rgba(255,90,31,.10)"; ctx.fillRect(tx(PR.a, w), 0, tx(PR.b, w) - tx(PR.a, w), hh); }
}
