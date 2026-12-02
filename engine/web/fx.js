/* DEKUPAJ channel strip UI (loaded before app.js). DSP lives in fx-worklet.js (preview) and dekupaj/strip.py (export). */
const FX_DEFAULT = { on: false, hpf: 0, lpf: 0, ls: { f: 100, g: 0 }, p1: { f: 400, g: 0, q: 1 }, p2: { f: 2500, g: 0, q: 1 }, hs: { f: 8000, g: 0 },
  gate: { thr: -80 }, comp: { thr: 0, ratio: 3, att: 10, rel: 120, gain: 0 }, ess: { thr: 0 }, lim: { ceil: 0 } };
const FX_PRESETS = {
  "flat": {},
  "dialogue": { hpf: 80, p1: { f: 250, g: -2, q: 1 }, p2: { f: 3500, g: 2, q: 1 }, comp: { thr: -22, ratio: 3, att: 8, rel: 120, gain: 3 }, ess: { thr: -30 }, lim: { ceil: -1 } },
  "voice-over": { hpf: 70, ls: { f: 120, g: 1.5 }, p2: { f: 5000, g: 2, q: 0.8 }, gate: { thr: -55 }, comp: { thr: -26, ratio: 4, att: 5, rel: 100, gain: 5 }, ess: { thr: -32 }, lim: { ceil: -1 } },
  "telephone": { hpf: 400, lpf: 3400, p1: { f: 1500, g: 4, q: 1.2 }, comp: { thr: -24, ratio: 4, att: 5, rel: 80, gain: 4 } },
  "drums punch": { ls: { f: 80, g: 3 }, p1: { f: 400, g: -3, q: 1.2 }, hs: { f: 9000, g: 2 }, comp: { thr: -18, ratio: 4, att: 25, rel: 150, gain: 3 }, lim: { ceil: -0.5 } },
  "bass tight": { hpf: 30, ls: { f: 90, g: 2 }, p1: { f: 250, g: -3, q: 1.5 }, comp: { thr: -20, ratio: 4, att: 15, rel: 120, gain: 3 } },
  "music glue": { comp: { thr: -14, ratio: 2, att: 30, rel: 250, gain: 1.5 }, lim: { ceil: -1 } },
  "effects clean": { hpf: 40, gate: { thr: -50 } },
};
const fxClone = (o) => JSON.parse(JSON.stringify(o));
function fxMerged(fx) {
  const o = fxClone(FX_DEFAULT);
  for (const [k, v] of Object.entries(fx || {})) o[k] = v && typeof v === "object" && o[k] && typeof o[k] === "object" ? { ...o[k], ...v } : v;
  return o;
}
const fxOf = (r) => (S.rows[r.id].fx = fxMerged(S.rows[r.id].fx));
const fxOn = (r) => !!(S.rows[r.id] && S.rows[r.id].fx && S.rows[r.id].fx.on);

/* -- response curve (same biquads as the worklet) -- */
function fxBiquad(kind, f, g, q, sr) {
  f = Math.min(Math.max(f, 10), sr * 0.45);
  const w0 = 2 * Math.PI * f / sr, cw = Math.cos(w0), sw = Math.sin(w0), A = Math.pow(10, g / 40);
  let b0, b1, b2, a0, a1, a2;
  if (kind === "lp" || kind === "hp") {
    const al = sw / (2 * q);
    if (kind === "lp") { b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = (1 - cw) / 2; } else { b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = (1 + cw) / 2; }
    a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al;
  } else if (kind === "pk") { const al = sw / (2 * q); b0 = 1 + al * A; b1 = -2 * cw; b2 = 1 - al * A; a0 = 1 + al / A; a1 = -2 * cw; a2 = 1 - al / A; }
  else {
    const al = sw / 2 * Math.SQRT2, sa = 2 * Math.sqrt(A) * al;
    if (kind === "ls") { b0 = A * ((A + 1) - (A - 1) * cw + sa); b1 = 2 * A * ((A - 1) - (A + 1) * cw); b2 = A * ((A + 1) - (A - 1) * cw - sa); a0 = (A + 1) + (A - 1) * cw + sa; a1 = -2 * ((A - 1) + (A + 1) * cw); a2 = (A + 1) + (A - 1) * cw - sa; }
    else { b0 = A * ((A + 1) + (A - 1) * cw + sa); b1 = -2 * A * ((A - 1) + (A + 1) * cw); b2 = A * ((A + 1) + (A - 1) * cw - sa); a0 = (A + 1) - (A - 1) * cw + sa; a1 = 2 * ((A - 1) - (A + 1) * cw); a2 = (A + 1) - (A - 1) * cw - sa; }
  }
  return [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
}
function fxChain(fx, sr = 44100) {
  const c = [];
  if (fx.hpf > 0) c.push(fxBiquad("hp", fx.hpf, 0, 0.5412, sr), fxBiquad("hp", fx.hpf, 0, 1.3066, sr));
  if (fx.lpf > 0) c.push(fxBiquad("lp", fx.lpf, 0, 0.5412, sr), fxBiquad("lp", fx.lpf, 0, 1.3066, sr));
  if (fx.ls.g) c.push(fxBiquad("ls", fx.ls.f, fx.ls.g, 0.7071, sr));
  for (const b of ["p1", "p2"]) if (fx[b].g) c.push(fxBiquad("pk", fx[b].f, fx[b].g, Math.max(0.1, fx[b].q), sr));
  if (fx.hs.g) c.push(fxBiquad("hs", fx.hs.f, fx.hs.g, 0.7071, sr));
  return c;
}
function fxResponseDb(c, f, sr = 44100) {
  const w = 2 * Math.PI * f / sr, c1 = Math.cos(w), s1 = Math.sin(w), c2 = Math.cos(2 * w), s2 = Math.sin(2 * w);
  let db = 0;
  for (const [b0, b1, b2, a1, a2] of c) {
    const nr = b0 + b1 * c1 + b2 * c2, ni = -(b1 * s1 + b2 * s2), dr = 1 + a1 * c1 + a2 * c2, di = -(a1 * s1 + a2 * s2);
    db += 10 * Math.log10((nr * nr + ni * ni) / (dr * dr + di * di) + 1e-30);
  }
  return db;
}
function drawFxCurve(cv, fx, color) {
  const dpr = devicePixelRatio || 1, W = cv.clientWidth || 240, H = cv.clientHeight || 84;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const fx_ = (f) => (Math.log(f / 20) / Math.log(1000)) * W, y = (db) => H / 2 - (db / 18) * (H / 2 - 4);
  g.strokeStyle = "rgba(255,255,255,.08)"; g.lineWidth = 1;
  for (const f of [50, 100, 200, 500, 1000, 2000, 5000, 10000]) { g.beginPath(); g.moveTo(fx_(f), 0); g.lineTo(fx_(f), H); g.stroke(); }
  for (const d of [-12, -6, 6, 12]) { g.beginPath(); g.moveTo(0, y(d)); g.lineTo(W, y(d)); g.stroke(); }
  g.strokeStyle = "rgba(255,255,255,.22)"; g.beginPath(); g.moveTo(0, y(0)); g.lineTo(W, y(0)); g.stroke();
  const c = fxChain(fx);
  g.beginPath();
  for (let i = 0; i <= W; i++) { const f = 20 * Math.pow(1000, i / W), v = Math.max(-18, Math.min(18, fxResponseDb(c, f))); i ? g.lineTo(i, y(v)) : g.moveTo(i, y(v)); }
  g.strokeStyle = fx.on ? color : "rgba(255,255,255,.35)"; g.lineWidth = 1.8; g.stroke();
  g.lineTo(W, y(0)); g.lineTo(0, y(0)); g.closePath(); g.fillStyle = fx.on ? `${color}22` : "transparent"; g.fill();
  g.font = "9px JBM, monospace"; g.fillStyle = "rgba(255,255,255,.4)";
  for (const [f, t] of [[100, "100"], [1000, "1k"], [10000, "10k"]]) g.fillText(t, fx_(f) + 2, H - 3);
}

/* -- knobs on log and "off" scales -- */
const hz = (f) => (f >= 1000 ? `${(f / 1000).toFixed(f >= 10000 ? 0 : 1)}k` : `${Math.round(f)}`);
const logTo = (lo, hi, v) => lo * Math.pow(hi / lo, v / 100), logFrom = (lo, hi, f) => Math.round((100 * Math.log(f / lo)) / Math.log(hi / lo));
function freqKnob(label, lo, hi, f, cb, cap) {
  return knob({ min: 0, max: 100, step: 1, value: logFrom(lo, hi, f), label, fmt: (v) => hz(logTo(lo, hi, v)), onChange: (v) => cb(Math.round(logTo(lo, hi, v))), cap, small: true, lbl: "freq" });
}
const gainKnob = (label, g, cb, cap) => knob({ min: -12, max: 12, step: 0.5, value: g, label, fmt: (v) => `${v > 0 ? "+" : ""}${v} dB`, onChange: cb, cap, small: true, lbl: "gain" });
const qKnob = (label, q, cb) => knob({ min: 0.3, max: 6, step: 0.1, value: q, label, fmt: (v) => `Q ${v.toFixed(1)}`, onChange: cb, small: true, lbl: "q" });

/* -- preview graph -- */
async function fxReady() {
  if (!A.ctx || A.fxReady) return A.fxReady;
  A.fxReady = A.ctx.audioWorklet.addModule("fx-worklet.js").then(() => true).catch((e) => { console.warn("[dekupaj] strip worklet", e); return false; });
  return A.fxReady;
}
/** The node a row's source should feed: a strip worklet in front of dry when the strip is on, else dry itself. */
function fxInput(r, dry) {
  A.fxNodes ||= {};
  if (!fxOn(r) || !A.fxLoaded) return dry;
  const node = new AudioWorkletNode(A.ctx, "dk-strip", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2], channelCount: 2, channelCountMode: "explicit", processorOptions: { fx: S.rows[r.id].fx } });
  node.port.onmessage = (e) => fxMeter(r, e.data);
  node.connect(dry);
  A.fxNodes[r.id] = node;
  return node;
}
function fxDropNodes() { for (const n of Object.values(A.fxNodes || {})) { try { n.disconnect(); n.port.close(); } catch { /* gone */ } } A.fxNodes = {}; }
function fxMeter(r, d) {
  const el = document.querySelector(`.fxstrip[data-row="${r.id}"] .gr`); if (!el) return;
  const comp = Math.min(0, d.comp), lim = Math.min(0, d.lim), ess = Math.min(0, d.ess);
  el.querySelector(".c i").style.width = `${Math.min(100, -comp * 5)}%`; el.querySelector(".l i").style.width = `${Math.min(100, -lim * 5)}%`; el.querySelector(".e i").style.width = `${Math.min(100, -ess * 5)}%`;
  el.title = `gain reduction: comp ${comp.toFixed(1)} dB, de-ess ${ess.toFixed(1)} dB, limit ${lim.toFixed(1)} dB`;
}
/** live = only a value moved (post it); otherwise the graph changes (strip in/out) and playback restarts in place. */
function fxChanged(r, live = true) {
  saveState();
  const node = (A.fxNodes || {})[r.id];
  if (live && node) node.port.postMessage({ fx: S.rows[r.id].fx });
  else if (A.playing) play(pos());
  const panel = document.querySelector(`.fxstrip[data-row="${r.id}"]`);
  if (panel) drawFxCurve(panel.querySelector("canvas"), S.rows[r.id].fx, COLOR[r.group] || "#FF5A1F");
  const k = document.querySelector(`.row[data-row="${r.id}"] .key.fxk`); if (k) k.setAttribute("aria-pressed", String(fxOn(r)));
}

/* -- the panel -- */
function fxEl(r) {
  const fx = fxOf(r), cap = CAP[r.group] || "grey", col = COLOR[r.group] || "#FF5A1F";
  const set = (fn, live = true) => (v) => { fn(v); delete fx.preset; fxChanged(r, live); };
  const sec = (label, ...kids) => h("div", { class: "fxsec" }, h("span", { class: "engrave" }, label), h("div", { class: "fxk" }, ...kids));
  const cv = h("canvas", { class: "fxcurve", role: "img", "aria-label": `${r.name} EQ curve` });
  const preset = h("select", { class: "screen-input", "aria-label": `${r.name} strip preset`,
    onchange: (e) => { const keep = fx.on || e.target.value !== "flat"; S.rows[r.id].fx = fxMerged({ ...fxClone(FX_PRESETS[e.target.value] || {}), on: keep, preset: e.target.value }); saveState();
      const panel = fxEl(r); document.querySelector(`.fxstrip[data-row="${r.id}"]`).replaceWith(panel); fxChanged(r, false); } },
    h("option", { value: "" }, "preset…"), ...Object.keys(FX_PRESETS).map((k) => h("option", { value: k, selected: fx.preset === k }, k)));
  const el = h("div", { class: "fxstrip", "data-row": r.id, role: "group", "aria-label": `${r.name} channel strip` },
    h("div", { class: "fxhead" },
      toggle("in", fx.on, `${r.name} strip in`, (v) => { fx.on = v; fxChanged(r, false); }),
      h("span", { class: "engrave" }, "strip"), preset,
      h("div", { class: "gr", "aria-hidden": "true" }, h("span", { class: "c" }, "comp", h("s", {}, h("i"))), h("span", { class: "e" }, "ess", h("s", {}, h("i"))), h("span", { class: "l" }, "lim", h("s", {}, h("i"))))),
    h("div", { class: "fxbody" },
      sec("filters",
        knob({ min: 0, max: 100, step: 1, value: fx.hpf ? 1 + Math.round(99 * Math.log(fx.hpf / 20) / Math.log(50)) : 0, label: `${r.name} high-pass`, small: true, lbl: "hpf", cap,
          fmt: (v) => (v ? hz(20 * Math.pow(50, (v - 1) / 99)) : "off"), onChange: set((v) => { fx.hpf = v ? Math.round(20 * Math.pow(50, (v - 1) / 99)) : 0; }) }),
        knob({ min: -99, max: 0, step: 1, value: fx.lpf ? -Math.round(99 * Math.log(20000 / fx.lpf) / Math.log(20)) : 0, label: `${r.name} low-pass`, small: true, lbl: "lpf", cap,
          fmt: (v) => (v ? hz(20000 / Math.pow(20, -v / 99)) : "off"), onChange: set((v) => { fx.lpf = v ? Math.round(20000 / Math.pow(20, -v / 99)) : 0; }) })),
      sec("low", freqKnob(`${r.name} low shelf frequency`, 30, 500, fx.ls.f, set((f) => { fx.ls.f = f; }), cap), gainKnob(`${r.name} low shelf gain`, fx.ls.g, set((g) => { fx.ls.g = g; }), cap)),
      sec("mid 1", freqKnob(`${r.name} mid 1 frequency`, 80, 2000, fx.p1.f, set((f) => { fx.p1.f = f; }), cap), gainKnob(`${r.name} mid 1 gain`, fx.p1.g, set((g) => { fx.p1.g = g; }), cap), qKnob(`${r.name} mid 1 Q`, fx.p1.q, set((q) => { fx.p1.q = q; }))),
      sec("mid 2", freqKnob(`${r.name} mid 2 frequency`, 500, 12000, fx.p2.f, set((f) => { fx.p2.f = f; }), cap), gainKnob(`${r.name} mid 2 gain`, fx.p2.g, set((g) => { fx.p2.g = g; }), cap), qKnob(`${r.name} mid 2 Q`, fx.p2.q, set((q) => { fx.p2.q = q; }))),
      sec("high", freqKnob(`${r.name} high shelf frequency`, 2000, 16000, fx.hs.f, set((f) => { fx.hs.f = f; }), cap), gainKnob(`${r.name} high shelf gain`, fx.hs.g, set((g) => { fx.hs.g = g; }), cap)),
      h("div", { class: "fxsec curve" }, cv),
      sec("gate", knob({ min: -80, max: -20, step: 1, value: fx.gate.thr, label: `${r.name} gate threshold`, small: true, lbl: "thr", cap: "dark", fmt: (v) => (v <= -80 ? "off" : `${v} dB`), onChange: set((v) => { fx.gate.thr = v; }) })),
      sec("comp",
        knob({ min: -40, max: 0, step: 1, value: fx.comp.thr, label: `${r.name} compressor threshold`, small: true, lbl: "thr", cap: "dark", fmt: (v) => (v >= 0 ? "off" : `${v} dB`), onChange: set((v) => { fx.comp.thr = v; }) }),
        knob({ min: 1, max: 10, step: 0.5, value: fx.comp.ratio, label: `${r.name} compressor ratio`, small: true, lbl: "ratio", cap: "dark", fmt: (v) => `${v}:1`, onChange: set((v) => { fx.comp.ratio = v; }) }),
        knob({ min: 1, max: 100, step: 1, value: fx.comp.att, label: `${r.name} compressor attack`, small: true, lbl: "att", cap: "dark", fmt: (v) => `${v} ms`, onChange: set((v) => { fx.comp.att = v; }) }),
        knob({ min: 20, max: 1000, step: 10, value: fx.comp.rel, label: `${r.name} compressor release`, small: true, lbl: "rel", cap: "dark", fmt: (v) => `${v} ms`, onChange: set((v) => { fx.comp.rel = v; }) }),
        knob({ min: 0, max: 12, step: 0.5, value: fx.comp.gain, label: `${r.name} make-up gain`, small: true, lbl: "gain", cap: "dark", fmt: (v) => `+${v} dB`, onChange: set((v) => { fx.comp.gain = v; }) })),
      sec("de-ess", knob({ min: -50, max: 0, step: 1, value: fx.ess.thr, label: `${r.name} de-esser threshold`, small: true, lbl: "thr", cap: "dark", fmt: (v) => (v >= 0 ? "off" : `${v} dB`), onChange: set((v) => { fx.ess.thr = v; }) })),
      sec("limit", knob({ min: -12, max: 0, step: 0.5, value: fx.lim.ceil, label: `${r.name} limiter ceiling`, small: true, lbl: "ceil", cap: "orange", fmt: (v) => (v >= 0 ? "off" : `${v} dB`), onChange: set((v) => { fx.lim.ceil = v; }) }))));
  requestAnimationFrame(() => drawFxCurve(cv, fx, col));
  return el;
}
