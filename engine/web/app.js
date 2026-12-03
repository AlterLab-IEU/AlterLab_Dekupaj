"use strict";
/* DEKUPAJ bench — AlterLab. Plain JS, no build step. The mute/solo/volume/bleed rules here mirror dekupaj/export.py. */
const $ = (s, el = document) => el.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
const FILM_GROUPS = [["music", "MUSIC"], ["dialogue", "DIALOGUE"], ["effects", "EFFECTS"]];
let GROUPS = FILM_GROUPS;                                                      // a song brings its own: vocals, drums, bass...
const COLOR = { music: "#5B9BFF", dialogue: "#3FE08F", effects: "#FF7A3D",      // phosphor on the black screens
  vocals: "#3FE08F", drums: "#FF7A3D", bass: "#B07CFF", guitars: "#FFB020", keys: "#5B9BFF", strings: "#2FD3C6", horns: "#FFD23F", other: "#B8B8B0" };
const CAP = { music: "blue", dialogue: "green", effects: "orange",              // knob caps, one colour per group
  vocals: "green", drums: "orange", bass: "purple", guitars: "amber", keys: "blue", strings: "teal", horns: "amber", other: "dark" };
const JP = { music: "ミュージック", dialogue: "セリフ", effects: "効果音",
  vocals: "ボーカル", drums: "ドラム", bass: "ベース", guitars: "ギター", keys: "キーボード", strings: "ストリングス", horns: "ホーン", other: "その他" };
const AUDIO = ["wav", "wav16", "wav32", "aiff", "flac", "mp3", "m4a", "ogg"];
const FMT_LABEL = { wav: "WAV · 24-bit BWF", wav16: "WAV · 16-bit", "5.1": "5.1 · L R C LFE Ls Rs · 24-bit", "7.1": "7.1 · L R C LFE Lss Rss Lrs Rrs · 24-bit", wav32: "WAV · 32-bit float", aiff: "AIFF · 24-bit", flac: "FLAC · lossless",
  mp3: "MP3 · 320 kbps", m4a: "M4A · AAC 256", ogg: "OGG · Vorbis", mp4: "MP4 · with picture", mov: "MOV · with picture", mid: "MIDI · .mid",
  srt: "SRT", vtt: "VTT", lrc: "LRC · karaoke, every word timed", txt: "TXT · plain lyrics", csv: "CSV", md: "Markdown", json: "JSON" };
const KINDS = {
  film: [["mix", "Mix — what the bench plays"], ["me", "M&E — music and effects, no dialogue"], ["dx", "DX — dialogue only"],
    ["stems", "Stems — one file per row"], ["groups", "Group stems — music, dialogue, effects"], ["midi", "MIDI — the music rows as notes"],
    ["clips", "Clips — every sound and line as its own file"], ["timeline", "Timeline — AAF, FCP XML and OTIO with stems"], ["upmix", "Surround — 5.1 or 7.1 bed from the rows"],
    ["subtitles", "Subtitles — from the timed lines"], ["cues", "Music cue sheet"], ["catalog", "Catalog — everything, listed"]],
  song: [["mix", "Mix — what the bench plays"], ["inst", "Instrumental — everything but the vocals"], ["acap", "A cappella — the vocals alone"],
    ["stems", "Stems — one file per row (kick, snare, bass, piano…)"], ["groups", "Group stems — vocals, drums, bass, guitars, keys…"],
    ["midi", "MIDI — every part as notes, drums on channel 10"], ["pads", "Sample pads — one-shots and bar loops, with BPM and key"], ["upmix", "Surround — 5.1 or 7.1 from the stems"], ["subtitles", "Lyrics — LRC, SRT, VTT or text"], ["catalog", "Catalog — everything, listed"]],
};
const BLEED_MAX = 0.4;
const FORMATS = {
  mix: [...AUDIO, "mp4", "mov"], me: [...AUDIO, "mp4", "mov"], dx: AUDIO, inst: [...AUDIO, "mp4", "mov"], acap: AUDIO, stems: AUDIO, groups: AUDIO,
  midi: ["mid"], pads: ["wav"], upmix: ["5.1", "7.1"], clips: ["wav", "flac", "mp3"], timeline: ["wav"], subtitles: ["srt", "vtt"], cues: ["csv"], catalog: ["csv", "md", "json"],
};
const songSubs = ["lrc", "srt", "vtt", "txt"];

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { /* not json */ } throw new Error(m); }
  return r.json();
}

/* ---------------- routing ---------------- */
let P = null, S = null, pollTimer = null;
window.addEventListener("hashchange", route);
function route() {
  const m = location.hash.match(/^#\/p\/([a-z0-9-]+)/);
  stopAudio();
  if (m) openProject(m[1]); else showProjects();
}

/* ---------------- projects ---------------- */
async function showProjects() {
  P = null;
  $("#projects").hidden = false; $("#bench").hidden = true; $("#benchNav").hidden = true;
  let list = [];
  try { list = await api("/api/projects"); } catch (e) { console.error(e); }
  const ul = $("#plist"); ul.replaceChildren();
  if (!list.length) ul.append(h("li", {}, h("span", { class: "dim" }, "No projects yet.")));
  for (const p of list) {
    const busy = p.status === "queued" || p.status === "processing";
    const c = p.counts || {};
    const meta = p.status === "ready"
      ? `${fmtDur(p.duration)} · ${c.rows} rows · ${c.voices} voices · ${c.lines} lines · ${c.effects} effects · split in ${p.elapsed}s`
      : `${p.stage || p.status}${busy ? ` · ${Math.round((p.progress || 0) * 100)}%` : ""}`;
    ul.append(h("li", {},
      h("div", {}, p.status === "ready" ? h("a", { href: `#/p/${p.id}` }, p.name) : h("b", {}, p.name), h("div", { class: "meta" }, meta)),
      h("div", { class: "acts" },
        busy ? h("button", { class: "key", onclick: () => act(p.id, "cancel") }, h("span", {}, "cancel")) : null,
        p.status === "error" ? h("button", { class: "key orange", onclick: () => act(p.id, "retry") }, h("span", {}, "retry")) : null,
        !busy ? h("button", { class: "key", "aria-label": `Delete ${p.name}`, onclick: () => del(p) }, h("span", {}, "delete")) : null),
      busy ? h("div", { class: "bar" }, h("i", { style: `width:${Math.round((p.progress || 0) * 100)}%` })) : null,
      p.status === "error" && p.error ? h("div", { class: "err" }, p.error) : null));
  }
  clearTimeout(pollTimer);
  if (list.some((p) => p.status === "queued" || p.status === "processing")) pollTimer = setTimeout(() => { if (!P) showProjects(); }, 1000);
  refreshLib();
}
async function act(id, what) { try { await api(`/api/projects/${id}/${what}`, { method: "POST" }); } catch (e) { alert(e.message); } showProjects(); }
async function del(p) {
  if (!confirm(`Delete “${p.name}” and all its stems and exports? This cannot be undone.`)) return;
  try { await api(`/api/projects/${p.id}`, { method: "DELETE" }); } catch (e) { alert(e.message); }
  showProjects();
}
let MODE = "auto";
for (const b of document.querySelectorAll("#modeKeys button")) b.addEventListener("click", () => {
  MODE = b.dataset.mode;
  for (const o of document.querySelectorAll("#modeKeys button")) o.setAttribute("aria-pressed", String(o === b));
});
let QUICK = false;
try { QUICK = localStorage.getItem("dekupaj.quick") === "1"; } catch { /* private mode */ }
function showDepth() { for (const o of document.querySelectorAll("#depthKeys button")) o.setAttribute("aria-pressed", String((o.dataset.quick === "1") === QUICK)); }
for (const b of document.querySelectorAll("#depthKeys button")) b.addEventListener("click", () => {
  QUICK = b.dataset.quick === "1";
  try { localStorage.setItem("dekupaj.quick", QUICK ? "1" : "0"); } catch { /* private mode */ }
  showDepth();
});
showDepth();
function upload(file) {
  const fd = new FormData(); fd.append("file", file);
  const x = new XMLHttpRequest();
  const ul = $("#plist");
  const li = h("li", { class: "uploading" }, h("div", {}, h("b", {}, file.name), h("div", { class: "meta" }, "Uploading…")), h("div", {}), h("div", { class: "bar" }, h("i", { style: "width:0" })));
  ul.prepend(li);  // the list's once-a-second redraw leaves .uploading rows alone (v33.js)
  const failed = (why) => { li.querySelector(".meta").textContent = why; li.querySelector(".bar").remove(); setTimeout(() => li.remove(), 8000); };
  x.upload.onprogress = (e) => { if (e.lengthComputable) li.querySelector(".bar i").style.width = `${(100 * e.loaded) / e.total}%`; };
  x.onload = () => { if (x.status >= 400) return failed(`Upload failed (${x.status})`); li.remove(); showProjects(); };
  x.onerror = () => failed("Upload failed");
  x.open("POST", `/api/projects?mode=${MODE}&quick=${QUICK ? 1 : 0}`); x.send(fd);
}
const drop = $("#drop");
$("#pick").addEventListener("click", () => $("#file").click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target === drop) $("#file").click(); });
$("#file").addEventListener("change", (e) => { for (const f of e.target.files) upload(f); e.target.value = ""; });
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); for (const f of e.dataTransfer.files) upload(f); });

async function refreshLib() {
  try { const l = await api("/api/library"); $("#libCount").textContent = l.count; $("#libStats").textContent = `(${l.sources.rename || 0} from renames, ${l.sources.folder || 0} from folders)`; } catch { /* offline */ }
}
$("#libImport").addEventListener("click", async () => {
  $("#libMsg").textContent = "Importing — this listens to every file, so a big folder takes a while…";
  try { const r = await api("/api/library/import", { method: "POST", body: JSON.stringify({ folder: $("#libFolder").value }) }); $("#libMsg").textContent = `Added ${r.added} sounds.`; refreshLib(); }
  catch (e) { $("#libMsg").textContent = e.message; }
});

/* ---------------- bench state ---------------- */
const stateKey = (id) => `dekupaj:${id}`;
function loadState(p) {
  let s = null;
  try { s = JSON.parse(localStorage.getItem(stateKey(p.id)) || "null"); } catch { /* private mode */ }
  s = s || {};
  s.rows ||= {}; s.groups ||= {}; s.events ||= {}; s.open ||= {}; s.sel ||= {}; s.fxOpen ||= {};
  for (const r of p.rows) s.rows[r.id] = { mute: false, solo: false, volume: 0, bleed: 0, pan: 0, ...(s.rows[r.id] || {}) };
  for (const [g] of GROUPS) s.groups[g] = { mute: false, solo: false, volume: 0, ...(s.groups[g] || {}) };
  for (const k of Object.keys(s.rows)) if (!p.rows.some((r) => r.id === k)) delete s.rows[k];
  return s;
}
function saveState() { try { localStorage.setItem(stateKey(P.id), JSON.stringify(S)); } catch { /* ignore */ } }
const evState = (id) => (S.events[id] ||= { mute: false, solo: false, volume: 0 });
function exportState() {
  const clean = (o) => Object.fromEntries(Object.entries(o).filter(([, v]) => v.mute || v.solo || v.volume || v.bleed || v.pan || (v.fx && v.fx.on)));
  return { rows: clean(S.rows), groups: clean(S.groups), events: clean(S.events) };
}

/* ---------------- timecode and view ---------------- */
let FPS = 25, TC0 = 0, DROP = false;
const V = { t0: 0, dur: 1 };
// timecode counts frames: 23.976 is 24000/1001 frames a second, counted in 24s (same arithmetic as dekupaj/bwf.py)
function tcRate(fps) { const fr = Math.round(fps) || 25, ntsc = fr * 1000 / 1001; return [Math.abs(fps - ntsc) < 0.01 ? ntsc : fps > 0 ? fps : fr, fr]; }
function isDrop(tc, fps) { const [real, fr] = tcRate(fps); return String(tc || "").includes(";") && real !== fr && fr % 30 === 0; }  // 29.97 and 59.94, written with a ;
function tcToSec(tc, fps) {
  const m = String(tc || "").match(/(\d+)[:;](\d+)[:;](\d+)[:;.](\d+)/), [real, fr] = tcRate(fps);
  if (!m) return 0;
  let f = ((+m[1]) * 3600 + (+m[2]) * 60 + (+m[3])) * fr + (+m[4]);
  if (isDrop(tc, fps)) { const mins = (+m[1]) * 60 + (+m[2]); f -= fr / 15 * (mins - Math.floor(mins / 10)); }
  return f / real;
}
function tc(t) {
  const [real, fr] = tcRate(FPS), p2 = (n) => String(n).padStart(2, "0");
  let f = Math.max(0, Math.round((TC0 + t) * real));
  if (DROP) { const d = fr / 15, per10 = fr * 600 - 9 * d, rest = f % per10; f += 9 * d * Math.floor(f / per10) + (rest > d ? d * Math.floor((rest - d) / (fr * 60 - d)) : 0); }
  const ff = f % fr, s = Math.floor(f / fr);
  return `${p2(Math.floor(s / 3600))}:${p2(Math.floor(s / 60) % 60)}:${p2(s % 60)}${DROP ? ";" : ":"}${p2(ff)}`;
}
function fmtDur(s) { if (!s) return "–"; const m = Math.floor(s / 60); return m ? `${m}m ${Math.round(s % 60)}s` : `${s.toFixed(1)}s`; }
const tx = (t, w) => ((t - V.t0) / V.dur) * w;
function setZoom(z, anchor = null) {
  const D = P.duration, minDur = Math.min(D, 2);
  const dur = D * Math.pow(minDur / D, z / 100);
  const a = anchor ?? (A.playing || A.posPaused ? pos() : V.t0 + V.dur / 2);
  const frac = (a - V.t0) / V.dur;
  V.dur = dur; V.t0 = Math.max(0, Math.min(D - dur, a - frac * dur));
  $("#zoom").value = z; redraw();
}
function pan(dt) { V.t0 = Math.max(0, Math.min(P.duration - V.dur, V.t0 + dt)); redraw(); }

/* ---------------- open a project ---------------- */
const timing = new Map();
async function openProject(id) {
  let p;
  try { p = await api(`/api/projects/${id}`); } catch { location.hash = "#/"; return; }
  if (p.status !== "ready") { location.hash = "#/"; return; }
  GROUPS = p.groups && p.groups.length ? p.groups.map((g) => [g.id, g.name]) : FILM_GROUPS;
  P = p; S = loadState(p);
  timing.clear();
  for (const e of p.events) timing.set(e.id, e);
  for (const l of p.lines) timing.set(l.id, l);
  const pi = p.picture_info || {};
  FPS = +pi.fps || 25; TC0 = tcToSec(pi.tc_start, FPS); DROP = isDrop(pi.tc_start, FPS);
  V.t0 = 0; V.dur = p.duration;
  $("#projects").hidden = true; $("#bench").hidden = false; $("#benchNav").hidden = false;
  $("#projName").textContent = p.name;
  $("#fpsInfo").textContent = `${FPS % 1 ? FPS.toFixed(3) : FPS} fps · starts ${tc(0)}` + (p.music ? ` · ${(+p.music.bpm).toFixed(1).replace(/\.0$/, "")} bpm · ${p.music.key}` : "");
  $("#zoom").value = 0;
  const pic = $("#pic");
  if (p.picture) { pic.src = `/files/${p.id}/${p.picture}`; pic.hidden = false; } else { pic.removeAttribute("src"); pic.hidden = true; }
  renderBench(); renderTranscript(); toolsOpen(p);
  $("#undoBtn").hidden = !p.undo; if (p.undo) $("#undoBtn").title = `Undo: ${p.undo.what}`;
  loadUcs();
  await loadAudio(p);
}
let ucsLoaded = false;
async function loadUcs() {
  if (ucsLoaded) return; ucsLoaded = true;
  try { const u = await api("/api/ucs"); $("#ucsNames").replaceChildren(...u.map((r) => h("option", { value: r.name }))); } catch { ucsLoaded = false; }
}

/* ---------------- render ---------------- */
function toggle(cls, on, label, cb) {
  return h("button", { class: `key tg ${cls}`, "aria-pressed": String(!!on), "aria-label": label, title: label,
    onclick: (e) => { const v = e.currentTarget.getAttribute("aria-pressed") !== "true"; e.currentTarget.setAttribute("aria-pressed", String(v)); cb(v); } },
    h("i", { class: "led" }), cls.toUpperCase());
}
const TICKS = (() => { // 11 ticks over 270 degrees, drawn once
  let d = ""; for (let i = 0; i <= 10; i++) { const a = (-225 + 27 * i) * Math.PI / 180, r0 = i % 5 ? 19 : 17.5; d += `M${23 + r0 * Math.cos(a)} ${23 + r0 * Math.sin(a)}L${23 + 21.5 * Math.cos(a)} ${23 + 21.5 * Math.sin(a)}`; }
  return `<svg viewBox="0 0 46 46" aria-hidden="true"><path d="${d}"/></svg>`;
})();
/** Rotary encoder: drag up/down (Shift = fine), wheel, arrow keys, Page keys, Home resets, double-click resets. */
function knob({ min, max, step, value, label, fmt, onChange, cap = "grey", small = false, lbl = "" }) {
  const reset = min <= 0 && max >= 0 ? 0 : min;
  const dial = h("div", { class: "dial", role: "slider", tabindex: "0", "aria-label": label, "aria-valuemin": min, "aria-valuemax": max, title: `${label}: drag, scroll or use the arrow keys; Home/End for the ends; double-click or Delete resets` });
  dial.innerHTML = TICKS;
  const capEl = h("div", { class: "cap" }); dial.append(capEl);
  const read = h("span", { class: "read" });
  let v = value;
  const set = (nv, fire = true) => {
    nv = Math.min(max, Math.max(min, Math.round(nv / step) * step));
    if (fire && nv === v) return;
    v = nv;
    capEl.style.transform = `rotate(${-135 + 270 * ((v - min) / (max - min))}deg)`;
    dial.setAttribute("aria-valuenow", v); dial.setAttribute("aria-valuetext", fmt(v)); read.textContent = fmt(v);
    if (fire) onChange(v);
  };
  set(value, false);
  dial.addEventListener("pointerdown", (e) => {
    e.preventDefault(); dial.focus(); dial.setPointerCapture(e.pointerId);
    const y0 = e.clientY, v0 = v;
    const move = (ev) => set(v0 + ((y0 - ev.clientY) / (ev.shiftKey ? 700 : 160)) * (max - min));
    const up = () => { dial.removeEventListener("pointermove", move); dial.removeEventListener("pointerup", up); dial.removeEventListener("pointercancel", up); };
    dial.addEventListener("pointermove", move); dial.addEventListener("pointerup", up); dial.addEventListener("pointercancel", up);
  });
  dial.addEventListener("wheel", (e) => { e.preventDefault(); set(v - Math.sign(e.deltaY) * step); }, { passive: false });
  dial.addEventListener("dblclick", () => set(reset));
  dial.addEventListener("keydown", (e) => {
    const k = { ArrowUp: step, ArrowRight: step, ArrowDown: -step, ArrowLeft: -step, PageUp: step * 5, PageDown: -step * 5 }[e.key];
    if (k) { e.preventDefault(); e.stopPropagation(); set(v + k); }
    else if (e.key === "Home") { e.preventDefault(); e.stopPropagation(); set(min); }
    else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); e.stopPropagation(); set(reset); }
    else if (e.key === "End") { e.preventDefault(); e.stopPropagation(); set(max); }
  });
  return h("div", { class: `knob${small ? " small" : ""}`, "data-cap": cap }, lbl ? h("span", { class: "lbl" }, lbl) : null, dial, read);
}
function slider(min, max, step, val, label, fmt, cb, opts = {}) { return [knob({ min, max, step, value: val, label, fmt, onChange: cb, ...opts })]; }
const dbf = (v) => `${v > 0 ? "+" : ""}${v.toFixed(0)} dB`;

function renderBench() {
  const root = $("#groups"); root.replaceChildren();
  for (const [g, label] of GROUPS) {
    const rows = P.rows.filter((r) => r.group === g);
    if (!rows.length) continue;
    const gs = S.groups[g];
    const idx = String(GROUPS.findIndex(([k]) => k === g) + 1).padStart(2, "0");
    const body = h("div", { class: "plate gbody" },
      h("div", { class: "gctl" },
        h("h2", { class: "engrave" }, `${label} bus`),
        toggle("m", gs.mute, `Mute all ${label.toLowerCase()}`, (v) => { gs.mute = v; changed(); }),
        toggle("s", gs.solo, `Solo all ${label.toLowerCase()}`, (v) => { gs.solo = v; changed(); }),
        ...slider(-30, 12, 1, gs.volume, `${label} volume`, dbf, (v) => { gs.volume = v; changed(); }, { cap: CAP[g], lbl: "bus" })));
    for (const r of rows) body.append(rowEl(r));
    root.append(h("section", { class: "group", "data-g": g, "aria-label": label },
      h("div", { class: "gtab", style: `background:${COLOR[g] || "#B8B8B0"}` }, h("span", { class: "n" }, idx), label, h("span", { lang: "ja" }, JP[g]), h("span", { class: "n" }, `×${rows.length}`)), body));
  }
  updateMergeBtn(); redraw();
}

function rowEl(r) {
  const rs = S.rows[r.id];
  const canvas = h("canvas", { class: "wave", "data-row": r.id, role: "img", "aria-label": `${r.name} waveform` });
  canvas.addEventListener("mousedown", (e) => { if (e.shiftKey) paintRegion(e, canvas, r); });
  canvas.addEventListener("click", (e) => {
    if (canvas.dataset.painted) { delete canvas.dataset.painted; return; }
    const b = canvas.getBoundingClientRect(), t = V.t0 + ((e.clientX - b.left) / b.width) * V.dur;
    const it = r.items.map((i) => timing.get(i)).find((x) => x && x.t0 <= t && t <= x.t1);
    if (e.altKey && it) audition(r.id, it.t0, it.t1); else seek(t);
  });
  const nameIn = h("input", { type: "text", value: r.name, "aria-label": "Row name",
    onchange: async (e) => { try { const nr = await api(`/api/projects/${P.id}/rows/${r.id}`, { method: "PATCH", body: JSON.stringify({ name: e.target.value }) }); r.name = nr.name; e.target.value = nr.name; if (r.speaker) { const s = P.speakers.find((x) => x.id === r.speaker); if (s) s.name = nr.name; renderTranscript(); } } catch (err) { alert(err.message); e.target.value = r.name; } } });
  const sel = h("input", { type: "checkbox", "aria-label": `Select ${r.name} for merging`, checked: !!S.sel[r.id], onchange: (e) => { S.sel[r.id] = e.target.checked; if (!e.target.checked) delete S.sel[r.id]; updateMergeBtn(); } });
  const openBtn = r.items.length ? h("button", { class: "exp", "aria-expanded": String(!!S.open[r.id]), "aria-label": `Show the ${r.items.length} sounds in ${r.name}`,
    onclick: () => { S.open[r.id] = !S.open[r.id]; saveState(); const nr = rowEl(r); el.replaceWith(nr); redraw(); } }, `${S.open[r.id] ? "▾" : "▸"} ${r.items.length}`) : null;
  const el = h("div", { class: "row", "data-row": r.id },
    h("div", { class: "ctl" },
      h("div", { class: "name" }, sel, nameIn, openBtn),
      h("div", { class: "knobs" },
        toggle("m", rs.mute, `Mute ${r.name}`, (v) => { rs.mute = v; changed(); }),
        toggle("s", rs.solo, `Solo ${r.name}`, (v) => { rs.solo = v; changed(); }),
        ...slider(-30, 12, 1, rs.volume, `${r.name} volume`, dbf, (v) => { rs.volume = v; changed(); }, { cap: CAP[r.group], lbl: "vol" }),
        ...slider(0, 10, 1, rs.bleed, `${r.name} bleed (lets some of the original mix through)`, (v) => `${v * 10}%`, (v) => { rs.bleed = v; changed(); }, { cap: "dark", lbl: "bleed" }),
        ...slider(-100, 100, 5, Math.round((rs.pan || 0) * 100), `${r.name} pan`, (v) => (v === 0 ? "C" : `${v < 0 ? "L" : "R"}${Math.abs(v)}`), (v) => { rs.pan = v / 100; changed(); }, { cap: "dark", lbl: "pan" }),
        h("button", { class: "key fxk", "aria-pressed": String(fxOn(r)), "aria-expanded": String(!!S.fxOpen[r.id]), "aria-label": `${r.name} channel strip: EQ, dynamics, de-ess, limit`, title: "Channel strip",
          onclick: () => { S.fxOpen[r.id] = !S.fxOpen[r.id]; saveState(); const nr = rowEl(r); el.replaceWith(nr); redraw(); } }, h("i", { class: "led" }), "FX"),
        h("span", { class: "lvl" }, "RMS", h("br"), `${r.level} dB`))),
    h("div", { class: "wavewrap" }, canvas));
  if (S.fxOpen[r.id]) el.append(fxEl(r));
  if (S.open[r.id] && r.items.length) el.append(itemsEl(r));
  return el;
}

/* ---------------- paint a region (shift-drag), move it to another row ---------------- */
function paintRegion(e, canvas, r) {
  e.preventDefault();
  const wrap = canvas.parentElement, b = canvas.getBoundingClientRect();
  const tAt = (x) => V.t0 + ((Math.min(b.right, Math.max(b.left, x)) - b.left) / b.width) * V.dur;
  const reg = h("div", { class: "selreg" }); wrap.append(reg);
  const t0 = tAt(e.clientX); let t1 = t0;
  const draw = () => { const a = Math.min(t0, t1), z = Math.max(t0, t1); reg.style.left = `${((a - V.t0) / V.dur) * 100}%`; reg.style.width = `${((z - a) / V.dur) * 100}%`; };
  const mv = (ev) => { t1 = tAt(ev.clientX); draw(); };
  const up = (ev) => {
    window.removeEventListener("mousemove", mv); window.removeEventListener("mouseup", up);
    canvas.dataset.painted = "1";
    const a = Math.min(t0, t1), z = Math.max(t0, t1);
    if (z - a < 0.02) { reg.remove(); return; }
    const others = P.rows.filter((x) => x.id !== r.id);
    const sel = h("select", { class: "screen-input", "aria-label": "Move to row" },
      ...GROUPS.map(([g, label]) => { const rs = others.filter((x) => x.group === g); return rs.length ? h("optgroup", { label }, ...rs.map((x) => h("option", { value: x.id }, x.name))) : null; }));
    const close = () => { menu.remove(); reg.remove(); document.removeEventListener("keydown", esc); };
    const esc = (k) => { if (k.key === "Escape") close(); };
    const go = async () => {
      try { const np = await api(`/api/projects/${P.id}/move`, { method: "POST", body: JSON.stringify({ from: r.id, to: sel.value, t0: a, t1: z }) }); close(); await reloadKeepingView(np); }
      catch (err) { alert(err.message); }
    };
    const menu = h("div", { class: "movemenu", role: "dialog", "aria-label": "Move region" },
      h("span", { class: "engrave" }, `move ${tc(a)} – ${tc(z)} of ${r.name} to`), sel,
      h("menu", {}, h("button", { class: "key", onclick: close }, h("span", {}, "cancel")), h("button", { class: "key orange", onclick: go }, h("i", { class: "led" }), h("span", {}, "move"))));
    menu.style.left = `${Math.min(window.innerWidth - 340, ev.clientX)}px`; menu.style.top = `${Math.min(window.innerHeight - 160, ev.clientY + 12)}px`;
    document.body.append(menu); sel.focus(); document.addEventListener("keydown", esc);
  };
  window.addEventListener("mousemove", mv); window.addEventListener("mouseup", up); draw();
}
async function reloadKeepingView(np) {
  const keep = { t0: V.t0, dur: V.dur, y: scrollY, z: $("#zoom").value };
  stopAudio(); await openProject(np.id);
  if (!P || P.id !== np.id) return;  // another project was opened meanwhile
  V.t0 = keep.t0; V.dur = keep.dur; $("#zoom").value = keep.z; redraw(); scrollTo(0, keep.y);
}
$("#undoBtn").addEventListener("click", async () => {
  try { const np = await api(`/api/projects/${P.id}/undo`, { method: "POST" }); await reloadKeepingView(np); } catch (err) { alert(err.message); }
});

function itemsEl(r) {
  const tb = h("tbody");
  for (const id of r.items) {
    const it = timing.get(id);
    if (!it) continue;
    const es = evState(id), isLine = id.startsWith("l");
    const nm = isLine ? h("span", {}, it.text) : h("input", { type: "text", value: it.name, list: "ucsNames", "aria-label": `Rename sound at ${tc(it.t0)}`,
      onchange: async (e) => {
        try { const ne = await api(`/api/projects/${P.id}/events/${id}`, { method: "PATCH", body: JSON.stringify({ name: e.target.value }) }); Object.assign(it, ne); e.target.value = ne.name; e.target.closest("tr").querySelector(".tag").textContent = "LEARNED"; }
        catch (err) { alert(err.message); e.target.value = it.name; }
      } });
    const guesses = !isLine && it.status === "unsure" ? h("div", { class: "heard" }, `heard as ${(it.guesses || []).join(" or ")}`) : null;
    tb.append(h("tr", {},
      h("td", { class: "t" }, h("button", { class: "key", "aria-label": `Play ${isLine ? "line" : "sound"} at ${tc(it.t0)}`, onclick: () => audition(r.id, it.t0, it.t1) }, "▶"), tc(it.t0)),
      h("td", {}, nm, guesses),
      h("td", {}, h("span", { class: `tag ${isLine ? "line" : it.status || ""}` }, isLine ? "LINE" : (it.status || "").toUpperCase())),
      h("td", { class: "knobs" },
        toggle("m", es.mute, `Mute this ${isLine ? "line" : "sound"}`, (v) => { es.mute = v; changed(); }),
        toggle("s", es.solo, `Solo this ${isLine ? "line" : "sound"}`, (v) => { es.solo = v; changed(); }),
        ...slider(-30, 12, 1, es.volume, `Volume of this ${isLine ? "line" : "sound"} at ${tc(it.t0)}`, dbf, (v) => { es.volume = v; changed(); }, { cap: CAP[r.group], small: true }))));
  }
  return h("div", { class: "items" }, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "AT"), h("th", {}, "NAME"), h("th", {}, "STATUS"), h("th", {}, "MUTE · SOLO · VOLUME"))), tb));
}

function renderTranscript() {
  const ol = $("#transcript"); ol.replaceChildren();
  const spk = Object.fromEntries((P.speakers || []).map((s) => [s.id, s.name]));
  if (!P.lines.length) ol.append(h("li", { class: "dim" }, "No speech found."));
  for (const l of P.lines) {
    ol.append(h("li", { "data-line": l.id }, h("button", { onclick: () => seek(l.t0) },
      h("span", { class: "when" }, tc(l.t0)), h("span", { class: "who" }, spk[l.speaker] || ""), l.text)));
  }
}

/* ---------------- drawing ---------------- */
function fit(c) {
  const dpr = window.devicePixelRatio || 1, b = c.getBoundingClientRect();
  const w = Math.max(1, Math.round(b.width * dpr)), hh = Math.max(1, Math.round(b.height * dpr));
  if (c.width !== w || c.height !== hh) { c.width = w; c.height = hh; }
  const ctx = c.getContext("2d"); ctx.setTransform(1, 0, 0, 1, 0, 0);
  return [ctx, w, hh, dpr];
}
function rulerStep(w, dpr) {
  const steps = [1 / FPS, 2 / FPS, 5 / FPS, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  return steps.find((x) => (x / V.dur) * w > 90 * dpr) || 600;
}
function hexA(hex, a) { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; }
function drawWave(c, r) {
  const [ctx, w, hh, dpr] = fit(c);
  const col = COLOR[r.group], mid = hh / 2;
  ctx.fillStyle = "#060606"; ctx.fillRect(0, 0, w, hh);
  // screen grid: time ticks + centre line
  ctx.fillStyle = "rgba(255,255,255,.055)";
  const step = rulerStep(w, dpr);
  for (let t = Math.ceil(V.t0 / step) * step; t < V.t0 + V.dur; t += step) ctx.fillRect(Math.round(tx(t, w)), 0, 1, hh);
  ctx.fillRect(0, Math.round(mid), w, 1);
  // sounds and lines on this row
  for (const id of r.items) {
    const it = timing.get(id); if (!it || it.t1 < V.t0 || it.t0 > V.t0 + V.dur) continue;
    const es = S.events[id];
    const x0 = tx(it.t0, w), x1 = tx(it.t1, w);
    ctx.fillStyle = es && es.mute ? "rgba(255,51,36,.16)" : es && es.solo ? "rgba(255,176,32,.22)" : hexA(col, 0.09);
    ctx.fillRect(x0, 0, Math.max(2, x1 - x0), hh);
    ctx.fillStyle = hexA(col, 0.55); ctx.fillRect(Math.round(x0), 0, 1, hh);
  }
  if (!drawSpec(ctx, w, hh, dpr, r, col)) {
  // phosphor waveform: soft glow pass, then the sharp trace
  const pk = r.peaks, n = pk.length;
  const ys = new Float32Array(w);
  for (let x = 0; x < w; x++) {
    const ta = V.t0 + (x / w) * V.dur, tb = V.t0 + ((x + 1) / w) * V.dur;
    const ia = Math.floor((ta / P.duration) * n), ib = Math.max(ia + 1, Math.ceil((tb / P.duration) * n));
    let v = 0; for (let i = ia; i < ib && i < n; i++) v = Math.max(v, pk[i]);
    ys[x] = Math.max(0.5 * dpr, v * mid * 0.9);
  }
  ctx.fillStyle = hexA(col, 0.18);
  for (let x = 0; x < w; x++) ctx.fillRect(x, mid - ys[x] - 2 * dpr, 1, ys[x] * 2 + 4 * dpr);
  ctx.fillStyle = col;
  for (let x = 0; x < w; x++) ctx.fillRect(x, mid - ys[x], 1, ys[x] * 2);
  }
  drawBars(ctx, w, hh, r);
  if (V.dur < P.duration * 0.5) { // labels once zoomed in enough to read them
    ctx.font = `600 ${10 * dpr}px JBM, monospace`;
    for (const id of r.items) {
      const it = timing.get(id); if (!it) continue;
      const x0 = tx(it.t0, w), x1 = tx(it.t1, w);
      if (x1 < 0 || x0 > w || x1 - x0 < 50 * dpr) continue;
      const label = (it.text ?? it.name).toUpperCase();
      ctx.save(); ctx.beginPath(); ctx.rect(x0, 0, x1 - x0, hh); ctx.clip();
      const tw = ctx.measureText(label).width + 8 * dpr, lx = Math.max(x0, 0) + 3 * dpr;
      ctx.fillStyle = "rgba(6,6,6,.85)"; ctx.fillRect(lx, 3 * dpr, tw, 14 * dpr);
      ctx.fillStyle = col; ctx.fillText(label, lx + 4 * dpr, 14 * dpr); ctx.restore();
    }
  }
}
function drawOverview() {
  const c = $("#overview"), [ctx, w, hh, dpr] = fit(c);
  ctx.fillStyle = "#060606"; ctx.fillRect(0, 0, w, hh);
  const pk = P.mix.peaks, n = pk.length, mid = hh / 2;
  ctx.fillStyle = "#5E5E5A";
  for (let x = 0; x < w; x++) { const v = pk[Math.min(n - 1, Math.floor((x / w) * n))]; const y = Math.max(0.5, v * mid * 0.7); ctx.fillRect(x, mid - y, 1, y * 2); }
  for (const l of P.lines) { ctx.fillStyle = COLOR.vocals; ctx.fillRect((l.t0 / P.duration) * w, 2 * dpr, Math.max(2, ((l.t1 - l.t0) / P.duration) * w), 4 * dpr); }
  for (const e of P.events) { ctx.fillStyle = e.status === "unsure" ? "#FFD23F" : COLOR.effects; ctx.fillRect((e.t0 / P.duration) * w, hh - 6 * dpr, Math.max(2, ((e.t1 - e.t0) / P.duration) * w), 4 * dpr); }
  for (const cu of P.cues || []) { ctx.fillStyle = hexA(COLOR.music, 0.35); ctx.fillRect((cu.t0 / P.duration) * w, mid - 1, ((cu.t1 - cu.t0) / P.duration) * w, 2); }
  if (V.dur < P.duration) {
    const x0 = (V.t0 / P.duration) * w, vw = (V.dur / P.duration) * w;
    ctx.fillStyle = "rgba(255,90,31,.12)"; ctx.fillRect(x0, 0, vw, hh);
    ctx.strokeStyle = "#FF5A1F"; ctx.lineWidth = 1.5 * dpr; ctx.strokeRect(x0 + 1, 1, vw - 2, hh - 2);
  }
  const ph = (pos() / P.duration) * w; ctx.fillStyle = "#FF3324"; ctx.fillRect(ph, 0, Math.max(1, dpr), hh);
}
function drawRuler() {
  const c = $("#ruler"), [ctx, w, hh, dpr] = fit(c);
  ctx.fillStyle = "#060606"; ctx.fillRect(0, 0, w, hh);
  const step = rulerStep(w, dpr);
  ctx.font = `${9.5 * dpr}px JBM, monospace`;
  for (let t = Math.ceil(V.t0 / step) * step; t < V.t0 + V.dur; t += step) {
    const x = Math.round(tx(t, w));
    ctx.fillStyle = "#7A3A1E"; ctx.fillRect(x, hh * 0.55, 1, hh * 0.45);
    ctx.fillStyle = "#D07A52"; ctx.fillText(tc(t), x + 4 * dpr, hh * 0.62);
  }
}
function alignStrip() { // ruler and overview sit exactly over the waveform column
  const c0 = document.querySelector("canvas.wave"), strip = $(".screenstrip");
  if (!c0 || !strip) return;
  const b = c0.getBoundingClientRect(), sb = strip.getBoundingClientRect();
  for (const el of [$("#ruler"), $("#overview")]) { el.style.marginLeft = `${b.left - sb.left}px`; el.style.width = `${b.width}px`; }
}
function redraw() {
  if (!P) return;
  alignStrip();
  document.querySelectorAll("canvas.wave").forEach((c) => { const r = P.rows.find((x) => x.id === c.dataset.row); if (r) drawWave(c, r); });
  drawOverview(); drawRuler(); drawPractice(); drawHeads();
}
window.addEventListener("resize", redraw);
$("#overview").addEventListener("click", (e) => { const b = e.currentTarget.getBoundingClientRect(); const t = ((e.clientX - b.left) / b.width) * P.duration; if (V.dur < P.duration) { V.t0 = Math.max(0, Math.min(P.duration - V.dur, t - V.dur / 2)); } seek(t); });
$("#zoom").addEventListener("input", (e) => setZoom(+e.target.value));
$("#groups").addEventListener("wheel", (e) => {
  const c = e.target.closest("canvas.wave"); if (!c) return;
  if (e.ctrlKey || e.metaKey) {
    e.preventDefault();
    const b = c.getBoundingClientRect(), anchor = V.t0 + ((e.clientX - b.left) / b.width) * V.dur;
    setZoom(Math.max(0, Math.min(100, +$("#zoom").value - Math.sign(e.deltaY) * 6)), anchor);
  } else if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
    e.preventDefault(); pan(((e.deltaX || e.deltaY) / c.getBoundingClientRect().width) * V.dur);
  }
}, { passive: false });

/* ---------------- audio engine ---------------- */
const A = { ctx: null, master: null, mixBuf: null, bufs: {}, nodes: {}, srcs: [], playing: false, t0Ctx: 0, t0Pos: 0, posPaused: 0, audition: null, stopAt: null, token: 0, heads: [] };
async function loadAudio(p) {
  const token = ++A.token;
  if (!A.ctx) {
    A.ctx = new AudioContext({ sampleRate: 44100 }); A.master = A.ctx.createGain(); A.master.connect(A.ctx.destination);
    const split = A.ctx.createChannelSplitter(2); A.master.connect(split);
    A.anL = A.ctx.createAnalyser(); A.anR = A.ctx.createAnalyser(); A.anL.fftSize = A.anR.fftSize = 1024;
    split.connect(A.anL, 0); split.connect(A.anR, 1);
  }
  A.fxLoaded = await fxReady();
  for (const n of Object.values(A.nodes)) { n.dry.disconnect(); n.bleed.disconnect(); n.ev.disconnect(); if (n.pan) n.pan.disconnect(); }
  A.bufs = {}; A.nodes = {}; A.mixBuf = null; A.posPaused = 0;
  const lo = $("#loading"); lo.hidden = false;
  const all = [{ id: "__mix", preview: p.mix.preview }, ...p.rows];
  let done = 0; lo.textContent = `Loading audio 0/${all.length}`;
  await Promise.all(all.map(async (r) => {
    const buf = await A.ctx.decodeAudioData(await (await fetch(`/files/${p.id}/${r.preview}`)).arrayBuffer());
    if (token !== A.token) return;
    if (r.id === "__mix") A.mixBuf = buf; else A.bufs[r.id] = buf;
    lo.textContent = `Loading audio ${++done}/${all.length}`;
  }));
  if (token !== A.token) return;
  for (const r of p.rows) {
    const dry = A.ctx.createGain(), bleed = A.ctx.createGain(), ev = A.ctx.createGain(), pan = A.ctx.createStereoPanner();
    dry.connect(ev); bleed.connect(ev); ev.connect(pan); pan.connect(A.master);
    A.nodes[r.id] = { dry, bleed, ev, pan };
  }
  lo.hidden = true; applyGains(); routeMaster();
}
const soloAny = () => [S.rows, S.groups, S.events].some((o) => Object.values(o).some((v) => v.solo));
function rowGain(r) {
  if (A.audition) return r.id === A.audition ? 1 : 0;
  const rs = S.rows[r.id], gs = S.groups[r.group];
  if (rs.mute || gs.mute) return 0;
  if (soloAny() && !(rs.solo || gs.solo || r.items.some((i) => S.events[i]?.solo))) return 0;
  return Math.pow(10, (rs.volume + gs.volume) / 20);
}
/** Piecewise per-sound gain for a row, as [t, gain] breakpoints — same rule as export.event_multiplier. */
function evCurve(r) {
  if (A.audition) return [[0, 1]];
  const soloed = r.items.filter((i) => S.events[i]?.solo);
  const rowSolo = S.rows[r.id].solo || S.groups[r.group].solo;
  const base = soloed.length && !rowSolo ? 0 : 1;
  const marks = new Set([0]);
  for (const i of r.items) { const it = timing.get(i); if (it) { marks.add(it.t0); marks.add(it.t1); } }
  const ts = [...marks].sort((a, b) => a - b);
  return ts.map((t) => {
    const mid = t + 1e-4;
    let g = base;
    for (const i of r.items) {
      const it = timing.get(i); if (!it || mid < it.t0 || mid >= it.t1) continue;
      const s = S.events[i];
      if (soloed.length && !rowSolo && s?.solo) g = Math.max(g, 1);
      if (s?.mute) g = 0; else if (s?.volume) g *= Math.pow(10, s.volume / 20);
    }
    return [t, g];
  });
}
function scheduleEv(r, from) {
  const n = A.nodes[r.id]; if (!n) return;
  const p = n.ev.gain, now = A.ctx.currentTime, curve = evCurve(r);
  p.cancelScheduledValues(now);
  let cur = 1; for (const [t, g] of curve) if (t <= from) cur = g;
  p.setValueAtTime(cur, now);
  if (!A.playing) return;
  for (const [t, g] of curve) if (t > from) { const at = now + (t - from) / PR.rate; p.setValueAtTime(p.value, Math.max(now, at - 0.01)); p.linearRampToValueAtTime(g, at); }
}
function applyGains() {
  if (!P || !A.ctx) return;
  const from = pos();
  for (const r of P.rows) {
    const g = rowGain(r), b = A.audition ? 0 : (S.rows[r.id].bleed / 10) * BLEED_MAX, n = A.nodes[r.id];
    if (n) { const t = A.ctx.currentTime; n.dry.gain.setTargetAtTime(g * (1 - b), t, 0.015); n.bleed.gain.setTargetAtTime(g * b, t, 0.015); if (n.pan) n.pan.pan.setTargetAtTime(A.audition ? 0 : (S.rows[r.id].pan || 0), t, 0.015); scheduleEv(r, from); }
    const el = document.querySelector(`.row[data-row="${r.id}"]`); if (el) el.classList.toggle("off", g === 0);
  }
}
function changed() { applyGains(); saveState(); redraw(); }
function pos() { return A.playing ? A.t0Pos + (A.ctx.currentTime - A.t0Ctx) * PR.rate : A.posPaused; }
function play(from = pos()) {
  if (!A.ctx || !P) return;
  if (A.ctx.state !== "running") { A.ctx.resume().then(() => { if (A.ctx.state === "running") play(from); }); return; } // start picture and sound together
  stopSources();
  from = Math.max(0, Math.min(from, P.duration - 0.01));
  const when = A.ctx.currentTime + 0.03;
  for (const r of P.rows) {
    const n = A.nodes[r.id]; if (!n || !A.bufs[r.id]) continue;
    const s = A.ctx.createBufferSource(); s.buffer = A.bufs[r.id]; s.playbackRate.value = PR.rate; s.connect(fxInput(r, n.dry)); s.start(when, from); A.srcs.push(s);
    if (S.rows[r.id].bleed > 0 && A.mixBuf) { const m = A.ctx.createBufferSource(); m.buffer = A.mixBuf; m.playbackRate.value = PR.rate; m.connect(n.bleed); m.start(when, from); A.srcs.push(m); }
  }
  A.playing = true; A.t0Ctx = when; A.t0Pos = from;
  applyGains();
  const pic = $("#pic"); if (!pic.hidden) { pic.currentTime = from; pic.playbackRate = PR.rate; pic.play().catch(() => {}); }
  setPlayKey(true);
  requestAnimationFrame(tick);
}
function setPlayKey(on) {
  const k = $("#playBtn"); k.classList.toggle("on", on);
  k.querySelector(".glyph-play").textContent = on ? "❚❚" : "▶"; k.setAttribute("aria-label", on ? "Pause (space)" : "Play (space)");
}
/* L/R LED meter: 2 rows x 18 segments, -48..0 dBFS peak */
const METER_N = 18;
const meterRows = [0, 1].map(() => h("div", { class: "row" }, ...Array.from({ length: METER_N }, (_, i) => h("i", { class: i >= METER_N - 3 ? "hot-slot" : "" }))));
$("#meter").append(...meterRows);
const peakBuf = new Float32Array(1024);
function drawMeter(off = false) {
  [A.anL, A.anR].forEach((an, ch) => {
    let lit = 0;
    if (!off && an) { an.getFloatTimeDomainData(peakBuf); let pk = 0; for (const v of peakBuf) pk = Math.max(pk, Math.abs(v)); const db = 20 * Math.log10(pk + 1e-9); lit = Math.round(Math.max(0, Math.min(1, (db + 48) / 48)) * METER_N); }
    meterRows[ch].querySelectorAll("i").forEach((seg, i) => { seg.classList.toggle("on", i < lit); seg.classList.toggle("hot", i < lit && i >= METER_N - 3); });
  });
}
function stopSources() { for (const s of A.srcs) { try { s.stop(); } catch { /* stopped */ } } A.srcs = []; fxDropNodes(); }
function pause() {
  A.posPaused = pos(); A.playing = false; stopSources(); A.audition = null; A.stopAt = null; applyGains();
  const pic = $("#pic"); if (!pic.hidden) pic.pause();
  setPlayKey(false); drawMeter(true);
}
function stopAudio() { if (A.ctx) { A.token++; if (A.playing) pause(); A.posPaused = 0; } }
function seek(t) {
  t = Math.max(0, Math.min(t, P.duration));
  if (A.playing) play(t); else { A.posPaused = t; const pic = $("#pic"); if (!pic.hidden) pic.currentTime = t; drawHeads(); }
}
function audition(rowId, t0, t1) { A.audition = rowId; play(Math.max(0, t0 - 0.05)); A.stopAt = t1 + 0.05; }
$("#playBtn").addEventListener("click", () => (A.playing ? pause() : play()));
document.addEventListener("keydown", (e) => {
  if ($("#bench").hidden || e.target.matches("input, select, textarea") || e.target.closest("dialog")) return;  // a dialog keeps its own keys
  if (e.code === "Space") { e.preventDefault(); A.playing ? pause() : play(); }
  else if (e.key === "Home") seek(0);
  else if (e.key === "ArrowLeft") seek(pos() - (e.shiftKey ? 5 : 1 / FPS));
  else if (e.key === "ArrowRight") seek(pos() + (e.shiftKey ? 5 : 1 / FPS));
  else if (e.key === "+" || e.key === "=") setZoom(Math.min(100, +$("#zoom").value + 10));
  else if (e.key === "-") setZoom(Math.max(0, +$("#zoom").value - 10));
});

function drawHeads() {
  if (!P) return;
  const t = pos();
  $("#tc").textContent = tc(t);
  if (A.playing) drawOverview();
  for (const wrap of document.querySelectorAll(".wavewrap")) {
    let head = wrap.querySelector(".head");
    if (!head) { head = h("div", { class: "head" }); wrap.append(head); }
    const x = ((t - V.t0) / V.dur) * 100;
    head.style.left = `${x}%`; head.hidden = x < 0 || x > 100;
  }
  const cur = P.lines.find((l) => l.t0 <= t && t < l.t1);
  document.querySelectorAll("#transcript li.now").forEach((li) => { if (!cur || li.dataset.line !== cur.id) li.classList.remove("now"); });
  if (cur) { const li = document.querySelector(`#transcript li[data-line="${cur.id}"]`); if (li && !li.classList.contains("now")) { li.classList.add("now"); if (A.playing) followLine(li); } }
}
// Keep the playing line in view by scrolling the transcript panel only. scrollIntoView also scrolls every scrollable
// ancestor, so inside the sticky side panel (and always when the panel is static on narrow windows) it moved the whole
// page with each new line. A wheel or touch in the panel pauses following for a few seconds.
let followHold = 0;
function followLine(li) {
  // the list scrolls under a fixed video on wide windows; on narrow ones the whole panel scrolls
  const box = [li.closest(".transcript"), li.closest(".side")].find((el) => el && el.scrollHeight > el.clientHeight + 1);
  if (!box || performance.now() < followHold) return;
  const b = box.getBoundingClientRect(), r = li.getBoundingClientRect(), pad = 28;
  // until the page is scrolled the panel reaches below the window: follow within the part of it that shows
  let top = Math.max(b.top, 0), bottom = Math.min(b.bottom, innerHeight);
  if (bottom - top < r.height + 2 * pad) { top = b.top; bottom = b.bottom; }
  if (r.top >= top + pad && r.bottom <= bottom - pad) return;
  box.scrollTo({ top: box.scrollTop + (r.top - top) - (bottom - top) * 0.3, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}
for (const ev of ["wheel", "touchmove"]) document.querySelector(".side")?.addEventListener(ev, () => { followHold = performance.now() + 4000; }, { passive: true });
function tick() {
  if (!A.playing) return;
  const t = pos();
  if ((A.stopAt && t >= A.stopAt) || t >= P.duration) { pause(); if (t >= P.duration) A.posPaused = 0; drawHeads(); return; }
  if (toolsTick(t)) return;
  if (t > V.t0 + V.dur || t < V.t0) { V.t0 = Math.max(0, Math.min(P.duration - V.dur, t - V.dur * 0.1)); redraw(); }
  drawHeads(); drawMeter(); requestAnimationFrame(tick);
}

/* ---------------- merge ---------------- */
function updateMergeBtn() {
  const ids = Object.keys(S.sel).filter((k) => P.rows.some((r) => r.id === k));
  const groups = new Set(ids.map((k) => P.rows.find((r) => r.id === k).group));
  const ok = ids.length >= 2 && groups.size === 1;
  $("#mergeBtn").disabled = !ok;
  $("#mergeBtn").textContent = ids.length >= 2 ? `Merge ${ids.length} rows` : "Merge rows";
  $("#mergeBtn").title = ids.length >= 2 && groups.size > 1 ? "Rows must come from the same group" : "Tick two or more rows of one group";
}
$("#mergeBtn").addEventListener("click", async () => {
  const ids = P.rows.filter((r) => S.sel[r.id]).map((r) => r.id);
  if (!confirm(`Merge ${ids.length} rows into “${P.rows.find((r) => r.id === ids[0]).name}”? Their audio is summed into one stem.`)) return;
  try { await api(`/api/projects/${P.id}/merge`, { method: "POST", body: JSON.stringify({ ids }) }); S.sel = {}; saveState(); stopAudio(); await openProject(P.id); }
  catch (e) { alert(e.message); }
});

/* ---------------- search ---------------- */
let qTimer = null;
$("#q").addEventListener("input", (e) => {
  clearTimeout(qTimer);
  const q = e.target.value.trim();
  if (q.length < 2) { $("#hits").hidden = true; return; }
  qTimer = setTimeout(async () => {
    let r; try { r = await api(`/api/projects/${P.id}/search?q=${encodeURIComponent(q)}`); } catch { return; }
    const box = $("#hits"); box.replaceChildren();
    const go = (t0, rowId) => () => { $("#hits").hidden = true; if (rowId) { S.open[rowId] = true; renderBench(); } seek(t0); if (V.dur < P.duration) { V.t0 = Math.max(0, Math.min(P.duration - V.dur, t0 - V.dur / 3)); redraw(); } };
    if (r.lines.length) { box.append(h("h4", {}, "WORDS")); for (const l of r.lines) box.append(h("button", { onclick: go(l.t0) }, h("span", { class: "k" }, tc(l.t0)), l.text)); }
    if (r.sounds.length) { box.append(h("h4", {}, "SOUNDS LIKE IT")); for (const s of r.sounds) box.append(h("button", { onclick: go(s.t0, s.row) }, h("span", { class: "k" }, tc(s.t0)), `${s.name}  `, h("span", { class: "dim" }, `${Math.round(s.score * 100)}%`))); }
    if (!r.lines.length && !r.sounds.length) box.append(h("div", { class: "dim", style: "padding:8px" }, "Nothing found."));
    box.hidden = false;
  }, 250);
});
$("#q").addEventListener("keydown", (e) => { if (e.key === "Escape") { $("#hits").hidden = true; e.target.blur(); } });
document.addEventListener("click", (e) => { if (!e.target.closest(".search")) $("#hits").hidden = true; });

/* ---------------- export ---------------- */
function syncKinds() {
  const sel = $("#exKind"), cur = sel.value, list = KINDS[P.mode === "song" ? "song" : "film"];
  sel.replaceChildren(...list.map(([v, t]) => h("option", { value: v }, t)));
  if (list.some(([v]) => v === cur)) sel.value = cur;
}
function syncFormats() {
  const k = $("#exKind").value, sel = $("#exFmt");
  let fm = k === "subtitles" && P.mode === "song" ? songSubs : FORMATS[k];
  if (!P.has_video) fm = fm.filter((f) => f !== "mp4" && f !== "mov");
  sel.replaceChildren(...fm.map((f) => h("option", { value: f }, FMT_LABEL[f] || f.toUpperCase())));
  $("#exFmtWrap").hidden = fm.length < 2;
  $("#exLoudWrap").hidden = !["mix", "me", "dx", "inst", "acap", "stems", "groups"].includes(k);
}
$("#exKind").addEventListener("change", syncFormats);
$("#exportBtn").addEventListener("click", () => { syncKinds(); syncFormats(); $("#exMsg").textContent = ""; $("#exportDlg").showModal(); });
$("#exGo").addEventListener("click", async (e) => {
  e.preventDefault();
  const kind = $("#exKind").value, fmt = $("#exFmt").value;
  const body = { kind, format: fmt, state: exportState(), loudness: $("#exLoud").value };
  if (P.mode === "song" && (PR.rate !== 1 || PR.key) && ["mix", "inst", "acap", "stems", "groups"].includes(kind)) body.practice = { rate: PR.rate, semitones: PR.key };
  if (kind === "catalog") body.catalog = fmt;
  if (kind === "subtitles") body.subtitles = fmt;
  $("#exGo").disabled = true; $("#exMsg").textContent = kind === "midi" ? "Transcribing every part to notes — about a minute…" : "Rendering…";
  try {
    const r = await api(`/api/projects/${P.id}/export`, { method: "POST", body: JSON.stringify(body) });
    $("#exMsg").replaceChildren("Done: ", h("a", { href: r.url, download: r.name }, r.name), h("br"), h("span", { class: "mono", style: "font-size:11px" }, r.path));
  } catch (err) { $("#exMsg").textContent = err.message; }
  $("#exGo").disabled = false;
});

route();
