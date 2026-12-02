/* DEKUPAJ v3 (loaded after tools.js):
   SECTIONS — the song's parts as a lane under the chords (click: jump, double-click: loop) and an LCD in the practice deck
   PITCH    — the vocal rows' pitch curve and notes over the row (VIEW deck); MIDI export takes these notes
   PADS     — 16 pads cut from the song itself: one-shots from the drum rows, a vocal chop, bar-exact loops (keys 1-4 Q-R A-F Z-V)
   REPLACE  — retrigger the selected one-shot on a drum row's hits, as a new row
   SCENES   — four bench snapshots (mute, solo, level, pan, strip) and presets: a cappella, instrumental, karaoke… */
const V3 = { pid: null, sections: null, pitch: {}, pads: null, padBufs: {}, padSel: null, padSrc: {}, store: false, scene: null, cur: null };
const SEC_COL = { intro: "#5B9BFF", verse: "#3FE08F", chorus: "#FF5A1F", bridge: "#B07CFF", break: "#8A8A84", inst: "#FFB020", build: "#FF8A3D", outro: "#2FD3C6", song: "#B8B8B0" };
const PADKEYS = "1234qwerasdfzxcv";
const SCN = ["A", "B", "C", "D"];

/* ---------------- open / refresh ---------------- */
const _toolsOpenV2 = toolsOpen;
toolsOpen = function (p) {
  _toolsOpenV2(p);
  const song = p.mode === "song";
  $("#tools2").hidden = !song; $("#sectionlane").hidden = !song; $("#pitchBtn").hidden = !song;
  if (V3.pid !== p.id) { V3.pid = p.id; V3.sections = null; V3.pitch = {}; V3.pads = null; V3.padBufs = {}; V3.padSel = null; V3.scene = null; V3.cur = null; }
  S.scenes ||= {};
  if (!$("#secNow")) {
    const bar = document.querySelector(".lcd.barlcd");
    if (bar) bar.after(h("div", { class: "lcd seclcd" }, h("span", { class: "tag-l" }, "SECTION"), h("div", { class: "secnow mono", id: "secNow" }, "–"), h("div", { class: "lcd-foot mono", id: "secNext" }, "")));
  }
  $("#pitchBtn").setAttribute("aria-pressed", String(!!S.pitch));
  sceneKeysUI(); padTargets(p);
  if (song) { v3Sections(p); v3Pads(p); if (S.pitch) v3Pitch(p); }
};

/* ---------------- sections ---------------- */
async function v3Sections(p) {
  try { const s = await api(`/api/projects/${p.id}/sections`); if (P && P.id === p.id) { V3.sections = s; redraw(); } }
  catch (e) { toolMsg(e.message); }
}
const secAt = (t) => (V3.sections || []).find((s) => s.t0 <= t && t < s.t1);
const _drawPracticeV2 = drawPractice;
drawPractice = function () {
  _drawPracticeV2();
  const lane = $("#sectionlane"); if (!lane || lane.hidden || !P) return;
  const ru = $("#ruler"); lane.style.marginLeft = ru.style.marginLeft; lane.style.width = ru.style.width;
  const [ctx, w, hh, dpr] = fit(lane);
  ctx.fillStyle = "#060606"; ctx.fillRect(0, 0, w, hh);
  ctx.font = `600 ${10.5 * dpr}px JBM, monospace`; ctx.textBaseline = "middle";
  const now = A.playing ? pos() : A.posPaused;
  for (const s of V3.sections || []) {
    if (s.t1 < V.t0 || s.t0 > V.t0 + V.dur) continue;
    const x0 = tx(s.t0, w), x1 = tx(s.t1, w), col = SEC_COL[s.kind] || "#B8B8B0", live = s.t0 <= now && now < s.t1;
    ctx.fillStyle = hexA(col, live ? 0.34 : 0.16); ctx.fillRect(x0 + 1, 2 * dpr, Math.max(1, x1 - x0 - 2), hh - 4 * dpr);
    ctx.fillStyle = col; ctx.fillRect(Math.round(x0), 2 * dpr, 2 * dpr, hh - 4 * dpr);
    const room = Math.min(x1, w) - Math.max(x0, 0) - 12 * dpr;
    const label = [`${s.letter} · ${s.name}`, s.name, s.letter].find((l) => ctx.measureText(l).width <= room);
    if (label) { ctx.fillStyle = live ? "#F0F0EC" : col; ctx.fillText(label, Math.max(x0, 0) + 7 * dpr, hh / 2); }
  }
  if (PR.loop && PR.b > PR.a) { ctx.fillStyle = "rgba(255,90,31,.55)"; ctx.fillRect(tx(PR.a, w), hh - 2 * dpr, tx(PR.b, w) - tx(PR.a, w), 2 * dpr); }
};
function laneTime(e) { const b = e.currentTarget.getBoundingClientRect(); return V.t0 + ((e.clientX - b.left) / b.width) * V.dur; }
$("#sectionlane").addEventListener("click", (e) => { const s = secAt(laneTime(e)); if (s) seek(s.t0); });
$("#sectionlane").addEventListener("dblclick", (e) => {
  const s = secAt(laneTime(e)); if (!s) return;
  PR.a = s.t0; PR.b = s.t1; PR.loop = true; practiceUI(); play(s.t0); toolMsg(`looping ${s.name} · ${tc(s.t0)} → ${tc(s.t1)}`);
});
const _toolsTickV2 = toolsTick;
toolsTick = function (t) {
  const r = _toolsTickV2(t);
  const s = secAt(t);
  if (s !== V3.cur) {
    V3.cur = s; const n = $("#secNow"), f = $("#secNext");
    if (n) { n.textContent = s ? s.name : "–"; n.style.color = s ? SEC_COL[s.kind] : ""; }
    const i = (V3.sections || []).indexOf(s);
    if (f) f.textContent = s && V3.sections[i + 1] ? `next ${V3.sections[i + 1].name}` : "";
    drawPractice();
  }
  return r;
};

/* ---------------- pitch ---------------- */
$("#pitchBtn").addEventListener("click", async (e) => {
  S.pitch = !S.pitch; e.currentTarget.setAttribute("aria-pressed", String(S.pitch)); saveState();
  if (S.pitch) await v3Pitch(P); redraw();
});
async function v3Pitch(p) {
  const rows = p.rows.filter((r) => r.group === "vocals" && r.kind !== "room");
  for (const r of rows) {
    if (V3.pitch[r.id]) continue;
    toolMsg(`reading the pitch of ${r.name}…`);
    try { const pc = await api(`/api/projects/${p.id}/pitch/${r.id}`); if (P && P.id === p.id) V3.pitch[r.id] = pc; }
    catch (err) { toolMsg(err.message); return; }
  }
  const nm = (m) => ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"][m % 12] + (Math.floor(m / 12) - 1);
  toolMsg(rows.filter((r) => V3.pitch[r.id]).map((r) => { const ns = V3.pitch[r.id].notes; const lo = Math.min(...ns.map((n) => n[2])), hi = Math.max(...ns.map((n) => n[2])); return `${r.name} ${ns.length} notes, ${nm(lo)}–${nm(hi)}`; }).join(" · ") + " — the MIDI export uses these notes");
  redraw();
}
const _drawBarsV2 = drawBars;
drawBars = function (ctx, w, hh, r) {
  _drawBarsV2(ctx, w, hh);
  if (S.pitch && r && V3.pitch[r.id]) drawPitch(ctx, w, hh, V3.pitch[r.id]);
};
function drawPitch(ctx, w, hh, pc) {
  const dpr = devicePixelRatio || 1, hop = pc.hop, ns = pc.notes;
  if (!ns.length) return;
  let lo = 127, hi = 0;
  for (const n of ns) { lo = Math.min(lo, n[2]); hi = Math.max(hi, n[2]); }
  lo -= 2; hi += 2;
  const y = (m) => hh * (1 - (m - lo) / (hi - lo));
  ctx.save();
  ctx.fillStyle = "rgba(6,6,6,.62)"; ctx.fillRect(0, 0, w, hh);
  ctx.font = `${8.5 * dpr}px JBM, monospace`;
  for (let m = Math.ceil(lo); m <= hi; m++) {
    const black = [1, 3, 6, 8, 10].includes(m % 12);
    ctx.fillStyle = m % 12 === 0 ? "rgba(255,255,255,.20)" : black ? "rgba(255,255,255,.035)" : "rgba(255,255,255,.07)";
    ctx.fillRect(0, Math.round(y(m)), w, 1);
    if (m % 12 === 0) { ctx.fillStyle = "rgba(255,255,255,.5)"; ctx.fillText(`C${m / 12 - 1}`, 4 * dpr, y(m) - 2 * dpr); }
  }
  const nh = Math.max(3 * dpr, (hh / (hi - lo)) * 0.78);
  for (const n of ns) {
    if (n[1] < V.t0 || n[0] > V.t0 + V.dur) continue;
    const x0 = tx(n[0], w), x1 = tx(n[1], w), yy = y(n[2]) - nh / 2;
    ctx.fillStyle = "rgba(63,224,143,.30)"; ctx.fillRect(x0, yy, Math.max(2, x1 - x0), nh);
    ctx.fillStyle = "#3FE08F"; ctx.fillRect(x0, yy, 2 * dpr, nh);
  }
  const a = Math.max(0, Math.floor(V.t0 / hop)), b = Math.min(pc.midi.length, Math.ceil((V.t0 + V.dur) / hop));
  const step = Math.max(1, Math.floor((b - a) / (w / dpr)));
  ctx.strokeStyle = "#F0F0EC"; ctx.lineWidth = 1.4 * dpr; ctx.lineJoin = "round"; ctx.beginPath();
  let pen = false;
  for (let i = a; i < b; i += step) {
    const m = pc.midi[i];
    if (m == null) { pen = false; continue; }
    const X = tx(i * hop, w), Y = y(m);
    if (pen) ctx.lineTo(X, Y); else { ctx.moveTo(X, Y); pen = true; }
  }
  ctx.stroke();
  ctx.restore();
}

/* ---------------- pads ---------------- */
async function v3Pads(p, fresh = false) {
  try { const r = await api(`/api/projects/${p.id}/pads${fresh ? "?fresh=1" : ""}`); if (P && P.id === p.id) { V3.pads = r; V3.padBufs = {}; padsUI(); } }
  catch (e) { toolMsg(e.message); }
}
function padsUI() {
  const g = $("#padGrid"); g.replaceChildren();
  const pads = (V3.pads && V3.pads.pads) || [];
  for (let i = 0; i < 16; i++) {
    const q = pads[i], k = PADKEYS[i].toUpperCase();
    const b = h("button", { class: `pad${q ? "" : " empty"}${q && q.kind === "loop" ? " loop" : ""}`, "data-slot": q ? q.slot : "", disabled: !q,
      title: q ? `${q.name} — ${q.kind === "loop" ? `${q.bars}-bar loop (press again to stop)` : "one-shot"} · key ${k}` : "", "aria-label": q ? `Pad ${k}: ${q.name}` : `Pad ${k}: empty` },
      h("i", { class: "led" }), h("span", { class: "pk" }, k), h("span", { class: "pn" }, q ? padShort(q.name) : ""),
      h("span", { class: "pt" }, q ? (q.kind === "loop" ? `${q.bars} BAR` : "1-SHOT") : ""));
    if (q) b.addEventListener("pointerdown", (e) => { e.preventDefault(); padHit(q); });
    g.append(b);
  }
  $("#padInfo").textContent = V3.pads ? `${(+V3.pads.bpm).toFixed(1).replace(/\.0$/, "")} BPM · ${V3.pads.key || ""} · keys 1–4 Q–R A–F Z–V` : "";
}
const PAD_SHORT = { "HAND CLAPS": "CLAPS", "HI-HAT": "HATS", "OTHER DRUMS": "PERC", "VOCAL CHOP": "CHOP", "INSTRUMENTAL": "INST", "BACKING VOCALS": "BVOX", "LEAD VOCAL": "LEAD", "VOCALS": "VOX" };
function padShort(n) { n = n.replace(/ LOOP$/, "").replace("OTHER · SOUNDS LIKE ", "").replace(" · CYMBALS", ""); return PAD_SHORT[n] || n.replace("INSTRUMENTAL", "INST").replace("BREAKDOWN", "BRKDN").replace("CHORUS", "CHORUS"); }
function padLed(slot, on) { const b = document.querySelector(`.pad[data-slot="${slot}"]`); if (b) b.classList.toggle("on", on); }
async function padBuf(q) {
  if (!V3.padBufs[q.slot]) {
    const ab = await (await fetch(`/files/${P.id}/${q.file}?d=${q.dur}`)).arrayBuffer();
    V3.padBufs[q.slot] = await A.ctx.decodeAudioData(ab);
  }
  return V3.padBufs[q.slot];
}
async function padHit(q) {
  if (!A.ctx) return;
  if (A.ctx.state !== "running") await A.ctx.resume();
  V3.padSel = q; $("#padName").textContent = q.name;
  $("#padReplace").disabled = q.kind !== "oneshot";
  const old = V3.padSrc[q.slot];
  if (old) { try { old.stop(); } catch { /* ended */ } delete V3.padSrc[q.slot]; padLed(q.slot, false); if (q.kind === "loop") return; }
  const buf = await padBuf(q);
  const s = A.ctx.createBufferSource(), g = A.ctx.createGain();
  s.buffer = buf; s.loop = q.kind === "loop"; g.gain.value = 0.9; s.playbackRate.value = PR.rate;
  s.connect(g).connect(typeof padBus === "function" ? padBus() : A.master);
  let when = A.ctx.currentTime;
  if (q.kind === "loop" && A.playing && PR.info && PR.info.beats.length) { // a loop comes in on the bench's next beat
    const t = pos(), nb = PR.info.beats.find((b) => b > t + 0.03);
    if (nb) when += (nb - t) / PR.rate;
  }
  s.start(when); V3.padSrc[q.slot] = s; padLed(q.slot, true);
  s.onended = () => { if (V3.padSrc[q.slot] === s) { delete V3.padSrc[q.slot]; padLed(q.slot, false); } };
}
document.addEventListener("keydown", (e) => {
  if ($("#bench").hidden || $("#tools2").hidden || e.target.matches("input, select, textarea") || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  const i = PADKEYS.indexOf(e.key.toLowerCase()), q = V3.pads && V3.pads.pads[i];
  if (i >= 0 && q) { e.preventDefault(); padHit(q); }
});
function padTargets(p) {
  const sel = $("#padTarget"), keep = sel.value;
  const rows = p.rows.filter((r) => r.group === "drums" && r.kind !== "added");
  sel.replaceChildren(...rows.map((r) => h("option", { value: r.id }, r.name)));
  if (rows.some((r) => r.id === keep)) sel.value = keep;
}
$("#padReplace").addEventListener("click", async () => {
  const q = V3.padSel;
  if (!q || q.kind !== "oneshot") { toolMsg("tap a one-shot pad first, then REPLACE"); return; }
  const row = $("#padTarget").value; if (!row) return;
  const btn = $("#padReplace"); btn.disabled = true;
  toolMsg(`retriggering ${q.name} on ${P.rows.find((r) => r.id === row).name}…`);
  try {
    const np = await api(`/api/projects/${P.id}/replace`, { method: "POST", body: JSON.stringify({ row, pad: q.slot }) });
    await reloadKeepingView(np);
    const add = np.undo && np.undo.added && np.rows.find((r) => r.id === np.undo.added);
    toolMsg(add ? `new row: ${add.name} — mute the original to hear it alone; undo takes it back` : "done");
  } catch (e) { toolMsg(e.message); }
  btn.disabled = false;
});
$("#padExport").addEventListener("click", async () => {
  toolMsg("writing the pads…");
  try {
    const r = await api(`/api/projects/${P.id}/export`, { method: "POST", body: JSON.stringify({ kind: "pads", format: "wav" }) });
    const a = h("a", { href: r.url, download: r.name }); document.body.append(a); a.click(); a.remove();
    toolMsg(`pads exported: ${r.name}`);
  } catch (e) { toolMsg(e.message); }
});

/* ---------------- scenes ---------------- */
function sceneKeysUI() {
  $("#sceneKeys").replaceChildren(...SCN.map((k) => h("button", {
    class: `key scene${S.scenes && S.scenes[k] ? " full" : ""}${V3.scene === k ? " on" : ""}`, "aria-pressed": String(V3.scene === k),
    title: S.scenes && S.scenes[k] ? `Recall scene ${k}` : `Scene ${k} is empty: press STORE, then ${k}`, onclick: () => sceneKey(k) },
    h("i", { class: "led" }), h("span", {}, k))));
}
function snap() {
  const pick = (o, rows) => Object.fromEntries(Object.entries(o).map(([id, v]) => [id, rows
    ? { mute: !!v.mute, solo: !!v.solo, volume: v.volume || 0, pan: v.pan || 0, bleed: v.bleed || 0, fx: v.fx ? JSON.parse(JSON.stringify(v.fx)) : undefined }
    : { mute: !!v.mute, solo: !!v.solo, volume: v.volume || 0 }]));
  return { rows: pick(S.rows, true), groups: pick(S.groups, false) };
}
function applyScene(sc) {
  for (const [id, v] of Object.entries(sc.rows || {})) if (S.rows[id]) { Object.assign(S.rows[id], v); if (!v.fx) delete S.rows[id].fx; }
  for (const [g, v] of Object.entries(sc.groups || {})) if (S.groups[g]) Object.assign(S.groups[g], v);
  renderBench(); changed();
  if (A.playing) play(pos());  // channel strips follow the scene
}
function sceneKey(k) {
  if (V3.store) {
    S.scenes[k] = snap(); V3.store = false; $("#sceneStore").setAttribute("aria-pressed", "false"); V3.scene = k; toolMsg(`scene ${k} stored`);
  } else if (S.scenes[k]) { applyScene(S.scenes[k]); V3.scene = k; toolMsg(`scene ${k}`); }
  else toolMsg(`scene ${k} is empty — press STORE, then ${k}`);
  saveState(); sceneKeysUI();
}
$("#sceneStore").addEventListener("click", (e) => { V3.store = !V3.store; e.currentTarget.setAttribute("aria-pressed", String(V3.store)); if (V3.store) toolMsg("STORE: press A, B, C or D"); });
function presetScene(name) {
  const rows = {}, groups = {};
  for (const r of P.rows) rows[r.id] = { mute: false, solo: false, volume: S.rows[r.id].volume || 0, pan: 0, bleed: S.rows[r.id].bleed || 0, fx: S.rows[r.id].fx };
  for (const [g] of GROUPS) groups[g] = { mute: false, solo: false, volume: (S.groups[g] && S.groups[g].volume) || 0 };
  const lead = P.rows.filter((r) => r.group === "vocals" && /LEAD/.test(r.name));
  if (name === "acap") groups.vocals = { ...groups.vocals, solo: true };
  if (name === "inst") groups.vocals = { ...groups.vocals, mute: true };
  if (name === "karaoke") for (const r of lead) rows[r.id].mute = true;
  if (name === "rhythm") { groups.drums = { ...groups.drums, solo: true }; groups.bass = { ...groups.bass, solo: true }; }
  if (name === "nodrums") groups.drums = { ...groups.drums, mute: true };
  if (name === "wide") {
    let k = 0;
    for (const r of P.rows) if (["guitars", "keys", "strings", "horns"].includes(r.group)) rows[r.id].pan = (k++ % 2 ? 0.55 : -0.55);
    for (const r of P.rows) if (r.group === "vocals" && !/LEAD/.test(r.name)) rows[r.id].pan = (k++ % 2 ? 0.3 : -0.3);
  }
  return { rows, groups };
}
$("#scenePreset").addEventListener("change", (e) => {
  const v = e.target.value; if (!v) return;
  applyScene(presetScene(v)); V3.scene = null; sceneKeysUI();
  toolMsg(`${e.target.selectedOptions[0].textContent} on the bench — STORE it into a scene to keep it`);
  e.target.value = "";
});
