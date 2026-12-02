/* DEKUPAJ v3.2 GUI pass (TE reference): numbered modules, SONG keys, a NOW readout in the sticky overview,
   LCDs filled at load (they waited for the first play). */

/* ---------------- numbered modules, like a TE manual: 01 isolate … 06 song ---------------- */
const MOD_N = { iso: "01", view: "02", practice: "03", pads: "04", scenes: "05", song: "06" };
function numberModules() {
  for (const [cls, n] of Object.entries(MOD_N)) {
    const lab = document.querySelector(`.mod.${cls} > .mlabel`);
    if (lab && !lab.querySelector(".mnum")) lab.prepend(h("b", { class: "mnum", "aria-hidden": "true" }, n));
  }
}

/* ---------------- SONG: one key per part ---------------- */
function songMod() {
  let m = document.querySelector(".mod.song");
  if (!m) {
    m = h("div", { class: "mod song" }, h("span", { class: "engrave mlabel" }, "song ", h("span", { lang: "ja" }, "ソング")),
      h("div", { class: "songkeys", id: "songKeys", role: "group", "aria-label": "Song parts: click to jump, double-click to loop" }),
      h("div", { class: "songfoot mono", id: "songFoot" }, ""));
    $("#tools2").append(m);
  }
  const box = $("#songKeys"), secs = V3.sections || [];
  box.replaceChildren(...secs.map((s, i) => {
    const bars = PR.info ? PR.info.downbeats.filter((d) => d >= s.t0 - 0.05 && d < s.t1 - 0.05).length : 0;
    const b = h("button", { class: `key part k-${s.kind}`, "data-i": i, title: `${s.name} · ${tc(s.t0)} → ${tc(s.t1)}${bars ? ` · ${bars} bars` : ""} — click: jump, double-click: loop`,
      "aria-label": `${s.letter} ${s.name}` },
      h("i", { class: "led" }), h("b", { class: "pl" }, s.letter), h("span", { class: "pnm" }, s.name.replace("INSTRUMENTAL", "INST")),
      h("span", { class: "pbars" }, bars ? `${bars} BAR` : ""));
    b.addEventListener("click", () => seek(s.t0));
    b.addEventListener("dblclick", () => { PR.a = s.t0; PR.b = s.t1; PR.loop = true; practiceUI(); play(s.t0); toolMsg(`looping ${s.name} · ${tc(s.t0)} → ${tc(s.t1)}`); });
    return b;
  }));
  $("#songFoot").textContent = secs.length ? `${secs.length} parts · ${new Set(secs.map((s) => s.letter)).size} kinds · click jump · double-click loop` : "reading the parts…";
  songLit(true); numberModules();
}
function songLit(force = false) {
  const secs = V3.sections || [], t = A.playing ? pos() : A.posPaused || 0;
  const i = secs.findIndex((s) => s.t0 <= t && t < s.t1);
  if (!force && i === V3.songI) return;
  V3.songI = i;
  document.querySelectorAll("#songKeys .part").forEach((b) => {
    const on = +b.dataset.i === i, lp = PR.loop && secs[+b.dataset.i] && Math.abs(secs[+b.dataset.i].t0 - PR.a) < 0.05 && Math.abs(secs[+b.dataset.i].t1 - PR.b) < 0.05;
    b.classList.toggle("on", on); b.classList.toggle("looping", !!lp); b.setAttribute("aria-current", on ? "true" : "false");
  });
}

/* ---------------- NOW: a readout in the sticky overview's empty corner ---------------- */
function nowStrip() {
  const strip = document.querySelector(".screenstrip"); if (!strip || $("#nowStrip")) return;
  const cell = (id, tag) => h("div", { class: "nowc", id }, h("span", { class: "nt" }, tag), h("span", { class: "nv mono" }, "–"));
  strip.append(h("div", { class: "nowstrip", id: "nowStrip", "aria-hidden": "true" },
    cell("nowSec", "PART"), cell("nowChord", "CHORD"), cell("nowBar", "BAR"), cell("nowNote", "NOTE")));
}
function nowSet(id, v, color) { const e = $(`#${id} .nv`); if (e && e.textContent !== v) { e.textContent = v; e.style.color = color || ""; } }
function nowUpdate(t) {
  const st = $("#nowStrip"); if (!st) return;
  st.hidden = !(P && P.mode === "song");
  if (st.hidden) return;
  const s = (V3.sections || []).find((q) => q.t0 <= t && t < q.t1);
  nowSet("nowSec", s ? `${s.letter}·${s.name.replace("INSTRUMENTAL", "INST")}` : "–", s ? SEC_COL[s.kind] : "");
  nowSet("nowChord", $("#chordNow") ? $("#chordNow").textContent : "–");
  nowSet("nowBar", $("#barNow") ? $("#barNow").textContent.trim() : "–");
  $("#nowNote").hidden = !S.pitch;
  if (S.pitch) nowSet("nowNote", $("#noteNow") ? $("#noteNow").textContent : "–");
}

/* ---------------- LCDs at load: fill them for the paused position ---------------- */
function lcdRefresh() {
  if (!P || P.mode !== "song" || A.playing || !PR.info) return false;
  const c = PR.click, l = PR.loop;
  PR.click = false; PR.loop = false;
  try { toolsTick(A.posPaused || 0); } finally { PR.click = c; PR.loop = l; }
  nowUpdate(A.posPaused || 0);
  return true;
}
function whenReady(fn, tries = 60) {
  const go = () => { if (P && PR.info && V3.sections) fn(); else if (tries-- > 0) setTimeout(go, 250); };
  go();
}

/* ---------------- wiring ---------------- */
const _toolsOpenV31 = toolsOpen;
toolsOpen = function (p) {
  _toolsOpenV31(p);
  numberModules(); nowStrip();
  const song = p.mode === "song";
  const m = document.querySelector(".mod.song"); if (m) m.hidden = !song;
  const ns = $("#nowStrip"); if (ns) ns.hidden = !song;
  if (song) whenReady(() => { songMod(); lcdRefresh(); stickyVars(); });
};
const _toolsTickV31 = toolsTick;
toolsTick = function (t) {
  const r = _toolsTickV31(t);
  songLit(); nowUpdate(t);
  return r;
};
const _v3SectionsV31 = v3Sections;
v3Sections = async function (p) { await _v3SectionsV31(p); if (P && P.id === p.id) whenReady(() => { songMod(); lcdRefresh(); }); };
const _practiceUIV31 = practiceUI;
practiceUI = function (...a) { const r = _practiceUIV31(...a); songLit(true); return r; };
const _seekV31 = seek;
seek = function (t) { _seekV31(t); if (!A.playing) { lcdRefresh(); songLit(true); } };
KEYMAP.splice(KEYMAP.length - 1, 0, ["song keys", "click: jump · double-click: loop a part"]);
