/* DEKUPAJ v3.1 (loaded after v3.js): fixes and deck improvements.
   - pads stop with the transport (pause, stop, another project) and follow the practice speed
   - rows land below the sticky deck + overview when the page jumps to them
   - NOTE display: the sung note under the playhead while PITCH is on
   - scene keys show when the bench has drifted from the recalled scene
   - PAD LEVEL knob; "?" opens the key map */

/* ---------------- pads and the transport ---------------- */
function padsStop() {
  for (const [slot, s] of Object.entries(V3.padSrc)) { try { s.stop(); } catch { /* ended */ } padLed(+slot, false); }
  V3.padSrc = {};
}
const _pauseV3 = pause;
pause = function () { _pauseV3(); padsStop(); };
const _stopAudioV3 = stopAudio;
stopAudio = function () { _stopAudioV3(); padsStop(); };
const _practiceChangedV3 = practiceChanged;
practiceChanged = async function (...a) {
  const r = await _practiceChangedV3(...a);
  for (const s of Object.values(V3.padSrc)) s.playbackRate.value = PR.rate;  // tape speed; the master keeps the key
  return r;
};
function padBus() {
  if (!V3.bus && A.ctx) { V3.bus = A.ctx.createGain(); V3.bus.connect(A.master); }
  if (V3.bus) V3.bus.gain.value = Math.pow(10, (S.padDb || 0) / 20);
  return V3.bus;
}

/* ---------------- sticky deck: rows land below it ---------------- */
function stickyVars() {
  const strip = document.querySelector(".screenstrip");
  if (strip) document.documentElement.style.setProperty("--strip-h", `${Math.round(strip.getBoundingClientRect().height)}px`);
}
addEventListener("resize", stickyVars);

/* ---------------- NOTE display ---------------- */
const NOTE_N = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
function noteUI() {
  const el = $("#noteLcd"); if (el) el.hidden = !(S.pitch && P && P.mode === "song");
}
function noteAt(t) {
  const lead = P && P.rows.find((r) => r.group === "vocals" && /LEAD/.test(r.name));
  const pc = lead && V3.pitch[lead.id];
  if (!pc) return null;
  const m = pc.midi[Math.round(t / pc.hop)];
  return m == null ? null : m;
}

/* ---------------- scenes: drift since recall ---------------- */
function sceneDrift() {
  const sc = V3.scene && S.scenes && S.scenes[V3.scene];
  if (!sc) return false;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  for (const [id, v] of Object.entries(sc.rows || {})) {
    const r = S.rows[id]; if (!r) continue;
    const cur = { mute: !!r.mute, solo: !!r.solo, volume: r.volume || 0, pan: r.pan || 0, bleed: r.bleed || 0, fx: r.fx ? JSON.parse(JSON.stringify(r.fx)) : undefined };
    if (!same({ ...cur, fx: cur.fx || null }, { ...v, fx: v.fx || null })) return true;
  }
  for (const [g, v] of Object.entries(sc.groups || {})) {
    const r = S.groups[g]; if (r && !same({ mute: !!r.mute, solo: !!r.solo, volume: r.volume || 0 }, v)) return true;
  }
  return false;
}
const _changedV3 = changed;
changed = function () {
  _changedV3();
  const d = sceneDrift();
  if (d !== !!V3.drift) { V3.drift = d; sceneKeysUI(); if (d) toolMsg(`scene ${V3.scene} changed on the bench — STORE, then ${V3.scene} keeps it; ${V3.scene} alone goes back`); }
};
const _sceneKeysUIV3 = sceneKeysUI;
sceneKeysUI = function () {
  _sceneKeysUIV3();
  if (V3.scene && V3.drift) {
    const b = [...document.querySelectorAll("#sceneKeys .scene")].find((x) => x.textContent.trim() === V3.scene);
    if (b) { b.classList.add("drift"); b.title = `Scene ${V3.scene} · the bench changed since — STORE, ${V3.scene} keeps it; ${V3.scene} alone goes back`; }
  }
};
const _sceneKeyV3 = sceneKey;
sceneKey = function (k) { _sceneKeyV3(k); V3.drift = false; sceneKeysUI(); };

/* ---------------- key map ---------------- */
const KEYMAP = [
  ["Space", "play / pause"], ["← →", "one frame · with Shift 5 s"], ["Home", "to the start"], ["+ −", "zoom"],
  ["1–4 Q–R A–F Z–V", "the 16 pads"], ["click lane", "jump to a section"], ["double-click lane", "loop that section"],
  ["Shift-drag", "box a region · on SPEC a time × frequency box"], ["knob: arrows / PgUp PgDn", "step · ×5"],
  ["knob: Home End", "ends"], ["knob: Delete or double-click", "reset"], ["?", "this map · Esc closes"]];
function keymap(open) {
  let dlg = $("#keymap");
  if (!dlg) {
    dlg = h("div", { id: "keymap", class: "keymap plate", role: "dialog", "aria-modal": "true", "aria-label": "Keys", tabindex: "-1" },
      h("span", { class: "engrave mlabel" }, "keys ", h("span", { lang: "ja" }, "キー")),
      h("dl", {}, ...KEYMAP.flatMap(([k, v]) => [h("dt", {}, ...k.split(" / ").map((x) => h("kbd", {}, x))), h("dd", {}, v)])),
      h("button", { class: "key", onclick: () => keymap(false) }, h("i", { class: "led" }), h("span", {}, "close")));
    document.body.append(dlg);
  }
  dlg.hidden = !open;
  let bd = $("#keymapBg");
  if (!bd) { bd = h("div", { id: "keymapBg", class: "keymap-bg", onclick: () => keymap(false) }); document.body.append(bd); }
  bd.hidden = !open;
  if (open) dlg.focus(); else if (V3.kmBack) V3.kmBack.focus();
}
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  const dlg = $("#keymap");
  if (e.key === "?" ) { e.preventDefault(); V3.kmBack = document.activeElement; keymap(!dlg || dlg.hidden); }
  else if (e.key === "Escape" && dlg && !dlg.hidden) { e.preventDefault(); keymap(false); }
}, true);

/* ---------------- open / tick ---------------- */
const _toolsOpenV3 = toolsOpen;
toolsOpen = function (p) {
  if (V3.pid && V3.pid !== p.id) padsStop();
  _toolsOpenV3(p);
  V3.drift = false;
  if (!$("#noteLcd")) {
    const sec = document.querySelector(".lcd.seclcd");
    if (sec) sec.after(h("div", { class: "lcd notelcd", id: "noteLcd", hidden: true }, h("span", { class: "tag-l" }, "NOTE · SUNG"),
      h("div", { class: "notenow mono", id: "noteNow" }, "–"), h("div", { class: "cents", "aria-hidden": "true" }, h("i", { id: "noteCents" }))));
  }
  if (!$("#padLvl")) {
    const pk = document.querySelector(".padkeys");
    if (pk) {
      const k = knob({ min: -24, max: 6, step: 1, value: S.padDb || 0, label: "Pad level", lbl: "level", cap: "orange", small: true,
        fmt: (v) => `${v > 0 ? "+" : ""}${v} dB`, onChange: (v) => { S.padDb = v; saveState(); padBus(); } });
      k.id = "padLvl"; pk.prepend(k);
    }
  }
  noteUI(); stickyVars();
  requestAnimationFrame(stickyVars);
};
const _toolsTickV3 = toolsTick;
toolsTick = function (t) {
  const r = _toolsTickV3(t);
  if (S.pitch && $("#noteNow")) {
    const m = noteAt(t), n = $("#noteNow"), c = $("#noteCents");
    if (m == null) { if (n.textContent !== "–") { n.textContent = "–"; c.style.width = "0"; } }
    else {
      const k = Math.round(m), name = `${NOTE_N[((k % 12) + 12) % 12]}${Math.floor(k / 12) - 1}`, cents = Math.round((m - k) * 100);
      if (n.textContent !== name) n.textContent = name;
      c.style.left = cents < 0 ? `${50 + cents / 2}%` : "50%"; c.style.width = `${Math.abs(cents) / 2}%`;
      c.classList.toggle("off", Math.abs(cents) > 25);
    }
  }
  return r;
};
$("#pitchBtn").addEventListener("click", () => setTimeout(noteUI, 0));
