/* DEKUPAJ v3.3 — library UI pass: numbered rows, mode tags, peak strips, filter keys, folded errors. */
const LIB = { all: [], filter: "all", q: "" };

function libKind(p) {
  if (p.status === "error") return p.error === "cancelled" ? "cancelled" : "failed";
  if (p.status === "queued" || p.status === "processing") return "busy";
  return p.mode === "song" ? "song" : "film";
}
function libSpec(p) {
  const c = p.counts || {};
  if (p.status !== "ready") return `${p.stage || p.status}${libKind(p) === "busy" ? ` · ${Math.round((p.progress || 0) * 100)}%` : ""}`;
  const d = p.created ? new Date(p.created * 1000) : null;
  const when = d ? `${String(d.getDate()).padStart(2, "0")}.${String(d.getMonth() + 1).padStart(2, "0")} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}` : "–";
  const parts = [["dur", fmtDur(p.duration)], ["rows", c.rows], p.mode === "song" ? null : ["voices", c.voices], ["lines", c.lines],
    p.mode === "song" ? null : ["fx", c.effects], ["split", `${p.elapsed}s`], ["made", when]].filter(Boolean);
  return parts.map(([k, v]) => h("span", { class: "sp" }, h("i", {}, `${k} `), String(v ?? "–")));
}
function libWave(p) {
  const cv = h("canvas", { class: "pwave", width: 320, height: 56, "aria-hidden": "true" });
  const pk = p.peaks || [];
  if (pk.length) {
    const g = cv.getContext("2d"), w = cv.width, hh = cv.height, bw = w / pk.length;
    g.fillStyle = p.mode === "song" ? "#3DDC84" : "#5A8CFF";
    pk.forEach((v, i) => { const y = Math.max(1, v * (hh - 4)); g.fillRect(i * bw + 0.5, (hh - y) / 2, Math.max(1, bw - 1.5), y); });
  }
  return cv;
}
function libErr(p) {
  const msg = String(p.error || "");
  const head = msg.split(/(?<=\.)\s/)[0].slice(0, 120);
  const hint = /out of memory/i.test(msg) ? "the GPU was busy — retry when other jobs are done" : "";
  return h("details", { class: "perr" }, h("summary", {}, h("b", {}, "error "), head, hint ? h("span", { class: "hint" }, ` · ${hint}`) : null),
    h("pre", {}, msg));
}
function libRow(p, n) {
  const kind = libKind(p);
  return h("li", { class: `prow k-${kind}` },
    h("span", { class: "pn" }, String(n).padStart(2, "0")),
    h("div", { class: "pmain" },
      p.status === "ready" ? h("a", { href: `#/p/${p.id}` }, p.name) : h("b", {}, p.name),
      h("div", { class: "meta" }, libSpec(p))),
    h("span", { class: `ptag t-${kind}` }, kind === "song" && p.quick ? "song · quick" : kind),
    libWave(p),
    h("div", { class: "acts" },
      kind === "busy" ? h("button", { class: "key", onclick: () => act(p.id, "cancel") }, h("span", {}, "cancel")) : null,
      kind === "failed" || kind === "cancelled" ? h("button", { class: "key orange", onclick: () => act(p.id, "retry") }, h("span", {}, "retry")) : null,
      kind !== "busy" ? h("button", { class: "key", "aria-label": `Delete ${p.name}`, onclick: () => del(p) }, h("span", {}, "delete")) : null),
    kind === "busy" ? h("div", { class: "bar" }, h("i", { style: `width:${Math.round((p.progress || 0) * 100)}%` })) : null,
    kind === "failed" && p.error ? libErr(p) : null);
}
function libBar() {
  let bar = $("#libBar");
  if (!bar) {
    bar = h("div", { id: "libBar", class: "libbar", role: "toolbar", "aria-label": "Filter projects" });
    $("#plist").before(bar);
  }
  const n = (k) => LIB.all.filter((p) => k === "all" || libKind(p) === k).length;
  const keys = ["all", "song", "film", "failed"].filter((k) => k === "all" || n(k));
  if (!keys.includes(LIB.filter)) LIB.filter = "all";
  bar.replaceChildren(...keys.map((k) => h("button", { type: "button", class: "key tg", "aria-pressed": String(LIB.filter === k),
    onclick: () => { LIB.filter = k; libRender(); } }, h("i", { class: "led" }), `${k} `, h("b", {}, String(n(k))))),
  h("input", { id: "libQ", class: "screen-input", type: "search", placeholder: "filter by name…", "aria-label": "Filter projects by name", value: LIB.q,
    oninput: (e) => { LIB.q = e.target.value; libRender(true); } }));
}
function libRender(keepBar) {
  if (!keepBar) libBar();
  else for (const b of document.querySelectorAll("#libBar button")) b.setAttribute("aria-pressed", String(b.textContent.startsWith(LIB.filter + " ")));
  const ul = $("#plist"); ul.replaceChildren();
  const q = LIB.q.trim().toLowerCase();
  const list = LIB.all.filter((p) => (LIB.filter === "all" || libKind(p) === LIB.filter) && (!q || p.name.toLowerCase().includes(q)));
  if (!LIB.all.length) ul.append(h("li", { class: "empty" }, h("span", {}, "No projects yet — drop a file on the plate above.")));
  else if (!list.length) ul.append(h("li", { class: "empty" }, h("span", {}, "No project matches.")));
  list.forEach((p) => ul.append(libRow(p, LIB.all.indexOf(p) + 1)));
}
showProjects = async function () {
  P = null;
  $("#projects").hidden = false; $("#bench").hidden = true; $("#benchNav").hidden = true;
  try { LIB.all = await api("/api/projects"); } catch (e) { console.error(e); LIB.all = []; }
  const typing = document.activeElement && document.activeElement.id === "libQ";
  libRender(typing);
  clearTimeout(pollTimer);
  if (LIB.all.some((p) => libKind(p) === "busy")) pollTimer = setTimeout(() => { if (!P) showProjects(); }, 1000);
  refreshLib();
};
/* app.js's first route() already started the old list render; let it land, then draw ours over it (5 s window only, so uploads are never wiped). */
if (!location.hash.startsWith("#/p/")) {
  const mo = new MutationObserver(() => { if ([...$("#plist").children].some((li) => !li.className)) { mo.disconnect(); libRender(); } });
  mo.observe($("#plist"), { childList: true }); setTimeout(() => mo.disconnect(), 5000);
  showProjects();
}
