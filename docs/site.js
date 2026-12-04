// The demo on the plate: real group stems from two splits, played together through the Web Audio API so that mute and
// solo answer at once. The rows at unity add up to the original, as they do in the app.
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const DEMO = JSON.parse($("#demoData").textContent);
  const rowsEl = $("#dRows"), playBtn = $("#dPlay"), tcEl = $("#dTc"), foot = $("#dFoot"), credit = $("#dCredit");
  let mode = "film", ctx = null, nodes = [], playing = false, t0 = 0, raf = 0;
  const bufs = {}, state = {};

  const dem = () => DEMO[mode];
  const rowState = () => (state[mode] ||= dem().rows.map(() => ({ mute: false, solo: false })));
  const audible = (i) => { const st = rowState(); return !st[i].mute && (!st.some((r) => r.solo) || st[i].solo); };
  const two = (n) => String(n).padStart(2, "0");
  function timecode(t) {
    const d = dem(), x = d.start + t, f = Math.floor((x % 1) * d.fps + 1e-6);
    return `${two(Math.floor(x / 3600))}:${two(Math.floor(x / 60) % 60)}:${two(Math.floor(x) % 60)}:${two(f)}`;
  }

  function draw(i, frac) {
    const cv = rowsEl.children[i].querySelector("canvas"), r = dem().rows[i];
    const dpr = Math.min(window.devicePixelRatio || 1, 2), w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    const g = cv.getContext("2d"), mid = h / 2, n = r.peaks.length, bw = w / n;
    g.clearRect(0, 0, w, h);
    g.globalAlpha = audible(i) ? 1 : 0.22;
    g.fillStyle = r.color;
    g.fillRect(0, mid - dpr / 2, w, dpr);
    for (let k = 0; k < n; k++) {
      const a = Math.max(dpr, r.peaks[k] * r.scale * (h - 8 * dpr) / 2);
      g.fillRect(k * bw, mid - a, Math.max(dpr, bw - dpr * 0.6), a * 2);
    }
    g.globalAlpha = 1;
    if (frac != null) { g.fillStyle = "#FF3324"; g.shadowColor = "rgba(255,51,36,.8)"; g.shadowBlur = 6 * dpr; g.fillRect(Math.round(frac * w) - dpr, 0, 2 * dpr, h); g.shadowBlur = 0; }
  }
  const drawAll = (frac) => dem().rows.forEach((_, i) => draw(i, frac));

  function build(animate) {
    const d = dem(), st = rowState();
    rowsEl.replaceChildren();
    rowsEl.classList.toggle("fan", !!animate);
    d.rows.forEach((r, i) => {
      const row = document.createElement("div");
      row.className = "row"; row.style.setProperty("--c", r.color); row.style.setProperty("--i", i);
      row.innerHTML = `<div class="rowhead"><span class="rname">${r.label}</span>` +
        `<button class="key xs" type="button" aria-pressed="${st[i].mute}" aria-label="Mute ${r.label}">M</button>` +
        `<button class="key xs solo" type="button" aria-pressed="${st[i].solo}" aria-label="Solo ${r.label}">S</button></div>` +
        `<canvas role="img" aria-label="${r.label} waveform"></canvas>`;
      const [m, s] = row.querySelectorAll("button");
      m.addEventListener("click", () => { st[i].mute = !st[i].mute; m.setAttribute("aria-pressed", st[i].mute); gains(); });
      s.addEventListener("click", () => { st[i].solo = !st[i].solo; s.setAttribute("aria-pressed", st[i].solo); gains(); });
      rowsEl.append(row);
    });
    credit.textContent = d.credit;
    foot.textContent = `${d.fps} fps, ${d.seconds} s of ${d.title}`;
    tcEl.textContent = timecode(0);
    drawAll(null);
  }

  function gains() {
    nodes.forEach((n, i) => n.gain.gain.setTargetAtTime(audible(i) ? 1 : 0, ctx.currentTime, 0.012));
    if (!playing) drawAll(null);
  }

  async function load() {
    if (bufs[mode]) return bufs[mode];
    ctx ||= new (window.AudioContext || window.webkitAudioContext)();
    const m = mode;
    const got = await Promise.all(DEMO[m].rows.map(async (r) => {
      const res = await fetch("demo/" + r.file);
      if (!res.ok) throw new Error(res.status);
      return ctx.decodeAudioData(await res.arrayBuffer());
    }));
    return (bufs[m] = got);
  }

  function stop() {
    for (const n of nodes) { try { n.src.stop(); } catch { /* not started */ } }
    nodes = []; playing = false; cancelAnimationFrame(raf);
    playBtn.setAttribute("aria-pressed", "false"); playBtn.setAttribute("aria-label", "Play the demo");
    tcEl.textContent = timecode(0); drawAll(null);
  }

  async function play() {
    const m = mode;
    foot.textContent = "loading the stems";
    try {
      const b = await load();
      await ctx.resume();
      if (m !== mode) return;
      const at = ctx.currentTime + 0.06;
      nodes = b.map((buf, i) => {
        const src = ctx.createBufferSource(), gain = ctx.createGain();
        src.buffer = buf; src.loop = true; gain.gain.value = audible(i) ? 1 : 0;
        src.connect(gain).connect(ctx.destination); src.start(at);
        return { src, gain };
      });
      t0 = at; playing = true;
      playBtn.setAttribute("aria-pressed", "true"); playBtn.setAttribute("aria-label", "Stop the demo");
      foot.textContent = `${dem().fps} fps, ${dem().seconds} s of ${dem().title}`;
      const dur = b[0].duration;
      const tick = () => {
        const t = (((ctx.currentTime - t0) % dur) + dur) % dur;
        tcEl.textContent = timecode(t); drawAll(t / dur);
        raf = requestAnimationFrame(tick);
      };
      tick();
    } catch {
      foot.textContent = "the audio could not load here";
    }
  }

  playBtn.addEventListener("click", () => (playing ? stop() : play()));
  for (const k of document.querySelectorAll(".modes .key")) {
    k.addEventListener("click", () => {
      if (k.dataset.mode === mode) return;
      if (playing) stop();
      mode = k.dataset.mode;
      for (const o of document.querySelectorAll(".modes .key")) o.setAttribute("aria-pressed", String(o === k));
      build(false);
    });
  }
  let rz = 0;
  window.addEventListener("resize", () => { cancelAnimationFrame(rz); rz = requestAnimationFrame(() => { if (!playing) drawAll(null); }); });
  build(true);

  // the latest release on the LCD, and this visitor's system first
  fetch("https://api.github.com/repos/AlterLab-IEU/AlterLab_Dekupaj/releases/latest").then((r) => (r.ok ? r.json() : null)).then((r) => {
    if (!r) return;
    $("#relVer").textContent = r.tag_name.replace(/^v/, "");
    $("#relFoot").textContent = `released ${r.published_at.slice(0, 10)}`;
  }).catch(() => {});
  if (/Mac/.test(navigator.platform || navigator.userAgent)) {
    const w = $("#dlWin"), m = $("#dlMac");
    w.classList.remove("orange"); m.classList.add("orange"); m.parentNode.prepend(m);
  }
})();
