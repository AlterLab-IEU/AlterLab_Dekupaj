/* DEKUPAJ channel strip — the same DSP as dekupaj/strip.py, sample for sample (bench/test_strip.py checks it).
   HPF/LPF 24 dB/oct, low shelf, two peaks, high shelf (RBJ, transposed DF-II), gate, compressor, de-esser, limiter. */
const DEFAULT = { on: false, hpf: 0, lpf: 0, ls: { f: 100, g: 0 }, p1: { f: 400, g: 0, q: 1 }, p2: { f: 2500, g: 0, q: 1 }, hs: { f: 8000, g: 0 },
  gate: { thr: -80 }, comp: { thr: 0, ratio: 3, att: 10, rel: 120, gain: 0 }, ess: { thr: 0 }, lim: { ceil: 0 } };

function merged(fx) {
  const o = JSON.parse(JSON.stringify(DEFAULT));
  for (const [k, v] of Object.entries(fx || {})) o[k] = v && typeof v === "object" && o[k] && typeof o[k] === "object" ? { ...o[k], ...v } : v;
  return o;
}
function biquad(kind, f, g, q, sr) {
  f = Math.min(Math.max(f, 10), sr * 0.45);
  const w0 = 2 * Math.PI * f / sr, cw = Math.cos(w0), sw = Math.sin(w0), A = Math.pow(10, g / 40);
  let b0, b1, b2, a0, a1, a2;
  if (kind === "lp" || kind === "hp") {
    const al = sw / (2 * q);
    if (kind === "lp") { b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = (1 - cw) / 2; } else { b0 = (1 + cw) / 2; b1 = -(1 + cw); b2 = (1 + cw) / 2; }
    a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al;
  } else if (kind === "pk") {
    const al = sw / (2 * q);
    b0 = 1 + al * A; b1 = -2 * cw; b2 = 1 - al * A; a0 = 1 + al / A; a1 = -2 * cw; a2 = 1 - al / A;
  } else {
    const al = sw / 2 * Math.sqrt(2.0), sa = 2 * Math.sqrt(A) * al;
    if (kind === "ls") {
      b0 = A * ((A + 1) - (A - 1) * cw + sa); b1 = 2 * A * ((A - 1) - (A + 1) * cw); b2 = A * ((A + 1) - (A - 1) * cw - sa);
      a0 = (A + 1) + (A - 1) * cw + sa; a1 = -2 * ((A - 1) + (A + 1) * cw); a2 = (A + 1) + (A - 1) * cw - sa;
    } else {
      b0 = A * ((A + 1) + (A - 1) * cw + sa); b1 = -2 * A * ((A - 1) + (A + 1) * cw); b2 = A * ((A + 1) + (A - 1) * cw - sa);
      a0 = (A + 1) - (A - 1) * cw + sa; a1 = 2 * ((A - 1) - (A + 1) * cw); a2 = (A + 1) - (A - 1) * cw - sa;
    }
  }
  return [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
}
function chain(fx, sr) {
  const c = [];
  if (fx.hpf > 0) c.push(biquad("hp", fx.hpf, 0, 0.5412, sr), biquad("hp", fx.hpf, 0, 1.3066, sr));
  if (fx.lpf > 0) c.push(biquad("lp", fx.lpf, 0, 0.5412, sr), biquad("lp", fx.lpf, 0, 1.3066, sr));
  if (fx.ls.g) c.push(biquad("ls", fx.ls.f, fx.ls.g, 0.7071, sr));
  for (const b of ["p1", "p2"]) if (fx[b].g) c.push(biquad("pk", fx[b].f, fx[b].g, Math.max(0.1, fx[b].q), sr));
  if (fx.hs.g) c.push(biquad("hs", fx.hs.f, fx.hs.g, 0.7071, sr));
  return c;
}
const coef = (ms, sr) => Math.exp(-1.0 / (Math.max(ms, 0.01) * 1e-3 * sr));

class Strip extends AudioWorkletProcessor {
  constructor(opts) {
    super();
    this.set((opts.processorOptions || {}).fx || {});
    this.gg = 0; this.gc = 0; this.ge = 0; this.gl = 0; this.n = 0; this.minC = 0; this.minL = 0; this.minE = 0;
    this.port.onmessage = (e) => { if (e.data && e.data.fx) this.set(e.data.fx); };
  }
  set(fx) {
    const f = merged(fx), sr = sampleRate, cm = f.comp, old = this.C;
    this.C = chain(f, sr);
    if (!old || old.length !== this.C.length) this.z = this.C.map(() => [0, 0, 0, 0]); // keep filter state when only values move
    this.E = biquad("hp", 6000, 0, 0.7071, sr); this.ze ||= [0, 0, 0, 0];
    this.P = [f.gate.thr, coef(1, sr), coef(100, sr), cm.thr, Math.max(1, cm.ratio), coef(cm.att, sr), coef(cm.rel, sr), cm.gain,
      f.ess.thr, coef(1, sr), coef(60, sr), f.lim.ceil, coef(50, sr)];
  }
  process(inputs, outputs) {
    const inp = inputs[0], out = outputs[0];
    if (!inp || !inp.length) return true;
    const L = inp[0], R = inp[1] || inp[0], oL = out[0], oR = out[1] || out[0], C = this.C, z = this.z, P = this.P, E = this.E, ze = this.ze;
    let gg = this.gg, gc = this.gc, ge = this.ge, gl = this.gl;
    for (let i = 0; i < L.length; i++) {
      let s0 = L[i], s1 = R[i];
      for (let j = 0; j < C.length; j++) {
        const c = C[j], st = z[j];
        let o = c[0] * s0 + st[0]; st[0] = c[1] * s0 - c[3] * o + st[1]; st[1] = c[2] * s0 - c[4] * o; s0 = o;
        o = c[0] * s1 + st[2]; st[2] = c[1] * s1 - c[3] * o + st[3]; st[3] = c[2] * s1 - c[4] * o; s1 = o;
      }
      if (P[0] > -80.0) {
        const ldb = 20.0 * Math.log10(Math.max(Math.abs(s0), Math.abs(s1)) + 1e-12);
        const t = ldb < P[0] ? Math.max(-40.0, (ldb - P[0]) * 3.0) : 0.0;
        gg = t + (gg - t) * (t < gg ? P[1] : P[2]);
        const m = Math.pow(10.0, gg / 20.0); s0 *= m; s1 *= m;
      }
      if (P[3] < 0.0) {
        const ldb = 20.0 * Math.log10(Math.max(Math.abs(s0), Math.abs(s1)) + 1e-12), ov = ldb - P[3], sl = 1.0 - 1.0 / P[4];
        const t = 2.0 * ov < -6.0 ? 0.0 : 2.0 * Math.abs(ov) <= 6.0 ? -sl * (ov + 3.0) * (ov + 3.0) / 12.0 : -sl * ov;
        gc = t + (gc - t) * (t < gc ? P[5] : P[6]);
        const m = Math.pow(10.0, (gc + P[7]) / 20.0); s0 *= m; s1 *= m;
      }
      if (P[8] < 0.0) {
        const h0 = E[0] * s0 + ze[0]; ze[0] = E[1] * s0 - E[3] * h0 + ze[1]; ze[1] = E[2] * s0 - E[4] * h0;
        const h1 = E[0] * s1 + ze[2]; ze[2] = E[1] * s1 - E[3] * h1 + ze[3]; ze[3] = E[2] * s1 - E[4] * h1;
        const ldb = 20.0 * Math.log10(Math.max(Math.abs(h0), Math.abs(h1)) + 1e-12);
        const t = ldb > P[8] ? -(ldb - P[8]) * 0.75 : 0.0;
        ge = t + (ge - t) * (t < ge ? P[9] : P[10]);
        const m = Math.pow(10.0, ge / 20.0) - 1.0; s0 += h0 * m; s1 += h1 * m;
      }
      if (P[11] < 0.0) {
        const ldb = 20.0 * Math.log10(Math.max(Math.abs(s0), Math.abs(s1)) + 1e-12), t = Math.min(0.0, P[11] - ldb);
        gl = t < gl ? t : t + (gl - t) * P[12];
        const m = Math.pow(10.0, gl / 20.0); s0 *= m; s1 *= m;
      }
      oL[i] = s0; oR[i] = s1;
      if (gc < this.minC) this.minC = gc; if (gl < this.minL) this.minL = gl; if (ge < this.minE) this.minE = ge;
    }
    this.gg = gg; this.gc = gc; this.ge = ge; this.gl = gl;
    if ((this.n += L.length) >= 2048) { this.port.postMessage({ comp: this.minC, lim: this.minL, ess: this.minE, gate: gg }); this.n = 0; this.minC = 0; this.minL = 0; this.minE = 0; }
    return true;
  }
}
registerProcessor("dk-strip", Strip);
