"""Channel strip, the same DSP as web/fx-worklet.js so the bench preview and the export match (bench/test_strip.py):
HPF / LPF (24 dB/oct), low shelf, two peaking bands, high shelf (RBJ cookbook biquads, transposed direct form II),
then gate/expander, compressor (6 dB soft knee), split-band de-esser and a brickwall limiter, all stereo-linked.
Off: hpf/lpf 0, gate thr <= -80, comp/de-ess thr >= 0, limiter ceil >= 0."""
from __future__ import annotations

import math

import numpy as np

DEFAULT = {"on": False, "hpf": 0, "lpf": 0,
           "ls": {"f": 100, "g": 0}, "p1": {"f": 400, "g": 0, "q": 1.0}, "p2": {"f": 2500, "g": 0, "q": 1.0}, "hs": {"f": 8000, "g": 0},
           "gate": {"thr": -80}, "comp": {"thr": 0, "ratio": 3, "att": 10, "rel": 120, "gain": 0}, "ess": {"thr": 0}, "lim": {"ceil": 0}}

PRESETS = {
    "flat": {},
    "dialogue": {"hpf": 80, "p1": {"f": 250, "g": -2, "q": 1.0}, "p2": {"f": 3500, "g": 2, "q": 1.0},
                 "comp": {"thr": -22, "ratio": 3, "att": 8, "rel": 120, "gain": 3}, "ess": {"thr": -30}, "lim": {"ceil": -1}},
    "voice-over": {"hpf": 70, "ls": {"f": 120, "g": 1.5}, "p2": {"f": 5000, "g": 2, "q": 0.8}, "gate": {"thr": -55},
                   "comp": {"thr": -26, "ratio": 4, "att": 5, "rel": 100, "gain": 5}, "ess": {"thr": -32}, "lim": {"ceil": -1}},
    "telephone": {"hpf": 400, "lpf": 3400, "p1": {"f": 1500, "g": 4, "q": 1.2}, "comp": {"thr": -24, "ratio": 4, "att": 5, "rel": 80, "gain": 4}},
    "drums punch": {"ls": {"f": 80, "g": 3}, "p1": {"f": 400, "g": -3, "q": 1.2}, "hs": {"f": 9000, "g": 2},
                    "comp": {"thr": -18, "ratio": 4, "att": 25, "rel": 150, "gain": 3}, "lim": {"ceil": -0.5}},
    "bass tight": {"hpf": 30, "ls": {"f": 90, "g": 2}, "p1": {"f": 250, "g": -3, "q": 1.5}, "comp": {"thr": -20, "ratio": 4, "att": 15, "rel": 120, "gain": 3}},
    "music glue": {"comp": {"thr": -14, "ratio": 2, "att": 30, "rel": 250, "gain": 1.5}, "lim": {"ceil": -1}},
    "effects clean": {"hpf": 40, "gate": {"thr": -50}},
}


def merged(fx: dict | None) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT.items()}
    for k, v in (fx or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def _biquad(kind: str, f: float, g: float, q: float, sr: float) -> list[float]:
    f = min(max(f, 10.0), sr * 0.45)
    w0 = 2 * math.pi * f / sr
    cw, sw = math.cos(w0), math.sin(w0)
    A = 10 ** (g / 40)
    if kind in ("lp", "hp"):
        al = sw / (2 * q)
        if kind == "lp":
            b0, b1, b2 = (1 - cw) / 2, 1 - cw, (1 - cw) / 2
        else:
            b0, b1, b2 = (1 + cw) / 2, -(1 + cw), (1 + cw) / 2
        a0, a1, a2 = 1 + al, -2 * cw, 1 - al
    elif kind == "pk":
        al = sw / (2 * q)
        b0, b1, b2 = 1 + al * A, -2 * cw, 1 - al * A
        a0, a1, a2 = 1 + al / A, -2 * cw, 1 - al / A
    else:  # shelves, slope 1
        al = sw / 2 * math.sqrt(2.0)
        sa = 2 * math.sqrt(A) * al
        if kind == "ls":
            b0, b1, b2 = A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa)
            a0, a1, a2 = (A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa
        else:
            b0, b1, b2 = A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)
            a0, a1, a2 = (A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa
    return [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0]


def coefficients(fx: dict, sr: float = 44100.0) -> np.ndarray:
    """Biquad chain (rows of b0 b1 b2 a1 a2); bands at 0 dB and filters that are off are left out."""
    c = []
    if fx["hpf"] > 0:
        c += [_biquad("hp", fx["hpf"], 0, 0.5412, sr), _biquad("hp", fx["hpf"], 0, 1.3066, sr)]
    if fx["lpf"] > 0:
        c += [_biquad("lp", fx["lpf"], 0, 0.5412, sr), _biquad("lp", fx["lpf"], 0, 1.3066, sr)]
    if fx["ls"]["g"]:
        c.append(_biquad("ls", fx["ls"]["f"], fx["ls"]["g"], 0.7071, sr))
    for b in ("p1", "p2"):
        if fx[b]["g"]:
            c.append(_biquad("pk", fx[b]["f"], fx[b]["g"], max(0.1, fx[b]["q"]), sr))
    if fx["hs"]["g"]:
        c.append(_biquad("hs", fx["hs"]["f"], fx["hs"]["g"], 0.7071, sr))
    return np.array(c, np.float64).reshape(-1, 5)


def params(fx: dict, sr: float = 44100.0) -> np.ndarray:
    k = lambda ms: math.exp(-1.0 / (max(ms, 0.01) * 1e-3 * sr))  # noqa: E731
    cm = fx["comp"]
    return np.array([
        fx["gate"]["thr"], k(1), k(100),                                      # 0-2 gate
        cm["thr"], max(1.0, cm["ratio"]), k(cm["att"]), k(cm["rel"]), cm["gain"],  # 3-7 comp
        fx["ess"]["thr"], k(1), k(60),                                        # 8-10 de-ess
        fx["lim"]["ceil"], k(50),                                              # 11-12 limiter
    ], np.float64)


def _run_py(x, C, ess_c, P):  # pragma: no cover - replaced by numba when available
    n = x.shape[1]
    y = np.empty_like(x)
    zs = np.zeros((C.shape[0], 2, 2))
    ze = np.zeros((2, 2))
    gg = gc = ge = gl = 0.0
    for i in range(n):
        s0, s1 = x[0, i], x[1, i]
        for j in range(C.shape[0]):
            b0, b1, b2, a1, a2 = C[j, 0], C[j, 1], C[j, 2], C[j, 3], C[j, 4]
            o = b0 * s0 + zs[j, 0, 0]
            zs[j, 0, 0] = b1 * s0 - a1 * o + zs[j, 0, 1]
            zs[j, 0, 1] = b2 * s0 - a2 * o
            s0 = o
            o = b0 * s1 + zs[j, 1, 0]
            zs[j, 1, 0] = b1 * s1 - a1 * o + zs[j, 1, 1]
            zs[j, 1, 1] = b2 * s1 - a2 * o
            s1 = o
        if P[0] > -80.0:  # gate / expander 1:4, 40 dB range
            ldb = 20.0 * math.log10(max(abs(s0), abs(s1)) + 1e-12)
            t = max(-40.0, (ldb - P[0]) * 3.0) if ldb < P[0] else 0.0
            cf = P[1] if t < gg else P[2]
            gg = t + (gg - t) * cf
            m = 10.0 ** (gg / 20.0)
            s0 *= m
            s1 *= m
        if P[3] < 0.0:  # compressor, 6 dB soft knee
            ldb = 20.0 * math.log10(max(abs(s0), abs(s1)) + 1e-12)
            ov = ldb - P[3]
            sl = 1.0 - 1.0 / P[4]
            if 2.0 * ov < -6.0:
                t = 0.0
            elif 2.0 * abs(ov) <= 6.0:
                t = -sl * (ov + 3.0) * (ov + 3.0) / 12.0
            else:
                t = -sl * ov
            cf = P[5] if t < gc else P[6]
            gc = t + (gc - t) * cf
            m = 10.0 ** ((gc + P[7]) / 20.0)
            s0 *= m
            s1 *= m
        if P[8] < 0.0:  # de-esser: 6 kHz band, 4:1
            b0, b1, b2, a1, a2 = ess_c[0], ess_c[1], ess_c[2], ess_c[3], ess_c[4]
            h0 = b0 * s0 + ze[0, 0]
            ze[0, 0] = b1 * s0 - a1 * h0 + ze[0, 1]
            ze[0, 1] = b2 * s0 - a2 * h0
            h1 = b0 * s1 + ze[1, 0]
            ze[1, 0] = b1 * s1 - a1 * h1 + ze[1, 1]
            ze[1, 1] = b2 * s1 - a2 * h1
            ldb = 20.0 * math.log10(max(abs(h0), abs(h1)) + 1e-12)
            t = -(ldb - P[8]) * 0.75 if ldb > P[8] else 0.0
            cf = P[9] if t < ge else P[10]
            ge = t + (ge - t) * cf
            m = 10.0 ** (ge / 20.0) - 1.0
            s0 += h0 * m
            s1 += h1 * m
        if P[11] < 0.0:  # brickwall limiter: instant attack, 50 ms release
            ldb = 20.0 * math.log10(max(abs(s0), abs(s1)) + 1e-12)
            t = min(0.0, P[11] - ldb)
            gl = t if t < gl else t + (gl - t) * P[12]
            m = 10.0 ** (gl / 20.0)
            s0 *= m
            s1 *= m
        y[0, i] = s0
        y[1, i] = s1
    return y


try:
    from numba import njit

    _run = njit(cache=True, fastmath=False)(_run_py)
except Exception:  # noqa: BLE001
    _run = _run_py


def active(fx: dict | None) -> bool:
    return bool(fx and fx.get("on"))


def apply(x: np.ndarray, fx: dict | None, sr: float = 44100.0) -> np.ndarray:
    """(2, n) float -> (2, n) float32 through the strip; returns x unchanged when the strip is off."""
    if not active(fx):
        return x
    f = merged(fx)
    C = coefficients(f, sr)
    ess = np.array(_biquad("hp", 6000, 0, 0.7071, sr), np.float64)
    y = _run(np.ascontiguousarray(x, np.float64), np.ascontiguousarray(C), ess, params(f, sr))
    return y.astype(np.float32)
