"""Finding sounds on the effects stem, and naming what is left in the music by how it sounds."""
from __future__ import annotations

import numpy as np

from . import models
from .audio_io import SR, resample, to_mono

INSTRUMENT_HINT = {
    "Strings": ["Bowed string instrument", "String section", "Violin, fiddle", "Cello", "Orchestra", "Double bass", "Pizzicato"],
    "Brass": ["Brass instrument", "Trumpet", "Trombone", "French horn"],
    "Woodwinds": ["Wind instrument, woodwind instrument", "Flute", "Clarinet", "Saxophone", "Oboe", "Bassoon"],
    "Synth": ["Synthesizer", "Electronic music", "Sampler", "Theremin"],
    "Organ": ["Organ", "Electronic organ", "Hammond organ"],
    "Choir": ["Choir", "Chant", "Vocal music", "A capella"],
    "Percussion": ["Percussion", "Marimba, xylophone", "Glockenspiel", "Vibraphone", "Timpani", "Tabla", "Cymbal"],
    "Plucked": ["Harp", "Plucked string instrument", "Banjo", "Mandolin", "Ukulele", "Sitar", "Zither"],
    "Keys": ["Keyboard (musical)", "Harpsichord", "Electric piano", "Rhodes piano"],
    "Ambient pads": ["Ambient music", "Drone", "Soundtrack music", "New-age music", "Sonar", "Singing bowl"],
}


def detect_events(fx_mono: np.ndarray, max_len: float = 5.0) -> list[tuple[float, float]]:
    """Energy regions on the effects stem (10 ms frames, hysteresis), split at >= 8 dB dips, long beds cut in 5 s pieces."""
    hop = SR // 100
    n = fx_mono.size // hop
    if n < 5:
        return []
    db = 10 * np.log10(np.mean(fx_mono[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    floor = np.percentile(db, 10)
    on = max(floor + 12, db.max() - 50, -62)
    off = on - 6
    events, active, start = [], False, 0
    for i, v in enumerate(db):
        if not active and v > on:
            active, start = True, i
        elif active and v < off:
            active = False
            events.append([start, i])
    if active:
        events.append([start, n])
    merged: list[list[int]] = []
    for a, b in events:
        if merged and a - merged[-1][1] < 12:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    sm = np.convolve(db, np.ones(5) / 5, mode="same")
    split: list[list[int]] = []
    for a, b in merged:
        stack = [[a, b]]
        while stack:
            s, e = stack.pop()
            if e - s < 40:
                split.append([s, e])
                continue
            k = s + 10 + int(np.argmin(sm[s + 10 : e - 10]))
            if min(sm[s:k].max(), sm[k:e].max()) - sm[k] >= 8:
                stack += [[s, k], [k, e]]
            else:
                split.append([s, e])
    out: list[tuple[float, float]] = []
    dur = fx_mono.size / SR
    for a, b in sorted(split):
        if db[a:b].max() < -55:
            continue
        t0, t1 = max(0.0, a / 100 - 0.03), min(dur, b / 100 + 0.08)
        if out and t0 < out[-1][1]:
            t0 = out[-1][1]
        if t1 - t0 < 0.12:
            continue
        while t1 - t0 > max_len:
            out.append((t0, t0 + max_len))
            t0 += max_len
        if t1 - t0 >= 0.12:
            out.append((t0, t1))
    # steady sounds (vacuum, rain, wind, engines) have no onsets to find: what is loud and still uncovered becomes events
    covered = np.zeros(n, bool)
    for t0, t1 in out:
        covered[int(t0 * 100): int(t1 * 100)] = True
    live = (db > max(-48.0, db.max() - 30)) & ~covered
    i = 0
    extra: list[tuple[float, float]] = []
    while i < n:
        if live[i]:
            j = i
            while j < n and (live[j] or (j + 1 < n and live[j + 1])):
                j += 1
            if j - i >= 100:  # at least 1 s
                t0, t1 = i / 100, min(dur, j / 100)
                while t1 - t0 > max_len:
                    extra.append((t0, t0 + max_len))
                    t0 += max_len
                if t1 - t0 >= 1.0:
                    extra.append((t0, t1))
            i = j + 1
        else:
            i += 1
    return sorted(out + extra)


def describe_music(other: np.ndarray) -> str:
    mono = to_mono(other)
    win = 10 * SR
    if mono.size > win:
        e = [np.mean(mono[i : i + win] ** 2) for i in range(0, mono.size - win, SR)]
        i = int(np.argmax(e)) * SR
        mono = mono[i : i + win]
    probs = models.ast_probs([resample(mono[None], 16000)[0]])[0]
    _, _, labels = models.ast()
    idx = {l: i for i, l in enumerate(labels)}
    best, score = None, 0.0
    for nm, als in INSTRUMENT_HINT.items():
        s = max((probs[idx[a]] for a in als if a in idx), default=0.0)
        if s > score:
            best, score = nm, float(s)
    return best.upper() if best and score > 0.03 else "TEXTURE"
