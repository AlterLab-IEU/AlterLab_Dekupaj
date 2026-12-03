"""Practice deck for songs: beats, bars and chords read from the separated stems (drums for the grid, the harmonic
rows for the chords — no vocals, no drums in the chroma), and the tempo / key change used by exports.

Chords: beat-synchronous CQT chroma of the harmonic stems, bass chroma weighting the root, 24 major/minor templates
plus N, Viterbi-smoothed. Tempo / key: Signalsmith Stretch (MIT) via python-stretch, the same engine the bench uses."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio_io import SR, read_wav, resample

SHARP = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]
FLAT = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"]
HARM_SKIP = {"drums", "vocals", "dialogue", "effects"}
FLAT_KEYS = {"major": {5, 10, 3, 8, 1}, "minor": {2, 7, 0, 5, 10, 3}}  # F B♭ E♭ A♭ D♭ major; D G C F B♭ E♭ minor


def flat_key(key: str) -> bool:
    """Whether a key ('D minor', 'Bb major', 'F♯ minor') is written with flats: its chords are then B♭, not A♯."""
    note, _, mode = key.strip().partition(" ")
    if not note or note[0].upper() not in "CDEFGAB":
        return False
    pc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[note[0].upper()]
    pc += sum(1 if ch in "#♯" else -1 if ch in "b♭" else 0 for ch in note[1:])
    return pc % 12 in FLAT_KEYS.get(mode.strip().lower() or "major", set())


def _sum(pdir: Path, p: dict, groups: set[str] | None = None, skip: set[str] | None = None) -> np.ndarray:
    acc = None
    for r in p["rows"]:
        if (groups and r["group"] not in groups) or (skip and r["group"] in skip) or r.get("kind") in ("room", "noise"):
            continue
        x = read_wav(pdir / r["file"])
        acc = x if acc is None else acc + x
    return acc if acc is not None else read_wav(pdir / "mix.wav")


def analyse(pdir: Path, p: dict) -> dict:
    import librosa

    sr = 22050
    hop = 512
    drums = resample(_sum(pdir, p, {"drums"}), sr).mean(0)
    harm = resample(_sum(pdir, p, skip=HARM_SKIP), sr).mean(0)
    bass = resample(_sum(pdir, p, {"bass"}), sr).mean(0) if any(r["group"] == "bass" for r in p["rows"]) else harm
    from .v3 import estimate_bpm

    onset = librosa.onset.onset_strength(y=drums, sr=sr, hop_length=hop)
    bpm = estimate_bpm(onset.astype(float), sr / hop)
    _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop, bpm=bpm, tightness=400, units="frames")
    beats = np.asarray(beats, int)
    if len(beats) < 8:
        return {"beats": [], "downbeats": [], "chords": []}
    bt = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    # bars: the beat phase (of 4) where the kick / low end lands hardest
    low = librosa.onset.onset_strength(y=librosa.effects.preemphasis(drums, coef=-0.97), sr=sr, hop_length=hop, fmax=200)
    strength = low[np.clip(beats, 0, len(low) - 1)]
    phase = int(np.argmax([strength[k::4].mean() for k in range(4)]))
    down = bt[phase::4]
    # chords
    ch = librosa.feature.chroma_cqt(y=harm, sr=sr, hop_length=hop, bins_per_octave=36)
    cb = librosa.feature.chroma_cqt(y=bass, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("E1"), n_octaves=3)
    n = ch.shape[1]
    edges = np.concatenate([[0], np.clip(beats, 0, n), [n]])
    seg = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    C = np.stack([np.median(ch[:, a:b], axis=1) for a, b in seg], 1)
    B = np.stack([np.mean(cb[:, a:b], axis=1) for a, b in seg], 1)
    E = np.array([np.mean(harm[a * hop:b * hop] ** 2) if b * hop <= len(harm) else 0 for a, b in seg])
    T = []
    for root in range(12):
        for third in (4, 3):
            t = np.zeros(12)
            t[[root, (root + third) % 12, (root + 7) % 12]] = [1.0, 0.8, 0.8]
            T.append(t / np.linalg.norm(t))
    T = np.array(T)
    Cn = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
    Bn = B / (B.max(axis=0, keepdims=True) + 1e-9)
    score = T @ Cn + 0.35 * np.repeat(Bn, 2, axis=0)  # root of template k is k // 2
    quiet = E < (np.percentile(E, 90) * 10 ** (-40 / 10))
    nscore = np.where(quiet, 2.0, 0.55)
    S = np.vstack([score, nscore[None]])
    prob = np.exp(6 * S)
    prob /= prob.sum(0, keepdims=True)
    trans = librosa.sequence.transition_loop(25, 0.75)
    path = librosa.sequence.viterbi(prob, trans)
    key = str((p.get("music") or {}).get("key", ""))
    names = FLAT if flat_key(key) else SHARP
    labels = [("N" if k == 24 else names[k // 2] + ("" if k % 2 == 0 else "m")) for k in path]
    times = np.concatenate([[0.0], bt, [len(harm) / sr]])
    chords = []
    for i, lab in enumerate(labels):
        t0, t1 = float(times[i]), float(times[i + 1])
        if chords and chords[-1]["name"] == lab:
            chords[-1]["t1"] = round(t1, 3)
        else:
            chords.append({"t0": round(t0, 3), "t1": round(t1, 3), "name": lab})
    return {"beats": [round(float(t), 3) for t in bt], "downbeats": [round(float(t), 3) for t in down],
            "bpm": round(float(bpm), 2), "chords": chords}


def stretch(x: np.ndarray, rate: float = 1.0, semitones: float = 0.0) -> np.ndarray:
    """(2, n) -> (2, n / rate), pitch moved by semitones; untouched when both are neutral."""
    if abs(rate - 1.0) < 1e-3 and abs(semitones) < 1e-3:
        return x
    import python_stretch as ps

    s = ps.Signalsmith.Stretch()
    s.preset(2, SR)
    s.setTimeFactor(float(rate))
    s.setTransposeSemitones(float(semitones))
    return np.asarray(s.process(np.ascontiguousarray(x, np.float32)), np.float32)
