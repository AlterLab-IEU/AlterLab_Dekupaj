"""DEKUPAJ v3 analysis: tempo you can trust, song sections, the lead vocal's pitch (and notes from it), a sample pad bank
cut from the song itself, and drum replacement.

- estimate_bpm: autocorrelation of an onset envelope with harmonic support and a gentle 120 BPM prior, refined on the
  4- and 8-beat lags (librosa's beat_track alone read 123 on a 126.0 BPM song: MIDI and DAW grids drifted 2.4 %).
- sections: bar-level self-similarity (chroma of the harmonic rows + timbre of the mix), checkerboard novelty, segments
  of at least 4 bars, repeated segments share a letter; named from vocal presence, repetition and energy.
- pitch: torchcrepe (MIT, CREPE full) on the lead row, Viterbi, periodicity + loudness gate; notes are cut where the
  pitch steps by more than 0.6 semitone or the voice stops.
- pads: one-shots from every drum row (the cleanest loud hit), a vocal chop, and bar-exact loops from the chorus.
- replace: retrigger a one-shot on a drum row's hits, velocity from each hit's peak, choked like a drum voice."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .audio_io import SR, read_wav, resample, rms_db, to_mono, write_wav

ONSET_SR, ONSET_HOP = 22050, 256


# ------------------------------------------------------------------ tempo
def onset_env(x: np.ndarray, sr: int = SR) -> tuple[np.ndarray, float]:
    import librosa

    y = resample(to_mono(x)[None], ONSET_SR, sr)[0] if sr != ONSET_SR else to_mono(x)
    env = librosa.onset.onset_strength(y=y, sr=ONSET_SR, hop_length=ONSET_HOP)
    return env.astype(np.float64), ONSET_SR / ONSET_HOP


def estimate_bpm(env: np.ndarray, fps: float, lo: float = 60.0, hi: float = 200.0) -> float:
    o = env - env.mean()
    n = len(o)
    f = np.fft.rfft(o, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0] + 1e-12
    at = lambda lag: float(np.interp(lag * fps, np.arange(n), ac, right=0.0))  # noqa: E731
    bpms = np.arange(lo, hi, 0.05)
    score = np.array([at(60 / b) + 0.5 * at(120 / b) + 0.25 * at(240 / b) + 0.25 * at(30 / b) for b in bpms])
    score *= np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.9) ** 2)
    best = float(bpms[int(np.argmax(score))])
    L = 60.0 / best
    for k in (4, 8, 16):  # long lags pin the period down
        c = k * L * fps
        a, b = int(c * 0.97), min(n - 2, int(c * 1.03) + 1)
        if b - a < 3:
            break
        i = a + int(np.argmax(ac[a:b]))
        if i <= 0 or i >= n - 1:
            break
        y0, y1, y2 = ac[i - 1], ac[i], ac[i + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
        d = max(-0.5, min(0.5, d))  # the peak is in this bin; a flat top would send the step anywhere (even to a tempo of 0)
        L = (i + d) / fps / k
    return round(60.0 / L, 2)


def beats_at(env: np.ndarray, fps: float, bpm: float) -> np.ndarray:
    import librosa

    _, b = librosa.beat.beat_track(onset_envelope=env, sr=ONSET_SR, hop_length=ONSET_HOP, bpm=bpm, tightness=400, units="time")
    return np.asarray(b, float)


# ------------------------------------------------------------------ helpers
def _rows(p: dict, groups: set[str] | None = None, skip_kinds=("room", "noise", "added")) -> list[dict]:
    return [r for r in p["rows"] if (groups is None or r["group"] in groups) and r.get("kind") not in skip_kinds]


def _sum(pdir: Path, rows: list[dict], n: int | None = None) -> np.ndarray:
    acc = None
    for r in rows:
        x = read_wav(pdir / r["file"])
        acc = x if acc is None else acc + x
    if acc is None:
        acc = np.zeros((2, n or 1), np.float32)
    return acc


# ------------------------------------------------------------------ sections
NAMES = {"intro": "INTRO", "verse": "VERSE", "chorus": "CHORUS", "bridge": "BRIDGE", "break": "BREAKDOWN", "build": "BUILD", "inst": "INSTRUMENTAL",
         "outro": "OUTRO"}


SECT = {"thr": 0.35, "gap": 4, "max": 16}   # peak threshold (× std over the mean), min bars between boundaries, longest part


def sections(pdir: Path, p: dict, practice: dict) -> list[dict]:
    import librosa
    from scipy.cluster.hierarchy import fcluster, linkage

    db = [float(t) for t in practice.get("downbeats", [])]
    dur = float(p["duration"])
    if len(db) < 8:
        return [{"t0": 0.0, "t1": round(dur, 3), "name": "SONG", "kind": "song", "letter": "A", "vocal": True, "energy": 0.0, "drums": 0.0, "n": 1}]
    edges = ([0.0] if db[0] > 0.5 else []) + db + ([dur] if dur - db[-1] > 0.5 else [])
    sr, hop = 22050, 512
    mix = resample(read_wav(pdir / "mix.wav").mean(0)[None], sr)[0]
    harm = resample(_sum(pdir, [r for r in _rows(p) if r["group"] not in ("drums", "vocals", "dialogue", "effects")], 1).mean(0)[None], sr)[0]
    vox = resample(_sum(pdir, _rows(p, {"vocals"})).mean(0)[None], sr)[0]
    dr = resample(_sum(pdir, _rows(p, {"drums"})).mean(0)[None], sr)[0]
    n = mix.size
    harm, vox, dr = (np.pad(z, (0, max(0, n - z.size)))[:n] for z in (harm, vox, dr))
    chroma = librosa.feature.chroma_cqt(y=harm if np.any(harm) else mix, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=mix, sr=sr, hop_length=hop, n_mfcc=14)[1:]
    feats, info = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        fa = int(a * sr / hop); fb = max(fa + 1, int(b * sr / hop))
        sa, sb = int(a * sr), int(b * sr)
        info.append({"mix": rms_db(mix[sa:sb]), "vox": rms_db(vox[sa:sb]), "dr": rms_db(dr[sa:sb])})
        feats.append(np.concatenate([chroma[:, fa:fb].mean(1), mfcc[:, fa:fb].mean(1), mfcc[:, fa:fb].std(1)]))
    nb = len(feats)
    F = np.array(feats)
    F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    vref = max(x["vox"] for x in info)
    dref = max(x["dr"] for x in info)
    von = np.array([x["vox"] > vref - 20 for x in info], float)
    don = np.array([x["dr"] > dref - 18 for x in info], float)
    loud = np.array([x["mix"] for x in info])
    act = np.stack([von * 2.0, don * 2.0, (loud - loud.mean()) / (loud.std() + 1e-9)], 1)
    G = np.concatenate([F, act], 1)
    G2 = np.concatenate([G, np.roll(G, -1, 0)], 1)
    Gn = G2 / (np.linalg.norm(G2, axis=1, keepdims=True) + 1e-9)
    S = Gn @ Gn.T
    k = 4
    kern = np.ones((2 * k, 2 * k)); kern[:k, k:] = -1; kern[k:, :k] = -1
    Sp = np.pad(S, k, mode="edge")
    nov = np.array([float((Sp[i:i + 2 * k, i:i + 2 * k] * kern).sum()) for i in range(nb)])
    nov = np.maximum(nov, 0) / (np.max(nov) + 1e-9)
    cue = np.zeros(nb)  # the voice coming in or out, the drums coming in or out, a jump in level
    for z, w in ((von, 0.7), (don, 0.6)):
        cue[1:] += w * np.abs(np.diff(z))
    cue[1:] += np.clip(np.abs(np.diff(loud)) / 6.0, 0, 0.9)
    score = nov + cue
    peaks = [i for i in range(2, nb - 2) if score[i] >= score[max(0, i - 2):i + 3].max() and score[i] > score.mean() + SECT["thr"] * score.std()]
    bounds = [0]
    for i in sorted(peaks, key=lambda i: -score[i]):
        if all(abs(i - b) >= SECT["gap"] for b in bounds) and nb - i >= 4:
            bounds.append(i)
    bounds = sorted(bounds) + [nb]
    changed = True
    while changed:  # nothing longer than 16 bars: split at its strongest inner change
        changed = False
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a > SECT["max"]:
                inner = range(a + 4, b - 3)
                i = max(inner, key=lambda j: score[j] + (0.15 if (j - a) % 4 == 0 else 0))
                bounds = sorted(bounds + [i]); changed = True
                break
    segs = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    M = np.array([G[a:b].mean(0) for a, b in segs])
    lab = np.ones(len(segs), int)
    if len(segs) > 1:  # the tightest cut that still leaves 3 to 6 kinds of section
        Z = linkage(M, "average", metric="cosine")
        want = (min(3, len(segs)), min(6, len(segs)))
        for t in np.arange(0.15, 0.95, 0.05):
            lab = fcluster(Z, t=t, criterion="distance")
            if want[0] <= len(set(lab)) <= want[1]:
                break
    order = {}
    letters = ["ABCDEFGHIJKLMNOP"[order.setdefault(int(L), len(order)) % 16] for L in lab]
    out = []
    for (a, b), L in zip(segs, letters):
        sub = slice(a, b)
        out.append({"t0": round(edges[a], 3), "t1": round(edges[b], 3), "letter": L, "vocal": bool(von[sub].mean() > 0.4),
                    "energy": round(float(loud[sub].mean()), 1), "drums": round(float(np.mean([x["dr"] for x in info[a:b]])), 1),
                    "bars": b - a})
    med = float(np.median([s["energy"] for s in out]))
    vocal_letters = {}
    for s in out:
        if s["vocal"]:
            vocal_letters.setdefault(s["letter"], []).append(s)
    chorus = None
    if vocal_letters:
        chorus = max(vocal_letters, key=lambda L: (len(vocal_letters[L]) >= 2, np.mean([s["energy"] for s in vocal_letters[L]])))
    for i, s in enumerate(out):
        if s["vocal"]:
            if s["letter"] == chorus:
                s["kind"] = "chorus"
            elif len(vocal_letters.get(s["letter"], [])) >= 2 or s["t0"] < dur * 0.6:
                s["kind"] = "verse"
            else:
                s["kind"] = "bridge"
        elif i == 0:
            s["kind"] = "intro"
        elif i == len(out) - 1:
            s["kind"] = "outro"
        elif s["drums"] < dref - 15 or s["energy"] < med - 6:
            s["kind"] = "break"
        else:
            s["kind"] = "inst"
    # the drums leave: a breakdown, sung or not; drums half back before a chorus: a build
    for i, s in enumerate(out):
        if 0 < i < len(out) - 1 and s["kind"] in ("verse", "bridge", "inst") and s["drums"] < dref - 18:
            s["kind"] = "break"
    for i, s in enumerate(out):
        nxt = out[i + 1] if i + 1 < len(out) else None
        if (nxt and nxt["kind"] == "chorus" and s["kind"] != "chorus" and i > 0 and out[i - 1]["kind"] == "break"
                and dref - 18 <= s["drums"] < dref - 8):
            s["kind"] = "build"
    merged = []
    for s in out:
        m = merged[-1] if merged else None
        if m and m["kind"] == s["kind"] and s["kind"] in ("break", "build", "inst", "intro", "outro"):
            nb = m["bars"] + s["bars"]
            for k in ("energy", "drums"):
                m[k] = round((m[k] * m["bars"] + s[k] * s["bars"]) / nb, 1)
            m["t1"], m["bars"], m["vocal"] = s["t1"], nb, m["vocal"] or s["vocal"]
        else:
            merged.append(s)
    out = merged
    count = {}
    for s in out:
        count[s["kind"]] = count.get(s["kind"], 0) + 1
        s["n"] = count[s["kind"]]
    total = {k: v for k, v in count.items()}
    for s in out:
        s["name"] = NAMES[s["kind"]] + (f" {s['n']}" if total[s["kind"]] > 1 else "")
    return out


# ------------------------------------------------------------------ pitch
def vocal_pitch(pdir: Path, row: dict) -> dict:
    import torch
    import torchcrepe

    x = read_wav(pdir / row["file"])
    y = resample(to_mono(x)[None], 16000)[0].astype(np.float32)
    from .audio_io import DEV as dev  # same device rule as the separators (no Apple GPU before macOS 15)
    audio = torch.from_numpy(y)[None]
    hop = 160
    f0, per = torchcrepe.predict(audio, 16000, hop, 65.0, 1100.0, "full", decoder=torchcrepe.decode.viterbi,
                                 return_periodicity=True, batch_size=1024, device=dev)
    per = torchcrepe.filter.median(per, 3)
    f0 = torchcrepe.filter.mean(f0, 3)
    f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
    if hasattr(torchcrepe.infer, "model"):
        del torchcrepe.infer.model  # the bench must not sit on VRAM
    from .gpu import empty_cache

    empty_cache()
    n = len(f0)
    frame = np.lib.stride_tricks.sliding_window_view(np.pad(y, (512, 512)), 1024)[::hop][:n]
    loud = 10 * np.log10(np.mean(frame ** 2, axis=1) + 1e-12)
    loud_ref = np.percentile(loud, 99)
    voiced = (per > 0.45) & (loud > loud_ref - 40)
    midi = np.where(voiced, 69 + 12 * np.log2(np.maximum(f0, 1) / 440.0), np.nan)
    notes = _notes(midi, loud - loud_ref, 0.01)
    curve = [None if np.isnan(m) else round(float(m), 2) for m in midi]
    return {"hop": 0.01, "midi": curve, "notes": notes, "row": row["id"], "model": "torchcrepe full (MIT), viterbi"}


def _notes(midi: np.ndarray, loud_rel: np.ndarray, hop: float, step: float = 0.6, min_dur: float = 0.08) -> list[list[float]]:
    notes, i, n = [], 0, len(midi)
    while i < n:
        if np.isnan(midi[i]):
            i += 1
            continue
        j, ref, run = i, [midi[i]], 0
        while j + 1 < n and not np.isnan(midi[j + 1]):
            med = float(np.median(ref[-12:]))
            if abs(midi[j + 1] - med) > step:
                run += 1
                if run >= 4:  # 40 ms away from the note: a new one
                    j -= 3
                    break
            else:
                run = 0
            ref.append(midi[j + 1])
            j += 1
        t0, t1 = i * hop, (j + 1) * hop
        if t1 - t0 >= min_dur:
            seg = midi[i:j + 1]
            p = float(np.median(seg[~np.isnan(seg)]))
            v = int(np.clip(60 + 2.2 * float(np.mean(loud_rel[i:j + 1])) + 50, 20, 127))
            notes.append([round(t0, 3), round(t1, 3), int(round(p)), v])
        i = j + 1
    return notes


# ------------------------------------------------------------------ pads
DRUM_ORDER = ["kick", "snare", "clap", "hat", "cymbal", "tom", "other", "perc"]


def _fade(x: np.ndarray, fin: float = 0.002, fout: float = 0.03) -> np.ndarray:
    x = x.copy()
    a, b = min(x.shape[1] // 2, int(fin * SR)), min(x.shape[1] // 2, int(fout * SR))
    if a:
        x[:, :a] *= np.linspace(0, 1, a, dtype=np.float32)
    if b:
        x[:, -b:] *= np.linspace(1, 0, b, dtype=np.float32) ** 2
    return x


def _hits(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import librosa

    y = resample(to_mono(x)[None], ONSET_SR)[0]
    env = librosa.onset.onset_strength(y=y, sr=ONSET_SR, hop_length=ONSET_HOP)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=ONSET_SR, hop_length=ONSET_HOP, units="time", backtrack=True, delta=0.08, wait=2)
    m = to_mono(x)
    pk = np.array([float(np.max(np.abs(m[int(t * SR): int(t * SR) + int(0.03 * SR)]) if int(t * SR) < m.size else 0)) for t in on])
    keep = pk > (pk.max() if pk.size else 0) * 10 ** (-30 / 20)
    return np.asarray(on)[keep], pk[keep]


def _oneshot(pdir: Path, row: dict, mix: np.ndarray) -> tuple[np.ndarray, float] | None:
    x = read_wav(pdir / row["file"])
    on, pk = _hits(x)
    if on.size < 2:
        return None
    best, bs = None, -1e9
    for k, (t, p) in enumerate(zip(on, pk)):
        if p < np.percentile(pk, 60):
            continue
        t1 = min(t + 0.7, on[k + 1] - 0.005 if k + 1 < on.size else t + 0.7)
        if t1 - t < 0.06:
            continue
        a, b = int(t * SR), int(t1 * SR)
        seg, rest = x[:, a:b], mix[:, a:b] - x[:, a:b]
        clean = rms_db(seg) - rms_db(rest)  # louder than everything else at that moment = cleaner hit
        s = clean + 0.3 * 20 * np.log10(p + 1e-9)
        if s > bs:
            bs, best = s, (a, b)
    if best is None:
        return None
    seg = x[:, best[0]:best[1]]
    env = np.abs(to_mono(seg))
    thr = env.max() * 10 ** (-50 / 20)
    last = int(np.nonzero(env > thr)[0][-1]) + int(0.01 * SR) if np.any(env > thr) else seg.shape[1]
    return _fade(seg[:, :max(int(0.05 * SR), last)]), best[0] / SR


def _loop(x: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Bar-exact loop; its last 8 ms lean into the audio just before its start, so the turn has no click."""
    a, b = int(round(t0 * SR)), int(round(t1 * SR))
    seg = x[:, a:b].copy()
    k = int(0.008 * SR)
    if seg.shape[1] > 4 * k and a >= k:
        r = np.linspace(0, 1, k, dtype=np.float32)
        seg[:, -k:] = seg[:, -k:] * (1 - r) + x[:, a - k:a] * r
    return seg


def pads(pdir: Path, p: dict, practice: dict, secs: list[dict]) -> list[dict]:
    out_dir = pdir / "pads"
    out_dir.mkdir(exist_ok=True)
    for f in out_dir.glob("*.wav"):
        f.unlink()
    mix = read_wav(pdir / "mix.wav")
    bpm = practice.get("bpm") or (p.get("music") or {}).get("bpm") or 120
    key = (p.get("music") or {}).get("key", "")
    res = []

    def add(name, kind, x, **kw):
        slot = len(res) + 1
        f = f"pads/{slot:02d}_{''.join(c if c.isalnum() else '_' for c in name.lower())}.wav"
        write_wav(pdir / f, x.astype(np.float32))
        res.append({"slot": slot, "name": name, "kind": kind, "file": f, "dur": round(x.shape[1] / SR, 3), **kw})

    drums = _rows(p, {"drums"})
    def order(r):
        n = r["name"].lower()
        return next((i for i, k in enumerate(DRUM_ORDER) if k in n), 9)
    for r in sorted(drums, key=order)[:6]:
        o = _oneshot(pdir, r, mix)
        if o is not None:
            add(r["name"], "oneshot", o[0], row=r["id"], at=round(o[1], 3))
    db = [float(t) for t in practice.get("downbeats", [])]
    bar = float(np.median(np.diff(db))) if len(db) > 2 else 240 / bpm
    ch = next((s for s in secs if s.get("kind") == "chorus"), None) or max(secs, key=lambda s: s["energy"]) if secs else None
    start = min((t for t in db if ch and t >= ch["t0"] - 0.05), default=db[len(db) // 2] if db else 0.0) if db else 0.0
    beat = bar / 4
    lead = next((r for r in _rows(p, {"vocals"}) if "LEAD" in r["name"]), None)
    if lead is not None:
        x = read_wav(pdir / lead["file"])
        best, bt = -1e9, start
        for k in range(16):
            t = start + k * beat
            e = rms_db(x[:, int(t * SR): int((t + beat) * SR)])
            if e > best:
                best, bt = e, t
        add("VOCAL CHOP", "oneshot", _fade(x[:, int(bt * SR): int((bt + beat) * SR)], 0.003, 0.02), row=lead["id"], at=round(bt, 3))
    fams = [("DRUMS", {"drums"}), ("BASS", {"bass"}), ("GUITARS", {"guitars"}), ("KEYS", {"keys"}), ("OTHER", {"other"}), ("VOCALS", {"vocals"})]
    for nm, gs in fams:
        rs = _rows(p, gs)
        if not rs:
            continue
        x = _sum(pdir, rs, mix.shape[1])
        if rms_db(x[:, int(start * SR): int((start + 2 * bar) * SR)]) < -45:
            continue
        add(f"{nm} LOOP", "loop", _loop(x, start, start + 2 * bar), bars=2, at=round(start, 3))
    add("MIX LOOP", "loop", _loop(mix, start, start + 4 * bar), bars=4, at=round(start, 3))
    inst = _sum(pdir, [r for r in _rows(p) if r["group"] not in ("vocals",)], mix.shape[1])
    add("INSTRUMENTAL LOOP", "loop", _loop(inst, start, start + 4 * bar), bars=4, at=round(start, 3))
    for s in secs:
        if len(res) >= 16:
            break
        if s["kind"] in ("intro", "break", "build", "bridge", "outro") and s["t1"] - s["t0"] >= 2 * bar - 0.1:
            t0 = min((t for t in db if t >= s["t0"] - 0.05), default=s["t0"])
            add(f"{s['name']} LOOP", "loop", _loop(mix, t0, t0 + 2 * bar), bars=2, at=round(t0, 3))
    seen = {r["name"] for r in res}
    for s in secs:                                   # still room: one more loop per remaining part of the song
        if len(res) >= 16:
            break
        nm = f"{s['name']} LOOP"
        if nm in seen or s["t1"] - s["t0"] < 2 * bar - 0.1 or s["kind"] == "chorus" and s["t0"] <= start + 0.1 <= s["t1"]:
            continue
        t0 = min((t for t in db if t >= s["t0"] - 0.05), default=s["t0"])
        add(nm, "loop", _loop(mix, t0, t0 + 2 * bar), bars=2, at=round(t0, 3)); seen.add(nm)
    meta = {"bpm": bpm, "key": key, "bar": round(bar, 4), "pads": res[:16]}
    (out_dir / "pads.json").write_text(json.dumps(meta), "utf-8")
    return meta


# ------------------------------------------------------------------ replace
def replace(pdir: Path, row: dict, shot: np.ndarray) -> np.ndarray:
    x = read_wav(pdir / row["file"])
    on, pk = _hits(x)
    out = np.zeros_like(x)
    if on.size == 0:
        return out
    sp = float(np.max(np.abs(shot)) or 1.0)
    for k, (t, p) in enumerate(zip(on, pk)):
        a = int(t * SR)
        end = int(on[k + 1] * SR) if k + 1 < on.size else a + shot.shape[1]
        n = min(shot.shape[1], end - a, x.shape[1] - a)
        if n <= 0:
            continue
        seg = shot[:, :n] * (p / sp)
        f = min(n, int(0.005 * SR))
        if n < shot.shape[1] and f:  # choke: the next hit cuts this one
            seg[:, -f:] *= np.linspace(1, 0, f, dtype=np.float32)
        out[:, a:a + n] += seg
    return out
