"""Stems to a 5.1 or 7.1 bed. Each row goes where a re-recording mixer would start it:
dialogue to the centre, room and ambience into the surrounds (decorrelated), music and effects across the front
with their width sent back, low end of effects / kick / bass to the LFE. The bench state (mute, solo, volume, strip)
is already in the rows that come in. Channel order is SMPTE / WAVE: L R C LFE Ls Rs (7.1: L R C LFE Lss Rss Lrs Rrs)."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

from .audio_io import SR

LAYOUTS = {"5.1": ["L", "R", "C", "LFE", "Ls", "Rs"], "7.1": ["L", "R", "C", "LFE", "Lss", "Rss", "Lrs", "Rrs"]}


def _decorrelators(n: int = 2048, k: int = 4) -> list[np.ndarray]:
    """Flat-magnitude, random-phase FIRs (fixed seed) so surround copies don't fold back as comb filters."""
    rng = np.random.default_rng(51)
    out = []
    for _ in range(k):
        ph = rng.uniform(-np.pi, np.pi, n // 2 + 1)
        ph[0] = ph[-1] = 0.0
        h = np.fft.irfft(np.exp(1j * ph), n)
        h *= np.hanning(n) ** 0.5
        out.append((h / np.sqrt(np.sum(h ** 2))).astype(np.float32))
    return out


_DEC = _decorrelators()


def _dec(x: np.ndarray, i: int) -> np.ndarray:
    return fftconvolve(x, _DEC[i % len(_DEC)], mode="full")[: x.shape[-1]].astype(np.float32)


def _lp(x: np.ndarray, hz: float) -> np.ndarray:
    return sosfiltfilt(butter(4, hz, "low", fs=SR, output="sos"), x).astype(np.float32)


def placement(row: dict, mode: str) -> str:
    g, kind, name = row["group"], row.get("kind", ""), row["name"].upper()
    if g == "dialogue":
        return "room" if kind == "room" or "REVERB" in name else ("noise" if kind == "noise" else "centre")
    if g == "vocals":
        if kind == "room" or "REVERB" in name:
            return "room"
        return "back" if "BACK" in name else "lead"
    if g == "effects":
        return "ambience" if kind == "bed" or "AMBIENCE" in name or "BED" in name else "front"
    if g in ("drums", "bass"):
        return "front_lfe"
    if g == "other":
        return "wide"
    return "front_wide"  # music (film), guitars, keys, strings, horns


def upmix(rows: list[tuple[dict, np.ndarray]], mode: str, layout: str = "5.1") -> tuple[np.ndarray, dict]:
    """rows: (row, rendered (2, n)) -> (channels, n) float32 and a note of where each row went."""
    names = LAYOUTS[layout]
    n = max(x.shape[1] for _, x in rows) if rows else 0
    ch = {c: np.zeros(n, np.float32) for c in names}
    lfe_src = np.zeros(n, np.float32)
    surround = [c for c in names if c not in ("L", "R", "C", "LFE")]
    sl, sr_ = surround[0::2], surround[1::2]  # left-side and right-side surrounds
    where: dict[str, str] = {}

    def to_surrounds(left: np.ndarray, right: np.ndarray, g: float, seed: int) -> None:
        for j, (a, b) in enumerate(zip(sl, sr_)):
            ch[a] += g / np.sqrt(len(sl)) * _dec(left, seed + 2 * j)
            ch[b] += g / np.sqrt(len(sr_)) * _dec(right, seed + 2 * j + 1)

    for i, (row, x) in enumerate(rows):
        L, R = x[0, :n], x[1, :n]
        mid, side = 0.5 * (L + R), 0.5 * (L - R)
        p = placement(row, mode)
        where[row["name"]] = p
        if p == "centre":
            ch["C"] += mid
            ch["L"] += side
            ch["R"] -= side
        elif p == "lead":
            ch["C"] += 0.8 * mid
            ch["L"] += 0.2 * mid + side
            ch["R"] += 0.2 * mid - side
        elif p in ("room", "noise"):
            ch["L"] += 0.5 * L
            ch["R"] += 0.5 * R
            to_surrounds(L, R, 0.707, i)
        elif p == "back":
            ch["L"] += 0.7 * L
            ch["R"] += 0.7 * R
            to_surrounds(L, R, 0.6, i)
        elif p == "ambience":
            ch["L"] += 0.7 * L
            ch["R"] += 0.7 * R
            to_surrounds(L, R, 0.7, i)
            lfe_src += 0.5 * mid
        elif p == "wide":
            ch["L"] += 0.6 * L
            ch["R"] += 0.6 * R
            to_surrounds(L, R, 0.75, i)
        elif p == "front_lfe":
            ch["L"] += L
            ch["R"] += R
            lfe_src += mid
        elif p == "front":
            ch["L"] += L
            ch["R"] += R
            lfe_src += mid
        else:  # front_wide: the full stereo in front, its width (side) also from behind
            ch["L"] += L
            ch["R"] += R
            to_surrounds(side, -side, 0.5, i)
            lfe_src += 0.5 * mid
    ch["LFE"] = 0.5 * _lp(lfe_src, 120.0)
    return np.stack([ch[c] for c in names]), where


def downmix(x: np.ndarray, layout: str = "5.1") -> np.ndarray:
    """ITU-R BS.775 Lo/Ro (LFE dropped) for the fold-down check."""
    names = LAYOUTS[layout]
    c = {k: x[i] for i, k in enumerate(names)}
    sl = sum(c[k] for k in names[4::2])
    sr_ = sum(c[k] for k in names[5::2])
    k = 0.7071
    return np.stack([c["L"] + k * c["C"] + k * sl, c["R"] + k * c["C"] + k * sr_])


_MASK = {"5.1": 0x60F, "7.1": 0x63F}  # FL FR FC LFE + SL SR (5.1);  + BL BR (7.1)


def wav_order(layout: str) -> list[str]:
    """WAVE_FORMAT_EXTENSIBLE speaker order: rears (BL BR) come before sides (SL SR)."""
    return ["L", "R", "C", "LFE", "Ls", "Rs"] if layout == "5.1" else ["L", "R", "C", "LFE", "Lrs", "Rrs", "Lss", "Rss"]


def write_multichannel(path, x: np.ndarray, layout: str) -> None:
    """24-bit WAVE_FORMAT_EXTENSIBLE with the speaker mask set, channels in WAV order."""
    import struct

    names = LAYOUTS[layout]
    y = np.stack([x[names.index(c)] for c in wav_order(layout)])
    nch, n = y.shape
    q = np.ascontiguousarray(np.clip(np.round(y.T * 8388607.0), -8388608, 8388607).astype("<i4"))
    pcm = q.view(np.uint8).reshape(n, nch, 4)[:, :, :3].tobytes()
    guid = bytes.fromhex("0100000000001000800000aa00389b71")  # KSDATAFORMAT_SUBTYPE_PCM
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, nch, SR, SR * nch * 3, nch * 3, 24, 22, 24, _MASK[layout]) + guid
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", len(body)) + body)
