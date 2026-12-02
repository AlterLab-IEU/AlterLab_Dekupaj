"""Spectral view and brush: a log-frequency picture of a row for the bench, and moving a time x frequency box of sound
from one row to another (soft edges, so nothing clicks and the rows still add up to the mix)."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from .audio_io import DEV, SR, read_wav

F_LO, F_HI, H = 30.0, 20000.0, 192


def y_to_hz(y: np.ndarray | float, h: int = H) -> np.ndarray | float:
    """Row 0 is the top (20 kHz), row h-1 the bottom (30 Hz) — the bench uses the same mapping."""
    return F_LO * (F_HI / F_LO) ** (1.0 - np.asarray(y) / (h - 1))


def _png_gray(img: np.ndarray) -> bytes:
    h, w = img.shape
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def picture(wav: Path, out: Path, max_w: int = 8192) -> Path:
    """Grayscale PNG, H log-spaced bands x up to max_w frames over the whole file (-90..0 dBFS -> 0..255); cached by mtime."""
    if out.exists() and out.stat().st_mtime >= wav.stat().st_mtime:
        return out
    x = read_wav(wav).mean(0)
    n_fft = 4096
    hop = max(256, int(np.ceil(len(x) / max_w)))
    X = torch.stft(torch.from_numpy(x).to(DEV), n_fft, hop, window=torch.hann_window(n_fft, device=DEV), return_complex=True).abs()
    P = (X ** 2).cpu().numpy()  # (bins, frames)
    f = np.fft.rfftfreq(n_fft, 1 / SR)
    edges = y_to_hz(np.arange(H + 1) - 0.5)[::-1]  # low -> high
    idx = np.clip(np.searchsorted(f, edges), 1, len(f) - 1)
    bands = np.empty((H, P.shape[1]), np.float32)
    for b in range(H):
        a, z = idx[b], max(idx[b + 1], idx[b] + 1)
        bands[b] = P[a:z].mean(0) if z - a > 1 else P[a]
    db = 10 * np.log10(bands / (n_fft / 4) ** 2 + 1e-12)
    img = np.clip((db + 90) / 90 * 255, 0, 255).astype(np.uint8)[::-1]  # high frequencies on top
    out.write_bytes(_png_gray(np.ascontiguousarray(img)))
    return out


def box_mask(n: int, t0: float, t1: float, f0: float, f1: float, n_fft: int = 4096, hop: int = 1024, fade_s: float = 0.01, taper_oct: float = 1 / 6) -> torch.Tensor:
    """(bins, frames) soft rectangle: linear fades in time, log-frequency tapers at the edges."""
    frames = 1 + n // hop
    t = np.arange(frames) * hop / SR
    tm = np.clip(np.minimum((t - t0) / fade_s + 0.5, (t1 - t) / fade_s + 0.5), 0, 1)
    f = np.maximum(np.fft.rfftfreq(n_fft, 1 / SR), 1.0)
    lo, hi = min(f0, f1), max(f0, f1)
    fm = np.clip(np.minimum(np.log2(f / lo) / taper_oct + 0.5, np.log2(hi / f) / taper_oct + 0.5), 0, 1)
    if lo <= F_LO * 1.05:
        fm[f < lo] = 1.0  # box reaching the bottom of the picture takes the lows too
    if hi >= F_HI * 0.95:
        fm[f > hi] = 1.0  # and reaching the top takes the highs
    return torch.from_numpy(np.outer(fm, tm).astype(np.float32)).to(DEV)


def cut_box(x: np.ndarray, t0: float, t1: float, f0: float, f1: float, n_fft: int = 4096, hop: int = 1024) -> np.ndarray:
    """The part of x inside the box (x minus it is what stays)."""
    win = torch.hann_window(n_fft, device=DEV)
    X = torch.stft(torch.from_numpy(x).to(DEV), n_fft, hop, window=win, return_complex=True)
    M = box_mask(x.shape[1], t0, t1, f0, f1, n_fft, hop)[None, :, : X.shape[-1]]
    return torch.istft(M * X, n_fft, hop, window=win, length=x.shape[1]).cpu().numpy().astype(np.float32)
