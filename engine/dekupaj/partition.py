"""Turn the 53-stem model's guesses into rows that add back to the input exactly.

The model's outputs overlap: parents (drums, keys, strings...) repeat their children, and some heads hear the same
instrument (piano and digital piano). Here the guesses only shape soft masks; the audio always comes from the input:

1. candidates = the leaf stems, plus for each top-level family what the family head hears beyond its leaves
   (for drums that is mostly cymbals), in the power domain
2. duplicates (log-power correlation >= dup_corr) keep the louder; quiet candidates are dropped
3. the rest gets a residual row; every row is mask * input, masks sum to 1, so rows sum to the input
"""
from __future__ import annotations

import numpy as np
import torch

from .audio_io import DEV, SR

TOP = ("drums", "keys", "guitar", "strings", "wind", "percussion")


def _leaves(tree: dict, p: str) -> list[str]:
    out = []
    for c in tree.get(p, ()):
        out += _leaves(tree, c) if c in tree else [c]
    return out


def partition(x: np.ndarray, parts: dict[str, np.ndarray], tree: dict, *, floor_db: float = -52.0, rel_db: float = 30.0,
              dup_corr: float = 0.92, max_n: int = 20, skip: tuple[str, ...] = ("vocal", "lead-vocal", "back-vocal"),
              n_fft: int = 4096, hop: int = 1024, block_s: int = 60, log=print) -> tuple[dict[str, np.ndarray], list[str]]:
    """x (2, n) input; parts: stem -> (2, n) guesses. Returns ({name: audio}, dropped) where names are stem names,
    'other <family>' for family remainders and 'other' for the residual."""
    n = x.shape[1]
    names = [k for k in parts if k not in skip]
    leaves = [k for k in names if k not in tree]
    fam = {p: [c for c in _leaves(tree, p) if c in parts] for p in TOP if p in parts}
    cands = leaves + [f"other {p}" for p in fam]
    win = torch.hann_window(n_fft, device=DEV)
    stft = lambda t: torch.stft(t, n_fft, hop, window=win, return_complex=True)  # noqa: E731
    blk, ov = SR * block_s, SR
    starts = list(range(0, n, blk))

    def powers(a: int, b: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        X = stft(torch.from_numpy(np.ascontiguousarray(x[:, a:b])).to(DEV))
        P = {k: stft(torch.from_numpy(np.ascontiguousarray(parts[k][:, a:b])).to(DEV)).abs() ** 2 for k in leaves + list(fam)}
        for p, kids in fam.items():
            P[f"other {p}"] = torch.clamp(P.pop(p) - sum((P[c] for c in kids), torch.zeros_like(X.real)), min=0)
        return X, P

    # ---- pass 1: energy and a coarse log-power picture of every candidate
    energy = {k: 0.0 for k in cands}
    e_x = 0.0
    feats: dict[str, list[np.ndarray]] = {k: [] for k in cands}
    nb = 48
    with torch.no_grad():
        for s in starts:
            a, b = s, min(n, s + blk)
            X, P = powers(a, b)
            e_x += float((X.abs() ** 2).sum())
            for k in cands:
                energy[k] += float(P[k].sum())
                m = P[k].sum(0)[: (P[k].shape[1] // nb) * nb].reshape(nb, -1, P[k].shape[-1]).sum(1)  # (bands, frames)
                feats[k].append(torch.log10(m + 1e-9).cpu().numpy())
            del X, P
    x_db = 10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20)
    level = {k: x_db + 10 * np.log10(energy[k] / max(e_x, 1e-20) + 1e-20) for k in cands}
    order = sorted(cands, key=lambda k: -level[k])
    keep = [k for k in order if level[k] > max(floor_db, x_db - rel_db)]
    F = {k: np.concatenate(feats[k], 1).ravel() for k in keep}
    dropped = []
    chosen: list[str] = []
    def same(a: np.ndarray, b: np.ndarray) -> bool:
        live = (a > a.max() - 4) | (b > b.max() - 4)  # cells where either is within 40 dB of its peak: silence is not likeness
        return live.sum() > 100 and np.corrcoef(a[live], b[live])[0, 1] >= dup_corr

    for k in keep:
        dup = next((c for c in chosen if same(F[k], F[c])), None)
        if dup:
            dropped.append(f"{k} (same sound as {dup})")
            continue
        chosen.append(k)
    chosen = chosen[:max_n]
    log("rows from the 53-stem guesses: " + ", ".join(f"{k} {level[k]:.0f}" for k in chosen)
        + (f"; merged: {', '.join(dropped)}" if dropped else ""))

    # ---- pass 2: masks, cut the input
    out = {k: np.zeros_like(x) for k in chosen + ["other"]}
    wsum = np.zeros(n, np.float32)
    with torch.no_grad():
        for s in starts:
            a, b = max(0, s - ov), min(n, s + blk + ov)
            fade = np.ones(b - a, np.float32)
            if a > 0:
                fade[:ov] = np.linspace(0, 1, ov, dtype=np.float32)
            if b < n:
                fade[-ov:] = np.linspace(1, 0, ov, dtype=np.float32)
            X, P = powers(a, b)
            Px = X.abs() ** 2
            tot = sum((P[k] for k in chosen), torch.zeros_like(Px))
            P["other"] = torch.clamp(Px - tot, min=0)
            den = tot + P["other"] + 1e-10
            for k in chosen + ["other"]:
                y = torch.istft(P[k] / den * X, n_fft, hop, window=win, length=b - a).cpu().numpy()
                out[k][:, a:b] += y * fade
            wsum[a:b] += fade
            del X, P, Px, tot, den
    wsum[wsum == 0] = 1
    out = {k: (v / wsum).astype(np.float32) for k, v in out.items()}
    # what the STFT round trip did not give back rides on the residual, so the sum is exact
    out["other"] += x - sum(out.values())
    return out, dropped
