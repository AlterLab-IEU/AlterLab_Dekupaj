"""Type to isolate: pull a described sound ("car horn", "dog barking", "crowd cheering") or a sound like an example region
out of a row into its own row; what is left stays in the source row, so the rows still add up to the mix.

Backend: AudioSep (Liu et al., ByteDance/Surrey, MIT; third_party/AudioSep from the official Space). It hears 32 kHz mono,
so its estimate becomes a soft mask on the 44.1 kHz stereo row (full band kept). Meta's SAM Audio (gated on Hugging Face,
SAM licence) slots in here once access to facebook/sam-audio-* is granted."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .audio_io import DEV, SR, resample

ROOT = Path(__file__).resolve().parents[1]
AS = ROOT / "third_party" / "AudioSep"
AS_SR = 32000


@lru_cache(None)
def audiosep():
    if not (AS / "checkpoint" / "audiosep_base_4M_steps.ckpt").exists():
        raise RuntimeError("AudioSep is not installed: python tools/fetch_models.py")
    sys.path.insert(0, str(AS))
    cwd = os.getcwd()
    os.chdir(AS)  # its CLAP code opens a few files by relative path
    try:
        from models.clap_encoder import CLAP_Encoder
        from utils import load_ss_model, parse_yaml

        import numpy as _np

        sc = getattr(_np, "_core", _np.core).multiarray.scalar
        safe = [(sc, "numpy.core.multiarray.scalar"), _np.dtype] + [(type(_np.dtype(t)), f"numpy.dtypes.{n}") for t, n in
                                                                   (("float64", "Float64DType"), ("float32", "Float32DType"), ("int64", "Int64DType"), ("int32", "Int32DType"))]
        with torch.serialization.safe_globals(safe):  # the checkpoints carry numpy scalars in their metadata; still weights-only
            q = CLAP_Encoder(pretrained_path=str(AS / "checkpoint" / "music_speech_audioset_epoch_15_esc_89.98.pt")).eval()
            m = load_ss_model(configs=parse_yaml(str(AS / "config" / "audiosep_base.yaml")),
                              checkpoint_path=str(AS / "checkpoint" / "audiosep_base_4M_steps.ckpt"), query_encoder=q).eval().to(DEV)
    finally:
        os.chdir(cwd)
    m.ss_model.sampling_rate = AS_SR  # chunk_inference reads it; the released model never sets it
    return m


def _condition(m, text: str | None, example: np.ndarray | None) -> torch.Tensor:
    with torch.no_grad():
        if example is not None:
            mono = resample(example, AS_SR).mean(0).astype(np.float32)
            e = m.query_encoder.get_query_embed(modality="audio", audio=torch.from_numpy(mono)[None].to("cpu"), device=DEV)
            if text:
                t = m.query_encoder.get_query_embed(modality="text", text=[text], device=DEV)
                e = 0.5 * (e.to(t.device) + t)
            return e.to(DEV)
        return m.query_encoder.get_query_embed(modality="text", text=[text], device=DEV).to(DEV)


def _separate32(m, x32: np.ndarray, cond: torch.Tensor, win_s: float = 5.0) -> np.ndarray:
    """5 s windows (what the model was trained on), half overlap, Hann overlap-add; short input is padded."""
    W, H = int(win_s * AS_SR), int(win_s * AS_SR) // 2
    n = len(x32)
    total = max(W, int(np.ceil((n - W) / H)) * H + W) if n > W else W
    xp = np.zeros(total + 2 * H, np.float32)
    xp[H:H + n] = x32
    out, wsum = np.zeros_like(xp), np.zeros_like(xp)
    w = np.hanning(W).astype(np.float32) + 1e-3
    with torch.no_grad():
        film = m.ss_model.film(conditions=cond)
        for s0 in range(0, len(xp) - W + 1, H):
            seg = m.ss_model.base(mixtures=torch.from_numpy(xp[s0:s0 + W])[None, None].to(DEV), film_dict=film)["waveform"]
            out[s0:s0 + W] += seg.reshape(-1).float().cpu().numpy() * w
            wsum[s0:s0 + W] += w
    return (out / np.maximum(wsum, 1e-3))[H:H + n]


def extract(x: np.ndarray, text: str | None = None, example: np.ndarray | None = None, n_fft: int = 4096, hop: int = 1024) -> np.ndarray:
    """(2, n) at 44.1 kHz -> the part of x that matches the text and/or the example; x minus it is what stays."""
    if not text and example is None:
        raise ValueError("say what to isolate, or give an example region")
    m = audiosep().to(DEV)
    try:
        return _extract(m, x, text, example, n_fft, hop)
    finally:  # park it: the bench server stays up beside full splits that want the whole card
        m.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _extract(m, x: np.ndarray, text: str | None, example: np.ndarray | None, n_fft: int, hop: int) -> np.ndarray:
    cond = _condition(m, text, example)
    est = np.stack([resample(_separate32(m, resample(x[c:c + 1], AS_SR)[0], cond)[None], SR, AS_SR)[0][: x.shape[1]] for c in range(2)])
    if est.shape[1] < x.shape[1]:
        est = np.pad(est, ((0, 0), (0, x.shape[1] - est.shape[1])))
    # soft mask at full rate: below 15 kHz from the estimate, above it the 11-15 kHz mask carried up per frame
    win = torch.hann_window(n_fft, device=DEV)
    X = torch.stft(torch.from_numpy(x).to(DEV), n_fft, hop, window=win, return_complex=True)
    E = torch.stft(torch.from_numpy(est.astype(np.float32)).to(DEV), n_fft, hop, window=win, return_complex=True)
    M = (E.abs() / (X.abs() + 1e-8)).clamp(0, 1)
    f = torch.fft.rfftfreq(n_fft, 1 / SR).to(DEV)
    hi, band = f > 15000, (f > 11000) & (f <= 15000)
    M[:, hi, :] = M[:, band, :].mean(1, keepdim=True)
    y = torch.istft(M * X, n_fft, hop, window=win, length=x.shape[1]).cpu().numpy().astype(np.float32)
    return y
