"""Audio I/O, masks, gating and peaks. Everything runs at 44.1 kHz stereo float32 (shape: ch, n)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 44100
_BIN = Path(__file__).resolve().parents[1] / "tools" / "bin"


def _tool(name: str) -> str:
    local = _BIN / (name + (".exe" if __import__("os").name == "nt" else ""))
    return shutil.which(name) or (str(local) if local.exists() else name)


FFMPEG = _tool("ffmpeg")
FFPROBE = _tool("ffprobe")
def _mac_major() -> int:
    import platform

    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except ValueError:
        return 0


def _trial(dev: str) -> None:
    """The operations the separators lean on (reflect pad, STFT, GELU), once, small."""
    x = torch.randn(1, 2, 4096, device=dev)
    x = torch.nn.functional.pad(x, (256, 256), mode="reflect")
    spec = torch.stft(x.reshape(2, -1), 512, window=torch.hann_window(512, device=dev), return_complex=True)
    torch.nn.functional.gelu(torch.view_as_real(spec)).sum().item()


def _pick_device() -> str:
    """DEKUPAJ_DEVICE=cuda|mps|cpu overrides; else NVIDIA, then the Apple GPU from macOS 15, then the processor.

    Apple GPU before macOS 15: on 13 torch's Metal kernels fail ("language version 3.1 is incompatible with this
    OS"); on 14 a small run passes and then the whole process aborts inside a linear layer (an Objective-C exception
    no Python code can catch). So those Macs use the processor. A small trial run decides the rest: a failure there
    means slower, not a crash."""
    import os
    import sys

    want = os.environ.get("DEKUPAJ_DEVICE")
    if want:
        return want
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        if sys.platform == "darwin" and _mac_major() < 15:
            return "cpu"
        try:
            _trial("mps")
            return "mps"
        except Exception:  # noqa: BLE001
            return "cpu"
    return "cpu"


DEV = _pick_device()
if DEV in ("cuda", "mps"):
    from .gpu import cap

    cap()


def probe(path: Path) -> dict:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    streams = info.get("streams", [])
    has_video = any(
        s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0
        for s in streams
    )
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return {
        "has_video": has_video,
        "has_audio": has_audio,
        "duration": float(info.get("format", {}).get("duration", 0) or 0),
    }


def decode(path: Path) -> np.ndarray:
    """Any ffmpeg-readable file -> (2, n) float32 at 44.1 kHz."""
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()
    return x


def write_wav(path: Path, x: np.ndarray, subtype: str = "FLOAT") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.ascontiguousarray(x.T), SR, subtype=subtype)


def write_preview(path: Path, x: np.ndarray) -> None:
    """Lossless 16-bit FLAC for the browser: sample-aligned, half the size of a WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.ascontiguousarray(np.clip(x, -1, 1).T), SR, format="FLAC", subtype="PCM_16")


def read_wav(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    assert sr == SR, f"{path} is {sr} Hz"
    return y.T.copy()


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(0) if x.ndim == 2 else x


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))
    return 20 * np.log10(r + 1e-12)


def resample(x: np.ndarray, sr_out: int, sr_in: int = SR) -> np.ndarray:
    import torchaudio.functional as AF

    t = torch.from_numpy(np.ascontiguousarray(x)).float()
    return AF.resample(t, sr_in, sr_out).numpy()


def peaks(x: np.ndarray, n: int = 1200) -> list[float]:
    m = np.abs(to_mono(x))
    if m.size == 0:
        return [0.0] * n
    edges = np.linspace(0, m.size, n + 1).astype(int)
    out = [float(m[a:b].max()) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])]
    top = max(out) or 1.0
    return [round(v / top, 3) for v in out]


def stereo_stems_from_mono(mix: np.ndarray, estimates: list[np.ndarray], n_fft: int = 4096, hop: int = 1024) -> list[np.ndarray]:
    """Turn mono model estimates into stereo stems with a soft (Wiener-style) mask on the stereo mix.

    The masks sum to 1 in every time-frequency bin, so the stems sum back to the original mix.
    """
    n = mix.shape[1]
    win = torch.hann_window(n_fft, device=DEV)
    stft = lambda t: torch.stft(t, n_fft, hop, window=win, return_complex=True)  # noqa: E731
    out: list[np.ndarray] = []
    chunk = SR * 60  # 60 s blocks keep VRAM flat for long files; blocks overlap to hide seams
    ov = SR
    acc = [np.zeros_like(mix) for _ in estimates]
    wsum = np.zeros(n, dtype=np.float32)
    start = 0
    while start < n:
        a = max(0, start - ov)
        b = min(n, start + chunk + ov)
        with torch.no_grad():
            X = stft(torch.from_numpy(mix[:, a:b]).to(DEV))  # (2, F, T)
            P = torch.stack([stft(torch.from_numpy(e[a:b]).to(DEV)).abs() ** 2 for e in estimates])  # (K, F, T)
            M = P / (P.sum(0, keepdim=True) + 1e-10)
            for k in range(len(estimates)):
                y = torch.istft(M[k][None] * X, n_fft, hop, window=win, length=b - a)
                fade = np.ones(b - a, dtype=np.float32)
                if a > 0:
                    fade[:ov] = np.linspace(0, 1, ov, dtype=np.float32)
                if b < n:
                    fade[-ov:] = np.linspace(1, 0, ov, dtype=np.float32)
                acc[k][:, a:b] += y.cpu().numpy() * fade
                if k == 0:
                    wsum[a:b] += fade
        start += chunk
    wsum[wsum == 0] = 1
    for k in range(len(estimates)):
        out.append((acc[k] / wsum).astype(np.float32))
    return out


def envelope(n: int, windows: list[tuple[float, float]], fade: float = 0.02) -> np.ndarray:
    """0/1 envelope with linear fades over the given (t0, t1) windows in seconds."""
    env = np.zeros(n, dtype=np.float32)
    f = max(1, int(fade * SR))
    ramp = np.linspace(0, 1, f, dtype=np.float32)
    for t0, t1 in windows:
        a, b = max(0, int(t0 * SR)), min(n, int(t1 * SR))
        if b <= a:
            continue
        seg = np.ones(b - a, dtype=np.float32)
        k = min(f, (b - a) // 2)
        if k > 0:
            seg[:k] = ramp[:k] if k == f else np.linspace(0, 1, k, dtype=np.float32)
            seg[-k:] = seg[:k][::-1]
        env[a:b] = np.maximum(env[a:b], seg)
    return env


def crop(x: np.ndarray, t0: float, t1: float) -> np.ndarray:
    a, b = max(0, int(t0 * SR)), min(x.shape[-1], int(t1 * SR))
    return x[..., a:b]


def encode(src_wav: Path, dst: Path, fmt: str, video_from: Path | None = None) -> Path:
    """Encode a float WAV into the requested delivery format with ffmpeg."""
    fmt = fmt.lower()
    ext = {"wav16": "wav", "wav32": "wav"}.get(fmt, fmt)
    dst = Path(str(dst) + "." + ext)  # callers pass a base name; names may contain dots (timecodes)
    if fmt == "wav":
        args = ["-c:a", "pcm_s24le"]
    elif fmt == "wav16":
        args = ["-c:a", "pcm_s16le", "-af", "aresample=osf=s16:dither_method=triangular"]
    elif fmt == "wav32":
        args = ["-c:a", "pcm_f32le"]
    elif fmt == "ogg":
        args = ["-c:a", "libvorbis", "-q:a", "8"]
    elif fmt == "aiff":
        args = ["-c:a", "pcm_s24be"]
    elif fmt == "flac":
        args = ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
    elif fmt == "mp3":
        args = ["-c:a", "libmp3lame", "-b:a", "320k"]
    elif fmt == "m4a":
        args = ["-c:a", "aac", "-b:a", "256k"]
    elif fmt in ("mp4", "mov"):
        if not video_from:
            raise ValueError("this file has no picture to put the sound under")
        acodec = ["-c:a", "aac", "-b:a", "256k"] if fmt == "mp4" else ["-c:a", "pcm_s24le"]
        subprocess.run(
            [FFMPEG, "-v", "error", "-y", "-i", str(video_from), "-i", str(src_wav),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", *acodec, "-shortest", str(dst)],
            check=True,
        )
        return dst
    else:
        raise ValueError(f"unknown format {fmt}")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(src_wav), *args, str(dst)], check=True)
    return dst
