"""Lazy model loaders. Each model loads once per server process and stays on the GPU."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .audio_io import DEV, SR, resample

# Half precision on both GPUs. On an M3 Max, Whisper word timing in float16 gave the same words as float32 with half the
# memory (7 GB instead of 13 GB, which did not fit a Mac's GPU share); the processor stays float32.
HALF = torch.float16 if DEV in ("cuda", "mps") else torch.float32


def _t(x):
    """transformers versions differ on whether get_*_features returns a tensor or an output object."""
    if isinstance(x, torch.Tensor):
        return x
    for k in ("pooler_output", "text_embeds", "audio_embeds", "last_hidden_state"):
        v = getattr(x, k, None)
        if isinstance(v, torch.Tensor):
            return v
    return x[0]


# ---------- music / dialogue / effects ----------
@lru_cache(None)
def dnr():
    from dbs.models import DBSTIGER

    return DBSTIGER.from_pretrained("JusperLee/DBS-TIGER-DnR").to(DEV).eval()


def separate_dnr(mix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(2, n) mix -> mono (music, effects, speech) estimates, each (n,)."""
    from dbs.engine import separate

    model = dnr()
    mono = torch.from_numpy(mix.mean(0)).view(1, 1, -1).to(DEV)
    with torch.inference_mode():
        res = separate(model, mono, {"mode": "chunked", "chunk_seconds": 6.0, "hop_seconds": 3.0}, sample_rate=SR)[0]
    music, sfx, speech = (r.detach().float().reshape(-1).cpu().numpy() for r in res)
    n = mix.shape[1]
    fit = lambda a: np.pad(a, (0, max(0, n - a.size)))[:n].astype(np.float32)  # noqa: E731
    return fit(music), fit(sfx), fit(speech)


# ---------- instruments ----------
@lru_cache(None)
def demucs6():
    from demucs.pretrained import get_model

    m = get_model("htdemucs_6s")
    m.to(DEV).eval()
    return m


def separate_instruments(music: np.ndarray) -> dict[str, np.ndarray]:
    from demucs.apply import apply_model

    m = demucs6()
    wav = torch.from_numpy(music).float()
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    with torch.inference_mode():
        out = apply_model(m, ((wav - mu) / sd)[None], device=DEV, shifts=1, split=True, overlap=0.25, progress=False)[0]
    out = out * sd + mu
    return {name: out[i].cpu().numpy().astype(np.float32) for i, name in enumerate(m.sources)}


# ---------- speech ----------
@lru_cache(None)
def whisper():
    from transformers import pipeline

    kw = dict(model="openai/whisper-large-v3-turbo", device=0 if DEV == "cuda" else ("mps" if DEV == "mps" else -1))
    try:
        return pipeline("automatic-speech-recognition", dtype=HALF, **kw)
    except TypeError:
        return pipeline("automatic-speech-recognition", torch_dtype=HALF, **kw)


def transcribe(speech_mono_44k: np.ndarray, windows: list[tuple[float, float]]) -> list[dict]:
    """Whisper on each speech window (< 30 s, cut at pauses), so timestamps are short-form and reliable."""
    if not windows:
        return []
    a16 = resample(speech_mono_44k[None], 16000)[0]
    clips = [a16[int(a * 16000) : int(b * 16000)] for a, b in windows]
    asr = whisper()
    outs = asr([{"raw": c, "sampling_rate": 16000} for c in clips], return_timestamps=True, batch_size=8,
               generate_kwargs={"task": "transcribe"})
    lines = []
    for (w0, w1), out in zip(windows, outs):
        chunks = out.get("chunks") or [{"text": out.get("text", ""), "timestamp": (0.0, w1 - w0)}]
        for i, c in enumerate(chunks):
            t0, t1 = c["timestamp"]
            t0 = 0.0 if t0 is None else t0
            if t1 is None:
                nxt = chunks[i + 1]["timestamp"][0] if i + 1 < len(chunks) else None
                t1 = nxt if nxt is not None else w1 - w0
            text = c["text"].strip()
            if text and t1 > t0:
                lines.append({"t0": float(w0 + t0), "t1": float(min(w1, w0 + t1)), "text": text})
    return lines


@lru_cache(None)
def speaker_model():
    from transformers import AutoFeatureExtractor, WavLMForXVector

    name = "microsoft/wavlm-base-plus-sv"
    return AutoFeatureExtractor.from_pretrained(name), WavLMForXVector.from_pretrained(name).to(DEV).eval()


def speaker_embeddings(clips16k: list[np.ndarray]) -> np.ndarray:
    fe, m = speaker_model()
    embs = []
    for clip in clips16k:
        inp = fe([clip], sampling_rate=16000, return_tensors="pt", padding=True).to(DEV)
        with torch.inference_mode():
            e = m(**inp).embeddings
        e = torch.nn.functional.normalize(e, dim=-1)
        embs.append(e[0].cpu().numpy())
    return np.stack(embs) if embs else np.zeros((0, 512), np.float32)


# ---------- sound naming: three voters ----------
@lru_cache(None)
def ast():
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    name = "MIT/ast-finetuned-audioset-10-10-0.4593"
    m = ASTForAudioClassification.from_pretrained(name).to(DEV).eval()
    labels = [m.config.id2label[i] for i in range(len(m.config.id2label))]
    return ASTFeatureExtractor.from_pretrained(name), m, labels


def ast_probs(clips16k: list[np.ndarray]) -> np.ndarray:
    fe, m, _ = ast()
    out = []
    for i in range(0, len(clips16k), 16):
        batch = clips16k[i : i + 16]
        inp = fe(batch, sampling_rate=16000, return_tensors="pt").to(DEV)
        with torch.inference_mode():
            out.append(torch.sigmoid(m(**inp).logits).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 527))


@lru_cache(None)
def panns():
    from panns_inference import AudioTagging
    from panns_inference.config import labels

    ckpt = Path.home() / "panns_data" / "Cnn14_mAP=0.431.pth"
    return AudioTagging(checkpoint_path=str(ckpt), device=DEV), list(labels)


def panns_probs(clips32k: list[np.ndarray]) -> np.ndarray:
    at, _ = panns()
    out = []
    for c in clips32k:
        if c.size < 64000:  # CNN14 needs a few seconds; loop short sounds rather than pad with silence
            c = np.tile(c, int(np.ceil(64000 / max(1, c.size))))[:64000]
        clipwise, _ = at.inference(c[None, :].astype(np.float32))
        out.append(clipwise[0])
    return np.stack(out) if out else np.zeros((0, 527))


@lru_cache(None)
def clap():
    from transformers import ClapModel, ClapProcessor

    name = "laion/clap-htsat-unfused"
    return ClapProcessor.from_pretrained(name), ClapModel.from_pretrained(name).to(DEV).eval()


def clap_audio(clips48k: list[np.ndarray]) -> np.ndarray:
    proc, m = clap()
    out = []
    for i in range(0, len(clips48k), 16):
        batch = clips48k[i : i + 16]
        try:
            inp = proc(audio=batch, sampling_rate=48000, return_tensors="pt")
        except TypeError:
            inp = proc(audios=batch, sampling_rate=48000, return_tensors="pt")
        inp = {k: v.to(DEV) for k, v in inp.items()}
        with torch.inference_mode():
            e = _t(m.get_audio_features(**inp))
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


@lru_cache(None)
def clap_text_bank(prompts: tuple[str, ...]) -> np.ndarray:
    proc, m = clap()
    inp = proc(text=list(prompts), return_tensors="pt", padding=True)
    inp = {k: v.to(DEV) for k, v in inp.items()}
    with torch.inference_mode():
        e = _t(m.get_text_features(**inp))
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def unload_all() -> None:
    for f in (dnr, demucs6, whisper, speaker_model, ast, panns, clap, clap_text_bank):
        f.cache_clear()
    from .gpu import empty_cache

    empty_cache()


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
