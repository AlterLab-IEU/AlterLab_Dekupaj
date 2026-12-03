"""Dialogue: who speaks when (pyannote segmentation 3.0 + NeMo TitaNet via sherpa-onnx), what they say
(Whisper, word timing), and crosstalk (TIGER-speech separates two voices talking at once)."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import models
from .audio_io import DEV, SR, crop, resample, rms_db, to_mono

ROOT = Path(__file__).resolve().parents[1]
DIAR = ROOT / "models" / "diar"


# ---------------------------------------------------------------- speech windows (for Whisper)
def speech_windows(mono: np.ndarray, max_len: float = 25.0) -> list[tuple[float, float]]:
    hop = SR // 50
    n = mono.size // hop
    if n < 5:
        return []
    db = 10 * np.log10(np.mean(mono[: n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1) + 1e-12)
    on = max(np.percentile(db, 20) + 10, db.max() - 40, -55)
    off = on - 6
    regs, act, s = [], False, 0
    for i, v in enumerate(db):
        if not act and v > on:
            act, s = True, i
        elif act and v < off:
            act = False
            regs.append([s, i])
    if act:
        regs.append([s, n])
    merged: list[list[int]] = []
    for a, b in regs:
        if merged and a - merged[-1][1] < 20:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    dur = mono.size / SR
    regions = [(max(0.0, a * 0.02 - 0.15), min(dur, b * 0.02 + 0.2)) for a, b in merged if (b - a) * 0.02 >= 0.25]
    windows: list[list[float]] = []
    for a, b in regions:
        while b - a > max_len:
            windows.append([a, a + max_len])
            a += max_len
        if windows and b - windows[-1][0] <= max_len and a - windows[-1][1] < 1.5:
            windows[-1][1] = b
        else:
            windows.append([a, b])
    return [(a, b) for a, b in windows]


# ---------------------------------------------------------------- words
def _collapse_loops(words: list[dict], keep: int = 3) -> list[dict]:
    """Drop the 4th+ repeat of a word or of a 2-4 word phrase in a row; shorten hyphen chains (do-do-do-do...)."""
    import re as _re

    def norm(t: str) -> str:
        return _re.sub(r"[^a-z0-9']+", "", t.lower())

    for w in words:
        parts = w["w"].split("-")
        if len(parts) > keep and len({norm(x) for x in parts if norm(x)}) <= 2:
            lead = w["w"][: len(w["w"]) - len(w["w"].lstrip())]
            w["w"] = lead + "-".join(x.strip() for x in parts[:keep] if x.strip())
    out: list[dict] = []
    for w in words:
        out.append(w)
        toks = [norm(x["w"]) for x in out]
        for n in (1, 2, 3, 4):
            if len(toks) >= n * (keep + 1):
                block = toks[-n:]
                if block[0] and all(toks[-n * (r + 1): len(toks) - n * r] == block for r in range(keep + 1)):
                    del out[-n:]
                    break
    return out


def transcribe_words(mono: np.ndarray, windows: list[tuple[float, float]], language: str | None = None) -> list[dict]:
    if not windows:
        return []
    a16 = resample(mono[None], 16000)[0]
    clips = [a16[int(a * 16000) : int(b * 16000)] for a, b in windows]
    gk = {"task": "transcribe"}
    if language:
        gk["language"] = language
    from .gpu import is_oom

    from . import engines

    bs, outs = 8, []
    while len(outs) < len(clips):  # one batch at a time: the stage counts them, and a cancelled job stops between two
        group = clips[len(outs) : len(outs) + bs]
        try:
            got = models.whisper()([{"raw": c, "sampling_rate": 16000} for c in group], return_timestamps="word", batch_size=bs, generate_kwargs=gk)
        except Exception as e:  # noqa: BLE001
            if not is_oom(e) or bs == 1:  # word timestamps need eager attention; under the VRAM cap a smaller batch may be needed
                raise
            bs //= 2
            from .gpu import empty_cache

            empty_cache()
            continue
        outs += got if isinstance(got, list) else [got]
        engines.tick(len(outs), len(clips))
    words = []
    for (w0, w1), out in zip(windows, outs):
        for c in out.get("chunks") or []:
            s, e = c["timestamp"]
            if s is None:
                continue
            e = s + 0.3 if e is None else e
            t = c["text"]
            if t.strip():
                words.append({"w": t, "t0": round(w0 + s, 3), "t1": round(min(w1, w0 + max(e, s + 0.05)), 3)})
    return _collapse_loops(words)


# ---------------------------------------------------------------- diarization
@lru_cache(None)
def diarizer(threshold: float = 0.6):
    import sherpa_onnx as so

    cfg = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(DIAR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx")),
            num_threads=4),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(DIAR / "nemo_en_titanet_large.onnx"), num_threads=4),
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=threshold),
        min_duration_on=0.2, min_duration_off=0.4)
    if not cfg.validate():
        raise RuntimeError("diarization models missing in models/diar")
    return so.OfflineSpeakerDiarization(cfg)


def diarize(mono: np.ndarray, threshold: float = 0.6) -> list[tuple[float, float, int]]:
    sd = diarizer(threshold)
    a16 = resample(mono[None], sd.sample_rate)[0].astype(np.float32)
    res = sd.process(a16).sort_by_start_time()
    return [(float(r.start), float(r.end), int(r.speaker)) for r in res]


@lru_cache(None)
def embedder():
    import sherpa_onnx as so

    return so.SpeakerEmbeddingExtractor(so.SpeakerEmbeddingExtractorConfig(model=str(DIAR / "nemo_en_titanet_large.onnx"), num_threads=4))


def voiceprint(clip16: np.ndarray) -> np.ndarray:
    ex = embedder()
    st = ex.create_stream()
    st.accept_waveform(16000, clip16.astype(np.float32))
    st.input_finished()
    e = np.array(ex.compute(st), np.float32)
    return e / (np.linalg.norm(e) + 1e-9)


# ---------------------------------------------------------------- lines
def build_lines(words: list[dict], segs: list[tuple[float, float, int]]) -> list[dict]:
    def spk_at(t0: float, t1: float) -> int:
        best, ov = -1, 0.0
        for a, b, s in segs:
            o = min(b, t1) - max(a, t0)
            if o > ov:
                best, ov = s, o
        if best >= 0:
            return best
        near = min(segs, key=lambda x: min(abs(x[0] - t1), abs(x[1] - t0)), default=None)
        return near[2] if near and min(abs(near[0] - t1), abs(near[1] - t0)) < 1.0 else -1

    lines: list[dict] = []
    cur = None
    for w in words:
        s = spk_at(w["t0"], w["t1"])
        new = cur is None or s != cur["speaker"] or w["t0"] - cur["t1"] > 0.8 or cur["t1"] - cur["t0"] > 12
        if not new and cur["text"].rstrip().endswith((".", "?", "!")) and len(cur["words"]) > 3:
            new = True
        if new:
            if cur:
                lines.append(cur)
            cur = {"t0": w["t0"], "t1": w["t1"], "speaker": s, "text": "", "words": []}
        cur["text"] += w["w"]
        cur["t1"] = w["t1"]
        cur["words"].append(w)
    if cur:
        lines.append(cur)
    for l in lines:
        l["text"] = l["text"].strip()
        if l["speaker"] < 0:
            nb = [x for x in lines if x["speaker"] >= 0]
            l["speaker"] = min(nb, key=lambda x: abs(x["t0"] - l["t0"]))["speaker"] if nb else 0
    return lines


def overlaps(segs: list[tuple[float, float, int]], min_len: float = 0.4) -> list[tuple[float, float, int, int]]:
    out = []
    for i, (a0, a1, sa) in enumerate(segs):
        for b0, b1, sb in segs[i + 1 :]:
            if sb == sa:
                continue
            lo, hi = max(a0, b0), min(a1, b1)
            if hi - lo >= min_len:
                out.append((lo, hi, sa, sb))
    return out


# ---------------------------------------------------------------- crosstalk
@lru_cache(None)
def tiger():
    sys.path.insert(0, str(ROOT / "third_party" / "TIGER"))
    import look2hear.models  # noqa: E402  (upstream TIGER code, Apache-2.0)

    return look2hear.models.TIGER.from_pretrained("JusperLee/TIGER-speech").to(DEV).eval()


def split_crosstalk(dia: np.ndarray, region: tuple[float, float], pa: np.ndarray, pb: np.ndarray, pad: float = 0.5):
    """Separate two voices talking at once. Returns ((a, b) seconds, voice_a, voice_b) as 44.1 kHz stereo crops."""
    t0, t1 = region
    a, b = max(0.0, t0 - pad), min(dia.shape[1] / SR, t1 + pad)
    seg = crop(dia, a, b)
    m16 = resample(seg.mean(0)[None], 16000)[0].astype(np.float32)
    with torch.inference_mode():
        est = tiger()(torch.from_numpy(m16)[None, None].to(DEV))[0].float().cpu().numpy()
    v = [voiceprint(e) for e in est]
    keep = (v[0] @ pa + v[1] @ pb) >= (v[0] @ pb + v[1] @ pa)
    ea, eb = (est[0], est[1]) if keep else (est[1], est[0])
    n = seg.shape[1]
    up = lambda e: np.pad(np.repeat(resample(e[None], SR, 16000)[0][None], 2, 0), ((0, 0), (0, max(0, n - int(e.size * SR / 16000) - 2))))[:, :n]  # noqa: E731
    xa, xb = up(ea), up(eb)
    tot = xa + xb
    g = np.sqrt((seg ** 2).mean() / ((tot ** 2).mean() + 1e-12))
    return (a, b), xa * g, xb * g


# ---------------------------------------------------------------- whole stage
def pitch(c16: np.ndarray) -> float:
    import librosa

    if c16.size < 4000:
        return float("nan")
    f0 = librosa.yin(c16, fmin=60, fmax=450, sr=16000, frame_length=1024)
    rms = librosa.feature.rms(y=c16, frame_length=1024, hop_length=256)[0]
    m = min(len(f0), len(rms))
    voiced = f0[:m][rms[:m] > np.percentile(rms[:m], 60)]
    return float(np.median(voiced)) if voiced.size else float("nan")


MERGE_SIM = 0.50        # same pitch class and this similar: one person
SHORT_S = 2.5           # less speech than this: the voiceprint is unreliable ...
SHORT_SIM = 0.30        # ... so join the nearest same-pitch voice at this lower bar


def _pitch_class(f0: float) -> str:
    return "?" if np.isnan(f0) else ("F" if f0 >= 165 else "M")


def merge_speakers(groups: list[dict], measure) -> list[dict]:
    """Agglomerative clean-up after diarization: clusterers over-split short, music-bled turns."""
    def speech(g):
        return sum(b - a for a, b in g["turns"])

    while len(groups) > 1:
        best = None
        for i, a in enumerate(groups):
            for j, b in enumerate(groups):
                if j <= i or a["print"] is None or b["print"] is None:
                    continue
                ca, cb = _pitch_class(a["f0"]), _pitch_class(b["f0"])
                if "?" not in (ca, cb) and ca != cb:
                    continue
                sim = float(a["print"] @ b["print"])
                bar = SHORT_SIM if min(speech(a), speech(b)) < SHORT_S else MERGE_SIM
                if sim >= bar and (best is None or sim - bar > best[0]):
                    best = (sim - bar, i, j)
        if best is None:
            break
        _, i, j = best
        keep, gone = (groups[i], groups[j]) if speech(groups[i]) >= speech(groups[j]) else (groups[j], groups[i])
        keep["raws"] += gone["raws"]
        keep["turns"] = keep["turns"] + gone["turns"]
        keep["f0"], keep["print"] = measure(sorted(keep["turns"]))
        groups = [g for g in groups if g is not gone]
    return sorted(groups, key=lambda g: min(a for a, _ in g["turns"]))


# ---------------------------------------------------------------- voice type (audeering, CC BY-NC-SA: internal R&D)
AGE_GENDER = "audeering/wav2vec2-large-robust-24-ft-age-gender"


@lru_cache(None)
def age_gender():
    import torch.nn as nn
    from transformers import Wav2Vec2Processor
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class Head(nn.Module):
        def __init__(self, config, n):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, n)

        def forward(self, x):
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class AgeGender(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.age = Head(config, 1)
            self.gender = Head(config, 3)
            self.init_weights()

        def forward(self, x):
            h = self.wav2vec2(x)[0].mean(1)
            return self.age(h), torch.softmax(self.gender(h), 1)

    proc = Wav2Vec2Processor.from_pretrained(AGE_GENDER)
    m = AgeGender.from_pretrained(AGE_GENDER).to(DEV).eval()
    return proc, m


def voice_type(clip16: np.ndarray) -> tuple[str, float, dict] | None:
    """-> ("CHILD" | "FEMALE" | "MALE", age in years, probabilities); None if there is too little speech."""
    if clip16.size < 16000:
        return None
    try:
        proc, m = age_gender()
    except Exception:  # noqa: BLE001
        return None
    y = proc(clip16[: 16000 * 20], sampling_rate=16000)["input_values"][0][None]
    with torch.inference_mode():
        age, g = m(torch.from_numpy(np.asarray(y, np.float32)).to(DEV))
    pr = g[0].float().cpu().numpy()
    probs = {"child": float(pr[0]), "female": float(pr[1]), "male": float(pr[2])}
    label = max(probs, key=probs.get).upper()
    return label, float(age[0, 0]) * 100, probs


# ---------------------------------------------------------------- word timing (CTC forced alignment, English)
ALIGN = "facebook/wav2vec2-base-960h"


@lru_cache(None)
def aligner():
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    proc = Wav2Vec2Processor.from_pretrained(ALIGN)
    return proc, Wav2Vec2ForCTC.from_pretrained(ALIGN).to(DEV).eval()


def align_words(a16: np.ndarray, words: list[dict], pad: float = 0.25, max_span: float = 30.0) -> tuple[list[dict], int]:
    """Re-time Whisper's words against the audio, one stretch of consecutive words (up to max_span s) at a time.
    Only words made of English letters are aligned; anything that fails keeps Whisper's timing."""
    import re

    import torchaudio.functional as AF

    if not words:
        return words, 0
    asc = sum(bool(re.fullmatch(r"[A-Za-z'’\-.,!?;:\"()]+", w["w"].strip() or "x")) for w in words) / len(words)
    if asc < 0.9:
        return words, 0
    proc, m = aligner()
    vocab = proc.tokenizer.get_vocab()
    blank = vocab.get("<pad>", 0)
    done = 0
    i = 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1]["t1"] - words[i]["t0"] < max_span and words[j + 1]["t0"] - words[j]["t1"] < 1.5:
            j += 1
        span = words[i: j + 1]
        t0 = max(0.0, span[0]["t0"] - pad)
        t1 = min(a16.size / 16000, span[-1]["t1"] + pad)
        toks, owner = [], []
        for k, w in enumerate(span):
            letters = re.sub(r"[^A-Z']", "", w["w"].upper().replace("’", "'"))
            for ch in letters:
                if ch in vocab:
                    toks.append(vocab[ch]); owner.append(k)
            if k < len(span) - 1 and "|" in vocab:
                toks.append(vocab["|"]); owner.append(-1)
        seg = a16[int(t0 * 16000): int(t1 * 16000)]
        if toks and seg.size > 1600:
            try:
                x = proc(seg, sampling_rate=16000, return_tensors="pt").input_values.to(DEV)
                with torch.inference_mode():
                    lp = torch.log_softmax(m(x).logits.float(), -1).cpu()
                if lp.shape[1] >= len(toks):
                    al, sc = AF.forced_align(lp, torch.tensor([toks], dtype=torch.int32), blank=blank)
                    ts = AF.merge_tokens(al[0], sc[0].exp(), blank=blank)
                    if len(ts) == len(toks):
                        fps = lp.shape[1] / (seg.size / 16000)
                        spans = {}
                        for t, k in zip(ts, owner):
                            if k >= 0:
                                a0, b0 = spans.get(k, (t.start, t.end))
                                spans[k] = (min(a0, t.start), max(b0, t.end))
                        for k, (a0, b0) in spans.items():
                            span[k]["t0"] = round(t0 + a0 / fps, 3)
                            span[k]["t1"] = round(t0 + b0 / fps, 3)
                            done += 1
            except Exception:  # noqa: BLE001
                pass
        i = j + 1
    return words, done


def analyse(dia: np.ndarray, log=print, language: str | None = None, threshold: float = 0.6) -> dict:
    mono = to_mono(dia)
    words = transcribe_words(mono, speech_windows(mono), language)
    words = [w for w in words if rms_db(crop(mono, w["t0"], w["t1"])) > -52]
    if language in (None, "en", "english"):
        try:
            words, n_al = align_words(resample(mono[None], 16000)[0], words)
            if n_al:
                log(f"{n_al} of {len(words)} words re-timed by forced alignment")
        except Exception as e:  # noqa: BLE001
            log(f"word alignment skipped: {e}")
    segs = diarize(mono, threshold)
    log(f"{len(words)} words, {len(segs)} speech turns, {len({s for _, _, s in segs})} voices")
    lines = build_lines(words, segs) if words else []
    order = list(dict.fromkeys([l["speaker"] for l in lines] + [s for _, _, s in segs]))
    a16 = resample(mono[None], 16000)[0]

    def measure(turns):
        clip = np.concatenate([a16[int(a * 16000) : int(b * 16000)] for a, b in turns])[: 16000 * 30]
        f0 = pitch(clip)
        vp = voiceprint(clip) if clip.size > 8000 else None
        return f0, (vp / (np.linalg.norm(vp) + 1e-9) if vp is not None else None)

    groups = []
    for raw in order:
        mine = [(a, b) for a, b, s in segs if s == raw] or [(l["t0"], l["t1"]) for l in lines if l["speaker"] == raw]
        f0, vp = measure(mine)
        groups.append({"raws": [int(raw)], "turns": mine, "f0": f0, "print": vp})
    before = len(groups)
    groups = merge_speakers(groups, measure)
    if len(groups) < before:
        log(f"{before} voice clusters merged into {len(groups)} voices")

    speakers, by_raw = [], {}
    counters = {"MALE": 0, "FEMALE": 0, "CHILD": 0}
    for g in groups:
        f0 = g["f0"]
        clip = np.concatenate([a16[int(a * 16000): int(b * 16000)] for a, b in sorted(g["turns"])] or [np.zeros(1, np.float32)])
        vt = voice_type(clip)
        sex = vt[0] if vt else ("FEMALE" if (not np.isnan(f0) and f0 >= 165) else "MALE")
        counters[sex] += 1
        sid = f"spk{len(speakers) + 1}"
        speakers.append({"id": sid, "raw": g["raws"][0], "raws": g["raws"], "name": f"{sex} VOICE {counters[sex]}",
                         "voice": {"type": sex, "age": round(vt[1]), "p": {k: round(v, 3) for k, v in vt[2].items()}} if vt else None,
                         "f0": None if np.isnan(f0) else round(float(f0), 1),
                         "turns": sorted((round(a, 3), round(b, 3)) for a, b in g["turns"]),
                         "print": g["print"].tolist() if g["print"] is not None else None})
        for r in g["raws"]:
            by_raw[r] = sid
    for i, l in enumerate(lines):
        l["speaker"] = by_raw.get(l["speaker"], speakers[0]["id"] if speakers else "spk1")
        l["id"] = f"l{i + 1:04d}"
        l["t0"], l["t1"] = round(l["t0"], 3), round(l["t1"], 3)
    ov = [{"t0": round(a, 3), "t1": round(b, 3), "a": by_raw.get(sa), "b": by_raw.get(sb)} for a, b, sa, sb in overlaps(segs)
          if by_raw.get(sa) != by_raw.get(sb)]
    return {"words": words, "lines": lines, "speakers": speakers, "overlaps": ov}
