"""Separation engines.

- Bandit v2 (Watcharasupat et al., code Apache-2.0, weights CC BY-SA 4.0): music / dialogue / effects, 48 kHz, per channel.
- DBS-TIGER (Apache-2.0): a second opinion on the same three stems, mono.
- BS-RoFormer via bs-roformer-infer (MIT): a vocal model for leaked voices and the MVSep 53-stem model for instruments.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .audio_io import DEV, SR, resample

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
BANDIT_REPO = ROOT / "third_party" / "bandit-v2"
BANDIT_SR = 48000
VOCALS = "roformer-model-bs-roformer-vocals-revive-v3e-by-unwa"
MEGA = "roformer-model-bs-roformer-mvsep-mega-53-stems"


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    if x.shape[-1] >= n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad)


# ---------------------------------------------------------------- Bandit v2
@lru_cache(None)
def bandit():
    sys.path.insert(0, str(BANDIT_REPO))
    from src.models.bandit.bandit import Bandit  # noqa: E402  (the upstream repo's own package)

    kw = yaml.safe_load((BANDIT_REPO / "configs" / "models" / "bandit-mus64.yaml").read_text())["kwargs"]
    model = Bandit(stems=["speech", "music", "sfx"], fs=BANDIT_SR, **kw)
    state = torch.load(MODELS / "bandit" / "checkpoint-multi.ckpt", map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    trimmed = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    missing, _ = model.load_state_dict(trimmed or state, strict=False)
    if missing:
        raise RuntimeError(f"Bandit v2 weights did not load: {len(missing)} tensors missing, e.g. {missing[:3]}")
    return model.to(DEV).eval()


def bandit_split(mix: np.ndarray, chunk_s: float = 8.0, batch: int = 8, shift: int = 0) -> dict[str, np.ndarray]:
    """(2, n) at 44.1 kHz -> {'dialogue','music','effects'} each (2, n) at 44.1 kHz. Hann overlap-add at 50 % hop.
    shift moves every chunk boundary by that many samples (for test-time augmentation)."""
    n = mix.shape[1]
    x = torch.from_numpy(resample(mix, BANDIT_SR)).float()
    ch, T = x.shape
    L = int(chunk_s * BANDIT_SR)
    H = L // 2
    if shift:
        x = F.pad(x, (shift, 0))
        T0, T = T, T + shift
    total = T + 2 * H
    steps = max(1, int(np.ceil((total - L) / H)) + 1)
    total = (steps - 1) * H + L
    xp = F.pad(x, (H, total - T - H))
    win = torch.hann_window(L, periodic=True)
    out = {s: torch.zeros(ch, total) for s in ("speech", "music", "sfx")}
    starts = list(range(0, total - L + 1, H))
    model = bandit()
    from .gpu import is_oom

    with torch.inference_mode():
        i = 0
        while i < len(starts):
            group = starts[i : i + batch]
            seg = torch.stack([xp[:, s : s + L] for s in group])  # (b, ch, L)
            b = seg.shape[0]
            try:
                res = model({"mixture": {"audio": seg.reshape(b * ch, 1, L).to(DEV)}})
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or batch == 1:
                    raise
                batch = max(1, batch // 2)
                torch.cuda.empty_cache()
                continue
            i += len(group)
            for stem in out:
                est = res["estimates"][stem]["audio"].float().reshape(b, ch, -1)[..., :L].cpu()
                for j, s in enumerate(group):
                    out[stem][:, s : s + L] += est[j] * win
    names = {"speech": "dialogue", "music": "music", "sfx": "effects"}
    a = H + shift
    return {names[k]: _fit(resample(v[:, a : H + T].numpy(), SR, BANDIT_SR).astype(np.float32), n) for k, v in out.items()}


def bandit_multi(mix: np.ndarray, shifts_s=(0.0, 1.0, 2.0, 3.0), flip: bool = True, chunk_s: float = 8.0,
                 batch: int = 8, amp: bool = False) -> dict[str, np.ndarray]:
    """Test-time augmentation in one batched run: every chunk of every shifted (and polarity-flipped) pass goes to the GPU
    together and is overlap-added on one shared canvas, so V variants cost about V x the model time and nothing else.
    Equals the mean of bandit_split over the same shifts (and of -bandit_split(-x) when flip)."""
    n = mix.shape[1]
    x = torch.from_numpy(resample(mix, BANDIT_SR)).float()
    ch, T = x.shape
    L = int(chunk_s * BANDIT_SR)
    H = L // 2
    shifts = [int(s * BANDIT_SR) for s in shifts_s]
    M = H + max(shifts)                                  # canvas index of sample 0
    total = M + T + L + H
    canvas = F.pad(x, (M, total - T - M))
    jobs = []                                            # (canvas start, sign)
    for sh in shifts:
        c = M - H - sh
        while c < M + T:
            for sign in ((1.0, -1.0) if flip else (1.0,)):
                jobs.append((c, sign))
            c += H
    win = torch.hann_window(L, periodic=True)
    out = {s: torch.zeros(ch, total) for s in ("speech", "music", "sfx")}
    model = bandit()
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (amp and DEV == "cuda") else torch.autocast("cpu", enabled=False)
    from .gpu import is_oom

    with torch.inference_mode(), ctx:
        i = 0
        while i < len(jobs):
            group = jobs[i : i + batch]
            seg = torch.stack([canvas[:, c : c + L] * sg for c, sg in group])
            b = seg.shape[0]
            try:
                res = model({"mixture": {"audio": seg.reshape(b * ch, 1, L).to(DEV)}})
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or batch == 1:
                    raise
                batch = max(1, batch // 2)
                torch.cuda.empty_cache()
                continue
            i += len(group)
            for stem in out:
                est = res["estimates"][stem]["audio"].float().reshape(b, ch, -1)[..., :L].cpu()
                for j, (c, sg) in enumerate(group):
                    out[stem][:, c : c + L] += sg * est[j] * win
    V = len(shifts) * (2 if flip else 1)
    names = {"speech": "dialogue", "music": "music", "sfx": "effects"}
    return {names[k]: _fit(resample((v[:, M : M + T] / V).numpy(), SR, BANDIT_SR).astype(np.float32), n) for k, v in out.items()}


def bandit_refine(est: dict[str, np.ndarray], **kw) -> dict[str, np.ndarray]:
    """Second look: split the dialogue estimate again (its music/effects bleed returns to the bed) and split the bed again
    (its leftover dialogue returns to dialogue). The three stems still sum to what went in."""
    rd = bandit_multi(est["dialogue"], **kw)
    rb = bandit_multi(est["music"] + est["effects"], **kw)
    return {k: rd[k] + rb[k] for k in est}


def bandit_tta(mix: np.ndarray) -> dict[str, np.ndarray]:
    """Average of two passes whose chunk seams fall in different places."""
    a = bandit_split(mix)
    b = bandit_split(mix, shift=int(2.0 * BANDIT_SR))
    return {k: 0.5 * (a[k] + b[k]) for k in a}


def add_residual(mix: np.ndarray, est: dict[str, np.ndarray], smooth_s: float = 0.02) -> dict[str, np.ndarray]:
    """Give back what the model lost or added, shared by how loud each stem is at that moment, so stems sum to the mix."""
    res = mix - sum(est.values())
    k = max(1, int(smooth_s * SR))
    ker = np.ones(k, np.float32) / k
    pw = {name: np.convolve((v ** 2).mean(0), ker, mode="same") + 1e-10 for name, v in est.items()}
    tot = sum(pw.values())
    return {name: (v + res * (pw[name] / tot)[None]).astype(np.float32) for name, v in est.items()}


# ---------------------------------------------------------------- DBS-TIGER (second opinion)
@lru_cache(None)
def dbs():
    from dbs.models import DBSTIGER

    return DBSTIGER.from_pretrained("JusperLee/DBS-TIGER-DnR").to(DEV).eval()


def dbs_split(mix: np.ndarray) -> dict[str, np.ndarray]:
    """Mono estimates broadcast to (2, n) so they can be blended with Bandit."""
    from dbs.engine import separate

    mono = torch.from_numpy(mix.mean(0)).view(1, 1, -1).to(DEV)
    with torch.inference_mode():
        music, sfx, speech = (r.detach().float().reshape(-1).cpu().numpy() for r in separate(
            dbs(), mono, {"mode": "chunked", "chunk_seconds": 6.0, "hop_seconds": 3.0}, sample_rate=SR)[0])
    n = mix.shape[1]
    two = lambda a: np.repeat(_fit(a, n)[None], 2, 0).astype(np.float32)  # noqa: E731
    return {"dialogue": two(speech), "music": two(music), "effects": two(sfx)}


# ---------------------------------------------------------------- Wiener re-projection
def wiener(mix: np.ndarray, est: dict[str, np.ndarray], n_fft: int = 4096, hop: int = 1024, block_s: int = 60) -> dict[str, np.ndarray]:
    """Re-cut the mix with soft masks built from the estimates' power, so the stems add back to the mix exactly."""
    keys = list(est)
    n = mix.shape[1]
    win = torch.hann_window(n_fft, device=DEV)
    stft = lambda t: torch.stft(t, n_fft, hop, window=win, return_complex=True)  # noqa: E731
    out = {k: np.zeros_like(mix) for k in keys}
    wsum = np.zeros(n, np.float32)
    blk, ov = SR * block_s, SR
    s = 0
    while s < n:
        a, b = max(0, s - ov), min(n, s + blk + ov)
        fade = np.ones(b - a, np.float32)
        if a > 0:
            fade[:ov] = np.linspace(0, 1, ov, dtype=np.float32)
        if b < n:
            fade[-ov:] = np.linspace(1, 0, ov, dtype=np.float32)
        with torch.no_grad():
            X = stft(torch.from_numpy(mix[:, a:b]).to(DEV))
            P = torch.stack([stft(torch.from_numpy(np.ascontiguousarray(est[k][:, a:b])).to(DEV)).abs() ** 2 for k in keys])
            M = P / (P.sum(0, keepdim=True) + 1e-10)
            for i, k in enumerate(keys):
                y = torch.istft(M[i] * X, n_fft, hop, window=win, length=b - a).cpu().numpy()
                out[k][:, a:b] += y * fade
        wsum[a:b] += fade
        s += blk
    wsum[wsum == 0] = 1
    return {k: (v / wsum).astype(np.float32) for k, v in out.items()}


def split_three(mix: np.ndarray, mode: str = "tta+residual", w: float = 0.75) -> dict[str, np.ndarray]:
    """mode: tta+residual (default) | best (4 shifts + polarity flip in one batched pass, then residual: +0.04 dB SI-SDR
    for ~3x the split time) | bandit |
    bandit+wiener | ensemble (Bandit w, DBS-TIGER 1-w, then Wiener)."""
    if mode == "best":
        return add_residual(mix, bandit_multi(mix))
    if mode == "tta+residual":
        return add_residual(mix, bandit_tta(mix))
    b = bandit_split(mix)
    if mode == "bandit":
        return b
    if mode == "bandit+wiener":
        return wiener(mix, b)
    d = dbs_split(mix)
    return wiener(mix, {k: w * b[k] + (1 - w) * d[k] for k in b})


# ---------------------------------------------------------------- BS-RoFormer (vocals, 53 instruments)
@lru_cache(None)
def roformer(slug: str):
    import bs_roformer as br
    from bs_roformer.inference import SafeLoaderWithTuple
    from bs_roformer.utils import get_model_from_config, load_checkpoint_state
    from ml_collections import ConfigDict

    ckpt, cfg_path = br.ensure_model_assets(slug, MODELS / "roformer")
    cfg = ConfigDict(yaml.load(open(cfg_path, encoding="utf-8"), Loader=SafeLoaderWithTuple))
    if "audio" not in cfg:  # some community configs (BS-RoFormer SW) keep chunking under inference: only
        inf = cfg.get("inference", {}) or {}
        cfg.audio = ConfigDict({"chunk_size": int(inf.get("chunk_size", 588800)), "sample_rate": 44100, "num_channels": 2,
                                "n_fft": int(cfg.model.get("stft_n_fft", 2048)), "hop_length": int(cfg.model.get("stft_hop_length", 512)),
                                "min_mean_abs": 0.0})
    meta = br.MODEL_REGISTRY.get(slug)
    try:
        model = get_model_from_config("bs_roformer", cfg, model_variation=getattr(meta, "variation", None))
    except TypeError:
        model = get_model_from_config("bs_roformer", cfg)
    model.load_state_dict(load_checkpoint_state(str(ckpt), map_location=torch.device("cpu")))
    return cfg, model.to(DEV).eval()


class _FullLength(torch.nn.Module):
    """Some roformers lose a few hundred samples to STFT framing; pad the output back so overlap-add lines up."""

    def __init__(self, m: torch.nn.Module):
        super().__init__()
        self.m = m

    def forward(self, part: torch.Tensor) -> torch.Tensor:
        y = self.m(part)
        d = part.shape[-1] - y.shape[-1]
        return torch.nn.functional.pad(y, (0, d)) if d > 0 else y[..., : part.shape[-1]]


_BASE: dict[str, int] = {}  # slug -> the model's own chunk size
_SHRINK: dict[str, int] = {}  # slug -> 1, 2, 4: how far the chunk had to shrink to fit under the GPU cap


def _chunk_attr(cfg):
    return (cfg.inference, "chunk_size") if hasattr(cfg.inference, "chunk_size") else (cfg.audio, "chunk_size")


def roformer_separate(slug: str, x: np.ndarray, piece_s: float = 60.0, fade_s: float = 2.0) -> dict[str, np.ndarray]:
    """Run _roformer_split; out of memory -> half the model chunk and shorter pieces, then a quarter."""
    from .gpu import is_oom

    while True:
        k = _SHRINK.get(slug, 1)
        cfg, _ = roformer(slug)
        obj, attr = _chunk_attr(cfg)
        base = _BASE.setdefault(slug, int(getattr(obj, attr, 588800)))
        try:
            setattr(obj, attr, int(base // k))
            return _roformer_split(slug, x, piece_s / k, fade_s)
        except Exception as e:  # noqa: BLE001
            if not is_oom(e) or k >= 4:
                raise
            _SHRINK[slug] = k * 2
            print(f"[dekupaj] {slug}: GPU cap reached, chunk 1/{k * 2}", flush=True)
        import gc  # outside the except: the traceback no longer pins the failed tensors

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _roformer_split(slug: str, x: np.ndarray, piece_s: float = 60.0, fade_s: float = 2.0) -> dict[str, np.ndarray]:
    """(2, n) at 44.1 kHz -> {instrument: (2, n)}; a single-target model also returns 'rest' = input minus target.
    Long input runs in pieces of piece_s seconds joined with fade_s crossfades, so a full song with 53 stems stays
    under the GPU cap."""
    n = x.shape[1]
    step, fade = int(piece_s * SR), int(fade_s * SR)
    if n > step + fade:
        out: dict[str, np.ndarray] = {}
        weight = np.zeros(n, np.float32)
        for s0 in range(0, n, step):
            a, b = max(0, s0 - fade), min(n, s0 + step + fade)
            part = _roformer_once(slug, x[:, a:b])
            w = np.ones(b - a, np.float32)
            if a > 0:
                w[: 2 * fade] = np.linspace(0, 1, 2 * fade, dtype=np.float32)
            if b < n:
                w[-2 * fade:] = np.minimum(w[-2 * fade:], np.linspace(1, 0, 2 * fade, dtype=np.float32))
            for k, v in part.items():
                out.setdefault(k, np.zeros((2, n), np.float32))[:, a:b] += v * w
            weight[a:b] += w
            if b >= n:
                break
        weight[weight < 1e-6] = 1.0
        return {k: v / weight for k, v in out.items()}
    return _roformer_once(slug, x)


def _roformer_once(slug: str, x: np.ndarray) -> dict[str, np.ndarray]:
    from bs_roformer.utils import demix_track

    cfg, model = roformer(slug)
    msr = int(getattr(cfg.audio, "sample_rate", SR))
    n = x.shape[1]
    y = resample(x, msr) if msr != SR else x
    with torch.inference_mode():
        res = demix_track(cfg, _FullLength(model), torch.from_numpy(np.ascontiguousarray(y)).float(), DEV)
    res = res[0] if isinstance(res, tuple) else res
    out = {}
    for k, v in res.items():
        v = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        v = v.astype(np.float32)
        out[k] = _fit(resample(v, SR, msr) if msr != SR else v, n)
    target = getattr(cfg.training, "target_instrument", None)
    if target and target in out:
        out["rest"] = x - out[target]
    return out


# The 53-stem model is a tree, not a partition: each parent stem also holds its children's sound.
STEM_TREE = {
    "vocal": ("lead-vocal", "back-vocal"),
    "keys": ("piano", "digital-piano", "organ", "synth", "harpsichord"),
    "drums": ("kick", "snare", "hh", "toms"),
    "guitar": ("acoustic-guitar", "electric-guitar"),
    "strings": ("bowed_strings", "violin", "viola", "cello", "double-bass", "harp"),
    "bowed_strings": ("violin", "viola", "cello", "double-bass"),
    "brass": ("trumpet", "trombone", "tuba", "french-horn"),
    "woodwind": ("flute", "clarinet", "oboe", "bassoon", "saxophone"),
    "wind": ("woodwind", "brass", "flute", "clarinet", "oboe", "bassoon", "saxophone", "harmonica"),
    "percussion": ("congas", "tambourine", "triangle", "timpani", "bells", "glockenspiel", "marimba", "wind-chimes"),
}


def _db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def flatten_stems(parts: dict[str, np.ndarray], floor_db: float = -60.0) -> dict[str, np.ndarray]:
    """Turn the tree into disjoint stems. A parent keeps only what its audible children do not explain, under the
    name 'other <parent>'; when the children explain it (residual 10 dB down or more) the parent is dropped.
    Deepest parents first, so 'bowed_strings' is settled before 'strings'."""
    out = dict(parts)
    for parent in sorted(STEM_TREE, key=lambda p: sum(1 for c in STEM_TREE[p] if c in STEM_TREE)):
        if parent not in out:
            continue
        kids = [k for c in STEM_TREE[parent] for k in (c, f"other {c}") if k in out and _db(out[k]) > floor_db]
        if not kids:
            continue
        pv = out.pop(parent)
        rest = pv - sum(out[c] for c in kids)
        if _db(rest) > _db(pv) - 10 and _db(rest) > floor_db:
            out[f"other {parent}"] = rest.astype(np.float32)
    return out


DRUMSEP = MODELS / "drumsep" / "modelo_final.th"   # inagoy/drumsep (MIT), HDemucs trained on drum stems
DRUMSEP_NAMES = {"bombo": "kick", "redoblante": "snare", "platillos": "cymbals", "toms": "toms"}


@lru_cache(None)
def drumsep_model():
    from demucs.states import load_model

    return load_model(str(DRUMSEP)).to(DEV).eval()


def drumsep(x: np.ndarray) -> dict[str, np.ndarray] | None:
    """(2, n) drum stem at 44.1 kHz -> {kick, snare, cymbals, toms}, Wiener-projected so they add back to the input."""
    if not DRUMSEP.exists():
        return None
    from demucs.apply import apply_model

    m = drumsep_model()
    with torch.inference_mode():
        y = apply_model(m, torch.from_numpy(np.ascontiguousarray(x)).float()[None], device=DEV, shifts=1, split=True,
                        overlap=0.25, progress=False)[0].cpu().numpy()
    est = {DRUMSEP_NAMES.get(name, name): _fit(y[i], x.shape[1]).astype(np.float32) for i, name in enumerate(m.sources)}
    return wiener(x, est)


DEREVERB = "roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050"


def dereverb(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(2, n) voice -> (dry, room); dry + room == x exactly."""
    out = roformer_separate(DEREVERB, x)
    dry = out.get("noreverb", next(v for k, v in out.items() if k != "rest"))
    return dry.astype(np.float32), (x - dry).astype(np.float32)


def release() -> None:
    for f in (bandit, dbs, roformer, drumsep_model):
        f.cache_clear()
    if DEV == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- dialogue noise (DeepFilterNet3 binary)
def _deep_filter_exe():
    import platform
    from pathlib import Path as _P

    b = _P(__file__).resolve().parents[1] / "tools" / "bin"
    name = {"Windows": "deep-filter.exe"}.get(platform.system(), "deep-filter")
    f = b / name
    return f if f.exists() else None


def denoise(x: np.ndarray, atten_db: float = 100.0) -> tuple[np.ndarray, np.ndarray | None]:
    """(2, n) at 44.1 kHz -> (voice, noise) with voice + noise == x; (x, None) when the tool is missing."""
    import subprocess
    import tempfile
    from pathlib import Path as _P

    import soundfile as sf

    exe = _deep_filter_exe()
    if exe is None:
        return x, None
    n = x.shape[1]
    with tempfile.TemporaryDirectory() as td:
        src, out = _P(td) / "dia.wav", _P(td) / "out"
        sf.write(src, resample(x, 48000).T, 48000, subtype="FLOAT")
        r = subprocess.run([str(exe), "-D", "-a", str(atten_db), "-o", str(out), str(src)], capture_output=True, text=True, timeout=1800)
        f = out / "dia.wav"
        if r.returncode != 0 or not f.exists():
            raise RuntimeError(f"deep-filter failed: {(r.stderr or r.stdout)[-300:]}")
        y, _ = sf.read(f, dtype="float32", always_2d=True)
    y = _fit(resample(y.T, SR, 48000), n).astype(np.float32)
    return y, (x - y).astype(np.float32)
