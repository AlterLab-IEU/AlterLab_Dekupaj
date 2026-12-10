"""Separation engines.

- Bandit v2 (Watcharasupat et al., code Apache-2.0, weights CC BY-SA 4.0): music / dialogue / effects, 48 kHz, per channel.
- DBS-TIGER (Apache-2.0): a second opinion on the same three stems, mono.
- BS-RoFormer via bs-roformer-infer (MIT): anvuew's vocal, lead / backing and de-reverb models (weights GPL-3.0).
- Gaborformer 6-stem (Sevag Hanssian; code MIT, weights for non-commercial use): drums, bass, guitar, piano, other.
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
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
VOCALS = "roformer-model-bs-roformer-vocals-ft1-by-anvuew"
KARAOKE = "roformer-model-bs-roformer-karaoke-by-anvuew"
GABOR_REPO = ROOT / "third_party" / "gaborformer"  # its code, at the commit in tools/fetch_models.py REPOS
FAMILIES = "gaborformer-6s"  # weights: tools/pins.py GABORFORMER, one file at one commit and checksum
FAMILIES_FILE = MODELS / "gaborformer" / "gaborformer-6s-fp16.safetensors"
FAMILY_STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")  # the order the model returns them in

# Called once per model chunk as TICK(done, total) while a long pass runs (the film split, a RoFormer, transcription).
# The pipeline sets it to move the stage label and to stop a cancelled job inside the pass (it raises), not only
# between stages.
TICK = None


def tick(done: int, total: int) -> None:
    """One more chunk of a long pass is done."""
    if TICK is not None:
        TICK(done, total)


@contextlib.contextmanager
def _passes(n: int):
    """n passes of one stage in a row: TICK counts chunks across all of them instead of starting again for each."""
    global TICK
    outer, k = TICK, [0]

    def count(done: int, total: int) -> None:
        if outer is not None:
            outer(k[0] * total + done, n * total)
        if done >= total:
            k[0] += 1

    TICK = count
    try:
        yield
    finally:
        TICK = outer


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
                from .gpu import empty_cache

                empty_cache()
                continue
            i += len(group)
            for stem in out:
                est = res["estimates"][stem]["audio"].float().reshape(b, ch, -1)[..., :L].cpu()
                for j, s in enumerate(group):
                    out[stem][:, s : s + L] += est[j] * win
            tick(i, len(starts))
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
                from .gpu import empty_cache

                empty_cache()
                continue
            i += len(group)
            for stem in out:
                est = res["estimates"][stem]["audio"].float().reshape(b, ch, -1)[..., :L].cpu()
                for j, (c, sg) in enumerate(group):
                    out[stem][:, c : c + L] += sg * est[j] * win
            tick(i, len(jobs))
    V = len(shifts) * (2 if flip else 1)
    names = {"speech": "dialogue", "music": "music", "sfx": "effects"}
    return {names[k]: _fit(resample((v[:, M : M + T] / V).numpy(), SR, BANDIT_SR).astype(np.float32), n) for k, v in out.items()}


def bandit_refine(est: dict[str, np.ndarray], **kw) -> dict[str, np.ndarray]:
    """Second look: split the dialogue estimate again (its music/effects bleed returns to the bed) and split the bed again
    (its leftover dialogue returns to dialogue). The three stems still sum to what went in."""
    with _passes(2):
        rd = bandit_multi(est["dialogue"], **kw)
        rb = bandit_multi(est["music"] + est["effects"], **kw)
    return {k: rd[k] + rb[k] for k in est}


def bandit_tta(mix: np.ndarray) -> dict[str, np.ndarray]:
    """Average of two passes whose chunk seams fall in different places."""
    with _passes(2):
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


# ---------------------------------------------------------------- BS-RoFormer (vocals, lead / backing, de-reverb)
@lru_cache(None)
def roformer(slug: str):
    cfg, model = _load_roformer(slug)
    return cfg, model.to(DEV).eval()


def _load_roformer(slug: str):
    """Config and model, on the processor."""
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
    return cfg, model.eval()


def _mlx_wanted() -> bool:
    """Run the BS-RoFormers with MLX: on the Apple GPU, when mlx is installed (setup adds it on macOS 15+).
    DEKUPAJ_BACKEND=torch / mlx forces either. Measured on an M3 Max against torch 2.15 fp16 with the 3.3 models: vocals
    1.40x, families 1.71x, 53 stems 1.32x, lead/backing 1.87x, de-reverb 1.88x; float32 runs of both agree at 54-92 dB.
    The families model (Gaborformer since 3.5) is not a bs-roformer-infer model and runs on torch."""
    want = os.environ.get("DEKUPAJ_BACKEND", "").strip().lower()
    if want == "torch" or (want != "mlx" and DEV != "mps"):
        return False
    try:
        from . import mlx_roformer

        return mlx_roformer.available()
    except Exception:  # noqa: BLE001 - mlx not installed: torch it is
        return False


@lru_cache(None)
def _mlx(slug: str):
    """(cfg, MLX network) for a slug, or (cfg, None) when the checkpoint is a variant the MLX port does not cover.
    The torch weights are read once on the processor and dropped after conversion."""
    from . import mlx_roformer

    cfg, model = _load_roformer(slug)
    net = mlx_roformer.MLXRoformer(model, group=GROUP) if mlx_roformer.supports(model) else None
    del model
    return cfg, net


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
GROUP = 8  # stems per mask / ISTFT group in many-stem models (more than GROUP mask estimators)


def _chunk_attr(cfg):
    return (cfg.inference, "chunk_size") if hasattr(cfg.inference, "chunk_size") else (cfg.audio, "chunk_size")


class _Stop(Exception):
    def __init__(self, x: torch.Tensor):
        super().__init__("backbone done")
        self.x = x


_GRAB = threading.local()


def _grab_input(_module, args):
    if getattr(_GRAB, "on", False):
        raise _Stop(args[0])


class _GroupedTail(torch.nn.Module):
    """BSRoformer.forward for inference, with the mask tail run GROUP stems at a time.

    The stock tail stacks every stem's mask, multiplies the complex STFT and inverts stems x channels in one go; for
    the 53-stem model that peak is larger than the whole backbone and does not fit a Mac's GPU share at the model's
    own chunk. Here the backbone runs once (a pre-hook on the first mask estimator stops the stock forward and hands
    back its input), then mask, complex multiply and ISTFT run per group with the same operations as the stock tail,
    so every stem comes out the same; only the peak memory drops."""

    def __init__(self, m: torch.nn.Module, group: int = GROUP):
        super().__init__()
        self.m, self.g = m, group
        m.mask_estimators[0].register_forward_pre_hook(_grab_input)

    def forward(self, raw_audio: torch.Tensor) -> torch.Tensor:
        from bs_roformer.bs_roformer import pack_one, unpack_one
        from einops import rearrange

        m = self.m
        _GRAB.on = True
        try:
            m(raw_audio)
            raise RuntimeError("grouped tail: the mask-estimator hook did not fire")
        except _Stop as stop:
            x = stop.x
        finally:
            _GRAB.on = False
        dev = raw_audio.device
        ra = raw_audio if raw_audio.ndim == 3 else rearrange(raw_audio, "b t -> b 1 t")
        ra, ps = pack_one(ra, "* t")
        win = m.stft_window_fn(device=dev)
        st = torch.view_as_real(torch.stft(ra, **m.stft_kwargs, window=win, return_complex=True))
        st = unpack_one(st, ps, "* f t c")[:, :, m.freq_slice]
        st = torch.view_as_complex(rearrange(st, "b s f t c -> b (f s) t c").contiguous())[:, None]
        outs = []
        for a in range(0, len(m.mask_estimators), self.g):
            grp = m.mask_estimators[a:a + self.g]
            mk = torch.stack([fn(x) for fn in grp], dim=1)
            mk = torch.view_as_complex(rearrange(mk, "b n t (f c) -> b n f t c", c=2).contiguous())
            s = rearrange(st * mk, "b n (f s) t -> (b n s) f t", s=m.audio_channels)
            s = F.pad(s, (0, 0, *m.freq_pad))
            if getattr(m, "zero_dc", False):
                s = s.index_fill(1, torch.tensor(0, device=dev), 0.0)
            r = torch.istft(s, **m.stft_kwargs, window=win, return_complex=False)
            outs.append(rearrange(r, "(b n s) t -> b n s t", s=m.audio_channels, n=len(grp)))
            del mk, s, r
        return torch.cat(outs, dim=1)


@lru_cache(None)
def _net(slug: str) -> torch.nn.Module:
    """The model as the chunk loop calls it: full-length output, and the grouped tail for many-stem models."""
    _, model = roformer(slug)
    ests = getattr(model, "mask_estimators", None)
    if ests is not None and len(ests) > GROUP and all(hasattr(model, a) for a in ("freq_slice", "freq_pad", "stft_kwargs", "stft_window_fn")):
        return _FullLength(_GroupedTail(model))
    return _FullLength(model)


def _precision():
    """NVIDIA: autocast, as bs-roformer-infer always did there. Apple GPU: float16 autocast too (DEKUPAJ_FP32=1 turns it
    off); measured on an M3 Max it is 15-20 % faster, needs less memory, and the difference sits 45-52 dB under the mix."""
    if DEV == "cuda":
        return torch.autocast(device_type="cuda")
    if DEV == "mps" and os.environ.get("DEKUPAJ_FP32") != "1":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    return contextlib.nullcontext()


def _demix(cfg, net: torch.nn.Module, mix: np.ndarray) -> np.ndarray:
    """bs_roformer.utils.demix_track over the whole input in one pass: same chunk, overlap, fade window, reflect border
    and chunk padding, so the result matches demix_track run on the whole track. The sum builds up in host memory (a
    53-stem song never sits on the GPU, so the track no longer has to be cut into pieces, each padded again), the
    weight is one row instead of a copy per stem and channel, each chunk reports to TICK, and nothing is printed.
    (2, n) -> (stems, 2, n)"""
    obj, attr = _chunk_attr(cfg)
    C = int(getattr(obj, attr))
    N = int(cfg.inference.num_overlap)
    step, fade = C // N, C // 10
    border = C - step
    t = torch.from_numpy(np.ascontiguousarray(mix, dtype=np.float32))
    pad = border if t.shape[1] > 2 * border and border > 0 else 0
    if pad:
        t = F.pad(t, (pad, pad), mode="reflect")
    T = t.shape[1]
    win = torch.ones(C)
    win[-fade:] *= torch.linspace(1, 0, fade)
    win[:fade] *= torch.linspace(0, 1, fade)
    win = win.to(DEV)
    starts = list(range(0, T, step))
    acc = None
    wsum = np.zeros(T, np.float32)
    dev_t = t.to(DEV)
    with torch.inference_mode(), _precision():
        for k, i in enumerate(starts):
            part = dev_t[:, i:i + C]
            L = part.shape[-1]
            if L < C:
                if L > C // 2 + 1:
                    part = F.pad(part, (0, C - L), mode="reflect")
                else:
                    part = F.pad(part, (0, C - L, 0, 0), mode="constant", value=0)
            y = net(part.unsqueeze(0))[0]
            w = win.clone()
            if i == 0:
                w[:fade] = 1
            elif i + C >= T:
                w[-fade:] = 1
            y = (y[..., :L].float() * w[:L]).cpu().numpy()
            if y.ndim == 2:
                y = y[None]
            if acc is None:
                acc = np.zeros(y.shape[:-1] + (T,), np.float32)
            acc[..., i:i + L] += y
            wsum[i:i + L] += w[:L].cpu().numpy()
            if TICK is not None:
                TICK(k + 1, len(starts))
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(acc, wsum, out=acc)
    np.nan_to_num(acc, copy=False, nan=0.0)
    return acc[..., pad:-pad] if pad else acc


def _pieces() -> bool:
    """Cut long input into 60 s pieces (3.3.2 behaviour) or run the whole track in one pass.

    One pass is how the reference demix_track runs and spends no extra chunks on piece borders. It is the default on
    the Apple GPU and the processor. On NVIDIA the pieces stay for now: the model's output depends on where its 11-20 s
    windows fall, so after the first minute a stem can differ from 3.3.2 (by up to 12 dB in places on a vocoder vocal),
    and the published 5090 benchmarks were measured with pieces. DEKUPAJ_PIECES=1 / 0 forces either."""
    env = os.environ.get("DEKUPAJ_PIECES", "").strip()
    return env == "1" if env in ("0", "1") else DEV == "cuda"


def roformer_separate(slug: str, x: np.ndarray, piece_s: float = 60.0, fade_s: float = 2.0) -> dict[str, np.ndarray]:
    """(2, n) at 44.1 kHz -> {instrument: (2, n)}; a single-target model also returns 'rest' = input minus target.
    Out of GPU memory -> half the model chunk (and half the piece), then a quarter."""
    from .gpu import is_oom

    use_mlx = _mlx_wanted() and _mlx(slug)[1] is not None
    while True:
        k = _SHRINK.get(slug, 1)
        cfg = _mlx(slug)[0] if use_mlx else roformer(slug)[0]
        obj, attr = _chunk_attr(cfg)
        base = _BASE.setdefault(slug, int(getattr(obj, attr, 588800)))
        try:
            setattr(obj, attr, int(base // k))
            if use_mlx:
                return _roformer_once_mlx(slug, x)
            return _roformer_split(slug, x, piece_s / k, fade_s) if _pieces() else _roformer_once(slug, x)
        except Exception as e:  # noqa: BLE001
            if not is_oom(e) or k >= 4:
                raise
            _SHRINK[slug] = k * 2
            print(f"[dekupaj] {slug}: GPU cap reached, chunk 1/{k * 2}", flush=True)
        import gc  # outside the except: the traceback no longer pins the failed tensors

        gc.collect()
        from .gpu import empty_cache

        empty_cache()


def _n_chunks(cfg, n: int) -> int:
    """How many model chunks _demix runs on n samples (same padding rule)."""
    obj, attr = _chunk_attr(cfg)
    C = int(getattr(obj, attr))
    step = C // int(cfg.inference.num_overlap)
    border = C - step
    T = n + (2 * border if n > 2 * border and border > 0 else 0)
    return -(-T // step)


def _roformer_split(slug: str, x: np.ndarray, piece_s: float = 60.0, fade_s: float = 2.0) -> dict[str, np.ndarray]:
    """3.3.2's pieces: piece_s seconds joined with fade_s crossfades, each piece run on its own. TICK counts chunks
    across all pieces."""
    global TICK
    n = x.shape[1]
    step, fade = int(piece_s * SR), int(fade_s * SR)
    if n <= step + fade:
        return _roformer_once(slug, x)
    spans = []
    for s0 in range(0, n, step):
        a, b = max(0, s0 - fade), min(n, s0 + step + fade)
        spans.append((a, b))
        if b >= n:
            break
    cfg, _ = roformer(slug)
    sizes = [_n_chunks(cfg, b - a) for a, b in spans]
    outer, done = TICK, [0]

    def tick(i: int, _total: int) -> None:
        if outer is not None:
            outer(done[0] + i, sum(sizes))

    out: dict[str, np.ndarray] = {}
    weight = np.zeros(n, np.float32)
    TICK = tick
    try:
        for (a, b), m in zip(spans, sizes):
            part = _roformer_once(slug, x[:, a:b])
            done[0] += m
            w = np.ones(b - a, np.float32)
            if a > 0:
                w[: 2 * fade] = np.linspace(0, 1, 2 * fade, dtype=np.float32)
            if b < n:
                w[-2 * fade:] = np.minimum(w[-2 * fade:], np.linspace(1, 0, 2 * fade, dtype=np.float32))
            for key, v in part.items():
                out.setdefault(key, np.zeros((2, n), np.float32))[:, a:b] += v * w
            weight[a:b] += w
    finally:
        TICK = outer
    weight[weight < 1e-6] = 1.0
    return {key: v / weight for key, v in out.items()}


def _roformer_once_mlx(slug: str, x: np.ndarray) -> dict[str, np.ndarray]:
    """_roformer_once with the network on MLX (same chunk loop, see mlx_roformer.demix)."""
    from . import mlx_roformer

    cfg, net = _mlx(slug)
    msr = int(getattr(cfg.audio, "sample_rate", SR))
    n = x.shape[1]
    y = resample(x, msr) if msr != SR else x
    obj, attr = _chunk_attr(cfg)
    est = mlx_roformer.demix(cfg, net, y, int(getattr(obj, attr)), int(cfg.inference.num_overlap), tick=TICK)
    target = getattr(cfg.training, "target_instrument", None)
    names = [target] if target else list(cfg.training.instruments)
    out = {}
    for k, v in zip(names, est):
        out[k] = _fit(resample(v, SR, msr) if msr != SR else v, n)
    if target and target in out:
        out["rest"] = x - out[target]
    return out


def _roformer_once(slug: str, x: np.ndarray) -> dict[str, np.ndarray]:
    cfg, _ = roformer(slug)
    msr = int(getattr(cfg.audio, "sample_rate", SR))
    n = x.shape[1]
    y = resample(x, msr) if msr != SR else x
    est = _demix(cfg, _net(slug), y)
    target = getattr(cfg.training, "target_instrument", None)
    names = [target] if target else list(cfg.training.instruments)
    out = {}
    for k, v in zip(names, est):
        out[k] = _fit(resample(v, SR, msr) if msr != SR else v, n)
    if target and target in out:
        out["rest"] = x - out[target]
    return out


# ---------------------------------------------------------------- drums, bass, guitar, piano, other (Gaborformer 6-stem)
@lru_cache(None)
def families_model(batch: int = 4):
    """Gaborformer's own loader (an invertible NSGT front end and a band-split RoPE transformer; 8 s chunks joined with
    triangular windows at 50 % overlap). On NVIDIA it runs in bf16 autocast; on the Apple GPU and the processor in fp32.
    Measured on the 5090: 5.8 GB at its peak with batch 4."""
    if str(GABOR_REPO) not in sys.path:
        sys.path.insert(0, str(GABOR_REPO))
    from gaborformer.separate import load_separator

    run, names, _ = load_separator(str(FAMILIES_FILE), DEV, batch_size=batch)
    if tuple(names) != FAMILY_STEMS:
        raise RuntimeError(f"Gaborformer returns {names}, expected {FAMILY_STEMS}")
    return run


def _families_once(x: np.ndarray) -> np.ndarray:
    """One piece: batch 4, then 1 if the GPU cap is hit. (6, 2, n)"""
    from .gpu import empty_cache, is_oom

    for batch in (4, 1):
        try:
            with torch.inference_mode():
                return families_model(batch)(torch.from_numpy(np.ascontiguousarray(x)).float().to(DEV)).float().cpu().numpy()
        except Exception as e:  # noqa: BLE001
            if not is_oom(e) or batch == 1:
                raise
            families_model.cache_clear()
            empty_cache()


def families(x: np.ndarray, piece_s: float = 60.0, fade_s: float = 2.0) -> dict[str, np.ndarray]:
    """(2, n) at 44.1 kHz -> {vocals, drums, bass, guitar, piano, other}, the model's own waveforms (they need not add up
    to x: the caller puts the leftover in OTHER). Long input runs in piece_s pieces joined with fade_s crossfades, so a
    feature's music bed never sits on the GPU at once; TICK counts pieces."""
    n = x.shape[1]
    step, fade = int(piece_s * SR), int(fade_s * SR)
    spans = []
    for s0 in range(0, n, step):
        a, b = max(0, s0 - fade), min(n, s0 + step + fade)
        spans.append((a, b))
        if b >= n:
            break
    out = {k: np.zeros((2, n), np.float32) for k in FAMILY_STEMS}
    weight = np.zeros(n, np.float32)
    for i, (a, b) in enumerate(spans):
        y = _families_once(x[:, a:b])
        w = np.ones(b - a, np.float32)
        if a > 0:
            w[: 2 * fade] = np.linspace(0, 1, 2 * fade, dtype=np.float32)
        if b < n:
            w[-2 * fade:] = np.minimum(w[-2 * fade:], np.linspace(1, 0, 2 * fade, dtype=np.float32))
        for k, v in zip(FAMILY_STEMS, y):
            out[k][:, a:b] += v * w
        weight[a:b] += w
        tick(i + 1, len(spans))
    weight[weight < 1e-6] = 1.0
    return {k: v / weight for k, v in out.items()}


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

    import random

    m = drumsep_model()
    # shifts=1 makes Demucs pick a random time offset, so the same file gave different drum rows on every run (kick,
    # toms, other drums 2-7 dB apart on a 7 min song). A fixed seed for this call only keeps the shift and makes a
    # split repeatable; the rest of the program's random state is put back afterwards.
    state = random.getstate()
    random.seed(1234)
    try:
        with torch.inference_mode():
            y = apply_model(m, torch.from_numpy(np.ascontiguousarray(x)).float()[None], device=DEV, shifts=1, split=True,
                            overlap=0.25, progress=False)[0].cpu().numpy()
    finally:
        random.setstate(state)
    est = {DRUMSEP_NAMES.get(name, name): _fit(y[i], x.shape[1]).astype(np.float32) for i, name in enumerate(m.sources)}
    return wiener(x, est)


DEREVERB = "roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050"


def dereverb(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(2, n) voice -> (dry, room); dry + room == x exactly."""
    out = roformer_separate(DEREVERB, x)
    dry = out.get("noreverb", next(v for k, v in out.items() if k != "rest"))
    return dry.astype(np.float32), (x - dry).astype(np.float32)


def release() -> None:
    for f in (bandit, dbs, roformer, drumsep_model, families_model):
        f.cache_clear()
    from .gpu import empty_cache

    empty_cache()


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
