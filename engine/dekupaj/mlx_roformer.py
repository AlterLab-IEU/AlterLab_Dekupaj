"""BS-RoFormer on Apple's MLX: the same network as bs_roformer.BSRoformer (standard trunk, MLP mask heads), run by MLX
on the Apple GPU instead of PyTorch on Metal. On an M3 Max the transformer runs about 1.4x faster than torch 2.15.

The weights come from the PyTorch model that engines.roformer would load (no new files, nothing to download). What is
the same as the torch path: STFT (centred, reflect padding, periodic Hann), the stereo channels folded into frequency,
band split, 12 x (time transformer, frequency transformer) with interleaved rotary embeddings and gated attention,
final norm, per-stem MLP + GLU masks, complex mask, inverse STFT; and the chunk loop of engines._demix (chunk, overlap,
fade window, reflect border, chunk padding). What is done differently, for speed only: bands of equal width run as one
batched matmul (7 groups instead of 62 small layers), several stems run together, and the overlap-add of the inverse
STFT is a sum of shifted blocks. The forward FFT runs on MLX's CPU stream, which is exact for silent frames (see stft).

Only the 'standard' trunk with 'mlp' mask heads is ported (all five models DEKUPAJ ships); anything else stays on torch.
"""
from __future__ import annotations

import math
import os

import numpy as np

import mlx.core as mx

# fp16 matmuls and residual stream (as torch autocast on MPS); "mixed" keeps the residual stream in float32, "fp32"
# runs everything in float32. Against a torch float32 reference on 30 s clips (M3 Max): vocals fp16 38.6 dB / mixed
# 39.8 / torch fp16 43.0; SW 60.7 / 61.3 / 59.3; lead/backing 52.6 / 51.9 / 46.7. Mixed costs 2-9% time for at most
# a dB, so fp16 is the default.
PRECISION = os.environ.get("DEKUPAJ_MLX_PRECISION") or ("fp32" if os.environ.get("DEKUPAJ_FP32") == "1" else "fp16")


def available() -> bool:
    try:
        return mx.metal.is_available() if hasattr(mx, "metal") else mx.default_device() == mx.gpu
    except Exception:  # noqa: BLE001
        return False


def supports(model) -> bool:
    return (type(model).__name__ == "BSRoformer" and getattr(model, "backbone_variant", "standard") == "standard"
            and getattr(model, "mask_estimator_variant", "mlp") == "mlp" and not getattr(model, "zero_dc", False))


def _a(t, dtype):
    return mx.array(t.detach().float().cpu().numpy()).astype(dtype)


def _rms(x, gamma):
    """bs_roformer.RMSNorm exactly: F.normalize(x, dim=-1) * sqrt(d) * gamma, i.e. x / max(|x|, 1e-12) * sqrt(d) * gamma
    (an eps added to the mean square instead would shrink near-silent bands). Sum of squares in float32."""
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.maximum(mx.sum(xf * xf, axis=-1, keepdims=True), 1e-24)) * math.sqrt(x.shape[-1])
    return (xf * inv).astype(x.dtype) * gamma


class _Block:
    """bs_roformer.Transformer with depth 1 and no output norm: x + attn(x), then + ff(x). x keeps its own dtype (the
    residual stream); the matmuls run in dt."""

    def __init__(self, tr, dt):
        self.dt = dt
        attn, ff = tr.layers[0]
        self.heads = attn.heads
        self.dh = attn.to_qkv.weight.shape[0] // 3 // attn.heads
        self.g_attn = _a(attn.norm.gamma, dt)
        self.w_qkv = _a(attn.to_qkv.weight.T, dt)
        self.w_gate, self.b_gate = _a(attn.to_gates.weight.T, dt), _a(attn.to_gates.bias, dt)
        self.w_out = _a(attn.to_out[0].weight.T, dt)
        net = ff.net
        self.g_ff = _a(net[0].gamma, dt)
        self.w1, self.b1 = _a(net[1].weight.T, dt), _a(net[1].bias, dt)
        self.w2, self.b2 = _a(net[4].weight.T, dt), _a(net[4].bias, dt)
        self.scale = self.dh ** -0.5
        # The rotary frequencies are a parameter saved in each checkpoint (not 10000 ** (-2i/d): e.g. 0.9966, 0.7587,
        # ... in the vocal model), so they come from the model. MLX takes them as periods (1 / frequency).
        rot = attn.rotary_embed
        assert getattr(rot, "freqs_for", "lang") == "lang" and not getattr(rot, "use_xpos", False)
        assert getattr(rot, "interpolate_factor", 1.0) == 1.0
        self.periods = mx.array(1.0 / rot.freqs.detach().float().cpu().numpy())

    def __call__(self, x):
        n, t, _ = x.shape
        h = _rms(x, self.g_attn).astype(self.dt)
        qkv = (h @ self.w_qkv).reshape(n, t, 3, self.heads, self.dh).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = mx.fast.rope(q, self.dh, traditional=True, base=None, scale=1.0, offset=0, freqs=self.periods)
        k = mx.fast.rope(k, self.dh, traditional=True, base=None, scale=1.0, offset=0, freqs=self.periods)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        gates = mx.sigmoid(h @ self.w_gate + self.b_gate).transpose(0, 2, 1)[..., None]
        o = (o * gates).transpose(0, 2, 1, 3).reshape(n, t, self.heads * self.dh)
        x = x + (o @ self.w_out).astype(x.dtype)
        h = _rms(x, self.g_ff).astype(self.dt)
        h = (h @ self.w1 + self.b1)
        h = 0.5 * h * (1 + mx.erf(h * (1 / math.sqrt(2))))          # nn.GELU() (exact)
        return x + (h @ self.w2 + self.b2).astype(x.dtype)


def _runs(dims):
    """Contiguous runs of equal band width: [(first band, count, width), ...]."""
    out, i = [], 0
    while i < len(dims):
        j = i
        while j < len(dims) and dims[j] == dims[i]:
            j += 1
        out.append((i, j - i, dims[i]))
        i = j
    return out


class MLXRoformer:
    def __init__(self, model, group: int = 8, precision: str | None = None):
        self.precision = precision or PRECISION
        dt = mx.float32 if self.precision == "fp32" else mx.float16
        self.dt = dt
        self.res = mx.float16 if self.precision == "fp16" else mx.float32     # residual stream
        self.group = group
        kw = model.stft_kwargs
        self.n_fft, self.hop, self.win_len = kw["n_fft"], kw["hop_length"], kw["win_length"]
        assert self.win_len == self.n_fft and not kw.get("normalized", False)
        self.ch = model.audio_channels
        self.fsl = model.freq_slice
        self.fpad = model.freq_pad
        n = np.arange(self.n_fft)
        self.window = mx.array((0.5 - 0.5 * np.cos(2 * np.pi * n / self.n_fft)).astype(np.float32))   # hann, periodic
        bs = model.band_split
        self.dims = list(bs.dim_inputs)
        self.runs = _runs(self.dims)
        # band split, batched per run of equal width
        self.bs = []
        for b0, nb, d in self.runs:
            nets = [bs.to_features[b0 + i] for i in range(nb)]
            self.bs.append((mx.stack([_a(m[0].gamma, mx.float32) for m in nets]),
                            mx.stack([_a(m[1].weight.T, dt) for m in nets]),
                            mx.stack([_a(m[1].bias, dt) for m in nets])[:, None, :]))
        self.layers = [(_Block(t, dt), _Block(f, dt)) for t, f in model.layers]
        self.g_final = _a(model.final_norm.gamma, dt)
        # mask heads: per run, weights stacked over stems and bands -> (S, nb, in, out)
        self.n_stems = len(model.mask_estimators)
        self.heads = []
        for b0, nb, d in self.runs:
            w1, b1, w2, b2 = [], [], [], []
            for est in model.mask_estimators:
                mlps = [est.to_freqs[b0 + i][0] for i in range(nb)]
                assert len(mlps[0]) == 3, "mask MLP depth 2 expected"
                w1.append(mx.stack([_a(m[0].weight.T, dt) for m in mlps]))
                b1.append(mx.stack([_a(m[0].bias, dt) for m in mlps])[:, None, :])
                w2.append(mx.stack([_a(m[2].weight.T, dt) for m in mlps]))
                b2.append(mx.stack([_a(m[2].bias, dt) for m in mlps])[:, None, :])
            self.heads.append((mx.stack(w1), mx.stack(b1), mx.stack(w2), mx.stack(b2)))
        blocks = [blk for pair in self.layers for blk in pair]
        mx.eval(self.bs, self.g_final, self.heads, [[v for v in vars(blk).values() if isinstance(v, mx.array)] for blk in blocks])
        self._env = {}

    # ---- STFT, as torch.stft(center=True, pad_mode='reflect', window=hann, onesided) -> (B, T, F) complex
    def stft(self, x):
        p = self.n_fft // 2
        x = mx.concatenate([x[:, 1:p + 1][:, ::-1], x, x[:, -p - 1:-1][:, ::-1]], axis=1)
        t = 1 + (x.shape[1] - self.n_fft) // self.hop
        idx = (mx.arange(t)[:, None] * self.hop + mx.arange(self.n_fft)[None, :]).reshape(-1)
        frames = mx.take(x, idx, axis=1).reshape(x.shape[0], t, self.n_fft)
        # Forward FFT on the CPU stream (about 5 ms a chunk). MLX's GPU rfft lets about 1e-10 of each row reach its
        # neighbour (a frame of digital silence next to music comes back at ~1e-9, torch gives exact zeros), and the
        # band split normalises every band to unit length, so that residue becomes a full-size random vector:
        # 15 dB of drift on the lead/backing model wherever a chunk holds silence or zero padding.
        return mx.fft.rfft(frames * self.window, axis=-1, stream=mx.cpu)

    # ---- inverse, as torch.istft(center=True, window=hann, length=None) -> (B, hop * (T - 1))
    def istft(self, spec):
        b, t, _ = spec.shape
        frames = mx.fft.irfft(spec, n=self.n_fft, axis=-1) * self.window
        k = -(-self.n_fft // self.hop)
        frames = mx.pad(frames, [(0, 0), (0, 0), (0, k * self.hop - self.n_fft)]).reshape(b, t, k, self.hop)
        y = sum(mx.pad(frames[:, :, j, :], [(0, 0), (j, k - 1 - j), (0, 0)]) for j in range(k)).reshape(b, -1)
        env = self._envelope(t, k)
        start = self.n_fft // 2
        return y[:, start:start + self.hop * (t - 1)] / env

    def _envelope(self, t, k):
        if t not in self._env:
            w2 = np.zeros(k * self.hop, np.float32)
            w2[: self.n_fft] = np.array(self.window) ** 2
            e = np.zeros((t + k - 1) * self.hop, np.float32)
            for i in range(t):
                e[i * self.hop: i * self.hop + k * self.hop] += w2
            start = self.n_fft // 2
            e = e[start:start + self.hop * (t - 1)]
            self._env[t] = mx.array(np.where(np.abs(e) > 1e-11, e, 1.0))
        return self._env[t]

    def _band_split(self, x):
        outs, off = [], 0
        bt = x.shape[0] * x.shape[1]
        for (b0, nb, d), (g, w, b) in zip(self.runs, self.bs):
            xs = x[..., off:off + nb * d].reshape(bt, nb, d).transpose(1, 0, 2)          # (nb, BT, d)
            xs = _rms(xs, g[:, None, :]).astype(self.dt)
            outs.append(xs @ w + b)                                                       # (nb, BT, dim)
            off += nb * d
        y = mx.concatenate(outs, axis=0).astype(self.res)                                 # (bands, BT, dim)
        return y.transpose(1, 0, 2).reshape(x.shape[0], x.shape[1], len(self.dims), -1)

    def _masks(self, x, s0, s1):
        """Mask heads s0..s1 -> (S, B, T, F2 * 2) real/imag interleaved, float32."""
        b, t, nbands, dim = x.shape
        xb = x.reshape(b * t, nbands, dim).transpose(1, 0, 2).astype(self.dt)            # (bands, BT, dim)
        outs = []
        for (b0, nb, d), (w1, b1, w2, b2) in zip(self.runs, self.heads):
            h = mx.tanh(xb[None, b0:b0 + nb] @ w1[s0:s1] + b1[s0:s1])                    # (S, nb, BT, hidden)
            h = h @ w2[s0:s1] + b2[s0:s1]                                                 # (S, nb, BT, 2d)
            h = h[..., :d] * mx.sigmoid(h[..., d:])                                       # GLU
            outs.append(h.transpose(0, 2, 1, 3).reshape(s1 - s0, b * t, nb * d))
        return mx.concatenate(outs, axis=-1).reshape(s1 - s0, b, t, -1).astype(mx.float32)

    def __call__(self, raw):
        """raw (B, channels, L) float32 -> (B, stems, channels, hop * (T - 1)) float32 (stems axis kept even for 1)."""
        b, ch, length = raw.shape
        spec = self.stft(raw.reshape(b * ch, length))                                     # (B*ch, T, F)
        spec = spec[:, :, self.fsl]
        t, f = spec.shape[1], spec.shape[2]
        spec = spec.reshape(b, ch, t, f).transpose(0, 2, 3, 1).reshape(b, t, f * ch)      # (B, T, (f s)) complex
        x = mx.stack([mx.real(spec), mx.imag(spec)], axis=-1).reshape(b, t, f * ch * 2)   # 'b t (f c)'
        x = self._band_split(x)                                                           # (B, T, bands, dim)
        nbd = x.shape[2]
        for tt, ft in self.layers:
            x = tt(x.transpose(0, 2, 1, 3).reshape(b * nbd, t, -1)).reshape(b, nbd, t, -1).transpose(0, 2, 1, 3)
            x = ft(x.reshape(b * t, nbd, -1)).reshape(b, t, nbd, -1)
        x = _rms(x, self.g_final)
        mx.eval(x)
        outs = []
        for s0 in range(0, self.n_stems, self.group):
            s1 = min(self.n_stems, s0 + self.group)
            m = self._masks(x, s0, s1).reshape(s1 - s0, b, t, f * ch, 2)
            m = m[..., 0] + 1j * m[..., 1]
            y = spec[None] * m                                                            # (S, B, T, (f s))
            y = y.reshape(s1 - s0, b, t, f, ch).transpose(0, 1, 4, 2, 3)                  # (S, B, ch, T, f)
            if self.fpad != (0, 0):
                y = mx.pad(y, [(0, 0)] * 4 + [self.fpad])
            y = self.istft(y.reshape(-1, t, y.shape[-1])).reshape(s1 - s0, b, ch, -1)
            mx.eval(y)
            outs.append(y)
        return mx.concatenate(outs, axis=0).transpose(1, 0, 2, 3)


def demix(cfg, net: MLXRoformer, mix: np.ndarray, chunk: int, overlap: int, tick=None) -> np.ndarray:
    """engines._demix with the network on MLX: same chunk, overlap, fade window, reflect border and chunk padding.
    (2, n) float32 -> (stems, 2, n) float32."""
    C, N = int(chunk), int(overlap)
    step, fade = C // N, C // 10
    border = C - step
    x = np.ascontiguousarray(mix, dtype=np.float32)
    pad = border if x.shape[1] > 2 * border and border > 0 else 0
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    T = x.shape[1]
    win = np.ones(C, np.float32)
    win[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    win[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
    starts = list(range(0, T, step))
    acc, wsum = None, np.zeros(T, np.float32)
    for k, i in enumerate(starts):
        part = x[:, i:i + C]
        L = part.shape[-1]
        if L < C:
            part = np.pad(part, ((0, 0), (0, C - L)), mode="reflect") if L > C // 2 + 1 else np.pad(part, ((0, 0), (0, C - L)))
        y = net(mx.array(part[None]))[0]                                                   # (stems, 2, C')
        if y.shape[-1] < C:                                                               # _FullLength
            y = mx.pad(y, [(0, 0), (0, 0), (0, C - y.shape[-1])])
        w = win.copy()
        if i == 0:
            w[:fade] = 1
        elif i + C >= T:
            w[-fade:] = 1
        y = np.array((y[..., :L] * mx.array(w[:L])).astype(mx.float32))
        if acc is None:
            acc = np.zeros(y.shape[:-1] + (T,), np.float32)
        acc[..., i:i + L] += y
        wsum[i:i + L] += w[:L]
        if tick is not None:
            tick(k + 1, len(starts))
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(acc, wsum, out=acc)
    np.nan_to_num(acc, copy=False, nan=0.0)
    return acc[..., pad:-pad] if pad else acc


def clear_cache() -> None:
    try:
        (mx.clear_cache if hasattr(mx, "clear_cache") else mx.metal.clear_cache)()
    except Exception:  # noqa: BLE001
        pass
