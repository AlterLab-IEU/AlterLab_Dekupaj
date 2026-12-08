"""MLX vs PyTorch for the BS-RoFormers on a Mac: time, and distance from a float32 PyTorch run.
.venv/bin/python -I bench/bench_mlx.py <audio file> [seconds=30] [vocals karaoke dereverb]
For each model the same clip goes through engines._demix (torch) and mlx_roformer.demix (MLX) at float32 and at the
default half precision; times are the second of two runs. Reference: torch float32. The lead/backing and de-reverb
models get the vocal stem of the clip, as in a song split. Results also go to bench/mlx_<host>.json.

Measured with the 3.3 models (the vocal, family and lead/backing models were replaced in 3.4; not run again yet).
M3 Max, 36 GB, macOS 27.2, torch 2.15.0, mlx 0.32.5, 30 s (time: torch fp16 -> MLX fp16; dB: vs torch fp32):
  vocals    25.8 -> 17.7 s   torch fp16 43.0 dB   MLX fp16 36.7   MLX fp32 61.1
  SW        14.9 ->  8.5 s              59.3            60.7            84.1
  karaoke   18.7 -> 12.3 s              46.7            52.6            53.7
The lead/backing model is unstable on its own (dither at -140 dBFS moves torch's output by 7-23 dB), so its fp32
agreement stops near 54 dB. Through the whole quick split of a 90 s clip, rows vs a float32 torch split: torch fp16
19-42 dB, MLX fp16 41-64 dB, MLX fp32 65-94 dB."""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dekupaj import engines, gpu, mlx_roformer as mr, song  # noqa: E402
from dekupaj.audio_io import decode  # noqa: E402

SLUGS = {"vocals": engines.VOCALS, "karaoke": song.KARAOKE, "dereverb": engines.DEREVERB}


def sdr(ref: np.ndarray, est: np.ndarray) -> float:
    """Median over stems and channels of 10 log10(|ref|^2 / |ref - est|^2), silent references skipped."""
    out = []
    for a, b in zip(ref.reshape(-1, ref.shape[-1]).astype(np.float64), est.reshape(-1, est.shape[-1]).astype(np.float64)):
        e = np.sum(a * a)
        if e > 1e-6:
            out.append(10 * np.log10(e / max(np.sum((a - b) ** 2), 1e-30)))
    return round(float(np.median(out)), 1) if out else float("nan")


def timed(fn):
    fn()
    t0 = time.time()
    y = fn()
    return y, round(time.time() - t0, 1)


def main() -> None:
    src = Path(sys.argv[1])
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    which = sys.argv[3:] or list(SLUGS)
    mix = np.ascontiguousarray(decode(src)[:, : int(secs * 44100)], dtype=np.float32)
    vox = None
    res = {"file": src.name, "seconds": secs, "machine": platform.platform(), "models": {}}
    for name in which:
        slug = SLUGS[name]
        if name in ("karaoke", "dereverb"):
            if vox is None:
                vox = np.ascontiguousarray(engines.roformer_separate(engines.VOCALS, mix)["vocals"], dtype=np.float32)
            x = vox
        else:
            x = mix
        cfg, model = engines.roformer(slug)
        obj, attr = engines._chunk_attr(cfg)
        C, N = int(getattr(obj, attr)), int(cfg.inference.num_overlap)
        net_t = engines._net(slug)
        row = {}
        for prec in ("fp32", "fp16"):
            os.environ["DEKUPAJ_FP32"] = "1" if prec == "fp32" else "0"
            y, t = timed(lambda: engines._demix(cfg, net_t, x))
            row[f"torch_{prec}"] = {"s": t, "y": y}
            net_m = mr.MLXRoformer(model, group=engines.GROUP, precision=prec)
            y, t = timed(lambda: mr.demix(cfg, net_m, x, C, N))
            row[f"mlx_{prec}"] = {"s": t, "y": y}
            del net_m
        ref = row["torch_fp32"]["y"]
        out = {k: {"s": v["s"], "dB_vs_torch_fp32": (None if k == "torch_fp32" else sdr(ref, v["y"]))} for k, v in row.items()}
        res["models"][name] = out
        print(name, json.dumps(out), flush=True)
        del row, ref, model, net_t
        gpu.free_models()
    os.environ.pop("DEKUPAJ_FP32", None)
    (ROOT / "bench" / f"mlx_{platform.node().split('.')[0]}.json").write_text(json.dumps(res, indent=1), "utf-8")


if __name__ == "__main__":
    main()
