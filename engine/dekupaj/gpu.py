"""GPU memory cap. Every DEKUPAJ process stays under DEKUPAJ_GPU_GB (default 24) of VRAM, so the rest of the card is free
for other work. When a stage hits the cap, cached models are dropped and the stage runs once more.

On a Mac the GPU shares the computer's memory, and macOS says how much of it the GPU may use
(torch.mps.recommended_max_memory: about 28 GB on a 36 GB machine, about 11 GB on 16 GB). Unless DEKUPAJ_GPU_GB is
set, the cap there is 65 % of that, at most 24 GB, so the rest of the Mac stays usable."""
from __future__ import annotations

import gc
import os
import sys


def _default_gb() -> float:
    env = os.environ.get("DEKUPAJ_GPU_GB", "").strip()
    if env:
        return float(env)
    try:
        import torch

        if sys.platform == "darwin" and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return round(min(24.0, 0.65 * torch.mps.recommended_max_memory() / 2 ** 30), 1)
    except Exception:  # noqa: BLE001
        pass
    return 24.0


GB = _default_gb()
_capped = False


def cap() -> None:
    global _capped
    if _capped:
        return
    import torch

    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            torch.cuda.set_per_process_memory_fraction(min(1.0, GB / total), 0)
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            total = torch.mps.recommended_max_memory() / 2 ** 30   # unified memory the GPU may use
            torch.mps.set_per_process_memory_fraction(min(1.0, GB / total))
    except (AssertionError, RuntimeError):  # GPU hidden (CUDA_VISIBLE_DEVICES='') or not usable: nothing to cap
        pass
    if sys.platform == "darwin":  # MLX (the BS-RoFormers on a Mac) keeps its own pool: same cap, and a small idle cache
        try:
            import mlx.core as mx

            (getattr(mx, "set_memory_limit", None) or mx.metal.set_memory_limit)(int(GB * 2 ** 30))
            (getattr(mx, "set_cache_limit", None) or mx.metal.set_cache_limit)(2 * 2 ** 30)
        except Exception:  # noqa: BLE001 - no mlx: nothing to cap
            pass
    _capped = True


def used_gb() -> float:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.max_memory_reserved() / 2 ** 30
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 2 ** 30
    return 0.0


def empty_cache() -> None:
    """Give cached GPU memory back: NVIDIA or Apple GPU (torch.cuda.empty_cache alone does nothing on a Mac)."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if "dekupaj.mlx_roformer" in sys.modules:
        sys.modules["dekupaj.mlx_roformer"].clear_cache()


def free_models() -> None:
    """Forget every cached model in the dekupaj modules, then give the memory back to the card."""
    for name, mod in list(sys.modules.items()):
        if not name.startswith("dekupaj"):
            continue
        for obj in list(vars(mod).values()):
            if callable(obj) and hasattr(obj, "cache_clear") and getattr(obj, "__module__", "").startswith("dekupaj"):
                obj.cache_clear()
    gc.collect()
    empty_cache()


def is_oom(e: BaseException) -> bool:
    import torch

    msg = str(e).lower()
    return (isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in msg or "insufficient memory" in msg
            or "maximum allowed buffer size" in msg)


def retry_oom(fn, *a, **kw):
    """Run fn; if the GPU cap is hit, drop cached models and run it once more. A log= keyword is passed through to fn
    and also used for the notice. The retry runs after the except block has closed: inside it, the traceback still
    holds every tensor the failed attempt made, so nothing could be freed."""
    hit = False
    try:
        return fn(*a, **kw)
    except Exception as e:  # noqa: BLE001
        if not is_oom(e):
            raise
        hit = True
    if hit:
        (kw.get("log") or print)(f"GPU cap ({GB:g} GB) reached in {getattr(fn, '__name__', 'a stage')}: freeing cached models and retrying")
        free_models()
        return fn(*a, **kw)
