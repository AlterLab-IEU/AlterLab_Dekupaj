"""GPU memory cap. Every DEKUPAJ process stays under DEKUPAJ_GPU_GB (default 24) of VRAM, so the rest of the card is free
for other work. When a stage hits the cap, cached models are dropped and the stage runs once more."""
from __future__ import annotations

import gc
import os
import sys

GB = float(os.environ.get("DEKUPAJ_GPU_GB", "24"))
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
    _capped = True


def used_gb() -> float:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.max_memory_reserved() / 2 ** 30
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 2 ** 30
    return 0.0


def free_models() -> None:
    """Forget every cached model in the dekupaj modules, then give the memory back to the card."""
    for name, mod in list(sys.modules.items()):
        if not name.startswith("dekupaj"):
            continue
        for obj in list(vars(mod).values()):
            if callable(obj) and hasattr(obj, "cache_clear") and getattr(obj, "__module__", "").startswith("dekupaj"):
                obj.cache_clear()
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def is_oom(e: BaseException) -> bool:
    import torch

    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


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
