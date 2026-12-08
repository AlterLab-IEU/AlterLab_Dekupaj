"""Remove downloaded files the engine never reads. Used by tools/fetch_models.py, so an install made by an older set-up
ends up with the same files as a new one."""
from __future__ import annotations

import shutil
from pathlib import Path


def _links_to(folder: Path, target: Path) -> bool:
    for q in folder.rglob("*"):
        try:
            if q.is_symlink() and q.resolve() == target:
                return True
        except OSError:
            continue
    return False


def drop(cache: Path | str, rid: str, sha: str, names: list[str], unless_missing: str | None = None) -> int:
    """Delete these files from the pinned snapshot of one repository in the Hugging Face cache. Where the cache uses links
    (macOS, Linux) the blob behind the link goes too, unless another snapshot still links to it. With unless_missing,
    nothing is deleted when that file is not in the snapshot (the format that stays must be there). Returns bytes freed."""
    repo = Path(cache) / ("models--" + rid.replace("/", "--"))
    snap = repo / "snapshots" / sha
    if not snap.is_dir() or (unless_missing and not (snap / unless_missing).exists()):
        return 0
    freed = 0
    for name in names:
        p = snap / name
        if p.is_symlink():
            target = p.resolve()
            p.unlink()
            if target.is_file() and not _links_to(repo / "snapshots", target):
                freed += target.stat().st_size
                target.unlink()
        elif p.is_file():
            freed += p.stat().st_size
            p.unlink()
    return freed


def drop_dirs(root: Path | str, names: list[str]) -> int:
    """Delete these folders directly under root (a model folder per name), nothing else. Returns bytes freed."""
    root = Path(root)
    freed = 0
    for name in names:
        d = root / name
        if name and "/" not in name and "\\" not in name and d.is_dir() and not d.is_symlink():
            freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file() and not f.is_symlink())
            shutil.rmtree(d)
    return freed
