"""Your names, keyed by CLAP audio embedding. Renames and imported folders both land here and win over the vote."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import models
from .audio_io import SR, decode, resample, to_mono


class Library:
    def __init__(self, root: Path, threshold: float = 0.86):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_p = root / "names.json"
        self.emb_p = root / "embeddings.npy"
        self.threshold = threshold
        self.meta: list[dict] = json.loads(self.meta_p.read_text("utf-8")) if self.meta_p.exists() else []
        self.emb = np.load(self.emb_p) if self.emb_p.exists() else np.zeros((0, 512), np.float32)

    def __len__(self) -> int:
        return len(self.meta)

    def save(self) -> None:
        self.meta_p.write_text(json.dumps(self.meta, indent=1), "utf-8")
        np.save(self.emb_p, self.emb)

    def add(self, emb: np.ndarray, name: str, category: str, source: str) -> None:
        self.meta.append({"name": name, "category": category, "source": source})
        e = emb[None].astype(np.float32)
        self.emb = np.vstack([self.emb, e]) if len(self.emb) else e
        self.save()

    def lookup(self, emb: np.ndarray) -> dict | None:
        if not len(self.emb):
            return None
        sims = self.emb @ emb
        i = int(np.argmax(sims))
        return {**self.meta[i], "sim": float(sims[i])} if sims[i] >= self.threshold else None

    def import_folder(self, folder: Path, log=print) -> int:
        from .naming import guess_category

        exts = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".ogg"}
        files = [p for p in folder.rglob("*") if p.suffix.lower() in exts]
        n = 0
        for i in range(0, len(files), 16):
            clips, names = [], []
            for p in files[i : i + 16]:
                nm = clean_name(p.stem)
                if nm.startswith("UNSURE") or nm == "UNNAMED":
                    continue
                try:
                    x = to_mono(decode(p))[: 10 * SR]
                except Exception as e:  # noqa: BLE001
                    log(f"skip {p.name}: {e}")
                    continue
                clips.append(resample(x[None], 48000)[0])
                names.append(nm)
            for e, nm in zip(models.clap_audio(clips), names):
                self.meta.append({"name": nm, "category": guess_category(nm), "source": "folder"})
                self.emb = np.vstack([self.emb, e[None]]) if len(self.emb) else e[None]
                n += 1
        self.save()
        return n


def clean_name(stem: str) -> str:
    """UCS-style file names (CatID_FX Name_Creator) become the FX name; plain names lose numbers and separators."""
    from .naming import catids

    parts = stem.split("_")
    if len(parts) >= 2 and parts[0] in catids():  # DOORWood_Door Slam_AB, not DOOR_SLAM_01
        stem = parts[1] if parts[0] != parts[0].upper() else f"{parts[0]} {parts[1]}"  # RAIN is a CatID and a word: keep it
    s = re.sub(r"[_\-.]+", " ", stem)
    s = re.sub(r"\b\d+\b", "", s)
    return re.sub(r"\s+", " ", s).strip().upper() or "UNNAMED"
