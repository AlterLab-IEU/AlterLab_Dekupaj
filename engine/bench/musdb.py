"""MUSDB18 for the benches: the Native Instruments stem files (AAC 256 kbps; streams 0 mix, 1 drums, 2 bass, 3 other,
4 vocals) from the copy at huggingface.co/datasets/artemisweb/MUSDB18, pinned to one commit. Fetched on demand into
bench/musdb/. MUSDB18's tracks are for research use; nothing here is shipped with the app."""
import subprocess
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from dekupaj.audio_io import FFMPEG, SR  # noqa: E402

REPO, REV = "artemisweb/MUSDB18", "8b5c9fa0cdcdf0058e2c8bb347fdff1db45ce0c7"
D = here / "musdb"
STEMS = ["vocals", "drums", "bass", "other"]
STREAM = {"drums": 1, "bass": 2, "other": 3, "vocals": 4}
# MUSDB18's validation split: 14 songs of its train folder, held out from training by convention (musdb's own list).
VALIDATION = ["Actions - One Minute Smile", "Clara Berry And Wooldog - Waltz For My Victims", "Johnny Lokke - Promises & Lies",
              "Patrick Talbot - A Reason To Leave", "Triviul - Angelsaint", "Alexander Ross - Goodbye Bolero",
              "Fergessen - Nos Palpitants", "Leaf - Summerghost", "Skelpolu - Human Mistakes", "Young Griffo - Pennies",
              "ANiMAL - Rockshow", "James May - On The Line", "Meaxic - Take A Step", "Traffic Experiment - Sirens"]


def test_names() -> list[str]:
    """The 50 test songs, sorted; offline, the ones already fetched."""
    try:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REV)
    except Exception:  # noqa: BLE001  offline
        files = [f"test/{p.name}" for p in (D / "test").glob("*.stem.mp4")]
    return sorted(f[len("test/"):-len(".stem.mp4")] for f in files if f.startswith("test/") and f.endswith(".stem.mp4"))


def fetch(folder: str, name: str) -> Path:
    """folder is 'train' (the validation songs live there) or 'test'."""
    from huggingface_hub import hf_hub_download

    p = D / folder / f"{name}.stem.mp4"
    if not p.is_file():
        hf_hub_download(REPO, f"{folder}/{name}.stem.mp4", repo_type="dataset", revision=REV, local_dir=D)
    return p


def stem(path: Path, name: str, offset: float = 0.0, seconds: float | None = None) -> np.ndarray:
    """One stem of a stem file -> (2, n) float32 at 44.1 kHz."""
    cmd = [FFMPEG, "-v", "error"] + (["-ss", f"{offset}"] if offset else []) + ["-i", str(path)] + (["-t", f"{seconds}"] if seconds else [])
    raw = subprocess.run(cmd + ["-map", f"0:a:{STREAM[name]}", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()


def stems(path: Path) -> dict[str, np.ndarray]:
    """The four references cut to a common length."""
    ref = {s: stem(path, s) for s in STEMS}
    n = min(x.shape[1] for x in ref.values())
    return {s: x[:, :n] for s, x in ref.items()}
