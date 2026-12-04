"""Fetch the two labelled test sets used to test DEKUPAJ beyond separation.

VoxConverse dev (CC BY 4.0, diarizers-community/voxconverse): first 12 files, first 180 s each -> bench/voxconverse/NN.wav + NN.json
ESC-50 (CC BY-NC, ashraq/esc50; used for measuring only, never shipped): 2000 five-second clips -> bench/esc50/<fold>_<target>_<i>.wav + labels.json
"""
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

here = Path(__file__).resolve().parent


def vox(n_files=12, secs=180):
    out = here / "voxconverse"; out.mkdir(exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files("diarizers-community/voxconverse", repo_type="dataset") if f.endswith(".parquet") and "dev" in f)
    p = hf_hub_download("diarizers-community/voxconverse", files[0], repo_type="dataset")
    t = pq.read_table(p)
    print("voxconverse columns:", t.column_names, flush=True)
    rows = t.slice(0, n_files).to_pylist()
    for i, r in enumerate(rows):
        a = r["audio"]
        x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
        x = x[: secs * sr].mean(1)
        sf.write(out / f"{i:02d}.wav", x, sr)
        segs = [(float(s), float(e), str(k)) for s, e, k in zip(r["timestamps_start"], r["timestamps_end"], r["speakers"]) if s < secs]
        segs = [(s, min(e, secs), k) for s, e, k in segs]
        (out / f"{i:02d}.json").write_text(json.dumps({"sr": sr, "seconds": len(x) / sr, "segments": segs, "speakers": len({k for *_, k in segs})}))
        print(f"vox {i:02d}: {len(x) / sr:.0f}s, {len({k for *_, k in segs})} speakers", flush=True)


def esc():
    out = here / "esc50"; out.mkdir(exist_ok=True)
    labels = {}
    for f in ("default/train/0000.parquet", "default/train/0001.parquet"):
        p = hf_hub_download("ashraq/esc50", f, repo_type="dataset", revision="refs/convert/parquet")
        for r in pq.read_table(p).to_pylist():
            a = r["audio"]
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True) if a.get("bytes") else (np.asarray(a["array"], np.float32)[:, None], a["sampling_rate"])
            name = f"{r['fold']}_{r['target']:02d}_{len(labels):04d}.wav"
            sf.write(out / name, x.mean(1), sr)
            labels[name] = {"category": r["category"], "fold": r["fold"]}
    (out / "labels.json").write_text(json.dumps(labels))
    print("esc50 clips:", len(labels), flush=True)


if __name__ == "__main__":
    vox()
    esc()
