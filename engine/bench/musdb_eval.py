"""Song separation on MUSDB18-HQ test (MP3 copy, 4 stems): DEKUPAJ song mode vs Demucs htdemucs_ft (the free default
most tools ship).  python -X utf8 -I bench\\musdb_eval.py [n_tracks]
Score: SDR per stem over the whole track (the MDX-challenge "uSDR"); higher is better. -> bench/results_musdb.json"""
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from dekupaj import engines  # noqa: E402
from dekupaj.audio_io import decode  # noqa: E402
from dekupaj.gpu import free_models  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
D = here / "musdb"
STEMS = ["vocals", "drums", "bass", "other"]
if not (D / "test").exists():
    with tarfile.open(D / "test.tar") as t:
        t.extractall(D / "test")
names = sorted({p.name.rsplit(".", 2)[0] for p in (D / "test").rglob("*.mp3")})[:N]


def sdr(ref, est):
    return float(10 * np.log10((np.sum(ref.astype(np.float64) ** 2) + 1e-9) / (np.sum((ref - est).astype(np.float64) ** 2) + 1e-9)))


def dekupaj(mix):
    v = engines.roformer_separate(engines.VOCALS, mix)
    vox = v[next(k for k in v if "vocal" in k.lower() and k != "rest")]
    inst = mix - vox
    free_models()
    sw = engines.roformer_separate("roformer-model-bs-roformer-sw-by-jarredou", inst)
    sw.pop("rest", None)
    fam = dict(sw)  # song mode now keeps raw family outputs
    fam["other"] = fam["other"] + (inst - sum(sw.values()))
    vox = vox + fam.pop("vocals", 0)
    other = fam.pop("guitar") + fam.pop("piano") + fam.pop("other")
    free_models()
    return {"vocals": vox, "drums": fam["drums"], "bass": fam["bass"], "other": other}


def demucs_ft(mix):
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    m = get_model("htdemucs_ft")
    with torch.inference_mode():
        y = apply_model(m, torch.from_numpy(mix).float()[None], device=engines.DEV, shifts=1, split=True, overlap=0.25, progress=False)[0]
    out = {s: y[i].cpu().numpy() for i, s in enumerate(m.sources)}
    del m
    torch.cuda.empty_cache()
    return out


res = {"tracks": [], "systems": ["dekupaj", "htdemucs_ft"]}
for name in names:
    files = {s: next((D / "test").rglob(f"{name}.{s}.mp3")) for s in STEMS}
    ref = {s: decode(files[s]) for s in STEMS}
    n = min(x.shape[1] for x in ref.values())
    ref = {s: x[:, :n] for s, x in ref.items()}
    mix = sum(ref.values()).astype(np.float32)
    row = {"track": name, "seconds": round(n / 44100, 1)}
    for sysname, fn in (("dekupaj", dekupaj), ("htdemucs_ft", demucs_ft)):
        t = time.time()
        est = fn(mix)
        row[sysname] = {s: round(sdr(ref[s], est[s][:, :n]), 2) for s in STEMS} | {"time": round(time.time() - t, 1)}
    res["tracks"].append(row)
    print(name, json.dumps({k: row[k] for k in ("dekupaj", "htdemucs_ft")}), flush=True)
    (here / "results_musdb.json").write_text(json.dumps(res, indent=1), "utf-8")
for sysname in res["systems"]:
    res[f"mean_{sysname}"] = {s: round(float(np.mean([t[sysname][s] for t in res["tracks"]])), 2) for s in STEMS + ["time"]}
    res[f"mean_{sysname}"]["avg"] = round(float(np.mean([res[f"mean_{sysname}"][s] for s in STEMS])), 2)
    print(sysname, res[f"mean_{sysname}"], flush=True)
(here / "results_musdb.json").write_text(json.dumps(res, indent=1), "utf-8")
