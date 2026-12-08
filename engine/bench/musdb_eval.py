"""Song separation on MUSDB18's 14 validation songs: DEKUPAJ's song split (anvuew's vocal model, then Mini-BS-RoFormer
V2.5 on the instrumental, as dekupaj/song.py does it) against Demucs htdemucs_ft on the mix (the free default most tools
ship). python -X utf8 -I bench\\musdb_eval.py  -> bench/results_musdb.json
The validation songs, not the test songs: V2.5 was trained on MUSDB18's train and test songs and reports these as held
out. Score: SDR per stem over the whole track (the MDX-challenge "uSDR"); higher is better. Same audio for both."""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
sys.path.insert(0, str(here))
from dekupaj import engines  # noqa: E402
from dekupaj.gpu import free_models  # noqa: E402
from musdb import STEMS, VALIDATION, fetch, stems  # noqa: E402


def sdr(ref, est):
    return float(10 * np.log10((np.sum(ref.astype(np.float64) ** 2) + 1e-9) / (np.sum((ref - est).astype(np.float64) ** 2) + 1e-9)))


def dekupaj(mix):
    v = engines.roformer_separate(engines.VOCALS, mix)
    vox = v[next(k for k in v if "vocal" in k.lower() and k != "rest")]
    inst = mix - vox
    free_models()
    fam = engines.families(inst)
    fam["other"] = fam["other"] + (inst - sum(fam.values()))  # the leftover goes to OTHER, as in song mode
    vox = vox + fam.pop("vocals")
    free_models()
    return {"vocals": vox, "drums": fam["drums"], "bass": fam["bass"], "other": fam["other"]}


def demucs_ft(mix):
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    m = get_model("htdemucs_ft")
    random.seed(0)
    torch.manual_seed(0)
    with torch.inference_mode():
        y = apply_model(m, torch.from_numpy(mix).float()[None], device=engines.DEV, shifts=1, split=True, overlap=0.25, progress=False)[0]
    out = {s: y[i].cpu().numpy() for i, s in enumerate(m.sources)}
    del m
    free_models()
    return out


res = {"data": "MUSDB18 validation split, 14 songs, AAC stem files; mix = sum of the 4 stems", "tracks": [], "systems": ["dekupaj", "htdemucs_ft"]}
for name in VALIDATION:
    ref = stems(fetch("train", name))
    n = ref["vocals"].shape[1]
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
diffs = [np.mean([t["dekupaj"][s] - t["htdemucs_ft"][s] for s in STEMS]) for t in res["tracks"]]
res["dekupaj_better_on"] = int(sum(d > 0 for d in diffs))
(here / "results_musdb.json").write_text(json.dumps(res, indent=1), "utf-8")
