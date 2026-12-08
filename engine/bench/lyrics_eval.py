"""Lyrics word error rate on JamendoLyrics (English songs, CC licensed): DEKUPAJ song path (vocals -> lead -> de-reverb ->
Whisper words) vs the same Whisper on the raw mix.  python -X utf8 -I bench\\lyrics_eval.py [n]
-> bench/results_lyrics.json"""
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from dekupaj import dialogue, engines  # noqa: E402
from dekupaj.audio_io import decode  # noqa: E402
from dekupaj.gpu import free_models  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
J = here / "jamendolyrics"
if not (J / "JamendoLyrics.csv").exists():  # JamendoLyrics (CC licensed songs), pinned to one commit
    from huggingface_hub import snapshot_download

    snapshot_download("jamendolyrics/jamendolyrics", repo_type="dataset", revision="de188c963fd4539bc769b3feb83582e5a9595e36",
                      allow_patterns=["JamendoLyrics.csv", "lyrics/*", "subsets/en/mp3/*"], local_dir=J)  # mp3/ only holds links into subsets/
songs = []
meta = next(J.rglob("JamendoLyrics.csv"), None)
english = None
if meta:
    with open(meta, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    key = next((k for k in rows[0] if k.lower().startswith("file")), None)
    lang = next((k for k in rows[0] if k.lower().startswith("lang")), None)
    if key and lang:
        english = {Path(r[key]).stem for r in rows if r[lang].lower().startswith("en")}
for mp3 in sorted(p for p in J.rglob("*.mp3") if p.stat().st_size > 10_000):  # not the git links in mp3/
    txt = next((p for p in J.rglob(f"{mp3.stem}.txt") if "lyrics" in str(p).lower()), None)
    if txt and (english is None or mp3.stem in english):
        songs.append((mp3, txt))
songs = songs[:N]
print(len(songs), "songs", flush=True)


def norm(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return s.split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return float(d[len(h)] / max(1, len(r)))


def text(lines):
    return " ".join(l["text"] for l in lines)


def path_dekupaj(mix):
    v = engines.roformer_separate(engines.VOCALS, mix)
    vox = v[next(k for k in v if "vocal" in k.lower() and k != "rest")]
    free_models()
    kp = engines.roformer_separate(engines.KARAOKE, vox)
    lead = kp["Vocals"] if "Vocals" in kp else next(x for k, x in kp.items() if k != "rest")  # raw split, as song mode now
    free_models()
    dry, _ = engines.dereverb(lead)
    free_models()
    return dialogue.analyse(dry, log=lambda m: None, language="en", threshold=0.99)["lines"]


def path_mix(mix):
    free_models()
    return dialogue.analyse(mix, log=lambda m: None, language="en", threshold=0.99)["lines"]


OUT = sys.argv[2] if len(sys.argv) > 2 else "results_lyrics.json"
res = {"songs": []}
for mp3, txt in songs:
    mix = decode(mp3)
    ref = txt.read_text("utf-8")
    row = {"song": mp3.stem}
    for name, fn in (("dekupaj", path_dekupaj), ("whisper_on_mix", path_mix)):
        t = time.time()
        hyp = text(fn(mix))
        row[name] = {"wer": round(wer(ref, hyp), 3), "time": round(time.time() - t, 1), "words": len(norm(hyp))}
    row["ref_words"] = len(norm(ref))
    res["songs"].append(row)
    print(mp3.stem, row["dekupaj"], row["whisper_on_mix"], flush=True)
    (here / OUT).write_text(json.dumps(res, indent=1), "utf-8")
for k in ("dekupaj", "whisper_on_mix"):
    res[f"mean_{k}"] = round(float(np.mean([s[k]["wer"] for s in res["songs"]])), 3)
print({k: v for k, v in res.items() if k.startswith("mean")}, flush=True)
(here / OUT).write_text(json.dumps(res, indent=1), "utf-8")
