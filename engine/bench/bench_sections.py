"""Section accuracy on SALAMI (Internet Archive subset: audio + human annotations), plus the GPU-busy check.
.venv\\Scripts\\python -X utf8 -I bench/bench_sections.py [N=12]
1. pick N 'popular' IA tracks (2.5-5.5 min) with an uppercase annotation, download audio + annotation
2. split each through the bench server's job queue (POST /from-path, mode song) - the real pipeline
3. while the first split runs: GET /pitch and POST /extract on another project must answer 409
4. score DEKUPAJ sections vs annotator 1 (uppercase, large-scale): boundary F at 0.5 s and 3 s, pairwise label F (mir_eval),
   against two baselines on the same mix: librosa agglomerative (told the true number of sections) and a fixed 8-bar grid."""
import csv
import io
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "bench" / "data" / "salami"; D.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8790"
RAW = "https://raw.githubusercontent.com/DDMAL/salami-data-public/master"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
OUT = ROOT / "bench" / "sections_salami.json"


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "dekupaj-bench/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def api(path, body=None, method=None):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 method=method or ("POST" if body is not None else "GET"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 1. data
runs = json.loads((D / "runs.json").read_text("utf-8")) if (D / "runs.json").exists() else {}
if not runs:
    meta = {r["SONG_ID"]: r for r in csv.DictReader(io.StringIO(get(f"{RAW}/metadata/metadata.csv").decode("utf-8", "ignore")))}
    ia = list(csv.DictReader(io.StringIO(get(f"{RAW}/metadata/id_index_internetarchive.csv").decode("utf-8", "ignore"))))
    cand = [r for r in ia if r["SONG_ID"] in meta and 150 <= int(r["SONG_DURATION"] or 0) <= 330]
    cand.sort(key=lambda r: int(r["SONG_ID"]))
    log(len(cand), "IA candidates (live music archive)")
    step = max(1, len(cand) // (N * 2))
    order = cand[::step] + [c for c in cand if c not in cand[::step]]
    for r in order:
        if len(runs) >= N:
            break
        sid = r["SONG_ID"]
        if (D / f"{sid}.mp3").exists() and (D / f"{sid}_upper.txt").exists():
            runs[sid] = {"title": r["TITLE"], "artist": r["ARTIST"], "dur": int(r["SONG_DURATION"])}; continue
        try:
            ann = get(f"{RAW}/annotations/{sid}/parsed/textfile1_uppercase.txt").decode("utf-8", "ignore")
            fn = get(f"{RAW}/annotations/{sid}/parsed/textfile1_functions.txt").decode("utf-8", "ignore")
            audio = get(r["URL"].replace("http://", "https://"), timeout=300)
        except Exception as e:  # noqa: BLE001
            log("skip", sid, str(e)[:80]); continue
        if len(audio) < 500_000:
            log("skip", sid, "short download"); continue
        (D / f"{sid}.mp3").write_bytes(audio)
        (D / f"{sid}_upper.txt").write_text(ann, "utf-8"); (D / f"{sid}_functions.txt").write_text(fn, "utf-8")
        runs[sid] = {"title": r["TITLE"], "artist": r["ARTIST"], "dur": int(r["SONG_DURATION"])}
        log("got", sid, r["ARTIST"], "-", r["TITLE"])
    (D / "runs.json").write_text(json.dumps(runs, indent=1), "utf-8")

# ---------------------------------------------------------------- 2. split through the server
for sid, r in runs.items():
    if not r.get("pid"):
        c, j = api("/api/projects/from-path", {"path": str(D / f"{sid}.mp3"), "settings": {"mode": "song"}})
        r["pid"] = j["id"]; log("queued", sid, r["pid"])
(D / "runs.json").write_text(json.dumps(runs, indent=1), "utf-8")

# ---------------------------------------------------------------- 3. GPU busy
busy = json.loads((D / "busy.json").read_text("utf-8")) if (D / "busy.json").exists() else {}
first = next(iter(runs.values()))["pid"]
src = next((p for p in sorted((ROOT / "projects").glob("*-15661c"))), None)
if src is not None and not busy:
    bpid = time.strftime("%Y%m%d-%H%M%S-") + "busy"
    dst = ROOT / "projects" / bpid
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("exports", ".hist", ".undo"))
    p = json.loads((dst / "project.json").read_text("utf-8")); p["id"] = bpid; (dst / "project.json").write_text(json.dumps(p), "utf-8")
    for f in (dst / "preview").glob("pitch_*.json"):
        f.unlink()
    for _ in range(600):
        c, j = api(f"/api/projects/{first}")
        if j.get("status") == "running" and j.get("progress", 0) > 0.05:
            break
        time.sleep(1)
    busy["split_status"] = [j.get("status"), j.get("stage")]
    t = time.time(); c, j = api(f"/api/projects/{bpid}/pitch/v_lead")
    busy["pitch"] = [c, (j or {}).get("detail") if isinstance(j, dict) else None, round(time.time() - t, 2)]
    t = time.time(); c, j = api(f"/api/projects/{bpid}/extract", {"row": "i_snare", "text": "hand claps"})
    busy["extract"] = [c, (j or {}).get("detail") if isinstance(j, dict) else None, round(time.time() - t, 2)]
    log("gpu busy:", busy)
    (D / "busy.json").write_text(json.dumps(busy), "utf-8")
    shutil.rmtree(dst, ignore_errors=True)

# ---------------------------------------------------------------- 4. wait, then score
for sid, r in runs.items():
    while True:
        c, j = api(f"/api/projects/{r['pid']}")
        if j.get("status") in ("ready", "error", "failed", "cancelled"):
            r["status"] = j.get("status"); r["elapsed"] = j.get("elapsed"); break
        time.sleep(10)
    log("split", sid, r["status"], r.get("elapsed"))
    if r["status"] == "ready":
        api(f"/api/projects/{r['pid']}/practice")
        c, secs = api(f"/api/projects/{r['pid']}/sections")
        r["sections"] = secs if c == 200 else []
(D / "runs.json").write_text(json.dumps(runs, indent=1), "utf-8")

import librosa  # noqa: E402
import mir_eval  # noqa: E402


def ref_intervals(sid, dur):
    rows = []
    for line in (D / f"{sid}_upper.txt").read_text("utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            try:
                rows.append((float(parts[0]), parts[1].strip()))
            except ValueError:
                pass
    rows.sort()
    t = [x[0] for x in rows]; lab = [x[1] for x in rows]
    iv = np.array([[t[i], t[i + 1]] for i in range(len(t) - 1)])
    lb = lab[:-1]
    keep = [i for i, l in enumerate(lb) if l.lower() not in ("silence", "end", "z") and iv[i, 1] > iv[i, 0]]
    return iv[keep], [lb[i] for i in keep]


def score(ref, est):
    (ri, rl), (ei, el) = ref, est
    ei = np.clip(ei, ri[0, 0], ri[-1, 1]); ok = ei[:, 1] > ei[:, 0]; ei = ei[ok]; el = [l for l, k in zip(el, ok) if k]
    t0 = ri[0, 0]; ri = ri - t0; ei = ei - t0              # the annotation's own start (after a leading silence) becomes 0
    ri, rl = mir_eval.util.adjust_intervals(ri, rl, t_min=0.0, t_max=ri[-1, 1])
    ei, el = mir_eval.util.adjust_intervals(ei, el, t_min=0.0, t_max=ri[-1, 1])
    f05 = mir_eval.segment.detection(ri, ei, window=0.5, trim=True)[2]
    f3 = mir_eval.segment.detection(ri, ei, window=3.0, trim=True)[2]
    pf = mir_eval.segment.pairwise(ri, rl, ei, el)[2]
    return [round(f05, 3), round(f3, 3), round(pf, 3)]


table = {}
for sid, r in runs.items():
    if not r.get("sections"):
        continue
    ref = ref_intervals(sid, r["dur"])
    if len(ref[0]) < 2:
        continue
    pdir = ROOT / "projects" / r["pid"]
    y, sr = librosa.load(pdir / "mix.wav", sr=22050, mono=True)
    dk = (np.array([[s["t0"], s["t1"]] for s in r["sections"]]), [s["letter"] for s in r["sections"]])
    # baseline 1: librosa agglomerative on beat-synced chroma+MFCC, k = the true number of sections (an oracle hint)
    hop = 512
    _, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop)
    feat = np.vstack([librosa.util.normalize(librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)), librosa.util.normalize(librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13))])
    fs = librosa.util.sync(feat, beats, aggregate=np.median)
    k = max(2, len(ref[0]))
    bnd = librosa.segment.agglomerative(fs, min(k, fs.shape[1] - 1))
    bt = librosa.frames_to_time(librosa.util.fix_frames(beats, x_min=0), sr=sr, hop_length=hop)
    bt = np.concatenate([[0.0], bt[np.clip(bnd, 0, len(bt) - 1)][1:], [len(y) / sr]])
    bt = np.unique(bt)
    lab = [str(i) for i in range(len(bt) - 1)]
    ag = (np.stack([bt[:-1], bt[1:]], 1), lab)
    # baseline 2: an 8-bar grid on DEKUPAJ's own downbeats
    pr = json.loads((pdir / "project.json").read_text("utf-8")).get("practice", {})
    db = pr.get("downbeats") or list(np.arange(0, len(y) / sr, 16.0))
    g = np.unique(np.concatenate([[0.0], np.array(db)[::8], [len(y) / sr]]))
    grid = (np.stack([g[:-1], g[1:]], 1), ["x"] * (len(g) - 1))
    table[sid] = {"title": f"{r['artist']} - {r['title']}", "ref_n": len(ref[0]), "dk_n": len(dk[0]), "dekupaj": score(ref, dk),
                  "agglomerative_oracle_k": score(ref, ag), "grid_8bar": score(ref, grid)}
    log(sid, table[sid])

mean = {m: np.round(np.mean([v[m] for v in table.values()], 0), 3).tolist() for m in ("dekupaj", "agglomerative_oracle_k", "grid_8bar")} if table else {}
OUT.write_text(json.dumps({"n": len(table), "metrics": ["boundary F@0.5s", "boundary F@3s", "pairwise label F"], "mean": mean,
                           "gpu_busy": busy, "songs": table}, indent=1), "utf-8")
print(json.dumps({"n": len(table), "mean": mean, "gpu_busy": busy}, indent=1))
