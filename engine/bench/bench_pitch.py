"""Pitch and note accuracy on vocadito (40 solo singing excerpts, 7 languages, human f0 + notes from 2 annotators, CC BY 4.0).
.venv\\Scripts\\python -X utf8 -I bench/bench_pitch.py
(MIR-1K was the plan; mirlab.org no longer serves it and the Zenodo copy is restricted.)
Conditions on all 40:
  clean    - the solo voice, DEKUPAJ's pitch reader (torchcrepe full, viterbi, periodicity 0.45, loudness gate)
  mix      - the voice + a MUSDB18 test accompaniment (drums+bass+other, bench/musdb.py) at 0 dB, the reader straight on the mix
  dekupaj  - that mix through DEKUPAJ's vocal model (anvuew's BS-RoFormer), then the reader  <- what the bench does in a song
  pyin     - librosa pYIN on clean and on the mix (baseline)
f0: mir_eval.melody RPA / RCA / OA / VR / VFA.  Notes: mir_eval.transcription F (onset 50 ms, 50 cents; and with offsets),
mean over both annotators, DEKUPAJ's notes (v3._notes) vs Basic Pitch (Spotify) on the same audio."""
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D = ROOT / "bench" / "data" / "vocadito"; D.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "bench" / "pitch_vocadito.json"
URL = "https://zenodo.org/records/5578807/files/vocadito.zip?download=1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


z = D / "vocadito.zip"
if not any(D.rglob("*.wav")):
    if not z.exists() or z.stat().st_size < 10_000_000:
        log("downloading vocadito")
        req = urllib.request.Request(URL, headers={"User-Agent": "dekupaj-bench/1.0"})
        with urllib.request.urlopen(req, timeout=600) as r, z.open("wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(D)
wavs = sorted(p for p in D.rglob("*.wav") if "__MACOSX" not in str(p))
log(len(wavs), "excerpts")

import librosa  # noqa: E402
import mir_eval  # noqa: E402
import torch  # noqa: E402
import torchcrepe  # noqa: E402
from dekupaj import engines, v3  # noqa: E402
from dekupaj.audio_io import resample  # noqa: E402
from dekupaj.gpu import free_models  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
sys.path.insert(0, str(ROOT / "bench"))
from musdb import fetch as musdb_fetch, stem as musdb_stem, test_names  # noqa: E402

MUS = test_names()


def ann(w, kind):
    base = w.stem
    hits = [p for p in D.rglob(f"{base}*{kind}*.csv")] if kind else []
    return hits


def read_csv(p):
    rows = []
    for line in p.read_text("utf-8", "ignore").splitlines():
        try:
            rows.append([float(x) for x in line.replace(";", ",").split(",")[:3]])
        except ValueError:
            continue
    return np.array(rows)


def reader(y16):
    """DEKUPAJ v3.vocal_pitch on 16 kHz mono -> (times, Hz with 0 = unvoiced, midi with nan, loudness rel dB)."""
    hop = 160
    f0, per = torchcrepe.predict(torch.from_numpy(y16.astype(np.float32))[None], 16000, hop, 65.0, 1100.0, "full",
                                 decoder=torchcrepe.decode.viterbi, return_periodicity=True, batch_size=1024, device=dev)
    per = torchcrepe.filter.median(per, 3); f0 = torchcrepe.filter.mean(f0, 3)
    f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
    n = len(f0)
    frame = np.lib.stride_tricks.sliding_window_view(np.pad(y16, (512, 512)), 1024)[::hop][:n]
    loud = 10 * np.log10(np.mean(frame ** 2, axis=1) + 1e-12)
    ref = np.percentile(loud, 99)
    v = (per > 0.45) & (loud > ref - 40)
    midi = np.where(v, 69 + 12 * np.log2(np.maximum(f0, 1) / 440.0), np.nan)
    return np.arange(n) * 0.01, np.where(v, f0, 0.0), midi, loud - ref


def pyin(y16):
    f0, vf, _ = librosa.pyin(y16, fmin=65, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
    return np.arange(len(f0)) * 0.01, np.where(vf, np.nan_to_num(f0), 0.0)


def mel(ref, est):
    s = mir_eval.melody.evaluate(ref[0], ref[1], est[0], est[1])
    return [s["Raw Pitch Accuracy"], s["Raw Chroma Accuracy"], s["Overall Accuracy"], s["Voicing Recall"], s["Voicing False Alarm"]]


def note_f(refs, notes):
    if not len(notes):
        return [0.0, 0.0]
    ei = np.array([[n[0], max(n[1], n[0] + 0.02)] for n in notes]); ep = np.array([440 * 2 ** ((n[2] - 69) / 12) for n in notes])
    out = []
    for r in refs:
        ri = np.stack([r[:, 0], r[:, 0] + np.maximum(r[:, 2], 0.02)], 1); rp = r[:, 1]
        on = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None)[2]
        off = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep)[2]
        out.append([on, off])
    return np.mean(out, 0).tolist()


TMP = D / "_bench"; TMP.mkdir(exist_ok=True)
res = {k: [] for k in ("clean", "mix", "dekupaj", "pyin_clean", "pyin_mix")}
notes_dk = {"clean": [], "dekupaj": []}
refs_all, jobs = {}, []
for i, w in enumerate(wavs):
    f0p = next((p for p in D.rglob(f"{w.stem}_f0*.csv")), None)
    nps = sorted(p for p in D.rglob(f"{w.stem}_notes*.csv"))
    if f0p is None:
        log("no f0 for", w.name); continue
    fr = read_csv(f0p); ref = (fr[:, 0], np.maximum(fr[:, 1], 0.0))
    nref = [read_csv(p) for p in nps]
    y, sr = librosa.load(w, sr=44100, mono=True)
    # accompaniment: a MUSDB18 test track, 60 s in, at the voice's RMS (0 dB)
    name = MUS[i % len(MUS)]
    stems = musdb_fetch("test", name)
    acc = sum(musdb_stem(stems, s, offset=60.0, seconds=len(y) / sr + 0.1).mean(0)[: len(y)] for s in ("drums", "bass", "other"))
    acc = np.pad(acc, (0, max(0, len(y) - len(acc))))[: len(y)]
    acc *= np.sqrt(np.mean(y ** 2) / (np.mean(acc ** 2) + 1e-12))
    mix = y + acc
    y16, m16 = resample(y[None], 16000, 44100)[0], resample(mix[None], 16000, 44100)[0]
    tc, hc, mc, lc = reader(y16)
    res["clean"].append(mel(ref, (tc, hc)))
    res["mix"].append(mel(ref, reader(m16)[:2]))
    parts = engines.roformer_separate(engines.VOCALS, np.stack([mix, mix]).astype(np.float32))
    vk = next((k for k in parts if "vocal" in k.lower() and k != "rest"), None)
    sep = parts[vk].mean(0) if vk else mix
    s16 = resample(sep[None], 16000, 44100)[0]
    td, hd, md, ld = reader(s16)
    res["dekupaj"].append(mel(ref, (td, hd)))
    res["pyin_clean"].append(mel(ref, pyin(y16)))
    res["pyin_mix"].append(mel(ref, pyin(m16)))
    if nref:
        notes_dk["clean"].append(note_f(nref, v3._notes(mc, lc, 0.01)))
        notes_dk["dekupaj"].append(note_f(nref, v3._notes(md, ld, 0.01)))
        sf.write(TMP / f"{w.stem}_clean.wav", y, 44100); sf.write(TMP / f"{w.stem}_sep.wav", sep, 44100)
        refs_all[w.stem] = [r.tolist() for r in nref]
    log(i, w.stem, "RPA clean/mix/dekupaj", round(res["clean"][-1][0], 3), round(res["mix"][-1][0], 3), round(res["dekupaj"][-1][0], 3))
free_models()

# Basic Pitch on the same clean and separated voices (its own venv)
bp = {}
bp_py = Path(os.environ.get("DK_MIDI_PY") or ROOT / ".venv-midi" / "Scripts" / "python.exe")  # DK_MIDI_PY: another MIDI environment
script = TMP / "bp_run.py"
script.write_text('''import json, sys
from pathlib import Path
from basic_pitch.inference import predict
out = {}
for p in sorted(Path(sys.argv[1]).glob("*.wav")):
    _, _, ev = predict(str(p))
    out[p.stem] = [[float(e[0]), float(e[1]), int(e[2])] for e in ev]
Path(sys.argv[2]).write_text(json.dumps(out))
''', "utf-8")
try:
    subprocess.run([str(bp_py), "-X", "utf8", str(script), str(TMP), str(TMP / "bp.json")], check=True, timeout=1800)
    bpo = json.loads((TMP / "bp.json").read_text())
    for cond in ("clean", "sep"):
        bp[cond] = [note_f([np.array(r) for r in refs_all[s]], [[a, b, p, 0] for a, b, p in bpo.get(f"{s}_{cond}", [])]) for s in refs_all]
except Exception as e:  # noqa: BLE001
    log("basic pitch failed", str(e)[:200])

mean = {k: dict(zip(["RPA", "RCA", "OA", "VR", "VFA"], np.round(np.mean(v, 0), 3).tolist())) for k, v in res.items() if v}
notes = {f"dekupaj_{k}": dict(zip(["F_onset", "F_onset_offset"], np.round(np.mean(v, 0), 3).tolist())) for k, v in notes_dk.items() if v}
notes.update({f"basic_pitch_{'clean' if k == 'clean' else 'dekupaj_sep'}": dict(zip(["F_onset", "F_onset_offset"], np.round(np.mean(v, 0), 3).tolist())) for k, v in bp.items() if v})
OUT.write_text(json.dumps({"dataset": "vocadito v3 (CC BY 4.0), 40 excerpts; accompaniment: MUSDB18 test drums+bass+other at 0 dB",
                           "n": len(res["clean"]), "f0": mean, "notes": notes}, indent=1), "utf-8")
print(json.dumps({"f0": mean, "notes": notes}, indent=1))
