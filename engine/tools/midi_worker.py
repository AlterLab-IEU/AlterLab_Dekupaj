"""Runs inside .venv-midi (Basic Pitch + ONNX Runtime + pretty_midi + librosa).  python -I midi_worker.py job.json"""
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np


def midi_name(name: str) -> str:
    """A track name the MIDI writer can store: MIDI text is Latin-1. What does not fit loses its accent (Ş -> S, ı -> i)."""
    out = []
    for ch in name:
        try:
            ch.encode("latin-1")
            out.append(ch)
        except UnicodeEncodeError:
            out.append(unicodedata.normalize("NFKD", ch.replace("ı", "i")).encode("ascii", "ignore").decode() or "?")
    return "".join(out)


def drums(wav: str, note: int, name: str, bpm: float):
    import librosa
    import pretty_midi

    y, sr = librosa.load(wav, sr=22050, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    on = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=256, units="time", backtrack=False, delta=0.08, wait=2)
    inst = pretty_midi.Instrument(program=0, is_drum=True, name=name)
    if len(on) == 0:
        return inst
    win = int(0.03 * sr)
    pk = np.array([np.max(np.abs(y[int(t * sr): int(t * sr) + win])) if int(t * sr) < len(y) else 0 for t in on])
    db = 20 * np.log10(pk + 1e-9)
    keep = db > db.max() - 30
    for t, d in zip(on[keep], db[keep]):
        vel = int(np.clip(40 + 87 * (d - (db.max() - 30)) / 30, 1, 127))
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=note, start=float(t), end=float(t) + 0.1))
    return inst


def main(job_path: str) -> None:
    import pretty_midi
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict

    job = json.loads(Path(job_path).read_text("utf-8"))
    bpm = float(job["bpm"])
    model = Model(ICASSP_2022_MODEL_PATH)
    multi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    report = {}
    for t in job["tracks"]:
        t["name"] = midi_name(t["name"])
        if t.get("notes"):
            inst = pretty_midi.Instrument(program=int(t["program"]), name=t["name"])
            for s0, s1, pitch, vel in t["notes"]:
                inst.notes.append(pretty_midi.Note(velocity=int(vel), pitch=int(pitch), start=float(s0), end=float(s1)))
        elif t["drum"]:
            inst = drums(t["wav"], int(t["note"]), t["name"], bpm)
        else:
            _, pm, _ = predict(t["wav"], model, midi_tempo=bpm, **t["params"])
            inst = pretty_midi.Instrument(program=int(t["program"]), name=t["name"])
            for i in pm.instruments:
                inst.notes.extend(i.notes)
                inst.pitch_bends.extend(i.pitch_bends)
        one = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        one.instruments.append(inst)
        one.write(t["out"])
        multi.instruments.append(inst)
        report[t["name"]] = len(inst.notes)
        print(f"{t['name']}: {len(inst.notes)} notes", flush=True)
    multi.write(job["multi"])
    (Path(job_path).parent / "report.json").write_text(json.dumps(report), "utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
