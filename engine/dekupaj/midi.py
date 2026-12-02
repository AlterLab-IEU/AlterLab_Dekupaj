"""MIDI export. Pitched rows are transcribed with Spotify's Basic Pitch (Apache-2.0, runs on this machine through ONNX in
its own small environment, .venv-midi); drum rows become General MIDI hits (kick 36, snare 38, hi-hat 42, toms 47,
cymbals 49) from their onsets. One .mid per row plus one multitrack .mid at the song's tempo, zipped."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio_io import read_wav, resample, to_mono

ROOT = Path(__file__).resolve().parent.parent
WORKER = ROOT / "tools" / "midi_worker.py"


def midi_python() -> Path:
    for c in (ROOT / ".venv-midi" / "Scripts" / "python.exe", ROOT / ".venv-midi" / "bin" / "python"):
        if c.exists():
            return c
    raise ValueError("MIDI needs the Basic Pitch environment: run tools/setup_midi (.ps1 on Windows, .sh on macOS) once")


# per family: Basic Pitch settings (thresholds, note length in ms, pitch range in Hz)
PARAMS = {
    "bass": {"onset_threshold": 0.5, "frame_threshold": 0.3, "minimum_note_length": 90, "minimum_frequency": 30, "maximum_frequency": 400},
    "vocals": {"onset_threshold": 0.6, "frame_threshold": 0.4, "minimum_note_length": 90, "minimum_frequency": 70, "maximum_frequency": 1400},
    "default": {"onset_threshold": 0.5, "frame_threshold": 0.3, "minimum_note_length": 60},
}


def plan(p: dict, st: dict) -> list[dict]:
    from .export import row_gain
    from .song import DRUM_NOTE, GM

    out = []
    for r in p["rows"]:
        if r["group"] in ("dialogue", "effects") or r.get("kind") == "room" or row_gain(p, st, r) == 0:
            continue
        stem = r.get("stem") or r["id"].split("_", 1)[-1].replace("_", "-")
        drum = r["group"] == "drums" or stem in DRUM_NOTE
        fam = r["group"] if r["group"] in PARAMS else "default"
        out.append({"id": r["id"], "name": r["name"], "drum": drum, "note": DRUM_NOTE.get(stem.removeprefix("other "), 49) if drum else None,
                     "program": GM.get(stem.removeprefix("other "), 53 if r["group"] == "vocals" else 0), "params": PARAMS[fam]})
    return out


def export_midi(pdir: Path, p: dict, st: dict, zpath: Path) -> Path:
    tracks = plan(p, st)
    if not tracks:
        raise ValueError("no music rows to transcribe (all muted?)")
    bpm = float((p.get("music") or {}).get("bpm") or 120.0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for t in tracks:
            x = read_wav(pdir / f"rows/{t['id']}.wav")
            y = resample(to_mono(x)[None], 22050)[0]
            peak = float(np.max(np.abs(y)) or 1.0)
            t["wav"] = str(td / f"{t['id']}.wav")
            sf.write(t["wav"], (y / peak * 0.9).astype(np.float32), 22050, subtype="FLOAT")
            t["out"] = str(td / f"{t['id']}.mid")
        for t in tracks:  # sung rows: notes from the pitch curve (torchcrepe) — Basic Pitch splits vibrato into many notes
            r = next((r for r in p["rows"] if r["id"] == t["id"]), None)
            if r is not None and r["group"] == "vocals" and r.get("kind") != "room":
                f = pdir / "preview" / f"pitch_{r['id']}.json"
                try:
                    if f.exists() and f.stat().st_mtime >= (pdir / r["file"]).stat().st_mtime:
                        pc = json.loads(f.read_text("utf-8"))
                    else:
                        from .v3 import vocal_pitch
                        pc = vocal_pitch(pdir, r)
                        f.write_text(json.dumps(pc), "utf-8")
                    t["notes"] = pc["notes"]
                except Exception as e:  # noqa: BLE001  — fall back to Basic Pitch
                    print("pitch notes unavailable:", e)
        job = {"bpm": bpm, "tracks": tracks, "multi": str(td / "multitrack.mid")}
        (td / "job.json").write_text(json.dumps(job), "utf-8")
        r = subprocess.run([str(midi_python()), "-I", str(WORKER), str(td / "job.json")], capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            raise ValueError("MIDI transcription failed: " + (r.stderr or r.stdout)[-600:])
        report = json.loads((td / "report.json").read_text("utf-8"))
        from .export import _safe

        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(job["multi"], f"{_safe(Path(p['name']).stem)}_multitrack.mid")
            for i, t in enumerate(tracks, 1):
                if Path(t["out"]).exists():
                    z.write(t["out"], f"{i:02d}_{_safe(t['name'])}.mid")
            z.writestr("README.txt", f"DEKUPAJ MIDI · tempo {bpm:g} BPM (from the song) · key {(p.get('music') or {}).get('key', '?')}\n"
                       "Sung rows: notes from the pitch curve (torchcrepe, MIT). Other pitched rows: Basic Pitch (Spotify, Apache-2.0).\n"
                       "Drums: onsets mapped to General MIDI, channel 10.\n"
                       "Notes per track:\n" + "\n".join(f"  {k}: {v}" for k, v in report.items()) + "\n")
    return zpath


if __name__ == "__main__":  # python -m dekupaj.midi <project dir>
    from . import pipeline

    d = Path(sys.argv[1])
    print(export_midi(d, pipeline.load(d), {}, d / "exports" / "midi_test.zip"))
