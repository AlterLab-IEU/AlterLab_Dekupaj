"""MIDI export, parsed back with mido. Basic Pitch (the polyphonic model) is not installed here: the worker runs with a
stub in its place, so only the paths that need no model run (a lead vocal from stored notes, drum hits from onsets)."""
import copy
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import pytest

mido = pytest.importorskip("mido")
pytest.importorskip("pretty_midi")
pytest.importorskip("librosa")

from dekupaj import export as ex  # noqa: E402
from dekupaj import midi, pipeline  # noqa: E402

WRAPPER = '''
import sys, types, runpy
bp = types.ModuleType("basic_pitch"); bp.ICASSP_2022_MODEL_PATH = "unused"
inf = types.ModuleType("basic_pitch.inference")
class Model:
    def __init__(self, path): pass
def predict(*a, **k): raise RuntimeError("Basic Pitch is not installed in this test")
inf.Model, inf.predict = Model, predict
sys.modules["basic_pitch"], sys.modules["basic_pitch.inference"] = bp, inf
runpy.run_path({worker!r}, run_name="__main__")
'''
ST = {"rows": {"i_bass": {"mute": True}, "i_piano": {"mute": True}}}  # the two rows that would need Basic Pitch


@pytest.fixture
def project(song, tmp_path, monkeypatch):
    wrapper = tmp_path / "worker_without_basic_pitch.py"
    wrapper.write_text(WRAPPER.format(worker=str(midi.WORKER)))
    monkeypatch.setattr(midi, "midi_python", lambda: Path(sys.executable))
    monkeypatch.setattr(midi, "WORKER", wrapper)
    notes = song / "preview" / "pitch_v_lead.json"
    notes.write_text(json.dumps({"hop": 0.01, "midi": [], "notes": [[1.0, 1.5, 69, 100], [1.5, 2.0, 71, 90], [2.0, 3.0, 72, 80]]}))
    os.utime(notes, (time.time() + 5, time.time() + 5))  # newer than the row it was read from
    return song, pipeline.load(song)


def parse(zpath):
    z = zipfile.ZipFile(zpath)
    out = {}
    for n in z.namelist():
        if n.endswith(".mid"):
            m = mido.MidiFile(file=io.BytesIO(z.read(n)))
            out[n] = (m, [(msg.channel, msg.note) for tr in m.tracks for msg in tr if msg.type == "note_on" and msg.velocity > 0],
                      [round(mido.tempo2bpm(msg.tempo), 1) for tr in m.tracks for msg in tr if msg.type == "set_tempo"])
    return out


def test_midi_files_parse_back_with_the_notes_that_went_in(project):
    song, p = project
    files = parse(ex.export(song, p, "midi", "wav", ST))
    assert len(files) >= 2
    notes = [n for _, ons, _ in files.values() for n in ons]
    assert {(0, 69), (0, 71), (0, 72)} <= set(notes), "the lead vocal's three notes"
    assert sum(1 for ch, note in notes if ch == 9 and note == 36) >= 6, "kick hits on the drum channel"
    assert all(tempo == [120.0] for _, _, tempo in files.values())


def test_a_row_name_outside_latin_1(project):
    song, p = project
    q = copy.deepcopy(p)
    q["rows"][0]["name"], q["rows"][1]["name"] = "ŞARKI SÖZÜ", "DAVUL · KİCK"
    assert parse(ex.export(song, q, "midi", "wav", ST))
