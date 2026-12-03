"""Exports from a fabricated project: the mix comes back exactly, stems add up, files are named after the project."""
import copy
import io
import json
import shutil
import warnings
import zipfile

import numpy as np
import pytest
import soundfile as sf

from conftest import make_project
from dekupaj import bwf, pipeline
from dekupaj import export as ex
from dekupaj.audio_io import read_wav

ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not on PATH")


def rows(pdir, ids):
    return sum(read_wav(pdir / f"rows/{i}.wav") for i in ids)


def mix_of(pdir, st):
    return read_wav(ex.export(pdir, pipeline.load(pdir), "mix", "wav32", st))


@ffmpeg
def test_mix_export_is_the_mix(film):
    assert float(np.abs(mix_of(film, {}) - read_wav(film / "mix.wav")).max()) < 1e-6


@ffmpeg
@pytest.mark.parametrize("st, ids, gain", [
    ({"rows": {"m_piano": {"mute": True}}}, ["d_spk1", "x_doors", "x_bed"], 1.0),
    ({"rows": {"m_piano": {"solo": True}}}, ["m_piano"], 1.0),
    ({"groups": {"effects": {"mute": True}}}, ["m_piano", "d_spk1"], 1.0),
    ({"groups": {"effects": {"solo": True}}}, ["x_doors", "x_bed"], 1.0),
    ({"rows": {"m_piano": {"solo": True, "volume": -6}}}, ["m_piano"], 10 ** (-6 / 20)),
], ids=["mute row", "solo row", "mute group", "solo group", "volume"])
def test_bench_state_is_what_gets_exported(film, st, ids, gain):
    assert float(np.abs(mix_of(film, st) - rows(film, ids) * gain).max()) < 1e-6


@ffmpeg
def test_stems_add_up_to_the_mix_and_carry_the_start_timecode(tmp_path):
    pdir = make_project(tmp_path, fps=25.0, tc="01:00:00:00")
    z = zipfile.ZipFile(ex.export(pdir, pipeline.load(pdir), "stems", "wav32", {}))
    wavs = [n for n in z.namelist() if n.endswith(".wav")]
    assert len(wavs) == 4
    total = sum(sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)[0].T for n in wavs)
    assert float(np.abs(total - read_wav(pdir / "mix.wav")).max()) < 1e-6
    z2 = zipfile.ZipFile(ex.export(pdir, pipeline.load(pdir), "stems", "wav", {}))
    (tmp_path / "s.wav").write_bytes(z2.read(wavs[0]))
    assert bwf.read_time_reference(tmp_path / "s.wav") == 3600 * 44100


@ffmpeg
@pytest.mark.parametrize("fmt", ["wav", "wav16", "flac", "aiff", "mp3", "m4a", "ogg"])
def test_delivery_formats(film, fmt):
    f = ex.export(film, pipeline.load(film), "mix", fmt, {})
    assert f.stat().st_size > 1000 and f.suffix == "." + {"wav16": "wav"}.get(fmt, fmt)


def test_unknown_kind_and_format_are_refused(film):
    p = pipeline.load(film)
    with pytest.raises(ValueError):
        ex.export(film, p, "../../x", "wav", {})
    with pytest.raises(ValueError):
        ex.export(film, p, "mix", "xyz", {})


def test_catalog_subtitles_cues(film):
    p = pipeline.load(film)
    cat = json.loads(ex.export(film, p, "catalog", "wav", {}, catalog_fmt="json").read_text("utf-8"))
    assert "DOORS · WOOD" in json.dumps(cat, ensure_ascii=False)
    assert "DOORS" in ex.export(film, p, "catalog", "wav", {}, catalog_fmt="csv").read_text("utf-8-sig")
    srt = ex.export(film, p, "subtitles", "wav", {}, sub_fmt="srt").read_text("utf-8")
    assert "00:00:01,000 --> 00:00:02,000" in srt and "Hello there, General." in srt
    vtt = ex.export(film, p, "subtitles", "wav", {}, sub_fmt="vtt").read_text("utf-8")
    assert vtt.startswith("WEBVTT") and "00:00:01.000 --> 00:00:02.000" in vtt
    assert ex.export(film, p, "cues", "wav", {}).read_text("utf-8-sig").count("\n") >= 2


@pytest.mark.parametrize("kind, kw, ext", [("catalog", {"catalog_fmt": "csv"}, ".csv"), ("catalog", {"catalog_fmt": "json"}, ".json"),
                                           ("subtitles", {"sub_fmt": "srt"}, ".srt"), ("subtitles", {"sub_fmt": "vtt"}, ".vtt")])
def test_a_dot_in_the_project_name_survives(tmp_path, kind, kw, ext):
    pdir = make_project(tmp_path, name="My.Film.2024.mov")
    f = ex.export(pdir, pipeline.load(pdir), kind, "wav", {}, **kw)
    assert f.name.startswith("My.Film.2024_") and f.name.endswith(ext)


@ffmpeg
def test_clips_one_file_per_named_sound(film):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # zipfile warns about duplicate names
        names = zipfile.ZipFile(ex.export(film, pipeline.load(film), "clips", "wav", {})).namelist()
    assert len(names) == len(set(names)) and sum(n.endswith(".wav") for n in names) == 3  # two door events, one line


@ffmpeg
@pytest.mark.xfail(strict=True, reason="export.py:299,374 match a row's items by row name: two rows with one name each get all of them")
def test_two_rows_with_the_same_name_do_not_export_each_clip_twice(film):
    p = copy.deepcopy(pipeline.load(film))
    p["rows"][3]["name"] = "DOORS"  # the bed row, renamed like its neighbour
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        names = zipfile.ZipFile(ex.export(film, p, "clips", "wav", {})).namelist()
    assert len(names) == len(set(names))


# ------------------------------------------------------------------ timelines, read back with OpenTimelineIO
def timeline(tmp_path, fps, tc):
    otio = pytest.importorskip("opentimelineio")
    pdir = make_project(tmp_path, pid=f"p{fps}", fps=fps, tc=tc)
    z = zipfile.ZipFile(ex.export(pdir, pipeline.load(pdir), "timeline", "wav", {}))
    return otio, z, otio.adapters.read_from_string(z.read("Test_Film.otio").decode(), "otio_json")


@ffmpeg
def test_timeline_starts_at_the_source_timecode(tmp_path):
    otio, z, tl = timeline(tmp_path, 25.0, "01:00:00:00")
    assert otio.opentime.to_timecode(tl.global_start_time, 25.0) == "01:00:00:00"
    assert not [n for n in z.namelist() if "error" in n.lower()]
    assert {"Test_Film.otio", "Test_Film.aaf", "Test_Film.xml"} <= set(z.namelist())
    doors = next(t for t in tl.tracks if t.name == "DOORS")
    clips = [c for c in doors if isinstance(c, otio.schema.Clip)]
    assert len(clips) == 2 and clips[0].range_in_parent().start_time.to_seconds() == pytest.approx(0.5, abs=0.04)


@ffmpeg
def test_timeline_start_at_23_976(tmp_path):
    otio, z, tl = timeline(tmp_path, 23.976, "01:00:00:00")
    assert otio.opentime.to_timecode(tl.global_start_time, 23.976, drop_frame=False) == "01:00:00:00"


@pytest.mark.parametrize("fps, tc, at, shows", [(23.976, "01:00:00:00", 3603.6, "02:00:00:00"), (29.97, "01:00:00:00", 3603.6, "02:00:00:00"),
                                                (29.97, "01:00:00;00", 3600.0, "02:00:00;00"), (25.0, "10:00:00:00", 3600.0, "11:00:00:00")])
def test_the_catalog_keeps_time_an_hour_in(tmp_path, fps, tc, at, shows):
    """An hour of picture later the catalog still reads the picture's own timecode (it used to run 3.6 s ahead at 23.976)."""
    pdir = make_project(tmp_path, pid=f"p{fps}", fps=fps, tc=tc)
    p = copy.deepcopy(pipeline.load(pdir))
    p["events"][0].update(t0=at, t1=at + 1.0)
    cat = json.loads(ex.export(pdir, p, "catalog", "wav", {}, catalog_fmt="json").read_text("utf-8"))
    assert cat["timecode_start"] == tc
    assert f"| {shows} |" in ex.export(pdir, p, "catalog", "wav", {}, catalog_fmt="md").read_text("utf-8")  # the table of sounds
