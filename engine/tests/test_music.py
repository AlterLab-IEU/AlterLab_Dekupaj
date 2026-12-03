"""Tempo, key, chords and the practice stretch: librosa and Signalsmith only, no model."""
import numpy as np
import pytest

from conftest import SR, make_project, noise, sine, stereo

librosa = pytest.importorskip("librosa")

from dekupaj import pipeline, practice  # noqa: E402
from dekupaj.audio_io import resample, write_wav  # noqa: E402
from dekupaj.v3 import estimate_bpm  # noqa: E402


def clicks(seconds: float, bpm: float = 120.0) -> np.ndarray:
    n, step = int(seconds * SR), 60.0 / bpm
    d = np.zeros(n, np.float32)
    for k in range(int(seconds / step)):
        a, x = int(k * step * SR), noise(0.03, 0.5, k)
        d[a:a + len(x)] += x[: n - a]
    return d


def tempo_of(seconds: float, bpm: float) -> float:
    env = librosa.onset.onset_strength(y=resample(clicks(seconds, bpm)[None], 22050)[0], sr=22050, hop_length=256)
    return estimate_bpm(env.astype(float), 22050 / 256)


@pytest.mark.parametrize("bpm", [90.0, 120.0, 140.0])
def test_tempo_of_a_click_track(bpm):
    assert tempo_of(30.0, bpm) == pytest.approx(bpm, abs=0.5)


@pytest.mark.parametrize("seconds, bpm", [(8.0, 120.0), (4.0, 128.0), (7.0, 140.0), (10.5, 90.0)])
def test_tempo_of_a_short_clip(seconds, bpm):
    assert 40.0 <= tempo_of(seconds, bpm) <= 250.0


def test_tempo_and_key_of_a_c_major_loop():
    from dekupaj.song import tempo_and_key

    m = tempo_and_key(stereo(clicks(20.0)), stereo(sine(261.63, 20.0) + sine(329.63, 20.0) + sine(392.0, 20.0)))
    assert m["bpm"] == pytest.approx(120.0, abs=0.5) and m["key"] == "C major" and len(m["beats"]) > 30


def test_key_confidence_is_a_number_when_nothing_is_pitched():
    from dekupaj.song import tempo_and_key

    m = tempo_and_key(stereo(clicks(20.0)), np.zeros((2, 20 * SR), np.float32))
    assert np.isfinite(m["key_confidence"])


# ------------------------------------------------------------------ practice
@pytest.fixture(scope="module")
def dm_song(tmp_path_factory):
    """Eight bars at 120 BPM, one chord a bar: Dm, Bb, F, C; a click on every beat."""
    bars, beat = 8, 0.5
    seconds = bars * 4 * beat
    n = int(seconds * SR)
    pdir = make_project(tmp_path_factory.mktemp("dm"), mode="song", seconds=seconds, name="Dm.wav")
    prog = [(293.66, 349.23, 440.0), (233.08, 293.66, 349.23), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0)]
    roots = [73.42, 58.27, 87.31, 65.41]
    fit = lambda z: np.pad(z, (0, max(0, n - z.size)))[:n].astype(np.float32)  # noqa: E731
    keys = fit(np.concatenate([sum(sine(f, 4 * beat, 0.12) for f in prog[b % 4]) for b in range(bars)]))
    bass = fit(np.concatenate([sine(roots[b % 4], 4 * beat, 0.25) for b in range(bars)]))
    audio = {"i_kick": stereo(clicks(seconds)), "i_piano": stereo(keys), "i_bass": stereo(bass), "v_lead": np.zeros((2, n), np.float32)}
    for rid, a in audio.items():
        write_wav(pdir / f"rows/{rid}.wav", a)
    write_wav(pdir / "mix.wav", sum(audio.values()))
    return pdir


def chords(pdir, key):
    p = pipeline.load(pdir)
    p["music"] = {"bpm": 120.0, "key": key}
    info = practice.analyse(pdir, p)
    return info, [c["name"] for c in info["chords"]]


def test_chords_of_a_four_chord_song(dm_song):
    info, names = chords(dm_song, "F major")
    assert info["bpm"] == pytest.approx(120.0, abs=0.5)
    assert names[:4] == ["Dm", "B♭", "F", "C"]


@pytest.mark.xfail(strict=True, reason="practice.py:78 compares key.split(' ')[0] (the note alone) with 'D minor' / 'G minor', which can "
                                       "never match: flat minor keys spell B♭ as A♯")
@pytest.mark.parametrize("key", ["D minor", "G minor"])
def test_flat_minor_keys_spell_their_chords_with_flats(dm_song, key):
    assert "B♭" in chords(dm_song, key)[1]


def test_stretch_changes_length_or_pitch_and_nothing_else():
    pytest.importorskip("python_stretch")
    x = stereo(sine(440, 2.0))
    assert practice.stretch(x, 1.0, 0.0) is x
    for rate in (0.5, 0.8, 1.25, 2.0):
        y = practice.stretch(x, rate)
        assert y.dtype == np.float32 and np.isfinite(y).all() and abs(y.shape[1] - x.shape[1] / rate) <= 1
    up = practice.stretch(x, 1.0, 12.0)
    assert up.shape == x.shape and int(np.argmax(np.abs(np.fft.rfft(up[0, SR // 2: SR // 2 + SR])))) == pytest.approx(880, abs=2)
