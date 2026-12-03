"""The signal code that needs no model: audio I/O helpers, surround upmix, spectrogram and box cut, partition, event detection."""
import struct
import zlib

import numpy as np
import pytest
import soundfile as sf

from conftest import SR, burst, noise, sine, stereo, sweep
from dekupaj import audio_io as A
from dekupaj import events, spectral
from dekupaj import partition as pt
from dekupaj import upmix as um


# ------------------------------------------------------------------ audio_io
def test_wav_and_preview_round_trip(tmp_path):
    x = stereo(sine(440, 0.5))
    A.write_wav(tmp_path / "şarkı – 01 (ö).wav", x)
    assert float(np.abs(A.read_wav(tmp_path / "şarkı – 01 (ö).wav") - x).max()) == 0.0
    A.write_preview(tmp_path / "a.flac", x * 5)  # clipped, not wrapped
    y, sr = sf.read(str(tmp_path / "a.flac"), dtype="float32")
    assert sr == SR and float(np.abs(y).max()) <= 1.0


def test_peaks_envelope_crop():
    assert A.peaks(np.zeros((2, 0)), 10) == [0.0] * 10 and set(A.peaks(np.zeros((2, 100)), 5)) == {0.0}
    assert max(A.peaks(stereo(sine(440, 0.1)), 50)) == 1.0
    e = A.envelope(SR, [(0.25, 0.75)])
    assert e[0] == 0 and e[SR // 2] == 1 and e.max() == 1
    assert A.envelope(SR, [(0.7, 0.2)]).max() == 0 and A.envelope(SR, [(-5, 0.1), (0.9, 99)]).sum() > 0 and A.envelope(0, [(0, 1)]).shape == (0,)
    x = stereo(sine(440, 1.0))
    assert A.crop(x, 0.25, 0.5).shape == (2, SR // 4) and A.crop(x, 0.5, 0.25).shape[1] == 0 and A.crop(x, 5, 6).shape[1] == 0
    assert A.rms_db(np.zeros((2, 10))) < -100


def test_masked_stems_add_up_to_the_stereo_mix():
    e1, e2 = sine(440, 1.0), noise(1.0)
    mix = stereo(e1 + e2, 0.3)
    out = A.stereo_stems_from_mono(mix, [e1, e2])
    assert float(np.abs(sum(out) - mix).max()) < 1e-4
    assert A.rms_db(out[0] - mix) < A.rms_db(mix) - 6  # the tone went to the first stem


# ------------------------------------------------------------------ upmix
ROWS = [({"group": "dialogue", "name": "MALE VOICE 1", "kind": "speaker"}, stereo(sine(200, 1.0))),
        ({"group": "music", "name": "PIANO"}, stereo(sine(440, 1.0), 0.5)),
        ({"group": "effects", "name": "EFFECTS · BED", "kind": "bed"}, stereo(noise(1.0)))]


@pytest.mark.parametrize("layout, mask", [("5.1", 0x60F), ("7.1", 0x63F)])
def test_upmix_writes_a_multichannel_wav_that_folds_back_down(tmp_path, layout, mask):
    y, where = um.upmix(ROWS, "film", layout)
    nch = len(um.LAYOUTS[layout])
    assert y.shape == (nch, SR) and np.isfinite(y).all() and len(where) == len(ROWS)
    a, b = um.downmix(y, layout).ravel().astype(float), sum(r for _, r in ROWS).ravel().astype(float)
    assert a @ b / (np.linalg.norm(a) * np.linalg.norm(b)) > 0.9
    um.write_multichannel(tmp_path / "u.wav", y, layout)
    raw = (tmp_path / "u.wav").read_bytes()
    tag, ch = struct.unpack("<HH", raw[20:24])
    assert tag == 0xFFFE and ch == nch and struct.unpack("<I", raw[40:44])[0] == mask  # WAVE_FORMAT_EXTENSIBLE and its speaker mask
    assert struct.unpack("<I", raw[4:8])[0] == len(raw) - 8
    back, _ = sf.read(str(tmp_path / "u.wav"), dtype="float32", always_2d=True)
    names = um.LAYOUTS[layout]
    assert max(float(np.abs(back[:, i] - np.clip(y[names.index(c)], -1, 1)).max()) for i, c in enumerate(um.wav_order(layout))) < 1e-6


# ------------------------------------------------------------------ spectral
def png(b: bytes):
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", b[16:24])
    pos, idat = 8, b""
    while pos < len(b):
        n, typ = struct.unpack(">I4s", b[pos:pos + 8])
        data = b[pos + 8:pos + 8 + n]
        assert zlib.crc32(typ + data) & 0xFFFFFFFF == struct.unpack(">I", b[pos + 8 + n:pos + 12 + n])[0]
        idat += data if typ == b"IDAT" else b""
        pos += 12 + n
    return w, h, np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, w + 1)[:, 1:]


def test_spectrogram_png_shows_a_rising_sweep(tmp_path):
    A.write_wav(tmp_path / "sw.wav", stereo(sweep(50, 15000, 2.0)))
    w, h, img = png(spectral.picture(tmp_path / "sw.wav", tmp_path / "sw.png").read_bytes())
    hot = img.argmax(0)
    assert h == spectral.H and hot[2] > hot[w // 2] > hot[-3]  # low notes at the bottom


def test_box_cut_takes_the_band_and_leaves_the_rest():
    x = stereo(sine(300, 2.0) + sine(3000, 2.0))
    seg = spectral.cut_box(x, 0.5, 1.5, 200, 500)
    assert float(np.abs(seg + (x - seg) - x).max()) < 1e-6 and A.rms_db(seg[:, : SR // 4]) < -60
    S = np.abs(np.fft.rfft(seg[0, SR // 2 + 4410: SR + 4410] * np.hanning(SR // 2), SR))
    assert 20 * np.log10(S[300] / (S[3000] + 1e-12)) > 40


# ------------------------------------------------------------------ partition
def test_partition_adds_up_to_its_input():
    n = 3 * SR
    a, b, c = stereo(sine(220, 3.0)), stereo(burst(n, 0.5, 2.5, noise(2.0, 0.2, 5))), stereo(sine(2000, 3.0, 0.05))
    mix = a + b + c
    out, _ = pt.partition(mix, {"piano": a, "kick": b, "vocal": c, "organ": a * 0.99}, {"keys": ["piano", "organ"], "drums": ["kick", "snare"]}, log=lambda s: None)
    assert float(np.abs(sum(out.values()) - mix).max()) < 1e-4
    assert A.rms_db(out["kick"] - b) < A.rms_db(b) - 10
    only, _ = pt.partition(mix, {}, {"keys": ["piano"]}, log=lambda s: None)
    assert float(np.abs(sum(only.values()) - mix).max()) < 1e-6


# ------------------------------------------------------------------ events
def test_events_are_found_in_order_inside_the_file():
    fx = (0.0005 * np.random.default_rng(1).standard_normal(10 * SR)).astype(np.float32)
    fx[SR: int(1.3 * SR)] += noise(0.3, 0.3, 2)
    fx[4 * SR: int(4.05 * SR)] += noise(0.05, 0.3, 3)
    fx[6 * SR: 9 * SR] += sine(300, 3.0, 0.2)
    ev = events.detect_events(fx)
    assert len(ev) >= 3 and any(abs(a - 1.0) < 0.15 for a, _ in ev) and any(abs(a - 4.0) < 0.15 for a, _ in ev)
    assert all(0 <= a < b <= 10.0 + 1e-6 for a, b in ev) and all(ev[i][1] <= ev[i + 1][0] + 1e-9 for i in range(len(ev) - 1))
    assert events.detect_events(np.zeros(0, np.float32)) == [] and events.detect_events(np.zeros(5 * SR, np.float32)) == []


def test_event_detection_fuzz():
    rng = np.random.default_rng(7)
    for _ in range(25):
        d = float(rng.uniform(0.1, 6))
        y = (rng.standard_normal(int(d * SR)) * rng.uniform(0.001, 0.5)).astype(np.float32)
        y *= np.repeat(rng.random(int(d * 4) + 1) > 0.5, SR // 4)[: y.size]
        ev = events.detect_events(y)
        assert all(0 <= a < b <= d + 1e-6 for a, b in ev) and all(ev[i][1] <= ev[i + 1][0] + 1e-9 for i in range(len(ev) - 1))
