"""Broadcast WAV: the chunks a DAW reads (bext TimeReference, iXML) and the timecode arithmetic."""
import io
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import soundfile as sf

from conftest import SR, sine, stereo
from dekupaj import bwf


def chunks(raw: bytes) -> dict[bytes, bytes]:
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    assert struct.unpack("<I", raw[4:8])[0] == len(raw) - 8, "RIFF size"
    out, pos = {}, 12
    while pos < len(raw):
        cid, n = struct.unpack("<4sI", raw[pos:pos + 8])
        out[cid] = raw[pos + 8:pos + 8 + n]
        pos += 8 + n + (n & 1)
    assert pos == len(raw), "chunks are word aligned and fill the file"
    return out


@pytest.mark.parametrize("sr, ch, n", [(44100, 2, 4410), (48000, 2, 4801), (44100, 1, 333), (44100, 2, 0)])
def test_round_trip(tmp_path, sr, ch, n):
    x = np.stack([sine(440, 1.0)[:n]] * ch) if n else np.zeros((ch, 0), np.float32)
    f = bwf.write_bwf(tmp_path / "a.wav", x, sr, start_seconds=3600.0, fps=25.0, project="Film", scene="e0001", track="DOORS", note="n")
    c = chunks(f.read_bytes())
    assert list(c)[:2] == [b"fmt ", b"bext"] and list(c)[-1] == b"data" and b"iXML" in c
    assert len(c[b"bext"]) >= 602 and c[b"bext"][:5] == b"DOORS"
    assert bwf.read_time_reference(f) == 3600 * sr
    y, sr2 = sf.read(io.BytesIO(f.read_bytes()), dtype="float32", always_2d=True)
    assert sr2 == sr and y.shape == (n, ch)
    assert n == 0 or float(np.abs(y.T - x).max()) < 2 ** -22  # 24 bit


def test_time_reference_past_32_bits(tmp_path):
    f = bwf.write_bwf(tmp_path / "a.wav", stereo(sine(440, 0.1)), SR, start_seconds=30 * 3600.0, fps=25.0, project="p", scene="s", track="t")
    assert bwf.read_time_reference(f) == 30 * 3600 * SR > 2 ** 32


def test_ixml_is_xml_and_agrees_with_bext(tmp_path):
    f = bwf.write_bwf(tmp_path / "a.wav", stereo(sine(440, 0.1)), SR, start_seconds=10.0, fps=25.0,
                      project="Tom & Jerry <1>", scene="s", track="KAPI ÇARPMASI", note='"x"')
    root = ET.fromstring(chunks(f.read_bytes())[b"iXML"].decode("utf-8"))
    assert root.findtext("PROJECT") == "Tom & Jerry <1>" and root.findtext("TRACK_LIST/TRACK/NAME") == "KAPI ÇARPMASI"
    assert int(root.findtext("SPEED/TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO")) == 10 * SR == bwf.read_time_reference(f)
    assert root.findtext("SPEED/TIMECODE_RATE") == "25/1"


@pytest.mark.parametrize("fps", [24.0, 25.0, 30.0, 50.0])
def test_timecode_at_whole_frame_rates(fps):
    assert bwf.seconds_to_tc(3600.0, fps) == "01:00:00:00"
    assert bwf.seconds_to_tc(1.0 + 1 / fps, fps) == "00:00:01:01"
    for tc in ("00:00:00:00", "01:02:03:04", "23:59:59:23"):
        assert bwf.seconds_to_tc(bwf.tc_to_seconds(tc, fps), fps) == tc
    assert bwf.tc_to_seconds("10:00", fps) == 10.0 and bwf.tc_to_seconds("01;00;00;00", fps) == 3600.0


@pytest.mark.parametrize("fps, seconds, tc", [(23.976, 1000.0, "00:16:39:00"), (29.97, 600.0, "00:09:59:12"), (23.976, 3603.6, "01:00:00:00")])
def test_timecode_at_fractional_frame_rates(fps, seconds, tc):
    """Non-drop timecode counts frames: frame number = seconds * real rate, labelled at the nominal rate."""
    assert bwf.seconds_to_tc(seconds, fps) == tc
    assert bwf.tc_to_seconds(tc, fps) == pytest.approx(seconds, abs=0.5 / fps)


@pytest.mark.parametrize("fps, tc, frames", [(29.97, "00:00:59;29", 1799), (29.97, "00:01:00;02", 1800), (29.97, "00:10:00;00", 17982),
                                             (29.97, "01:00:00;00", 107892), (59.94, "00:01:00;04", 3600), (59.94, "00:10:00;00", 35964)])
def test_drop_frame_timecode(fps, tc, frames):
    """A ';' at 29.97 or 59.94 is drop-frame: frame numbers are skipped so the clock keeps up with the wall clock."""
    real = round(fps) * 1000 / 1001
    assert bwf.is_drop(tc, fps)
    assert bwf.tc_to_seconds(tc, fps) == pytest.approx(frames / real, abs=1e-9)
    assert bwf.seconds_to_tc(frames / real, fps, drop=True) == tc


def test_drop_frame_keeps_wall_clock_time_and_never_shows_a_skipped_number():
    assert abs(bwf.tc_to_seconds("01:00:00;00", 29.97) - 3600.0) < 0.01  # non-drop would be 3603.6
    real = 30000 / 1001
    for n in range(0, 40000):  # past two ten-minute marks
        tc = bwf.seconds_to_tc(n / real, 29.97, drop=True)
        h, m, s, f = (int(x) for x in tc.replace(";", ":").split(":"))
        assert not (s == 0 and f < 2 and m % 10), tc
        assert round(bwf.tc_to_seconds(tc, 29.97) * real) == n, tc


def test_a_semicolon_is_only_drop_frame_at_29_97_and_59_94():
    assert not bwf.is_drop("01:00:00;00", 30.0) and not bwf.is_drop("01:00:00;00", 23.976) and not bwf.is_drop("01:00:00:00", 29.97)
    assert bwf.tc_to_seconds("01:00:00;00", 23.976) == pytest.approx(3603.6)


@pytest.mark.parametrize("tc", ["", "abc", "01:xx:00:00", None])
def test_a_timecode_that_cannot_be_read_is_midnight(tc):
    assert bwf.tc_to_seconds(tc, 25.0) == 0.0


def test_a_23_976_file_is_stamped_where_a_23_976_session_expects_it(tmp_path):
    """01:00:00:00 at 23.976 is 86400 frames of 2002 samples (48 kHz): the bext TimeReference a DAW spots the file by."""
    start = bwf.tc_to_seconds("01:00:00:00", 23.976)
    f = bwf.write_bwf(tmp_path / "a.wav", stereo(sine(440, 0.1)), 48000, start_seconds=start, fps=23.976, project="p", scene="s", track="t")
    assert bwf.read_time_reference(f) == 86400 * 2002
    speed = ET.fromstring(chunks(f.read_bytes())[b"iXML"].decode("utf-8")).find("SPEED")
    assert speed.findtext("TIMECODE_RATE") == "24000/1001" and speed.findtext("TIMECODE_FLAG") == "NDF"
    f = bwf.write_bwf(tmp_path / "b.wav", stereo(sine(440, 0.1)), 48000, start_seconds=0.0, fps=29.97, project="p", scene="s", track="t", drop=True)
    speed = ET.fromstring(chunks(f.read_bytes())[b"iXML"].decode("utf-8")).find("SPEED")
    assert speed.findtext("TIMECODE_RATE") == "30000/1001" and speed.findtext("TIMECODE_FLAG") == "DF"
