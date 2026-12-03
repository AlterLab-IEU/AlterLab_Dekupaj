"""Broadcast WAV (EBU Tech 3285): 24-bit PCM with a bext chunk (description, origin, timecode as TimeReference)
and an iXML chunk (project, scene, track name, timecode rate), so editors and DAWs spot it to time."""
from __future__ import annotations

import io
import struct
import time
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import soundfile as sf


def tc_rate(fps: float) -> tuple[float, int]:
    """(frames a second, frames counted per timecode second). 23.976 is 24000/1001 frames a second, counted in 24s."""
    fr = int(fps + 0.5) or 25  # halves round up, as in the bench (app.js)
    ntsc = fr * 1000 / 1001
    return (ntsc if abs(fps - ntsc) < 0.01 else float(fps) if fps > 0 else float(fr)), fr


def is_drop(tc: str, fps: float) -> bool:
    """Drop-frame timecode: written with a ';', and only at 29.97 and 59.94."""
    real, fr = tc_rate(fps)
    return ";" in str(tc) and real != fr and fr % 30 == 0


def tc_to_seconds(tc: str, fps: float) -> float:
    """Timecode counts frames, so the seconds are frames / the real rate: 01:00:00:00 at 23.976 is 3603.6 s."""
    real, fr = tc_rate(fps)
    try:
        parts = [int(x) for x in str(tc).replace(";", ":").split(":")]
    except ValueError:
        return 0.0
    while len(parts) < 4:
        parts.insert(0, 0)
    h, m, s, f = parts[-4:]
    frames = (h * 3600 + m * 60 + s) * fr + f
    if is_drop(tc, fps):  # 2 frame numbers are skipped each minute at 29.97 (4 at 59.94), except every tenth minute
        mins = h * 60 + m
        frames -= fr // 15 * (mins - mins // 10)
    return frames / real


def seconds_to_tc(t: float, fps: float, drop: bool = False) -> str:
    real, fr = tc_rate(fps)
    n, sep = int(t * real + 0.5), ":"
    if drop and real != fr and fr % 30 == 0:
        d = fr // 15
        tens, rest = divmod(n, fr * 600 - 9 * d)
        n += 9 * d * tens + (d * ((rest - d) // (fr * 60 - d)) if rest > d else 0)
        sep = ";"
    f, s = n % fr, n // fr
    return f"{s // 3600:02d}:{(s // 60) % 60:02d}:{s % 60:02d}{sep}{f:02d}"


def _chunk(cid: bytes, data: bytes) -> bytes:
    pad = b"\x00" if len(data) % 2 else b""
    return cid + struct.pack("<I", len(data)) + data + pad


def _bext(description: str, originator: str, ref: str, samples_since_midnight: int, sr: int) -> bytes:
    now = time.localtime()
    b = bytearray()
    b += description.encode("ascii", "replace")[:256].ljust(256, b"\x00")
    b += originator.encode("ascii", "replace")[:32].ljust(32, b"\x00")
    b += ref.encode("ascii", "replace")[:32].ljust(32, b"\x00")
    b += time.strftime("%Y-%m-%d", now).encode()
    b += time.strftime("%H:%M:%S", now).encode()
    b += struct.pack("<II", samples_since_midnight & 0xFFFFFFFF, samples_since_midnight >> 32)
    b += struct.pack("<H", 1)  # version 1: no loudness fields
    b += b"\x00" * 64  # UMID
    b += b"\x00" * 190  # loudness (unused in v1) + reserved
    b += f"A=PCM,F={sr},W=24,T=DEKUPAJ\r\n".encode()
    return bytes(b)


def _ixml(project: str, scene: str, track: str, fps: float, samples_since_midnight: int, sr: int, note: str, drop: bool = False) -> bytes:
    real, fr = tc_rate(fps)
    rate = f"{fr}/1" if real == fr else f"{fr * 1000}/1001" if abs(real - fr * 1000 / 1001) < 1e-9 else f"{int(round(fps * 1000))}/1000"
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><BWFXML><IXML_VERSION>1.61</IXML_VERSION>'
        f"<PROJECT>{escape(project)}</PROJECT><SCENE>{escape(scene)}</SCENE><TAKE>1</TAKE><NOTE>{escape(note)}</NOTE>"
        f"<SPEED><MASTER_SPEED>1/1</MASTER_SPEED><TIMECODE_RATE>{rate}</TIMECODE_RATE><TIMECODE_FLAG>{'DF' if drop else 'NDF'}</TIMECODE_FLAG>"
        f"<FILE_SAMPLE_RATE>{sr}</FILE_SAMPLE_RATE><AUDIO_BIT_DEPTH>24</AUDIO_BIT_DEPTH>"
        f"<TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_HI>{samples_since_midnight >> 32}</TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_HI>"
        f"<TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>{samples_since_midnight & 0xFFFFFFFF}</TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>"
        f"<TIMESTAMP_SAMPLE_RATE>{sr}</TIMESTAMP_SAMPLE_RATE></SPEED>"
        f"<TRACK_LIST><TRACK_COUNT>1</TRACK_COUNT><TRACK><CHANNEL_INDEX>1</CHANNEL_INDEX><INTERLEAVE_INDEX>1</INTERLEAVE_INDEX>"
        f"<NAME>{escape(track)}</NAME></TRACK></TRACK_LIST></BWFXML>"
    )
    return xml.encode("utf-8")


def write_bwf(path: Path, x: np.ndarray, sr: int, *, start_seconds: float, fps: float, project: str, scene: str, track: str, note: str = "",
              drop: bool = False) -> Path:
    """x: (ch, n) float. start_seconds = where this file starts on the source's timecode clock (seconds since midnight)."""
    buf = io.BytesIO()
    sf.write(buf, np.ascontiguousarray(np.clip(x, -1, 1).T), sr, format="WAV", subtype="PCM_24")
    raw = buf.getvalue()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    pos, chunks = 12, []
    while pos + 8 <= len(raw):
        cid, size = raw[pos : pos + 4], struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        chunks.append((cid, raw[pos + 8 : pos + 8 + size]))
        pos += 8 + size + (size % 2)
    ssm = int(round(start_seconds * sr))
    body = b""
    for cid, data in chunks:
        if cid == b"data":
            body += _chunk(b"bext", _bext(f"{track} - {note}"[:256], "DEKUPAJ AlterLab", scene[:32], ssm, sr))
            body += _chunk(b"iXML", _ixml(project, scene, track, fps, ssm, sr, note, drop))
        if cid not in (b"bext", b"iXML"):
            body += _chunk(cid, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body)
    return path


def read_time_reference(path: Path) -> int | None:
    """For tests: the bext TimeReference in samples, or None."""
    raw = Path(path).read_bytes()
    pos = 12
    while pos + 8 <= len(raw):
        cid, size = raw[pos : pos + 4], struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        if cid == b"bext":
            lo, hi = struct.unpack("<II", raw[pos + 8 + 338 : pos + 8 + 346])
            return lo + (hi << 32)
        pos += 8 + size + (size % 2)
    return None
