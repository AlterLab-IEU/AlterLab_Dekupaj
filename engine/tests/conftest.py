"""Shared fixtures: synthetic audio and fabricated project folders. No network, no models, no GPU.

Run `pytest engine/tests` (what it needs: engine/tests/requirements.txt). DEKUPAJ_ENGINE=<dir> points the tests at
another copy of the engine.
"""
from __future__ import annotations

import functools
import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ENGINE = Path(os.environ.get("DEKUPAJ_ENGINE") or Path(__file__).resolve().parents[1])
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
os.environ.setdefault("DEKUPAJ_DEVICE", "cpu")  # no trial run on a GPU the runner does not have

SR = 44100


def sine(freq: float, seconds: float, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def noise(seconds: float, amp: float = 0.1, seed: int = 0, sr: int = SR) -> np.ndarray:
    return (amp * np.random.default_rng(seed).standard_normal(int(seconds * sr))).astype(np.float32)


def sweep(f0: float, f1: float, seconds: float, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    ph = 2 * np.pi * f0 * seconds / np.log(f1 / f0) * (np.exp(t / seconds * np.log(f1 / f0)) - 1)
    return (amp * np.sin(ph)).astype(np.float32)


def stereo(x: np.ndarray, pan: float = 0.0) -> np.ndarray:
    return np.stack([x * (1 - max(0.0, pan)), x * (1 + min(0.0, pan))]).astype(np.float32)


def burst(n: int, t0: float, t1: float, x: np.ndarray) -> np.ndarray:
    out = np.zeros(n, np.float32)
    a, b = int(t0 * SR), min(n, int(t1 * SR))
    out[a:b] = x[: b - a]
    return out


def _row(rid: str, group: str, name: str, audio: np.ndarray, items=None, **extra) -> tuple[dict, np.ndarray]:
    from dekupaj.audio_io import peaks, rms_db

    return ({"id": rid, "group": group, "name": name, "file": f"rows/{rid}.wav", "preview": f"preview/{rid}.flac",
             "peaks": peaks(audio, 300), "level": round(rms_db(audio), 1), "items": list(items or []), **extra}, audio)


def make_project(root: Path, pid: str = "20260101-000000-abc123", *, mode: str = "film", seconds: float = 4.0,
                 fps: float = 25.0, tc: str = "00:00:00:00", name: str = "Test Film.mov", status: str = "ready") -> Path:
    """A finished project as pipeline.run would leave it: mix.wav, rows/*.wav, preview/*.flac, project.json.
    The rows add up to the mix exactly."""
    from dekupaj import pipeline
    from dekupaj.audio_io import peaks, write_preview, write_wav

    pdir = root / pid
    (pdir / "rows").mkdir(parents=True)
    (pdir / "preview").mkdir()
    n = int(seconds * SR)
    if mode == "film":
        rows = [
            _row("m_piano", "music", "PIANO", stereo(sine(220, seconds, 0.2)), kind="instrument", stem="piano"),
            _row("d_spk1", "dialogue", "MALE VOICE 1", stereo(burst(n, 1.0, 2.0, sine(150, 1.0, 0.3))), ["l0001"], kind="speaker", speaker="spk1"),
            _row("x_doors", "effects", "DOORS", stereo(burst(n, 0.5, 1.0, noise(0.5, 0.2, 1)), 0.5), ["e0001", "e0002"], kind="category"),
            _row("x_bed", "effects", "EFFECTS · BED", stereo(noise(seconds, 0.01, 2)), kind="bed"),
        ]
        groups = [{"id": "music", "name": "MUSIC"}, {"id": "dialogue", "name": "DIALOGUE"}, {"id": "effects", "name": "EFFECTS"}]
        events = [
            {"id": "e0001", "t0": 0.5, "t1": 0.75, "name": "DOORS · WOOD", "catid": "DOORWood", "category": "DOORS", "status": "ok",
             "guesses": ["DOORS · WOOD"], "guess_ids": ["DOORWood"], "votes": {}, "vocal": False, "group": "effects", "row": "x_doors"},
            {"id": "e0002", "t0": 0.75, "t1": 1.0, "name": "UNSURE", "catid": "DOORWood", "category": "DOORS", "status": "unsure",
             "guesses": ["DOORS · WOOD", "DOORS · METAL"], "guess_ids": ["DOORWood", "DOORMetl"], "votes": {}, "vocal": False,
             "group": "effects", "row": "x_doors"},
        ]
        lines = [{"id": "l0001", "t0": 1.0, "t1": 2.0, "speaker": "spk1", "text": "Hello there, General.", "row": "d_spk1",
                  "words": [{"w": "Hello", "t0": 1.0, "t1": 1.3}, {"w": "there,", "t0": 1.3, "t1": 1.6}, {"w": "General.", "t0": 1.6, "t1": 2.0}]}]
        speakers = [{"id": "spk1", "name": "MALE VOICE 1", "f0": 120.0, "turns": [[1.0, 2.0]]}]
        extra = {"cues": [{"id": "c001", "t0": 0.0, "t1": round(seconds, 3)}]}
    else:
        rows = [
            _row("v_lead", "vocals", "LEAD VOCAL", stereo(burst(n, 1.0, 3.0, sine(440, 2.0, 0.2))), ["l0001"], kind="lead"),
            _row("i_kick", "drums", "KICK", stereo(sum(burst(n, t, t + 0.05, sine(60, 0.05, 0.6)) for t in np.arange(0.0, seconds - 0.1, 0.5))), stem="kick"),
            _row("i_bass", "bass", "BASS", stereo(sine(55, seconds, 0.2)), stem="bass"),
            _row("i_piano", "keys", "PIANO", stereo(sine(261.63, seconds, 0.1) + sine(329.63, seconds, 0.1) + sine(392.0, seconds, 0.1)), stem="piano"),
        ]
        groups = [{"id": "vocals", "name": "VOCALS"}, {"id": "drums", "name": "DRUMS"}, {"id": "bass", "name": "BASS"}, {"id": "keys", "name": "KEYS"}]
        events = []
        lines = [{"id": "l0001", "t0": 1.0, "t1": 3.0, "speaker": "v1", "text": "la la la", "row": "v_lead",
                  "words": [{"w": "la", "t0": 1.0, "t1": 1.5}, {"w": "la", "t0": 1.5, "t1": 2.0}, {"w": "la", "t0": 2.0, "t1": 3.0}]}]
        speakers = [{"id": "v1", "name": "LEAD VOCAL", "f0": 440.0, "turns": [[1.0, 3.0]]}]
        extra = {"cues": [{"id": "c001", "t0": 0.0, "t1": round(seconds, 3)}], "music": {"bpm": 120.0, "key": "C major", "beats": []}}
    mix = np.sum([a for _, a in rows], axis=0).astype(np.float32)
    write_wav(pdir / "mix.wav", mix)
    write_preview(pdir / "preview" / "mix.flac", mix)
    for r, a in rows:
        write_wav(pdir / r["file"], a)
        write_preview(pdir / r["preview"], a)
    p = {"id": pid, "name": name, "source": "source" + Path(name).suffix.lower(), "created": time.time(), "status": status,
         "stage": "Ready", "progress": 1.0, "duration": round(seconds, 3), "has_video": False,
         "picture_info": {"fps": fps, "tc_start": tc}, "mix": {"preview": "preview/mix.flac", "peaks": peaks(mix, 300)},
         "mode": mode, "rows": [r for r, _ in rows], "events": events, "lines": lines, "words": [w for l in lines for w in l["words"]],
         "speakers": speakers, "overlaps": [], "groups": groups, "settings": {}, **extra}
    pipeline.save(pdir, p)
    return pdir


@pytest.fixture
def film(tmp_path: Path) -> Path:
    return make_project(tmp_path, mode="film")


@pytest.fixture
def song(tmp_path: Path) -> Path:
    return make_project(tmp_path, pid="20260101-000001-def456", mode="song", name="Test Song.wav")


def load(pdir: Path) -> dict:
    return json.loads((pdir / "project.json").read_text("utf-8"))


@pytest.fixture
def bench(tmp_path: Path, monkeypatch):
    """(server module, TestClient) over an empty projects folder and library. No worker thread runs.
    server.py only answers a local Host (dekupaj/localonly.py), hence the base_url."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import server
    from dekupaj.library import Library

    (tmp_path / "projects").mkdir()
    monkeypatch.setattr(server, "PROJECTS", tmp_path / "projects")
    monkeypatch.setattr(server, "library", Library(tmp_path / "library"))
    return server, TestClient(server.app, base_url="http://127.0.0.1:8790", raise_server_exceptions=False)


@pytest.fixture
def live(tmp_path: Path, monkeypatch):
    """(server module, URL): the real engine API listening on this machine, over an empty projects folder and library.
    No worker thread runs, so nothing is ever split; the bench in a browser talks to it as it does in the app."""
    pytest.importorskip("fastapi")
    import socket

    import uvicorn

    import server
    from dekupaj.library import Library

    (tmp_path / "projects").mkdir()
    monkeypatch.setattr(server, "PROJECTS", tmp_path / "projects")
    monkeypatch.setattr(server, "library", Library(tmp_path / "library"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(200):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started, "the engine did not start"
    yield server, f"http://127.0.0.1:{port}/"
    srv.should_exit = True
    t.join(10)


# ------------------------------------------------------------------ the bench page in Chromium, with no engine behind it
class _Web(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_error(self, code, message=None, explain=None):  # no engine: the page's API calls get an empty JSON 404
        self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


@pytest.fixture(scope="module")
def url():
    """engine/web served as static files."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Web, directory=str(ENGINE / "web")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()


@pytest.fixture(scope="module")
def browser():
    """Chromium through Playwright (pip install playwright && playwright install chromium).
    DEKUPAJ_CHROMIUM=<path> uses an existing Chromium instead of Playwright's own.
    One per module, not per session: Playwright keeps an event loop running, and other tests call asyncio.run()."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as pw:
        br = pw.chromium.launch(executable_path=os.environ.get("DEKUPAJ_CHROMIUM") or None)
        yield br
        br.close()
