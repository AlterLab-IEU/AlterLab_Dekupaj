"""The HTTP API over a fabricated projects folder (no worker thread, no models).

`bench` in conftest.py points server.PROJECTS / server.library at tmp_path; LocalOnly wants a local Host header,
so the TestClient is created with base_url="http://127.0.0.1:8790"."""
import json

import numpy as np
import pytest

from conftest import load, make_project
from dekupaj.audio_io import read_wav


def rows_minus_mix(pdir) -> float:
    return float(np.abs(sum(read_wav(pdir / r["file"]) for r in load(pdir)["rows"]) - read_wav(pdir / "mix.wav")).max())


def test_read_only_endpoints(bench):
    server, c = bench
    film = make_project(server.PROJECTS)
    assert c.get("/api/ping").status_code == 200
    assert [p["id"] for p in c.get("/api/projects").json()] == [film.name]
    p = c.get(f"/api/projects/{film.name}").json()
    assert p["status"] == "ready" and len(p["rows"]) == 4
    assert c.get("/api/projects/nope").status_code == 404
    assert len(c.get("/api/ucs").json()) > 50
    assert c.get("/api/library").status_code == 200
    assert "<html" in c.get("/").text.lower()
    assert c.get(f"/files/{film.name}/preview/mix.flac").content[:4] == b"fLaC"
    assert c.get(f"/api/projects/{film.name}/spec/m_piano.png").content[:8] == b"\x89PNG\r\n\x1a\n"
    assert c.get(f"/api/projects/{film.name}/spec/nope.png").status_code == 404
    hits = c.get(f"/api/projects/{film.name}/search", params={"q": "hello general"}).json()
    assert "l0001" in json.dumps(hits)


def test_every_page_the_bench_loads_is_served(bench):
    """index.html's own scripts and styles answer 200 (a renamed or missing file would ship a blank bench)."""
    import re

    server, c = bench
    html = c.get("/").text
    assets = re.findall(r'(?:src|href)="([^"#:]+?\.(?:js|css|mjs)(?:\?[^"]*)?)"', html)
    assert len(assets) >= 8
    for a in assets:
        assert c.get("/" + a.lstrip("/")).status_code == 200, a


def test_a_host_that_is_not_this_machine_is_refused(bench):
    server, c = bench
    assert c.get("/api/ping", headers={"host": "testserver"}).status_code == 403


def test_files_cannot_leave_the_project(bench):
    server, c = bench
    film = make_project(server.PROJECTS)
    song = make_project(server.PROJECTS, pid="20260101-000001-def456", mode="song")
    for path in (f"/files/{film.name}/%2e%2e/{song.name}/project.json", f"/files/{film.name}/..%2F{song.name}%2Fproject.json", "/files/..%2F..%2Fserver.py"):
        assert c.get(path).status_code in (400, 404), path


def test_move_and_undo_keep_the_rows_adding_up(bench):
    server, c = bench
    film = make_project(server.PROJECTS)
    assert c.post(f"/api/projects/{film.name}/move", json={"from": "x_doors", "to": "x_bed", "t0": 0.5, "t1": 0.75}).status_code == 200
    assert c.post(f"/api/projects/{film.name}/specmove", json={"from": "m_piano", "to": "x_bed", "t0": 1.0, "t1": 2.0, "f0": 100, "f1": 400}).status_code == 200
    assert rows_minus_mix(film) < 1e-5
    moved = read_wav(film / "rows/x_bed.wav").copy()
    assert c.post(f"/api/projects/{film.name}/undo").status_code == 200
    assert c.post(f"/api/projects/{film.name}/undo").status_code == 200
    assert rows_minus_mix(film) < 1e-5 and float(np.abs(read_wav(film / "rows/x_bed.wav") - moved).max()) > 1e-3


def test_rename_a_row(bench):
    server, c = bench
    film = make_project(server.PROJECTS)
    assert c.patch(f"/api/projects/{film.name}/rows/m_piano", json={"name": "grand piyano ş"}).status_code == 200
    assert load(film)["rows"][0]["name"] == "GRAND PIYANO Ş" or load(film)["rows"][0]["name"].lower() == "grand piyano ş"
    assert c.patch(f"/api/projects/{film.name}/rows/m_piano", json={"name": "  "}).status_code == 400


def test_merge_two_rows_of_a_song_and_undo(bench):
    server, c = bench
    song = make_project(server.PROJECTS, mode="song")
    p = load(song)
    p["rows"][3]["group"] = "bass"  # merging stays inside one group
    (song / "project.json").write_text(json.dumps(p), "utf-8")
    assert c.post(f"/api/projects/{song.name}/merge", json={"ids": ["i_bass", "i_piano"]}).status_code == 200
    assert [r["id"] for r in load(song)["rows"]] == ["v_lead", "i_kick", "i_bass"] and rows_minus_mix(song) < 1e-5
    assert c.post(f"/api/projects/{song.name}/undo").status_code == 200
    assert len(load(song)["rows"]) == 4 and rows_minus_mix(song) < 1e-5


def test_merge_two_rows_of_a_film(bench):
    server, c = bench
    film = make_project(server.PROJECTS)
    r = c.post(f"/api/projects/{film.name}/merge", json={"ids": ["x_doors", "x_bed"]})
    assert r.status_code == 200
    assert rows_minus_mix(film) < 1e-5


@pytest.mark.parametrize("body", ["", '{"id": "x", '], ids=["empty", "cut off"])
def test_one_unreadable_project_does_not_hide_the_rest(bench, body):
    server, c = bench
    film = make_project(server.PROJECTS)
    (server.PROJECTS / "20260102-000000-broken").mkdir()
    (server.PROJECTS / "20260102-000000-broken" / "project.json").write_text(body)
    server._requeue()
    r = c.get("/api/projects")
    assert r.status_code == 200 and film.name in [p["id"] for p in r.json()]


@pytest.mark.xfail(strict=True, reason="song.py:122 can store key_confidence NaN (silent harmonic stems); project.json then holds "
                                       "`NaN` and GET /api/projects/{id} answers 500, so the project never opens")
def test_a_project_with_nan_in_it_still_opens(bench):
    from dekupaj import pipeline

    server, c = bench
    song = make_project(server.PROJECTS, mode="song")
    p = pipeline.load(song)
    p["music"]["key_confidence"] = float("nan")
    pipeline.save(song, p)
    assert c.get(f"/api/projects/{song.name}").status_code == 200


def test_export_through_the_api(bench):
    server, c = bench
    film = make_project(server.PROJECTS)
    r = c.post(f"/api/projects/{film.name}/export", json={"kind": "catalog", "catalog": "json"})
    assert r.status_code == 200 and (film / "exports" / r.json()["name"]).exists()
    assert c.post(f"/api/projects/{film.name}/export", json={"kind": "nonsense"}).status_code == 400
    assert c.post(f"/api/projects/{film.name}/export", json={"kind": "mix", "format": "xyz"}).status_code == 400
