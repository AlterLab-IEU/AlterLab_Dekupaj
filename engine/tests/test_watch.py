"""The watch folder (engine/watch.py), with the engine's answers stubbed."""
import sys

import pytest


def run_watch(monkeypatch, tmp_path, status, passes=3):
    import watch

    inbox = tmp_path / "in"
    inbox.mkdir()
    (inbox / "clip.wav").write_bytes(b"RIFF....WAVE")
    calls = []

    def call(path, body=None):
        calls.append(path)
        if path == "/api/projects/from-path":
            return {"id": f"p{len(calls)}"}
        if path.endswith("/export"):
            (tmp_path / "x.wav").write_bytes(b"x")
            return {"path": str(tmp_path / "x.wav"), "name": "x.wav"}
        return {"status": status, "error": "ffprobe could not read it"}

    done = {"n": 0}

    def sleep(s):
        if s >= 3:  # the end of one pass over the inbox
            done["n"] += 1
            if done["n"] >= passes:
                raise KeyboardInterrupt

    monkeypatch.setattr(watch, "call", call)
    monkeypatch.setattr(watch.time, "sleep", sleep)
    monkeypatch.setattr(sys, "argv", ["watch.py", "--inbox", str(inbox), "--outbox", str(tmp_path / "out"), "--kinds", "mix"])
    with pytest.raises(KeyboardInterrupt):
        watch.main()
    return calls, inbox


def test_a_finished_file_is_exported_and_leaves_the_inbox(monkeypatch, tmp_path):
    calls, inbox = run_watch(monkeypatch, tmp_path, "ready")
    assert calls.count("/api/projects/from-path") == 1 and not (inbox / "clip.wav").exists()
    assert (tmp_path / "out" / "clip" / "x.wav").exists()


def test_a_file_that_fails_is_not_queued_again(monkeypatch, tmp_path):
    calls, _ = run_watch(monkeypatch, tmp_path, "error")
    assert calls.count("/api/projects/from-path") == 1
