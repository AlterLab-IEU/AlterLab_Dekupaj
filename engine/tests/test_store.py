"""project.json survives a reader or scanner holding the file for a moment, as happens on Windows (dekupaj/store.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dekupaj import store  # noqa: E402


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(store.time, "sleep", lambda s: None)


def held(monkeypatch, name, times):
    """Make Path.<name> raise PermissionError the first `times` calls, as Windows does while another handle is open."""
    real, calls = getattr(Path, name), []

    def wrapped(self, *a, **k):
        calls.append(self)
        if len(calls) <= times:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, name, wrapped)
    return calls


def test_round_trip(tmp_path):
    store.save(tmp_path, {"id": "a", "name": "şarkı.wav", "rows": [1, 2]})
    assert store.load(tmp_path) == {"id": "a", "name": "şarkı.wav", "rows": [1, 2]}
    assert not (tmp_path / "project.json.tmp").exists()


def test_save_waits_for_a_reader_to_let_go(tmp_path, monkeypatch):
    store.save(tmp_path, {"stage": "old"})
    calls = held(monkeypatch, "replace", 3)
    store.save(tmp_path, {"stage": "new"})
    assert len(calls) == 4 and store.load(tmp_path) == {"stage": "new"}


def test_load_waits_for_a_writer_to_let_go(tmp_path, monkeypatch):
    store.save(tmp_path, {"stage": "x"})
    calls = held(monkeypatch, "read_text", 2)
    assert store.load(tmp_path) == {"stage": "x"} and len(calls) == 3


def test_a_file_that_stays_locked_is_an_error_and_the_old_file_is_kept(tmp_path, monkeypatch):
    store.save(tmp_path, {"stage": "old"})
    held(monkeypatch, "replace", 10 ** 6)
    with pytest.raises(PermissionError):
        store.save(tmp_path, {"stage": "new"})
    monkeypatch.undo()
    assert store.load(tmp_path) == {"stage": "old"}
