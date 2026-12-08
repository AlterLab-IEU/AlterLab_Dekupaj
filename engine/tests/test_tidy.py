"""tools/tidy.py removes files set-up no longer fetches from an older install, and only those."""
import os
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
from tools.tidy import drop, drop_dirs  # noqa: E402

RID, SHA = "org/model", "a" * 40


def snapshot(cache: Path, sha: str = SHA) -> Path:
    s = cache / "models--org--model" / "snapshots" / sha
    s.mkdir(parents=True)
    return s


def test_the_bin_beside_a_safetensors_goes(tmp_path):
    s = snapshot(tmp_path)
    (s / "model.safetensors").write_bytes(b"s" * 10)
    (s / "pytorch_model.bin").write_bytes(b"b" * 7)
    assert drop(tmp_path, RID, SHA, ["pytorch_model.bin"], unless_missing="model.safetensors") == 7
    assert (s / "model.safetensors").exists() and not (s / "pytorch_model.bin").exists()


def test_the_only_copy_stays(tmp_path):
    s = snapshot(tmp_path)
    (s / "pytorch_model.bin").write_bytes(b"b" * 7)
    assert drop(tmp_path, RID, SHA, ["pytorch_model.bin"], unless_missing="model.safetensors") == 0
    assert (s / "pytorch_model.bin").exists()


def test_nothing_happens_without_the_snapshot(tmp_path):
    assert drop(tmp_path, RID, SHA, ["model.safetensors"]) == 0


def test_a_linked_blob_goes_unless_another_snapshot_links_to_it(tmp_path):
    blobs = tmp_path / "models--org--model" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "x").write_bytes(b"w" * 5)
    (blobs / "y").write_bytes(b"v" * 3)
    s, old = snapshot(tmp_path), snapshot(tmp_path, "b" * 40)
    try:
        os.symlink(blobs / "x", s / "model.safetensors")
    except OSError:
        pytest.skip("this account cannot make symbolic links (Windows without developer mode): the cache holds copies there")
    os.symlink(blobs / "y", s / "pytorch_model.bin")
    os.symlink(blobs / "y", old / "pytorch_model.bin")
    assert drop(tmp_path, RID, SHA, ["pytorch_model.bin", "model.safetensors"]) == 5
    assert not (blobs / "x").exists() and (blobs / "y").exists()  # the older snapshot still links to y
    assert not (s / "pytorch_model.bin").is_symlink() and (old / "pytorch_model.bin").exists()


def test_a_replaced_model_folder_goes_and_nothing_else(tmp_path):
    for name in ("old-a", "old-b", "kept"):
        d = tmp_path / name
        d.mkdir()
        (d / "w.ckpt").write_bytes(b"x" * 5)
    (tmp_path / "old-a" / "cfg.yaml").write_bytes(b"y" * 3)
    assert drop_dirs(tmp_path, ["old-a", "old-b", "missing", "", "../kept"]) == 13
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept"]
    assert (tmp_path / "kept" / "w.ckpt").exists()
