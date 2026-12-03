"""Long passes report their chunks and stop when the job is cancelled: the film split and transcription.
The models are stand-ins (no weights): what is tested is the loop around them."""
import numpy as np
import pytest
import torch

from conftest import SR, noise, sine, stereo
from dekupaj import dialogue, engines, models


class Third:
    """Stands in for Bandit: every stem is a third of what went in."""

    def __init__(self):
        self.calls = 0

    def __call__(self, batch):
        self.calls += 1
        x = batch["mixture"]["audio"]
        return {"estimates": {stem: {"audio": x / 3} for stem in ("speech", "music", "sfx")}}


@pytest.fixture
def film_mix():
    return stereo(sine(220, 40.0, 0.2) + noise(40.0, 0.05))


@pytest.fixture
def stand_in(monkeypatch):
    model = Third()
    monkeypatch.setattr(engines, "bandit", lambda: model)
    return model


def record(monkeypatch):
    seen = []
    monkeypatch.setattr(engines, "TICK", lambda done, total: seen.append((done, total)))
    return seen


@pytest.mark.parametrize("mode", ["tta+residual", "best", "bandit"])
def test_the_film_split_counts_its_chunks(monkeypatch, stand_in, film_mix, mode):
    seen = record(monkeypatch)
    out = engines.split_three(film_mix, mode)
    assert set(out) == {"dialogue", "music", "effects"} and all(v.shape == film_mix.shape for v in out.values())
    if mode != "bandit":
        assert float(np.abs(sum(out.values()) - film_mix).max()) < 1e-4  # the stems still add up to the mix
    done = [d for d, _ in seen]
    assert len(seen) == stand_in.calls >= 2 and done == sorted(done) and len(set(done)) == len(done)
    assert seen[-1][0] == seen[-1][1], "the last report is the whole pass"
    assert engines.TICK is not None and engines.TICK(0, 1) is None  # the pipeline's hook is back in place


def test_the_refining_pass_counts_across_both_of_its_runs(monkeypatch, stand_in, film_mix):
    seen = record(monkeypatch)
    est = {k: film_mix / 3 for k in ("dialogue", "music", "effects")}
    engines.bandit_refine(est, shifts_s=(0.0,), flip=False)
    done = [d for d, _ in seen]
    assert done == sorted(done) and seen[-1][0] == seen[-1][1] and len({t for _, t in seen}) == 1


def test_a_cancelled_film_split_stops_at_the_next_chunk(monkeypatch, stand_in, film_mix):
    def cancel(done, total):
        if done >= 2:
            raise RuntimeError("cancelled")

    monkeypatch.setattr(engines, "TICK", cancel)
    with pytest.raises(RuntimeError, match="cancelled"):
        engines.split_three(film_mix, "tta+residual")
    assert stand_in.calls == 1, "nothing ran after the cancel"
    assert engines.TICK is cancel


class Whisper:
    """Stands in for the transformers pipeline: one word per clip, and a memory limit of `fits` clips a batch."""

    def __init__(self, fits=8):
        self.fits, self.batches = fits, []

    def __call__(self, clips, batch_size, **kw):
        if batch_size > self.fits:
            raise RuntimeError("CUDA out of memory")
        self.batches.append(len(clips))
        return [{"chunks": [{"timestamp": (0.1, 0.4), "text": f" w{round(float(c['raw'][40:400].mean()))}"}]} for c in clips]


def speech(n):
    """n one-second windows; the level of each clip's first 50 ms is its number."""
    mono = np.zeros(n * SR, np.float32)
    for i in range(n):
        mono[i * SR : i * SR + SR // 20] = i
    return mono, [(float(i), i + 1.0) for i in range(n)]


@pytest.mark.parametrize("fits, batches", [(8, [8, 8, 4]), (2, [2] * 10), (1, [1] * 20)])
def test_transcription_runs_batch_by_batch_and_counts_them(monkeypatch, fits, batches):
    pipe = Whisper(fits)
    monkeypatch.setattr(models, "whisper", lambda: pipe)
    seen = record(monkeypatch)
    mono, windows = speech(20)
    words = dialogue.transcribe_words(mono, windows)
    assert pipe.batches == batches
    assert [w["w"].strip() for w in words] == [f"w{i}" for i in range(20)], "every clip, in order, once"
    assert [w["t0"] for w in words] == [pytest.approx(i + 0.1) for i in range(20)]
    assert seen == [(n, 20) for n in np.cumsum(batches)]


def test_a_cancelled_transcription_stops_after_the_batch_it_is_in(monkeypatch):
    pipe = Whisper()
    monkeypatch.setattr(models, "whisper", lambda: pipe)

    def cancel(done, total):
        raise RuntimeError("cancelled")

    monkeypatch.setattr(engines, "TICK", cancel)
    with pytest.raises(RuntimeError, match="cancelled"):
        dialogue.transcribe_words(*speech(20))
    assert pipe.batches == [8]


def test_no_hook_no_report(monkeypatch, stand_in, film_mix):
    monkeypatch.setattr(engines, "TICK", None)  # the CLI and the tests of other modules run without a pipeline
    assert set(engines.split_three(film_mix[:, : 10 * SR], "bandit")) == {"dialogue", "music", "effects"}
    assert torch.is_tensor(torch.zeros(1))
