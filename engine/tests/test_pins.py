"""Set-up downloads pinned things only (tools/pins.py): a commit for every Hugging Face call in tools/fetch_models.py,
a size and a SHA-256 for every plain file."""
import ast
import re
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
from tools import pins  # noqa: E402

SHA = re.compile(r"[0-9a-f]{40}")


def test_every_repository_is_at_a_full_commit():
    commits = list(pins.HF.values()) + [pins.ROBERTA[1], pins.DRUMSEP[1], pins.AUDIOSEP[1], pins.CED_LABELS[1]]
    assert len(pins.HF) == 9 and all(SHA.fullmatch(c) for c in commits)


def test_set_up_passes_a_commit_to_every_hub_download():
    tree = ast.parse((ENGINE / "tools" / "fetch_models.py").read_text("utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("snapshot_download", "hf_hub_download")]
    assert len(calls) == 5
    assert all(any(k.arg == "revision" for k in c.keywords) for c in calls), "a download without revision= follows the repository's main"


def test_the_file_ced_reads_from_another_repository_is_fetched():
    """mispeech/ced-base's configuration code opens class_labels_indices.csv from topel/ConvNeXt-Tiny-AT when the model
    loads. On a clean install without it the offline engine dropped the CED voter and named 5 of 35 effects, not 24 of 34."""
    rid, sha, name = pins.CED_LABELS
    assert (rid, name) == ("topel/ConvNeXt-Tiny-AT", "class_labels_indices.csv")
    src = (ENGINE / "tools" / "fetch_models.py").read_text("utf-8")
    assert "hf_hub_download(CED_LABELS[0], CED_LABELS[2], revision=CED_LABELS[1])" in src
    assert "point_main_at(CED_LABELS[0], CED_LABELS[1])" in src  # the code asks for it by name, offline
    assert "huggingface.co/" + rid in (ENGINE.parent / "MODELS.md").read_text("utf-8")


def test_every_plain_file_has_a_size_and_a_checksum():
    sums = list(pins.FILES.values()) + [b[1:] for b in pins.DEEPFILTER_BUILDS.values()]
    assert len(pins.FILES) == 3 and len(pins.DEEPFILTER_BUILDS) == 5
    assert all(n > 1_000_000 and re.fullmatch(r"[0-9a-f]{64}", sha) for n, sha in sums)
    assert len({sha for _, sha in sums}) == len(sums)
    assert all(u.startswith("https://") for u in pins.FILES)


def test_set_up_checks_every_plain_file_it_downloads():
    src = (ENGINE / "tools" / "fetch_models.py").read_text("utf-8")
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "dl"]
    assert len(calls) == 2  # the pinned files and the Roformer checkpoints
    assert all({"sha256", "size"} <= {k.arg for k in c.keywords} for c in calls), "a download without sha256= is taken on trust"
    where = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "WHERE")
    assert len(where.elts) == len(pins.FILES)  # one place on disk per pinned file, in the same order
    assert 'extractall(M / "diar", filter="data")' in src  # the archive cannot write outside its folder


def test_a_name_is_pointed_at_its_commit(tmp_path):
    """The engine loads models by name, offline: that reads refs/main in the cache."""
    ref = pins.point_main_at("openai/whisper-large-v3-turbo", pins.HF["openai/whisper-large-v3-turbo"], cache=tmp_path)
    assert ref == tmp_path / "models--openai--whisper-large-v3-turbo" / "refs" / "main"
    assert ref.read_text("utf-8") == pins.HF["openai/whisper-large-v3-turbo"]
    pins.point_main_at("roberta-base", pins.ROBERTA[1], cache=tmp_path)  # a name without an owner
    assert (tmp_path / "models--roberta-base" / "refs" / "main").read_text("utf-8") == pins.ROBERTA[1]
