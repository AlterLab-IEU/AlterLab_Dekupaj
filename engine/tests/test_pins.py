"""Set-up downloads pinned things only (tools/pins.py): a commit for every Hugging Face call in tools/fetch_models.py,
a size and a SHA-256 for every plain file."""
import ast
import re
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
from tools import pins  # noqa: E402

SHA = re.compile(r"[0-9a-f]{40}")


def test_every_repository_is_at_a_full_commit():
    commits = list(pins.HF.values()) + [pins.ROBERTA[1], pins.DRUMSEP[1], pins.AUDIOSEP[1], pins.CED_LABELS[1]]
    assert len(pins.HF) == 9 and all(SHA.fullmatch(c) for c in commits)  # 3.5: V2.5 left, Gaborformer is a plain file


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
    assert len(calls) == 3  # the pinned files, the Roformer checkpoints and Gaborformer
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


def test_weights_are_fetched_in_one_format():
    """transformers reads model.safetensors when a repository has it; the .bin beside it was 1.9 GB fetched for nothing."""
    assert pins.BIN_ONLY <= set(pins.HF)
    assert {pins.weights(r) for r in pins.HF} == {"*.bin", "*.safetensors"}
    assert all(pins.weights(r) == "*.bin" for r in pins.BIN_ONLY)
    tree = ast.parse((ENGINE / "tools" / "fetch_models.py").read_text("utf-8"))
    lists = [n for n in ast.walk(tree) if isinstance(n, ast.List) and any(isinstance(e, ast.Constant) and e.value == "*.json" for e in n.elts)]
    assert len(lists) == 1
    consts = {e.value for e in lists[0].elts if isinstance(e, ast.Constant)}
    assert not consts & {"*.bin", "*.safetensors", "*.h5", "*.msgpack"}, "the weight format comes from pins.weights(), one per repository"
    assert any(isinstance(e, ast.Call) and getattr(e.func, "id", "") == "weights" for e in lists[0].elts)


def test_isolate_needs_neither_clap_checkpoint_nor_roberta_weights():
    """AudioSep's checkpoint carries its CLAP query encoder (dekupaj/prompt.py fills CLAP from it): CLAP's 2.2 GB training
    checkpoint and RoBERTa's weights are not downloaded, and older installs lose them in tidy()."""
    assert not any(n.endswith((".safetensors", ".bin", ".h5", ".msgpack", ".ot")) for n in pins.ROBERTA[2])
    assert {"config.json", "vocab.json", "merges.txt"} <= set(pins.ROBERTA[2])
    src = (ENGINE / "tools" / "fetch_models.py").read_text("utf-8")
    assert "ignore_patterns=[AUDIOSEP_SKIP]" in src and "tidy()" in src
    prompt = (ENGINE / "dekupaj" / "prompt.py").read_text("utf-8")
    assert pins.AUDIOSEP_SKIP.split("/")[-1] not in prompt and 'CLAP_Encoder(pretrained_path="")' in prompt


def test_a_model_filled_from_a_bigger_checkpoint_has_nothing_left_random():
    import torch

    from dekupaj.prompt import fill

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 1)

    full = {f"q.m.{k}": torch.full_like(v, 3.0) for k, v in Text().state_dict().items()}
    t = Text()
    fill(t, {**full, "q.m.text_branch.embeddings.position_ids": torch.arange(4), "other.w": torch.zeros(1)}, "q.m.")
    assert all(torch.equal(v, torch.full_like(v, 3.0)) for v in t.state_dict().values())
    with pytest.raises(RuntimeError, match="missing"):
        fill(Text(), {k: v for k, v in full.items() if not k.endswith("b.bias")}, "q.m.")
    with pytest.raises(RuntimeError, match="unexpected"):
        fill(Text(), {**full, "q.m.c.weight": torch.zeros(1)}, "q.m.")


def _list(src: str, name: str) -> list[str]:
    node = next(n.value for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name)
    return [ast.literal_eval(e) for e in node.elts]


def test_set_up_fetches_no_separation_model_without_a_stated_licence():
    """3.4: Revive v3e, BS-RoFormer SW, MVSep mega 53 and becruily's karaoke model state no licence. Set-up no longer
    fetches them and tidy() removes them from an updated install; their replacements are anvuew's GPL-3.0 models and,
    since 3.5, Gaborformer 6-stem (weights for non-commercial use), which replaced 3.4's Mini-BS-RoFormer V2.5."""
    src = (ENGINE / "tools" / "fetch_models.py").read_text("utf-8")
    now, old = _list(src, "ROFORMERS"), _list(src, "OLD_ROFORMERS")
    assert now == ["roformer-model-bs-roformer-vocals-ft1-by-anvuew", "roformer-model-bs-roformer-karaoke-by-anvuew",
                   "roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050"]
    assert len(old) == 4 and not set(old) & set(now)
    assert "drop_dirs(M / \"roformer\", OLD_ROFORMERS)" in src
    for slug in old:  # nothing outside the clean-up list names them
        assert src.count(slug) == 1
    assert "HiDolen/Mini-BS-RoFormer-V2.5-46.2M" not in pins.HF and pins.OLD_HF == ["HiDolen/Mini-BS-RoFormer-V2.5-46.2M"]
    assert "for rid in OLD_HF" in src
    eng = (ENGINE / "dekupaj" / "engines.py").read_text("utf-8")
    assert 'VOCALS = "roformer-model-bs-roformer-vocals-ft1-by-anvuew"' in eng
    assert 'KARAOKE = "roformer-model-bs-roformer-karaoke-by-anvuew"' in eng
    assert 'FAMILIES = "gaborformer-6s"' in eng
    assert 'FAMILY_STEMS = ("vocals", "drums", "bass", "guitar", "piano", "other")' in eng
    code = "\n".join(f.read_text("utf-8") for f in (ENGINE / "dekupaj").glob("*.py"))
    for name in ("revive", "jarredou", "mega-53", "becruily", "htdemucs"):
        assert name not in code, name


def test_gaborformer_is_pinned_code_and_one_checked_file():
    """3.5's families model: its code from GitHub at one commit, its weights one file at the commit its own package pins
    for v1.1.0, with that package's size and SHA-256; the engine reads exactly that file name."""
    src = (ENGINE / "tools" / "fetch_models.py").read_text("utf-8")
    assert '"gaborformer": ("sevagh/gaborformer", "5720e352b9cf74ac780249a76df346d2803dc7ee")' in src
    url, nbytes, sha = pins.GABORFORMER
    assert url == ("https://huggingface.co/sevagh/gaborformer/resolve/615b26c7c63d60cc6fb3c1b5341d1a2665b1ba38/"
                   "gaborformer-6s-fp16.safetensors")
    assert nbytes == 695865040 and sha == "da03aaf3f9b96aa3638edc80efc6a5ab6835ef73404e34e153cfac99f9c99715"
    eng = (ENGINE / "dekupaj" / "engines.py").read_text("utf-8")
    assert 'FAMILIES_FILE = MODELS / "gaborformer" / "gaborformer-6s-fp16.safetensors"' in eng
    assert '"families": lane_families' in src


def test_the_anvuew_checkpoints_come_from_a_fixed_commit():
    src = (ENGINE / "tools" / "fetch_models.py").read_text("utf-8")
    urls = re.findall(r"https://huggingface\.co/anvuew/[^\"]+", src)
    assert len(urls) == 2 and all(SHA.search(u) for u in urls)
