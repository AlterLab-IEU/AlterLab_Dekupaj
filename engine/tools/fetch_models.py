"""Download every model DEKUPAJ uses, once, so the first split does not stall.  python tools/fetch_models.py
Downloads run six at a time, big files over four connections each, and resume after an interruption.
Safe to run again: anything already here is skipped. Lines starting with @@ are read by the desktop app's setup screen."""
import io
import os
import platform
import sys
import tarfile
import threading
import traceback
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
M = ROOT / "models"
TP = ROOT / "third_party"

FILES = [  # (where, url)
    (M / "bandit" / "checkpoint-multi.ckpt", "https://zenodo.org/records/12701995/files/checkpoint-multi.ckpt?download=1"),
    (M / "diar" / "nemo_en_titanet_large.onnx",
     "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_large.onnx"),
    (M / "diar" / "seg.tar.bz2",
     "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"),
]
REPOS = {"bandit-v2": ("kwatcharasupat/bandit-v2", "d5563d9031e95fdaa3e5a73d5020b9a0df61adb6"),
         "TIGER": ("JusperLee/TIGER", "9f18d4a10a7137e1ce8052cfb62215179f1287b6")}
HF = ["openai/whisper-large-v3-turbo", "laion/clap-htsat-unfused", "MIT/ast-finetuned-audioset-10-10-0.4593", "mispeech/ced-base",
      "microsoft/wavlm-base-plus-sv", "JusperLee/TIGER-speech", "JusperLee/DBS-TIGER-DnR",
      "audeering/wav2vec2-large-robust-24-ft-age-gender", "facebook/wav2vec2-base-960h"]
# AudioSep's text encoder. Its code loads it by this name at the first isolate, which fails once the engine runs offline.
# Fetched file by file: snapshot_download cannot get the weights of a renamed repository (now FacebookAI/roberta-base).
ROBERTA = ("roberta-base", ["config.json", "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "model.safetensors"])
ROFORMERS = ["roformer-model-bs-roformer-vocals-revive-v3e-by-unwa", "roformer-model-bs-roformer-mvsep-mega-53-stems",
             "roformer-model-bs-roformer-sw-by-jarredou", "roformer-model-bs-roformer-karaoke-by-becruily",
             "roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050"]


from tools.dl import say  # noqa: E402  one print lock for every thread


def size(p: Path) -> str:
    n = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else (p.stat().st_size if p.exists() else 0)
    return f"{n / 2 ** 20:,.0f} MB"


def fetch(where: Path, url: str):
    from tools.dl import fetch as dl
    dl(url, where)  # an existing file is checked against the server's size first


def lane_files():
    for where, url in FILES:
        fetch(where, url)
        say("ok ", where.relative_to(ROOT), size(where))
    seg = M / "diar" / "sherpa-onnx-pyannote-segmentation-3-0"
    if not seg.exists():
        with tarfile.open(M / "diar" / "seg.tar.bz2") as t:
            t.extractall(M / "diar")
    for name, (repo, sha) in REPOS.items():
        where = TP / name
        if not where.exists():
            say("@@ get", name)
            with urllib.request.urlopen(f"https://github.com/{repo}/archive/{sha}.zip") as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
                top = z.namelist()[0].split("/")[0]
                z.extractall(where.parent)
            (where.parent / top).rename(where)
        say("ok ", where.relative_to(ROOT))
    DF = "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-"
    arch = platform.machine().lower()
    asset = {("Windows", "amd64"): "x86_64-pc-windows-msvc.exe", ("Darwin", "arm64"): "aarch64-apple-darwin", ("Darwin", "x86_64"): "x86_64-apple-darwin",
             ("Linux", "x86_64"): "x86_64-unknown-linux-musl", ("Linux", "aarch64"): "aarch64-unknown-linux-gnu"}.get((platform.system(), arch))
    exe = ROOT / "tools" / "bin" / ("deep-filter.exe" if platform.system() == "Windows" else "deep-filter")
    if asset and not exe.exists():
        fetch(exe, DF + asset)
        exe.chmod(0o755)
    say("ok " if exe.exists() else "!! ", "tools/bin/" + exe.name)


def lane_hf():
    from huggingface_hub import hf_hub_download, snapshot_download
    hf_hub_download("Eddycrack864/Drumsep", "modelo_final.th", local_dir=str(M / "drumsep"))
    say("ok  models/drumsep", size(M / "drumsep"))
    for rid in HF:
        say("@@ get", rid)
        snapshot_download(rid, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "*.bin"] if "TIGER" not in rid else None)
        say("ok ", rid)


# Byte-identical copies on Hugging Face's CDN, tried first: the publisher's GitHub release is slow for some users.
# Every copy is checked against the sha256 bs-roformer-infer records for the publisher's file; a mismatch falls back.
MIRRORS = {"mvsep_mega_model_bs_roformer_53_stems_v1.ckpt":
           ["https://huggingface.co/oulianov/mvsep_mega_53/resolve/main/mvsep_mega_model_bs_roformer_53_stems_v1.ckpt"]}


def roformer(slug):
    import bs_roformer as br
    from bs_roformer import download as bd
    from tools.dl import fetch as dl
    entry = bd.MODEL_REGISTRY.get(slug)
    ck = M / "roformer" / slug / entry.checkpoint
    sha, want = bd._expected_checksum(entry.checkpoint)
    dl(MIRRORS.get(entry.checkpoint, []) + [bd._checkpoint_url(entry)], ck, sha256=sha, size=want,
       label=slug.replace("roformer-model-bs-roformer-", ""))
    br.ensure_model_assets(slug, M / "roformer")
    say("ok ", slug, size(M / "roformer" / slug))


def lane_audiosep():
    from huggingface_hub import hf_hub_download, snapshot_download
    say("@@ get", ROBERTA[0])
    for name in ROBERTA[1]:
        hf_hub_download(ROBERTA[0], name)
    say("ok ", ROBERTA[0])
    asep = TP / "AudioSep"
    if not (asep / "checkpoint" / "audiosep_base_4M_steps.ckpt").exists():
        say("@@ get", "AudioSep")
        snapshot_download("Audio-AGI/AudioSep", repo_type="space", local_dir=str(asep))
    fac = asep / "models" / "CLAP" / "open_clip" / "factory.py"
    t = fac.read_text(encoding="utf-8")
    if "position_ids" not in t:  # newer transformers keep no position_ids buffer in RoBERTa
        t = t.replace("                model.load_state_dict(ckpt)", "                ckpt.pop(\"text_branch.embeddings.position_ids\", None)\n                model.load_state_dict(ckpt)", 1)
        fac.write_text(t, encoding="utf-8")
    say("ok  third_party/AudioSep", size(asep / "checkpoint"))


LANES = {"files": lane_files, "huggingface": lane_hf, "audiosep": lane_audiosep,
         **{s.replace("roformer-model-bs-roformer-", ""): (lambda s=s: roformer(s)) for s in ROFORMERS}}


def run(name, fn):
    for attempt in (1, 2, 3):
        try:
            fn()
            say(f"@@ lane {name} done")
            return None
        except Exception as e:  # noqa: BLE001
            say(f"!! lane {name} attempt {attempt}: {e}")
            if attempt == 3:
                traceback.print_exc()
                return f"{name}: {e}"


with ThreadPoolExecutor(6) as ex:
    errors = [e for e in ex.map(lambda kv: run(*kv), LANES.items()) if e]
midi = ROOT / ".venv-midi"
say("MIDI env:", "ready" if midi.exists() else "missing - run tools/setup_midi (Windows: .ps1, macOS: .sh)")
say("all models here:", size(M), "+ third_party", size(TP))
if errors:
    say("!! failed:", "; ".join(errors))
os._exit(1 if errors else 0)
