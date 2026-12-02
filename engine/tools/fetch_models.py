"""Download every model DEKUPAJ uses, once, so the first split does not stall.  python tools/fetch_models.py
Prints what it has and how big it is. Safe to run again: anything already here is skipped."""
import os
import subprocess
import sys
import tarfile
import urllib.request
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
REPOS = [(TP / name, f"https://github.com/{repo}/archive/{sha}.zip") for name, (repo, sha) in {'bandit-v2': ('kwatcharasupat/bandit-v2', 'd5563d9031e95fdaa3e5a73d5020b9a0df61adb6'), 'TIGER': ('JusperLee/TIGER', '9f18d4a10a7137e1ce8052cfb62215179f1287b6')}.items()]
HF = ["openai/whisper-large-v3-turbo", "laion/clap-htsat-unfused", "MIT/ast-finetuned-audioset-10-10-0.4593", "mispeech/ced-base",
      "microsoft/wavlm-base-plus-sv", "JusperLee/TIGER-speech", "JusperLee/DBS-TIGER-DnR",
      "audeering/wav2vec2-large-robust-24-ft-age-gender", "facebook/wav2vec2-base-960h"]
ROFORMERS = ["roformer-model-bs-roformer-vocals-revive-v3e-by-unwa", "roformer-model-bs-roformer-mvsep-mega-53-stems",
             "roformer-model-bs-roformer-sw-by-jarredou", "roformer-model-bs-roformer-karaoke-by-becruily",
             "roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050"]


def size(p: Path) -> str:
    n = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else (p.stat().st_size if p.exists() else 0)
    return f"{n / 2 ** 20:,.0f} MB"


for where, url in FILES:
    if not where.exists():
        where.parent.mkdir(parents=True, exist_ok=True)
        print("@@ get", where.name, flush=True)
        part = where.with_suffix(where.suffix + ".part")
        urllib.request.urlretrieve(url, part, lambda b, bs, t: b % 200 == 0 and t > 0 and print(f"@@ pct {min(100, b * bs * 100 // t)}", flush=True))
        part.replace(where)
    print("ok ", where.relative_to(ROOT), size(where))
seg = M / "diar" / "sherpa-onnx-pyannote-segmentation-3-0"
if not seg.exists():
    with tarfile.open(M / "diar" / "seg.tar.bz2") as t:
        t.extractall(M / "diar")
for where, url in REPOS:
    if not where.exists():
        import io
        import zipfile
        print("@@ get", where.name, flush=True)
        with urllib.request.urlopen(url) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
            top = z.namelist()[0].split("/")[0]
            z.extractall(where.parent)
        (where.parent / top).rename(where)
    print("ok ", where.relative_to(ROOT))

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

hf_hub_download("Eddycrack864/Drumsep", "modelo_final.th", local_dir=str(M / "drumsep"))
print("ok  models/drumsep", size(M / "drumsep"))
for rid in HF:
    try:
        snapshot_download(rid, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "*.bin"] if "TIGER" not in rid else None)
        print("ok ", rid)
    except Exception as e:  # noqa: BLE001
        print("!! ", rid, e)

import bs_roformer as br  # noqa: E402

for slug in ROFORMERS:
    br.ensure_model_assets(slug, M / "roformer")
    print("ok ", slug, size(M / "roformer" / slug))

# type-to-isolate: AudioSep (MIT) from its official Space, ~3.7 GB
asep = TP / "AudioSep"
if not (asep / "checkpoint" / "audiosep_base_4M_steps.ckpt").exists():
    snapshot_download("Audio-AGI/AudioSep", repo_type="space", local_dir=str(asep))
fac = asep / "models" / "CLAP" / "open_clip" / "factory.py"
t = fac.read_text(encoding="utf-8")
if "position_ids" not in t:  # newer transformers keep no position_ids buffer in RoBERTa
    t = t.replace("                model.load_state_dict(ckpt)", "                ckpt.pop(\"text_branch.embeddings.position_ids\", None)\n                model.load_state_dict(ckpt)", 1)
    fac.write_text(t, encoding="utf-8")
print("ok  third_party/AudioSep", size(asep / "checkpoint"))

# dialogue noise: DeepFilterNet3 command-line build (MIT/Apache)
import platform  # noqa: E402

DF = "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-"
arch = platform.machine().lower()
asset = {("Windows", "amd64"): "x86_64-pc-windows-msvc.exe", ("Darwin", "arm64"): "aarch64-apple-darwin", ("Darwin", "x86_64"): "x86_64-apple-darwin",
         ("Linux", "x86_64"): "x86_64-unknown-linux-musl", ("Linux", "aarch64"): "aarch64-unknown-linux-gnu"}.get((platform.system(), arch))
exe = ROOT / "tools" / "bin" / ("deep-filter.exe" if platform.system() == "Windows" else "deep-filter")
if asset and not exe.exists():
    exe.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DF + asset, exe)
    exe.chmod(0o755)
print("ok " if exe.exists() else "!! ", "tools/bin/" + exe.name)

midi = ROOT / ".venv-midi"
print("MIDI env:", "ready" if midi.exists() else "missing - run tools/setup_midi (Windows: .ps1, macOS: .sh)")
print("all models here:", size(M))
os._exit(0)
