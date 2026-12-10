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

WHERE = [M / "bandit" / "checkpoint-multi.ckpt", M / "diar" / "nemo_en_titanet_large.onnx", M / "diar" / "seg.tar.bz2"]  # tools/pins.py FILES, in order
REPOS = {"bandit-v2": ("kwatcharasupat/bandit-v2", "d5563d9031e95fdaa3e5a73d5020b9a0df61adb6"),
         "TIGER": ("JusperLee/TIGER", "9f18d4a10a7137e1ce8052cfb62215179f1287b6"),
         "gaborformer": ("sevagh/gaborformer", "5720e352b9cf74ac780249a76df346d2803dc7ee")}  # code MIT; the families model
ROFORMERS = ["roformer-model-bs-roformer-vocals-ft1-by-anvuew", "roformer-model-bs-roformer-karaoke-by-anvuew",
             "roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050"]
# What set-up up to 3.3.5 fetched for the vocals, the families, the 53 instruments and lead / backing. Their publishers
# state no licence, so 3.4 uses other models; tidy() removes these from an updated install.
OLD_ROFORMERS = ["roformer-model-bs-roformer-vocals-revive-v3e-by-unwa", "roformer-model-bs-roformer-mvsep-mega-53-stems",
                 "roformer-model-bs-roformer-sw-by-jarredou", "roformer-model-bs-roformer-karaoke-by-becruily"]


from tools.dl import say  # noqa: E402  one print lock for every thread
from tools.pins import AUDIOSEP, AUDIOSEP_SKIP, BIN_ONLY, CED_LABELS, DEEPFILTER, DEEPFILTER_BUILDS, DRUMSEP, FILES, GABORFORMER, HF, OLD_HF, ROBERTA, point_main_at, weights  # noqa: E402  a commit or a checksum for every download


def size(p: Path) -> str:
    n = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else (p.stat().st_size if p.exists() else 0)
    return f"{n / 2 ** 20:,.0f} MB"


def fetch(where: Path, url: str, nbytes: int, sha256: str):
    from tools.dl import fetch as dl
    dl(url, where, sha256=sha256, size=nbytes)  # an existing file is kept when its size is the pinned one


def lane_files():
    for where, (url, (nbytes, sha)) in zip(WHERE, FILES.items(), strict=True):
        fetch(where, url, nbytes, sha)
        say("ok ", where.relative_to(ROOT), size(where))
    seg = M / "diar" / "sherpa-onnx-pyannote-segmentation-3-0"
    if not seg.exists():
        with tarfile.open(M / "diar" / "seg.tar.bz2") as t:
            t.extractall(M / "diar", filter="data")
    for name, (repo, sha) in REPOS.items():
        where = TP / name
        if not where.exists():
            say("@@ get", name)
            with urllib.request.urlopen(f"https://github.com/{repo}/archive/{sha}.zip") as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
                top = z.namelist()[0].split("/")[0]
                z.extractall(where.parent)
            (where.parent / top).rename(where)
        say("ok ", where.relative_to(ROOT))
    build = DEEPFILTER_BUILDS.get((platform.system(), platform.machine().lower()))
    exe = ROOT / "tools" / "bin" / ("deep-filter.exe" if platform.system() == "Windows" else "deep-filter")
    if build and not exe.exists():
        fetch(exe, DEEPFILTER + build[0], build[1], build[2])
        exe.chmod(0o755)
    say("ok " if exe.exists() else "!! ", "tools/bin/" + exe.name)


def lane_hf():
    from huggingface_hub import hf_hub_download, snapshot_download
    hf_hub_download(DRUMSEP[0], DRUMSEP[2], revision=DRUMSEP[1], local_dir=str(M / "drumsep"))
    say("ok  models/drumsep", size(M / "drumsep"))
    for rid, sha in HF.items():
        say("@@ get", rid)
        snapshot_download(rid, revision=sha, allow_patterns=["*.json", "*.txt", "*.model", "*.py", weights(rid)] if "TIGER" not in rid else None)
        point_main_at(rid, sha)
        say("ok ", rid)
    # CED asks for this file by name when it loads. The engine runs offline, so without it there is no CED voter
    # and most effects are left UNSURE (the split still finishes, which is how this went unseen).
    hf_hub_download(CED_LABELS[0], CED_LABELS[2], revision=CED_LABELS[1])
    point_main_at(CED_LABELS[0], CED_LABELS[1])
    say("ok ", CED_LABELS[0] + "/" + CED_LABELS[2])


# Addresses tried before the one bs-roformer-infer records, each checked against the same sha256 (a mismatch falls back):
# the registry follows each repository's main branch; these are the publisher's files at the commit 3.4 was tested with.
MIRRORS = {"bs_roformer_ft1_anvuew_sdr_12.55.ckpt":
           ["https://huggingface.co/anvuew/BS-RoFormer/resolve/24988f47270cb3529b62c4f3bbb8234f4586de9b/bs_roformer_ft1_anvuew_sdr_12.55.ckpt"],
           "karaoke_bs_roformer_anvuew.ckpt":
           ["https://huggingface.co/anvuew/karaoke_bs_roformer/resolve/0d4423d42e12cf2ba39ae09171028507b8a2a7be/karaoke_bs_roformer_anvuew.ckpt"]}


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


def lane_families():
    """Gaborformer 6-stem: drums, bass, guitar, piano, other (weights for non-commercial use; tools/pins.py)."""
    from tools.dl import fetch as dl
    url, nbytes, sha = GABORFORMER
    where = M / "gaborformer" / url.rsplit("/", 1)[1]
    dl(url, where, sha256=sha, size=nbytes, label="gaborformer-6s")
    say("ok  models/gaborformer", size(M / "gaborformer"))


def lane_audiosep():
    from huggingface_hub import hf_hub_download, snapshot_download
    # Fetched file by file: snapshot_download cannot get the weights of a renamed repository.
    say("@@ get", ROBERTA[0])
    for name in ROBERTA[2]:
        hf_hub_download(ROBERTA[0], name, revision=ROBERTA[1])
    point_main_at(ROBERTA[0], ROBERTA[1])
    say("ok ", ROBERTA[0])
    asep = TP / "AudioSep"
    if not (asep / "checkpoint" / "audiosep_base_4M_steps.ckpt").exists():
        say("@@ get", "AudioSep")
        snapshot_download(AUDIOSEP[0], repo_type="space", revision=AUDIOSEP[1], local_dir=str(asep), ignore_patterns=[AUDIOSEP_SKIP])
    fac = asep / "models" / "CLAP" / "open_clip" / "factory.py"
    t = fac.read_text(encoding="utf-8")
    if "position_ids" not in t:  # newer transformers keep no position_ids buffer in RoBERTa
        t = t.replace("                model.load_state_dict(ckpt)", "                ckpt.pop(\"text_branch.embeddings.position_ids\", None)\n                model.load_state_dict(ckpt)", 1)
        fac.write_text(t, encoding="utf-8")
    say("ok  third_party/AudioSep", size(asep / "checkpoint"))


def tidy():
    """Files an older set-up fetched that the engine never reads: the .bin beside a model.safetensors, RoBERTa's weights,
    CLAP's training checkpoint, the four separation models 3.4 replaced, the families model 3.5 replaced. Removing them
    gives an updated install the disk use of a new one."""
    from huggingface_hub import constants

    from tools.tidy import drop, drop_dirs

    cache = Path(constants.HF_HUB_CACHE)
    freed = sum(drop(cache, rid, sha, ["pytorch_model.bin"], unless_missing="model.safetensors") for rid, sha in HF.items() if rid not in BIN_ONLY)
    freed += drop(cache, ROBERTA[0], ROBERTA[1], ["model.safetensors", "pytorch_model.bin"])
    clap = TP / "AudioSep" / AUDIOSEP_SKIP
    if clap.is_file():
        freed += clap.stat().st_size
        clap.unlink()
    freed += drop_dirs(M / "roformer", OLD_ROFORMERS)
    freed += drop_dirs(cache, ["models--" + rid.replace("/", "--") for rid in OLD_HF])  # 3.4's families model
    if freed:
        say("ok  removed", f"{freed / 2 ** 20:,.0f} MB of files the engine never reads")


LANES = {"files": lane_files, "huggingface": lane_hf, "audiosep": lane_audiosep, "families": lane_families,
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
try:
    tidy()
except Exception as e:  # noqa: BLE001  nothing was lost: the files stay where they were
    say("!! tidy:", e)
midi = ROOT / ".venv-midi"
say("MIDI env:", "ready" if midi.exists() else "missing - run tools/setup_midi (Windows: .ps1, macOS: .sh)")
say("all models here:", size(M), "+ third_party", size(TP))
if errors:
    say("!! failed:", "; ".join(errors))
os._exit(1 if errors else 0)
