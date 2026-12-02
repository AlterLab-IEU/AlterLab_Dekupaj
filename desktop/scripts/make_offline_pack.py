"""Build resources/offline for the full macOS installer (npm run dist:full): everything first-run setup would
download, taken from a finished DEKUPAJ install on this Mac, so a user's setup needs no network at all.

    uv venv --seed --python 3.12 /tmp/dkpip && /tmp/dkpip/bin/python scripts/make_offline_pack.py [data folder]

The Python running this script needs pip (it downloads the wheels). The data folder defaults to the app's own.
Layout (read by setup-core.js):
    offline/manifest.json             platform, versions, every file under data/ with its size
    offline/wheels/*.whl              every library of both environments (several macOS builds where a package has them)
    offline/requirements.txt          the main environment pinned, minus what setup's torch step installs by name
    offline/requirements-midi.txt     the MIDI environment pinned
    offline/data/...                  laid out like the data folder: python/, engine/models, engine/third_party,
                                      engine/tools/bin (ffmpeg, ffprobe, deep-filter), cache/hf/hub
Before writing the manifest it installs both environments from the pack alone (uv --offline) to prove it is complete."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DESKTOP = Path(__file__).resolve().parents[1]
REPO = DESKTOP.parent
OUT = DESKTOP / "resources" / "offline"
DATA = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "Library" / "Application Support" / "DEKUPAJ"
UV = DATA / "bin" / "uv"
MAIN, MIDI = DATA / "engine" / ".venv" / "bin" / "python", DATA / "engine" / ".venv-midi" / "bin" / "python"
TREES = ["engine/models", "engine/third_party", "cache/hf/hub"]
TOOLS = ["ffmpeg", "ffprobe", "deep-filter"]
# torch 2.15 wheels need macOS 14 (the pack's floor); mlx publishes a build per macOS release, so take each
MAC = ["macosx_14_0_arm64"]
MAC_PER_OS = ["macosx_14_0_arm64", "macosx_15_0_arm64", "macosx_26_0_arm64"]
PER_OS = {"mlx", "mlx-metal"}


def run(*a, **kw):
    print("$", " ".join(str(x) for x in a), flush=True)
    return subprocess.run([str(x) for x in a], check=True, **kw)


def norm(n: str) -> str:
    return re.sub(r"[-_.]+", "-", n).lower()


def setup_pins() -> tuple[list[str], str]:
    """What setup-core.js's torch step installs on a Mac, so the pack can be checked against it."""
    js = (DESKTOP / "src" / "setup-core.js").read_text("utf-8")
    torch = re.findall(r'"([^"]+)"', re.search(r"const TORCH_MAC = \[(.*?)\]", js).group(1))
    mlx = re.search(r'const MLX = "([^"]+)"', js).group(1)
    return torch, mlx


def pins(py: Path) -> list[tuple[str, str, str | None]]:
    """(name, version, url or None) for every package in an environment."""
    frozen = subprocess.run([str(UV), "pip", "freeze", "--python", str(py)], check=True, capture_output=True, text=True).stdout
    vers = json.loads(subprocess.run([str(py), "-c", "import json, importlib.metadata as m; "
                                      "print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))"],
                                     check=True, capture_output=True, text=True).stdout)
    vers = {norm(k): v for k, v in vers.items()}
    out = []
    for line in frozen.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if " @ " in line:
            name, url = (s.strip() for s in line.split(" @ ", 1))
            out.append((name, vers[norm(name)], url))
        else:
            name, ver = line.split("==", 1)
            out.append((name, ver, None))
    return out


def wheels(pkgs, pyver: str, wdir: Path) -> None:
    abi = "cp" + pyver.replace(".", "")
    for name, ver, url in pkgs:
        if url:  # pinned source archives (bs-roformer-infer, dbs): build the wheel here
            run(sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", wdir, url)
            continue
        got = False
        for tag in MAC_PER_OS if norm(name) in PER_OS else MAC:
            r = subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:", "--platform", tag,
                                "--python-version", pyver, "--implementation", "cp", "--abi", abi, "--abi", "abi3", "--abi", "none",
                                "-d", str(wdir), f"{name}=={ver}"], capture_output=True, text=True)
            got |= r.returncode == 0
        if not got:  # published as source only (e.g. wget): build it
            print(f"   {name}=={ver}: no wheel for macOS 14 arm64 / cp{pyver}, building one", flush=True)
            run(sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", wdir, f"{name}=={ver}")


def copy_tree(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run("/bin/cp", "-cRp", src, dst)  # APFS clones: instant, no space


def main() -> None:
    if not (DATA / "engine" / ".ready").exists() or not MAIN.exists():
        sys.exit(f"no finished DEKUPAJ install in {DATA}")
    torch_pins, mlx_pin = setup_pins()
    version = (REPO / "engine" / "VERSION").read_text().strip()
    t0 = time.time()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "wheels").mkdir(parents=True)
    data = OUT / "data"

    # 1. Python: the uv-managed builds; uv's minor-version links (absolute in a live install) made relative
    (data / "python").mkdir(parents=True)
    for p in sorted((DATA / "python").glob("cpython-*")):
        if p.is_symlink():
            os.symlink(Path(os.readlink(p)).name, data / "python" / p.name)
        else:
            copy_tree(p, data / "python" / p.name)
    if (DATA / "python" / ".gitignore").exists():
        shutil.copy2(DATA / "python" / ".gitignore", data / "python" / ".gitignore")

    # 2. Libraries: the exact environments of this working install, as wheels
    main_pins = pins(MAIN)
    have = {norm(n): v for n, v, _ in main_pins}
    for spec in [*torch_pins, mlx_pin]:
        n, v = spec.split("==")
        if have.get(norm(n)) != v:
            sys.exit(f"this install has {n} {have.get(norm(n))}, setup-core.js installs {v}: update the install first")
    torch_step = {norm(s.split("==")[0]) for s in [*torch_pins, mlx_pin]} | {"mlx-metal"}
    (OUT / "requirements.txt").write_text("".join(f"{n}=={v}\n" for n, v, _ in main_pins if norm(n) not in torch_step), "utf-8")
    wheels(main_pins, "3.12", OUT / "wheels")
    midi = None
    if MIDI.exists():
        midi_pins = pins(MIDI)
        (OUT / "requirements-midi.txt").write_text("".join(f"{n}=={v}\n" for n, v, _ in midi_pins), "utf-8")
        wheels(midi_pins, "3.11", OUT / "wheels")
        midi = "requirements-midi.txt"

    # 3. Tools and models
    (data / "engine" / "tools" / "bin").mkdir(parents=True)
    for t in TOOLS:
        run("/bin/cp", "-cp", DATA / "engine" / "tools" / "bin" / t, data / "engine" / "tools" / "bin" / t)
    for rel in TREES:
        copy_tree(DATA / rel, data / rel)
    for junk in [*data.rglob("__pycache__"), *data.rglob(".DS_Store")]:
        shutil.rmtree(junk) if junk.is_dir() else junk.unlink()

    # 4. Prove it: both environments from the pack alone, with uv offline and no index
    with tempfile.TemporaryDirectory(prefix="dkpack-") as tmp:
        tmp = Path(tmp)
        copy_tree(data / "python", tmp / "python")
        env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(tmp / "python"), "UV_PYTHON_PREFERENCE": "only-managed",
               "UV_PYTHON_DOWNLOADS": "never", "UV_CACHE_DIR": str(tmp / "uv"), "UV_LINK_MODE": "copy"}
        off = ["--offline", "--no-index", "--find-links", OUT / "wheels"]
        run(UV, "venv", "--offline", "--python", "3.12", tmp / "v", env=env)
        run(UV, "pip", "install", "-q", "--python", tmp / "v/bin/python", *off, *torch_pins, mlx_pin, env=env)
        run(UV, "pip", "install", "-q", "--python", tmp / "v/bin/python", *off, "-r", OUT / "requirements.txt", env=env)
        run(tmp / "v/bin/python", "-c", "import torch, mlx.core, bs_roformer, transformers, sherpa_onnx, librosa, fastapi; print('main env ok', torch.__version__)")
        if midi:
            run(UV, "venv", "--offline", "--python", "3.11", tmp / "m", env=env)
            run(UV, "pip", "install", "-q", "--python", tmp / "m/bin/python", *off, "-r", OUT / midi, env=env)
            run(tmp / "m/bin/python", "-c", "import basic_pitch; print('midi env ok')")

    # 5. Manifest: every regular file under data/ with its size
    files = sorted([str(f.relative_to(data)), f.stat().st_size] for f in data.rglob("*") if f.is_file() and not f.is_symlink())
    nbytes = sum(n for _, n in files) + sum(f.stat().st_size for f in (OUT / "wheels").iterdir())
    (OUT / "manifest.json").write_text(json.dumps({
        "format": 1, "version": version, "platform": "darwin-arm64", "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "libs": {"minMac": 14, "requirements": "requirements.txt", "midi": midi, "torch": torch_pins, "mlx": mlx_pin},
        "bytes": nbytes, "files": files}, indent=0), "utf-8")
    print(f"pack ready: {OUT}  {nbytes / 2 ** 30:.1f} GB, {len(files)} files, "
          f"{len(list((OUT / 'wheels').iterdir()))} wheels, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
