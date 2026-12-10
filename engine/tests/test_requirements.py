"""Every library the engine imports is one that set-up installs.

Most third-party imports sit inside functions, so a library that requirements.txt forgot fails only when that feature runs.
3.3.3 shipped two of those: torchcrepe (the pitch view and sung-note MIDI answered "No module named 'torchcrepe'") and
typeguard (TIGER could not be imported, so two voices talking at once were never split: "crosstalk at ... skipped")."""
import ast
import re
import sys

from conftest import ENGINE

# import name -> its name in requirements.txt, where the two differ by more than "_" for "-"
REQUIREMENT = {"bs_roformer": "bs-roformer-infer", "yaml": "pyyaml"}
# imported, but installed or shipped some other way
ELSEWHERE = {
    "torch": "set-up's pytorch step",
    "torchaudio": "set-up's pytorch step",
    "mlx": "set-up's pytorch step, macOS 15 and later",
    "basic_pitch": "the MIDI environment (.venv-midi)",
    "pretty_midi": "the MIDI environment (.venv-midi)",
    "look2hear": "third_party/TIGER",
    "src": "third_party/bandit-v2",
    "gaborformer": "third_party/gaborformer (its runtime needs torch, numpy and safetensors, all installed)",
    "models": "third_party/AudioSep",
    "utils": "third_party/AudioSep",
    "tools": "engine/tools",
    "certifi": "comes with huggingface-hub",
    "panns_inference": "models.panns(), the earlier sound tagger: nothing calls it",
}


def _requirements() -> dict[str, str]:
    """Name (lower case, hyphens) -> the rest of its line, which is the pin."""
    out = {}
    for line in (ENGINE / "requirements.txt").read_text("utf-8").splitlines():
        m = re.match(r"([A-Za-z0-9._-]+)\s*(.*)", line.strip())
        if m and not line.lstrip().startswith("#"):
            out[m.group(1).lower().replace("_", "-")] = m.group(2).strip()
    return out


def _imports() -> dict[str, set[str]]:
    """Top-level module -> the engine files that import it anywhere, without the standard library and the engine itself."""
    files = [*(ENGINE / "dekupaj").glob("*.py"), *(ENGINE / "tools").glob("*.py"),
             *(ENGINE / n for n in ("server.py", "cli.py", "mcp_server.py", "watch.py"))]
    seen: dict[str, set[str]] = {}
    for f in files:
        for node in ast.walk(ast.parse(f.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            else:
                continue
            for mod in mods:
                top = mod.split(".")[0]
                if top not in sys.stdlib_module_names and top != "dekupaj":
                    seen.setdefault(top, set()).add(f.name)
    return seen


def test_every_library_the_engine_imports_is_installed_by_set_up():
    req = _requirements()
    missing = {m: sorted(fs) for m, fs in _imports().items()
               if m not in ELSEWHERE and REQUIREMENT.get(m, m.replace("_", "-")).lower() not in req}
    assert not missing, f"imported, but not in engine/requirements.txt: {missing}"


def test_every_exception_is_still_imported():
    """An entry in ELSEWHERE that nothing imports any more would excuse the next library of that name."""
    assert set(ELSEWHERE) <= set(_imports())


def test_typeguard_is_a_version_tiger_can_import():
    """third_party/TIGER (look2hear/layers/stft_tfgn.py) does `from typeguard import check_argument_types`, which typeguard 3
    removed. With no typeguard installed Python finds the typeguard 4 that setuptools carries, and the import fails the same way."""
    pin = _requirements().get("typeguard", "")
    assert re.fullmatch(r"==2\.\d+(\.\d+)?", pin), pin or "typeguard is not in engine/requirements.txt"


def test_what_audiosep_imports_when_it_loads_is_installed():
    """third_party/AudioSep does `import pandas` at the top of models/CLAP/training/data.py, which models/clap_encoder.py
    imports. Nothing in the engine imports pandas, so only requirements.txt brings it; without it type to isolate
    answered 500 with "No module named 'pandas'" on a clean install (2026-12-04)."""
    assert "pandas" in _requirements()
