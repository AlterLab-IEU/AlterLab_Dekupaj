"""The families model on this machine, for the CI smoke test: fetch Gaborformer's code and weights exactly as set-up
does (pinned commit, pinned size and SHA-256), split three seconds of noise with engines.families() on the device the
engine picks (NVIDIA, the Apple GPU or the processor) and check the six stems. GitHub's runners have no usable GPU: on
its Mac runner ten seconds took 1,120 s on the processor; three seconds take about 60 % of that (one model chunk). CI
runners are too small for the whole model set; this one model is what a song and a film's music bed go through, so it
is checked on every platform.
python tools/check_families.py   -> "## families ok <device> ..." or a traceback and exit 1"""
import ast
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.dl import fetch as dl  # noqa: E402
from tools.pins import GABORFORMER  # noqa: E402

# fetch_models.py runs set-up when imported; read its pinned repositories instead
tree = ast.parse((ROOT / "tools" / "fetch_models.py").read_text("utf-8"))
REPOS = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "REPOS"))
repo, sha = REPOS["gaborformer"]
tp = ROOT / "third_party" / "gaborformer"
if not tp.exists():
    with urllib.request.urlopen(f"https://github.com/{repo}/archive/{sha}.zip") as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
        top = z.namelist()[0].split("/")[0]
        z.extractall(tp.parent)
    (tp.parent / top).rename(tp)
url, nbytes, digest = GABORFORMER
dl(url, ROOT / "models" / "gaborformer" / url.rsplit("/", 1)[1], sha256=digest, size=nbytes, label="gaborformer-6s")

import numpy as np  # noqa: E402

from dekupaj import engines  # noqa: E402

SECONDS = 3
x = (np.random.default_rng(0).standard_normal((2, SECONDS * 44100)) * 0.1).astype(np.float32)
t = time.time()
y = engines.families(x)
assert tuple(y) == engines.FAMILY_STEMS, tuple(y)
assert all(v.shape == x.shape and np.isfinite(v).all() for v in y.values()), {k: v.shape for k, v in y.items()}
print(f"## families ok {engines.DEV} {time.time() - t:.1f} s for {SECONDS} s: " + ", ".join(f"{k} {v.shape}" for k, v in y.items()), flush=True)
