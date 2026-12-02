"""Type to isolate, measured: 100 two-sound mixtures from ESC-50 (different classes, 5 s, equal level). Query = the target's
class name ("text") or another clip of the same class ("example"). SI-SDR of the estimate vs the clean target, and the
improvement over doing nothing (the mixture).  python -X utf8 -I bench\\prompt_eval.py -> bench/results_prompt.json"""
import json
import random
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from dekupaj import prompt  # noqa: E402
from dekupaj.audio_io import decode  # noqa: E402

labels = json.loads((here / "esc50" / "labels.json").read_text())
by = {}
for f, c in labels.items():
    by.setdefault(c["category"] if isinstance(c, dict) else c, []).append(f)
classes = sorted(by)
rng = random.Random(7)


def si_sdr(est, ref):
    est, ref = est - est.mean(), ref - ref.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return float(10 * np.log10(np.sum(t ** 2) / (np.sum((est - t) ** 2) + 1e-12) + 1e-12))


def norm(x):
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 0.05


rows = []
for i in range(100):
    ca, cb = rng.sample(classes, 2)
    fa, fa2 = rng.sample(by[ca], 2)
    fb = rng.choice(by[cb])
    a, b, a2 = (norm(decode(here / "esc50" / f)) for f in (fa, fb, fa2))
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    mix = (a + b).astype(np.float32)
    ref = a.mean(0)
    est_t = prompt.extract(mix, ca.replace("_", " "))
    est_e = prompt.extract(mix, None, a2.astype(np.float32))
    r = {"target": ca, "other": cb, "mixture": si_sdr(mix.mean(0), ref), "text": si_sdr(est_t.mean(0), ref), "example": si_sdr(est_e.mean(0), ref)}
    rows.append(r)
    if i % 10 == 9:
        print(i + 1, {k: round(float(np.mean([x[k] for x in rows])), 2) for k in ("mixture", "text", "example")}, flush=True)
mean = {k: round(float(np.mean([x[k] for x in rows])), 2) for k in ("mixture", "text", "example")}
med = {k: round(float(np.median([x[k] - x["mixture"] for x in rows])), 2) for k in ("text", "example")}
out = {"pairs": len(rows), "mean_si_sdr": mean, "median_improvement": med, "rows": rows}
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
(here / "results_prompt.json").write_text(json.dumps(out, indent=1), "utf-8")
