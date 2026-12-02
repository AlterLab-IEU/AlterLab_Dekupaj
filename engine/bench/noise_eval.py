"""Does the noise leg help? DnR v3 test (same 22 tracks as tiers.py): dialogue SI-SDR before / after
de-reverb + DeepFilterNet voice, against the clean speech.  python -X utf8 -I bench\\noise_eval.py -> bench/results_noise.json"""
import json
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from dekupaj import engines  # noqa: E402
from dekupaj.audio_io import decode  # noqa: E402
from dekupaj.gpu import free_models  # noqa: E402

sys.argv = sys.argv[:1]
exec(compile(open(here / "score_vi.py", encoding="utf-8").read().split("tiers = json")[0], "score_vi", "exec"))  # load(), si_sdr(), tracks

rows = []
for d in tracks:  # noqa: F821
    mix = decode(d / "mixture.flac")
    ref = load(d / "speech.flac")  # noqa: F821
    dia = engines.split_three(mix)["dialogue"]
    free_models()
    dry, _room = engines.dereverb(dia)
    free_models()
    v100, _ = engines.denoise(dry, 100.0)
    v18, _ = engines.denoise(dry, 18.0)
    r = {"track": d.name}
    for k, x in (("dialogue", dia), ("dry", dry), ("dry_denoise", v100), ("dry_denoise_18db", v18), ("denoise_only", engines.denoise(dia, 100.0)[0])):
        r[k] = si_sdr(x.mean(0), ref)  # noqa: F821
    rows.append(r)
    print(d.name, {k: round(v, 2) for k, v in r.items() if k != "track" and v is not None}, flush=True)
keys = [k for k in rows[0] if k != "track"]
mean = {k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 2) for k in keys}
print("mean", mean)
(here / "results_noise.json").write_text(json.dumps({"mean": mean, "rows": rows}, indent=1), "utf-8")
