"""Tune v3.SECT on half of the SALAMI set, check on the other half (no GPU: the rows are already split).
.venv\\Scripts\\python -X utf8 -I bench/tune_sections.py"""
import itertools, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "bench"))
import mir_eval  # noqa: E402
from dekupaj import pipeline, v3  # noqa: E402
D = ROOT / "bench" / "data" / "salami"
runs = json.loads((D / "runs.json").read_text("utf-8"))


def ref_intervals(sid):
    rows = []
    for line in (D / f"{sid}_upper.txt").read_text("utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2:
            try: rows.append((float(parts[0]), parts[1].strip()))
            except ValueError: pass
    rows.sort(); t = [x[0] for x in rows]; lab = [x[1] for x in rows]
    iv = np.array([[t[i], t[i + 1]] for i in range(len(t) - 1)]); lb = lab[:-1]
    keep = [i for i, l in enumerate(lb) if l.lower() not in ("silence", "end", "z") and iv[i, 1] > iv[i, 0]]
    return iv[keep], [lb[i] for i in keep]


def score(ref, est):
    (ri, rl), (ei, el) = ref, est
    ei = np.clip(ei, ri[0, 0], ri[-1, 1]); ok = ei[:, 1] > ei[:, 0]; ei = ei[ok]; el = [l for l, k in zip(el, ok) if k]
    t0 = ri[0, 0]; ri = ri - t0; ei = ei - t0
    ri, rl = mir_eval.util.adjust_intervals(ri, rl, t_min=0.0, t_max=ri[-1, 1]); ei, el = mir_eval.util.adjust_intervals(ei, el, t_min=0.0, t_max=ri[-1, 1])
    return [mir_eval.segment.detection(ri, ei, window=0.5, trim=True)[2], mir_eval.segment.detection(ri, ei, window=3.0, trim=True)[2], mir_eval.segment.pairwise(ri, rl, ei, el)[2]]


items = []
for sid, r in runs.items():
    pdir = ROOT / "projects" / r["pid"]; p = pipeline.load(pdir)
    items.append((sid, pdir, p, p.get("practice") or {}, ref_intervals(sid)))
items.sort(key=lambda x: int(x[0]))
A = items[0::2]; B = items[1::2]


def run(group, cfg):
    v3.SECT.update(cfg); out = []
    for sid, pdir, p, pr, ref in group:
        secs = v3.sections(pdir, p, pr)
        est = (np.array([[s["t0"], s["t1"]] for s in secs]), [s["letter"] for s in secs])
        out.append(score(ref, est) + [len(secs), len(ref[0])])
    return np.mean(out, 0)


base = {"thr": 0.35, "gap": 4, "max": 16}
grid = [dict(thr=t, gap=g, max=m) for t, g, m in itertools.product((0.35, 0.6, 0.9), (4, 6, 8), (16, 24, 32))]
res = []
for cfg in grid:
    a = run(A, cfg); res.append((cfg, a))
    print("A", cfg, np.round(a, 3).tolist(), flush=True)
best = max(res, key=lambda x: x[1][1] + 0.5 * x[1][2])           # boundary F@3 s first, labels second
out = {"base_A": np.round(run(A, base), 3).tolist(), "best_cfg": best[0], "best_A": np.round(best[1], 3).tolist(),
       "base_B": np.round(run(B, base), 3).tolist(), "best_B": np.round(run(B, best[0]), 3).tolist(),
       "base_all": np.round(run(items, base), 3).tolist(), "best_all": np.round(run(items, best[0]), 3).tolist(),
       "cols": ["F@0.5", "F@3", "pairwise F", "parts found", "parts annotated"], "split": [[x[0] for x in A], [x[0] for x in B]]}
v3.SECT.update(base)
(ROOT / "bench" / "sections_tune.json").write_text(json.dumps(out, indent=1), "utf-8")
print(json.dumps(out, indent=1))
