"""Headless split:  .venv\\Scripts\\python cli.py [--mode auto|film|song] [--quick] <file> [more files]  -> projects/<id>/  (same as dropping it on the bench)."""
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
from dekupaj import pipeline  # noqa: E402
from dekupaj.library import Library  # noqa: E402

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    lib = Library(ROOT / "library")
    args = sys.argv[1:]
    mode = "auto"
    quick = "--quick" in args  # songs: stems only (one vocal row, no de-reverb, no lyrics)
    args = [a for a in args if a != "--quick"]
    if "--mode" in args:
        i = args.index("--mode")
        mode = args[i + 1]
        del args[i: i + 2]
    for arg in args:
        src = Path(arg)
        pid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        pdir = ROOT / "projects" / pid
        pdir.mkdir(parents=True)
        shutil.copy2(src, pdir / f"source{src.suffix.lower()}")
        pipeline.save(pdir, {"id": pid, "name": src.name, "source": f"source{src.suffix.lower()}", "created": time.time(),
                             "status": "queued", "stage": "Waiting", "progress": 0, "rows": [], "events": [], "lines": [], "speakers": []})
        p = pipeline.run(pdir, lib, {"mode": mode, "quick": quick})
        print(f"\n{p['status'].upper()}  {pid}  {p.get('timing')}")
        for r in p.get("rows", []):
            print(f"  {r['group']:9s} {r['name']:44s} {r['level']:6.1f} dB  {len(r['items'])} items")
