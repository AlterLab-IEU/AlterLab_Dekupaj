"""Watch folder: drop files in inbox/, collect deliverables in outbox/<file>/.  Needs server.py running.

    .venv\\Scripts\\python watch.py [--inbox D:\\in] [--outbox D:\\out] [--kinds stems,me,timeline,subtitles,cues,catalog]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API = "http://127.0.0.1:8790"
MEDIA = {".wav", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".mp4", ".mov", ".mxf", ".mkv", ".webm"}


def call(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def stable(p: Path) -> bool:
    a = p.stat().st_size
    time.sleep(1.0)
    return p.exists() and p.stat().st_size == a and a > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inbox", default=str(ROOT / "inbox"))
    ap.add_argument("--outbox", default=str(ROOT / "outbox"))
    ap.add_argument("--kinds", default="stems,me,timeline,subtitles,cues,catalog")
    a = ap.parse_args()
    inbox, outbox = Path(a.inbox), Path(a.outbox)
    done_dir, failed_dir = inbox / "_done", inbox / "_failed"
    for d in (inbox, outbox, done_dir, failed_dir):
        d.mkdir(parents=True, exist_ok=True)
    kinds = [k.strip() for k in a.kinds.split(",") if k.strip()]
    pending: dict[str, Path] = {}
    print(f"DEKUPAJ watch: {inbox} -> {outbox}  ({', '.join(kinds)})")
    while True:
        for f in sorted(inbox.iterdir()):
            if f.is_file() and f.suffix.lower() in MEDIA and f not in pending.values() and stable(f):
                pid = call("/api/projects/from-path", {"path": str(f)})["id"]
                pending[pid] = f
                print(f"queued {f.name} -> {pid}")
        for pid, f in list(pending.items()):
            p = call(f"/api/projects/{pid}")
            if p["status"] == "error":
                print(f"FAILED {f.name}: {p.get('error')}  (moved to {failed_dir.name}/)")
                shutil.move(str(f), failed_dir / f.name)  # left in the inbox it would be queued again on every pass
                pending.pop(pid)
            elif p["status"] == "ready":
                dest = outbox / f.stem
                dest.mkdir(parents=True, exist_ok=True)
                for k in kinds:
                    body = {"kind": k, "format": {"subtitles": "srt", "catalog": "csv", "cues": "csv"}.get(k, "wav"), "state": {}}
                    try:
                        r = call(f"/api/projects/{pid}/export", body)
                        shutil.copy2(r["path"], dest / r["name"])
                    except Exception as e:  # noqa: BLE001
                        print(f"  {k} failed: {e}")
                shutil.move(str(f), done_dir / f.name)
                pending.pop(pid)
                print(f"done {f.name} -> {dest}")
        time.sleep(3)


if __name__ == "__main__":
    main()
