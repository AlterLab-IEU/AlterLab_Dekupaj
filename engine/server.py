"""DEKUPAJ (AlterLab) — local server.  .venv\\Scripts\\python server.py  ->  http://127.0.0.1:8790"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import Body, FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from dekupaj import export as ex  # noqa: E402
from dekupaj import naming, pipeline  # noqa: E402
from dekupaj.audio_io import peaks, read_wav, rms_db, write_preview, write_wav  # noqa: E402
from dekupaj.library import Library  # noqa: E402
from dekupaj.localonly import LocalOnly  # noqa: E402

ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT / "projects"
PROJECTS.mkdir(exist_ok=True)
PORT = int(os.environ.get("DEKUPAJ_PORT", "8790"))
library = Library(ROOT / "library")
jobs: "queue.Queue[str]" = queue.Queue()
lock = threading.Lock()
gpu = threading.Lock()  # one GPU job at a time: a split, an isolate, a pitch read
app = FastAPI(title="DEKUPAJ")
app.add_middleware(LocalOnly)  # other web pages get 403: see dekupaj/localonly.py


def _worker() -> None:
    while True:
        pid = jobs.get()
        try:
            pdir = PROJECTS / pid
            if (pdir / "project.json").exists():
                p = pipeline.load(pdir)
                with gpu:
                    pipeline.run(pdir, library, p.get("settings"))
        finally:
            jobs.task_done()


def _pdir(pid: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]+", pid) or not (PROJECTS / pid / "project.json").exists():
        raise HTTPException(404, "no such project")
    return PROJECTS / pid


def _new_project(name: str, ext: str, settings: dict | None = None) -> tuple[str, Path]:
    pid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    pdir = PROJECTS / pid
    pdir.mkdir()
    pipeline.save(pdir, {"id": pid, "name": name, "source": f"source{ext}", "created": time.time(), "status": "queued", "stage": "Waiting",
                         "progress": 0, "rows": [], "events": [], "lines": [], "speakers": [], "settings": settings or {}})
    return pid, pdir


# ---------------------------------------------------------------- undo history (10 steps)
HIST_N = 10


def _hist_begin(pdir: Path, rows: list[dict]) -> dict:
    """Copy the rows an edit is about to change; returns the open history entry."""
    hid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    d = pdir / "rows" / ".hist" / hid
    d.mkdir(parents=True)
    for r in rows:
        shutil.copy2(pdir / r["file"], d / f"{r['id']}.wav")
    return {"id": hid, "rows": [r["id"] for r in rows]}


def _hist_end(pdir: Path, p: dict, e: dict, what: str, added: str | None = None, removed: list[dict] | None = None,
              meta: dict | None = None) -> None:
    d = pdir / "rows" / ".hist" / e["id"]
    if removed:
        e["removed"] = [{"row": r, "index": i} for i, r in removed]
        for i, r in removed:
            shutil.copy2(pdir / r["file"], d / f"{r['id']}.wav")
    if meta:
        (d / "meta.json").write_text(json.dumps(meta), "utf-8")
    e.update(what=what, added=added)
    h = (p.get("history") or []) + [e]
    for old in h[:-HIST_N]:
        shutil.rmtree(pdir / "rows" / ".hist" / old["id"], ignore_errors=True)
    p["history"] = h[-HIST_N:]
    p["undo"] = {"what": what, "steps": len(p["history"]), "added": added}


def _restore_row(pdir: Path, r: dict, src: Path) -> None:
    shutil.copy2(src, pdir / r["file"])
    os.utime(pdir / r["file"])  # copy2 keeps the old date: cached spectrograms would not notice the change
    x = read_wav(pdir / r["file"])
    write_preview(pdir / r["preview"], x)
    r.update(peaks=peaks(x, 3000), level=round(rms_db(x), 1))


# ---------------------------------------------------------------- projects
def _peaks_thumb(p, n=80):
    pk = ((p.get("mix") or {}).get("peaks")) or []
    if not isinstance(pk, list) or not pk:
        return []
    step = len(pk) / n if len(pk) > n else 1
    out = [max(pk[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]) for i in range(min(n, len(pk)))]
    top = max(out) or 1
    return [round(v / top, 3) for v in out]


@app.get("/api/projects")
def list_projects():
    out = []
    for d in sorted(PROJECTS.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        if (d / "project.json").exists():
            try:
                p = pipeline.load(d)
            except (OSError, ValueError):  # empty or cut-off file (disk full, power cut): leave it out, keep the rest
                continue
            out.append({k: p.get(k) for k in ("id", "name", "created", "duration", "status", "stage", "progress", "error", "has_video", "elapsed")}
                       | {"counts": {"rows": len(p.get("rows", [])), "effects": len([e for e in p.get("events", []) if e.get("group") != "dialogue"]),
                                     "lines": len(p.get("lines", [])), "voices": len(p.get("speakers", []))}}
                       | {"mode": p.get("mode") or "film", "quick": bool((p.get("settings") or {}).get("quick")), "peaks": _peaks_thumb(p)})
    return out


@app.post("/api/projects")
async def upload(file: UploadFile = File(...), mode: str = "auto", quick: int = 0):
    ext = Path(file.filename or "input").suffix.lower() or ".bin"
    pid, pdir = _new_project(file.filename or "untitled", ext, {"mode": mode if mode in ("auto", "film", "song") else "auto", "quick": bool(quick)})
    with (pdir / f"source{ext}").open("wb") as f:
        shutil.copyfileobj(file.file, f, length=8 << 20)
    jobs.put(pid)
    return pipeline.load(pdir)


@app.post("/api/projects/from-path")
def from_path(body: dict = Body(...)):
    """Split a file that is already on this machine (watch folder, MCP, batch)."""
    src = Path(str(body.get("path", "")))
    if not src.is_file():
        raise HTTPException(400, "no such file on this machine")
    pid, pdir = _new_project(src.name, src.suffix.lower(), body.get("settings"))
    shutil.copy2(src, pdir / f"source{src.suffix.lower()}")
    jobs.put(pid)
    return {"id": pid}


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    return pipeline.load(_pdir(pid))


@app.post("/api/projects/{pid}/retry")
def retry(pid: str):
    pdir = _pdir(pid)
    (pdir / "CANCEL").unlink(missing_ok=True)
    p = pipeline.load(pdir)
    p.update(status="queued", stage="Waiting", progress=0, error=None)
    pipeline.save(pdir, p)
    jobs.put(pid)
    return {"ok": True}


@app.post("/api/projects/{pid}/cancel")
def cancel(pid: str):
    (_pdir(pid) / "CANCEL").write_text("1")
    return {"ok": True}


@app.delete("/api/projects/{pid}")
def delete(pid: str):
    pdir = _pdir(pid)
    p = pipeline.load(pdir)
    if p.get("status") in ("processing",):
        raise HTTPException(409, "cancel it first")
    shutil.rmtree(pdir)
    return {"ok": True}


# ---------------------------------------------------------------- edits
@app.patch("/api/projects/{pid}/events/{eid}")
def rename_event(pid: str, eid: str, body: dict = Body(...)):
    pdir = _pdir(pid)
    name = str(body.get("name", "")).strip().upper()[:60]
    if not name or name == "UNSURE":
        raise HTTPException(400, "give it a real name")
    with lock:
        p = pipeline.load(pdir)
        idx = next((i for i, e in enumerate(p["events"]) if e["id"] == eid), None)
        if idx is None:
            raise HTTPException(404, "no such sound")
        e = p["events"][idx]
        catid = next((r["CatID"] for r in naming.ucs() if r["name"] == name), None)
        cat = naming.cat_of(catid) if catid else (e["category"] if e["status"] not in ("unsure",) else naming.guess_category(name))
        e.update(name=name, status="renamed", category=cat, catid=catid or e.get("catid"))
        pipeline.save(pdir, p)
        emb = np.load(pdir / "events_clap.npy")
        if idx < len(emb):
            library.add(emb[idx], name, cat, source=f"rename:{pid}")
    return e


@app.patch("/api/projects/{pid}/rows/{rid}")
def rename_row(pid: str, rid: str, body: dict = Body(...)):
    pdir = _pdir(pid)
    name = str(body.get("name", "")).strip().upper()[:60]
    with lock:
        p = pipeline.load(pdir)
        r = next((r for r in p["rows"] if r["id"] == rid), None)
        if not r or not name:
            raise HTTPException(400, "bad row or name")
        r["name"] = name
        for s in p.get("speakers", []):
            if s["id"] == r.get("speaker"):
                s["name"] = name
        pipeline.save(pdir, p)
    return r


@app.post("/api/projects/{pid}/merge")
def merge(pid: str, body: dict = Body(...)):
    """Merge rows of one group into the first: audio summed, items joined, speakers joined."""
    pdir = _pdir(pid)
    ids = list(dict.fromkeys(body.get("ids", [])))
    with lock:
        p = pipeline.load(pdir)
        rows = [r for r in p["rows"] if r["id"] in ids]
        if len(rows) < 2 or len({r["group"] for r in rows}) != 1:
            raise HTTPException(400, "pick two or more rows from the same group")
        keep, others = rows[0], rows[1:]
        e = _hist_begin(pdir, [keep])
        removed = [(p["rows"].index(r), json.loads(json.dumps(r))) for r in others]
        meta = json.loads(json.dumps({"lines": p["lines"], "events": p["events"], "speakers": p.get("speakers", []), "keep": keep}))
        x = read_wav(pdir / keep["file"])
        for r in others:
            x = x + read_wav(pdir / r["file"])
        write_wav(pdir / keep["file"], x)
        write_preview(pdir / keep["preview"], x)
        keep.update(peaks=peaks(x, 3000), level=round(rms_db(x), 1), items=keep["items"] + [i for r in others for i in r["items"]])
        gone = {r["id"] for r in others}
        spk_gone = {r.get("speaker") for r in others if r.get("speaker")}
        for l in p["lines"]:
            if l.get("row") in gone:
                l["row"] = keep["id"]
            if l["speaker"] in spk_gone and keep.get("speaker"):
                l["speaker"] = keep["speaker"]
        for ev in p["events"]:  # not `e`: that is the history entry _hist_end needs
            if ev.get("row") in gone:
                ev["row"] = keep["id"]
        p["speakers"] = [s for s in p.get("speakers", []) if s["id"] not in spk_gone]
        p["rows"] = [r for r in p["rows"] if r["id"] not in gone]
        _hist_end(pdir, p, e, f"merged {len(rows)} rows into {keep['name']}", removed=removed, meta=meta)
        for r in others:
            (pdir / r["file"]).unlink(missing_ok=True)
            (pdir / r["preview"]).unlink(missing_ok=True)
        pipeline.save(pdir, p)
    return p


@app.post("/api/projects/{pid}/move")
def move_region(pid: str, body: dict = Body(...)):
    """Move what a row holds between t0 and t1 into another row (10 ms fades). The rows still sum to the mix."""
    import shutil as _sh

    from dekupaj.audio_io import SR as _SR, envelope as _env

    pdir = _pdir(pid)
    a_id, b_id = body.get("from"), body.get("to")
    t0, t1 = float(body.get("t0", 0)), float(body.get("t1", 0))
    if t1 - t0 < 0.02 or a_id == b_id:
        raise HTTPException(400, "pick a region of at least 20 ms and another row")
    with lock:
        p = pipeline.load(pdir)
        ra = next((r for r in p["rows"] if r["id"] == a_id), None)
        rb = next((r for r in p["rows"] if r["id"] == b_id), None)
        if not ra or not rb:
            raise HTTPException(400, "no such row")
        xa, xb = read_wav(pdir / ra["file"]), read_wav(pdir / rb["file"])
        seg = xa * _env(xa.shape[1], [(max(0.0, t0), min(xa.shape[1] / _SR, t1))], fade=0.01)[None]
        if rms_db(seg) < -70:
            raise HTTPException(422, f"nothing to move: {ra['name']} is silent there")
        e = _hist_begin(pdir, [ra, rb])
        xa, xb = xa - seg, xb + seg
        for r, x in ((ra, xa), (rb, xb)):
            write_wav(pdir / r["file"], x)
            write_preview(pdir / r["preview"], x)
            r.update(peaks=peaks(x, 3000), level=round(rms_db(x), 1))
        _hist_end(pdir, p, e, f"moved {t1 - t0:.2f} s from {ra['name']} to {rb['name']}")
        pipeline.save(pdir, p)
    return p


@app.post("/api/projects/{pid}/extract")
def extract_sound(pid: str, body: dict = Body(...)):
    """Pull what the text describes (or what sounds like the example region) out of one row into a new row."""
    import re as _re
    import shutil as _sh

    from dekupaj import prompt
    from dekupaj.audio_io import SR as _SR, crop as _crop, envelope as _env
    from dekupaj.gpu import free_models, retry_oom

    pdir = _pdir(pid)
    text = (body.get("text") or "").strip()[:120] or None
    exm = body.get("example")
    if not text and not exm:
        raise HTTPException(400, "type what to isolate, or mark an example region")
    with lock:
        p = pipeline.load(pdir)
        src = next((r for r in p["rows"] if r["id"] == body.get("row")), None)
        if not src:
            raise HTTPException(400, "pick the row to search in")
        x = read_wav(pdir / src["file"])
        example = None
        if exm:
            er = next((r for r in p["rows"] if r["id"] == exm.get("row")), src)
            t0, t1 = float(exm.get("t0", 0)), float(exm.get("t1", 0))
            if t1 - t0 < 0.2:
                raise HTTPException(400, "mark at least 0.2 s as the example")
            example = _crop(read_wav(pdir / er["file"]), t0, t1)
    if not gpu.acquire(timeout=2):
        raise HTTPException(409, "the GPU is busy splitting a file — isolate when it is done")
    try:
        free_models()
        y = retry_oom(prompt.extract, x, text, example)
    finally:
        gpu.release()
    lim = body.get("t0"), body.get("t1")
    if lim[0] is not None and lim[1] is not None and float(lim[1]) > float(lim[0]):
        y = y * _env(x.shape[1], [(float(lim[0]), float(lim[1]))], fade=0.02)[None]
    if rms_db(y) < -70:
        raise HTTPException(422, f"nothing like that in {src['name']}")
    with lock:
        p = pipeline.load(pdir)
        src = next((r for r in p["rows"] if r["id"] == src["id"]), None)  # the project was read again: same row, new dict
        if src is None:
            raise HTTPException(409, "that row changed while isolating")
        e = _hist_begin(pdir, [src])
        slug = _re.sub(r"[^a-z0-9]+", "_", (text or "like").lower()).strip("_")[:24] or "sound"
        rid, k = f"p_{slug}", 2
        while any(r["id"] == rid for r in p["rows"]):
            rid, k = f"p_{slug}_{k}", k + 1
        label = (text or f"like {src['name']} {exm.get('t0', 0):.1f}s").upper()[:40]
        rest = x - y
        row = {"id": rid, "group": src["group"], "name": label, "file": f"rows/{rid}.wav", "preview": f"preview/{rid}.flac",
               "items": [], "kind": "prompt", "prompt": {"text": text, "from": src["id"], "example": exm}}
        for r, a in ((src, rest), (row, y)):
            write_wav(pdir / r["file"], a)
            write_preview(pdir / r["preview"], a)
            r.update(peaks=peaks(a, 3000), level=round(rms_db(a), 1))
        p["rows"].insert(p["rows"].index(src) + 1, row)
        _hist_end(pdir, p, e, f"isolated {label} from {src['name']}", added=rid)
        pipeline.save(pdir, p)
    return p


@app.get("/api/projects/{pid}/spec/{rid}.png")
def row_spectrogram(pid: str, rid: str):
    from dekupaj import spectral

    pdir = _pdir(pid)
    p = pipeline.load(pdir)
    r = next((r for r in p["rows"] if r["id"] == rid), None)
    if not r:
        raise HTTPException(404, "no such row")
    f = spectral.picture(pdir / r["file"], pdir / "preview" / f"spec_{rid}.png")
    return FileResponse(f, media_type="image/png", headers={"Cache-Control": "no-cache"})


@app.post("/api/projects/{pid}/specmove")
def spectral_move(pid: str, body: dict = Body(...)):
    """Move a time x frequency box of sound from one row to another (soft edges); undo restores both rows."""
    import shutil as _sh

    from dekupaj import spectral

    pdir = _pdir(pid)
    a_id, b_id = body.get("from"), body.get("to")
    t0, t1 = sorted((float(body.get("t0", 0)), float(body.get("t1", 0))))
    f0, f1 = sorted((float(body.get("f0", 30)), float(body.get("f1", 20000))))
    if t1 - t0 < 0.02 or f1 / max(f0, 1) < 1.05 or a_id == b_id:
        raise HTTPException(400, "draw a box at least 20 ms wide and pick another row")
    with lock:
        p = pipeline.load(pdir)
        ra = next((r for r in p["rows"] if r["id"] == a_id), None)
        rb = next((r for r in p["rows"] if r["id"] == b_id), None)
        if not ra or not rb:
            raise HTTPException(400, "no such row")
        xa, xb = read_wav(pdir / ra["file"]), read_wav(pdir / rb["file"])
        seg = spectral.cut_box(xa, t0, t1, f0, f1)
        if rms_db(seg) < -70:
            raise HTTPException(422, f"nothing to move: {ra['name']} is silent in that box")
        e = _hist_begin(pdir, [ra, rb])
        xa, xb = xa - seg, xb + seg
        for r, x in ((ra, xa), (rb, xb)):
            write_wav(pdir / r["file"], x)
            write_preview(pdir / r["preview"], x)
            r.update(peaks=peaks(x, 3000), level=round(rms_db(x), 1))
        _hist_end(pdir, p, e, f"moved {f0:.0f}-{f1:.0f} Hz x {t1 - t0:.2f} s from {ra['name']} to {rb['name']}")
        pipeline.save(pdir, p)
    return p


@app.get("/api/projects/{pid}/practice")
def practice_info(pid: str, fresh: int = 0):
    """Beats, bars and chords from the stems (song mode); worked out once, then kept in the project."""
    from dekupaj import practice

    pdir = _pdir(pid)
    p = pipeline.load(pdir)
    if p.get("status") != "ready":
        raise HTTPException(409, "still splitting")
    if fresh or not p.get("practice") or "v3" not in p["practice"]:
        info = practice.analyse(pdir, p)
        info["v3"] = True
        with lock:
            p = pipeline.load(pdir)
            p["practice"] = info
            if info.get("bpm"):
                p.setdefault("music", {})["bpm"] = info["bpm"]  # the grid the bench and the MIDI use
            p.pop("sections", None)
            pipeline.save(pdir, p)
    return p["practice"]


@app.get("/api/projects/{pid}/sections")
def song_sections(pid: str, fresh: int = 0):
    from dekupaj import v3

    pdir = _pdir(pid)
    pr = practice_info(pid)
    p = pipeline.load(pdir)
    if fresh or not p.get("sections"):
        secs = v3.sections(pdir, p, pr)
        with lock:
            p = pipeline.load(pdir)
            p["sections"] = secs
            pipeline.save(pdir, p)
    return p["sections"]


@app.get("/api/projects/{pid}/pitch/{rid}")
def row_pitch(pid: str, rid: str):
    """The row's pitch every 10 ms (MIDI note numbers, null when unvoiced) and the notes cut from it."""
    from dekupaj import v3

    pdir = _pdir(pid)
    p = pipeline.load(pdir)
    r = next((r for r in p["rows"] if r["id"] == rid), None)
    if not r:
        raise HTTPException(404, "no such row")
    f = pdir / "preview" / f"pitch_{rid}.json"
    if f.exists() and f.stat().st_mtime >= (pdir / r["file"]).stat().st_mtime:
        return FileResponse(f, media_type="application/json")
    if not gpu.acquire(timeout=2):
        raise HTTPException(409, "the GPU is busy splitting a file — try again when it is done")
    try:
        out = v3.vocal_pitch(pdir, r)
    finally:
        gpu.release()
    f.write_text(json.dumps(out), "utf-8")
    return out


@app.get("/api/projects/{pid}/pads")
def song_pads(pid: str, fresh: int = 0):
    from dekupaj import v3

    pdir = _pdir(pid)
    f = pdir / "pads" / "pads.json"
    if f.exists() and not fresh:
        return json.loads(f.read_text("utf-8"))
    pr = practice_info(pid)
    secs = song_sections(pid)
    return v3.pads(pdir, pipeline.load(pdir), pr, secs)


@app.post("/api/projects/{pid}/replace")
def replace_drum(pid: str, body: dict = Body(...)):
    """A one-shot (a pad, or a file on this machine) retriggered on a drum row's hits, as a new row next to it."""
    from dekupaj import v3
    from dekupaj.audio_io import decode

    pdir = _pdir(pid)
    p = pipeline.load(pdir)
    src = next((r for r in p["rows"] if r["id"] == body.get("row")), None)
    if not src:
        raise HTTPException(400, "pick the row to replace")
    if body.get("pad"):
        meta = json.loads((pdir / "pads" / "pads.json").read_text("utf-8"))
        pad = next((q for q in meta["pads"] if int(q["slot"]) == int(body["pad"])), None)
        if not pad or pad["kind"] != "oneshot":
            raise HTTPException(400, "pick a one-shot pad (loops cannot replace hits)")
        shot, label = read_wav(pdir / pad["file"]), pad["name"]
    elif body.get("path") and Path(str(body["path"])).is_file():
        shot, label = decode(Path(str(body["path"]))), Path(str(body["path"])).stem.upper()
    else:
        raise HTTPException(400, "pick a pad or a sound file")
    shot = shot[:, : int(2.0 * 44100)]
    y = v3.replace(pdir, src, shot)
    if rms_db(y) < -70:
        raise HTTPException(422, f"no hits found in {src['name']}")
    with lock:
        p = pipeline.load(pdir)
        src = next((r for r in p["rows"] if r["id"] == src["id"]), None)
        e = _hist_begin(pdir, [])
        rid, k = f"x_{src['id']}", 2
        while any(r["id"] == rid for r in p["rows"]):
            rid, k = f"x_{src['id']}_{k}", k + 1
        row = {"id": rid, "group": src["group"], "name": f"{src['name']} · {label}"[:48], "file": f"rows/{rid}.wav",
               "preview": f"preview/{rid}.flac", "items": [], "kind": "added", "replaces": src["id"]}
        write_wav(pdir / row["file"], y)
        write_preview(pdir / row["preview"], y)
        row.update(peaks=peaks(y, 3000), level=round(rms_db(y), 1))
        p["rows"].insert(p["rows"].index(src) + 1, row)
        _hist_end(pdir, p, e, f"replaced {src['name']} with {label}", added=rid)
        pipeline.save(pdir, p)
    return p


@app.post("/api/projects/{pid}/undo")
def undo_move(pid: str):
    pdir = _pdir(pid)
    with lock:
        p = pipeline.load(pdir)
        if p.get("history"):
            e = p["history"].pop()
            d = pdir / "rows" / ".hist" / e["id"]
            if (d / "meta.json").exists():
                meta = json.loads((d / "meta.json").read_text("utf-8"))
                p["lines"], p["events"], p["speakers"] = meta["lines"], meta["events"], meta["speakers"]
                keep = meta.get("keep")
                if keep:
                    for i, r in enumerate(p["rows"]):
                        if r["id"] == keep["id"]:
                            p["rows"][i] = keep
            if e.get("added"):
                add = next((r for r in p["rows"] if r["id"] == e["added"]), None)
                if add:
                    p["rows"].remove(add)
                    for k in ("file", "preview"):
                        (pdir / add[k]).unlink(missing_ok=True)
            for item in sorted(e.get("removed") or [], key=lambda q: q["index"]):
                r = item["row"]
                p["rows"].insert(min(item["index"], len(p["rows"])), r)
            for rid in e["rows"] + [q["row"]["id"] for q in e.get("removed") or []]:
                r = next((r for r in p["rows"] if r["id"] == rid), None)
                if r is not None and (d / f"{rid}.wav").exists():
                    _restore_row(pdir, r, d / f"{rid}.wav")
            shutil.rmtree(d, ignore_errors=True)
            if p["history"]:
                last = p["history"][-1]
                p["undo"] = {"what": last["what"], "steps": len(p["history"]), "added": last.get("added")}
            else:
                p.pop("undo", None)
            pipeline.save(pdir, p)
            return p
        u = p.get("undo")
        if not u:
            raise HTTPException(400, "nothing to undo")
        if u.get("added"):  # an isolate: drop the new row, the source gets its audio back below
            add = next((r for r in p["rows"] if r["id"] == u["added"]), None)
            if add:
                p["rows"].remove(add)
                for k in ("file", "preview"):
                    (pdir / add[k]).unlink(missing_ok=True)
        for rid in u.get("rows", []):
            r = next((r for r in p["rows"] if r["id"] == rid), None)
            src = pdir / "rows" / ".undo" / f"{rid}.wav"
            if r is not None and src.exists():
                _restore_row(pdir, r, src)
        p.pop("undo")
        pipeline.save(pdir, p)
    return p


@app.get("/api/projects/{pid}/search")
def search(pid: str, q: str):
    pdir = _pdir(pid)
    p = pipeline.load(pdir)
    emb = np.load(pdir / "events_clap.npy") if (pdir / "events_clap.npy").exists() else np.zeros((0, 512))
    hits = naming.search(q, emb, top=15)
    ev = p["events"]
    out = [{"id": ev[i]["id"], "score": round(s, 3), "name": ev[i]["name"], "t0": ev[i]["t0"], "t1": ev[i]["t1"], "row": ev[i].get("row")}
           for i, s in hits if i < len(ev)]
    words = q.lower().split()
    lines = [{"id": l["id"], "t0": l["t0"], "t1": l["t1"], "text": l["text"], "row": l.get("row")}
             for l in p["lines"] if all(w in l["text"].lower() for w in words)]
    return {"sounds": out, "lines": lines}


@app.post("/api/projects/{pid}/export")
def do_export(pid: str, body: dict = Body(...)):
    pdir = _pdir(pid)
    p = pipeline.load(pdir)
    if p.get("status") != "ready":
        raise HTTPException(409, "still splitting")
    if body.get("kind") == "pads":
        import zipfile as _zf

        meta = song_pads(pid)
        key = (meta.get("key") or "").replace(" minor", "m").replace(" major", "").replace("#", "s")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = pdir / "exports" / f"{ex._safe(Path(p['name']).stem)}_pads_{stamp}.zip"
        out.parent.mkdir(exist_ok=True)
        with _zf.ZipFile(out, "w", _zf.ZIP_DEFLATED) as z:
            for q in meta["pads"]:
                tag = "oneshot" if q["kind"] == "oneshot" else f"loop_{q.get('bars', 1)}bar"
                z.write(pdir / q["file"], f"{q['slot']:02d}_{ex._safe(q['name'])}_{tag}_{round(float(meta['bpm']))}bpm_{key}.wav")
            z.writestr("README.txt", f"DEKUPAJ pads · {meta['bpm']} BPM · {meta.get('key', '')} · loops are bar-exact from the song's own grid\n")
        return {"url": f"/files/{pid}/exports/{out.name}", "name": out.name, "path": str(out)}
    try:
        out = ex.export(pdir, p, body.get("kind", "mix"), body.get("format", "wav"), body.get("state", {}),
                        body.get("catalog", "csv"), body.get("subtitles", "srt"), loudness=body.get("loudness", "none"),
                        practice=body.get("practice"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"url": f"/files/{pid}/exports/{out.name}", "name": out.name, "path": str(out)}


# ---------------------------------------------------------------- library
@app.get("/api/library")
def library_info():
    return {"count": len(library), "sources": {s: sum(1 for m in library.meta if m["source"].startswith(s)) for s in ("rename", "folder")}}


@app.post("/api/library/import")
def library_import(body: dict = Body(...)):
    folder = Path(str(body.get("folder", "")))
    if not folder.is_dir():
        raise HTTPException(400, "not a folder on this machine")
    with lock:
        n = library.import_folder(folder)
    return {"added": n, "count": len(library)}


@app.get("/api/ucs")
def ucs_list():
    return [{"catid": r["CatID"], "name": r["name"], "category": r["Category"]} for r in naming.ucs()]


@app.get("/files/{pid}/{path:path}")
def files(pid: str, path: str):
    pdir = _pdir(pid)
    f = (pdir / path).resolve()
    if pdir.resolve() not in f.parents or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, filename=f.name if path.startswith("exports/") else None)


@app.get("/api/ping")
def ping():
    return {"ok": True, "app": "DEKUPAJ"}


class _Web(StaticFiles):
    """The bench's own HTML, JS and CSS: revalidate on every load, so an updated engine shows after a reload."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/", _Web(directory=ROOT / "web", html=True), name="web")


def _alive(pid) -> bool:
    """Is that process still running? (Windows: OpenProcess + exit code; elsewhere: signal 0.)"""
    if not pid or int(pid) == os.getpid():
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _requeue() -> None:
    for d in PROJECTS.iterdir():
        if (d / "project.json").exists():
            try:
                p = pipeline.load(d)
            except (OSError, ValueError):
                continue
            if p.get("status") == "queued" or (p.get("status") == "processing" and not _alive(p.get("pid"))):
                jobs.put(p["id"])


if __name__ == "__main__":
    threading.Thread(target=_worker, daemon=True).start()
    _requeue()
    print(f"DEKUPAJ on http://127.0.0.1:{PORT}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
