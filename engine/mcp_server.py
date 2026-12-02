"""DEKUPAJ as an MCP server (stdio), so Claude can split, search, rename and export.  Needs server.py running on :8790.

Register (Claude Code):  claude mcp add dekupaj -- <DEKUPAJ>/.venv/bin/python <DEKUPAJ>/mcp_server.py
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

from mcp.server.fastmcp import FastMCP

API = "http://127.0.0.1:8790"
mcp = FastMCP("dekupaj")


def _call(path: str, body: dict | None = None, method: str | None = None) -> dict | list:
    req = urllib.request.Request(API + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method=method or ("POST" if body is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(json.loads(e.read() or b"{}").get("detail", str(e))) from e
    except urllib.error.URLError as e:
        raise RuntimeError("DEKUPAJ is not running: start it with run.cmd (http://127.0.0.1:8790)") from e


@mcp.tool()
def list_projects() -> list:
    """List DEKUPAJ projects with status, length and counts of rows, voices, lines and effects."""
    return _call("/api/projects")


@mcp.tool()
def split_file(path: str, wait: bool = True, quick: bool = False) -> dict:
    """Split a film or audio file on this machine into music, dialogue and effects, then instruments, speakers and named sounds.
    quick=True (songs): stems only, one vocal row, no vocal de-reverb, no lyrics; about 40 % faster.
    With wait=True, returns the summary when done (a 75 s clip takes about 30 s on the RTX 5090)."""
    pid = _call("/api/projects/from-path", {"path": path, "settings": {"quick": quick}})["id"]
    if not wait:
        return {"id": pid, "status": "queued"}
    while True:
        p = _call(f"/api/projects/{pid}")
        if p["status"] in ("ready", "error"):
            return project_summary(pid)
        time.sleep(2)


@mcp.tool()
def project_summary(project_id: str) -> dict:
    """Rows, speakers, transcript lines, music cues and every named sound (with UCS CatID and status) of a project."""
    p = _call(f"/api/projects/{project_id}")
    if p["status"] != "ready":
        return {k: p.get(k) for k in ("id", "name", "status", "stage", "progress", "error")}
    spk = {s["id"]: s["name"] for s in p.get("speakers", [])}
    return {
        "id": p["id"], "name": p["name"], "duration": p["duration"], "timing": p.get("timing"),
        "rows": [{"id": r["id"], "group": r["group"], "name": r["name"], "level_db": r["level"], "items": len(r["items"])} for r in p["rows"]],
        "speakers": [{"id": s["id"], "name": s["name"], "f0": s.get("f0")} for s in p.get("speakers", [])],
        "lines": [{"id": l["id"], "t0": l["t0"], "t1": l["t1"], "speaker": spk.get(l["speaker"]), "text": l["text"]} for l in p["lines"]],
        "sounds": [{"id": e["id"], "t0": e["t0"], "t1": e["t1"], "name": e["name"], "ucs": e.get("catid"), "status": e["status"],
                    "guesses": e.get("guesses")} for e in p["events"] if e.get("group") != "dialogue"],
        "music_cues": p.get("cues", []),
    }


@mcp.tool()
def rename_sound(project_id: str, sound_id: str, name: str) -> dict:
    """Rename a sound (use a UCS name like 'DOORS · WOOD' when one fits). DEKUPAJ learns it for future files."""
    return _call(f"/api/projects/{project_id}/events/{sound_id}", {"name": name}, method="PATCH")


@mcp.tool()
def rename_row(project_id: str, row_id: str, name: str) -> dict:
    """Rename a row, e.g. a speaker row to the character's name."""
    return _call(f"/api/projects/{project_id}/rows/{row_id}", {"name": name}, method="PATCH")


@mcp.tool()
def search(project_id: str, query: str) -> dict:
    """Find sounds that sound like a description (CLAP) and transcript lines containing the words."""
    return _call(f"/api/projects/{project_id}/search?q={urllib.parse.quote(query)}")


@mcp.tool()
def export(project_id: str, kind: str = "stems", format: str = "wav", state: dict | None = None) -> dict:  # noqa: A002
    """Export. kind: mix | me | dx | stems | clips | timeline | subtitles | cues | catalog.
    format: wav aiff flac mp3 m4a mp4 mov (audio kinds), srt|vtt (subtitles), csv|md|json (catalog).
    state (optional): {"rows": {id: {"mute","solo","volume","bleed"}}, "groups": {...}, "events": {id: {...}}}. Returns the file path."""
    body = {"kind": kind, "format": format, "state": state or {}}
    if kind == "catalog":
        body["catalog"] = format
    if kind == "subtitles":
        body["subtitles"] = format
    return _call(f"/api/projects/{project_id}/export", body)


if __name__ == "__main__":
    mcp.run()
