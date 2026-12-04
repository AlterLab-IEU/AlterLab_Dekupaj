"""Exports.

mix       one track: what the bench plays (WAV/BWF, AIFF, FLAC, MP3, M4A, MP4/MOV with picture)
me        music and effects without dialogue (the dubbing deliverable)
dx        dialogue only
stems     one full-length, sample-aligned BWF per row (timecode stamped), zipped
clips     every sound and line as its own timed file, in folders per row
timeline  stems + an AAF, an FCP 7 XML and an OTIO timeline with every sound and line as a named clip
subtitles SRT or VTT from the timed lines, speaker names included (songs: also LRC karaoke lyrics and plain TXT)
inst      song: everything but the vocals            acap   song: the vocals alone
groups    one file per group (drums, bass, guitars... or music / dialogue / effects), zipped
midi      MIDI: every pitched row transcribed (Basic Pitch), drums mapped to General MIDI, one file per row + one multitrack
cues      music cue sheet (CSV)
upmix     5.1 or 7.1: one interleaved WAV (speaker mask set) + mono BWFs per channel, fold-down checked
catalog   CSV, JSON or Markdown list of everything
Mute, solo, volume and bleed from the bench are baked in, per row and per sound.
"""
from __future__ import annotations

import csv
import io
import json
import re
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

from .audio_io import SR, crop, encode, envelope, read_wav, rms_db, write_wav
from .bwf import is_drop, seconds_to_tc, tc_rate, tc_to_seconds, write_bwf

BLEED_MAX = 0.4
# name: (integrated target, true-peak ceiling dBTP, measure on dialogue only)
LOUDNESS = {"ebu": (-23.0, -1.0, False), "atsc": (-24.0, -2.0, False), "drama": (-27.0, -2.0, True), "stream": (-14.0, -1.0, False)}


def _true_peak_db(x: np.ndarray) -> float:
    from scipy.signal import resample_poly

    return float(20 * np.log10(np.max(np.abs(resample_poly(x, 4, 1, axis=1))) + 1e-12))


def loudness_gain(pdir: Path, p: dict, st: dict, target: str) -> tuple[float, str]:
    """One gain for the whole delivery (mix and every stem alike, so stems still sum to the mix), from the bench mix:
    meet the integrated target, unless the true-peak ceiling says less. The drama target measures dialogue only."""
    if target not in LOUDNESS:
        return 1.0, ""
    import pyloudnorm as pyln

    goal, ceiling, dialogue_gated = LOUDNESS[target]
    mix = render_mix(pdir, p, st)
    meas_src = render_mix(pdir, p, st, {"dialogue", "vocals"} & {r["group"] for r in p["rows"]}) if dialogue_gated else mix
    meter = pyln.Meter(SR)
    lufs = meter.integrated_loudness(meas_src.T.astype(np.float64))
    if not np.isfinite(lufs):
        return 1.0, f"{target}: nothing to measure"
    g_db = goal - lufs
    tp = _true_peak_db(mix) + g_db
    note = f"{target.upper()}: measured {lufs:.1f} LUFS{' (dialogue)' if dialogue_gated else ''}, gain {g_db:+.1f} dB"
    if tp > ceiling:
        g_db -= tp - ceiling
        note += f", held to {ceiling:g} dBTP (true peak) -> {lufs + g_db:.1f} LUFS"
    else:
        note += f", true peak {tp:.1f} dBTP"
    return float(10 ** (g_db / 20)), note


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9 ._()-]+", "-", s).strip().replace(" ", "_")[:80] or "untitled"


# ---------------------------------------------------------------- bench state -> audio
def _solo_any(st: dict) -> bool:
    return any(v.get("solo") for part in ("rows", "groups", "events") for v in st.get(part, {}).values())


def row_gain(p: dict, st: dict, row: dict, force: set[str] | None = None) -> float:
    if force is not None:
        return 1.0 if row["group"] in force else 0.0
    rs, gs = st.get("rows", {}).get(row["id"], {}), st.get("groups", {}).get(row["group"], {})
    if rs.get("mute") or gs.get("mute"):
        return 0.0
    if _solo_any(st):
        soloed_event_here = any(st.get("events", {}).get(i, {}).get("solo") for i in row["items"])
        if not (rs.get("solo") or gs.get("solo") or soloed_event_here):
            return 0.0
    return 10 ** ((float(rs.get("volume", 0)) + float(gs.get("volume", 0))) / 20)


def event_multiplier(p: dict, st: dict, row: dict, n: int, force: set[str] | None = None) -> np.ndarray | None:
    """Per-sound gain over a row's length (None = all 1)."""
    if force is not None:
        return None
    es = st.get("events", {})
    items = [i for i in row["items"] if i in es]
    soloed = [i for i in row["items"] if es.get(i, {}).get("solo")]
    row_solo = st.get("rows", {}).get(row["id"], {}).get("solo") or st.get("groups", {}).get(row["group"], {}).get("solo")
    if not items and not soloed:
        return None
    timing = {e["id"]: (e["t0"], e["t1"]) for e in p.get("events", [])}
    timing.update({l["id"]: (l["t0"], l["t1"]) for l in p.get("lines", [])})
    mult = np.ones(n, np.float32)
    if soloed and not row_solo:
        mult = envelope(n, [timing[i] for i in soloed if i in timing], fade=0.01)
    for i in items:
        if i not in timing:
            continue
        s = es[i]
        g = 0.0 if s.get("mute") else 10 ** (float(s.get("volume", 0)) / 20)
        if g == 1.0:
            continue
        env = envelope(n, [timing[i]], fade=0.01)
        mult = mult * (1 - env) + mult * g * env
    return mult


def render_row(pdir: Path, p: dict, st: dict, row: dict, mix: np.ndarray, force: set[str] | None = None) -> np.ndarray:
    x = read_wav(pdir / row["file"])
    g = row_gain(p, st, row, force)
    if g == 0:
        return np.zeros_like(x)
    b = 0.0 if force is not None else float(st.get("rows", {}).get(row["id"], {}).get("bleed", 0)) / 10 * BLEED_MAX
    if force is None:  # the bench's channel strip (EQ, dynamics, de-ess, limit) on the row, before bleed
        from . import strip

        x = strip.apply(x, st.get("rows", {}).get(row["id"], {}).get("fx"))
    y = g * ((1 - b) * x + b * mix)
    m = event_multiplier(p, st, row, x.shape[1], force)
    y = y * m[None] if m is not None else y
    pan = 0.0 if force is not None else float(st.get("rows", {}).get(row["id"], {}).get("pan", 0) or 0)
    return stereo_pan(y, pan)


def stereo_pan(y: np.ndarray, pan: float) -> np.ndarray:
    """Web Audio StereoPannerNode law for a stereo input, so the bench and the export agree."""
    pan = max(-1.0, min(1.0, float(pan)))
    if abs(pan) < 1e-6 or y.shape[0] != 2:
        return y
    xp = pan + 1 if pan <= 0 else pan
    gl, gr = np.cos(xp * np.pi / 2), np.sin(xp * np.pi / 2)
    L, R = y[0], y[1]
    if pan <= 0:
        return np.stack([L + R * gl, R * gr]).astype(y.dtype)
    return np.stack([L * gl, R + L * gr]).astype(y.dtype)


def render_mix(pdir: Path, p: dict, st: dict, force: set[str] | None = None) -> np.ndarray:
    mix = read_wav(pdir / "mix.wav")
    acc = np.zeros_like(mix)
    for r in p["rows"]:
        acc += render_row(pdir, p, st, r, mix, force)
    return acc


# ---------------------------------------------------------------- helpers
def _tc(p: dict) -> tuple[float, float, bool]:
    """Frame rate, where the file starts on the source's timecode clock (seconds), and whether that clock is drop-frame."""
    pi = p.get("picture_info") or {}
    fps = float(pi.get("fps") or 25.0)
    tc = pi.get("tc_start") or "00:00:00:00"
    return fps, tc_to_seconds(tc, fps), is_drop(tc, fps)


def _group_ids(p: dict) -> list[str]:
    return [g["id"] for g in p.get("groups", [])] or ["music", "dialogue", "effects"]


def _bwf_or_encode(x: np.ndarray, dst_base: Path, fmt: str, p: dict, track: str, note: str, offset_s: float = 0.0) -> Path:
    fps, start, drop = _tc(p)
    if fmt in ("wav", "bwf"):
        return write_bwf(Path(str(dst_base) + ".wav"), x, SR, start_seconds=start + offset_s, fps=fps,
                         project="DEKUPAJ", scene=Path(p["name"]).stem, track=track, note=note, drop=drop)
    with tempfile.TemporaryDirectory() as td:
        w = Path(td) / "x.wav"
        write_wav(w, x)
        return encode(w, dst_base, fmt)


def _items(p: dict) -> list[dict]:
    rows = {r["id"]: r for r in p["rows"]}
    spk = {s["id"]: s["name"] for s in p.get("speakers", [])}
    out = []
    for e in p["events"]:
        out.append({"type": "effect" if e.get("group") != "dialogue" else "vocal sound", "id": e["id"], "start": e["t0"], "end": e["t1"],
                    "group": (e.get("group") or "effects").upper(), "track": rows.get(e.get("row"), {}).get("name", ""),
                    "name": e["name"], "ucs_catid": e.get("catid", ""), "ucs_category": e.get("category", ""), "status": e["status"],
                    "guesses": " / ".join(e.get("guesses", [])), "text": ""})
    for l in p["lines"]:
        out.append({"type": "line", "id": l["id"], "start": l["t0"], "end": l["t1"], "group": "DIALOGUE",
                    "track": rows.get(l.get("row"), {}).get("name", spk.get(l["speaker"], "")), "name": spk.get(l["speaker"], ""),
                    "ucs_catid": "", "ucs_category": "", "status": "ok", "guesses": "", "text": l["text"]})
    return sorted(out, key=lambda i: i["start"])


def _row_items(p: dict, r: dict, items: list[dict]) -> list[dict]:
    """The sounds and lines of one row, by row id. By name, two rows with one name each got all of them.
    A sound that names no row goes to the first row that has its track name."""
    ids = {q["id"] for q in p["rows"]}
    owner = {x["id"]: x.get("row") for x in p["events"] + p["lines"]}
    first = next((q["id"] for q in p["rows"] if q["name"] == r["name"]), None)
    return [i for i in items if owner.get(i["id"]) == r["id"] or (owner.get(i["id"]) not in ids and i["track"] == r["name"] and first == r["id"])]


def _ext(path: Path, ext: str) -> Path:
    """Add the extension. with_suffix would cut 'My.Film.2024_catalog_…' back to 'My.Film'."""
    return path.with_name(path.name + ext)


def _srt_time(t: float, sep: str = ",") -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{(ms // 60000) % 60:02d}:{(ms // 1000) % 60:02d}{sep}{ms % 1000:03d}"


# ---------------------------------------------------------------- the export entry point
KINDS = ("mix", "me", "dx", "inst", "acap", "stems", "groups", "clips", "timeline", "upmix", "midi", "subtitles", "cues", "catalog")


def export(pdir: Path, p: dict, kind: str, fmt: str, st: dict, catalog_fmt: str = "csv", sub_fmt: str = "srt", loudness: str = "none",
           practice: dict | None = None) -> Path:
    out_dir = pdir / "exports"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = _safe(Path(p["name"]).stem)
    video = pdir / p["source"] if p.get("has_video") else None
    fmt = (fmt or "wav").lower()
    if kind not in KINDS:  # kind goes into the file name
        raise ValueError(f"unknown export kind: {kind!r}")

    if kind == "catalog":
        return _catalog(p, out_dir / f"{base}_catalog_{stamp}", catalog_fmt)
    if kind == "subtitles":
        return _subtitles(p, out_dir / f"{base}_subtitles_{stamp}", sub_fmt)
    if kind == "cues":
        return _cues(pdir, p, out_dir / f"{base}_music_cues_{stamp}.csv")

    gids = _group_ids(p)
    rate, semis = float((practice or {}).get("rate", 1.0) or 1.0), float((practice or {}).get("semitones", 0.0) or 0.0)
    if abs(rate - 1) > 1e-3 or abs(semis) > 1e-3:
        from . import practice as _prm

        if kind not in ("mix", "inst", "acap", "stems", "groups"):
            raise ValueError("tempo / key changes go with mix, instrumental, a cappella, stems and group exports")
        _pr = lambda y: _prm.stretch(y, rate, semis)  # noqa: E731
        base = f"{base}_{round(rate * 100)}pct{'_%+gst' % semis if abs(semis) > 1e-3 else ''}"
    else:
        _pr = lambda y: y  # noqa: E731
    if kind == "midi":
        from .midi import export_midi
        return export_midi(pdir, p, st, out_dir / f"{base}_midi_{stamp}.zip")
    if kind in ("mix", "me", "dx", "inst", "acap"):
        voice = "vocals" if "vocals" in gids else "dialogue"
        force = {"me": {"music", "effects"}, "dx": {"dialogue"}, "inst": set(gids) - {voice}, "acap": {voice}}.get(kind)
        x = render_mix(pdir, p, st, force)
        lg, lnote = loudness_gain(pdir, p, st, loudness)
        x = _pr(x * lg)
        label = {"mix": "split", "me": "M&E", "dx": "DX", "inst": "instrumental", "acap": "a_cappella"}[kind]
        if lnote:
            label += f"_{loudness.upper()}"
            (out_dir / f"{base}_{label}_{stamp}_loudness.txt").write_text(lnote + "\n", "utf-8")
        if fmt in ("mp4", "mov"):
            if not video:
                raise ValueError("this file has no picture to put the sound under")
            with tempfile.TemporaryDirectory() as td:
                w = Path(td) / "x.wav"
                write_wav(w, x)
                return encode(w, out_dir / f"{base}_{label}_{stamp}", fmt, video_from=video)
        return _bwf_or_encode(x, out_dir / f"{base}_{label}_{stamp}", fmt, p, track=label, note=f"{label} from DEKUPAJ")

    if kind == "upmix":
        from . import upmix as um

        layout = fmt if fmt in um.LAYOUTS else "5.1"  # the layout goes into the file name
        return _upmix(pdir, p, st, layout, loudness, out_dir / f"{base}_upmix_{layout}_{stamp}.zip")

    if fmt in ("mp4", "mov"):
        fmt = "wav"
    mix = read_wav(pdir / "mix.wav")
    order = {g: i for i, g in enumerate(gids)}
    rows = sorted(p["rows"], key=lambda r: (order.get(r["group"], 99), p["rows"].index(r)))
    rows = [r for r in rows if row_gain(p, st, r) > 0]
    lg, lnote = loudness_gain(pdir, p, st, loudness)
    if lg != 1.0:
        _render_row = render_row
        render_row_l = lambda *a, **k: _render_row(*a, **k) * lg  # noqa: E731
    else:
        render_row_l = render_row
    if kind == "groups":
        zpath = out_dir / f"{base}_group_stems_{stamp}.zip"
        names = {g["id"]: g["name"] for g in p.get("groups", [])}
        with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for i, g in enumerate([g for g in gids if any(r["group"] == g for r in rows)], 1):
                x = _pr(sum((render_row_l(pdir, p, st, r, mix) for r in rows if r["group"] == g), np.zeros_like(mix)))
                label = f"{i:02d}_{_safe(names.get(g, g.upper()))}"
                f = _bwf_or_encode(x, Path(td) / label, fmt, p, track=names.get(g, g), note=f"{g} group stem")
                z.write(f, f.name)
            z.writestr("catalog.csv", _catalog_csv(p))
            if lnote:
                z.writestr("loudness.txt", lnote + "\n")
        return zpath
    zpath = out_dir / f"{base}_{kind}_{stamp}.zip"
    with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        td = Path(td)
        stem_files: dict[str, str] = {}
        for i, r in enumerate(rows, 1):
            x = _pr(render_row_l(pdir, p, st, r, mix))
            label = f"{i:02d}_{r['group'].upper()}_{_safe(r['name'])}"
            if kind in ("stems", "timeline"):
                f = _bwf_or_encode(x, td / label, fmt, p, track=r["name"], note=f"{r['group']} stem")
                arc = f"stems/{label}{f.suffix}" if kind == "timeline" else f"{label}{f.suffix}"
                z.write(f, arc)
                stem_files[r["id"]] = arc
            else:  # clips
                for it in _row_items(p, r, _items(p)):
                    c = crop(x, it["start"], it["end"]).copy()
                    k = min(int(0.005 * SR), c.shape[1] // 2)
                    if k:
                        ramp = np.linspace(0, 1, k, dtype=np.float32)
                        c[:, :k] *= ramp
                        c[:, -k:] *= ramp[::-1]
                    nm = it["name"] if it["type"] != "line" else (it["text"][:40] or it["name"])
                    f = _bwf_or_encode(c, td / f"{it['start']:08.3f}_{_safe(nm)}", fmt, p, track=r["name"], note=nm, offset_s=it["start"])
                    z.write(f, f"{r['group'].upper()}/{_safe(r['name'])}/{f.name}")
        if kind == "timeline":
            for name, data in _timelines(p, rows, stem_files, base).items():
                z.writestr(name, data)
        z.writestr("catalog.csv", _catalog_csv(p))
        if lnote:
            z.writestr("loudness.txt", lnote + "\n")
        if p.get("lines"):
            z.writestr("dialogue.srt", _srt(p))
    return zpath


# ---------------------------------------------------------------- 5.1 / 7.1
def _upmix(pdir: Path, p: dict, st: dict, layout: str, loudness: str, zpath: Path) -> Path:
    from . import upmix as um

    layout = layout if layout in um.LAYOUTS else "5.1"
    mix = read_wav(pdir / "mix.wav")
    lg, lnote = loudness_gain(pdir, p, st, loudness)
    rendered = [(r, render_row(pdir, p, st, r, mix) * lg) for r in p["rows"] if row_gain(p, st, r) > 0]
    x, where = um.upmix(rendered, p.get("mode", "film"), layout)
    names = um.LAYOUTS[layout]
    stereo = sum((y for _, y in rendered), np.zeros_like(mix))
    dm = um.downmix(x, layout)
    n = min(dm.shape[1], stereo.shape[1])
    a, b = dm[:, :n].ravel().astype(np.float64), stereo[:, :n].ravel().astype(np.float64)
    corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    lvl = 20 * np.log10((np.linalg.norm(a) + 1e-12) / (np.linalg.norm(b) + 1e-12))
    peak = float(20 * np.log10(np.abs(x).max() + 1e-12))
    trim = ""
    if peak > -1.0:  # the bed adds up louder than the stereo (centre + phantom, LFE): pull it under -1 dBFS rather than clip
        x = x * 10 ** ((-1.0 - peak) / 20)
        trim = f", trimmed {(-1.0 - peak):.1f} dB to stay under -1 dBFS"
        peak = -1.0
    fps, start, drop = _tc(p)
    base = zpath.stem
    notes = [f"DEKUPAJ {layout} upmix of {p['name']}", f"channels (interleaved file, WAV order): {' '.join(um.wav_order(layout))}",
             f"fold-down check (ITU Lo/Ro, LFE dropped) vs the bench stereo: correlation {corr:.3f}, level {lvl:+.1f} dB", f"peak {peak:.1f} dBFS{trim}"]
    if lnote:
        notes.append(lnote)
    notes += ["", "where each row went:"] + [f"  {k}: {v}" for k, v in where.items()]
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z, tempfile.TemporaryDirectory() as td:
        f = Path(td) / f"{base}.wav"
        um.write_multichannel(f, x, layout)
        z.write(f, f.name)
        for i, c in enumerate(names):
            m = write_bwf(Path(td) / f"{base}.{c}.wav", np.stack([x[i], x[i]])[:1], SR, start_seconds=start, fps=fps,
                          project="DEKUPAJ", scene=Path(p["name"]).stem, track=c, note=f"{layout} {c}", drop=drop)
            z.write(m, f"mono/{m.name}")
        z.writestr("READ_ME.txt", "\n".join(notes) + "\n")
    return zpath


# ---------------------------------------------------------------- timelines (OTIO -> AAF, FCP XML)
def _timelines(p: dict, rows: list[dict], stem_files: dict[str, str], base: str) -> dict[str, bytes]:
    import opentimelineio as otio

    fps, start, drop = _tc(p)
    real = tc_rate(fps)[0]  # frame numbers come from the real rate (24000/1001), the timeline is labelled with the file's own (23.976)
    RT, TR = otio.opentime.RationalTime, otio.opentime.TimeRange
    dur = p["duration"]
    tl = otio.schema.Timeline(name=f"{base} · DEKUPAJ")
    tl.global_start_time = RT(round(start * real), fps)
    items = _items(p)
    for r in rows:
        tr = otio.schema.Track(name=r["name"], kind=otio.schema.TrackKind.Audio)
        ref = otio.schema.ExternalReference(target_url=stem_files[r["id"]], available_range=TR(RT(0, fps), RT(round(dur * real), fps)))
        mine = _row_items(p, r, items) if r["group"] != "music" else []
        cursor = 0
        if not mine:
            tr.append(otio.schema.Clip(name=r["name"], media_reference=ref, source_range=TR(RT(0, fps), RT(round(dur * real), fps))))
        for it in mine:
            a, b = round(it["start"] * real), round(it["end"] * real)
            a = max(a, cursor)
            if b <= a:
                continue
            if a > cursor:
                tr.append(otio.schema.Gap(source_range=TR(RT(0, fps), RT(a - cursor, fps))))
            label = it["name"] if it["type"] != "line" else f"{it['name']}: {it['text'][:60]}"
            tr.append(otio.schema.Clip(name=label, media_reference=ref.clone(), source_range=TR(RT(a, fps), RT(b - a, fps))))
            cursor = b
        tl.tracks.append(tr)
    out = {}
    out[base + ".otio"] = otio.adapters.write_to_string(tl, "otio_json").encode()
    for adapter, ext in (("fcp_xml", "xml"), ("AAF", "aaf")):
        try:
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / f"t.{ext}"
                extra = {"use_empty_mob_ids": True} if adapter == "AAF" else {}
                otio.adapters.write_to_file(tl, str(f), adapter_name=adapter, **extra)
                out[f"{base}.{ext}"] = f.read_bytes()
        except Exception as e:  # noqa: BLE001
            out[f"{base}.{ext}.error.txt"] = f"{adapter} export failed: {e}".encode()
    out["READ_ME.txt"] = (
        "Import the AAF (Pro Tools, Media Composer, Premiere) or the XML (Premiere and other editors, Final Cut 7 format).\n"
        "Media are the BWF stems in stems/ beside it (keep them together), stamped with the source timecode. Every sound and line is a named clip.\n").encode()
    return out


# ---------------------------------------------------------------- text deliverables
def _srt(p: dict) -> str:
    spk = {s["id"]: s["name"] for s in p.get("speakers", [])}
    out = []
    for i, l in enumerate(p["lines"], 1):
        out += [str(i), f"{_srt_time(l['t0'])} --> {_srt_time(l['t1'])}", f"{spk.get(l['speaker'], '')}: {l['text']}", ""]
    return "\n".join(out)


def _subtitles(p: dict, path: Path, fmt: str) -> Path:
    if fmt == "lrc":
        L = [f"[ti:{Path(p['name']).stem}]", "[by:DEKUPAJ]"]
        for l in p["lines"]:
            m, sec = divmod(max(0.0, l["t0"]), 60)
            ws = l.get("words") or []
            if ws:  # enhanced LRC: a time tag before every word
                body = "".join(f"<{int(w['t0'] // 60):02d}:{w['t0'] % 60:05.2f}>{w['w'].strip()} " for w in ws).strip()
            else:
                body = l["text"]
            L.append(f"[{int(m):02d}:{sec:05.2f}]{body}")
        path = _ext(path, ".lrc")
        path.write_text("\n".join(L) + "\n", "utf-8")
        return path
    if fmt == "txt":
        path = _ext(path, ".txt")
        path.write_text("\n".join(l["text"].strip() for l in p["lines"]) + "\n", "utf-8")
        return path
    if fmt == "vtt":
        spk = {s["id"]: s["name"] for s in p.get("speakers", [])}
        body = ["WEBVTT", ""]
        for l in p["lines"]:
            body += [f"{_srt_time(l['t0'], '.')} --> {_srt_time(l['t1'], '.')}", f"<v {spk.get(l['speaker'], '')}>{l['text']}", ""]
        path = _ext(path, ".vtt")
        path.write_text("\n".join(body), "utf-8")
    else:
        path = _ext(path, ".srt")
        path.write_text(_srt(p), "utf-8")
    return path


def _cues(pdir: Path, p: dict, path: Path) -> Path:
    fps, start, drop = _tc(p)
    music_rows = [r for r in p["rows"] if r["group"] not in ("dialogue", "effects")]
    audio = {r["id"]: read_wav(pdir / r["file"]) for r in music_rows}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Cue", "In", "Out", "Duration", "Duration (s)", "Heard in the cue", "Title", "Composer", "Publisher", "Usage"])
    for i, c in enumerate(p.get("cues", []), 1):
        lv = sorted(((rms_db(crop(audio[r["id"]], c["t0"], c["t1"])), r["name"]) for r in music_rows), reverse=True)
        heard = ", ".join(nm for db, nm in lv if db > lv[0][0] - 15)[:200] if lv else ""
        d = c["t1"] - c["t0"]
        w.writerow([f"1M{i}", seconds_to_tc(start + c["t0"], fps, drop), seconds_to_tc(start + c["t1"], fps, drop), seconds_to_tc(d, fps, drop),
                    round(d, 2), heard, "", "", "", "BI/BV/VI?"])
    path.write_text(buf.getvalue(), "utf-8-sig")
    return path


def _catalog_csv(p: dict) -> str:
    buf = io.StringIO()
    cols = ["type", "id", "start", "end", "group", "track", "name", "ucs_catid", "ucs_category", "status", "guesses", "text"]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(_items(p))
    return buf.getvalue()


def _catalog(p: dict, path: Path, fmt: str) -> Path:
    fps, start, drop = _tc(p)
    tc = lambda t: seconds_to_tc(start + t, fps, drop)  # noqa: E731
    if fmt == "json":
        path = _ext(path, ".json")
        path.write_text(json.dumps({"file": p["name"], "duration": p["duration"], "timecode_start": seconds_to_tc(start, fps, drop), "fps": fps,
                                    "tracks": [{"group": r["group"], "name": r["name"], "level_db": r["level"]} for r in p["rows"]],
                                    "speakers": [{k: s[k] for k in ("id", "name", "f0")} for s in p.get("speakers", [])],
                                    "music_cues": p.get("cues", []), "items": _items(p)}, indent=1, ensure_ascii=False), "utf-8")
    elif fmt == "md":
        path = _ext(path, ".md")
        L = [f"# {p['name']}", "", f"Timecode {tc(0)} · length {seconds_to_tc(p['duration'], fps, drop)} @ {fps:g} fps · {len(p['rows'])} tracks · "
             f"{len([e for e in p['events'] if e.get('group') != 'dialogue'])} effects · {len(p['lines'])} lines", ""]
        for g in _group_ids(p):
            rs = [r for r in p["rows"] if r["group"] == g]
            if rs:
                L += [f"## {g.upper()}", ""] + [f"- **{r['name']}** ({r['level']} dB)" for r in rs] + [""]
        L += ["## TIMELINE", "", "| In | Out | Track | Name | UCS | Text / guesses |", "|---|---|---|---|---|---|"]
        for i in _items(p):
            extra = i["text"] or (f"UNSURE: {i['guesses']}" if i["status"] == "unsure" else "")
            L.append(f"| {tc(i['start'])} | {tc(i['end'])} | {i['track']} | {i['name']} | {i['ucs_catid']} | {extra.replace('|', '/')} |")
        path.write_text("\n".join(L) + "\n", "utf-8")
    else:
        path = _ext(path, ".csv")
        path.write_text(_catalog_csv(p), "utf-8-sig")
    return path
