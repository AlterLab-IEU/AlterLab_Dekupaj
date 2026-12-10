"""DEKUPAJ pipeline: one file in, a bench out.

decode -> music / dialogue / effects (Bandit v2, TTA) -> leaked voices back to dialogue, singing kept apart
-> drums, bass, guitars, piano, other (Gaborformer 6-stem) -> effects found and named on UCS (three voters) -> vocal sounds back to the actor
-> speakers (diarization) + timed words -> crosstalk split (TIGER) -> music cues -> rows on disk + project.json
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from . import dialogue, engines, models, naming
from .gpu import GB, retry_oom, used_gb
from .audio_io import FFMPEG, FFPROBE, SR, crop, decode, envelope, peaks, probe, resample, rms_db, to_mono, write_preview, write_wav
from .events import describe_music, detect_events
from .store import load, save  # noqa: F401  project.json; also used as pipeline.load / pipeline.save

GROUPS = [("music", "MUSIC"), ("dialogue", "DIALOGUE"), ("effects", "EFFECTS")]
VOICE_PROMPTS = ["someone speaking dialogue in a film", "a singer singing a melody", "a choir singing", "a crowd chanting"]


def picture_info(src: Path) -> dict:
    """Frame rate and start timecode from the file, when it has them."""
    out = subprocess.run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(src)], capture_output=True, text=True).stdout
    info = json.loads(out or "{}")
    fps, tc = None, None
    for s in info.get("streams", []):
        if s.get("codec_type") == "video" and not fps and not s.get("disposition", {}).get("attached_pic", 0):
            num, _, den = (s.get("r_frame_rate") or "0/1").partition("/")
            try:
                fps = round(float(num) / float(den or 1), 3) if float(num or 0) else None
            except ValueError:
                fps = None
        tc = tc or (s.get("tags") or {}).get("timecode")
    tc = tc or (info.get("format", {}).get("tags") or {}).get("timecode")
    return {"fps": fps or 25.0, "tc_start": tc or "00:00:00:00"}


def activity(x: np.ndarray, min_len: float = 0.3, gap: float = 0.5, floor_db: float = -50) -> list[tuple[float, float]]:
    hop = SR // 50
    m = to_mono(x)
    n = m.size // hop
    if n < 3:
        return []
    db = 10 * np.log10(np.mean(m[: n * hop].reshape(n, hop).astype(np.float64) ** 2, 1) + 1e-12)
    on = max(floor_db, db.max() - 40)
    regs, act, s = [], False, 0
    for i, v in enumerate(db):
        if not act and v > on:
            act, s = True, i
        elif act and v < on - 6:
            act = False
            regs.append([s, i])
    if act:
        regs.append([s, n])
    merged: list[list[int]] = []
    for a, b in regs:
        if merged and (a - merged[-1][1]) * 0.02 < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a * 0.02, b * 0.02) for a, b in merged if (b - a) * 0.02 >= min_len]


def nice(stem: str) -> str:
    return re.sub(r"[_\-]+", " ", stem).strip().upper()


def music_cues(music: np.ndarray, min_len: float = 3.0, gap: float = 2.0) -> list[dict]:
    regs = activity(music, min_len=min_len, gap=gap, floor_db=-45)
    return [{"id": f"c{i + 1:03d}", "t0": round(a, 3), "t1": round(b, 3)} for i, (a, b) in enumerate(regs)]


from concurrent.futures import ThreadPoolExecutor

_IO = ThreadPoolExecutor(max_workers=6, thread_name_prefix="io")  # wav/flac writes run beside the GPU work


def run(pdir: Path, library, settings: dict | None = None) -> dict:
    settings = settings or {}
    p = load(pdir)
    logf = (pdir / "log.txt").open("a", encoding="utf-8")
    t_start = time.time()
    timing: dict[str, float] = {}
    last: list = [time.time(), None]
    ticked = [0.0]  # when tick last wrote project.json

    def log(msg: str) -> None:
        line = f"[{time.time() - t_start:6.1f}s] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def stage(name: str, frac: float) -> None:
        if (pdir / "CANCEL").exists():
            (pdir / "CANCEL").unlink(missing_ok=True)
            raise RuntimeError("cancelled")
        if last[1]:
            timing[last[1]] = round(time.time() - last[0], 1)
        last[0], last[1] = time.time(), name
        p.update(status="processing", stage=name, progress=round(frac, 3), pid=os.getpid())
        save(pdir, p)
        log(name)

    def tick(done: int, total: int) -> None:
        """Per model chunk inside a long pass: the stage label counts chunks, and a cancel stops the pass here."""
        if (pdir / "CANCEL").exists():
            (pdir / "CANCEL").unlink(missing_ok=True)
            raise RuntimeError("cancelled")
        if last[1]:
            p.update(stage=f"{last[1]} · {done}/{total}")
            if time.time() - ticked[0] >= 1.0:  # the bench polls once a second; one write per chunk is hundreds per song
                ticked[0] = time.time()
                try:
                    save(pdir, p)
                except OSError:  # a progress line that could not be written must not fail the split
                    pass

    engines.TICK = tick
    try:
        src = pdir / p["source"]
        stage("Reading the file", 0.02)
        info = probe(src)
        if not info["has_audio"]:
            raise RuntimeError("this file has no sound")
        mix = decode(src)
        n = mix.shape[1]
        proxy = None
        writes: list = []
        p.update(duration=round(n / SR, 3), has_video=info["has_video"], picture_info=picture_info(src))
        write_wav(pdir / "mix.wav", mix)
        write_preview(pdir / "preview" / "mix.flac", mix)
        p["mix"] = {"preview": "preview/mix.flac", "peaks": peaks(mix, 3000)}
        if info["has_video"]:
            (pdir / "preview").mkdir(exist_ok=True)
            proxy = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-i", str(src), "-an", "-vf", "scale=-2:'min(720,ih)'", "-c:v", "libx264",
                                      "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-g", "12", str(pdir / "preview" / "picture.mp4")])

        # ---- film or song?
        mode = str(settings.get("mode") or "auto").lower()
        if mode not in ("film", "song"):
            stage("Listening: film or song?", 0.04)
            from .song import guess_mode
            mode = guess_mode(mix)
        log(f"mode: {mode}")
        p["mode"] = mode
        if mode == "song":
            from .song import run_song
            out = run_song(pdir, mix, settings, log, stage)
            stage("Writing the bench", 0.95)
            if proxy is not None:
                proxy.wait()
                p["picture"] = "preview/picture.mp4" if proxy.returncode == 0 else None
            timing[last[1]] = round(time.time() - last[0], 1)
            p.update(rows=out["rows"], events=[], lines=out["lines"], words=out["words"], speakers=out["speakers"], overlaps=[],
                     cues=out["cues"], groups=out["groups"], music=out["music"], timing=timing, gpu_peak_gb=round(used_gb(), 1),
                     gpu_cap_gb=GB, status="ready", stage="Ready", progress=1.0, elapsed=round(time.time() - t_start, 1))
            save(pdir, p)
            log(f"done: song, {len(out['rows'])} rows in {len(out['groups'])} groups, {len(out['lines'])} lyric lines, "
                f"{out['music']['bpm']} BPM, {out['music']['key']}, in {p['elapsed']} s, GPU peak {p['gpu_peak_gb']} of {GB:g} GB")
            return p

        # ---- music / dialogue / effects
        stage("Splitting music, dialogue and effects", 0.06)
        three = retry_oom(engines.split_three, mix, settings.get("tiers", "tta+residual"))
        music, dia, fx = three["music"], three["dialogue"], three["effects"]
        log(f"levels dB: music {rms_db(music):.1f}  dialogue {rms_db(dia):.1f}  effects {rms_db(fx):.1f}")

        # ---- voices left in the music
        stage("Finding voices left in the music", 0.18)
        singing = np.zeros_like(music)
        music_inst = music
        if rms_db(music) > -55:
            vparts = retry_oom(engines.roformer_separate, engines.VOCALS, music)
            vkey = next((k for k in vparts if "vocal" in k.lower()), None)
            if vkey is not None and rms_db(vparts[vkey]) > -55:
                vox = vparts[vkey]
                regs = activity(vox, min_len=0.25, gap=0.5, floor_db=-50)
                talk = []
                if regs:
                    clips = [resample(to_mono(crop(vox, a, b))[None], 48000)[0] for a, b in regs]
                    kinds = np.argmax(models.clap_audio(clips) @ models.clap_text_bank(tuple(VOICE_PROMPTS)).T, 1)
                    talk = [r for r, k in zip(regs, kinds) if k == 0]
                moved = vox * (envelope(n, talk, fade=0.03)[None] if talk else 0.0)
                dia = dia + moved
                singing = vox - moved
                music_inst = music - vox
                log(f"{len(talk)} spoken passages moved to dialogue, {len(regs) - len(talk)} sung passages kept apart")

        # ---- instruments
        stage("Drums, bass, guitars and keys in the music", 0.28)
        rows: list[dict] = []
        audio_of: dict[str, np.ndarray] = {}

        def add_row(group: str, rid: str, name: str, audio: np.ndarray, items: list[str] | None = None, **extra) -> None:
            writes.append(_IO.submit(write_wav, pdir / "rows" / f"{rid}.wav", audio))
            writes.append(_IO.submit(write_preview, pdir / "preview" / f"{rid}.flac", audio))
            if group == "dialogue":
                audio_of[rid] = audio
            rows.append({"id": rid, "group": group, "name": name, "file": f"rows/{rid}.wav", "preview": f"preview/{rid}.flac",
                         "peaks": peaks(audio, 3000), "level": round(rms_db(audio), 1), "items": items or [], **extra})

        fams = None
        if rms_db(music_inst) > -55:
            from .gpu import free_models
            free_models()
            fams = retry_oom(engines.families, music_inst)
        cues = music_cues(music)

        # ---- effects
        stage("Finding and naming sound effects (UCS)", 0.45)
        windows = detect_events(to_mono(fx))
        events, emb = retry_oom(naming.name_sounds, to_mono(fx), windows, library, log=log)
        vocal_w = [(e["t0"], e["t1"]) for e in events if e.get("vocal")]
        if vocal_w:
            vm = envelope(n, vocal_w, fade=0.02)[None]
            dia = dia + fx * vm
            fx = fx * (1 - vm)
            log(f"{len(vocal_w)} breaths, laughs or cries moved to dialogue")
        for i, e in enumerate(events):
            e["id"] = f"e{i + 1:04d}"
            e["group"] = "dialogue" if e.get("vocal") else "effects"
        np.save(pdir / "events_clap.npy", emb)

        # ---- dialogue
        stage("Finding speakers and timing every word", 0.6)
        d = retry_oom(dialogue.analyse, dia, log=log, language=settings.get("language"), threshold=float(settings.get("speaker_threshold", 0.6)))
        lines, speakers, ov = d["lines"], d["speakers"], d["overlaps"]
        room = None
        if settings.get("dereverb", True) and rms_db(dia) > -50:
            stage("Taking the room off the dialogue", 0.72)
            dry, room = retry_oom(engines.dereverb, dia)
            if rms_db(room) > -58:
                dia = dry
                log(f"room reverb {rms_db(room):.1f} dB moved to its own row")
            else:
                room = None
        noise = None
        mode_dn = settings.get("denoise", "auto")  # auto: only when the noise sits within 15 dB of the voice
        if mode_dn not in (False, "off") and rms_db(dia) > -50:
            stage("Taking the background noise off the dialogue", 0.73)
            clean, noise = engines.denoise(dia)
            if noise is not None and rms_db(noise) > -62 and (mode_dn == "on" or rms_db(noise) > rms_db(dia) - 15):
                dia = clean
                log(f"background noise {rms_db(noise):.1f} dB moved to its own row")
            else:
                noise = None
        stage("Pulling apart voices that talk at once", 0.74)
        spk_rows: dict[str, np.ndarray] = {}
        if speakers:
            envs = [envelope(n, [(a - 0.05, b + 0.08) for a, b in s["turns"]], fade=0.03) for s in speakers]
            norm = np.maximum(1, np.sum(envs, axis=0))
            for s, e in zip(speakers, envs):
                spk_rows[s["id"]] = dia * (e / norm)
            prints = {s["id"]: np.array(s["print"], np.float32) for s in speakers if s.get("print")}
            done = 0
            for o in ov[: int(settings.get("max_crosstalk", 24))]:
                if o["a"] in prints and o["b"] in prints:
                    try:
                        (a, _b), va, vb = retry_oom(dialogue.split_crosstalk, dia, (o["t0"], o["t1"]), prints[o["a"]], prints[o["b"]])
                    except Exception as err:  # noqa: BLE001
                        log(f"crosstalk at {o['t0']:.1f}s skipped: {err}")
                        continue
                    i0 = int(a * SR)
                    i1 = min(n, i0 + va.shape[1])
                    m = envelope(i1 - i0, [(0.0, (i1 - i0) / SR)], fade=0.03)[None]
                    for sid in spk_rows:
                        seg = spk_rows[sid][:, i0:i1]
                        repl = va if sid == o["a"] else vb if sid == o["b"] else np.zeros_like(seg)
                        spk_rows[sid][:, i0:i1] = seg * (1 - m) + repl[:, : seg.shape[1]] * m
                    o["split"] = True
                    done += 1
            log(f"{len(ov)} overlaps, {done} split by TIGER")
        taken = np.zeros_like(dia)
        for s in speakers:
            x = spk_rows[s["id"]]
            taken += x
            add_row("dialogue", f"d_{s['id']}", s["name"], x, [l["id"] for l in lines if l["speaker"] == s["id"]], kind="speaker", speaker=s["id"])
        rest = dia - taken
        if rms_db(rest) > -60:
            add_row("dialogue", "d_other", "DIALOGUE · BETWEEN LINES", rest, kind="dialogue_other")
        if room is not None:
            add_row("dialogue", "d_room", "DIALOGUE · ROOM REVERB", room, kind="room")
        if noise is not None:
            add_row("dialogue", "d_noise", "DIALOGUE · NOISE", noise, kind="noise")

        # ---- instrument rows (split earlier; kept for here so the rows read in order)
        stage("Building instrument rows", 0.82)
        if fams is not None:
            # the model's own drums, bass, guitars and piano; everything else in the music bed (what it hears as voice
            # included: in a film that may be speech) and what it leaves over is OTHER, so the music rows add back to the music
            cut = {k: fams[k] for k in ("drums", "bass", "guitar", "piano") if k in fams and rms_db(fams[k]) > -60}
            other = music_inst - sum(cut.values(), np.zeros_like(music_inst))
            label = {"guitar": "GUITARS"}
            for k, v in sorted(cut.items(), key=lambda kv: -rms_db(kv[1])):
                add_row("music", f"m_{re.sub('[^a-z0-9]+', '_', k.lower())}", label.get(k, nice(k)), v, kind="instrument", stem=k)
            if rms_db(other) > -60:
                add_row("music", "m_other", f"OTHER · SOUNDS LIKE {describe_music(other)}", other, kind="other")
        if rms_db(singing) > -55:
            add_row("music", "m_singing", "SUNG VOCALS", singing, kind="singing")
        elif rows and rms_db(singing) > -90:  # keep the sum exact: fold a whisper of singing into the last music row
            rows_m = [r for r in rows if r["group"] == "music"]
            if rows_m:
                last_m = rows_m[-1]
                from .audio_io import read_wav
                for w in writes:
                    w.result()
                add = read_wav(pdir / last_m["file"]) + singing
                write_wav(pdir / last_m["file"], add)
                write_preview(pdir / last_m["preview"], add)
        stage("Writing the bench", 0.88)
        rows.sort(key=lambda r: {"music": 0, "dialogue": 1, "effects": 2}[r["group"]])
        # ---- effect rows by UCS category
        fx_events = [e for e in events if e["group"] == "effects"]
        by_cat: dict[str, list[dict]] = {}
        for e in fx_events:
            by_cat.setdefault("UNSURE" if e["status"] == "unsure" else e["category"], []).append(e)
        envs, cats = [], []
        for cat, evs in sorted(by_cat.items(), key=lambda kv: (kv[0] == "UNSURE", kv[0])):
            envs.append(envelope(n, [(e["t0"], e["t1"]) for e in evs], fade=0.015))
            cats.append(cat)
        taken = np.zeros_like(fx)
        if envs:
            norm = np.maximum(1, np.sum(envs, axis=0))
            for cat, e in zip(cats, envs):
                x = fx * (e / norm)
                taken += x
                rid = "x_" + re.sub("[^a-z0-9]+", "", cat.lower())
                for ev in by_cat[cat]:
                    ev["row"] = rid
                add_row("effects", rid, cat, x, [ev["id"] for ev in by_cat[cat]], kind="unsure" if cat == "UNSURE" else "category")
        bed = fx - taken
        if rms_db(bed) > -60:
            add_row("effects", "x_bed", "EFFECTS · BED", bed, kind="bed")

        # vocal sounds and lines -> the dialogue row that carries them
        drows = [r for r in rows if r["group"] == "dialogue"]
        for e in events:
            if e["group"] == "dialogue" and drows:
                best = max(drows, key=lambda r: rms_db(crop(audio_of[r["id"]], e["t0"], e["t1"])))
                e["row"] = best["id"]
                best["items"].append(e["id"])
        for r in rows:
            for l in lines:
                if l["id"] in r["items"]:
                    l["row"] = r["id"]
        for w in writes:
            w.result()
        if proxy is not None:
            proxy.wait()
            p["picture"] = "preview/picture.mp4" if proxy.returncode == 0 else None
        timing[last[1]] = round(time.time() - last[0], 1)
        p.update(rows=rows, events=events, lines=lines, words=d["words"], speakers=speakers, overlaps=ov, cues=cues, mode="film",
                 groups=[{"id": g, "name": nm} for g, nm in GROUPS], timing=timing, gpu_peak_gb=round(used_gb(), 1), gpu_cap_gb=GB,
                 status="ready", stage="Ready", progress=1.0, elapsed=round(time.time() - t_start, 1))
        save(pdir, p)
        n_unsure = sum(1 for e in fx_events if e["status"] == "unsure")
        log(f"done: {len(rows)} rows, {len(fx_events)} effects ({n_unsure} unsure), {len(lines)} lines, "
            f"{len(speakers)} voices, {len(cues)} music cues in {p['elapsed']} s, GPU peak {p['gpu_peak_gb']} of {GB:g} GB")
    except Exception as e:  # noqa: BLE001
        if str(e) == "cancelled":
            log("cancelled")
            p.update(status="error", error="cancelled", stage="Cancelled")
        else:
            log(traceback.format_exc())
            p.update(status="error", error=str(e), stage="Failed")
        save(pdir, p)
    finally:
        engines.TICK = None
        logf.close()
    return p
