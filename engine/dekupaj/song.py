"""Music mode: a song in, every part out.

1. vocals            anvuew's BS-RoFormer vocal model (GPL-3.0) -> vocals / instrumental
2. families          Gaborformer 6-stem (weights non-commercial) on the instrumental -> drums, bass, guitar, piano, other
3. drum kit          DrumSep (MIT) on the drums -> kick / snare / cymbals / toms, as soft masks (dekupaj.partition)
4. lead / backing    anvuew's karaoke model on the vocals
5. lyrics            timed words (Whisper) on the lead vocal
6. tempo and key
Whatever a model leaves over goes to OTHER, so the rows always add back to the mix. The named instruments inside the
families (sax, strings, synth...) came from a model that states no licence; they are not in 3.4 or 3.5.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import dialogue, engines, models
from .audio_io import SR, peaks, resample, rms_db, to_mono, write_preview, write_wav
from .events import describe_music
from .gpu import free_models, retry_oom
from .partition import partition

KARAOKE = engines.KARAOKE

GROUPS = [("vocals", "VOCALS"), ("drums", "DRUMS"), ("bass", "BASS"), ("guitars", "GUITARS"), ("keys", "KEYS"),
          ("strings", "STRINGS"), ("horns", "HORNS & WINDS"), ("other", "OTHER")]

FAMILY = {
    "drums": ("kick", "snare", "hh", "cymbals", "toms", "drums", "percussion", "congas", "tambourine", "triangle", "timpani"),
    "bass": ("bass", "double-bass", "tuba"),
    "guitars": ("guitar", "acoustic-guitar", "electric-guitar", "banjo", "mandolin", "ukulele", "dobro", "sitar"),
    "keys": ("keys", "piano", "digital-piano", "organ", "synth", "harpsichord", "accordion"),
    "strings": ("strings", "bowed_strings", "violin", "viola", "cello", "harp"),
    "horns": ("brass", "trumpet", "trombone", "french-horn", "wind", "woodwind", "saxophone", "flute", "clarinet", "oboe",
              "bassoon", "harmonica"),
    "other": ("bells", "glockenspiel", "marimba", "wind-chimes"),
}
NAMES = {"cymbals": "HI-HAT · CYMBALS", "hh": "HI-HAT", "other drums": "CYMBALS", "kick": "KICK", "snare": "SNARE", "toms": "TOMS", "other keys": "OTHER KEYS",
         "other guitar": "OTHER GUITARS", "other wind": "OTHER HORNS", "other strings": "STRINGS", "other percussion": "PERCUSSION",
         "digital-piano": "ELECTRIC PIANO", "electric-guitar": "ELECTRIC GUITAR", "acoustic-guitar": "ACOUSTIC GUITAR",
         "guitar": "GUITARS"}
# General MIDI program per stem, used by the MIDI export (drums use channel 10)
GM = {"piano": 0, "digital-piano": 4, "harpsichord": 6, "organ": 16, "accordion": 21, "acoustic-guitar": 25, "electric-guitar": 27,
      "guitar": 27, "banjo": 105, "mandolin": 25, "ukulele": 24, "sitar": 104, "dobro": 25, "bass": 33, "double-bass": 32,
      "violin": 40, "viola": 41, "cello": 42, "harp": 46, "strings": 48, "bowed_strings": 48, "trumpet": 56, "trombone": 57,
      "tuba": 58, "french-horn": 60, "brass": 61, "saxophone": 65, "oboe": 68, "bassoon": 70, "clarinet": 71, "flute": 73,
      "wind": 61, "woodwind": 71, "harmonica": 22, "synth": 81, "keys": 4, "bells": 14, "glockenspiel": 9, "marimba": 12,
      "wind-chimes": 14, "lead-vocal": 53, "back-vocal": 52, "vocal": 53}
DRUM_NOTE = {"cymbals": 42, "kick": 36, "snare": 38, "hh": 42, "toms": 47, "other drums": 49, "drums": 49, "percussion": 39, "congas": 63,
             "tambourine": 54, "triangle": 81, "timpani": 47}
FAMILY_PERC = ("congas", "tambourine", "triangle", "timpani")
MODE_PROMPTS = ["a song with singing and instruments", "instrumental music", "people talking in a film scene",
                "sound effects and ambience in a film"]
_IO = ThreadPoolExecutor(max_workers=6, thread_name_prefix="song-io")



STUTTER = re.compile(r"(\w)\1{4,}")
# Text Whisper writes where nobody sings: credits of subtitle sites anywhere in a line, and stock sign-offs when they are
# the whole line. Seen on a held note's tail: "Thank you. Bye." A line that only says "thank you" is dropped; a line
# with more in it ("I want to thank you") is kept.
JUNK = re.compile(r"subscribe|thanks? (you )?for watching|ghiền mì gõ|kênh|字幕|amara\.org|ご視聴|請不吝|點贊", re.I)
STOCK = {"thank you", "thank you bye", "thank you very much", "thank you so much", "thanks", "bye", "bye bye", "you",
         "thank you for listening", "thanks for listening"}


def hallucinated(text: str) -> bool:
    """True for a lyric line that is Whisper's filler, not singing."""
    if JUNK.search(text):
        return True
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split()) in STOCK


def collapse_stutter(lines, words):
    """A held note heard as one endless word ("MMMMMMMM…" × 800): keep the word and its timing, cut the run to three letters."""
    n = 0
    def fix(t):
        nonlocal n
        new = STUTTER.sub(lambda m: m.group(1) * 3 + "…", t)
        if new != t:
            n += 1
        return new
    for w in words:
        if isinstance(w, dict) and "w" in w:
            w["w"] = fix(w["w"])
    for l in lines:
        l["text"] = fix(l.get("text", ""))
        for w in l.get("words", []) or []:
            if isinstance(w, dict) and "w" in w:
                w["w"] = fix(w["w"])
    return n

def family(stem: str) -> str:
    base = stem.removeprefix("other ")
    for fam, members in FAMILY.items():
        if base in members:
            return fam
    return "other"


def guess_mode(mix: np.ndarray, n_win: int = 8, win_s: float = 8.0) -> str:
    """Film or song? CLAP listens to a few windows spread over the file."""
    m = to_mono(mix)
    dur = m.size / SR
    if dur < 4:
        return "film"
    starts = np.linspace(0, max(0.0, dur - win_s), n_win)
    clips = [resample(m[None, int(a * SR): int((a + win_s) * SR)], 48000)[0] for a in starts]
    votes = np.argmax(models.clap_audio(clips) @ models.clap_text_bank(tuple(MODE_PROMPTS)).T, 1)
    return "song" if int(np.sum(votes <= 1)) >= int(np.ceil(0.6 * n_win)) else "film"


KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTE = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def tempo_and_key(drums: np.ndarray, harm: np.ndarray) -> dict:
    import librosa

    y = resample(to_mono(drums)[None], 22050)[0]
    from .v3 import estimate_bpm

    env = librosa.onset.onset_strength(y=y, sr=22050, hop_length=256)
    tempo = estimate_bpm(env.astype(float), 22050 / 256)  # beat_track alone read 123 on a 126.0 BPM song
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=22050, hop_length=256, bpm=tempo, tightness=400, units="time")
    yh = resample(to_mono(harm)[None], 22050)[0]
    chroma = librosa.feature.chroma_cqt(y=yh, sr=22050).mean(1)
    best = max(((float(np.corrcoef(chroma, np.roll(prof, k))[0, 1]), NOTE[k] + (" major" if q == 0 else " minor"))
                for q, prof in enumerate((KS_MAJ, KS_MIN)) for k in range(12)))
    return {"bpm": round(float(tempo), 2), "key": best[1], "key_confidence": round(best[0], 2) if np.isfinite(best[0]) else 0.0,
            "beats": [round(float(b), 3) for b in beats]}


def _band_split(x: np.ndarray, lo_hz: float = 4500.0, hi_hz: float = 7500.0) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase crossover (smooth between lo_hz and hi_hz); low + high == x exactly."""
    X = np.fft.rfft(x.astype(np.float64), axis=1)
    f = np.fft.rfftfreq(x.shape[1], 1 / SR)
    t = np.clip((f - lo_hz) / (hi_hz - lo_hz), 0, 1)
    hi = np.fft.irfft(X * (t * t * (3 - 2 * t))[None], n=x.shape[1], axis=1).astype(np.float32)
    return (x - hi).astype(np.float32), hi


def run_song(pdir: Path, mix: np.ndarray, settings: dict, log, stage) -> dict:
    rows: list[dict] = []
    writes: list = []

    def add_row(group: str, rid: str, name: str, audio: np.ndarray, items: list[str] | None = None, **extra) -> None:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        writes.append(_IO.submit(write_wav, pdir / "rows" / f"{rid}.wav", audio))
        writes.append(_IO.submit(write_preview, pdir / "preview" / f"{rid}.flac", audio))
        rows.append({"id": rid, "group": group, "name": name, "file": f"rows/{rid}.wav", "preview": f"preview/{rid}.flac",
                     "peaks": peaks(audio, 3000), "level": round(rms_db(audio), 1), "items": items or [], **extra})

    def rid(k: str) -> str:
        return "i_" + re.sub("[^a-z0-9]+", "_", k.lower()).strip("_")

    # ---- 1. vocals
    stage("Lifting the vocals", 0.06)
    vparts = retry_oom(engines.roformer_separate, engines.VOCALS, mix)
    vkey = next((k for k in vparts if "vocal" in k.lower() and k != "rest"), None)
    vox = vparts[vkey] if vkey else np.zeros_like(mix)
    inst = mix - vox
    log(f"vocals {rms_db(vox):.1f} dB, instrumental {rms_db(inst):.1f} dB")

    # ---- 2. families
    stage("Drums, bass, guitars, keys", 0.14)
    free_models()
    fam = retry_oom(engines.families, inst)
    left = inst - sum(fam.values())
    fam["other"] = fam["other"] + left  # exact partition of the instrumental
    if "vocals" in fam:  # what the family model still hears as voice belongs to the vocals
        vox = vox + fam.pop("vocals")
    for k in ("guitar", "piano"):  # a guitar or piano row only when one plays; a whisper of it stays in OTHER
        if k in fam and rms_db(fam[k]) <= -55:
            fam["other"] = fam["other"] + fam.pop(k)
    log("families: " + ", ".join(f"{k} {rms_db(v):.0f}" for k, v in fam.items()))

    # ---- 3. the drum kit
    stage("Splitting the drum kit", 0.26)
    free_models()
    cut: dict[str, list[tuple[str, np.ndarray]]] = {}
    drums = fam.get("drums", np.zeros_like(inst))
    ds = engines.drumsep(drums) if rms_db(drums) > -55 else None
    if ds is not None:
        parts, _ = partition(drums, ds, {}, rel_db=36, max_n=8, log=log)
        rest = parts.pop("other")
        cut.setdefault("drums", []).extend(parts.items())
        cut["drums"].append(("other drums*", rest))
        log("drums: DrumSep kick / snare / cymbals / toms")
    elif rms_db(drums) > -55:
        cut["drums"] = [("other drums*", drums)]
    if "bass" in fam:
        cut.setdefault("bass", []).append(("bass", fam["bass"]))
    if "guitar" in fam:
        cut.setdefault("guitars", []).append(("guitar", fam["guitar"]))
    if "piano" in fam:
        cut.setdefault("keys", []).append(("piano", fam["piano"]))
    if rms_db(fam["other"]) > -55:
        cut["other"] = [("other*", fam["other"])]
    free_models()

    # Quick split (settings["quick"]): stems only. The three vocal steps below take about 40 % of a song's time on an
    # M3 Max (lead/backing 5:45, de-reverb 2:33, lyrics 1:43 of 22:55 for a 7 min song); every row that is made comes
    # out the same as in a full split, the vocal just stays one row and there are no lyric lines.
    quick = bool(settings.get("quick"))

    # ---- 4. lead / backing
    lead, back = vox, None
    if quick:
        log("quick split: one vocal row, no de-reverb, no lyrics")
    else:
        stage("Lead and backing vocals", 0.55)
        if rms_db(vox) > -50:
            free_models()
            kp = retry_oom(engines.roformer_separate, KARAOKE, vox)
            log("karaoke model stems: " + ", ".join(kp))
            key = next((k for k in kp if "vocal" in k.lower() or "lead" in k.lower()), None) or next((k for k in kp if k != "rest"), None)
            if key is not None:
                cand = kp[key]  # the lead; whatever else is in the vocal is backing
                lead_c = {"lead": cand, "back": vox - cand}  # raw split, sums to the vocal exactly
                if rms_db(lead_c["back"]) > max(-50.0, rms_db(vox) - 22):
                    lead, back = lead_c["lead"], lead_c["back"]
        log(f"lead {rms_db(lead):.1f} dB" + (f", backing {rms_db(back):.1f} dB" if back is not None else ", no separate backing"))

    vroom = None
    if settings.get("dereverb", not quick) and rms_db(lead) > -50:
        stage("Taking the reverb off the lead vocal", 0.6)
        dry, vroom = retry_oom(engines.dereverb, lead)
        if rms_db(vroom) > -55:
            lead = dry
            log(f"vocal reverb {rms_db(vroom):.1f} dB on its own row")
        else:
            vroom = None

    # ---- 5. lyrics
    lines, words, speakers = [], [], []
    if not quick:
        stage("Lyrics: timing every word", 0.65)
        if rms_db(lead) > -50:
            free_models()
            d = retry_oom(dialogue.analyse, lead, log=log, language=settings.get("language"), threshold=0.99)
            lines, words = d["lines"], d["words"]
            bad = [l for l in lines if hallucinated(l["text"])]
            if bad:
                spans = [(l["t0"], l["t1"]) for l in bad]
                lines = [l for l in lines if l not in bad]
                words = [w for w in words if not any(a0 - 0.05 <= w.get("t0", -1) <= a1 + 0.05 for a0, a1 in spans)]
                log(f"dropped {len(bad)} hallucinated lyric line(s): " + " | ".join(l["text"][:40] for l in bad))
            ns = collapse_stutter(lines, words)
            if ns:
                log(f"{ns} held-note run(s) shortened in the lyrics")
            turns = sorted(t for s in d["speakers"] for t in s.get("turns", []))
            speakers = [{"id": "v1", "name": "LEAD VOCAL", "turns": turns, "f0": (d["speakers"][0].get("f0") if d["speakers"] else None)}]
            for l in lines:
                l["speaker"] = "v1"
        log(f"{len(lines)} lyric lines, {len(words)} words")

    # ---- rows
    stage("Building the rows", 0.8)
    add_row("vocals", "v_lead", "VOCALS" if quick else "LEAD VOCAL", lead, [l["id"] for l in lines], kind="vocal", speaker="v1", stem="lead-vocal")
    if back is not None:
        add_row("vocals", "v_back", "BACKING VOCALS", back, kind="vocal", stem="back-vocal")
    if vroom is not None:
        add_row("vocals", "v_reverb", "VOCAL REVERB", vroom, kind="room", stem="vocal-reverb")
    rest_names = {"other drums*": "OTHER DRUMS" if any(k == "snare" for k, _ in cut.get("drums", [])) else "SNARE · OTHER DRUMS", "guitar*": "OTHER GUITARS", "other*": None, "piano*": "PIANO",
                  "hats*": "HI-HAT · CYMBALS"}
    rest_key = {"drums": "other drums*", "guitars": "guitar*", "keys": "other keys", "strings": "other strings", "horns": "other wind",
                "other": "other*", "bass": "bass"}
    alias = {"piano": "piano*", "other guitar": "guitar*"}
    for g, _ in GROUPS[1:]:
        merged: dict[str, np.ndarray] = {}
        for k, v in cut.get(g, []):  # the same sound named twice (piano in "other" and the piano stem) becomes one row
            key = alias.get(k, k)
            merged[key] = merged.get(key, 0) + v
        if not merged:
            continue
        # quiet rows fold into the family's catch-all row, so the bench stays readable and nothing is lost
        top = max(rms_db(v) for v in merged.values())
        floor = max(-46.0, top - 24)
        rk = rest_key[g]
        for k in [k for k, v in merged.items() if rms_db(v) < floor and k != rk]:
            merged[rk] = merged.get(rk, 0) + merged.pop(k)
        if g == "drums" and "other drums*" in merged and "snare" not in merged:  # what the drum heads missed: snare and the rest below ~6 kHz, hats and cymbals above
            low, high = _band_split(merged.pop("other drums*"))
            merged["other drums*"] = low
            merged["hats*"] = high + merged.pop("other drums", 0)
        if rk in merged and rms_db(merged[rk]) < -58 and len(merged) > 1:
            v = merged.pop(rk)
            loud = max(merged, key=lambda q: rms_db(merged[q]))
            merged[loud] = merged[loud] + v
        for k, v in sorted(merged.items(), key=lambda kv: -rms_db(kv[1])):
            if k == "other*":
                name = f"OTHER · SOUNDS LIKE {describe_music(v)}"
                stem = "other"
            elif k in rest_names:
                name, stem = rest_names[k], {"other drums*": "snare", "hats*": "hh", "guitar*": "guitar", "piano*": "piano"}.get(k, k.rstrip("*"))
            else:
                name, stem = NAMES.get(k, re.sub(r"[_\-]+", " ", k).upper()), k
            add_row(g, rid(stem if not k.endswith("*") else k.rstrip("*") + "_rest"), name, v, kind="instrument", stem=stem)

    # ---- 6. tempo and key
    stage("Tempo and key", 0.9)
    harm = sum((v for r_ in cut.values() for k, v in r_ if family(k.rstrip("*")) not in ("drums",)), np.zeros_like(inst)) + lead
    music = tempo_and_key(fam.get("drums", inst), harm)
    log(f"tempo {music['bpm']} BPM, key {music['key']} ({music['key_confidence']})")

    for w in writes:
        w.result()
    present = [g for g, _ in GROUPS if any(r["group"] == g for r in rows)]
    on = np.where(10 * np.log10(np.mean(to_mono(mix)[: mix.shape[1] // 4410 * 4410].reshape(-1, 4410) ** 2, 1) + 1e-12) > -45)[0]
    cues = [{"id": "c001", "t0": round(on[0] * 0.1, 3), "t1": round((on[-1] + 1) * 0.1, 3)}] if on.size else []
    return {"rows": rows, "lines": lines, "words": words, "speakers": speakers, "cues": cues, "music": music,
            "groups": [{"id": g, "name": nm} for g, nm in GROUPS if g in present]}
