"""Effect naming on the Universal Category System (UCS 8.2.1, public domain).

Three voters, all speaking UCS:
  AST (AudioSet, 527 labels)  -> UCS through an automatic label map
  CED-base (AudioSet, 527)    -> UCS through the same map
  CLAP zero-shot              -> straight onto the 753 UCS subcategory descriptions
The AudioSet -> UCS map is built once from CLAP text embeddings (label text vs UCS explanation).

Result per sound: a UCS CatID when two voters agree on it; the UCS category when two agree only on
the category; otherwise UNSURE with the two strongest guesses. Your own names (the CLAP library) win over all.
"""
from __future__ import annotations

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import models
from .audio_io import DEV, SR, resample, to_mono

DATA = Path(__file__).resolve().parent / "data"
SKIP_AUDIOSET = {"Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking",
                 "Conversation", "Narration, monologue", "Music", "Musical instrument", "Singing", "Song",
                 "Speech synthesizer", "Babbling"}
GENERIC_AUDIOSET = {"Inside, small room", "Inside, large room or hall", "Inside, public space", "Outside, urban or manmade",
                    "Outside, rural or natural", "Silence", "Sound effect", "Noise", "Environmental noise", "Static", "Animal",
                    "Domestic animals, pets", "Livestock, farm animals, working animals", "Wild animals", "Vehicle", "Mechanisms",
                    "Tools", "Liquid", "Water", "Hubbub, speech noise, speech babble", "Pink noise", "White noise", "Hum", "Echo",
                    "Reverberation", "Rumble", "Thump, thud", "Clicking", "Tick", "Inside", "Outside"}
WHAT_MIN, WHAT_RESCUE = 0.25, 0.40   # tagger agreement needed to add the plain word / to name an UNSURE sound by it
VOCAL_CATEGORIES = {"VOICES", "HUMAN"}  # breaths, laughs, screams: these belong with the actor, not the effects
FLOOR = {"ast": 0.05, "ced": 0.05, "clap": 0.06}
HALF = {"ast": 0.03, "ced": 0.03, "clap": 0.03}


@lru_cache(None)
def ucs() -> list[dict]:
    rows = list(csv.DictReader(open(DATA / "ucs_v8.2.1.csv", encoding="utf-8")))
    for r in rows:
        r["name"] = f"{r['Category']} · {r['SubCategory']}"
        expl = re.sub(r"\s+", " ", r.get("Explanations", "")).strip()
        r["prompt"] = f"{r['Category'].lower()} {r['SubCategory'].lower()}: {' '.join(expl.split()[:40])}"
    return rows


def cat_of(catid: str) -> str:
    for r in ucs():
        if r["CatID"] == catid:
            return r["Category"]
    return "CUSTOM"


def display(catid: str) -> str:
    for r in ucs():
        if r["CatID"] == catid:
            return r["name"]
    return catid


# ---------------------------------------------------------------- CED-base voter
@lru_cache(None)
def ced():
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    name = "mispeech/ced-base"
    m = AutoModelForAudioClassification.from_pretrained(name, trust_remote_code=True).to(DEV).eval()
    fe = AutoFeatureExtractor.from_pretrained(name, trust_remote_code=True)
    labels = [m.config.id2label[i] for i in range(len(m.config.id2label))]
    return fe, m, labels


def ced_probs(clips16k: list[np.ndarray]) -> np.ndarray:
    fe, m, _ = ced()
    out = []
    for c in clips16k:
        inp = fe(c, sampling_rate=16000, return_tensors="pt")
        inp = {k: v.to(DEV) for k, v in inp.items()}
        with torch.inference_mode():
            out.append(torch.sigmoid(m(**inp).logits)[0].float().cpu().numpy())
    return np.stack(out) if out else np.zeros((0, 527))


# ---------------------------------------------------------------- AudioSet -> UCS map
def _clap_text(texts: list[str]) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 64):
        out.append(models.clap_text_bank(tuple(texts[i : i + 64])))
    return np.concatenate(out)


@lru_cache(None)
def ucs_text_emb() -> np.ndarray:
    cache = DATA / "ucs_clap_text.npy"
    if cache.exists():
        e = np.load(cache)
        if len(e) == len(ucs()):
            return e
    e = _clap_text([r["prompt"] for r in ucs()])
    np.save(cache, e)
    return e


def audioset_map(labels: tuple[str, ...]) -> np.ndarray:
    """(n_ucs, n_labels) weights: each AudioSet label points at its 2 nearest UCS subcategories."""
    import hashlib

    key = "map_" + hashlib.md5("|".join(labels).encode()).hexdigest()[:10]
    cache = DATA / f"{key}.npy"
    if cache.exists():
        return np.load(cache)
    le = _clap_text([f"the sound of {l.lower()}" for l in labels])
    sim = ucs_text_emb() @ le.T  # (n_ucs, n_labels)
    M = np.zeros_like(sim, dtype=np.float32)
    for j, l in enumerate(labels):
        if l in SKIP_AUDIOSET:
            continue
        order = np.argsort(-sim[:, j])[:2]
        M[order[0], j] = 1.0
        M[order[1], j] = 0.6
    np.save(cache, M)
    return M


def _to_ucs(probs: np.ndarray, labels: list[str]) -> np.ndarray:
    M = audioset_map(tuple(labels))
    return (probs[:, None, :] * M[None]).max(-1)  # (clips, n_ucs)


# ---------------------------------------------------------------- naming
def name_sounds(mono: np.ndarray, windows: list[tuple[float, float]], library, log=print) -> tuple[list[dict], np.ndarray]:
    if not windows:
        return [], np.zeros((0, 512), np.float32)
    dur = mono.size / SR

    def ctx(a: float, b: float) -> tuple[float, float]:
        pad = max(0.0, (1.0 - (b - a)) / 2)
        return max(0.0, a - pad), min(dur, b + pad)

    crops = [mono[int(c0 * SR) : int(c1 * SR)] for c0, c1 in (ctx(a, b) for a, b in windows)]
    c16 = [resample(c[None], 16000)[0] for c in crops]
    c48 = [resample(c[None], 48000)[0] for c in crops]
    U = ucs()
    ids = [r["CatID"] for r in U]
    voters: dict[str, np.ndarray] = {}
    _, _, ast_labels = models.ast()
    ast_p = models.ast_probs(c16)
    voters["ast"] = _to_ucs(ast_p, ast_labels)
    tag = [(ast_p, list(ast_labels))]
    try:
        _, _, ced_labels = ced()
        ced_p = ced_probs(c16)
        voters["ced"] = _to_ucs(ced_p, ced_labels)
        tag.append((ced_p, list(ced_labels)))
    except Exception as e:  # noqa: BLE001
        log(f"CED unavailable ({e}); voting with AST + CLAP")
    whats = _what(tag, len(windows))
    emb = models.clap_audio(c48)
    logits = emb @ ucs_text_emb().T * 30
    sm = np.exp(logits - logits.max(1, keepdims=True))
    voters["clap"] = sm / sm.sum(1, keepdims=True)

    events = []
    for i, (t0, t1) in enumerate(windows):
        votes, support, cat_support = {}, {}, {}
        for k, v in voters.items():
            order = np.argsort(-v[i])[:3]
            top, score = ids[int(order[0])], float(v[i][order[0]])
            abstain = score < FLOOR[k]
            votes[k] = {"catid": top, "name": display(top), "score": round(score, 3), "abstain": abstain}
            if abstain:
                continue
            seen_cats = set()
            for rank, j in enumerate(order):
                if rank and v[i][j] < HALF[k]:
                    continue
                cid = ids[int(j)]
                support[cid] = support.get(cid, 0) + (1.0 if rank == 0 else 0.5)
                c = U[int(j)]["Category"]
                if c not in seen_cats:
                    cat_support[c] = cat_support.get(c, 0) + (1.0 if rank == 0 else 0.5)
                    seen_cats.add(c)
        firsts = {vv["catid"] for vv in votes.values() if not vv["abstain"]}
        first_cats = {cat_of(c) for c in firsts}
        ranked = sorted(support.items(), key=lambda kv: -kv[1])
        cranked = sorted(cat_support.items(), key=lambda kv: -kv[1])
        by_conf = sorted(votes.values(), key=lambda vv: (vv["abstain"], -vv["score"]))
        guesses = list(dict.fromkeys(vv["catid"] for vv in by_conf))[:2]
        if ranked and ranked[0][1] >= 1.5 and ranked[0][0] in firsts:
            catid = ranked[0][0]
            ev = {"name": display(catid), "catid": catid, "category": cat_of(catid), "status": "ok"}
        elif cranked and cranked[0][1] >= 2.0 and cranked[0][0] in first_cats:
            cat = cranked[0][0]
            sub = next((c for c in guesses if cat_of(c) == cat), guesses[0])
            ev = {"name": cat, "catid": sub, "category": cat, "status": "category"}
        else:
            ev = _kin_or_bed(votes, t1 - t0) or {"name": "UNSURE", "catid": guesses[0], "category": cat_of(guesses[0]), "status": "unsure"}
        w_label, w_p, w_cid = whats[i]
        if w_label:
            ev["what"], ev["what_p"] = w_label, round(w_p, 3)
            if ev["status"] == "unsure" and w_p >= WHAT_RESCUE and w_cid:
                ev.update(name=w_label, catid=w_cid, category=cat_of(w_cid), status="what")
            elif ev["status"] != "unsure" and not set(w_label.split()) & set(ev["name"].replace("·", " ").split()):
                ev["name"] = f"{ev['name']} · {w_label}"
        learned = library.lookup(emb[i])
        if learned:
            ev.update(name=learned["name"], category=learned.get("category", "CUSTOM"), status="learned")
        ev.update(t0=round(t0, 3), t1=round(t1, 3), guesses=[display(g) for g in guesses], guess_ids=guesses, votes=votes,
                  vocal=ev["category"] in VOCAL_CATEGORIES and ev["status"] != "unsure")
        events.append(ev)
    return _rejoin(events, emb)


def _what(tag: list, n: int) -> list[tuple[str | None, float, str | None]]:
    """The plain AudioSet word both taggers agree on most, per window: (WORD, prob, nearest UCS CatID)."""
    by: dict[str, np.ndarray] = {}
    cnt: dict[str, int] = {}
    for probs, labels in tag:
        for j, l in enumerate(labels):
            by[l] = by.get(l, 0) + probs[:, j]
            cnt[l] = cnt.get(l, 0) + 1
    labels = [l for l in by if l not in SKIP_AUDIOSET and l not in GENERIC_AUDIOSET]
    if not labels:
        return [(None, 0.0, None)] * n
    P = np.stack([by[l] / len(tag) for l in labels], 1)  # labels missing from one tagger count as 0 there
    M = audioset_map(tuple(labels))
    ids = [r["CatID"] for r in ucs()]
    out = []
    for i in range(n):
        j = int(np.argmax(P[i]))
        if P[i, j] < WHAT_MIN:
            out.append((None, float(P[i, j]), None))
            continue
        word = labels[j].split(",")[0].strip().upper()
        k = int(np.argmax(M[:, j])) if M[:, j].max() > 0 else -1
        out.append((word, float(P[i, j]), ids[k] if k >= 0 else None))
    return out


KIN_SIM = 0.60   # CLAP text similarity of two UCS subcategories; real near-synonyms 0.61-0.79, top 1 % of all pairs starts at 0.56
BED_S = 3.0      # windows this long whose confident vote is an AMBIENCE subcategory are named as a bed


def _kin_or_bed(votes: dict, length: float) -> dict | None:
    """Agreement the exact-ID vote cannot see: two voters naming near-synonyms (ANIMALS·INSECT vs MOVEMENT·INSECT),
    or a long window that a voter hears as ambience."""
    live = sorted((v for v in votes.values() if not v["abstain"]), key=lambda v: -v["score"])
    if len(live) >= 2:
        E = ucs_text_emb()
        ix = _id_index()
        best = None
        for a in range(len(live)):
            for b in range(a + 1, len(live)):
                ia, ib = ix.get(live[a]["catid"]), ix.get(live[b]["catid"])
                if ia is None or ib is None:
                    continue
                sim = float(E[ia] @ E[ib] / (np.linalg.norm(E[ia]) * np.linalg.norm(E[ib]) + 1e-9))
                if sim >= KIN_SIM and (best is None or sim > best[0]):
                    best = (sim, live[a]["catid"])
        if best:
            c = best[1]
            return {"name": display(c), "catid": c, "category": cat_of(c), "status": "kin"}
    if length >= BED_S:
        amb = next((v["catid"] for v in live if cat_of(v["catid"]) == "AMBIENCE"), None)
        if amb:
            return {"name": display(amb), "catid": amb, "category": "AMBIENCE", "status": "bed"}
    return None


@lru_cache(maxsize=1)
def _id_index() -> dict[str, int]:
    return {r["CatID"]: i for i, r in enumerate(ucs())}


def _rejoin(events: list[dict], emb: np.ndarray) -> tuple[list[dict], np.ndarray]:
    out, keep = [], []
    for i, e in enumerate(events):
        if out and abs(out[-1]["t1"] - e["t0"]) < 1e-3 and out[-1]["name"] == e["name"] and e["status"] != "unsure":
            out[-1]["t1"] = e["t1"]
            continue
        out.append(e)
        keep.append(i)
    return out, (emb[keep] if len(emb) else emb)


def search(query: str, emb: np.ndarray, top: int = 20) -> list[tuple[int, float]]:
    """Rank a project's sounds by how well they match a text description (CLAP text -> audio)."""
    if not len(emb):
        return []
    q = models.clap_text_bank((f"the sound of {query}",))[0]
    sims = emb @ q
    order = np.argsort(-sims)[:top]
    return [(int(i), float(sims[i])) for i in order]


_NOT_A_NAME = {"", "&", "AND", "OF", "THE", "MISC", "GENERAL"}


def _words(text: str) -> set[str]:
    """Upper-case words without their plural s, so DOOR finds DOORS and BIRDS finds BIRD OF PREY."""
    return {w[:-1] if len(w) > 3 and w.endswith("S") else w for w in re.split(r"[^A-Z0-9]+", text.upper())} - _NOT_A_NAME


@lru_cache(None)
def _category_words() -> list[tuple[str, set[str], set[str]]]:
    """(category, its own words, the words of its subcategories), in UCS order."""
    subs: dict[str, set[str]] = {}
    for r in ucs():
        subs.setdefault(r["Category"], set()).update(_words(r["SubCategory"]))
    return [(c, _words(c), w) for c, w in subs.items()]


@lru_cache(None)
def catids() -> frozenset[str]:
    return frozenset(r["CatID"] for r in ucs())


def guess_category(name: str) -> str:
    """The UCS category a typed name belongs to: a word that names a category counts 3, one that names one of its
    subcategories 2. CAR HORN is VEHICLES (car + horn) before HORNS; DOOR SLAM is DOORS before AIRCRAFT · DOOR."""
    typed = _words(name)
    best, cat = 0, "CUSTOM"
    for c, own, sub in _category_words():
        score = sum(3 if w in own else 2 if w in sub else 0 for w in typed)
        if score > best:
            best, cat = score, c
    return cat
