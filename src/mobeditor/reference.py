"""Reference styles: learn how a video is edited and reuse that style on new footage.

From a reference video we measure its *style*, never reuse its content:
pacing (shot-length rhythm, hook length, speed-up/slow-down), how cuts relate to the music
(cut-on-beat share, beats per shot), which transitions it uses, and its colour look. Caption
style is read by the language model from the contact sheet and saved with ``set_style_captions``.
Profiles are saved, so a user can keep a "brand style" and apply it to every new video.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import analysis
from .analysis import color, transitions
from .edl import CaptionStyle
from .review import contact_sheet
from .storage import Store, new_id

Progress = Callable[[float, str], None]


def styles_dir(store: Store) -> Path:
    d = store.s.db_dir / "styles"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _nearest(x: float, options: tuple[int, ...] = (1, 2, 4, 8)) -> int:
    return min(options, key=lambda o: abs(np.log2(max(x, 0.1) / o)))


def extract(store: Store, media_id: str, name: str, progress: Progress) -> dict[str, Any]:
    s = store.s
    rec = store.get_media(media_id)
    if rec.kind != "video":
        raise ValueError("A reference style needs a video file.")
    try:
        a = analysis.load(store, media_id)
    except ValueError:
        progress(0.02, "Analyzing the reference first")
        analysis.analyze(store, media_id, lambda p, m: progress(0.02 + 0.5 * p, m))
        a = analysis.load(store, media_id)
    path = Path(rec.path)
    dur = a["duration"]

    progress(0.55, "Measuring transitions")
    hard = [sh["start"] for sh in a.get("shots", [])[1:]]
    gradual = transitions.find_gradual(s.ffmpeg, path, hard)
    cuts = sorted(hard + gradual)
    trans = transitions.classify_cuts(s.ffmpeg, path, cuts)
    bounds = [0.0, *cuts, dur]
    lengths = [round(b - a_, 3) for a_, b in zip(bounds, bounds[1:]) if b - a_ > 0.05]
    counts: dict[str, int] = {}
    for t in trans:
        counts[t["type"]] = counts.get(t["type"], 0) + 1
    dominant = max(counts, key=counts.get) if counts else "cut"

    progress(0.7, "Matching cuts to the music")
    beats = a.get("beats") or {}
    music: dict[str, Any] = {"bpm": beats.get("bpm")}
    if beats.get("bpm") and len(beats.get("beats", [])) >= 8:
        bt = np.array(beats["beats"])
        period = 60.0 / beats["bpm"]
        on = [c for c in cuts if np.min(np.abs(bt - c)) <= min(0.09, period / 4)]
        music["cut_on_beat_pct"] = round(100 * len(on) / max(1, len(cuts)))
        music["beats_per_shot"] = _nearest(float(np.median(lengths)) / period)
        music["sequence_beats"] = [max(1, int(round(x / period))) for x in lengths]

    progress(0.8, "Reading the colour look")
    look = color.color_stats(s.ffmpeg, path)
    tl = color.timeline(s.ffmpeg, path)
    xf = [t["duration_s"] for t in trans if t["type"] == "crossfade" and t["duration_s"] > 0]
    half = max(1, len(lengths) // 2)
    first_half, second_half = np.mean(lengths[:half]), np.mean(lengths[half:]) if len(lengths) > 1 else np.mean(lengths)
    trend = "speeds up" if second_half < first_half * 0.8 else "slows down" if second_half > first_half * 1.25 else "steady"
    t = a.get("transcript")
    talking = bool(t and dur and len(t["words"]) / (dur / 60) > 40)

    style_id = new_id("sty")
    folder = styles_dir(store) / style_id
    folder.mkdir(parents=True, exist_ok=True)
    progress(0.9, "Making the reference contact sheet")
    mids = [a_ + (b - a_) / 2 for a_, b in zip(bounds, bounds[1:])][:24]
    try:
        contact_sheet(s.ffmpeg, path, mids, folder / "contact_sheet.jpg")
    except Exception:
        pass

    arr = np.array(lengths)
    profile: dict[str, Any] = {
        "style_id": style_id,
        "name": name or rec.filename,
        "created": time.time(),
        "reference_media_id": media_id,
        "duration_s": round(dur, 2),
        "talking": talking,
        "pacing": {
            "shots": len(lengths),
            "cuts_per_min": round(60 * len(cuts) / max(dur, 0.1), 1),
            "avg_shot_s": round(float(arr.mean()), 2),
            "median_shot_s": round(float(np.median(arr)), 2),
            "p25_shot_s": round(float(np.percentile(arr, 25)), 2),
            "p75_shot_s": round(float(np.percentile(arr, 75)), 2),
            "hook_shot_s": lengths[0],
            "trend": trend,
            "sequence_s": lengths[:80],
        },
        "music": music,
        "transitions": {"counts": counts, "dominant": dominant, "sequence": [x["type"] for x in trans][:80]},
        "color": look,
        "look": color.describe(look),
        "sections": tl.get("sections", []),
        "vignette_ratio": tl.get("edge_center_ratio"),
        "fade_in": tl.get("fade_in", 0.0),
        "fade_out": tl.get("fade_out", 0.0),
        "crossfade_s": round(float(np.clip(np.median(xf), 0.08, 1.0)), 2) if xf else None,
        "text_overlays": [],
        "captions": None,
        "caption_notes": "",
    }
    (folder / "profile.json").write_text(json.dumps(profile, indent=1), "utf-8")
    progress(1.0, "Style saved")
    return summarize(profile)


def load(store: Store, style_id: str) -> dict[str, Any]:
    p = styles_dir(store) / style_id / "profile.json"
    if not p.exists():
        raise KeyError(f"Unknown style_id '{style_id}'. Call list_reference_styles.")
    return json.loads(p.read_text("utf-8"))


def save(store: Store, profile: dict[str, Any]) -> None:
    p = styles_dir(store) / profile["style_id"] / "profile.json"
    p.write_text(json.dumps(profile, indent=1), "utf-8")


def contact_sheet_path(store: Store, style_id: str) -> Path | None:
    p = styles_dir(store) / style_id / "contact_sheet.jpg"
    return p if p.exists() else None


def set_captions(store: Store, style_id: str, caption: CaptionStyle | None, notes: str = "") -> dict[str, Any]:
    prof = load(store, style_id)
    prof["captions"] = caption.model_dump() if caption else None
    prof["caption_notes"] = notes
    prof["captions_checked"] = True  # None now means "the reference has no captions"
    save(store, prof)
    return summarize(prof)


def set_text(store: Store, style_id: str, overlays: list[dict[str, Any]]) -> dict[str, Any]:
    """Save the on-screen text the model read from the reference (times are reference seconds)."""
    from .edl import TextOverlay

    prof = load(store, style_id)
    prof["text_overlays"] = [TextOverlay.model_validate(o).model_dump() for o in overlays]
    save(store, prof)
    return summarize(prof)


def list_styles(store: Store) -> list[dict[str, Any]]:
    out = []
    for p in sorted(styles_dir(store).glob("*/profile.json")):
        prof = json.loads(p.read_text("utf-8"))
        out.append({
            "style_id": prof["style_id"],
            "name": prof["name"],
            "avg_shot_s": prof["pacing"]["avg_shot_s"],
            "look": prof["look"],
            "has_caption_style": prof["captions"] is not None,
        })
    return out


def summarize(prof: dict[str, Any]) -> dict[str, Any]:
    p = prof["pacing"]
    m = prof["music"]
    lines = [
        f"{p['shots']} shots in {prof['duration_s']}s ({p['cuts_per_min']} cuts/min), average shot {p['avg_shot_s']}s, pacing {p['trend']}.",
        f"Opens with a {p['hook_shot_s']}s hook shot.",
    ]
    if m.get("cut_on_beat_pct") is not None:
        lines.append(f"{m['cut_on_beat_pct']}% of cuts land on the beat ({m['bpm']} BPM), usually every {m['beats_per_shot']} beat(s).")
    tr = prof["transitions"]
    if tr["counts"]:
        lines.append("Transitions: " + ", ".join(f"{k} x{v}" for k, v in sorted(tr["counts"].items(), key=lambda kv: -kv[1])) + ".")
    secs = prof.get("sections") or []
    if len(secs) > 1:
        lines.append("Colour sections: " + ", ".join(f"{x['mode']} {x['start']}-{x['end']}s" for x in secs) + ".")
    if prof.get("vignette_ratio") is not None and prof["vignette_ratio"] < 0.85:
        lines.append(f"Vignette: edges at {prof['vignette_ratio']:.0%} of centre brightness.")
    if prof.get("fade_out"):
        lines.append(f"Fades to black over the last {prof['fade_out']}s.")
    if prof.get("text_overlays"):
        lines.append("Text: " + "; ".join(f"'{t['text']}' {t['start']}-{t['end']}s" for t in prof["text_overlays"]) + ".")
    if prof["look"]:
        lk = prof["look"]
        lines.append(f"Look: {lk['brightness']}, {lk['contrast']} contrast, {lk['saturation']} colour, {lk['temperature']} temperature.")
    return {
        "style_id": prof["style_id"],
        "name": prof["name"],
        "summary": lines,
        "talking": prof["talking"],
        "captions": prof["captions"],
        "caption_style_saved": prof["captions"] is not None,
        "next_step": (
            "Look at the contact sheet (get_reference_style). If the reference shows on-screen captions, "
            "save their look with set_style_captions. Then auto_edit with reference_style_id."
            if prof["captions"] is None else "Use auto_edit with reference_style_id to apply this style."
        ),
    }
