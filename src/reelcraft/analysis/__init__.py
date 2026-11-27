"""Footage analysis: everything the editing brain needs to know before cutting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from ..config import Settings
from ..storage import MediaRecord, Store
from . import beats, color, faces, quality, scenes, silence, transcript

Progress = Callable[[float, str], None]


def analyze(store: Store, media_id: str, progress: Progress, *, transcribe: bool = True, language: str | None = None) -> dict[str, Any]:
    s: Settings = store.s
    rec: MediaRecord = store.get_media(media_id)
    path = Path(rec.path)
    info = rec.info
    result: dict[str, Any] = {"media_id": media_id, "duration": info.duration, "kind": rec.kind}
    notes: list[str] = []

    if info.has_audio:
        progress(0.05, "Finding silences")
        sil = silence.detect_silences(s.ffmpeg, path, info.duration)
        result["silences"] = sil
        result["speech_regions"] = silence.speech_regions(sil, info.duration)

        progress(0.15, "Measuring audio energy")
        result["energy"] = {"window_s": 0.5, "values": beats.energy_curve(s.ffmpeg, path)}

        progress(0.25, "Detecting beats")
        result["beats"] = beats.detect_beats(s.ffmpeg, path)
    else:
        result["silences"], result["speech_regions"] = [], [(0.0, info.duration)]

    if info.has_video:
        progress(0.4, "Detecting shot changes")
        cuts = scenes.detect_scene_cuts(s.ffmpeg, path)
        shot_ranges = scenes.shots_from_cuts(cuts, info.duration)

        progress(0.55, "Scoring visual quality")
        stats = quality.frame_stats(s.ffmpeg, path)
        result["shots"] = [
            {"start": a, "end": b, **quality.score_range(stats, a, b)} for a, b in shot_ranges
        ]
        result["frame_stats"] = stats

        result["color"] = color.color_stats(s.ffmpeg, path)

        if faces.available() and info.display_size:
            progress(0.6, "Finding faces for reframing")
            result["faces"] = faces.detect_faces(s.ffmpeg, path, info.display_size)
        else:
            notes.append("Face tracking skipped: install the faces extra (uv sync --extra faces).")

    if transcribe and info.has_audio and s.whisper_model:
        if transcript.available():
            progress(0.65, f"Transcribing speech (whisper {s.whisper_model})")
            result["transcript"] = transcript.transcribe(path, s.whisper_model, language)
        else:
            notes.append("Transcription skipped: faster-whisper is not installed (uv sync --extra transcribe).")
    result["notes"] = notes

    out = store.media_folder(media_id) / "analysis.json"
    out.write_text(json.dumps(result), "utf-8")
    rec.analysis_path = str(out)
    store.save()
    progress(1.0, "Analysis complete")
    return summarize(result)


def load(store: Store, media_id: str) -> dict[str, Any]:
    rec = store.get_media(media_id)
    if not rec.analysis_path or not Path(rec.analysis_path).exists():
        raise ValueError(f"Media '{media_id}' has not been analyzed yet. Call analyze_media first.")
    return json.loads(Path(rec.analysis_path).read_text("utf-8"))


def summarize(a: dict[str, Any], *, max_words: int = 1500) -> dict[str, Any]:
    """A compact view for the language model: enough to plan an edit, small enough to read."""
    out: dict[str, Any] = {
        "media_id": a["media_id"],
        "duration_s": round(a["duration"], 2),
        "kind": a["kind"],
    }
    sil = a.get("silences", [])
    out["silence_total_s"] = round(sum(e - s for s, e in sil), 2)
    out["speech_regions"] = a.get("speech_regions", [])
    if b := a.get("beats"):
        out["music"] = {"bpm": b.get("bpm"), "beat_count": len(b.get("beats", [])), "first_beats": b.get("beats", [])[:16]}
    if shots := a.get("shots"):
        out["shots"] = [
            {"i": i, "start": s["start"], "end": s["end"], "quality": s["score"]}
            for i, s in enumerate(shots)
        ]
        ranked = sorted(range(len(shots)), key=lambda i: shots[i]["score"], reverse=True)
        out["best_shot_indexes"] = ranked[:5]
        out["weak_shot_indexes"] = [i for i in ranked if shots[i]["score"] < 0.3]
    if f := a.get("faces"):
        n_frames = max(1, len(a.get("frame_stats", [])))
        out["faces_visible_pct"] = round(100 * len(f["samples"]) / n_frames)
    if e := a.get("energy"):
        vals = e["values"]
        top = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)[:5]
        out["loudest_moments_s"] = sorted(round(i * e["window_s"], 1) for i in top)
    if t := a.get("transcript"):
        words = t["words"]
        out["transcript"] = {
            "language": t["language"],
            "word_count": len(words),
            "filler_count": sum(1 for w in words if w.get("filler")),
            # timestamped segments let the model choose cuts by meaning
            "segments": [
                {"start": s["start"], "end": s["end"], "text": s["text"]} for s in t["segments"]
            ][: max_words // 10],
        }
    if a.get("notes"):
        out["notes"] = a["notes"]
    return out
