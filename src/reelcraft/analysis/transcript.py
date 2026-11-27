"""Speech transcription with word-level timestamps via faster-whisper (MIT).

faster-whisper is an optional dependency (``uv sync --extra transcribe``).
Without it, analysis still works, just without captions or text-based cuts.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

# Whisper usually drops these, but when it does emit them we mark them.
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "er", "ah", "hmm", "mm", "mhm"}

_model_lock = threading.Lock()
_models: dict[str, Any] = {}


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401  # type: ignore[import-not-found]
    except ImportError:
        return False
    return True


def _get_model(size: str):
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    with _model_lock:
        if size not in _models:
            _models[size] = WhisperModel(size, device="auto", compute_type="int8")
        return _models[size]


def transcribe(path: Path, model_size: str, language: str | None = None) -> dict[str, Any]:
    model = _get_model(model_size)
    segments, info = model.transcribe(
        str(path),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    words: list[dict[str, Any]] = []
    segs: list[dict[str, Any]] = []
    for seg in segments:
        seg_words = []
        for w in seg.words or []:
            text = w.word.strip()
            if not text:
                continue
            item = {
                "w": text,
                "start": round(w.start, 3),
                "end": round(w.end, 3),
                "p": round(w.probability, 3),
            }
            if text.lower().strip(".,!?") in FILLERS:
                item["filler"] = True
            seg_words.append(item)
        words.extend(seg_words)
        segs.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "text": seg.text.strip()})
    return {
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "segments": segs,
        "words": words,
    }
