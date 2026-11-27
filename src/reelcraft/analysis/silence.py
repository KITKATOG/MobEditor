"""Silence / dead-air detection using FFmpeg's silencedetect filter."""

from __future__ import annotations

import re
from pathlib import Path

from ..ffmpeg import run

_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def detect_silences(ffmpeg: str, path: Path, duration: float, *, noise_db: float = -35.0, min_silence: float = 0.4) -> list[tuple[float, float]]:
    """Return a list of (start, end) silent intervals in seconds."""
    proc = run([
        ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-vn",
        "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}",
        "-f", "null", "-",
    ])
    out: list[tuple[float, float]] = []
    start: float | None = None
    for line in proc.stderr.splitlines():
        m = _START.search(line)
        if m:
            start = max(0.0, float(m.group(1)))
            continue
        m = _END.search(line)
        if m and start is not None:
            out.append((round(start, 3), round(float(m.group(1)), 3)))
            start = None
    if start is not None:  # silence runs to the end of the file
        out.append((round(start, 3), round(duration, 3)))
    return out


def regions_from_words(
    words: list[dict],
    silences: list[tuple[float, float]],
    duration: float,
    *,
    max_gap: float = 0.35,
    pad: float = 0.08,
    snap: float = 0.3,
) -> list[tuple[float, float]]:
    """Keep-regions built from word timings (skipping fillers), with edges snapped to real silence.

    Whisper's word times can be off by 0.1-0.3 s, so a boundary that lands on sound is moved
    outward to where the silence actually starts/ends (up to ``snap`` seconds) to avoid clipping.
    """
    spans: list[list[float]] = []
    for w in words:
        if w.get("filler"):
            continue
        s, e = w["start"] - pad, w["end"] + pad
        if spans and s - spans[-1][1] <= max_gap:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])

    def in_silence(t: float) -> bool:
        return any(a <= t <= b for a, b in silences)

    out: list[tuple[float, float]] = []
    for s, e in spans:
        if not in_silence(s):
            prev_ends = [b for a, b in silences if b <= s and s - b <= snap]
            if prev_ends:
                s = max(prev_ends) - 0.03
        if not in_silence(e):
            next_starts = [a for a, b in silences if a >= e and a - e <= snap]
            if next_starts:
                e = min(next_starts) + 0.03
        s, e = max(0.0, s), min(duration, e)
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        elif e - s > 0.1:
            out.append((s, e))
    return [(round(a, 3), round(b, 3)) for a, b in out]


def speech_regions(silences: list[tuple[float, float]], duration: float, *, pad: float = 0.12, min_len: float = 0.3) -> list[tuple[float, float]]:
    """Complement of the silences: the parts worth keeping, padded slightly so words aren't clipped."""
    regions: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in silences:
        if s - cursor >= min_len:
            regions.append((max(0.0, cursor - pad), min(duration, s + pad)))
        cursor = max(cursor, e)
    if duration - cursor >= min_len:
        regions.append((max(0.0, cursor - pad), duration))
    # merge overlaps created by padding
    merged: list[tuple[float, float]] = []
    for s, e in regions:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [(round(s, 3), round(e, 3)) for s, e in merged]
