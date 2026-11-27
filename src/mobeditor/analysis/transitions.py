"""Classify how a video moves from shot to shot: hard cut, crossfade, dip to black or white flash.

Also finds gradual transitions that shot detection misses (slow dissolves) by looking for runs of
moderate frame change between two stable shots.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..ffmpeg import FFmpegError

FPS = 15.0
W, H = 64, 36


def _luma(ffmpeg: str, path: Path) -> np.ndarray:
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-an", "-vf", f"fps={FPS},scale={W}:{H},format=gray",
         "-f", "rawvideo", "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1500:])
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = len(raw) // (W * H)
    return raw[: n * W * H].reshape(n, H * W).astype(np.float32) / 255.0


def classify_cuts(ffmpeg: str, path: Path, cuts: list[float]) -> list[dict[str, Any]]:
    """For each cut time, decide which transition it is."""
    frames = _luma(ffmpeg, path)
    if len(frames) < 3:
        return []
    bright = frames.mean(axis=1)
    diff = np.concatenate([[0.0], np.abs(np.diff(frames, axis=0)).mean(axis=1)])
    out = []
    cuts = sorted(cuts)
    for n, t in enumerate(cuts):
        i = int(round(t * FPS))
        # never let the window reach the neighbouring cut (fast edits)
        gap_prev = (t - cuts[n - 1]) if n else 1.0
        gap_next = (cuts[n + 1] - t) if n + 1 < len(cuts) else 1.0
        reach_lo = max(1, min(8, int(gap_prev / 2 * FPS) - 1))
        reach_hi = max(1, min(8, int(gap_next / 2 * FPS) - 1))
        lo, hi = max(1, i - reach_lo), min(len(frames), i + reach_hi + 1)
        if hi - lo < 3:
            continue
        win_b, win_d = bright[lo:hi], diff[lo:hi]
        around = np.concatenate([bright[max(0, lo - 8):lo], bright[hi:hi + 8]])
        base_b = float(np.median(around if len(around) else win_b))
        peak = float(win_d.max())
        kind = "cut"
        if win_b.max() > 0.85 and win_b.max() - base_b > 0.25:
            kind = "flash"
        elif win_b.min() < 0.07 and base_b > 0.15:
            kind = "dip_black"
        elif peak > 0:
            active = int((win_d > max(0.012, 0.3 * peak)).sum())
            # a hard cut changes the picture in one frame; a dissolve spreads it over several
            if active >= 4:
                kind = "crossfade"
        # blend length: frames carrying at least half the peak change (camera shake stays below that)
        span = int((win_d > max(0.012, 0.5 * peak)).sum()) / FPS if peak > 0 else 0.0
        out.append({"t": round(t, 3), "type": kind, "duration_s": round(span, 2)})
    return out


def find_gradual(ffmpeg: str, path: Path, known_cuts: list[float]) -> list[float]:
    """Mid-points of slow dissolves: >=0.25 s of steady moderate change between still-ish stretches."""
    frames = _luma(ffmpeg, path)
    if len(frames) < 10:
        return []
    diff = np.abs(np.diff(frames, axis=0)).mean(axis=1)
    calm = np.median(diff)
    moving = diff > max(0.006, calm * 3)
    found, start = [], None
    for k, m in enumerate(np.append(moving, False)):
        if m and start is None:
            start = k
        elif not m and start is not None:
            before, after = max(0, start - 2), min(len(frames) - 1, k + 2)
            content_changed = float(np.abs(frames[after] - frames[before]).mean()) > 0.08
            if 0.25 <= (k - start) / FPS <= 2.0 and content_changed:  # a pan returns similar content less often
                mid = (start + k) / 2 / FPS
                if all(abs(mid - c) > 0.5 for c in known_cuts):
                    found.append(round(mid, 3))
            start = None
    return found
