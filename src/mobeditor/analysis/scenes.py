"""Shot-boundary detection that also works on handheld footage with quick dissolves.

1. Candidates: local peaks of FFmpeg's per-frame scene-change score, at a low threshold, so soft
   cuts and short dissolves are not missed.
2. Verification: a candidate is kept only if the picture a moment before and after it differs much
   more than the picture changes *within* each side (camera shake, pans). Very strong peaks are
   hard cuts and are kept without the check.

Real-world check: on a handheld phone montage with ~0.15 s dissolves and no hard cuts, the old
single-threshold detector found 0 of ~30 cuts; this finds them and rejects camera-shake peaks.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from ..ffmpeg import FFmpegError, run

_PTS = re.compile(r"pts_time:([\d.]+)")
_SCORE = re.compile(r"scene_score=([\d.]+)")

FPS = 30
GW, GH = 36, 64  # structure grid source size (portrait-friendly; aspect doesn't matter much)

HARD = 0.30  # ffmpeg scene score that is a cut no matter what
CAND = 0.035  # minimum peak to consider
MIN_GAP = 0.2  # seconds between cuts


def _scene_scores(ffmpeg: str, path: Path) -> tuple[np.ndarray, np.ndarray]:
    proc = run([
        ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-an",
        "-vf", f"fps={FPS},scale=320:-2,select='gte(scene,0)',metadata=print:key=lavfi.scene_score",
        "-f", "null", "-",
    ])
    times, scores = [], []
    t = None
    for line in proc.stderr.splitlines():
        m = _PTS.search(line)
        if m:
            t = float(m.group(1))
            continue
        m = _SCORE.search(line)
        if m and t is not None:
            times.append(t)
            scores.append(float(m.group(1)))
            t = None
    return np.array(times), np.array(scores)


def _gray_frames(ffmpeg: str, path: Path) -> np.ndarray:
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-an", "-vf", f"fps={FPS},scale={GW}:{GH},format=gray",
         "-f", "rawvideo", "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1500:])
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = len(raw) // (GW * GH)
    return raw[: n * GW * GH].reshape(n, GH, GW).astype(np.float32) / 255.0


def _structure(frames: np.ndarray) -> np.ndarray:
    """8x4 block means, normalised per frame (ignores overall brightness changes)."""
    blocks = frames.reshape(len(frames), 8, GH // 8, 4, GW // 4).mean(axis=(2, 4)).reshape(len(frames), -1)
    blocks = blocks - blocks.mean(axis=1, keepdims=True)
    return blocks / (blocks.std(axis=1, keepdims=True) + 1e-6)


def _dist(feat: np.ndarray, i: int, j: int) -> float:
    n = len(feat)
    a, b = feat[min(max(i, 0), n - 1)], feat[min(max(j, 0), n - 1)]
    return 1.0 - float(np.mean(a * b))


def detect_scene_cuts(ffmpeg: str, path: Path) -> list[float]:
    times, scores = _scene_scores(ffmpeg, path)
    if len(scores) < 3:
        return []
    feat = _structure(_gray_frames(ffmpeg, path))
    k = 5  # frames (~0.17 s) either side of the candidate

    n = min(len(scores), len(feat))
    # candidates 1: per-frame change peaks (hard and soft cuts)
    peaks = {i for i in range(1, n - 1)
             if scores[i] >= CAND and scores[i] >= scores[i - 1] and scores[i] >= scores[i + 1]}
    # candidates 2: peaks of the before/after difference (dissolves spread their change over frames)
    cross_curve = np.array([_dist(feat, i - k, i + k) for i in range(n)])
    for i in range(k, n - k):
        lo, hi = max(0, i - 3), min(n, i + 4)
        if cross_curve[i] >= 0.25 and cross_curve[i] == cross_curve[lo:hi].max():
            peaks.add(i)
    # snap every candidate to the frame with the largest single-frame change nearby: the exact cut
    # (a hard cut makes the before/after difference flat-topped over several frames)
    snapped = set()
    for i in peaks:
        lo, hi = max(1, i - k), min(n - 1, i + k + 1)
        snapped.add(lo + int(np.argmax(scores[lo:hi])))
    peaks = sorted(snapped)
    accepted: list[tuple[float, float]] = []  # (time, strength)
    for i in peaks:
        t = float(times[i])
        if t < 0.1:
            continue
        if scores[i] >= HARD:
            strength = 10.0
        else:
            cross = _dist(feat, i - k, i + k)
            within = (_dist(feat, i - 3 * k, i - k) + _dist(feat, i + k, i + 3 * k)) / 2
            if cross < 0.25 or cross / (within + 0.05) < 1.0:
                continue  # camera motion inside one shot, not a new shot
            strength = cross / (within + 0.05)
        if accepted and t - accepted[-1][0] < MIN_GAP:
            if strength > accepted[-1][1]:
                accepted[-1] = (t, strength)
            continue
        accepted.append((t, strength))
    return [round(t, 3) for t, _ in accepted]


def shots_from_cuts(cuts: list[float], duration: float) -> list[tuple[float, float]]:
    bounds = [0.0, *[c for c in cuts if 0 < c < duration], duration]
    return [(round(a, 3), round(b, 3)) for a, b in zip(bounds, bounds[1:]) if b - a > 0.05]
