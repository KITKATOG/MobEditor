"""Cheap per-moment visual quality signals: brightness, sharpness and motion.

Frames are decoded at low resolution and low frame rate, so this runs fast on CPU.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from ..ffmpeg import FFmpegError

W, H = 160, 90


def frame_stats(ffmpeg: str, path: Path, *, fps: float = 2.0) -> list[dict[str, float]]:
    proc = subprocess.run(
        [
            ffmpeg, "-v", "error", "-i", str(path), "-an",
            "-vf", f"fps={fps},scale={W}:{H}:force_original_aspect_ratio=disable,format=gray",
            "-f", "rawvideo", "pipe:1",
        ],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1500:])
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = len(raw) // (W * H)
    if n == 0:
        return []
    frames = raw[: n * W * H].reshape(n, H, W).astype(np.float32)
    out = []
    prev = None
    for i, f in enumerate(frames):
        # Laplacian variance as a sharpness proxy
        lap = (-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:])
        motion = float(np.abs(f - prev).mean()) if prev is not None else 0.0
        out.append({
            "t": round(i / fps, 2),
            "brightness": round(float(f.mean()) / 255, 3),
            "sharpness": round(float(lap.var()), 1),
            "motion": round(motion, 2),
        })
        prev = f
    return out


def score_range(stats: list[dict[str, float]], start: float, end: float) -> dict[str, float]:
    """Aggregate quality for a time range. ``score`` is 0..1, higher is better."""
    sel = [s for s in stats if start <= s["t"] < end] or [min(stats, key=lambda s: abs(s["t"] - start))] if stats else []
    if not sel:
        return {"score": 0.5, "brightness": 0.5, "sharpness": 0.0, "motion": 0.0}
    b = float(np.mean([s["brightness"] for s in sel]))
    sh = float(np.median([s["sharpness"] for s in sel]))
    mo = float(np.mean([s["motion"] for s in sel]))
    exposure_ok = 1.0 - min(1.0, abs(b - 0.5) / 0.4)  # penalise very dark / blown out
    sharp_ok = min(1.0, sh / 150.0)  # ~150+ looks crisp at 160x90
    shake_penalty = min(1.0, max(0.0, (mo - 25) / 40))  # huge frame-to-frame change = shaky/whip
    lively = min(1.0, mo / 12.0)  # some motion is good, keeps it dynamic
    score = 0.4 * exposure_ok + 0.35 * sharp_ok + 0.25 * lively - 0.3 * shake_penalty
    return {
        "score": round(max(0.0, min(1.0, score)), 3),
        "brightness": round(b, 3),
        "sharpness": round(sh, 1),
        "motion": round(mo, 2),
    }
