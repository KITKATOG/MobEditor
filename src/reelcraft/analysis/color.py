"""Colour look: measure a video's colour statistics and build a LUT that moves other footage
towards that look (Reinhard-style transfer in CIE Lab, written as a .cube 3D LUT for FFmpeg).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..ffmpeg import FFmpegError

W, H = 160, 90

# sRGB (D65) <-> XYZ matrices
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_MI = np.linalg.inv(_M)
_WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb in 0..1, shape (..., 3) -> Lab."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    lin = np.clip(xyz @ _MI.T, 0, None)
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1)


def _frames(ffmpeg: str, path: Path, fps: float, pre: str = "") -> np.ndarray:
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-an", "-vf", f"{pre + ',' if pre else ''}fps={fps},scale={W}:{H}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1500:])
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = len(raw) // (W * H * 3)
    return raw[: n * W * H * 3].reshape(n, H, W, 3).astype(np.float32) / 255.0


def color_stats(ffmpeg: str, path: Path, *, fps: float = 1.0, pre: str = "") -> dict[str, Any]:
    """Lab statistics of a video; ``pre`` is an optional filter applied first (e.g. a vignette)."""
    frames = _frames(ffmpeg, path, fps, pre)
    if len(frames) == 0:
        return {}
    lab = rgb_to_lab(frames.reshape(-1, 3))
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    chroma = np.hypot(a, b)
    return {
        "mean": [round(float(x), 3) for x in lab.mean(axis=0)],
        "std": [round(float(x), 3) for x in lab.std(axis=0)],
        "L_p5": round(float(np.percentile(L, 5)), 2),
        "L_p95": round(float(np.percentile(L, 95)), 2),
        "chroma": round(float(chroma.mean()), 2),
        "pixels": int(len(lab)),
    }


def describe(stats: dict[str, Any]) -> dict[str, str]:
    """Plain-language description of a look, for the model and the user."""
    if not stats:
        return {}
    L, a, b = stats["mean"]
    contrast = stats["L_p95"] - stats["L_p5"]
    return {
        "brightness": "dark/moody" if L < 38 else "bright/airy" if L > 62 else "balanced",
        "contrast": "high" if contrast > 75 else "low/flat" if contrast < 45 else "medium",
        "saturation": "vivid" if stats["chroma"] > 30 else "muted" if stats["chroma"] < 14 else "natural",
        "temperature": "warm" if b > 8 else "cool" if b < -4 else "neutral",
        "tint": "magenta" if a > 6 else "green" if a < -4 else "neutral",
    }


def combine(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool the statistics of several clips (weighted by pixel count)."""
    stats_list = [s for s in stats_list if s]
    if not stats_list:
        return {}
    w = np.array([s["pixels"] for s in stats_list], dtype=float)
    w /= w.sum()
    means = np.array([s["mean"] for s in stats_list])
    stds = np.array([s["std"] for s in stats_list])
    mean = (w[:, None] * means).sum(axis=0)
    # pooled variance = within + between
    var = (w[:, None] * (stds ** 2 + (means - mean) ** 2)).sum(axis=0)
    return {
        "mean": mean.tolist(),
        "std": np.sqrt(var).tolist(),
        "L_p5": float(sum(wi * s["L_p5"] for wi, s in zip(w, stats_list))),
        "L_p95": float(sum(wi * s["L_p95"] for wi, s in zip(w, stats_list))),
        "chroma": float(sum(wi * s["chroma"] for wi, s in zip(w, stats_list))),
        "pixels": int(sum(s["pixels"] for s in stats_list)),
    }


def transfer(lab: np.ndarray, src: dict[str, Any], ref: dict[str, Any], strength: float) -> np.ndarray:
    ms, ss = np.array(src["mean"]), np.maximum(np.array(src["std"]), 1e-3)
    mr, sr = np.array(ref["mean"]), np.array(ref["std"])
    scale = np.clip(sr / ss, 0.6, 1.8)  # avoid extreme stretches on flat footage
    moved = (lab - ms) * scale + mr
    return lab + strength * (moved - lab)


def write_cube(path: Path, src: dict[str, Any], ref: dict[str, Any], *, strength: float = 0.8, size: int = 33) -> Path:
    """A 3D LUT that maps footage with ``src`` statistics towards ``ref``."""
    g = np.linspace(0, 1, size)
    # .cube order: red varies fastest, then green, then blue
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    rgb = np.stack([r, gg, b], axis=-1).reshape(-1, 3)
    out = lab_to_rgb(transfer(rgb_to_lab(rgb), src, ref, strength))
    lines = ["TITLE \"reelcraft reference look\"", f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in out]
    path.write_text("\n".join(lines) + "\n", "ascii")
    return path


def distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    """How different two looks are (Lab mean distance plus contrast/spread difference)."""
    if not a or not b:
        return float("nan")
    dm = np.linalg.norm(np.array(a["mean"]) - np.array(b["mean"]))
    ds = np.linalg.norm(np.array(a["std"]) - np.array(b["std"]))
    return round(float(dm + 0.5 * ds), 2)


# ---------------------------------------------------------------- per-section look, vignette, fades
def timeline(ffmpeg: str, path: Path, *, fps: float = 4.0) -> dict[str, Any]:
    """Colour over time: where the video is colour vs black-and-white, its vignette and fades."""
    frames = _frames(ffmpeg, path, fps)
    if len(frames) == 0:
        return {}
    n = len(frames)
    flat = frames.reshape(n, -1, 3)
    lab = rgb_to_lab(flat)
    chroma = np.hypot(lab[..., 1], lab[..., 2]).mean(axis=1)
    bright = flat.mean(axis=(1, 2))

    # sections: runs of colour / monochrome frames (short flickers are absorbed)
    mono = chroma < 3.0
    runs: list[list[Any]] = []
    for i, m in enumerate(mono):
        if runs and runs[-1][0] == m:
            runs[-1][2] = i + 1
        else:
            runs.append([m, i, i + 1])
    merged: list[list[Any]] = []
    for r in runs:
        if merged and (r[2] - r[1]) / fps < 0.5:
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    sections = []
    for k, (m, a, b) in enumerate(merged):
        sel = lab[a:b].reshape(-1, 3)
        stats = {
            "mean": [round(float(x), 3) for x in sel.mean(axis=0)],
            "std": [round(float(x), 3) for x in sel.std(axis=0)],
            "L_p5": round(float(np.percentile(sel[:, 0], 5)), 2),
            "L_p95": round(float(np.percentile(sel[:, 0], 95)), 2),
            "chroma": round(float(np.hypot(sel[:, 1], sel[:, 2]).mean()), 2),
            "pixels": int(len(sel)),
        }
        sections.append({"key": f"s{k}", "mode": "bw" if m else "color",
                         "start": round(a / fps, 2), "end": round(b / fps, 2), "color": stats})

    # vignette: edge vs centre brightness
    h, w = frames.shape[1:3]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    g = frames.mean(axis=3)
    ratio = float(np.median(g[:, r > 0.95].mean(axis=1) / np.maximum(g[:, r < 0.35].mean(axis=1), 1e-3)))

    def fade(seq: np.ndarray) -> float:
        """Length of a fade from/to black at the start of ``seq`` (seconds)."""
        if len(seq) < 3:
            return 0.0
        level = float(np.median(seq[: int(fps * 2)]))
        if level < 0.04 or seq[0] > 0.6 * level:  # not a fade from/to black
            return 0.0
        for i, v in enumerate(seq):
            if v >= 0.9 * level:
                return round(max(i, 1) / fps, 2)
        return 0.0

    return {
        "sections": sections,
        "edge_center_ratio": round(ratio, 3),
        "fade_in": fade(bright),
        "fade_out": fade(bright[::-1]),
    }


# FFmpeg vignette angle -> edge/centre brightness ratio on a flat frame (measured)
_VIGNETTE = [(0.0, 1.0), (np.pi / 6, 0.69), (np.pi / 5, 0.579), (np.pi / 4, 0.409), (np.pi / 3.5, 0.293), (np.pi / 3, 0.16)]


def vignette_angle(ref_ratio: float, footage_ratio: float = 0.96) -> float | None:
    """Vignette angle that turns footage's edge/centre ratio into the reference's."""
    raw = ref_ratio / max(footage_ratio, 0.3)
    if raw > 0.9:
        return None  # the reference has no real vignette
    # The colour-match LUT runs after the vignette and lifts dark edges back a little, and real footage
    # responds less than a flat frame, so deepen the darkening (calibrated on a real phone edit).
    target = max(0.05, 1.0 - (1.0 - raw) * 1.35)
    angles = [a for a, _ in _VIGNETTE]
    ratios = [r for _, r in _VIGNETTE]
    return round(float(np.interp(target, ratios[::-1], angles[::-1])), 3)
