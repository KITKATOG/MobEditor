"""Thin helpers around the ffmpeg / ffprobe command-line tools."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class FFmpegError(RuntimeError):
    pass


def run(args: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command, raising FFmpegError with the tail of stderr on failure."""
    proc = subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise FFmpegError(f"{Path(args[0]).name} failed (exit {proc.returncode}):\n{tail}")
    return proc


@dataclass
class ProbeInfo:
    duration: float
    width: int | None
    height: int | None
    fps: float | None
    rotation: int
    has_video: bool
    has_audio: bool
    sample_rate: int | None

    @property
    def display_size(self) -> tuple[int, int] | None:
        """Width/height as shown to the viewer (phone videos often carry a rotation flag)."""
        if self.width is None or self.height is None:
            return None
        if self.rotation % 180 == 90:
            return self.height, self.width
        return self.width, self.height


def _parse_fps(rate: str | None) -> float | None:
    if not rate or rate in ("0/0", "0"):
        return None
    if "/" in rate:
        num, den = rate.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else None
    return float(rate)


def probe(ffprobe: str, path: Path) -> ProbeInfo:
    proc = run([ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    rotation = 0
    if video:
        for sd in video.get("side_data_list", []) or []:
            if "rotation" in sd:
                rotation = int(round(float(sd["rotation"]))) % 360
        tag_rot = video.get("tags", {}).get("rotate")
        if tag_rot:
            rotation = int(tag_rot) % 360

    duration = float(data.get("format", {}).get("duration") or 0.0)
    if not duration:
        for s in streams:
            if s.get("duration"):
                duration = max(duration, float(s["duration"]))

    return ProbeInfo(
        duration=duration,
        width=int(video["width"]) if video else None,
        height=int(video["height"]) if video else None,
        fps=_parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate")) if video else None,
        rotation=rotation,
        has_video=video is not None,
        has_audio=audio is not None,
        sample_rate=int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
    )


def read_mono_pcm(ffmpeg: str, path: Path, sample_rate: int = 22050) -> np.ndarray:
    """Decode a file's audio track to a mono float32 numpy array."""
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1500:])
    return np.frombuffer(proc.stdout, dtype=np.float32)
