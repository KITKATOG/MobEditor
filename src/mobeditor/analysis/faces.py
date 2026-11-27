"""Face positions over time, used to keep people in frame when reframing (e.g. 16:9 -> 9:16).

Detector, best first:
* YuNet (OpenCV, MIT) if ``MOBEDITOR_YUNET_MODEL`` points at its .onnx file
* OpenCV's bundled Haar cascade (no download needed)
Both come from the optional ``faces`` extra (opencv-python-headless).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from ..ffmpeg import FFmpegError

SAMPLE_W = 480


def available() -> bool:
    try:
        import cv2  # noqa: F401  # type: ignore[import-not-found]
    except ImportError:
        return False
    return True


def _frames(ffmpeg: str, path: Path, size: tuple[int, int], fps: float):
    w, h = size
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-an", "-vf", f"fps={fps},scale={w}:{h}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1500:])
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = len(raw) // (w * h * 3)
    return raw[: n * w * h * 3].reshape(n, h, w, 3)


def _detector(w: int, h: int):
    import cv2  # type: ignore[import-not-found]

    model = os.environ.get("MOBEDITOR_YUNET_MODEL")
    if model and Path(model).exists():
        det = cv2.FaceDetectorYN_create(model, "", (w, h), 0.7)

        def detect(img):
            _, faces = det.detect(img)
            return [] if faces is None else [tuple(f[:4]) for f in faces]

        return detect, "yunet"

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def detect(img):
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        found = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(max(24, h // 14),) * 2)
        return [tuple(map(float, f)) for f in found]

    return detect, "haar"


def detect_faces(ffmpeg: str, path: Path, display_size: tuple[int, int], *, fps: float = 2.0) -> dict[str, Any]:
    """Largest face per sampled frame: centre (cx, cy) and height, all as fractions of the frame."""
    sw, sh = display_size
    w = SAMPLE_W
    h = max(2, round(sh * w / sw / 2) * 2)
    detect, method = _detector(w, h)
    samples = []
    for i, frame in enumerate(_frames(ffmpeg, path, (w, h), fps)):
        faces = detect(frame)
        if not faces:
            continue
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        samples.append({
            "t": round(i / fps, 2),
            "cx": round((x + fw / 2) / w, 3),
            "cy": round((y + fh / 2) / h, 3),
            "size": round(fh / h, 3),
        })
    return {"method": method, "fps": fps, "samples": samples}


def focus_for_range(faces: dict[str, Any] | None, start: float, end: float) -> tuple[float, float] | None:
    """Where to centre the crop for a clip: the median face position, nudged up for headroom."""
    if not faces:
        return None
    sel = [s for s in faces.get("samples", []) if start - 0.25 <= s["t"] <= end + 0.25]
    if len(sel) < max(1, int((end - start) * faces.get("fps", 2) * 0.3)):
        return None  # face only briefly visible: keep the default framing
    cx = float(np.median([s["cx"] for s in sel]))
    cy = float(np.median([s["cy"] for s in sel]))
    size = float(np.median([s["size"] for s in sel]))
    # keep eyes in the upper third: aim slightly below the face centre
    return round(cx, 3), round(min(1.0, cy + size * 0.35), 3)
