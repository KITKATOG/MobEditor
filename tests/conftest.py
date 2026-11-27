"""Synthetic test media, generated with FFmpeg so tests need no downloads."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from mobeditor.config import Settings
from mobeditor.service import Editor


def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("media")
    # "talking" clip: landscape, tone bursts with 0.7s gaps every 2s (speech/silence structure)
    ff("-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=8",
       "-f", "lavfi", "-i", "aevalsrc='0.4*sin(2*PI*220*t)*lt(mod(t\\,2)\\,1.3)':s=48000:d=8",
       "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
       str(d / "talk.mp4"))
    # b-roll clip with two hard shot changes, quiet ambience
    ff("-f", "lavfi", "-i", "smptebars=size=1280x720:rate=30:duration=3",
       "-f", "lavfi", "-i", "mandelbrot=size=1280x720:rate=30",
       "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=3",
       "-f", "lavfi", "-i", "anoisesrc=d=9:c=pink:a=0.05:r=48000",
       "-filter_complex", "[1:v]trim=duration=3,setpts=PTS-STARTPTS[m];[0:v][m][2:v]concat=n=3:v=1:a=0[v]",
       "-map", "[v]", "-map", "3:a", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-t", "9", str(d / "broll.mp4"))
    # music: click track at exactly 120 BPM
    ff("-f", "lavfi", "-i", "aevalsrc='0.8*sin(2*PI*880*t)*exp(-30*mod(t\\,0.5))+0.2*sin(2*PI*110*t)':s=44100:d=16",
       str(d / "music.wav"))
    return d


@pytest.fixture()
def editor(tmp_path) -> Editor:
    s = Settings()
    s.data_dir = tmp_path / "data"
    s.whisper_model = ""  # no transcription in tests (faster-whisper optional)
    s.public_base_url = "http://testserver"
    return Editor(s)
