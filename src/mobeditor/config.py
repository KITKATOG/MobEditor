"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"MOBEDITOR_{name}", default)


def _public_url() -> str:
    """Explicit setting first, then what common hosts provide (Render, Railway, Hugging Face, Fly), then localhost."""
    url = os.environ.get("MOBEDITOR_PUBLIC_BASE_URL") or os.environ.get("RENDER_EXTERNAL_URL")
    if not url and os.environ.get("RAILWAY_PUBLIC_DOMAIN"):
        url = "https://" + os.environ["RAILWAY_PUBLIC_DOMAIN"]
    if not url and os.environ.get("SPACE_HOST"):  # Hugging Face Spaces
        url = "https://" + os.environ["SPACE_HOST"]
    if not url and os.environ.get("FLY_APP_NAME"):
        url = f"https://{os.environ['FLY_APP_NAME']}.fly.dev"
    return (url or "http://localhost:8000").rstrip("/")


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", "./data")).resolve())
    # Public URL users' phones reach this server at (used in upload/download links).
    public_base_url: str = field(default_factory=lambda: _public_url())
    host: str = field(default_factory=lambda: _env("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("MOBEDITOR_PORT") or os.environ.get("PORT") or 8000))
    # Max upload size per file, in MB.
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "2048")))
    # Upload links expire after this many minutes.
    upload_link_ttl_min: int = field(default_factory=lambda: int(_env("UPLOAD_LINK_TTL_MIN", "60")))
    # faster-whisper model size: tiny, base, small, medium, large-v3. Empty disables transcription.
    whisper_model: str = field(default_factory=lambda: _env("WHISPER_MODEL", "small"))
    # uploads and renders are deleted after this many hours (0 = keep forever)
    retention_hours: float = field(default_factory=lambda: float(_env("RETENTION_HOURS", "48")))
    worker_threads: int = field(default_factory=lambda: int(_env("WORKERS", "2")))
    ffmpeg: str = field(default_factory=lambda: _env("FFMPEG", "ffmpeg"))
    ffprobe: str = field(default_factory=lambda: _env("FFPROBE", "ffprobe"))

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def renders_dir(self) -> Path:
        return self.data_dir / "renders"

    @property
    def db_dir(self) -> Path:
        return self.data_dir / "db"

    def ensure_dirs(self) -> None:
        for d in (self.media_dir, self.renders_dir, self.db_dir):
            d.mkdir(parents=True, exist_ok=True)
