"""File-backed registry for uploaded media, upload links and renders.

Phase 1 keeps everything on local disk under ``Settings.data_dir``. The
interface is small on purpose so it can be swapped for S3/R2 + a database.
"""

from __future__ import annotations

import json
import secrets
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings
from .ffmpeg import ProbeInfo, probe

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".3gp"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".opus", ".flac"}
ALLOWED_EXT = VIDEO_EXT | AUDIO_EXT


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def safe_filename(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in "._- " else "_" for c in Path(name).name)
    return keep.strip() or "upload"


@dataclass
class MediaRecord:
    id: str
    filename: str
    path: str
    kind: str  # "video" | "audio"
    created: float
    probe: dict[str, Any]
    analysis_path: str | None = None
    note: str = ""

    @property
    def info(self) -> ProbeInfo:
        return ProbeInfo(**self.probe)

    def summary(self) -> dict[str, Any]:
        p = self.info
        size = p.display_size
        return {
            "media_id": self.id,
            "filename": self.filename,
            "kind": self.kind,
            "duration_s": round(p.duration, 2),
            "resolution": f"{size[0]}x{size[1]}" if size else None,
            "fps": round(p.fps, 2) if p.fps else None,
            "has_audio": p.has_audio,
            "analyzed": self.analysis_path is not None,
        }


@dataclass
class UploadLink:
    token: str
    expires: float
    media_ids: list[str] = field(default_factory=list)
    label: str = ""


@dataclass
class RenderRecord:
    id: str
    edl_path: str
    output_path: str | None
    created: float
    status: str = "pending"
    report: dict[str, Any] = field(default_factory=dict)


class Store:
    def __init__(self, settings: Settings):
        self.s = settings
        settings.ensure_dirs()
        self._lock = threading.RLock()
        self._db_file = settings.db_dir / "store.json"
        self.media: dict[str, MediaRecord] = {}
        self.links: dict[str, UploadLink] = {}
        self.renders: dict[str, RenderRecord] = {}
        self._load()

    # ---------- persistence ----------
    def _load(self) -> None:
        if not self._db_file.exists():
            return
        raw = json.loads(self._db_file.read_text("utf-8"))
        self.media = {k: MediaRecord(**v) for k, v in raw.get("media", {}).items()}
        self.links = {k: UploadLink(**v) for k, v in raw.get("links", {}).items()}
        self.renders = {k: RenderRecord(**v) for k, v in raw.get("renders", {}).items()}

    def save(self) -> None:
        with self._lock:
            raw = {
                "media": {k: asdict(v) for k, v in self.media.items()},
                "links": {k: asdict(v) for k, v in self.links.items()},
                "renders": {k: asdict(v) for k, v in self.renders.items()},
            }
            tmp = self._db_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(raw, indent=1), "utf-8")
            tmp.replace(self._db_file)

    # ---------- upload links ----------
    def create_link(self, label: str = "") -> UploadLink:
        with self._lock:
            link = UploadLink(
                token=secrets.token_urlsafe(16),
                expires=time.time() + self.s.upload_link_ttl_min * 60,
                label=label,
            )
            self.links[link.token] = link
            self.save()
            return link

    def get_link(self, token: str) -> UploadLink | None:
        link = self.links.get(token)
        if link is None or link.expires < time.time():
            return None
        return link

    def upload_url(self, link: UploadLink) -> str:
        return f"{self.s.public_base_url}/upload/{link.token}"

    # ---------- media ----------
    def add_media_file(self, src: Path, original_name: str, *, move: bool = True, link: UploadLink | None = None) -> MediaRecord:
        """Register a file already on disk (an upload temp file or a download)."""
        name = safe_filename(original_name)
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise ValueError(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}")
        media_id = new_id("med")
        folder = self.s.media_dir / media_id
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"source{ext}"
        if move:
            shutil.move(str(src), dest)
        else:
            shutil.copy2(src, dest)
        info = probe(self.s.ffprobe, dest)
        if not info.has_video and not info.has_audio:
            shutil.rmtree(folder, ignore_errors=True)
            raise ValueError("The file has no readable video or audio stream.")
        rec = MediaRecord(
            id=media_id,
            filename=name,
            path=str(dest),
            kind="video" if info.has_video else "audio",
            created=time.time(),
            probe=asdict(info),
        )
        with self._lock:
            self.media[media_id] = rec
            if link is not None:
                link.media_ids.append(media_id)
            self.save()
        return rec

    def get_media(self, media_id: str) -> MediaRecord:
        rec = self.media.get(media_id)
        if rec is None:
            raise KeyError(f"Unknown media_id '{media_id}'. Call list_media to see uploaded files.")
        return rec

    def media_folder(self, media_id: str) -> Path:
        return Path(self.get_media(media_id).path).parent

    # ---------- renders ----------
    def new_render(self) -> RenderRecord:
        rid = new_id("rnd")
        folder = self.s.renders_dir / rid
        folder.mkdir(parents=True, exist_ok=True)
        rec = RenderRecord(id=rid, edl_path=str(folder / "edl.json"), output_path=None, created=time.time())
        with self._lock:
            self.renders[rid] = rec
            self.save()
        return rec

    def get_render(self, render_id: str) -> RenderRecord:
        rec = self.renders.get(render_id)
        if rec is None:
            raise KeyError(f"Unknown render_id '{render_id}'.")
        return rec

    def render_folder(self, render_id: str) -> Path:
        return self.s.renders_dir / render_id

    def purge(self, max_age_s: float) -> dict[str, int]:
        """Delete uploads, renders and expired links older than ``max_age_s`` (saved styles are kept)."""
        cutoff = time.time() - max_age_s
        removed = {"media": 0, "renders": 0, "links": 0}
        with self._lock:
            for mid, rec in list(self.media.items()):
                if rec.created < cutoff:
                    shutil.rmtree(Path(rec.path).parent, ignore_errors=True)
                    del self.media[mid]
                    removed["media"] += 1
            for rid, rec in list(self.renders.items()):
                if rec.created < cutoff:
                    shutil.rmtree(self.render_folder(rid), ignore_errors=True)
                    del self.renders[rid]
                    removed["renders"] += 1
            for tok, link in list(self.links.items()):
                if link.expires < cutoff:
                    del self.links[tok]
                    removed["links"] += 1
            self.save()
        return removed

    def download_url(self, render_id: str) -> str:
        return f"{self.s.public_base_url}/download/{render_id}"
