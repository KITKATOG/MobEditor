"""The editor service: everything the MCP tools do, as plain Python.

Kept separate from the MCP layer so it can be tested directly and reused by
other front-ends (a web app, a CLI).
"""

from __future__ import annotations

import ipaddress
import json
import socket
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from . import analysis, planner, reference, render, review
from .config import Settings
from .edl import EDL, CaptionStyle
from .jobs import JobManager
from .storage import ALLOWED_EXT, Store, new_id
from .styles import RECIPES


class Editor:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.store = Store(self.s)
        self.jobs = JobManager(self.s.worker_threads)
        self.drafts_dir = self.s.db_dir / "drafts"
        self.drafts_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ media in
    def create_upload_link(self, label: str = "") -> dict[str, Any]:
        link = self.store.create_link(label)
        return {
            "upload_url": self.store.upload_url(link),
            "upload_token": link.token,
            "expires_in_min": self.s.upload_link_ttl_min,
            "tell_the_user": "Tap the link, choose your clips (and a music file if you want one), wait for the green ticks, then come back here.",
            "after_upload": "Call check_upload with this upload_token to get the media_ids.",
        }

    def check_upload(self, upload_token: str) -> dict[str, Any]:
        link = self.store.links.get(upload_token)
        if link is None:
            raise KeyError("Unknown upload_token.")
        media = [self.store.get_media(m).summary() for m in link.media_ids]
        return {
            "files_received": len(media),
            "media": media,
            "link_expired": link.expires < time.time(),
            "hint": "No files yet: ask the user to finish uploading." if not media else "Next: analyze_media with these media_ids.",
        }

    def add_local_file(self, path: str) -> dict[str, Any]:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"No file at {p}")
        return self.store.add_media_file(p, p.name, move=False).summary()

    def receive_upload(self, token: str, filename: str, tmp_path: Path) -> dict[str, Any]:
        link = self.store.get_link(token)
        if link is None:
            raise PermissionError("This upload link has expired. Ask Claude for a new one.")
        return self.store.add_media_file(tmp_path, filename, move=True, link=link).summary()

    def import_from_url(self, url: str) -> dict[str, Any]:
        _check_public_url(url)
        name = Path(unquote(urlparse(url).path)).name or "download.mp4"
        if Path(name).suffix.lower() not in ALLOWED_EXT:
            name += ".mp4"
        limit = self.s.max_upload_mb * 1024 * 1024

        def work(progress):
            import httpx

            progress(0.02, "Downloading")
            fd, tmp = tempfile.mkstemp(dir=self.s.data_dir, suffix=Path(name).suffix)
            size = 0
            with open(fd, "wb") as f, httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length") or 0)
                for chunk in r.iter_bytes(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(f"File is larger than {self.s.max_upload_mb} MB.")
                    f.write(chunk)
                    if total:
                        progress(0.9 * size / total, f"Downloading ({size >> 20} MB)")
            return self.store.add_media_file(Path(tmp), name, move=True).summary()

        return self.jobs.submit("import", work).public()

    def list_media(self) -> dict[str, Any]:
        items = sorted(self.store.media.values(), key=lambda r: r.created)
        return {"media": [r.summary() for r in items]}

    # ------------------------------------------------------------------ analysis
    def analyze_media(self, media_ids: list[str], transcribe: bool = True, language: str | None = None) -> dict[str, Any]:
        jobs = []
        for mid in media_ids:
            self.store.get_media(mid)  # validate early
            jobs.append(self.jobs.submit(
                "analyze",
                lambda progress, mid=mid: analysis.analyze(self.store, mid, progress, transcribe=transcribe, language=language),
            ).public())
        return {"jobs": jobs, "hint": "Call get_job for each job_id (it waits up to wait_s seconds)."}

    def get_analysis(self, media_id: str) -> dict[str, Any]:
        return analysis.summarize(analysis.load(self.store, media_id))

    def get_words(self, media_id: str, start: float = 0, end: float | None = None) -> dict[str, Any]:
        a = analysis.load(self.store, media_id)
        t = a.get("transcript")
        if not t:
            return {"media_id": media_id, "words": [], "note": "No transcript for this media."}
        end = a["duration"] if end is None else end
        words = [w for w in t["words"] if w["start"] >= start and w["end"] <= end]
        return {"media_id": media_id, "start": start, "end": end, "words": words[:800]}

    # ------------------------------------------------------------------ jobs
    def get_job(self, job_id: str, wait_s: float = 20) -> dict[str, Any]:
        return self.jobs.wait(job_id, max(0.0, min(wait_s, 50))).public()

    # ------------------------------------------------------------------ planning
    def list_styles(self) -> dict[str, Any]:
        return {"styles": [
            {"name": r.name, "description": r.description, "target_duration_s": r.target_duration, "rules": r.rules}
            for r in RECIPES.values()
        ]}

    def auto_edit(self, media_ids: list[str], **kwargs: Any) -> dict[str, Any]:
        edl, decisions = planner.plan(self.store, media_ids, **kwargs)
        draft_id = new_id("drf")
        (self.drafts_dir / f"{draft_id}.json").write_text(edl.model_dump_json(indent=2), "utf-8")
        return {
            "draft_id": draft_id,
            "duration_s": round(edl.duration, 2),
            "decisions": decisions,
            "edl": json.loads(edl.model_dump_json()),
            "next_step": "Check the decisions against what the user asked for. Adjust the EDL if needed, then render_edit.",
        }

    def get_edl(self, draft_or_render_id: str) -> dict[str, Any]:
        return json.loads(self._load_edl(draft_or_render_id).model_dump_json())

    def _load_edl(self, ref: str) -> EDL:
        if ref.startswith("drf_"):
            p = self.drafts_dir / f"{ref}.json"
            if not p.exists():
                raise KeyError(f"Unknown draft_id '{ref}'.")
            return EDL.model_validate_json(p.read_text("utf-8"))
        rec = self.store.get_render(ref)
        return EDL.model_validate_json(Path(rec.edl_path).read_text("utf-8"))

    # ------------------------------------------------------------------ reference styles
    def create_reference_style(self, media_id: str, name: str = "") -> dict[str, Any]:
        self.store.get_media(media_id)
        return self.jobs.submit("reference_style", lambda progress: reference.extract(self.store, media_id, name, progress)).public()

    def list_reference_styles(self) -> dict[str, Any]:
        return {"styles": reference.list_styles(self.store)}

    def get_reference_style(self, style_id: str) -> tuple[dict[str, Any], Path | None]:
        prof = reference.load(self.store, style_id)
        out = reference.summarize(prof)
        out["pacing"] = {k: v for k, v in prof["pacing"].items() if k != "sequence_s"}
        out["music"] = {k: v for k, v in prof["music"].items() if k != "sequence_beats"}
        out["transitions"] = prof["transitions"]["counts"]
        out["look"] = prof["look"]
        out["contact_sheet"] = (
            "Image attached: one frame from each shot of the reference. Read its caption style (position, size, "
            "colours, uppercase, words at once, highlight) and any title text style, then call set_style_captions."
        )
        return out, reference.contact_sheet_path(self.store, style_id)

    def set_style_captions(self, style_id: str, captions: CaptionStyle | dict[str, Any] | None, notes: str = "") -> dict[str, Any]:
        cap = captions if (captions is None or isinstance(captions, CaptionStyle)) else CaptionStyle.model_validate(captions)
        return reference.set_captions(self.store, style_id, cap, notes)

    def set_style_text(self, style_id: str, overlays: list[dict[str, Any]]) -> dict[str, Any]:
        return reference.set_text(self.store, style_id, overlays)

    # ------------------------------------------------------------------ render & review
    def render_edit(self, edl: EDL | dict[str, Any] | None = None, draft_id: str | None = None) -> dict[str, Any]:
        if edl is None and draft_id is None:
            raise ValueError("Pass either an edl or a draft_id.")
        if edl is None:
            edl_obj = self._load_edl(draft_id)  # type: ignore[arg-type]
        else:
            edl_obj = edl if isinstance(edl, EDL) else EDL.model_validate(edl)
        for c in edl_obj.clips:
            self.store.get_media(c.media_id)
        rec = self.store.new_render()
        job = self.jobs.submit("render", lambda progress: render.render(self.store, edl_obj, rec.id, progress))
        return {"render_id": rec.id, "estimated_duration_s": round(edl_obj.duration, 1), **job.public()}

    def review_render(self, render_id: str) -> tuple[dict[str, Any], Path | None]:
        return review.review(self.store, render_id)

    def get_result(self, render_id: str) -> dict[str, Any]:
        rec = self.store.get_render(render_id)
        if rec.status != "done":
            return {"render_id": render_id, "status": rec.status, "note": "Not finished yet."}
        base = self.s.public_base_url
        return {
            "render_id": render_id,
            "preview_url": f"{base}/preview/{render_id}",
            "download_url": self.store.download_url(render_id),
            "thumbnail_url": f"{base}/thumb/{render_id}",
            "tell_the_user": "Open the preview to watch it, or tap download to save it to your phone (then post it, or import it into VN/CapCut for final touches).",
        }


def _check_public_url(url: str) -> None:
    """Refuse URLs that point at this machine or a private network (SSRF guard)."""
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("Only http(s) links are supported.")
    try:
        infos = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"Can't resolve {u.hostname}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("That link points to a private address and can't be fetched.")
