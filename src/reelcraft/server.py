"""MCP server: the tools Claude / ChatGPT call, plus the phone web pages."""

from __future__ import annotations

import argparse
import functools
import json
import os
from typing import Any, Callable, Literal, TypeVar
from urllib.parse import urlparse

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ImageContent, TextContent, ToolAnnotations

from .config import Settings
from .edl import EDL, CaptionStyle, TextOverlay
from .ffmpeg import FFmpegError
from .service import Editor
from .web import register_routes

INSTRUCTIONS = """\
Reelcraft is a professional video editor. Users are usually on a phone.

Workflow:
1. create_upload_link -> send the user the upload_url. Wait until they say they're done, then check_upload.
   (Or import_from_url if they paste a public video link.)
2. analyze_media on every clip (and on the music file, which is needed for beat-synced cuts). Wait with get_job.
3. Read get_analysis (transcript, shots, quality, beats). Ask at most one short question if the request is unclear.
   If the user shares a video and says "edit it like this", call create_reference_style on it, look at
   get_reference_style's contact sheet, save its caption look with set_style_captions and any on-screen
   text (exact words, colour, size, position, timing) with set_style_text, and pass
   reference_style_id to auto_edit. Saved styles can be reused (list_reference_styles).
4. auto_edit with the best-fitting style for a first draft. Then improve the EDL by meaning: the
   strongest hook first, drop off-topic or weak parts, match the user's requested length, tone and text.
5. render_edit, wait with get_job, then ALWAYS review_render. Look at the contact sheet and the issues;
   fix and re-render (at most 2 extra rounds) before showing the user anything.
6. get_result and give the user the preview and download links, plus 2-3 lines on what you did.
Never invent media_ids. Keep messages to the user short; they are on mobile.
"""

READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)


def _js(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, indent=1)


F = TypeVar("F", bound=Callable[..., Any])

# Errors the model can act on (bad id, unanalyzed media, ffmpeg failure). The SDK hides the text of
# any other exception from the client, so these are re-raised as ToolError to keep the message.
_USER_ERRORS = (KeyError, ValueError, FileNotFoundError, PermissionError, FFmpegError)


def _friendly(fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except _USER_ERRORS as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            raise ToolError(str(msg)) from exc

    return wrapper  # type: ignore[return-value]


def build_server(settings: Settings | None = None) -> tuple[MCPServer, Editor]:
    editor = Editor(settings)
    mcp = MCPServer(name="reelcraft", title="Reelcraft video editor", instructions=INSTRUCTIONS, version="0.1.0")

    @mcp.tool(annotations=WRITE)
    @_friendly
    def create_upload_link(label: str = "") -> str:
        """Create a one-time web link the user opens on their phone to upload clips and music.

        Send the upload_url to the user. When they say they are done, call check_upload."""
        return _js(editor.create_upload_link(label))

    @mcp.tool(annotations=READ)
    @_friendly
    def check_upload(upload_token: str) -> str:
        """List the files the user has uploaded through an upload link (returns their media_ids)."""
        return _js(editor.check_upload(upload_token))

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
    @_friendly
    def import_from_url(url: str) -> str:
        """Download a video or audio file from a public http(s) link (e.g. a shared Drive/Dropbox direct link).

        Returns a job; when done, its result has the media_id."""
        return _js(editor.import_from_url(url))

    if os.environ.get("REELCRAFT_ALLOW_LOCAL_FILES") == "1":
        @mcp.tool(annotations=WRITE)
        @_friendly
        def add_local_file(path: str) -> str:
            """Register a file from this server's disk (local testing only)."""
            return _js(editor.add_local_file(path))

    @mcp.tool(annotations=READ)
    @_friendly
    def list_media() -> str:
        """List all uploaded media with duration, resolution and whether it has been analyzed."""
        return _js(editor.list_media())

    @mcp.tool(annotations=WRITE)
    @_friendly
    def analyze_media(media_ids: list[str], transcribe: bool = True, language: str | None = None) -> str:
        """Analyze clips before editing: silences, shot changes, visual quality, audio energy, music beats
        and (if enabled) a word-timestamped transcript. Runs in the background; returns one job per file.

        language: optional ISO code like "en" or "hi" to skip auto-detection."""
        return _js(editor.analyze_media(media_ids, transcribe, language))

    @mcp.tool(annotations=READ)
    @_friendly
    def get_job(job_id: str, wait_s: float = 20) -> str:
        """Check a background job (analysis, render, import). Waits up to wait_s seconds (max 50) for it to finish."""
        return _js(editor.get_job(job_id, wait_s))

    @mcp.tool(annotations=READ)
    @_friendly
    def get_analysis(media_id: str) -> str:
        """Compact analysis of one file: transcript segments with times, shots with quality scores,
        best/weak shots, loudest moments, silences and music tempo. Use it to decide the edit."""
        return _js(editor.get_analysis(media_id))

    @mcp.tool(annotations=READ)
    @_friendly
    def get_words(media_id: str, start: float = 0, end: float | None = None) -> str:
        """Word-level transcript with timestamps for a time range. Use it to place cuts exactly between words."""
        return _js(editor.get_words(media_id, start, end))

    @mcp.tool(annotations=READ)
    @_friendly
    def list_styles() -> str:
        """List editing style recipes (pacing, captions, colour, music rules) to choose from."""
        return _js(editor.list_styles())

    @mcp.tool(annotations=WRITE)
    @_friendly
    def auto_edit(
        media_ids: list[str],
        style: Literal["reels_hype", "vlog_clean", "tutorial", "cinematic", "podcast_clip"] | None = None,
        reference_style_id: str | None = None,
        look_strength: float = 0.8,
        target_duration: float | None = None,
        music_media_id: str | None = None,
        music_offset: float = 0.0,
        aspect: Literal["9:16", "16:9", "1:1", "4:5"] = "9:16",
        hook_text: str | None = None,
        captions: bool = True,
        title: str = "Auto edit",
    ) -> str:
        """Build a first-draft edit (EDL) from analyzed clips: removes dead air and fillers, picks the best
        shots, cuts on the music's beats, applies the style's pacing, captions and colour grade.

        Returns a draft_id, the EDL and the decisions made. Review and refine it before rendering.
        style: a built-in recipe (default reels_hype). reference_style_id: follow a saved reference style
        instead (its pacing, beat rhythm, transitions, colour look and caption style); style then only
        picks the base for anything the reference doesn't define. look_strength: 0-1 colour match.
        hook_text: optional bold title shown over the first ~2.5 s."""
        return _js(editor.auto_edit(
            media_ids, style=style, reference_style_id=reference_style_id, look_strength=look_strength,
            target_duration=target_duration, music_media_id=music_media_id,
            music_offset=music_offset, aspect=aspect, hook_text=hook_text, captions=captions, title=title,
        ))

    @mcp.tool(annotations=WRITE)
    @_friendly
    def create_reference_style(media_id: str, name: str = "") -> str:
        """Learn the editing style of a reference video the user uploaded ("edit it like this one"):
        pacing and shot rhythm, hook length, cut-on-beat timing, transitions and colour look.
        Only the style is kept, never its footage or music. Runs in the background; the job result has
        the style_id. The style is saved and can be reused for future edits (a "brand style")."""
        return _js(editor.create_reference_style(media_id, name))

    @mcp.tool(annotations=READ)
    @_friendly
    def list_reference_styles() -> str:
        """List saved reference styles."""
        return _js(editor.list_reference_styles())

    @mcp.tool(annotations=READ, structured_output=False)
    @_friendly
    def get_reference_style(style_id: str) -> list[TextContent | ImageContent]:
        """Details of a reference style plus a contact sheet image of the reference (one frame per shot).
        Look at the image to read its caption and title style, then save it with set_style_captions."""
        info, sheet = editor.get_reference_style(style_id)
        out: list[TextContent | ImageContent] = [TextContent(type="text", text=_js(info))]
        if sheet is not None:
            out.append(Image(path=sheet).to_image_content())
        return out

    @mcp.tool(annotations=WRITE)
    @_friendly
    def set_style_captions(style_id: str, captions: CaptionStyle | None = None, notes: str = "") -> str:
        """Save the caption style you saw in the reference (or None if it has no captions), so auto_edit uses it.
        notes: anything else about its text style, e.g. 'big yellow title in the first second'."""
        return _js(editor.set_style_captions(style_id, captions, notes))

    @mcp.tool(annotations=WRITE)
    @_friendly
    def set_style_text(style_id: str, overlays: list[TextOverlay]) -> str:
        """Save the on-screen text you read in the reference's frames (titles, labels, stickers): exact
        wording, colour, size_pct and y_pct (as % of frame height), font, bold, box/outline, and start/end in
        reference seconds. auto_edit places it at the matching moments; the user can change the wording."""
        return _js(editor.set_style_text(style_id, [o.model_dump() for o in overlays]))

    @mcp.tool(annotations=READ)
    @_friendly
    def get_edl(draft_or_render_id: str) -> str:
        """Get the full EDL of a draft (drf_...) or a render (rnd_...) so you can change it."""
        return _js(editor.get_edl(draft_or_render_id))

    @mcp.tool(annotations=WRITE)
    @_friendly
    def render_edit(edl: EDL | None = None, draft_id: str | None = None) -> str:
        """Render an EDL to MP4 (pass a full edl, or the draft_id from auto_edit). Runs in the background:
        wait with get_job, then call review_render."""
        return _js(editor.render_edit(edl, draft_id))

    @mcp.tool(annotations=READ, structured_output=False)
    @_friendly
    def review_render(render_id: str) -> list[TextContent | ImageContent]:
        """Quality-check a finished render: pacing, black frames, dead air, loudness, captions, plus a contact
        sheet image with one frame per clip. Fix the issues and re-render before showing the user."""
        report, sheet = editor.review_render(render_id)
        out: list[TextContent | ImageContent] = [TextContent(type="text", text=_js(report))]
        if sheet is not None:
            out.append(Image(path=sheet).to_image_content())
        return out

    @mcp.tool(annotations=READ)
    @_friendly
    def get_result(render_id: str) -> str:
        """Preview, download and thumbnail links for a finished render, to give to the user."""
        return _js(editor.get_result(render_id))

    register_routes(mcp, editor)
    return mcp, editor


def build_app(settings: Settings | None = None):
    """ASGI app: MCP over streamable HTTP at /mcp (or /mcp/<secret>) plus the web pages."""
    from mcp.server.transport_security import TransportSecuritySettings

    settings = settings or Settings()
    mcp, editor = build_server(settings)
    secret = os.environ.get("REELCRAFT_MCP_SECRET", "")
    public_host = urlparse(settings.public_base_url).netloc
    hosts = ["127.0.0.1:*", "localhost:*", "127.0.0.1", "localhost"]
    if public_host and public_host not in hosts:
        hosts += [public_host, f"{public_host.split(':')[0]}:*"]
    app = mcp.streamable_http_app(
        streamable_http_path=f"/mcp/{secret}" if secret else "/mcp",
        host=settings.host,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            allowed_origins=[settings.public_base_url, "http://localhost:*", "http://127.0.0.1:*", "https://claude.ai", "https://chatgpt.com"],
        ),
    )
    return app, editor


def main() -> None:
    parser = argparse.ArgumentParser(description="Reelcraft MCP video editor")
    parser.add_argument("--stdio", action="store_true", help="Run over stdio (local MCP clients) instead of HTTP")
    args = parser.parse_args()
    settings = Settings()
    if args.stdio:
        mcp, _ = build_server(settings)
        mcp.run("stdio")
        return
    import threading
    import time

    import uvicorn

    app, editor = build_app(settings)
    if settings.retention_hours > 0:
        def janitor() -> None:
            while True:
                try:
                    editor.store.purge(settings.retention_hours * 3600)
                except Exception as exc:  # never let cleanup take the server down
                    print(f"cleanup failed: {exc}")
                time.sleep(3600)

        threading.Thread(target=janitor, name="reelcraft-cleanup", daemon=True).start()
    secret = os.environ.get("REELCRAFT_MCP_SECRET", "")
    print(f"Reelcraft MCP endpoint: {settings.public_base_url}/mcp{'/' + secret if secret else ''}")
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
