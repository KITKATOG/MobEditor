"""Phone-facing web pages: upload, preview, download."""

from __future__ import annotations

import html
import os
import tempfile
from pathlib import Path

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

from .service import Editor

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Upload clips</title>
<style>
 :root{{color-scheme:light dark;--a:#6d5dfc}}
 body{{font-family:system-ui,-apple-system,sans-serif;max-width:520px;margin:0 auto;padding:24px 18px}}
 h1{{font-size:1.4rem;margin:0 0 6px}} p{{opacity:.8;margin:0 0 18px}}
 label.pick{{display:block;text-align:center;padding:28px 16px;border:2px dashed var(--a);border-radius:16px;font-size:1.1rem;font-weight:600;cursor:pointer}}
 input{{display:none}} ul{{list-style:none;padding:0}}
 li{{padding:10px 0;border-bottom:1px solid #8883;font-size:.95rem}}
 .bar{{height:6px;background:#8883;border-radius:3px;margin-top:6px;overflow:hidden}}
 .bar i{{display:block;height:100%;width:0;background:var(--a);transition:width .2s}}
 .ok{{color:#22a559}} .err{{color:#e5484d}}
 #done{{display:none;margin-top:18px;padding:14px;border-radius:12px;background:#22a55922;font-weight:600}}
</style></head><body>
<h1>Send your clips {label}</h1>
<p>Choose videos (and a music file if you like). Keep this page open until every file shows a green tick.</p>
<label class="pick">Choose files<input id="f" type="file" multiple accept="video/*,audio/*"></label>
<ul id="list"></ul>
<div id="done">All uploaded. Go back to the chat and say "done".</div>
<script>
const token={token!r};
const list=document.getElementById('list');
let pending=0;
document.getElementById('f').onchange=e=>{{for(const file of e.target.files)send(file)}};
function send(file){{
  pending++;
  const li=document.createElement('li');
  li.innerHTML='<span></span><div class="bar"><i></i></div>';
  li.firstChild.textContent=file.name+' ('+(file.size/1048576).toFixed(1)+' MB)';
  list.appendChild(li);
  const xhr=new XMLHttpRequest();
  xhr.open('POST','/upload/'+token);
  xhr.setRequestHeader('X-Filename',encodeURIComponent(file.name));
  xhr.upload.onprogress=ev=>{{if(ev.lengthComputable)li.querySelector('i').style.width=(100*ev.loaded/ev.total)+'%'}};
  xhr.onload=()=>{{
    pending--;
    if(xhr.status===200){{li.firstChild.textContent+=' ✓';li.className='ok';li.querySelector('i').style.width='100%'}}
    else{{let m='upload failed';try{{m=JSON.parse(xhr.responseText).error}}catch(_){{}}li.firstChild.textContent+=' ✗ '+m;li.className='err'}}
    if(!pending&&list.querySelector('.ok'))document.getElementById('done').style.display='block';
  }};
  xhr.onerror=()=>{{pending--;li.className='err';li.firstChild.textContent+=' ✗ network error'}};
  xhr.send(file);
}}
</script></body></html>"""

_PREVIEW = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Your edit</title>
<style>body{{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif;text-align:center}}
video{{max-width:100%;max-height:80vh;margin-top:12px;border-radius:10px}}
a{{display:inline-block;margin:16px;padding:14px 26px;background:#6d5dfc;color:#fff;border-radius:12px;text-decoration:none;font-weight:600}}</style>
</head><body><video src="/download/{rid}?inline=1" controls playsinline autoplay muted loop></video><br>
<a href="/download/{rid}">Download video</a></body></html>"""


def register_routes(mcp, editor: Editor) -> None:
    s = editor.s

    @mcp.custom_route("/upload/{token}", methods=["GET"], include_in_schema=False)
    async def upload_page(request: Request) -> Response:
        token = request.path_params["token"]
        link = editor.store.get_link(token)
        if link is None:
            return HTMLResponse("<h2>This upload link has expired.</h2><p>Ask Claude for a new one.</p>", status_code=410)
        label = f"— {html.escape(link.label)}" if link.label else ""
        return HTMLResponse(_PAGE.format(token=token, label=label))

    @mcp.custom_route("/upload/{token}", methods=["POST"], include_in_schema=False)
    async def upload_file(request: Request) -> Response:
        token = request.path_params["token"]
        if editor.store.get_link(token) is None:
            return JSONResponse({"error": "link expired"}, status_code=410)
        from urllib.parse import unquote

        filename = unquote(request.headers.get("x-filename", "upload.mp4"))
        limit = s.max_upload_mb * 1024 * 1024
        fd, tmp = tempfile.mkstemp(dir=s.data_dir, suffix=Path(filename).suffix)
        size = 0
        try:
            with os.fdopen(fd, "wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        return JSONResponse({"error": f"file is over {s.max_upload_mb} MB"}, status_code=413)
                    f.write(chunk)
            if size == 0:
                return JSONResponse({"error": "empty file"}, status_code=400)
            summary = await run_in_threadpool(editor.receive_upload, token, filename, Path(tmp))
            return JSONResponse(summary)
        except (ValueError, PermissionError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def _render_file(rid: str, name: str) -> Path | None:
        rec = editor.store.renders.get(rid)
        if rec is None or rec.status != "done":
            return None
        p = editor.store.render_folder(rid) / name
        return p if p.exists() else None

    @mcp.custom_route("/download/{rid}", methods=["GET"], include_in_schema=False)
    async def download(request: Request) -> Response:
        rid = request.path_params["rid"]
        p = _render_file(rid, "final.mp4")
        if p is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        inline = request.query_params.get("inline") == "1"
        return FileResponse(p, media_type="video/mp4", filename=None if inline else f"edit-{rid}.mp4")

    @mcp.custom_route("/thumb/{rid}", methods=["GET"], include_in_schema=False)
    async def thumb(request: Request) -> Response:
        p = _render_file(request.path_params["rid"], "thumb.jpg")
        return FileResponse(p, media_type="image/jpeg") if p else JSONResponse({"error": "not found"}, status_code=404)

    @mcp.custom_route("/preview/{rid}", methods=["GET"], include_in_schema=False)
    async def preview(request: Request) -> Response:
        rid = request.path_params["rid"]
        if _render_file(rid, "final.mp4") is None:
            return HTMLResponse("<h2>Not ready yet.</h2>", status_code=404)
        return HTMLResponse(_PREVIEW.format(rid=html.escape(rid)))

    @mcp.custom_route("/health", methods=["GET"], include_in_schema=False)
    async def health(_: Request) -> Response:
        return JSONResponse({"ok": True})
