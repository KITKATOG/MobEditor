"""HTTP layer: phone upload page, upload endpoint, MCP endpoint."""

from __future__ import annotations

import json

from starlette.testclient import TestClient

from mobeditor.config import Settings
from mobeditor.server import build_app

MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


def _settings(tmp_path) -> Settings:
    s = Settings()
    s.data_dir = tmp_path / "data"
    s.whisper_model = ""
    s.public_base_url = "http://testserver"
    return s


def _rpc(client: TestClient, method: str, params: dict, rid: int, session: str | None = None):
    headers = dict(MCP_HEADERS)
    if session:
        headers["mcp-session-id"] = session
    r = client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
    assert r.status_code == 200, r.text
    body = r.text
    if r.headers.get("content-type", "").startswith("text/event-stream"):
        body = next(line[5:].strip() for line in body.splitlines() if line.startswith("data:"))
    return r, json.loads(body)


def test_upload_flow(tmp_path, media_dir):
    app, editor = build_app(_settings(tmp_path))
    with TestClient(app, base_url="http://testserver") as c:
        link = editor.create_upload_link("beach trip")
        token = link["upload_token"]

        page = c.get(f"/upload/{token}")
        assert page.status_code == 200 and "Choose files" in page.text and "beach trip" in page.text

        data = (media_dir / "broll.mp4").read_bytes()
        r = c.post(f"/upload/{token}", content=data, headers={"x-filename": "my%20clip.mp4"})
        assert r.status_code == 200, r.text
        assert r.json()["kind"] == "video"

        bad = c.post(f"/upload/{token}", content=b"hello", headers={"x-filename": "notes.txt"})
        assert bad.status_code == 400

        status = editor.check_upload(token)
        assert status["files_received"] == 1

        assert c.get("/upload/not-a-token").status_code == 410
        assert c.get("/download/rnd_missing").status_code == 404


def test_mcp_endpoint_lists_tools(tmp_path):
    app, _ = build_app(_settings(tmp_path))
    with TestClient(app, base_url="http://localhost:8000") as c:
        r, init = _rpc(c, "initialize", {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        }, 1)
        assert init["result"]["serverInfo"]["name"] == "mobeditor"
        session = r.headers.get("mcp-session-id")
        c.post("/mcp", headers={**MCP_HEADERS, **({"mcp-session-id": session} if session else {})},
               json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        _, tools = _rpc(c, "tools/list", {}, 2, session)
        names = {t["name"] for t in tools["result"]["tools"]}
        assert {"create_upload_link", "analyze_media", "auto_edit", "render_edit", "review_render"} <= names

        _, res = _rpc(c, "tools/call", {"name": "list_styles", "arguments": {}}, 3, session)
        text = res["result"]["content"][0]["text"]
        assert "reels_hype" in text


def test_review_tool_returns_image(tmp_path, media_dir):
    import asyncio

    from mobeditor.server import build_server

    mcp, editor = build_server(_settings(tmp_path))
    mid = editor.add_local_file(str(media_dir / "broll.mp4"))["media_id"]
    j = editor.analyze_media([mid], transcribe=False)["jobs"][0]
    assert editor.jobs.wait(j["job_id"], 300).status == "done"
    r = editor.render_edit(edl={"clips": [{"media_id": mid, "start": 0, "end": 2}], "captions": None,
                                "output": {"quality": "draft", "height": 640}})
    assert editor.jobs.wait(r["job_id"], 120).status == "done"
    result = asyncio.run(mcp.call_tool("review_render", {"render_id": r["render_id"]}))
    kinds = [c.type for c in result.content]
    assert "text" in kinds and "image" in kinds, kinds


def test_errors_reach_the_model(tmp_path):
    import asyncio

    from mobeditor.server import build_server

    mcp, _ = build_server(_settings(tmp_path))
    try:
        asyncio.run(mcp.call_tool("get_analysis", {"media_id": "med_nope"}))
    except Exception as exc:  # ToolError surfaces as an is_error result to the client
        assert "Unknown media_id" in str(exc), exc
    else:
        raise AssertionError("expected an error")


def test_purge_removes_old_files(tmp_path, media_dir):
    from mobeditor.service import Editor

    ed = Editor(_settings(tmp_path))
    mid = ed.add_local_file(str(media_dir / "music.wav"))["media_id"]
    folder = ed.store.media_folder(mid)
    ed.store.media[mid].created -= 10_000
    removed = ed.store.purge(3600)
    assert removed["media"] == 1 and not folder.exists() and mid not in ed.store.media
