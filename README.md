# Reelcraft

**An MCP server that edits videos for you from a chat on your phone.** Upload clips, say what you
want ("a 20-second reel, upbeat, captions" or *"edit it like this video"*), and Claude or ChatGPT
uses Reelcraft to analyze the footage, cut it, grade it, caption it, check its own work and give
you a finished video to download.

![Demo: stock clips edited in the style of a reference reel](docs/demo_strip.jpg)
<sub>Seven free Pexels clips, edited automatically in the style learned from a reference reel. It
copies the colour intro that turns black-and-white, the vignette, the ~0.7 s shots joined by quick
crossfades, the small centred text and the fade-out.</sub>

---

## What it does

| | |
|---|---|
| **Edit like a reference** | Give it any edited video. It learns the shot rhythm, cut-on-beat timing, transitions and their length, colour look per section (e.g. colour intro → black-and-white), vignette, fades and on-screen text style, then applies all of it to new footage. Only the style is copied, never the footage or music. Styles are saved for reuse as a "brand style". |
| **Understands footage** | Silences, shot changes (including soft dissolves on shaky phone video), per-moment quality (exposure, sharpness, shake), faces, music beats and tempo, word-level transcript (Whisper). |
| **Edits like a pro** | 5 style recipes (`reels_hype`, `vlog_clean`, `tutorial`, `cinematic`, `podcast_clip`). Puts the strongest shot first as a hook, cuts on the beat, removes dead air and "um"s without clipping words, spreads montages across all clips, and adds punch-in zooms. |
| **Looks good** | Face-aware 9:16 reframing, 8 colour grades plus reference colour matching (3D LUTs in CIE Lab, per clip and per section), real crossfades/slides/wipes, animated captions (bold pop, karaoke, clean), exact text overlays, voice clean-up, music ducked under speech, loudness normalised to −14 LUFS. |
| **Checks its work** | After every render: a contact-sheet image Claude looks at, plus automatic checks for pacing, black frames, dead air, loudness, montage variety and (for reference edits) how closely it matches the reference's pacing, colour sections and vignette. Claude fixes what it finds and re-renders before showing you. |
| **Phone-first** | Upload page with per-file progress, preview page that plays on a phone, download link. Works in the Claude and ChatGPT apps through a remote MCP connector. |

## How a user uses it

1. In the Claude app: *"Make a reel from my trip, like this one"*, attaching a reference.
2. Claude sends an upload link. Tap it, pick your clips, come back.
3. Claude analyzes, drafts, renders, reviews and fixes, then replies with a **preview** and a **download** link.
4. *"Slower at the end"* or *"drop the blurry clip"*: it revises and re-renders.

## How it works

```
upload ─► analyze ─────────► plan (EDL) ─────────► render (FFmpeg) ─► review ─► deliver
          silences            style recipe or        cuts, speed,          contact     preview +
          shots/dissolves     reference profile:     reframe, LUTs,        sheet +     download
          quality, faces      rhythm, beats,         vignette, xfade,      QC +
          beats, transcript   sections, text         captions, mix,        style-match
          colour timeline                            loudness
```

Every edit is an **EDL** (edit decision list): plain JSON describing clips, in/out points, speed,
zoom, reframe focus, transitions, colour sections, captions, text, music, fades and output format.
Claude reads and rewrites it directly. See [`src/reelcraft/edl.py`](src/reelcraft/edl.py).

## MCP tools

| Tool | Purpose |
|---|---|
| `create_upload_link`, `check_upload`, `import_from_url`, `list_media` | Get footage in |
| `analyze_media`, `get_job`, `get_analysis`, `get_words` | Understand it |
| `create_reference_style`, `get_reference_style`, `set_style_captions`, `set_style_text`, `list_reference_styles` | Learn and reuse a reference video's style |
| `list_styles`, `auto_edit`, `get_edl` | Plan the edit |
| `render_edit`, `review_render`, `get_result` | Render, self-check, deliver |

## Run locally

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and FFmpeg 5.1+ (with libass) on the PATH.

```bash
uv sync --extra transcribe --extra faces --extra analysis
uv run reelcraft            # MCP endpoint: http://localhost:8000/mcp
```

| Extra | Adds | Licence |
|---|---|---|
| `transcribe` | faster-whisper: captions, text-based cuts, filler removal | MIT |
| `faces` | OpenCV face detection for reframing | Apache-2.0 |
| `analysis` | librosa beat tracking | ISC |

Everything works without the extras, just with fewer features.

## Deploy so phones can use it

Claude and ChatGPT connect to MCP servers from the cloud, so the server needs a public HTTPS URL.

**Render (one click):** fork this repo, then *New → Blueprint* and pick it. [`render.yaml`](render.yaml)
creates the service with a 20 GB disk and a random `REELCRAFT_MCP_SECRET`. Your MCP URL is
`https://<your-service>.onrender.com/mcp/<secret>`.

**Any Docker host (Railway, Fly.io, a VPS):**

```bash
docker build -t reelcraft .
docker run -p 8000:8000 -v reelcraft-data:/data \
  -e REELCRAFT_PUBLIC_BASE_URL=https://your.domain \
  -e REELCRAFT_MCP_SECRET=$(openssl rand -hex 16) reelcraft
```

**Connect it:** in Claude, go to *Settings → Connectors → Add custom connector* (on web or desktop)
and paste the MCP URL. It is then available in the Claude mobile app. In ChatGPT, add it as a
custom MCP connector (developer mode).

Plan for at least 2 GB RAM. Whisper and FFmpeg are CPU-heavy: a 21-second, 30-shot reel takes
about 1 to 2 minutes to render on a desktop PC, and longer on small cloud instances.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `REELCRAFT_PUBLIC_BASE_URL` | auto on Render/Railway/Fly, else `http://localhost:8000` | URL used in upload/download links |
| `REELCRAFT_MCP_SECRET` | (empty) | If set, the endpoint is `/mcp/<secret>` |
| `REELCRAFT_DATA_DIR` | `./data` | Uploads, renders, saved styles |
| `REELCRAFT_WHISPER_MODEL` | `small` | `tiny`…`large-v3`; empty disables transcription |
| `REELCRAFT_RETENTION_HOURS` | `48` | Delete uploads and renders after this long (saved styles stay) |
| `REELCRAFT_MAX_UPLOAD_MB` | `2048` | Per-file upload limit |
| `REELCRAFT_HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address |
| `REELCRAFT_YUNET_MODEL` | (empty) | Path to OpenCV's YuNet `.onnx` for better face detection |
| `REELCRAFT_ALLOW_LOCAL_FILES` | (off) | `1` adds an `add_local_file` tool for local testing |

> **Security:** there are no user accounts yet. Anyone with the MCP URL can use the server, and
> render links are unguessable but public. Always set `REELCRAFT_MCP_SECRET` on a public server.
> OAuth is on the roadmap.

## Tests

```bash
uv run pytest
```

17 end-to-end tests generate their own footage with FFmpeg: talking-style audio, b-roll with hard
cuts, a 120 BPM click track, and reference videos with known pacing, flashes, colour→B&W sections,
vignette and fades. They run the whole pipeline and check the results against those known values.

## Design notes

- Built on open-source parts chosen for licences that allow commercial use; see the
  [open-source survey](docs/open-source-survey.md). Non-commercial and AGPL models (e.g. Ultralytics,
  CodeFormer, DOVER, CrisperWhisper weights) were left out on purpose.
- Shot detection combines FFmpeg's scene score with a before/after structure check, so it catches
  quick dissolves on handheld footage and ignores camera shake.
- The colour match runs after the vignette and is measured with it applied, so edges aren't darkened twice.
- Reference songs aren't reused automatically; you choose the music.

## Roadmap

- OAuth login and S3/R2 storage for multi-user hosting
- Learned shot detection (TransNetV2) and OCR for reading reference text automatically
- Premium animated caption templates, panning (moving) reframes
- Export to OpenTimelineIO / Premiere / CapCut projects
- Long video → multiple shorts

## Licence

[MIT](LICENSE)
