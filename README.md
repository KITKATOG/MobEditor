<p align="center">
  <img src="docs/banner.svg" alt="MobEditor: edit videos from a chat on your phone" width="100%">
</p>

<p align="center">
  <a href="https://github.com/KITKATOG/MobEditor/actions/workflows/ci.yml"><img src="https://github.com/KITKATOG/MobEditor/actions/workflows/ci.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/MCP-server-6d5dfc" alt="MCP server">
  <img src="https://img.shields.io/badge/FFmpeg-powered-007808?logo=ffmpeg&logoColor=white" alt="FFmpeg">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT licence"></a>
</p>

<p align="center">
  <b>Upload your clips, say what you want, get a finished video, all from a chat on your phone.</b><br>
  MobEditor is an <a href="https://modelcontextprotocol.io">MCP</a> server that gives Claude or ChatGPT a full video-editing toolkit:
  it analyzes footage, cuts it to the beat, grades and captions it, checks its own work, and can
  <b>copy the editing style of any video you show it</b>.
</p>

---

## ✨ Highlights

<table>
<tr>
<td width="58%" valign="top">

### 🎯 Edit like a reference
Show it any edited video and say *"make mine like this"*. MobEditor learns the **style**, not the
content:

- shot rhythm and hook length, and how cuts land on the beat
- transitions and how long they last
- colour per section, e.g. a colour intro that turns **black & white**
- vignette, fade-out and on-screen text (wording, colour, size, position, timing)

Then it rebuilds that style with your clips and your music, and saves it as a reusable **brand style**.

### 🎬 Edits like a pro
- Opens on the strongest shot as the hook
- Cuts on the beat, removes dead air and "um"s without clipping words
- Montages spread across all your clips, with punch-in zooms
- Face-aware 9:16 reframing, 8 colour grades, real crossfades, slides and wipes
- Animated captions (bold pop, karaoke, clean), voice clean-up, music ducked under speech, −14 LUFS loudness

### 👀 Checks its own work
After every render, Claude looks at a contact sheet and runs automatic checks (pacing, black frames,
dead air, loudness, variety, and how closely it matches the reference), then fixes problems
**before you see anything**.

</td>
<td width="42%" align="center" valign="top">
<img src="docs/chat-mockup.svg" alt="Chatting with Claude to edit clips with MobEditor" width="300">
</td>
</tr>
</table>

## 🎞️ Demo

Seven free stock clips from Pexels, edited automatically in the style learned from a reference reel:

![Demo strip: colour intro, then black and white with vignette and crossfades](docs/demo_strip.jpg)

<table>
<tr>
<td align="center"><img src="docs/before_after.jpg" alt="Raw stock clips (top) and frames from the finished edit (bottom)" width="100%"><br><sub><b>Top:</b> raw stock clips as downloaded. <b>Bottom:</b> frames from the finished edit, matched to the reference's look: a colour intro with its text, then black and white with a vignette.</sub></td>
</tr>
</table>

How close it got to the reference, measured by its own review step:

| | Reference | MobEditor |
|---|---|---|
| Shots / average length | 30 / 0.71 s | 30 / 0.70 s |
| Colour → B&W switch | 3.5 s | ~4 s, on a cut |
| Colour distance per section (lower is closer) | | 4.2 (colour), 1.9 (B&W) |
| Vignette (edge brightness) | 52 % | 58 % |
| Text position | 45.0–45.9 % height | 45.0–45.9 % height |

## 📱 How you use it

1. Ask in the Claude (or ChatGPT) app: *"Make a 20-second reel from my trip, like this one."*
2. Claude replies with an **upload link**. Tap it, pick your clips, come back.
3. MobEditor analyzes, plans, renders, reviews and fixes, then Claude sends a **preview** and a **download** link.
4. Ask for changes in plain words: *"slower at the end"*, *"drop the blurry one"*, *"bigger text"*.
5. Save the video, post it, or polish it further in CapCut or VN.

## ⚙️ How it works

```mermaid
flowchart LR
    A[📤 Upload page] --> B[🔍 Analyze<br/>shots, dissolves, beats,<br/>faces, quality, transcript]
    R[🎯 Reference video] --> S[🧬 Style profile<br/>rhythm, transitions,<br/>colour sections, text]
    B --> P[🧠 Plan<br/>edit decision list]
    S --> P
    P --> X[🎬 Render<br/>FFmpeg: cuts, LUTs,<br/>xfade, captions, mix]
    X --> V[👀 Review<br/>contact sheet + checks]
    V -- fix --> P
    V --> D[✅ Preview + download]
```

Every edit is an **EDL** (edit decision list), plain JSON describing clips, in/out points, speed,
zoom, reframe focus, transitions, colour sections, captions, text, music, fades and output format.
Claude reads and rewrites it directly ([`edl.py`](src/mobeditor/edl.py)).

<details>
<summary><b>🧰 MCP tools (18)</b></summary>

| Tool | Purpose |
|---|---|
| `create_upload_link`, `check_upload`, `import_from_url`, `list_media` | Get footage in |
| `analyze_media`, `get_job`, `get_analysis`, `get_words` | Understand it |
| `create_reference_style`, `get_reference_style`, `set_style_captions`, `set_style_text`, `list_reference_styles` | Learn and reuse a reference video's style |
| `list_styles`, `auto_edit`, `get_edl` | Plan the edit |
| `render_edit`, `review_render`, `get_result` | Render, self-check, deliver |

</details>

<details>
<summary><b>📂 Project layout</b></summary>

```
src/mobeditor/
├── server.py        MCP tools + HTTP app
├── web.py           phone upload / preview / download pages
├── service.py       everything the tools do, as plain Python
├── analysis/        silences, shots & dissolves, beats, quality, faces, colour, transcript
├── reference.py     learn a style from a reference video
├── planner.py       turn analysis + style into an edit (EDL)
├── edl.py           the edit format
├── render.py        EDL → MP4 with FFmpeg
├── captions.py      animated captions and text overlays (ASS / libass)
├── review.py        contact sheet, quality and style-match checks
└── styles.py        built-in style recipes
```

</details>

## 🚀 Run it locally

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and FFmpeg 5.1+ (with libass).

```bash
git clone https://github.com/KITKATOG/MobEditor && cd MobEditor
uv sync --extra transcribe --extra faces --extra analysis
uv run mobeditor            # MCP endpoint: http://localhost:8000/mcp
```

| Extra | Adds | Licence |
|---|---|---|
| `transcribe` | faster-whisper: captions, text-based cuts, filler removal | MIT |
| `faces` | OpenCV face detection for reframing | Apache-2.0 |
| `analysis` | librosa beat tracking | ISC |

## ☁️ Put it online (so your phone can use it)

Claude and ChatGPT reach MCP servers over the internet, so the server needs a public HTTPS URL.

<details open>
<summary><b>Free: run it on your own PC with a permanent link (Tailscale Funnel)</b></summary>

[Tailscale Funnel](https://tailscale.com/kb/1223/funnel) gives your computer a fixed public HTTPS
address, free. MobEditor is reachable while the PC (or an old laptop you leave on) is running.

1. Install Tailscale, sign in, and enable Funnel when it asks.
2. Start MobEditor with a secret and your Funnel address:

   ```bash
   MOBEDITOR_MCP_SECRET=<long-random-text>    MOBEDITOR_PUBLIC_BASE_URL=https://<your-pc>.<your-tailnet>.ts.net    uv run mobeditor
   ```
3. Publish it: `tailscale funnel 8000`
4. Your MCP URL is `https://<your-pc>.<your-tailnet>.ts.net/mcp/<secret>`.
</details>

<details>
<summary><b>Free, always on: Oracle Cloud "Always Free" server</b></summary>

Oracle's Always Free tier includes an ARM server (2 CPUs and 12 GB RAM as of 2026) that runs the
Docker image below. Sign-up asks for a card for verification, and free servers are often "out of
capacity" in busy regions, so you may need a few tries. Check Oracle's current limits.
</details>

<details>
<summary><b>Paid: Hugging Face Spaces (PRO)</b></summary>

Docker Spaces now need a Hugging Face PRO plan. With PRO, create a **Docker → Blank** Space, add
the secret `MOBEDITOR_MCP_SECRET`, then add `HF_TOKEN` (secret) and `HF_SPACE` (variable,
e.g. `your-name/mobeditor`) to this repo's Actions settings. The
[deploy workflow](.github/workflows/deploy-huggingface.yml) then pushes every update to the Space.
</details>

<details>
<summary><b>Render, Railway, Fly.io or any Docker host</b></summary>

- **Render:** *New → Blueprint* → pick this repo. [`render.yaml`](render.yaml) adds a disk and a random secret.
- **Docker anywhere:**

```bash
docker build -t mobeditor .
docker run -p 8000:8000 -v mobeditor-data:/data \
  -e MOBEDITOR_PUBLIC_BASE_URL=https://your.domain \
  -e MOBEDITOR_MCP_SECRET=$(openssl rand -hex 16) mobeditor
```
</details>

**Connect it:** in Claude, open *Settings → Connectors → Add custom connector* (on web or desktop) and
paste your MCP URL. It then works in the Claude mobile app. In ChatGPT, add it as a custom MCP
connector (developer mode).

<details>
<summary><b>All settings</b></summary>

| Variable | Default | Meaning |
|---|---|---|
| `MOBEDITOR_PUBLIC_BASE_URL` | auto on Render / Railway / HF Spaces / Fly, else `http://localhost:8000` | Base for upload and download links |
| `MOBEDITOR_MCP_SECRET` | (empty) | If set, the endpoint is `/mcp/<secret>` |
| `MOBEDITOR_DATA_DIR` | `./data` | Uploads, renders, saved styles |
| `MOBEDITOR_WHISPER_MODEL` | `small` | `tiny`…`large-v3`; empty disables transcription |
| `MOBEDITOR_RETENTION_HOURS` | `48` | Delete uploads and renders after this long (saved styles stay) |
| `MOBEDITOR_MAX_UPLOAD_MB` | `2048` | Per-file upload limit |
| `MOBEDITOR_HOST` / `MOBEDITOR_PORT` (or `PORT`) | `127.0.0.1` / `8000` | Bind address |
| `MOBEDITOR_YUNET_MODEL` | (empty) | Path to OpenCV's YuNet `.onnx` for better face detection |
| `MOBEDITOR_ALLOW_LOCAL_FILES` | (off) | `1` adds an `add_local_file` tool for local testing |

</details>

> [!IMPORTANT]
> There are no user accounts yet. Anyone with your MCP URL can use your server, and render links are
> unguessable but public. Always set `MOBEDITOR_MCP_SECRET` on a public server.

## 🧪 Tests

```bash
uv run pytest
```

17 end-to-end tests generate their own footage with FFmpeg: talking-style audio, b-roll with hard
cuts, a 120 BPM click track, and reference videos with known pacing, flashes, colour→B&W sections,
vignette and fades. They run the whole pipeline and check the output against those known values.

## 🧭 Roadmap

- [ ] OAuth login and S3/R2 storage for multi-user hosting
- [ ] Export editable projects for **CapCut**, Premiere and DaVinci (OpenTimelineIO)
- [ ] Learned shot detection (TransNetV2) and OCR to read reference text automatically
- [ ] Premium animated caption templates, panning reframes
- [ ] Long video → many shorts

## 📚 Built on

FFmpeg · libass · faster-whisper · librosa · OpenCV · the MCP Python SDK. Every dependency was
picked for a licence that allows commercial use; see the [open-source survey](docs/open-source-survey.md)
for what was compared and why some popular models (non-commercial or AGPL) were left out.

## 📄 Licence

[MIT](LICENSE) © ANAS B A
