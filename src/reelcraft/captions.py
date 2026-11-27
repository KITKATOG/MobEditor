"""Animated captions as ASS subtitles, burned in by FFmpeg's libass.

Word timestamps from the source transcript are remapped onto the edited
timeline, grouped into short chunks and styled per preset:

* bold_pop  – chunk on screen, the spoken word pops (bigger, highlight colour)
* karaoke   – colour sweeps across each word as it is spoken (\\kf)
* clean     – sentence-case chunks on a soft box, no animation
* minimal   – small plain text
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .edl import EDL, CaptionStyle, TextOverlay


@dataclass
class TimedWord:
    text: str
    start: float
    end: float
    clip_index: int


def ass_color(hex_rgb: str, alpha: int = 0) -> str:
    h = hex_rgb.lstrip("#")
    if len(h) != 6:
        h = "FFFFFF"
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def remap_words(edl: EDL, transcripts: dict[str, dict[str, Any]]) -> list[TimedWord]:
    """Place each kept word on the output timeline."""
    out: list[TimedWord] = []
    offsets = edl.clip_offsets()
    for i, clip in enumerate(edl.clips):
        offset = offsets[i]
        t = transcripts.get(clip.media_id)
        if t:
            for w in t["words"]:
                if w.get("filler"):
                    continue
                mid = (w["start"] + w["end"]) / 2
                if not (clip.start <= mid < clip.end):
                    continue
                s = offset + (max(w["start"], clip.start) - clip.start) / clip.speed
                e = offset + (min(w["end"], clip.end) - clip.start) / clip.speed
                out.append(TimedWord(w["w"], round(s, 3), round(max(e, s + 0.08), 3), i))
    return out


def chunk_words(words: list[TimedWord], max_words: int) -> list[list[TimedWord]]:
    chunks: list[list[TimedWord]] = []
    cur: list[TimedWord] = []
    for w in words:
        if cur and (
            len(cur) >= max_words
            or w.start - cur[-1].end > 0.6
            or w.clip_index != cur[-1].clip_index and w.start - cur[-1].end > 0.15
            or cur[-1].text[-1:] in ".!?"
        ):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def _header(w: int, h: int, cap: CaptionStyle | None, overlays: list[TextOverlay]) -> str:
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
    ]
    if cap:
        size = round(h * cap.size_pct / 100)
        align = {"bottom": 2, "center": 5, "top": 8}[cap.position]
        margin_v = {"bottom": round(h * 0.2), "center": 0, "top": round(h * 0.14)}[cap.position]
        outline = max(2, round(size * 0.09))
        if cap.preset == "karaoke":
            primary, secondary = ass_color(cap.highlight), ass_color(cap.color)
        else:
            primary, secondary = ass_color(cap.color), ass_color(cap.highlight)
        border_style, back = 1, ass_color("#000000", 0x60)
        if cap.preset == "clean":
            border_style, back, outline = 3, ass_color("#000000", 0x50), max(4, round(size * 0.25))
        if cap.preset == "minimal":
            outline = max(1, round(size * 0.05))
        bold = 0 if cap.preset in ("clean", "minimal") else -1
        lines.append(
            f"Style: Cap,{cap.font},{size},{primary},{secondary},{ass_color(cap.outline) if border_style == 1 else back},"
            f"{back},{bold},0,0,0,100,100,0,0,{border_style},{outline},{1 if border_style == 1 else 0},"
            f"{align},{round(w * 0.08)},{round(w * 0.08)},{margin_v},1"
        )
    for i, ov in enumerate(overlays):
        size = round(h * ov.size_pct / 100)
        align = {"bottom": 2, "center": 5, "top": 8}[ov.position]
        margin_v = {"bottom": round(h * 0.12), "center": 0, "top": round(h * 0.1)}[ov.position]
        bold = -1 if ov.bold else 0
        if ov.box:
            border, outline, shadow, oc, bc = 3, max(6, round(size * 0.3)), 0, ass_color(ov.box_color), ass_color(ov.box_color)
        elif ov.outline:
            border, outline, shadow, oc, bc = 1, max(2, round(size * 0.08)), 2, "&H00000000", "&H80000000"
        else:
            border, outline, shadow, oc, bc = 1, 0, 0, "&H00000000", "&H00000000"
        lines.append(
            f"Style: Ov{i},{ov.font},{size},{ass_color(ov.color)},{ass_color(ov.color)},{oc},{bc},"
            f"{bold},0,0,0,100,100,0,0,{border},{outline},{shadow},"
            f"{align},{round(w * 0.07)},{round(w * 0.07)},{margin_v},1"
        )
    lines += ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    return "\n".join(lines)


def build_ass(edl: EDL, transcripts: dict[str, dict[str, Any]]) -> tuple[str, int]:
    """Return (ASS document, number of caption words placed)."""
    w, h = edl.output.size
    cap = edl.captions
    events: list[str] = []
    placed = 0

    if cap:
        words = remap_words(edl, transcripts)
        placed = len(words)
        chunks = chunk_words(words, cap.max_words)
        for ci, chunk in enumerate(chunks):
            start = chunk[0].start
            end = chunk[-1].end
            nxt = chunks[ci + 1][0].start if ci + 1 < len(chunks) else None
            if nxt is not None and nxt - end < 0.35:
                end = nxt  # no flicker between chunks
            else:
                end += 0.25
            texts = [_escape(x.text.upper() if cap.uppercase else x.text) for x in chunk]

            if cap.preset == "karaoke":
                parts = []
                for j, x in enumerate(chunk):
                    until = chunk[j + 1].start if j + 1 < len(chunk) else x.end
                    parts.append(f"{{\\kf{max(1, round((until - x.start) * 100))}}}{texts[j]}")
                lead = max(0, round((chunk[0].start - start) * 100))
                events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{{\\k{lead}}}" + " ".join(parts))
            elif cap.preset == "bold_pop":
                hl = ass_color(cap.highlight)
                for j, x in enumerate(chunk):
                    ws = start if j == 0 else x.start
                    we = chunk[j + 1].start if j + 1 < len(chunk) else end
                    styled = []
                    for k, t in enumerate(texts):
                        if k == j:
                            styled.append(f"{{\\c{hl}\\fscx88\\fscy88\\t(0,90,\\fscx112\\fscy112)\\t(90,160,\\fscx106\\fscy106)}}{t}{{\\r}}")
                        else:
                            styled.append(t)
                    events.append(f"Dialogue: 0,{ass_time(ws)},{ass_time(we)},Cap,,0,0,0,," + " ".join(styled))
            else:
                events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{{\\fad(80,60)}}" + " ".join(texts))

    for i, ov in enumerate(edl.overlays):
        tags = ""
        if ov.y_pct is not None:
            tags += f"\\an5\\pos({w // 2},{round(h * ov.y_pct / 100)})"
        if ov.animate:
            tags += "\\fad(120,150)\\fscx85\\fscy85\\t(0,180,\\fscx100\\fscy100)"
        events.append(
            f"Dialogue: 1,{ass_time(ov.start)},{ass_time(ov.end)},Ov{i},,0,0,0,,"
            + (f"{{{tags}}}" if tags else "") + _escape(ov.text)
        )

    return _header(w, h, cap, edl.overlays) + "\n" + "\n".join(events) + "\n", placed
