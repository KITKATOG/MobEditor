"""EDL -> finished MP4, with FFmpeg.

Pipeline: per-clip trim/speed/reframe/zoom/grade/transition -> concat ->
burn ASS captions -> mix music with ducking -> two-pass loudness normalisation.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from . import analysis
from .captions import build_ass
from .edl import DIP_TRANSITIONS, EDL, XFADE_TRANSITIONS, Clip
from .ffmpeg import ProbeInfo, run
from .storage import Store

Progress = Callable[[float, str], None]

GRADES: dict[str, str] = {
    "none": "",
    "natural": "eq=contrast=1.03:saturation=1.06",
    "warm": "colorbalance=rs=0.05:bs=-0.05:rm=0.04:bm=-0.03:rh=0.02,eq=contrast=1.04:saturation=1.1",
    "cool": "colorbalance=rs=-0.04:bs=0.06:rm=-0.02:bm=0.04,eq=contrast=1.04:saturation=1.02",
    "punchy": "eq=contrast=1.12:saturation=1.28:brightness=0.01,unsharp=5:5:0.5:5:5:0",
    "cinematic": "colorbalance=rs=-0.06:gs=-0.01:bs=0.07:rh=0.07:gh=0.02:bh=-0.06,eq=contrast=1.08:saturation=0.95,vignette=PI/5",
    "bw": "hue=s=0,eq=contrast=1.18:brightness=0.01",
    "vintage": "curves=preset=vintage,eq=saturation=0.85,noise=alls=7:allf=t",
}

# Speech clean-up chain, all built into FFmpeg: rumble cut, FFT noise reduction, mud cut + presence,
# de-essing, gentle compression (no makeup gain, so hiss isn't raised) and a soft gate that pulls the
# noise floor down ~14 dB between words. Tuned against hiss tests: SNR 25 -> 36 dB, words kept intact.
VOICE_CHAIN = (
    "highpass=f=85,afftdn=nr=20:nf=-40,"
    "equalizer=f=250:t=q:w=1.2:g=-2,equalizer=f=3200:t=q:w=1.0:g=1.5,"
    "deesser=i=0.3,acompressor=threshold=0.2:ratio=2:attack=8:release=200:makeup=1,"
    "agate=threshold=0.02:ratio=3:range=0.2:attack=5:release=300"
)

X264 = {
    "draft": ["-preset", "veryfast", "-crf", "27"],
    "standard": ["-preset", "medium", "-crf", "20"],
    "high": ["-preset", "slow", "-crf", "17"],
}


def _even(x: float) -> int:
    return max(2, int(math.ceil(x / 2)) * 2)


def _reframe(clip: Clip, src: ProbeInfo, W: int, H: int, fit: str, tag: str = "") -> str:
    """Scale + crop to the output frame, honouring zoom and focus point."""
    sw, sh = src.display_size or (W, H)
    if fit == "blur_pad" and abs(sw / sh - W / H) > 0.05:
        cover = max(W / sw, H / sh)
        contain = min(W / sw, H / sh) * clip.zoom
        bw, bh = _even(sw * cover), _even(sh * cover)
        fw, fh = _even(sw * contain), _even(sh * contain)
        ox = _centre_on(clip.focus_x, fw, W) if fw > W else (W - fw) // 2
        oy = _centre_on(clip.focus_y, fh, H) if fh > H else (H - fh) // 2
        return (
            f"split=2[bg{tag}][fg{tag}];"
            f"[bg{tag}]scale={bw}:{bh},crop={W}:{H},boxblur=24:4,eq=brightness=-0.06[bgb{tag}];"
            f"[fg{tag}]scale={fw}:{fh}[fgs{tag}];"
            f"[bgb{tag}][fgs{tag}]overlay=x={-ox if fw > W else ox}:y={-oy if fh > H else oy}"
        )
    f = max(W / sw, H / sh) * clip.zoom
    tw, th = _even(sw * f), _even(sh * f)
    x = _centre_on(clip.focus_x, tw, W)
    y = _centre_on(clip.focus_y, th, H)
    return f"scale={tw}:{th}:flags=lanczos,crop={W}:{H}:{x}:{y}"


def _centre_on(focus: float, scaled: int, frame: int) -> int:
    """Crop offset that puts the point at ``focus`` (0..1 of the scaled image) in the frame centre,
    without running past the edges."""
    return int(round(min(max(focus * scaled - frame / 2, 0), scaled - frame)))


def _atempo(speed: float) -> str:
    parts, s = [], speed
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    parts.append(f"atempo={s:.4f}")
    return ",".join(parts)


def _look_luts(edl: EDL, store: Store, workdir: Path) -> dict[tuple[str, str | None], tuple[str, bool]]:
    """LUTs moving each source file's colours to the reference look - one per (source, reference
    section), so a colour intro and a black-and-white middle are both matched, and clips shot on
    different phones end up matching each other. Value: (cube file, make monochrome)."""
    from . import reference
    from .analysis import color

    prof = reference.load(store, edl.look.style_id)  # type: ignore[union-attr]
    sections = {x["key"]: x for x in prof.get("sections") or []}
    out: dict[tuple[str, str | None], tuple[str, bool]] = {}
    vig_cache: dict[str, dict[str, Any]] = {}
    for c in edl.clips:
        key = (c.media_id, c.look_section)
        if key in out:
            continue
        vig = edl.look.vignette  # type: ignore[union-attr]
        if vig:
            # the vignette is applied before the LUT, so measure the source with it (no double darkening)
            src = vig_cache.get(c.media_id) or color.color_stats(
                store.s.ffmpeg, Path(store.get_media(c.media_id).path), pre=f"vignette=angle={vig:.3f}")
            vig_cache[c.media_id] = src
        else:
            try:
                src = analysis.load(store, c.media_id).get("color")
            except ValueError:
                src = None
            if not src:
                src = color.color_stats(store.s.ffmpeg, Path(store.get_media(c.media_id).path))
        sec = sections.get(c.look_section or "")
        ref = sec["color"] if sec else prof["color"]
        mono = bool(sec and sec["mode"] == "bw")
        name = f"look{len(out)}.cube"
        color.write_cube(workdir / name, src, ref, strength=1.0 if mono else edl.look.strength)  # type: ignore[union-attr]
        out[key] = (name, mono)  # relative: ffmpeg runs inside workdir
    return out


def build_graph(edl: EDL, store: Store, workdir: Path, captions_file: str | None) -> tuple[list[str], str, float]:
    """Return (ffmpeg input args, filter graph, total duration)."""
    W, H = edl.output.size
    fps = edl.output.fps
    td = edl.transition_duration
    inputs: list[str] = []
    chains: list[str] = []
    grade = GRADES.get(edl.grade, "")
    luts = _look_luts(edl, store, workdir) if edl.look else {}

    for i, clip in enumerate(edl.clips):
        rec = store.get_media(clip.media_id)
        info = rec.info
        if clip.end > info.duration + 0.05:
            raise ValueError(f"Clip {i} ends at {clip.end}s but {clip.media_id} is only {info.duration:.2f}s long.")
        src_len = clip.end - clip.start
        out_len = clip.out_duration
        inputs += ["-ss", f"{clip.start:.3f}", "-t", f"{src_len:.3f}", "-i", rec.path]

        v = [f"[{i}:v]setpts=(PTS-STARTPTS)/{clip.speed:.4f}", f"fps={fps}"]
        v.append(_reframe(clip, info, W, H, edl.output.fit, str(i)))
        if edl.look and edl.look.vignette:
            v.append(f"vignette=angle={edl.look.vignette:.3f}")
        lut = luts.get((clip.media_id, clip.look_section))
        if lut:
            v.append(f"lut3d={lut[0]}:interp=tetrahedral")
            if lut[1]:
                v.append("hue=s=0")  # the reference is black-and-white here
        if grade:
            v.append(grade)
        # dip transitions keep the timeline length; overlapping ones are joined below with xfade
        nxt = edl.clips[i + 1].transition_in if i + 1 < len(edl.clips) else "cut"
        tin = clip.transition_in if i > 0 else "cut"
        half = min(td / 2, out_len / 3)

        def dip_len(kind: str) -> float:
            return min(0.08, half) if kind == "flash" else half * (2 if kind == "dip_black" else 1)

        if tin in DIP_TRANSITIONS:
            v.append(f"fade=t=in:st=0:d={dip_len(tin):.3f}:color={DIP_TRANSITIONS[tin]}")
        if nxt in DIP_TRANSITIONS:
            d = dip_len(nxt)
            v.append(f"fade=t=out:st={max(0.0, out_len - d):.3f}:d={d:.3f}:color={DIP_TRANSITIONS[nxt]}")
        v += ["setsar=1", "format=yuv420p", f"trim=duration={out_len:.3f}", "settb=AVTB"]
        chains.append(",".join(v) + f"[v{i}]")

        if info.has_audio:
            a = [f"[{i}:a]asetpts=PTS-STARTPTS", "aresample=48000", "aformat=channel_layouts=stereo"]
            if abs(clip.speed - 1) > 1e-3:
                a.append(_atempo(clip.speed))
            if clip.enhance_voice:
                a.append(VOICE_CHAIN)
            a.append(f"volume={clip.volume:.3f}")
            # short fades at every edge avoid clicks on hard cuts
            a.append("afade=t=in:d=0.015")
            a.append(f"afade=t=out:st={max(0.0, out_len - 0.02):.3f}:d=0.02")
            a.append(f"apad,atrim=duration={out_len:.3f}")
            chains.append(",".join(a) + f"[a{i}]")
        else:
            chains.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={out_len:.3f}[a{i}]")

    n = len(edl.clips)
    total = edl.duration
    # join clips one by one: concat for cuts/dips, xfade + acrossfade for overlapping transitions
    vcur, acur, length = "v0", "a0", edl.clips[0].out_duration
    for i in range(1, n):
        ov = edl.overlap_before(i)
        vn, an = f"vj{i}", f"aj{i}"
        if ov > 0:
            kind = XFADE_TRANSITIONS[edl.clips[i].transition_in]
            chains.append(f"[{vcur}][v{i}]xfade=transition={kind}:duration={ov:.3f}:offset={length - ov:.3f},settb=AVTB[{vn}]")
            chains.append(f"[{acur}][a{i}]acrossfade=d={ov:.3f}:c1=tri:c2=tri[{an}]")
        else:
            chains.append(f"[{vcur}][v{i}]concat=n=2:v=1:a=0,settb=AVTB[{vn}]")
            chains.append(f"[{acur}][a{i}]concat=n=2:v=0:a=1[{an}]")
        vcur, acur = vn, an
        length += edl.clips[i].out_duration - ov
    chains.append(f"[{vcur}]null[vcat]")
    chains.append(f"[{acur}]anull[acat]")

    vlast = "vcat"
    if captions_file:
        chains.append(f"[vcat]ass={captions_file}[vcap]")
        vlast = "vcap"
    if edl.fade_in or edl.fade_out:
        f = []
        if edl.fade_in:
            f.append(f"fade=t=in:st=0:d={edl.fade_in:.3f}")
        if edl.fade_out:
            f.append(f"fade=t=out:st={max(0.0, total - edl.fade_out):.3f}:d={edl.fade_out:.3f}")
        chains.append(f"[{vlast}]{','.join(f)}[vfade]")
        vlast = "vfade"

    alast = "acat"
    if edl.music:
        m = edl.music
        mrec = store.get_media(m.media_id)
        mi = n
        inputs += ["-ss", f"{m.offset:.3f}", "-i", mrec.path]
        song_left = max(0.1, mrec.info.duration - m.offset)
        fade_out_start = max(0.0, min(total, song_left) - m.fade_out)
        chains.append(
            f"[{mi}:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=duration={total:.3f},asetpts=PTS-STARTPTS,"
            f"volume={m.volume:.3f},afade=t=in:d={m.fade_in:.3f},afade=t=out:st={fade_out_start:.3f}:d={m.fade_out:.3f}[mus]"
        )
        if m.duck:
            chains.append("[acat]asplit=2[voice][sc]")
            chains.append("[mus][sc]sidechaincompress=threshold=0.025:ratio=10:attack=15:release=450:makeup=1[musd]")
            chains.append("[voice][musd]amix=inputs=2:normalize=0:duration=first[amix]")
        else:
            chains.append("[acat][mus]amix=inputs=2:normalize=0:duration=first[amix]")
        alast = "amix"
    afade = f",afade=t=out:st={max(0.0, total - max(edl.fade_out, 0.3)):.3f}:d={max(edl.fade_out, 0.3):.3f}" if edl.fade_out else ""
    chains.append(f"[{alast}]alimiter=limit=0.95{afade}[aout]")
    return inputs, ";\n".join(chains) + (f";\n[{vlast}]null[vout]"), total


_FFMPEG_MAJOR: dict[str, int] = {}


def _ffmpeg_major(ffmpeg: str) -> int:
    if ffmpeg not in _FFMPEG_MAJOR:
        try:
            out = run([ffmpeg, "-hide_banner", "-version"]).stdout
            m = re.search(r"version\s+n?(\d+)", out)
            _FFMPEG_MAJOR[ffmpeg] = int(m.group(1)) if m else 7
        except Exception:
            _FFMPEG_MAJOR[ffmpeg] = 7
    return _FFMPEG_MAJOR[ffmpeg]


def _filter_script_args(ffmpeg: str, path: str) -> list[str]:
    """FFmpeg 7+ reads a filter graph from a file with -/filter_complex; older builds use -filter_complex_script."""
    return ["-/filter_complex", path] if _ffmpeg_major(ffmpeg) >= 7 else ["-filter_complex_script", path]


def _measure_loudness(ffmpeg: str, path: Path, target: float) -> dict[str, Any]:
    proc = run([ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-vn",
                "-af", f"loudnorm=I={target}:TP=-1.0:LRA=11:print_format=json", "-f", "null", "-"])
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.S)
    if not m:
        raise RuntimeError("Could not read loudness measurement from ffmpeg output.")
    return json.loads(m.group(0))


def render(store: Store, edl: EDL, render_id: str, progress: Progress) -> dict[str, Any]:
    s = store.s
    workdir = store.render_folder(render_id)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "edl.json").write_text(edl.model_dump_json(indent=2), "utf-8")

    progress(0.05, "Preparing captions")
    captions_file = None
    placed = 0
    if edl.captions or edl.overlays:
        transcripts: dict[str, dict[str, Any]] = {}
        for mid in {c.media_id for c in edl.clips}:
            try:
                t = analysis.load(store, mid).get("transcript")
            except ValueError:
                t = None
            if t:
                transcripts[mid] = t
        doc, placed = build_ass(edl, transcripts)
        if placed or edl.overlays:
            (workdir / "captions.ass").write_text(doc, "utf-8")
            captions_file = "captions.ass"  # relative: ffmpeg runs inside workdir (avoids Windows path escaping)

    inputs, graph, total = build_graph(edl, store, workdir, captions_file)
    (workdir / "graph.txt").write_text(graph, "utf-8")

    progress(0.15, f"Rendering {len(edl.clips)} clips ({total:.1f}s)")
    pre = workdir / "pre.mp4"
    W, H = edl.output.size
    cmd = [
        s.ffmpeg, "-hide_banner", "-y", "-nostats",
        *inputs,
        *_filter_script_args(s.ffmpeg, "graph.txt"),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", *X264[edl.output.quality], "-pix_fmt", "yuv420p",
        "-r", str(edl.output.fps), "-g", str(edl.output.fps * 2),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-t", f"{total:.3f}",
        str(pre.name),
    ]
    _run_in(cmd, workdir)

    progress(0.8, "Normalising loudness")
    target = edl.output.loudness_lufs
    meas = _measure_loudness(s.ffmpeg, pre, target)
    final = workdir / "final.mp4"
    if float(meas.get("input_i", "-70")) > -60:  # skip if the edit is silent
        ln = (
            f"loudnorm=I={target}:TP=-1.0:LRA=11:measured_I={meas['input_i']}:measured_TP={meas['input_tp']}:"
            f"measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}:offset={meas['target_offset']}:linear=true"
        )
        run([s.ffmpeg, "-hide_banner", "-y", "-nostats", "-i", str(pre), "-map", "0:v", "-map", "0:a",
             "-c:v", "copy", "-af", f"{ln},aresample=48000", "-c:a", "aac", "-b:a", "192k",
             "-movflags", "+faststart", str(final)])
        pre.unlink(missing_ok=True)
    else:
        pre.replace(final)

    progress(0.95, "Making thumbnail")
    thumb = workdir / "thumb.jpg"
    run([s.ffmpeg, "-hide_banner", "-y", "-ss", f"{min(1.0, total / 3):.2f}", "-i", str(final),
         "-frames:v", "1", "-vf", "scale=540:-2", "-q:v", "3", str(thumb)])

    rec = store.get_render(render_id)
    rec.output_path = str(final)
    rec.status = "done"
    store.save()
    return {
        "render_id": render_id,
        "duration_s": round(total, 2),
        "resolution": f"{W}x{H}",
        "clips": len(edl.clips),
        "caption_words": placed,
        "loudness_before_lufs": meas.get("input_i"),
        "download_url": store.download_url(render_id),
        "next_step": "Call review_render to check the result before showing the user.",
    }


def _run_in(cmd: list[str], cwd: Path) -> None:
    import subprocess

    from .ffmpeg import FFmpegError

    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-20:])
        raise FFmpegError(f"Render failed (exit {proc.returncode}):\n{tail}")
