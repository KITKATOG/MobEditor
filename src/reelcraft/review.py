"""Self-review: look at a finished render and list what a picky editor would fix.

Returns a contact sheet (one frame per clip, so the model can *see* the edit)
plus automatic quality checks.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .analysis.silence import detect_silences
from .edl import EDL
from .ffmpeg import probe, run
from .storage import Store
from .styles import RECIPES

_BLACK = re.compile(r"black_start:([\d.]+)\s+black_end:([\d.]+)")


def contact_sheet(ffmpeg: str, video: Path, times: list[float], out: Path, *, tile_w: int = 216) -> Path:
    times = times[:24]
    cols = min(6, len(times))
    rows = math.ceil(len(times) / cols)
    fps = probe("ffprobe", video).fps or 30.0
    frames = sorted({int(round(t * fps)) for t in times})
    sel = "+".join(f"eq(n,{f})" for f in frames)  # exact frames: a time window can hold two
    run([
        ffmpeg, "-hide_banner", "-y", "-i", str(video), "-an",
        "-vf", f"select='{sel}',scale={tile_w}:-2,tile={cols}x{rows}:padding=4:margin=4:color=0x202020",
        "-fps_mode", "vfr", "-frames:v", "1", "-q:v", "4", str(out),
    ])
    return out


def review(store: Store, render_id: str) -> tuple[dict[str, Any], Path | None]:
    s = store.s
    rec = store.get_render(render_id)
    if not rec.output_path or not Path(rec.output_path).exists():
        raise ValueError(f"Render '{render_id}' has no output yet. Check get_job first.")
    video = Path(rec.output_path)
    folder = store.render_folder(render_id)
    edl = EDL.model_validate_json(Path(rec.edl_path).read_text("utf-8"))
    info = probe(s.ffprobe, video)

    issues: list[str] = []
    good: list[str] = []

    # --- timing / pacing ---
    # visible shot lengths (overlapping transitions shorten what the viewer sees)
    offs = [*edl.clip_offsets(), edl.duration]
    lens = [b - a for a, b in zip(offs, offs[1:])]
    avg = sum(lens) / len(lens)
    recipe = RECIPES.get(edl.style)
    if recipe:
        if max(lens) > recipe.max_shot_s * 1.5:
            i = lens.index(max(lens))
            issues.append(f"Clip {i} runs {max(lens):.1f}s; '{recipe.name}' works best under {recipe.max_shot_s:.1f}s. Split it or trim it.")
        if recipe.hook_first and lens[0] > 3:
            issues.append(f"The opening shot is {lens[0]:.1f}s. A hook should land within ~1.5-2s.")
    short = [i for i, x in enumerate(lens) if x < 0.35]
    if short:
        issues.append(f"Clips {short} are under 0.35s and may read as glitches.")
    good.append(f"{len(lens)} clips, average shot {avg:.2f}s, total {info.duration:.1f}s.")

    # --- variety (montages shouldn't lean on one clip) ---
    sources = [c.media_id for c in edl.clips]
    if len(sources) >= 6:
        top = max(set(sources), key=sources.count)
        share = sources.count(top) / len(sources)
        repeats = sum(1 for a, b in zip(sources, sources[1:]) if a == b)
        if share > 0.5 and len(set(sources)) < len(sources) and _uploaded_sources(store) > 1:
            issues.append(f"{share:.0%} of the clips come from one source ({top}); spread the shots across more clips.")
        elif repeats > len(sources) // 2:
            issues.append(f"The same clip plays back-to-back {repeats} times; alternate sources for a livelier montage.")

    # --- black frames ---
    bd = run([s.ffmpeg, "-hide_banner", "-nostats", "-i", str(video), "-an",
              "-vf", "blackdetect=d=0.2:pix_th=0.08", "-f", "null", "-"])
    blacks = [(float(a), float(b)) for a, b in _BLACK.findall(bd.stderr)]
    if edl.grade != "bw":
        unintended = [b for b in blacks if not any(c.transition_in == "dip_black" for c in edl.clips)]
        if unintended:
            issues.append(f"Black frames at {[(round(a, 1), round(b, 1)) for a, b in unintended]}s.")

    # --- dead air ---
    if info.has_audio:
        sil = [x for x in detect_silences(s.ffmpeg, video, info.duration, noise_db=-45, min_silence=0.8)]
        song_end = None
        if edl.music:
            song_end = store.get_media(edl.music.media_id).info.duration - edl.music.offset
            if song_end < info.duration - 0.5:
                # the song is shorter than the edit (as in the reference): silence after it is intended
                sil = [x for x in sil if x[1] < song_end - 0.1]  # silence running out past the song's end is intended
                good.append(f"Song ends at {song_end:.1f}s; the last {info.duration - song_end:.1f}s are silent, as planned.")
        if sil:
            issues.append(f"Dead air (>0.8s near-silence) at {[(round(a, 1), round(b, 1)) for a, b in sil]}s. Add music or tighten the cut.")
        else:
            good.append("No dead air.")

        # --- loudness ---
        ln = run([s.ffmpeg, "-hide_banner", "-nostats", "-i", str(video), "-vn",
                  "-af", "loudnorm=print_format=json", "-f", "null", "-"])
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", ln.stderr, re.S)
        if m:
            meas = json.loads(m.group(0))
            lufs, tp = float(meas["input_i"]), float(meas["input_tp"])
            target = edl.output.loudness_lufs
            if abs(lufs - target) > 1.5:
                issues.append(f"Loudness {lufs:.1f} LUFS, target {target:.0f}.")
            else:
                good.append(f"Loudness {lufs:.1f} LUFS (target {target:.0f}), true peak {tp:.1f} dBTP.")
            if tp > -0.5:
                issues.append(f"True peak {tp:.1f} dBTP may clip on phones.")

    # --- captions ---
    ass = folder / "captions.ass"
    if edl.captions:
        if ass.exists():
            n_words = ass.read_text("utf-8").count("\nDialogue: 0,")
            good.append(f"Captions present ({n_words} caption events).")
        else:
            good.append("No captions: these clips have no speech.")

    # --- contact sheet: one frame per clip, mid-shot ---
    times = [o + c.out_duration / 2 for o, c in zip(edl.clip_offsets(), edl.clips)]
    sheet = None
    try:
        sheet = contact_sheet(s.ffmpeg, video, times, folder / "contact_sheet.jpg")
    except Exception as exc:  # the checks are still useful without the image
        issues.append(f"(Could not build contact sheet: {exc})")

    style_match = _style_match(store, edl, video, lens, issues, good) if edl.reference_style_id else None

    report = {
        "render_id": render_id,
        "verdict": "looks good" if not issues else f"{len(issues)} thing(s) to fix",
        "issues": issues,
        "good": good,
        "contact_sheet": "Image attached: one frame from the middle of each clip, in order (left to right, top to bottom).",
        "look_for": [
            "Is the first frame a strong hook?",
            "Are faces/subjects inside the frame after the vertical crop? If not, adjust focus_x/focus_y on that clip.",
            "Do captions cover faces or important action? Move them (captions.position).",
            "Do neighbouring clips look too similar (repetitive) or mismatched in colour?",
        ],
        "how_to_fix": "Fetch the EDL with get_edl, change the clips/captions/focus it needs, and call render_edit with the new EDL.",
        "download_url": store.download_url(render_id),
    }
    if style_match:
        report["style_match"] = style_match
    rec.report = report
    store.save()
    return report, sheet


def _uploaded_sources(store: Store) -> int:
    return sum(1 for m in store.media.values() if m.kind == "video")


def _style_match(store: Store, edl: EDL, video: Path, lens: list[float], issues: list[str], good: list[str]) -> dict[str, Any]:
    """Compare the render with the reference style it was meant to follow."""
    from . import analysis, reference
    from .analysis import color

    prof = reference.load(store, edl.reference_style_id)  # type: ignore[arg-type]
    ref_avg = prof["pacing"]["avg_shot_s"]
    ours = sum(lens) / len(lens)
    ratio = ours / ref_avg if ref_avg else 1.0
    out: dict[str, Any] = {"reference": prof["name"], "avg_shot_s": round(ours, 2), "reference_avg_shot_s": ref_avg}
    if 0.75 <= ratio <= 1.33:
        good.append(f"Pacing matches the reference (avg shot {ours:.2f}s vs {ref_avg}s).")
    else:
        issues.append(f"Pacing is off: avg shot {ours:.2f}s vs reference {ref_avg}s. "
                      + ("Split or trim clips." if ratio > 1 else "Use fewer, longer clips."))

    ref_col = prof.get("color")
    if ref_col:
        src = color.combine([analysis.load(store, m).get("color", {}) for m in dict.fromkeys(c.media_id for c in edl.clips)])
        after = color.color_stats(store.s.ffmpeg, video)
        before_d, after_d = color.distance(src, ref_col), color.distance(after, ref_col)
        out.update({"colour_distance_before": before_d, "colour_distance_after": after_d,
                    "reference_look": prof.get("look"), "render_look": color.describe(after)})
        has_sections = len(prof.get("sections") or []) > 1
        if edl.look and not has_sections:
            if after_d < before_d:
                good.append(f"Colour moved toward the reference look (distance {before_d} -> {after_d}).")
            else:
                issues.append(f"Colour did not get closer to the reference (distance {before_d} -> {after_d}); raise look.strength.")
    secs = prof.get("sections") or []
    if len(secs) > 1 or (secs and secs[0]["mode"] == "bw"):
        out_tl = color.timeline(store.s.ffmpeg, video)
        out_secs = out_tl.get("sections", [])
        scale = edl.duration / max(prof["duration_s"], 0.1)
        ref_modes = [(x["mode"], round(x["start"] * scale, 1)) for x in secs]
        got_modes = [(x["mode"], x["start"]) for x in out_secs]
        out["colour_sections_reference"] = ref_modes
        out["colour_sections_render"] = got_modes
        dists = [color.distance(o["color"], r["color"]) for o, r in zip(out_secs, secs) if o["mode"] == r["mode"]]
        if dists:
            out["section_colour_distance"] = dists
            good.append("Per-section colour distance to the reference: " + ", ".join(str(d) for d in dists) + " (lower is closer).")
        if [m for m, _ in ref_modes] == [m for m, _ in got_modes]:
            good.append("Colour/black-and-white sections match the reference: " + ", ".join(f"{m} from {t}s" for m, t in got_modes) + ".")
        else:
            issues.append(f"Colour sections differ: reference {ref_modes}, render {got_modes}.")
        vr, vo = prof.get("vignette_ratio"), out_tl.get("edge_center_ratio")
        if vr is not None and vo is not None:
            out["vignette_edge_ratio"] = {"reference": vr, "render": vo}
            (good if abs(vr - vo) < 0.12 else issues).append(f"Vignette edge brightness {vo:.0%} vs reference {vr:.0%}.")
    if prof.get("captions") is None:
        out["captions_note"] = "The reference's caption style hasn't been saved; check its contact sheet (get_reference_style)."
    return out
