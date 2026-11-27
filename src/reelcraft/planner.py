"""Automatic first-draft planner.

Turns analysis + a style recipe into an EDL. It handles the mechanical part of
editing (dead air, shot quality, beat timing, pacing). The language model then
reviews the draft and refines it by meaning ("start on the joke", "drop the
part about parking").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import analysis
from .analysis.quality import score_range
from .analysis.faces import focus_for_range
from .analysis.silence import regions_from_words
from .edl import EDL, XFADE_TRANSITIONS, CaptionStyle, Clip, Look, Music, Output, TextOverlay
from .storage import Store
from .styles import Recipe, get_recipe


@dataclass
class Piece:
    media_id: str
    order: int  # upload order, keeps the story chronological
    start: float
    end: float
    score: float
    talking: bool

    @property
    def length(self) -> float:
        return self.end - self.start


def _intersect(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e - s > 0.05:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _subtract(ranges: list[tuple[float, float]], holes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for s, e in ranges:
        cur = s
        for hs, he in sorted(holes):
            if he <= cur or hs >= e:
                continue
            if hs > cur:
                out.append((cur, hs))
            cur = max(cur, he)
        if e > cur:
            out.append((cur, e))
    return [(a, b) for a, b in out if b - a > 0.05]


def _energy(a: dict[str, Any], s: float, e: float) -> float:
    en = a.get("energy")
    if not en:
        return 0.5
    w = en["window_s"]
    vals = en["values"][int(s / w): max(int(s / w) + 1, int(e / w))]
    return sum(vals) / len(vals) if vals else 0.5


def _best_window(stats: list[dict[str, float]], s: float, e: float, length: float) -> tuple[float, float]:
    if e - s <= length + 0.05:
        return s, e
    best, best_score, t = s, -1.0, s
    while t + length <= e + 1e-6:
        sc = score_range(stats, t, t + length)["score"]
        if sc > best_score:
            best, best_score = t, sc
        t += 0.5
    return best, best + length


def _split_at_words(s: float, e: float, words: list[dict[str, Any]], max_len: float) -> list[tuple[float, float]]:
    """Split [s, e] into pieces of at most ~max_len, cutting only in the gaps between words."""
    inside = [w for w in words if s <= (w["start"] + w["end"]) / 2 < e]
    out: list[tuple[float, float]] = []
    cur = s
    for w, nxt in zip(inside, inside[1:]):
        if w["end"] - cur >= max_len * 0.8:
            cut = (w["end"] + nxt["start"]) / 2
            if cut - cur > 0.25 and e - cut > 0.25:
                out.append((cur, cut))
                cur = cut
    out.append((cur, e))
    return out


def _apply_reference_timeline(edl: EDL, prof: dict[str, Any]) -> tuple[EDL, list[str]]:
    """Line the edit up with the reference over time: each clip takes the colour section (e.g. colour
    intro, then black-and-white) the reference shows at the same point, and the reference's on-screen
    text appears at the matching moments."""
    notes: list[str] = []
    total = edl.duration
    scale = total / max(prof["duration_s"], 0.1)
    sections = prof.get("sections") or []
    data = edl.model_dump()
    if len(sections) > 1 or (sections and sections[0]["mode"] == "bw"):
        for c, off in zip(data["clips"], edl.clip_offsets()):
            # sample just after the clip starts, so a section change lands on the transition into it
            mid = (off + 0.25 * ((c["end"] - c["start"]) / c["speed"])) / scale
            sec = next((x for x in sections if x["start"] <= mid < x["end"]), sections[-1])
            c["look_section"] = sec["key"]
        notes.append("Colour follows the reference's sections: "
                     + ", ".join(f"{x['mode']} {x['start'] * scale:.1f}-{x['end'] * scale:.1f}s" for x in sections) + ".")
    texts = prof.get("text_overlays") or []
    for t in texts:
        o = dict(t)
        o["start"] = round(t["start"] * scale, 2)
        o["end"] = round(min(total, t["end"] * scale), 2)
        if o["end"] > o["start"]:
            data["overlays"].append(o)
    if texts:
        notes.append(f"Reference text placed at matching times ({len(texts)} overlay(s)).")
    if data.get("fade_out"):
        notes.append(f"Fades to black over the last {data['fade_out']}s like the reference.")
    return EDL.model_validate(data), notes


def _pick_varied(pieces: list[Piece], n: int) -> list[Piece]:
    """Choose n pieces for a montage: best moments first, but spread fairly across source clips
    and ordered so the same clip doesn't play twice in a row (each clip keeps its own timeline order)."""
    by_src: dict[str, list[Piece]] = {}
    for p in sorted(pieces, key=lambda p: p.score, reverse=True):
        by_src.setdefault(p.media_id, []).append(p)
    chosen: dict[str, list[Piece]] = {m: [] for m in by_src}
    total = 0
    while total < n and any(by_src.values()):
        # give the next shot to the source with the fewest picks so far (ties: best available piece)
        cands = [m for m in by_src if by_src[m]]
        m = min(cands, key=lambda m: (len(chosen[m]), -by_src[m][0].score))
        chosen[m].append(by_src[m].pop(0))
        total += 1
    queues = {m: sorted(v, key=lambda p: p.start) for m, v in chosen.items() if v}
    order = sorted(queues, key=lambda m: min(p.order for p in queues[m]))
    out: list[Piece] = []
    last = None
    while any(queues.values()):
        # round-robin, skipping the source just used when another one still has shots
        ready = [m for m in order if queues[m] and m != last] or [m for m in order if queues[m]]
        m = max(ready, key=lambda m: len(queues[m]))
        out.append(queues[m].pop(0))
        last = m
    return out


def _transition_for(i: int, recipe: Recipe, prof: dict[str, Any] | None) -> str:
    """With a reference, reuse its sequence of transitions (e.g. cut, cut, flash, cut...)."""
    if prof:
        seq = [t if t in _REF_TRANSITIONS else "cut" for t in prof["transitions"].get("sequence", [])]
        if seq:
            return seq[(i - 1) % len(seq)]
    return recipe.transition


def _is_talking(a: dict[str, Any]) -> bool:
    t = a.get("transcript")
    if t and a["duration"] > 0:
        words_per_min = len(t["words"]) / (a["duration"] / 60)
        return words_per_min > 40
    # no transcript: treat as talking if the audio has clear speech/silence structure
    sil = sum(e - s for s, e in a.get("silences", []))
    return a.get("kind") == "video" and 0.08 < sil / max(a["duration"], 0.1) < 0.6 and len(a.get("silences", [])) >= 2


def _pieces(store: Store, media_ids: list[str], recipe: Recipe) -> tuple[list[Piece], dict[str, dict[str, Any]]]:
    analyses: dict[str, dict[str, Any]] = {}
    pieces: list[Piece] = []
    for order, mid in enumerate(media_ids):
        a = analysis.load(store, mid)
        if a["kind"] != "video":
            continue
        analyses[mid] = a
        dur = a["duration"]
        talking = _is_talking(a)
        shots = [(s["start"], s["end"]) for s in a.get("shots", [])] or [(0.0, dur)]
        t = a.get("transcript")
        if talking and recipe.remove_silence and t and t["words"]:
            # word timings are the most precise guide to what to keep (fillers already left out)
            silences = [tuple(x) for x in a.get("silences", [])]
            base = regions_from_words(t["words"], silences, dur)
        elif talking and recipe.remove_silence:
            base = [tuple(r) for r in a.get("speech_regions", [])]
        else:
            base = [(0.0, dur)]
        ranges = _intersect(sorted(base), sorted(shots))
        if t:
            fillers = [(w["start"] - 0.03, w["end"] + 0.03) for w in t["words"] if w.get("filler")]
            ranges = _subtract(ranges, fillers)
        stats = a.get("frame_stats", [])
        for s, e in ranges:
            # talking pieces come from words, so even short ones carry speech
            if e - s < (0.25 if talking else recipe.min_shot_s):
                continue
            if talking and t:
                chunks = _split_at_words(s, e, t["words"], recipe.max_shot_s)
            else:
                # split long ranges into equal chunks no longer than max_shot_s
                n = max(1, int((e - s) // recipe.max_shot_s) + (1 if (e - s) % recipe.max_shot_s > 0.3 else 0))
                step = (e - s) / n
                chunks = [(s + k * step, s + (k + 1) * step) for k in range(n)]
            for cs, ce in chunks:
                q = score_range(stats, cs, ce)["score"] if stats else 0.5
                score = 0.65 * q + 0.35 * _energy(a, cs, ce)
                pieces.append(Piece(mid, order, round(cs, 3), round(ce, 3), round(score, 3), talking))
    return pieces, analyses


def _beat_grid(a: dict[str, Any], offset: float, until: float | None = None) -> list[float]:
    """Detected beats, extended at the song's tempo over quiet intros/outros where none were found."""
    b = a.get("beats") or {}
    beats = sorted(b.get("beats", []))
    if not beats or not b.get("bpm"):
        return []
    period = 60.0 / b["bpm"]
    head = []
    t = beats[0] - period
    while t >= offset - 1e-6:
        head.append(t)
        t -= period
    tail = []
    t = beats[-1] + period
    end = max(a["duration"], (until + offset) if until else 0.0)
    while t <= end + 1e-6:
        tail.append(t)
        t += period
    grid = [*reversed(head), *beats, *tail]
    return [round(x - offset, 3) for x in grid if x >= offset]


def _music_slots(store: Store, music_id: str, recipe: Recipe, target: float, offset: float) -> list[float]:
    """Slot lengths (seconds) that land every cut on a beat."""
    beats = _beat_grid(analysis.load(store, music_id), offset, target)
    if len(beats) < recipe.beats_per_shot + 1:
        return []
    marks = beats[:: recipe.beats_per_shot]
    if marks[0] > 0.05:
        marks = [0.0, *marks]
    slots, total = [], 0.0
    for a_, b_ in zip(marks, marks[1:]):
        length = b_ - a_
        if total + length > target + 0.5:
            break
        slots.append(round(length, 3))
        total += length
    return slots


def _music_slots_seq(store: Store, music_id: str, seq_beats: list[int], target: float, offset: float) -> list[float]:
    """Slot lengths that follow a reference's rhythm (in beats, repeated) on this song's beat grid."""
    beats = _beat_grid(analysis.load(store, music_id), offset, target)
    if len(beats) < 4 or not seq_beats:
        return []
    if beats[0] > 0.05:
        beats = [0.0, *beats]
    slots, idx, k, total = [], 0, 0, 0.0
    while idx < len(beats) - 1:
        step = seq_beats[k % len(seq_beats)]
        nxt = min(idx + step, len(beats) - 1)
        length = beats[nxt] - beats[idx]
        if total + length > target + 0.5:
            break
        slots.append(round(length, 3))
        total += length
        idx, k = nxt, k + 1
    return slots


def _recipe_from_reference(prof: dict[str, Any], base: Recipe) -> Recipe:
    from dataclasses import replace

    p = prof["pacing"]
    max_shot = max(0.6, p["p75_shot_s"] * 1.3)
    min_shot = max(0.3, min(p["p25_shot_s"] * 0.8, max_shot - 0.2))
    dom = prof["transitions"]["dominant"]
    return replace(
        base,
        name=f"reference:{prof['name']}",
        description=f"Matches the editing style of '{prof['name']}'.",
        target_duration=float(min(180, max(5, prof["duration_s"]))),
        beats_per_shot=prof["music"].get("beats_per_shot") or base.beats_per_shot,
        max_shot_s=max_shot,
        min_shot_s=min_shot,
        hook_first=base.hook_first or p["hook_shot_s"] <= p["avg_shot_s"],
        transition=dom if dom in _REF_TRANSITIONS else "cut",
        grade="none",
        caption=CaptionStyle(**prof["captions"]) if prof.get("captions") else (None if prof.get("captions_checked") else base.caption),
    )


_REF_TRANSITIONS = {"cut", "crossfade", "dip_black", "flash"}


def plan(
    store: Store,
    media_ids: list[str],
    *,
    style: str | None = None,
    reference_style_id: str | None = None,
    look_strength: float = 0.8,
    target_duration: float | None = None,
    music_media_id: str | None = None,
    music_offset: float = 0.0,
    aspect: str = "9:16",
    hook_text: str | None = None,
    captions: bool = True,
    title: str = "Auto edit",
) -> tuple[EDL, list[str]]:
    prof = None
    if reference_style_id:
        from . import reference

        prof = reference.load(store, reference_style_id)
        base = get_recipe(style or ("vlog_clean" if prof["talking"] else "reels_hype"))
        recipe = _recipe_from_reference(prof, base)
    else:
        recipe = get_recipe(style or "reels_hype")
    target = target_duration or recipe.target_duration
    decisions: list[str] = [f"Style '{recipe.name}': {recipe.description}"]
    if prof:
        pc = prof["pacing"]
        decisions.append(
            f"Reference pacing: shots {recipe.min_shot_s:.1f}-{recipe.max_shot_s:.1f}s (reference avg {pc['avg_shot_s']}s), "
            f"{recipe.transition} transitions, colour look matched at {look_strength:.0%}."
        )

    pieces, analyses = _pieces(store, media_ids, recipe)
    if not pieces:
        raise ValueError("No usable footage found. Are the media_ids videos, and were they analyzed?")
    any_talking = any(p.talking for p in pieces)

    chosen: list[tuple[Piece, float, float]] = []
    slots: list[float] = []
    if music_media_id and prof and prof["music"].get("sequence_beats"):
        slots = _music_slots_seq(store, music_media_id, prof["music"]["sequence_beats"], target, music_offset)
    elif music_media_id:
        slots = _music_slots(store, music_media_id, recipe, target, music_offset)

    if any_talking:
        # Speech drives the edit: keep it in order, drop the weakest parts if too long.
        keep = sorted(pieces, key=lambda p: (p.order, p.start))
        total = sum(p.length for p in keep)
        dropped = 0
        while total > target * 1.1 and len(keep) > 1:
            weakest = min(keep, key=lambda p: p.score)
            keep.remove(weakest)
            total -= weakest.length
            dropped += 1
        chosen = [(p, p.start, p.end) for p in keep]
        decisions.append(f"Talking footage: kept {len(keep)} speech segments in order, removed silences/fillers"
                         + (f", dropped {dropped} weakest segments to fit ~{target:.0f}s" if dropped else "") + ".")
        decisions.append("Review the transcript: reorder or drop segments by meaning if the story needs it.")
    else:
        if slots:
            decisions.append(f"Cutting to the music: {len(slots)} shots, every cut on a beat ({recipe.beats_per_shot} beats per shot).")
        elif prof:
            # no music: repeat the reference's own shot-length rhythm
            seq = [x for x in prof["pacing"]["sequence_s"] if x > 0.2] or [prof["pacing"]["avg_shot_s"]]
            total, k = 0.0, 0
            while total + seq[k % len(seq)] <= target + 0.3:
                slots.append(seq[k % len(seq)])
                total += seq[k % len(seq)]
                k += 1
            slots = slots or [seq[0]]
            decisions.append(f"Following the reference rhythm: {len(slots)} shots, same lengths as the reference's shots.")
        else:
            per = max(recipe.min_shot_s, min(recipe.max_shot_s, recipe.max_shot_s * 0.8))
            slots = [per] * max(1, int(target // per))
            decisions.append(f"No music beats: {len(slots)} shots of ~{per:.1f}s.")
        picked = _pick_varied(pieces, len(slots))
        if len(picked) < len(slots):
            decisions.append(f"Only {len(picked)} good shots for {len(slots)} slots; the edit is shorter than the target.")
            slots = slots[: len(picked)]
        n_sources = len({p.media_id for p in picked})
        if n_sources > 1:
            decisions.append(f"Montage: shots spread across {n_sources} clips, alternating so no clip repeats back-to-back.")
        if recipe.hook_first and picked:
            best = max(picked, key=lambda p: p.score)
            picked.remove(best)
            picked.insert(0, best)
            # don't follow the hook with another shot from the same clip
            if len(picked) > 2 and picked[1].media_id == best.media_id:
                for j in range(2, len(picked)):
                    if picked[j].media_id != best.media_id:
                        picked.insert(1, picked.pop(j))
                        break
            decisions.append(f"Hook: opening on the strongest shot ({best.media_id} @ {best.start:.1f}s).")
        # longest slots go to the best pieces that can fill them
        # overlapping transitions eat into each shot, so lengthen shots to keep cuts on the beat
        td = ((prof.get("crossfade_s") or 0.25) if prof else 0.25)
        for k, (piece, slot) in enumerate(zip(picked, slots)):
            a = analyses[piece.media_id]
            stats = a.get("frame_stats", [])
            # overlapping transitions eat into each shot, so lengthen shots to keep cuts on the beat
            nxt_tr = _transition_for(k + 1, recipe, prof) if k + 1 < len(slots) else "cut"
            need = slot + (td / 2 if k and _transition_for(k, recipe, prof) in XFADE_TRANSITIONS else 0.0)                 + (td / 2 if nxt_tr in XFADE_TRANSITIONS else 0.0)
            lo, hi = piece.start, piece.end
            if hi - lo < need:
                # borrow footage from the rest of the same shot
                shot = next((x for x in a.get("shots", []) if x["start"] <= piece.start < x["end"]), None)
                s_lo, s_hi = (shot["start"], shot["end"]) if shot else (0.0, a["duration"])
                hi = min(s_hi, lo + need)
                lo = max(s_lo, hi - need)
            ws, we = _best_window(stats, lo, hi, need)
            chosen.append((piece, ws, we))
        skipped = len(pieces) - len(picked)
        if skipped:
            decisions.append(f"Left out {skipped} weaker/shaky/dark moments.")

    clips: list[Clip] = []
    framed = 0
    for i, (p, s, e) in enumerate(chosen):
        zoom = recipe.punch_in_zoom if recipe.punch_in_every and i % recipe.punch_in_every == recipe.punch_in_every - 1 else 1.0
        focus = focus_for_range(analyses[p.media_id].get("faces"), s, e)
        if focus:
            framed += 1
        clips.append(Clip(
            media_id=p.media_id,
            focus_x=focus[0] if focus else 0.5,
            focus_y=focus[1] if focus else 0.5,
            start=round(s, 3),
            end=round(e, 3),
            zoom=zoom,
            transition_in="cut" if i == 0 else _transition_for(i, recipe, prof),  # type: ignore[arg-type]
            volume=1.0 if p.talking else (0.25 if music_media_id else 0.8),
            enhance_voice=p.talking,
            note=f"quality {p.score:.2f}",
        ))

    if any_talking:
        decisions.append("Voice clean-up on speech clips (noise reduction, clarity, levelling).")
    if framed:
        decisions.append(f"Reframed {framed} clip(s) to keep the detected face centred.")

    has_transcript = any((a.get("transcript") or {}).get("words") for a in analyses.values())
    cap: CaptionStyle | None = recipe.caption if (captions and recipe.caption and has_transcript) else None
    if captions and recipe.caption and not has_transcript:
        decisions.append("No transcript available, so no captions (install the transcribe extra).")

    music = None
    if music_media_id:
        music = Music(media_id=music_media_id, offset=music_offset, volume=recipe.music_volume or 0.3, duck=any_talking)
        decisions.append(f"Music at {music.volume:.0%}" + (", ducked under speech." if any_talking else "."))

    overlays = [TextOverlay(text=hook_text, start=0, end=min(2.5, sum(c.out_duration for c in clips)))] if hook_text else []

    look = None
    if reference_style_id:
        from .analysis.color import vignette_angle

        vr = prof.get("vignette_ratio") if prof else None
        look = Look(style_id=reference_style_id, strength=look_strength,
                    vignette=vignette_angle(vr) if vr is not None else None)

    edl = EDL(
        title=title,
        style=recipe.name,
        clips=clips,
        captions=cap,
        overlays=overlays,
        music=music,
        grade=recipe.grade,  # type: ignore[arg-type]
        look=look,
        transition_duration=(prof.get("crossfade_s") or 0.25) if prof else 0.25,
        fade_in=prof.get("fade_in", 0.0) if prof else 0.0,
        fade_out=prof.get("fade_out", 0.0) if prof else 0.0,
        reference_style_id=reference_style_id,
        output=Output(aspect=aspect),  # type: ignore[arg-type]
    )
    if prof:
        edl, notes = _apply_reference_timeline(edl, prof)
        decisions += notes
    decisions.append(f"Draft length {edl.duration:.1f}s across {len(clips)} clips, {recipe.grade} grade, {aspect}.")
    return edl, decisions
