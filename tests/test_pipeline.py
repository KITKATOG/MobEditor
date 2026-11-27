"""End-to-end: upload -> analyze -> auto_edit -> render -> review."""

from __future__ import annotations

import json
from pathlib import Path

from reelcraft import analysis
from reelcraft.ffmpeg import probe


def _add(editor, media_dir: Path, name: str) -> str:
    return editor.add_local_file(str(media_dir / name))["media_id"]


def _analyze(editor, ids: list[str]) -> None:
    jobs = editor.analyze_media(ids, transcribe=False)["jobs"]
    for j in jobs:
        done = editor.jobs.wait(j["job_id"], 300).public()
        assert done["status"] == "done", done


def _render(editor, **kw) -> str:
    r = editor.render_edit(**kw)
    done = editor.get_job(r["job_id"], wait_s=50)
    if done["status"] != "done":
        done = editor.jobs.wait(r["job_id"], 120).public()
    assert done["status"] == "done", done
    return r["render_id"]


def test_analysis_finds_structure(editor, media_dir):
    talk, broll, music = (_add(editor, media_dir, n) for n in ("talk.mp4", "broll.mp4", "music.wav"))
    _analyze(editor, [talk, broll, music])

    a_talk = analysis.load(editor.store, talk)
    assert len(a_talk["silences"]) >= 3, a_talk["silences"]  # gaps every 2s
    assert len(a_talk["speech_regions"]) >= 3

    a_broll = analysis.load(editor.store, broll)
    cuts = [s["start"] for s in a_broll["shots"][1:]]
    assert any(abs(c - 3.0) < 0.2 for c in cuts), cuts
    assert any(abs(c - 6.0) < 0.2 for c in cuts), cuts

    a_music = analysis.load(editor.store, music)
    bpm = a_music["beats"]["bpm"]
    assert 115 <= bpm <= 125 or 58 <= bpm <= 62 or 235 <= bpm <= 245, bpm

    s = editor.get_analysis(broll)
    assert s["shots"] and "best_shot_indexes" in s


def test_reels_edit_with_music(editor, media_dir):
    broll, music = _add(editor, media_dir, "broll.mp4"), _add(editor, media_dir, "music.wav")
    _analyze(editor, [broll, music])

    draft = editor.auto_edit([broll], style="reels_hype", target_duration=6, music_media_id=music, hook_text="WAIT FOR IT")
    assert draft["edl"]["clips"], draft
    assert draft["duration_s"] <= 7.0

    rid = _render(editor, draft_id=draft["draft_id"])
    out = Path(editor.store.get_render(rid).output_path)
    info = probe("ffprobe", out)
    assert info.display_size == (1080, 1920)
    assert abs(info.duration - draft["duration_s"]) < 0.25
    assert info.has_audio

    report, sheet = editor.review_render(rid)
    assert sheet is not None and sheet.exists()
    assert any("LUFS" in g for g in report["good"] + report["issues"])
    res = editor.get_result(rid)
    assert res["download_url"].endswith(rid)


def test_talking_edit_removes_dead_air_and_burns_captions(editor, media_dir):
    talk = _add(editor, media_dir, "talk.mp4")
    _analyze(editor, [talk])

    # inject a fake transcript so the caption path is exercised without whisper
    rec = editor.store.get_media(talk)
    a = json.loads(Path(rec.analysis_path).read_text("utf-8"))
    words = []
    for k in range(4):
        base = k * 2.0
        for j, w in enumerate(["this", "is", "a", "test"]):
            words.append({"w": w, "start": base + j * 0.3, "end": base + j * 0.3 + 0.25, "p": 0.9})
    a["transcript"] = {"language": "en", "language_probability": 1, "segments": [], "words": words}
    Path(rec.analysis_path).write_text(json.dumps(a), "utf-8")

    draft = editor.auto_edit([talk], style="vlog_clean", target_duration=30)
    assert draft["duration_s"] < 7.5  # silences cut out of the 8s clip
    assert draft["edl"]["captions"] is not None

    rid = _render(editor, draft_id=draft["draft_id"])
    ass = editor.store.render_folder(rid) / "captions.ass"
    assert ass.exists() and "Dialogue:" in ass.read_text("utf-8")
    report, _ = editor.review_render(rid)
    assert not any("Dead air" in i for i in report["issues"]), report


def test_blur_pad_and_transitions_render(editor, media_dir):
    broll = _add(editor, media_dir, "broll.mp4")
    _analyze(editor, [broll])
    edl = {
        "title": "manual",
        "style": "cinematic",
        "grade": "cinematic",
        "captions": None,
        "clips": [
            {"media_id": broll, "start": 0.5, "end": 2.5},
            {"media_id": broll, "start": 3.5, "end": 5.5, "transition_in": "fade", "speed": 1.5},
            {"media_id": broll, "start": 6.5, "end": 8.5, "transition_in": "flash", "zoom": 1.2, "focus_x": 0.2},
        ],
        "output": {"aspect": "4:5", "height": 1080, "fit": "blur_pad", "quality": "draft"},
    }
    rid = _render(editor, edl=edl)
    info = probe("ffprobe", Path(editor.store.get_render(rid).output_path))
    assert info.display_size == (864, 1080)
    assert abs(info.duration - (2 + 2 / 1.5 + 2)) < 0.25


def test_overlapping_transitions_and_caption_timing(editor, media_dir):
    from reelcraft.captions import remap_words
    from reelcraft.edl import EDL

    broll = _add(editor, media_dir, "broll.mp4")
    _analyze(editor, [broll])
    edl = EDL.model_validate({
        "captions": None,
        "transition_duration": 0.5,
        "clips": [
            {"media_id": broll, "start": 0, "end": 2.5},
            {"media_id": broll, "start": 3, "end": 5.5, "transition_in": "crossfade"},
            {"media_id": broll, "start": 6, "end": 8.5, "transition_in": "slide_left"},
            {"media_id": broll, "start": 1, "end": 2, "transition_in": "cut"},
        ],
        "output": {"quality": "draft", "height": 960},
    })
    assert edl.clip_offsets() == [0.0, 2.0, 4.0, 6.5]
    assert abs(edl.duration - 7.5) < 1e-6

    # a word at source 3.5s in clip 1 lands 0.5s into that clip on the output timeline
    words = remap_words(edl, {broll: {"words": [{"w": "hi", "start": 3.4, "end": 3.6}]}})
    assert words and abs(words[0].start - 2.4) < 1e-6

    rid = _render(editor, edl=edl)
    info = probe("ffprobe", Path(editor.store.get_render(rid).output_path))
    assert abs(info.duration - 7.5) < 0.2, info.duration


def test_voice_cleanup_improves_snr(editor, tmp_path):
    import numpy as np

    from reelcraft.ffmpeg import read_mono_pcm
    from tests.conftest import ff

    src = tmp_path / "noisy.mp4"
    # 1s of hiss, then 2s of a voice-band tone over the same hiss
    ff("-f", "lavfi", "-i", "color=c=gray:size=640x360:rate=30:duration=3",
       "-f", "lavfi", "-i", "anoisesrc=d=3:c=white:a=0.03:r=48000",
       "-f", "lavfi", "-i", r"aevalsrc='0.3*sin(2*PI*600*t)*gte(t\,1)':s=48000:d=3",
       "-filter_complex", "[1:a][2:a]amix=inputs=2:normalize=0[a]", "-map", "0:v", "-map", "[a]",
       "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-b:a", "256k", str(src))
    mid = editor.add_local_file(str(src))["media_id"]

    def snr(enhance: bool) -> float:
        rid = _render(editor, edl={"captions": None, "output": {"quality": "draft", "height": 640},
                                   "clips": [{"media_id": mid, "start": 0, "end": 3, "enhance_voice": enhance}]})
        y = read_mono_pcm("ffmpeg", Path(editor.store.get_render(rid).output_path), 22050)
        noise = np.sqrt(np.mean(y[int(0.2 * 22050):int(0.8 * 22050)] ** 2))
        voice = np.sqrt(np.mean(y[int(1.5 * 22050):int(2.5 * 22050)] ** 2))
        return 20 * np.log10(voice / max(noise, 1e-9))

    plain, cleaned = snr(False), snr(True)
    assert cleaned > plain + 3, (plain, cleaned)
