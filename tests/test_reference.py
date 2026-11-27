"""Reference style: learn pacing/beat/transition/colour from a reference and apply it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from reelcraft.analysis import color
from reelcraft.ffmpeg import probe
from tests.conftest import ff

SOURCES = ["testsrc", "smptebars", "rgbtestsrc", "testsrc2", "mandelbrot", "smptehdbars", "testsrc", "rgbtestsrc"]


@pytest.fixture(scope="session")
def reference_video(media_dir) -> Path:
    """8 one-second shots cut exactly on a 120 BPM beat (every 2 beats), a white flash into shot 4,
    and a strong warm colour grade."""
    out = media_dir / "reference.mp4"
    args: list[str] = []
    parts = []
    for i, src in enumerate(SOURCES):
        args += ["-f", "lavfi", "-i", f"{src}=size=1280x720:rate=30"]
        flash = ",fade=t=in:d=0.2:color=white" if i == 4 else ""
        parts.append(f"[{i}:v]trim=duration=1,setpts=PTS-STARTPTS,format=yuv420p{flash}[s{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[s{i}]" for i in range(len(SOURCES)))
    graph += f"concat=n={len(SOURCES)}:v=1:a=0,colorbalance=rs=0.35:gs=0.05:bs=-0.35:rm=0.25:bm=-0.25,eq=saturation=1.3[v]"
    ff(*args, "-i", str(media_dir / "music.wav"), "-filter_complex", graph,
       "-map", "[v]", "-map", f"{len(SOURCES)}:a", "-t", "8",
       "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out))
    return out


def test_lab_roundtrip_and_identity_lut(tmp_path):
    rgb = np.random.default_rng(0).random((1000, 3))
    assert np.abs(color.lab_to_rgb(color.rgb_to_lab(rgb)) - rgb).max() < 1e-3
    stats = {"mean": [50, 0, 0], "std": [20, 10, 10], "L_p5": 10, "L_p95": 90, "chroma": 10, "pixels": 1}
    cube = color.write_cube(tmp_path / "id.cube", stats, stats, size=9).read_text().splitlines()
    vals = np.array([list(map(float, line.split())) for line in cube[4:]])
    g = np.linspace(0, 1, 9)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    grid = np.stack([r, gg, b], axis=-1).reshape(-1, 3)
    assert np.abs(vals - grid).max() < 2e-3


def _wait(editor, job, timeout=300):
    done = editor.jobs.wait(job["job_id"], timeout).public()
    assert done["status"] == "done", done
    return done["result"]


def test_reference_style_end_to_end(editor, media_dir, reference_video):
    ref = editor.add_local_file(str(reference_video))["media_id"]
    broll = editor.add_local_file(str(media_dir / "broll.mp4"))["media_id"]
    music = editor.add_local_file(str(media_dir / "music.wav"))["media_id"]
    for j in editor.analyze_media([broll, music], transcribe=False)["jobs"]:
        _wait(editor, j)

    style = _wait(editor, editor.create_reference_style(ref, "warm fast reel"))
    sid = style["style_id"]
    info, sheet = editor.get_reference_style(sid)
    assert sheet is not None and sheet.exists()

    p = info["pacing"]
    assert p["shots"] in (7, 8, 9), p
    assert 0.8 <= p["avg_shot_s"] <= 1.2, p
    assert info["music"]["cut_on_beat_pct"] >= 70, info["music"]
    assert info["music"]["beats_per_shot"] == 2, info["music"]
    assert info["transitions"].get("flash", 0) >= 1, info["transitions"]
    assert info["look"]["temperature"] == "warm", info["look"]

    # save a caption look as the model would after reading the contact sheet
    editor.set_style_captions(sid, {"preset": "bold_pop", "position": "center", "highlight": "#FF5500"}, "orange pop words")
    assert editor.list_reference_styles()["styles"][0]["has_caption_style"]

    draft = editor.auto_edit([broll], reference_style_id=sid, music_media_id=music, target_duration=6)
    edl = draft["edl"]
    assert edl["look"]["style_id"] == sid and edl["reference_style_id"] == sid
    lens = [(c["end"] - c["start"]) / c["speed"] for c in edl["clips"]]
    assert 0.8 <= sum(lens) / len(lens) <= 1.25, lens  # follows the reference's 2-beat rhythm
    assert any("Reference pacing" in d for d in draft["decisions"])

    r = editor.render_edit(draft_id=draft["draft_id"])
    _wait(editor, r)
    rid = r["render_id"]
    assert list(editor.store.render_folder(rid).glob("look*.cube"))
    report, _ = editor.review_render(rid)
    sm = report["style_match"]
    assert sm["colour_distance_after"] < sm["colour_distance_before"], sm
    assert any("Pacing matches" in g for g in report["good"]), report
    assert probe("ffprobe", Path(editor.store.get_render(rid).output_path)).display_size == (1080, 1920)


def test_sections_vignette_fade_and_text(editor, media_dir, reference_video, tmp_path):
    """A reference that starts in colour, turns black-and-white, has a vignette, text and a fade-out:
    all of it should be learned and reproduced."""
    import subprocess

    ref = tmp_path / "sectioned.mp4"
    ff("-i", str(reference_video),
       "-filter_complex",
       "[0:v]split[a][b];[a]trim=0:3,setpts=PTS-STARTPTS[c];[b]trim=3:8,setpts=PTS-STARTPTS,hue=s=0[m];"
       "[c][m]concat=n=2:v=1:a=0,vignette=angle=PI/4,fade=t=out:st=7.5:d=0.5[v]",
       "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-preset", "ultrafast",
       "-pix_fmt", "yuv420p", "-c:a", "aac", str(ref))
    rid = editor.add_local_file(str(ref))["media_id"]
    broll = editor.add_local_file(str(media_dir / "broll.mp4"))["media_id"]
    for j in editor.analyze_media([broll], transcribe=False)["jobs"]:
        _wait(editor, j)
    sid = _wait(editor, editor.create_reference_style(rid, "sectioned"))["style_id"]

    from reelcraft import reference

    prof = reference.load(editor.store, sid)
    modes = [s["mode"] for s in prof["sections"]]
    assert modes == ["color", "bw"], prof["sections"]
    assert 2.5 <= prof["sections"][1]["start"] <= 3.5
    assert prof["vignette_ratio"] < 0.8
    assert prof["fade_out"] > 0

    editor.set_style_captions(sid, None)
    editor.set_style_text(sid, [{"text": "HELLO", "start": 0, "end": 8, "y_pct": 30, "color": "#FFFF00",
                                 "size_pct": 4, "box": False, "outline": False, "animate": False}])
    d = editor.auto_edit([broll], reference_style_id=sid, target_duration=8)
    edl = d["edl"]
    assert edl["look"]["vignette"] and edl["fade_out"] > 0
    assert {c["look_section"] for c in edl["clips"]} >= {prof["sections"][1]["key"]}
    assert edl["overlays"] and edl["overlays"][0]["y_pct"] == 30

    r = editor.render_edit(draft_id=d["draft_id"])
    _wait(editor, r)
    report, _ = editor.review_render(r["render_id"])
    assert any("sections match" in g for g in report["good"]), report

    # yellow text is centred at 30% of the height
    out = Path(editor.store.get_render(r["render_id"]).output_path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", str(out), "-frames:v", "1", "-vf", "scale=180:320",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.uint8).reshape(320, 180, 3).astype(int)
    yy, _ = np.where((x[..., 0] > 200) & (x[..., 1] > 200) & (x[..., 2] < 90))
    assert len(yy) and abs(yy.mean() / 320 - 0.30) < 0.03


def test_vignette_angle_mapping():
    assert color.vignette_angle(0.95) is None
    a1, a2 = color.vignette_angle(0.7), color.vignette_angle(0.5)
    assert a1 is not None and a2 is not None and a2 > a1
