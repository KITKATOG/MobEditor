"""Face-aware reframing: crop maths and planner wiring."""

from __future__ import annotations

import json
from pathlib import Path

from mobeditor import analysis
from mobeditor.analysis.faces import focus_for_range
from mobeditor.edl import Clip
from mobeditor.ffmpeg import ProbeInfo
from mobeditor.render import _centre_on, _reframe

SRC = ProbeInfo(duration=10, width=1920, height=1080, fps=30, rotation=0, has_video=True, has_audio=True, sample_rate=48000)


def test_crop_keeps_subject_centred_and_inside_frame():
    # 1920x1080 -> 1080x1920 scales to 3414x1920; a subject at 70% across should sit mid-frame
    x = _centre_on(0.7, 3414, 1080)
    assert abs((x + 540) / 3414 - 0.7) < 0.002
    assert _centre_on(0.0, 3414, 1080) == 0
    assert _centre_on(1.0, 3414, 1080) == 3414 - 1080
    assert "crop=1080:1920:1850:0" in _reframe(Clip(media_id="m", start=0, end=1, focus_x=0.7), SRC, 1080, 1920, "crop")


def test_focus_from_faces():
    faces = {"fps": 2, "samples": [{"t": t / 2, "cx": 0.72, "cy": 0.4, "size": 0.2} for t in range(10)]}
    fx, fy = focus_for_range(faces, 0, 4)
    assert fx == 0.72 and 0.4 < fy < 0.5
    assert focus_for_range(faces, 8, 10) is None  # no face in that range
    assert focus_for_range(None, 0, 4) is None


def test_planner_uses_faces(editor, media_dir):
    mid = editor.add_local_file(str(media_dir / "broll.mp4"))["media_id"]
    j = editor.analyze_media([mid], transcribe=False)["jobs"][0]
    assert editor.jobs.wait(j["job_id"], 300).status == "done"
    a = analysis.load(editor.store, mid)
    assert "faces" in a  # detector ran (test pattern has no faces)

    a["faces"] = {"method": "test", "fps": 2, "samples": [{"t": t / 2, "cx": 0.8, "cy": 0.3, "size": 0.2} for t in range(19)]}
    Path(editor.store.get_media(mid).analysis_path).write_text(json.dumps(a), "utf-8")
    d = editor.auto_edit([mid], style="reels_hype", target_duration=4)
    assert all(c["focus_x"] == 0.8 for c in d["edl"]["clips"])
    assert any("Reframed" in x for x in d["decisions"])
