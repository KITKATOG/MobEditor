"""The Edit Decision List: a JSON timeline that fully describes one edit.

The planner (or the language model) writes an EDL, the renderer turns it into
video. Keeping this as plain data makes edits reviewable, revisable and
exportable (OTIO, CapCut drafts) later.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Aspect = Literal["9:16", "16:9", "1:1", "4:5"]
Grade = Literal["none", "natural", "warm", "cool", "punchy", "cinematic", "bw", "vintage"]
# Dips keep the timeline length; the others overlap the two clips (real transitions via xfade).
DIP_TRANSITIONS = {"fade": "black", "dip_black": "black", "flash": "white"}
XFADE_TRANSITIONS = {
    "crossfade": "fade",
    "dissolve": "dissolve",
    "slide_left": "slideleft",
    "slide_up": "slideup",
    "wipe": "wiperight",
    "zoom_in": "zoomin",
    "circle": "circleopen",
    "smooth_left": "smoothleft",
    "whip": "hblur",
}
Transition = Literal[
    "cut", "fade", "flash", "dip_black",
    "crossfade", "dissolve", "slide_left", "slide_up", "wipe", "zoom_in", "circle", "smooth_left", "whip",
]


class Clip(BaseModel):
    media_id: str
    start: float = Field(ge=0, description="Source in-point, seconds")
    end: float = Field(gt=0, description="Source out-point, seconds")
    speed: float = Field(1.0, ge=0.25, le=4.0, description="Playback speed; 2.0 = twice as fast")
    volume: float = Field(1.0, ge=0, le=3.0, description="Gain for this clip's own audio")
    zoom: float = Field(1.0, ge=1.0, le=2.0, description="Punch-in zoom; 1.15 = 15% closer")
    focus_x: float = Field(0.5, ge=0, le=1, description="When reframing, the horizontal position of the subject to keep centred (0 = left edge, 1 = right edge of the source). auto_edit sets it from detected faces.")
    focus_y: float = Field(0.5, ge=0, le=1, description="Vertical position of the subject to keep centred (0 = top, 1 = bottom)")
    transition_in: Transition = Field(
        "cut",
        description="How this clip enters. cut; dips that keep timing: fade (via black), dip_black, flash (white); "
        "overlapping transitions: crossfade, dissolve, slide_left, slide_up, wipe, zoom_in, circle, smooth_left, whip",
    )
    look_section: str | None = Field(None, description="Which colour section of the reference look this clip follows, e.g. 'color' or 'bw'")
    enhance_voice: bool = Field(False, description="Clean up speech: remove rumble and background noise, add clarity, even out volume")
    note: str = Field("", description="Why this clip is here (for the review)")

    @model_validator(mode="after")
    def _check(self) -> "Clip":
        if self.end - self.start < 0.1:
            raise ValueError(f"clip {self.media_id} {self.start}-{self.end}s is shorter than 0.1s")
        return self

    @property
    def out_duration(self) -> float:
        return (self.end - self.start) / self.speed


class CaptionStyle(BaseModel):
    preset: Literal["bold_pop", "karaoke", "clean", "minimal"] = "bold_pop"
    position: Literal["bottom", "center", "top"] = "bottom"
    font: str = "Arial Black"
    size_pct: float = Field(7.0, ge=2, le=15, description="Font size as % of video height")
    color: str = Field("#FFFFFF", description="Main text colour, #RRGGBB")
    highlight: str = Field("#FFE135", description="Colour of the word being spoken")
    outline: str = "#000000"
    uppercase: bool = True
    max_words: int = Field(3, ge=1, le=10, description="Words shown at once")


class TextOverlay(BaseModel):
    text: str
    start: float = Field(0, ge=0, description="Output timeline seconds")
    end: float = Field(2.5, gt=0)
    position: Literal["top", "center", "bottom"] = "top"
    y_pct: float | None = Field(None, ge=0, le=100, description="Exact vertical centre of the text as % of frame height (overrides position)")
    size_pct: float = Field(8.0, ge=0.5, le=20, description="Font size as % of frame height")
    color: str = "#FFFFFF"
    font: str = "Arial"
    bold: bool = True
    box: bool = Field(True, description="Draw a solid box behind the text")
    box_color: str = "#000000"
    outline: bool = Field(True, description="Thin dark outline/shadow (ignored when box is on)")
    animate: bool = Field(True, description="Pop/fade in; off for static labels")


class Music(BaseModel):
    media_id: str
    offset: float = Field(0, ge=0, description="Where in the song to start, seconds")
    volume: float = Field(0.35, ge=0, le=2)
    duck: bool = Field(True, description="Lower the music while people speak")
    fade_in: float = 0.3
    fade_out: float = 1.0


class Look(BaseModel):
    style_id: str = Field(description="Reference style whose colour look to match")
    strength: float = Field(0.8, ge=0, le=1, description="0 = original colours, 1 = full match")
    vignette: float | None = Field(None, ge=0, le=1.5, description="Vignette strength as an FFmpeg angle in radians (PI/5 = 0.63 mild, PI/4 = 0.79 strong)")


class Output(BaseModel):
    aspect: Aspect = "9:16"
    height: int = Field(1920, ge=360, le=2160)
    fps: int = Field(30, ge=15, le=60)
    fit: Literal["crop", "blur_pad"] = Field("crop", description="crop fills the frame; blur_pad keeps the whole shot on a blurred background")
    loudness_lufs: float = Field(-14.0, ge=-30, le=-8)
    quality: Literal["draft", "standard", "high"] = "standard"

    @property
    def size(self) -> tuple[int, int]:
        a, b = (int(x) for x in self.aspect.split(":"))
        w = round(self.height * a / b / 2) * 2
        return w, self.height


class EDL(BaseModel):
    title: str = "Untitled edit"
    style: str = "custom"
    clips: list[Clip] = Field(min_length=1)
    captions: CaptionStyle | None = CaptionStyle()
    overlays: list[TextOverlay] = []
    music: Music | None = None
    grade: Grade = "natural"
    look: Look | None = Field(None, description="Match the colour look of a reference style (applied per source clip, before the grade)")
    reference_style_id: str | None = Field(None, description="Set when the edit follows a reference style; review compares against it")
    transition_duration: float = Field(0.25, ge=0.05, le=1.5)
    fade_in: float = Field(0, ge=0, le=3, description="Fade from black at the start, seconds")
    fade_out: float = Field(0, ge=0, le=3, description="Fade to black at the end, seconds")
    output: Output = Output()

    def overlap_before(self, i: int) -> float:
        """Seconds clip i overlaps the previous clip (0 for cuts and dips)."""
        if i == 0 or self.clips[i].transition_in not in XFADE_TRANSITIONS:
            return 0.0
        return round(min(self.transition_duration, self.clips[i - 1].out_duration / 2, self.clips[i].out_duration / 2), 3)

    def clip_offsets(self) -> list[float]:
        """Start time of each clip on the output timeline."""
        offs, t = [], 0.0
        for i, c in enumerate(self.clips):
            t -= self.overlap_before(i)
            offs.append(round(t, 3))
            t += c.out_duration
        return offs

    @property
    def duration(self) -> float:
        offs = self.clip_offsets()
        return offs[-1] + self.clips[-1].out_duration
