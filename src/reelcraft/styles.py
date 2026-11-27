"""Style recipes: the editing know-how, written down as parameters.

Each recipe encodes common professional rules for one kind of video. The
planner follows them; the language model can override any field.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .edl import CaptionStyle


@dataclass
class Recipe:
    name: str
    description: str
    target_duration: float  # seconds, default if the user gives none
    beats_per_shot: int  # with music: shot length in beats
    max_shot_s: float  # without music: longest a shot may run
    min_shot_s: float
    hook_first: bool  # open with the strongest moment
    remove_silence: bool
    punch_in_every: int  # 0 = never; else zoom every Nth clip
    punch_in_zoom: float
    transition: str
    grade: str
    caption: CaptionStyle | None
    music_volume: float
    rules: list[str] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d["caption"] = self.caption.model_dump() if self.caption else None
        return d


RECIPES: dict[str, Recipe] = {
    r.name: r
    for r in [
        Recipe(
            name="reels_hype",
            description="Fast, energetic short-form (Reels/TikTok/Shorts). Cuts on the beat, punch-ins, bold captions.",
            target_duration=25,
            beats_per_shot=2,
            max_shot_s=2.0,
            min_shot_s=0.5,
            hook_first=True,
            remove_silence=True,
            punch_in_every=3,
            punch_in_zoom=1.12,
            transition="cut",
            grade="punchy",
            caption=CaptionStyle(preset="bold_pop", position="center", max_words=2, size_pct=8),
            music_volume=0.45,
            rules=[
                "Hook in the first 1.5 s: open on the most striking shot.",
                "Never hold a shot longer than 2 s.",
                "Cut on beats; change shot on every downbeat when possible.",
                "Captions 1-2 words, centred, high contrast.",
            ],
        ),
        Recipe(
            name="vlog_clean",
            description="Talking-to-camera vlog. Dead air removed, natural pacing, clean captions.",
            target_duration=60,
            beats_per_shot=8,
            max_shot_s=8.0,
            min_shot_s=1.0,
            hook_first=False,
            remove_silence=True,
            punch_in_every=4,
            punch_in_zoom=1.08,
            transition="cut",
            grade="warm",
            caption=CaptionStyle(preset="clean", position="bottom", max_words=4, size_pct=6, uppercase=False, font="Arial"),
            music_volume=0.18,
            rules=[
                "Remove pauses longer than 0.4 s.",
                "Subtle punch-in every few cuts hides jump cuts.",
                "Music sits well under the voice.",
            ],
        ),
        Recipe(
            name="tutorial",
            description="How-to / explainer. Tight jump cuts, readable captions, no distracting effects.",
            target_duration=90,
            beats_per_shot=8,
            max_shot_s=10.0,
            min_shot_s=1.0,
            hook_first=False,
            remove_silence=True,
            punch_in_every=0,
            punch_in_zoom=1.0,
            transition="cut",
            grade="natural",
            caption=CaptionStyle(preset="clean", position="bottom", max_words=5, size_pct=5.5, uppercase=False, font="Arial", highlight="#7CF29C"),
            music_volume=0.12,
            rules=[
                "Clarity over flash: keep every step on screen long enough to follow.",
                "Remove silences and false starts.",
            ],
        ),
        Recipe(
            name="cinematic",
            description="Travel / mood film. Longer shots, smooth fades, film grade, minimal text.",
            target_duration=40,
            beats_per_shot=8,
            max_shot_s=5.0,
            min_shot_s=1.5,
            hook_first=True,
            remove_silence=False,
            punch_in_every=0,
            punch_in_zoom=1.0,
            transition="crossfade",
            grade="cinematic",
            caption=None,
            music_volume=0.8,
            rules=[
                "Let shots breathe; cut on phrase changes, not every beat.",
                "Soft fades, rich colour, music carries the mood.",
            ],
        ),
        Recipe(
            name="podcast_clip",
            description="One strong moment from a talk/podcast, reframed vertical with karaoke captions.",
            target_duration=45,
            beats_per_shot=8,
            max_shot_s=12.0,
            min_shot_s=1.0,
            hook_first=False,
            remove_silence=True,
            punch_in_every=3,
            punch_in_zoom=1.1,
            transition="cut",
            grade="natural",
            caption=CaptionStyle(preset="karaoke", position="bottom", max_words=3, size_pct=7),
            music_volume=0.0,
            rules=[
                "Start on a strong sentence, not on 'so' or 'um'.",
                "Karaoke captions keep viewers reading along.",
            ],
        ),
    ]
}


def get_recipe(name: str) -> Recipe:
    try:
        return RECIPES[name]
    except KeyError:
        raise KeyError(f"Unknown style '{name}'. Available: {', '.join(RECIPES)}") from None
