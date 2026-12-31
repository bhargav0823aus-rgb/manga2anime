"""The data that describes a set of shots.

Phase 0 only needs characters and shots, written by hand in ``shots.yaml``. Pages and
panels join this file when the page-reading stage is built in Phase 1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    """Reject unknown keys, so a typo in a YAML file fails loudly."""

    model_config = ConfigDict(extra="forbid")


class Character(Strict):
    name: str
    look: str = Field(description="Approved colours and clothing, used in the keyframe prompt")
    voice: str = Field(description="Description of an invented voice, never of a real person")
    voice_style: str = Field(
        description="How they usually talk. A calm voice sample makes every later line calm too"
    )
    voice_seed: int


class Line(Strict):
    speaker: str
    text: str = Field(min_length=1, description="What is spoken, without delivery tags")
    tagged_text: str = Field(min_length=1, description="The same line with voice-model tags")
    style: str
    meaning: str = Field(description="English meaning, shown on the review page")


class PanelSource(Strict):
    pdf: str
    page: int = Field(ge=0, description="Page index in the PDF, starting at 0")
    box: tuple[float, float, float, float] = Field(
        description="Left, top, right, bottom as fractions of the page"
    )
    place_x: float = Field(
        default=0.5, ge=0, le=1, description="Where a narrow panel sits: 0 is left, 1 is right"
    )

    @model_validator(mode="after")
    def check_box(self) -> PanelSource:
        left, top, right, bottom = self.box
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"box {self.box} is not inside the page")
        return self


class Shot(Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str = Field(description="Name shown to people")
    # on_screen: we see the speaker's mouth, so the voice drives the video.
    # voice_over: thoughts, narration or an off-screen speaker; mouths stay shut.
    # action: nobody speaks.
    kind: Literal["on_screen", "voice_over", "action"]
    panel: PanelSource
    cast: dict[str, str] = Field(
        default={}, description="Who is in the picture and how to point at them in a prompt"
    )
    keyframe_prompt: str
    video_prompt: str
    line: Line | None = None
    seconds: float | None = Field(default=None, gt=0, description="Length of a silent shot")

    @model_validator(mode="after")
    def check_kind(self) -> Shot:
        if self.kind == "action":
            if self.line is not None:
                raise ValueError(f"{self.id}: an action shot has no line")
            if self.seconds is None:
                raise ValueError(f"{self.id}: an action shot needs a length in seconds")
        else:
            if self.line is None:
                raise ValueError(f"{self.id}: a {self.kind} shot needs a line")
            if self.seconds is not None:
                raise ValueError(f"{self.id}: the voice sets the length, so leave out seconds")
        return self


class ShotList(Strict):
    characters: dict[str, Character]
    seeds: list[int] = Field(min_length=1)
    shots: list[Shot] = Field(min_length=1)

    @model_validator(mode="after")
    def check_references(self) -> ShotList:
        ids = [shot.id for shot in self.shots]
        if len(ids) != len(set(ids)):
            raise ValueError("two shots share an id")
        if len(self.seeds) != len(set(self.seeds)):
            raise ValueError("a seed is listed twice")
        for shot in self.shots:
            if shot.line and shot.line.speaker not in self.characters:
                raise ValueError(f"{shot.id}: unknown speaker '{shot.line.speaker}'")
            if unknown := shot.cast.keys() - self.characters.keys():
                raise ValueError(f"{shot.id}: unknown cast {sorted(unknown)}")
        return self

    def get(self, shot_id: str) -> Shot:
        for shot in self.shots:
            if shot.id == shot_id:
                return shot
        raise KeyError(shot_id)


def load_shots(path: Path) -> ShotList:
    return ShotList(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
