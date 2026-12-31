"""Limited-animation lip sync: a few mouth drawings, switched in time with the voice.

This is the backup if the video model cannot lip-sync an anime face. It needs no video
model at all. Japanese is spoken in short, even beats (morae), and each beat ends in one
of five vowels, so a line of text plus the voice is enough to choose every mouth.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from manga2anime import timing
from manga2anime.stages.voice import WINDOW_SECONDS, loudness_db
from manga2anime.stages.voice_check import pronunciation

# Drawings: closed, m (small "ah" for talking), a (big "ah" for shouting), i (wide), o (round).
VOWEL_SHAPES = {
    "m": "アカサタナハマヤラワガザダバパャァ",
    "i": "イキシチニヒミリギジヂビピィエケセテネヘメレゲゼデベペェ",
    "o": "ウクスツヌフムユルグズヅブプュゥヴオコソトノホモヨロヲゴゾドボポョォ",
    "closed": "ンッ",
}
SHAPE_OF = {char: shape for shape, chars in VOWEL_SHAPES.items() for char in chars}
LIPS_MEET = set("マミムメモバビブベボパピプペポ")
SMALL = "ャュョァィゥェォ"
# Between two beats with the same vowel, the mouth narrows for one frame. Without this a
# word like ばかだな would freeze with the mouth open.
NARROWER = {"a": "m", "m": "closed", "i": "closed", "o": "closed", "closed": "closed"}
# Quieter than this counts as a gap between phrases.
GAP_DB = -32.0
# Drawn mouths look right slightly ahead of the sound.
LEAD_FRAMES = 1


@dataclass(frozen=True)
class Phrase:
    morae: tuple[str, ...]
    start: float
    end: float


def split_morae(text: str) -> tuple[str, ...]:
    """アキャッ becomes ア, キャ, ッ."""
    return tuple(re.findall(f"[ァ-ヴ][{SMALL}]?", pronunciation(text)))


def split_phrases(text: str) -> list[str]:
    return [part for part in re.split(r"[、。！？!?…・\s]+", text) if part]


def find_phrases(text: str, audio: np.ndarray, rate: int) -> list[Phrase]:
    """Match each written phrase to its place in the recording.

    The longest silences are taken as the breaks between phrases, because the text says
    how many there must be.
    """
    parts = split_phrases(text)
    loud = np.flatnonzero(loudness_db(audio, rate) > GAP_DB)
    if loud.size == 0:
        raise ValueError("The voice clip is silent.")
    gaps = np.diff(loud)
    if len(gaps) < len(parts) - 1:
        raise ValueError(f"Could not find {len(parts)} phrases in the voice clip.")
    breaks = np.sort(np.argsort(gaps)[len(gaps) - (len(parts) - 1) :])
    starts = [loud[0], *(loud[i + 1] for i in breaks)]
    ends = [*(loud[i] for i in breaks), loud[-1]]
    return [
        Phrase(split_morae(part), float(s * WINDOW_SECONDS), float((e + 1) * WINDOW_SECONDS))
        for part, s, e in zip(parts, starts, ends)
    ]


def mouth_track(
    text: str,
    audio: np.ndarray,
    rate: int,
    *,
    shouted: frozenset[int] = frozenset(),
    fps: int = timing.FPS,
) -> list[str]:
    """Name the mouth drawing for every video frame.

    ``shouted`` lists the phrases (counting from 0) that use the big open mouth.
    """
    total = round(len(audio) / rate * fps)
    track = ["closed"] * total

    def put(first: int, last: int, shape: str) -> None:
        for frame in range(max(first - LEAD_FRAMES, 0), min(last - LEAD_FRAMES, total)):
            track[frame] = shape

    for number, phrase in enumerate(find_phrases(text, audio, rate)):
        beat = (phrase.end - phrase.start) / len(phrase.morae)
        previous = None
        for index, mora in enumerate(phrase.morae):
            first = round((phrase.start + index * beat) * fps)
            last = max(round((phrase.start + (index + 1) * beat) * fps), first + 1)
            shape = SHAPE_OF[mora[-1]]
            if shape == "m" and number in shouted:
                shape = "a"
            put(first, last, shape)
            if last - first > 1:
                if mora[0] in LIPS_MEET:  # the lips meet at the start of m, b and p
                    put(first, first + 1, "closed")
                elif shape == previous:
                    put(first, first + 1, NARROWER[shape])
            previous = shape
    return track
