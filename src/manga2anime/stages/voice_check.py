"""Check that a voice clip says what it should, by transcribing it back to text."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from manga2anime.schema import ShotList
from manga2anime.stages.voice import CANDIDATES, longest_pause, raw_line_path, read_mono

MAX_ERROR = 0.05
# Shorter than this and the pause is too brief to judge whether the mouth stops.
MIN_PAUSE = 0.25
WHISPER_MODEL = "large-v3-turbo"
LONG_VOWEL = {
    **dict.fromkeys("アカサタナハマヤラワガザダバパャァ", "ア"),
    **dict.fromkeys("イキシチニヒミリギジヂビピィ", "イ"),
    **dict.fromkeys("ウクスツヌフムユルグズヅブプュゥヴ", "ウ"),
    **dict.fromkeys("エケセテネヘメレゲゼデベペェ", "エ"),
    **dict.fromkeys("オコソトノホモヨロヲゴゾドボポョォ", "オ"),
}


@dataclass(frozen=True)
class VoiceReport:
    clip: str
    heard: str
    error: float
    pause: float

    @property
    def passed(self) -> bool:
        return self.error <= MAX_ERROR and self.pause >= MIN_PAUSE


@cache
def _tagger():
    import fugashi

    return fugashi.Tagger()


def pronunciation(text: str) -> str:
    """Spell text by sound in katakana, so 助ける and たすける compare as equal."""
    text = unicodedata.normalize("NFKC", text)
    sounds = "".join(
        getattr(word.feature, "pron", None) or word.surface for word in _tagger()(text)
    )
    # Remaining hiragana to katakana.
    sounds = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in sounds)
    sounds = re.sub(r"[^ァ-ヴー]", "", sounds)
    out = ""
    for char in sounds:
        out += LONG_VOWEL.get(out[-1], "") if char == "ー" and out else char
    return out


def error_rate(expected: str, heard: str) -> float:
    """Edits needed to turn one pronunciation into the other, per expected sound."""
    a, b = pronunciation(expected), pronunciation(heard)
    if not a:
        raise ValueError(f"No Japanese sounds in {expected!r}")
    row = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (char != other))
    return row[-1] / len(a)


def check_voices(project_dir: Path, shots: ShotList) -> list[VoiceReport]:
    from faster_whisper import WhisperModel

    # The clips are a few seconds long, so the processor is fast enough and leaves the
    # graphics card free.
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    reports = []
    for shot in shots.shots:
        if not shot.line:
            continue
        for candidate in range(CANDIDATES):
            path = raw_line_path(project_dir, shot.id, candidate)
            segments, _ = model.transcribe(str(path), language="ja", beam_size=5)
            heard = "".join(segment.text for segment in segments).strip()
            reports.append(
                VoiceReport(
                    clip=path.stem,
                    heard=heard,
                    error=error_rate(shot.line.text, heard),
                    pause=longest_pause(*read_mono(path)),
                )
            )
    return reports
