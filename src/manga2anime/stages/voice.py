"""Give each character one voice, then speak their lines with it.

1. Invent a voice from a written description and record a sample of about 20 seconds.
   We make a few candidates, and a person picks one.
2. Speak every line by cloning that sample, so the character sounds the same in every shot.
3. Add silence around the line so that the clip is exactly as long as the shot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from manga2anime import timing
from manga2anime.backends.tts import SpeechJob, speak
from manga2anime.schema import ShotList

CANDIDATES = 3
# Written for this project. Everyday words and varied sounds, long enough to clone well.
SAMPLE_TEXT = (
    "おはようございます。今日は朝から、とてもいい天気ですね。昨日の夜は少し雨が降りましたが、"
    "もうすっかり晴れています。これから病院へ行って、患者さんの様子を見てきます。"
    "何か分かったら、すぐに連絡します。だから、どうか心配しないで待っていてください。"
    "それでは、また後で会いましょう。"
)
# Quieter than this is silence. Speech peaks sit far above it.
SILENCE_DB = -45.0
WINDOW_SECONDS = 0.01


def sample_path(project_dir: Path, speaker: str, candidate: int) -> Path:
    return Path(project_dir) / "voices" / "cast" / f"{speaker}_{candidate}.wav"


def raw_line_path(project_dir: Path, shot_id: str, candidate: int) -> Path:
    return Path(project_dir) / "voices" / "raw" / f"{shot_id}_{candidate}.wav"


def shot_voice_path(project_dir: Path, shot_id: str, candidate: int) -> Path:
    return Path(project_dir) / "voices" / f"{shot_id}_{candidate}.wav"


def loudness_db(audio: np.ndarray, rate: int) -> np.ndarray:
    """Level of each 10 ms window, relative to the loudest one."""
    size = max(int(rate * WINDOW_SECONDS), 1)
    count = len(audio) // size
    if count == 0:
        return np.array([])
    level = np.sqrt(np.mean(audio[: count * size].reshape(count, size) ** 2, axis=1))
    peak = level.max()
    if peak <= 0:
        return np.full(count, -np.inf)
    return 20 * np.log10(np.maximum(level / peak, 1e-9))


def trim_silence(audio: np.ndarray, rate: int) -> np.ndarray:
    """Cut silence from both ends, keeping pauses inside the line."""
    loud = np.flatnonzero(loudness_db(audio, rate) > SILENCE_DB)
    if loud.size == 0:
        raise ValueError("The voice clip is silent.")
    size = int(rate * WINDOW_SECONDS)
    return audio[loud[0] * size : (loud[-1] + 1) * size]


def fit_to_shot(audio: np.ndarray, rate: int) -> tuple[np.ndarray, int]:
    """Pad a line with silence to fill a whole shot. Returns the audio and its frame count."""
    voice = trim_silence(audio, rate)
    frames = timing.shot_frames_for_voice(len(voice) / rate)
    total = round(timing.frames_to_seconds(frames) * rate)
    lead = round(timing.LEAD_IN * rate)
    fitted = np.zeros(total, dtype=np.float32)
    fitted[lead : lead + len(voice)] = voice
    return fitted, frames


def longest_pause(audio: np.ndarray, rate: int) -> float:
    """Length in seconds of the longest silence inside a line."""
    quiet = loudness_db(trim_silence(audio, rate), rate) <= SILENCE_DB
    best = current = 0
    for is_quiet in quiet:
        current = current + 1 if is_quiet else 0
        best = max(best, current)
    return best * WINDOW_SECONDS


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    return audio.mean(axis=1), rate


def make_voices(project_dir: Path, shots: ShotList, *, redo: bool = False) -> dict[str, int]:
    """Create voice candidates and every spoken line. Finished files are kept."""
    project_dir = Path(project_dir)
    spoken = [shot for shot in shots.shots if shot.line]
    speakers = {shot.line.speaker for shot in spoken}

    samples = [
        SpeechJob(
            text=SAMPLE_TEXT,
            output=sample_path(project_dir, speaker, candidate),
            seed=shots.characters[speaker].voice_seed + candidate,
            voice_caption=shots.characters[speaker].voice,
            style_caption=shots.characters[speaker].voice_style,
        )
        for speaker in sorted(speakers)
        for candidate in range(CANDIDATES)
    ]
    lines = [
        SpeechJob(
            text=shot.line.tagged_text,
            output=raw_line_path(project_dir, shot.id, candidate),
            seed=shots.characters[shot.line.speaker].voice_seed + candidate,
            ref_wav=sample_path(project_dir, shot.line.speaker, candidate),
            style_caption=shot.line.style,
        )
        for shot in spoken
        for candidate in range(CANDIDATES)
    ]
    # Samples come first: the lines are cloned from them.
    speak([job for job in samples + lines if redo or not job.output.exists()])

    frames = {}
    for shot in spoken:
        for candidate in range(CANDIDATES):
            audio, rate = read_mono(raw_line_path(project_dir, shot.id, candidate))
            fitted, count = fit_to_shot(audio, rate)
            path = shot_voice_path(project_dir, shot.id, candidate)
            sf.write(path, fitted, rate, subtype="PCM_16")
            frames[path.stem] = count
    return frames
