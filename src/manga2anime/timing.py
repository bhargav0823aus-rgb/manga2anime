"""Work out how long a shot is, in the frame counts LTX accepts.

LTX only generates ``8k + 1`` frames. The voice decides the length, so we round up:
rounding down would cut off the end of a line.
"""

from __future__ import annotations

import math

FPS = 24
FRAME_STEP = 8
MIN_FRAMES = FRAME_STEP + 1
# A tester ran out of memory at 15 s on a 32 GB card, while 10 s worked.
MAX_SECONDS = 10.0
# Silence around a line. It gives the mouth a moment to open and to close again.
LEAD_IN = 0.4
TAIL_OUT = 0.6


class ShotTooLong(ValueError):
    """The line does not fit in one shot and has to be split."""


def snap_frames(seconds: float, fps: int = FPS) -> int:
    """Smallest valid frame count that lasts at least ``seconds``."""
    if seconds <= 0:
        raise ValueError("A shot must be longer than zero seconds.")
    # Rounding first stops 5.0000001 s from costing eight extra frames.
    steps = math.ceil(round((seconds * fps - 1) / FRAME_STEP, 6))
    return max(steps * FRAME_STEP + 1, MIN_FRAMES)


def is_valid_frame_count(frames: int) -> bool:
    return frames >= MIN_FRAMES and frames % FRAME_STEP == 1


def frames_to_seconds(frames: int, fps: int = FPS) -> float:
    return frames / fps


def shot_frames_for_voice(
    voice_seconds: float,
    lead_in: float = LEAD_IN,
    tail_out: float = TAIL_OUT,
    fps: int = FPS,
) -> int:
    """Frame count for a shot that holds one spoken line plus silence around it."""
    if voice_seconds <= 0:
        raise ValueError("The voice clip is empty.")
    frames = snap_frames(lead_in + voice_seconds + tail_out, fps)
    if frames_to_seconds(frames, fps) > MAX_SECONDS:
        raise ShotTooLong(
            f"A {voice_seconds:.1f} s line needs a {frames_to_seconds(frames, fps):.1f} s shot, "
            f"over the {MAX_SECONDS:.0f} s limit. Split it at a sentence break."
        )
    return frames
