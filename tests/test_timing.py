import pytest

from manga2anime import timing


@pytest.mark.parametrize(
    ("seconds", "frames"),
    [
        (5.0, 121),        # 120 frames needed, so round up
        (121 / 24, 121),   # already exact
        (5.05, 129),       # just over 121 frames, so take the next step
        (0.1, 9),          # never below the minimum
        (10.0, 241),
    ],
)
def test_snap_frames(seconds, frames):
    assert timing.snap_frames(seconds) == frames


def test_every_length_is_valid_and_never_cuts_the_line():
    for hundredths in range(1, 1001):
        seconds = hundredths / 100
        frames = timing.snap_frames(seconds)
        assert timing.is_valid_frame_count(frames)
        assert timing.frames_to_seconds(frames) >= seconds - 1e-6
        # No more than one step longer than needed, except at the minimum length.
        assert frames == timing.MIN_FRAMES or frames < seconds * 24 + timing.FRAME_STEP + 1


@pytest.mark.parametrize("frames", [0, 1, 8, 120, 122])
def test_invalid_frame_counts(frames):
    assert not timing.is_valid_frame_count(frames)


def test_voice_shot_includes_silence_around_the_line():
    frames = timing.shot_frames_for_voice(3.0)
    assert timing.frames_to_seconds(frames) >= timing.LEAD_IN + 3.0 + timing.TAIL_OUT


def test_long_line_must_be_split():
    with pytest.raises(timing.ShotTooLong, match="Split it"):
        timing.shot_frames_for_voice(9.5)


@pytest.mark.parametrize("seconds", [0, -1])
def test_empty_voice_is_rejected(seconds):
    with pytest.raises(ValueError):
        timing.shot_frames_for_voice(seconds)
