import numpy as np
import pytest
from conftest import RATE, silence, tone

from manga2anime import timing
from manga2anime.backends.tts import SpeechJob
from manga2anime.stages import voice


def test_line_fills_the_shot_exactly_and_starts_after_the_lead_in():
    line = np.concatenate([silence(0.7), tone(1.2), silence(0.5), tone(1.0), silence(0.9)])
    fitted, frames = voice.fit_to_shot(line, RATE)
    assert len(fitted) == frames * RATE // timing.FPS
    loud = np.flatnonzero(np.abs(fitted) > 0.05)
    assert loud[0] / RATE == pytest.approx(timing.LEAD_IN, abs=0.02)
    # 1.2 + 0.5 + 1.0 seconds of speech survive, including the pause.
    assert (loud[-1] - loud[0]) / RATE == pytest.approx(2.7, abs=0.03)
    assert len(fitted) / RATE - loud[-1] / RATE >= timing.TAIL_OUT - 0.02


def test_pause_inside_a_line_is_measured():
    line = np.concatenate([silence(2), tone(1), silence(0.5), tone(1), silence(3)])
    assert voice.longest_pause(line, RATE) == pytest.approx(0.5, abs=0.03)


def test_silent_clip_is_rejected():
    with pytest.raises(ValueError, match="silent"):
        voice.fit_to_shot(silence(2), RATE)


def test_samples_are_made_before_the_lines_that_copy_them(tmp_path, shots, monkeypatch):
    calls = []

    def fake_speak(jobs):
        calls.append(jobs)
        for job in jobs:
            assert job.ref_wav is None or job.ref_wav.exists()
            job.output.parent.mkdir(parents=True, exist_ok=True)
            voice.sf.write(job.output, np.concatenate([tone(1), silence(0.4), tone(1)]), RATE)

    monkeypatch.setattr(voice, "speak", fake_speak)
    frames = voice.make_voices(tmp_path, shots)
    assert len(calls[0]) == 2 * voice.CANDIDATES
    assert all(timing.is_valid_frame_count(count) for count in frames.values())

    voice.make_voices(tmp_path, shots)
    assert calls[1] == [], "a second run must reuse the finished files"


def test_a_job_needs_exactly_one_voice_source(tmp_path):
    for extra in ({}, {"voice_caption": "x", "ref_wav": tmp_path / "x.wav"}):
        with pytest.raises(ValueError, match="either"):
            SpeechJob(text="x", output=tmp_path / "o.wav", seed=1, style_caption="s", **extra)
