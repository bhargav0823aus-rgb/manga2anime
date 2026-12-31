import numpy as np
import pytest
from conftest import RATE, silence, tone

pytest.importorskip("fugashi")
from manga2anime.stages import mouth


def test_every_japanese_sound_has_a_mouth():
    kana = {chr(c) for c in range(ord("ァ"), ord("ヴ") + 1)} - set("ヮヰヱヵヶ")
    assert not kana - mouth.SHAPE_OF.keys()


def test_small_kana_join_the_sound_before():
    assert mouth.split_morae("きゃっと") == ("キャ", "ッ", "ト")


def test_phrases_are_found_at_the_longest_silences():
    # The short dip inside the second phrase must not count as a break.
    audio = np.concatenate([silence(0.4), tone(0.4), silence(0.3), tone(0.4), silence(0.05), tone(0.4), silence(0.6)])
    phrases = mouth.find_phrases("まだ、あきらめません。", audio, RATE)
    assert [p.start for p in phrases] == pytest.approx([0.4, 1.1], abs=0.02)
    assert [p.end for p in phrases] == pytest.approx([0.8, 1.95], abs=0.02)


def test_mouth_is_shut_in_silence_and_moves_in_speech():
    audio = np.concatenate([silence(0.5), tone(0.5), silence(1.0), tone(0.5), silence(0.5)])
    track = mouth.mouth_track("あか、さた。", audio, RATE)
    assert len(track) == 72
    assert set(track[:10]) == set(track[26:44]) == set(track[62:]) == {"closed"}
    # Two beats of "a" each time: open, a one-frame flap between them, open again.
    for speech in (track[11:23], track[47:59]):
        assert speech.count("closed") == 1 and set(speech) == {"m", "closed"}


def test_lips_meet_for_m_b_and_p():
    audio = np.concatenate([silence(0.5), tone(1.0), silence(0.5)])
    track = mouth.mouth_track("おばえぼ。", audio, RATE)
    assert track[11:35].count("closed") == 2


def test_shouted_phrases_use_the_big_mouth():
    audio = np.concatenate([silence(0.4), tone(0.5), silence(0.5), tone(0.5), silence(0.4)])
    track = mouth.mouth_track("あか、さた。", audio, RATE, shouted=frozenset({1}))
    assert "a" not in track[:24] and "a" in track[24:]


def test_silent_or_mismatched_clips_are_errors():
    with pytest.raises(ValueError, match="silent"):
        mouth.find_phrases("あ。", silence(1), RATE)
