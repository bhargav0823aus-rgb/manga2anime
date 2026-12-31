import pytest

pytest.importorskip("fugashi")
from manga2anime.stages.voice_check import VoiceReport, error_rate, pronunciation


@pytest.mark.parametrize(("written", "other"), [
    ("ぼくが、かならず助けます！", "僕が必ずたすけます。"),
    ("おまえ、また寝てないのか。", "お前また寝てないのか"),
    ("ばかだな、倒れるぞ。", "バカだな、たおれるぞ"),
    ("おはようございます", "お早うございます"),
])
def test_spelling_differences_are_not_errors(written, other):
    assert pronunciation(written) == pronunciation(other)
    assert error_rate(written, other) == 0


def test_wrong_words_are_errors():
    assert error_rate("ばかだな", "ばかだね") == pytest.approx(1 / 4)
    assert error_rate("助けます", "") == 1


def test_clip_needs_the_right_words_and_a_pause():
    good = {"clip": "c", "heard": "h"}
    assert VoiceReport(**good, error=0.0, pause=0.4).passed
    assert not VoiceReport(**good, error=0.2, pause=0.4).passed
    assert not VoiceReport(**good, error=0.0, pause=0.1).passed
