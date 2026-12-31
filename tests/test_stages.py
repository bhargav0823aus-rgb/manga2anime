import json

import pytest
from PIL import Image

from manga2anime import approvals as ap
from manga2anime.schema import ShotList
from manga2anime.stages import keyframe, video


def test_widescreen_panel_fills_the_frame_without_grey():
    wide = keyframe.widen(Image.new("RGB", (1055, 580), "white"))
    assert wide.size == (keyframe.WIDTH, keyframe.HEIGHT)
    assert wide.getpixel((0, 0)) == wide.getpixel((1279, 703)) == (255, 255, 255)


@pytest.mark.parametrize(("place_x", "left_is_grey", "right_is_grey"), [(0, False, True), (0.5, True, True), (1, True, False)])
def test_tall_panel_keeps_its_shape_and_position(place_x, left_is_grey, right_is_grey):
    wide = keyframe.widen(Image.new("RGB", (700, 800), "white"), place_x)
    assert (wide.getpixel((0, 300)) == keyframe.EMPTY) is left_is_grey
    assert (wide.getpixel((1279, 300)) == keyframe.EMPTY) is right_is_grey
    white = sum(wide.getpixel((x, 300)) == (255, 255, 255) for x in range(1280))
    assert white / keyframe.HEIGHT == pytest.approx(700 / 800, abs=0.01)


def test_prompt_includes_the_approved_look(shots):
    assert "The man: red coat." in keyframe.build_prompt(shots.get("talk"), shots)


def test_nothing_renders_before_the_choices_are_made(tmp_path, shots, client, fake):
    with pytest.raises(ap.NotApproved, match="a voice for A"):
        video.make_takes(tmp_path, shots, client)
    assert not fake.jobs and not fake.uploads


def test_each_shot_renders_once_per_seed(approved, shots, client, fake):
    made = video.make_takes(approved, shots, client)
    assert [p.name for p in made] == [
        "talk__seed1.mp4", "talk__seed2.mp4", "ride__seed1.mp4", "ride__seed2.mp4",
    ]
    talk, ride = fake.jobs[0], fake.jobs[2]
    # 0.4 + 2.5 + 0.6 seconds needs 84 frames, and the next valid length is 89.
    assert talk["empty_video"]["inputs"]["length"] == 89
    assert talk["voice_trimmed"]["inputs"]["duration"] == pytest.approx(89 / 24)
    assert talk["voice"]["inputs"]["audio"] == "talk_1.wav"
    assert ride["empty_video"]["inputs"]["length"] == 121
    assert {job["stage1_noise"]["inputs"]["noise_seed"] for job in fake.jobs[:2]} == {1, 2}
    assert talk["stage1_sampler"]["inputs"]["sampler_name"] == "euler"
    record = json.loads(made[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert record["seed"] == 1 and record["frames"] == 89


def test_rerun_only_renders_what_is_missing(approved, shots, client, fake):
    made = video.make_takes(approved, shots, client)
    made[1].unlink()
    fake.jobs.clear()
    assert [p.name for p in video.make_takes(approved, shots, client)] == ["talk__seed2.mp4"]
    assert len(fake.jobs) == 1


def verdict(shots, **states):
    answers = {}
    for shot in shots.shots:
        for seed, passed in zip(shots.seeds, states[shot.id]):
            if passed is not None:
                answers[ap.take_name(shot.id, seed)] = dict.fromkeys(ap.questions_for(shot), passed)
    return ap.phase0_result(shots, answers)


def test_one_good_clip_per_speaking_shot_is_a_go(shots):
    assert verdict(shots, talk=[False, True], ride=[None, None])[0] == "go"


def test_action_shot_cannot_block_the_decision(shots):
    decision, states = verdict(shots, talk=[True, None], ride=[False, False])
    assert (decision, states["ride"]) == ("go", "fail")


def test_no_go_only_after_every_clip_was_judged(shots):
    assert verdict(shots, talk=[False, None], ride=[True, None])[0] == "undecided"
    assert verdict(shots, talk=[False, False], ride=[True, None])[0] == "no-go"


def test_one_no_fails_a_clip(shots):
    shot = shots.get("talk")
    answers = dict.fromkeys(ap.QUESTIONS, True)
    assert ap.take_passes(shot, answers)
    assert not ap.take_passes(shot, {**answers, "look": False})
    assert not ap.take_passes(shot, {k: v for k, v in answers.items() if k != "look"})


def test_shot_list_mistakes_are_caught(shots):
    data = shots.model_dump()
    data["shots"][0]["line"]["speaker"] = "nobody"
    with pytest.raises(ValueError, match="unknown speaker"):
        ShotList(**data)
    data = shots.model_dump()
    data["shots"][1]["seconds"] = None
    with pytest.raises(ValueError, match="needs a length"):
        ShotList(**data)
