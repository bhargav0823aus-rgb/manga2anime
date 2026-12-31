import shutil
import subprocess
from datetime import date

import numpy as np
import pytest

pytest.importorskip("cv2")
from PIL import Image

from manga2anime.rights import PRIVATE_STAMP, ProjectRights
from manga2anime.stages import limited as fx


def rights(basis: str) -> ProjectRights:
    return ProjectRights(title="T", rights_holder="R", basis=basis, evidence="e", checked_on=date(2026, 12, 31),
                         allows_commercial=basis != "private_test", allows_animation=basis != "private_test", credit="C")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize(("basis", "stamped"), [("private_test", True), ("licensed", False)])
def test_private_tests_are_stamped_on_every_frame(tmp_path, basis, stamped):
    grey = np.full((fx.H, fx.W, 3), 0.4, np.float32)
    path = tmp_path / "x.mp4"
    assert fx.write_video(path, [grey] * 4, np.zeros(fx.RATE // 4, np.float32), rights(basis)) == 4
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, fx.H, fx.W)
    assert len(frames) == 4
    for frame in frames:
        assert bool(np.ptp(frame[8:32, 500:780].astype(int)) > 80) is stamped
    comment = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=comment", str(path)], capture_output=True, text=True).stdout
    assert (PRIVATE_STAMP in comment) is stamped


def test_green_screen_disappears_but_skin_and_leaves_stay():
    colours = {"screen": (0, 1, 0), "skin": (0.98, 0.85, 0.72), "leaf": (0.25, 0.45, 0.15), "black": (0.05, 0.05, 0.05)}
    solid = {name: fx.solidity(np.full((40, 40, 3), rgb, np.float32))[20, 20] for name, rgb in colours.items()}
    assert solid == pytest.approx({"screen": 0, "skin": 1, "leaf": 1, "black": 1}, abs=0.01)


def test_pasted_mouth_takes_on_the_skin_colour_around_it(tmp_path):
    skin, paler = np.array([0.90, 0.75, 0.65], np.float32), np.array([1.00, 0.85, 0.75], np.float32)
    drawing = np.ones((100, 100, 3), np.float32) * paler
    drawing[45:55, 40:60] = (0.4, 0.05, 0.05)
    Image.fromarray((drawing * 255).astype(np.uint8)).save(tmp_path / "m.png")
    rgb, alpha = np.ones((200, 200, 3), np.float32) * skin, np.ones((200, 200), np.float32)
    before = rgb.copy()
    fx.paste(rgb, alpha, fx.Face((50, 50, 150, 150), {"mouth": [(0.5, 0.5, 0.3, 0.2)]}), "mouth", tmp_path / "m.png")
    assert rgb[100, 100, 1] < 0.1, "the mouth is there"
    assert np.abs(rgb[88, 100] - skin).max() < 0.02, "the skin beside it still matches"
    outside = np.ones((200, 200), bool)
    outside[50:150, 50:150] = False
    assert np.array_equal(rgb[outside], before[outside])


def test_far_things_move_less():
    near = fx.Camera(800, 300, 1.5)
    far = near.far(0.5)
    assert 640 < far.x < near.x and 1.04 < far.zoom < near.zoom


def test_camera_never_shows_past_the_edge():
    picture = np.ones((fx.SRC_H, fx.SRC_W, 4), np.float32)
    for camera in (fx.Camera(0, 0, 1.0), fx.Camera(1280, 704, 1.2), fx.Camera(640, 352, 3)):
        assert fx.look(picture, camera)[5:-5, 5:-5].min() > 0.99


def test_sounds_outside_the_film_are_cut_not_crashed():
    mix = fx.Mix(1.0)
    for at in (-0.5, 0.8, 5.0):
        mix.add(np.ones(fx.RATE), at, 0.5)
    assert len(mix.finished()) == fx.RATE
    assert mix.audio[: fx.RATE // 2].min() == 0.5 and mix.audio[int(fx.RATE * 0.6)] == 0
