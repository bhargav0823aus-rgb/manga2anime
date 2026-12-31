"""Render a short scene from two Phase 0 shots with limited animation and no video model.

Drawings come from projects/phase0/rig (made with FLUX.2 klein 4B), voices from
projects/phase0/voices. Every sound effect is generated, so nothing needs a licence.

Usage: python tools/demo_scene.py OUTPUT.mp4 [--voices DEKUNE SAITO]
"""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path

import numpy as np

from manga2anime.rights import REPO_ROOT, require_model, require_project
from manga2anime.schema import load_shots
from manga2anime.stages import limited as fx
from manga2anime.stages.limited import FPS, RATE, SRC_H, SRC_W, Camera, Face, H, W
from manga2anime.stages.mouth import find_phrases, mouth_track
from manga2anime.stages.voice import read_mono, shot_voice_path

PROJECT = REPO_ROOT / "projects" / "phase0"
RIG = PROJECT / "rig"
CARD_SECONDS = 2.5
FACES = {
    "saito": Face((355, 70, 915, 630), {
        "mouth": [(0.50, 0.742, 0.188, 0.158)],
        "eyes": [(0.303, 0.318, 0.150, 0.085), (0.697, 0.309, 0.150, 0.085)]}),
    "dekune": Face((695, 50, 1175, 530), {
        "mouth": [(0.46, 0.673, 0.188, 0.150)],
        "eyes": [(0.333, 0.288, 0.130, 0.080), (0.682, 0.267, 0.130, 0.080)]}),
    "saito_far": Face((70, 260, 430, 620), {
        "eyes": [(0.303, 0.364, 0.150, 0.090), (0.703, 0.339, 0.150, 0.090)]}),
}


class Puppets:
    """The people in one shot, with changeable mouths and eyes."""

    def __init__(self, shot: str, keyframe: str):
        self.base = fx.picture(PROJECT / "keyframes" / keyframe)
        self.alpha = fx.solidity(fx.picture(RIG / f"{shot}_green.png"))
        self.plate = fx.layer(fx.picture(RIG / f"{shot}_plate.png"))

    @cache
    def side(self, first: int, last: int, *changes: tuple[str, str, str | None]) -> np.ndarray:
        """The part of the picture between two columns, as its own layer."""
        rgb, alpha = self.base.copy(), self.alpha.copy()
        for face, part, drawing in changes:
            if drawing:
                fx.paste(rgb, alpha, FACES[face], part, RIG / f"{face}_{drawing}.png")
        alpha[:, :first] = 0
        alpha[:, last:] = 0
        return fx.layer(rgb, alpha)


def shot_two(voice: np.ndarray, text: str):
    """Dekune scolds Saito. Only Dekune's mouth moves."""
    people = Puppets("shot2", "shot2_twoshot__flux2-klein-4b__2.png")
    split = 625
    phrases, mouths = find_phrases(text, voice, RATE), mouth_track(text, voice, RATE)
    total = len(mouths)
    scold = round(phrases[2].start * FPS)
    eyes, far = [None] * total, [None] * total
    for track, start in (
        (eyes, round(phrases[0].end * FPS) + 1), (eyes, scold - 9),
        (far, round(phrases[1].start * FPS) + 14), (far, scold + 5), (far, scold + 13),
    ):
        fx.blink(track, start, half="half")
    for i in range(total):
        k = float(fx.smooth(0, 1, i / (total - 1)))
        camera = Camera(640 + 45 * k, 350, 1.045 + 0.055 * k)
        frame = fx.look(people.plate, camera.far(0.45))
        saito = people.side(0, split, ("saito_far", "eyes", far[i]))
        dekune = people.side(split, SRC_W, ("dekune", "mouth", mouths[i]), ("dekune", "eyes", eyes[i]))
        frame = fx.over(frame, fx.look(saito, camera, dy=fx.nod(i, scold + 3, 14, 5)))
        dy = fx.nod(i, round(phrases[1].start * FPS), 16, 3) + fx.nod(i, scold - 1, 12, 5)
        yield fx.over(frame, fx.look(dekune, camera, dy=dy))


def shot_one(voice: np.ndarray, text: str):
    """Saito gathers himself in the pause, then shouts."""
    people = Puppets("shot1", "shot1_closeup__flux2-klein-4b__0.png")
    phrases = find_phrases(text, voice, RATE)
    mouths = mouth_track(text, voice, RATE, shouted=frozenset({3}))
    total = len(mouths)
    shout, calm = round(phrases[2].start * FPS) - 1, round(phrases[1].end * FPS)
    eyes = [None] * total
    fx.blink(eyes, round(phrases[0].end * FPS) + 3, half="half")
    fx.blink(eyes, calm + 5, hold=shout - calm - 8, half="half")
    rng = np.random.default_rng(5)
    for i in range(total):
        punch = fx.ease_out((i - shout) / 6)
        drift = max(i - shout, 0) / max(total - shout, 1)
        camera = Camera(638, SRC_H / 2 - 25 * punch, 1.04 + 0.03 * min(i / shout, 1) + 0.13 * punch + 0.035 * drift)
        shake = 6 * max(0.0, 1 - (i - shout) / 7) if i >= shout else 0
        dx, dy = rng.uniform(-shake, shake, 2) if shake else (0.0, 0.0)
        bowed = float(fx.smooth(calm + 3, calm + 13, i)) * (1 - fx.ease_out((i - shout + 2) / 5))
        frame = fx.look(people.plate, camera.far(0.4), dx / 2, dy / 2)
        if punch:
            lines = fx.focus_lines(i // 2 % 4, W / 2, H * 0.47)[..., None] * punch
            dark = frame * 0.42 + np.array([0.05, 0.11, 0.24], np.float32) * 0.58
            frame = frame + (dark - frame) * 0.85 * punch
            frame = frame + (np.array([0.90, 0.96, 1.0], np.float32) - frame) * 0.85 * lines
        saito = people.side(0, SRC_W, ("saito", "mouth", mouths[i]), ("saito", "eyes", eyes[i]))
        yield fx.over(frame, fx.look(saito, camera, dx, dy + 7 * bowed))


def end_card(credit: str):
    background = np.ones((H, W, 3), np.float32) * np.array([0.063, 0.067, 0.078], np.float32)
    texts = [
        fx.lettering(credit, "YuGothM.ttc", 36, "#f2f2ee", "#f2f2ee", 0, place=(0.5, 0.45)),
        fx.lettering("AI-generated test animation", "YuGothM.ttc", 22, "#a4a7ad", "#a4a7ad", 0, place=(0.5, 0.56)),
    ]
    total = round(CARD_SECONDS * FPS)
    for i in range(total):
        show = float(fx.smooth(0, 8, i) * (1 - fx.smooth(total - 8, total - 1, i)))
        yield fx.over(fx.over(background, texts[0]), texts[1]) * show


def soundtrack(first: np.ndarray, second: np.ndarray, pause: tuple[float, float], shout: float):
    offset = len(first) / RATE
    mix = fx.Mix(offset + len(second) / RATE + CARD_SECONDS)
    mix.add(fx.echo(np.concatenate([first, second]).astype(np.float64), 0.11, 0.16), 0)
    mix.add(fx.noise(len(mix.audio) / RATE - 0.8, 60, 420, 1), 0, 0.010)
    for beat in (0.34, 0.74):
        at = offset + pause[0] + (pause[1] - pause[0]) * beat
        mix.add(fx.thump(0.26), at)
        mix.add(fx.thump(0.17), at + 0.19)
    mix.add(fx.rush(), offset + shout - 0.24, 0.13)
    return mix.finished()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--voices", type=int, nargs=2, default=(0, 0), metavar=("DEKUNE", "SAITO"))
    args = parser.parse_args()
    rights = require_project(PROJECT)
    require_model("flux2-klein-4b")
    require_model("irodori-tts-v5-small")

    shots = load_shots(PROJECT / "shots.yaml")
    two, one = shots.get("shot2_twoshot").line, shots.get("shot1_closeup").line
    voice_two, rate = read_mono(shot_voice_path(PROJECT, "shot2_twoshot", args.voices[0]))
    voice_one, _ = read_mono(shot_voice_path(PROJECT, "shot1_closeup", args.voices[1]))
    if rate != RATE:
        raise ValueError(f"Expected {RATE} Hz voices, got {rate}.")
    said = find_phrases(one.text, voice_one, RATE)
    sound = soundtrack(voice_two, voice_one, (said[1].end, said[2].start), said[2].start)

    def frames():
        yield from shot_two(voice_two, two.text)
        yield from shot_one(voice_one, one.text)
        yield from end_card(rights.credit)

    count = fx.write_video(args.output, frames(), sound, rights)
    print(f"{args.output}: {count} frames, {count / FPS:.1f} s")


if __name__ == "__main__":
    main()
