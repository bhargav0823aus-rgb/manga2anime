"""Limited animation: move a few drawings like cut-out puppets, with no video model.

A scene is a stack of layers (background, people) seen through a camera. Mouths and eyes
are small drawings pasted onto a face. ``mouth.py`` decides which mouth each frame needs.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga2anime.rights import ProjectRights

SRC_W, SRC_H = 1280, 704
W, H, FPS, RATE = 1280, 720, 24, 48000
Oval = tuple[float, float, float, float]


def smooth(low: float, high: float, x):
    """0 below ``low``, 1 above ``high`` and a soft curve between."""
    t = np.clip((np.asarray(x, dtype=np.float32) - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def ease_out(t: float) -> float:
    return 1 - (1 - min(max(t, 0.0), 1.0)) ** 3


def nod(frame: float, start: float, length: float, size: float) -> float:
    """A single small movement: out and back."""
    t = (frame - start) / length
    return size * float(np.sin(np.pi * t)) if 0 < t < 1 else 0.0


# Drawings


@cache
def picture(path: Path, size: int | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if size and image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255


def oval(size: int, spec: Oval, grow: float = 1.0) -> np.ndarray:
    """1 inside an oval, fading to 0 at its edge. ``spec`` is centre x, y and radius x, y."""
    cx, cy, rx, ry = spec
    y, x = np.mgrid[0:size, 0:size] / size
    return 1 - smooth(0.82, 1.0, np.hypot((x - cx) / (rx * grow), (y - cy) / (ry * grow)))


def solidity(green: np.ndarray) -> np.ndarray:
    """How solid each pixel is in a green-screen picture. Green leaves stay solid."""
    excess = green[..., 1] - np.maximum(green[..., 0], green[..., 2])
    solid = 1 - smooth(0.06, 0.45, excess) * smooth(0.50, 0.80, green[..., 1])
    # Soften the staircase edge, then pull it in slightly so no green rim shows.
    return smooth(0.18, 0.92, cv2.GaussianBlur(solid, (0, 0), 1.1))


def without_spill(rgb: np.ndarray) -> np.ndarray:
    """Remove the green tint that a green screen leaves on outlines."""
    result = rgb.copy()
    result[..., 1] = np.minimum(rgb[..., 1], np.maximum(rgb[..., 0], rgb[..., 2]))
    return result


@dataclass(frozen=True)
class Face:
    """Where a face sits in the picture, and where its parts sit in the face."""

    box: tuple[int, int, int, int]
    parts: dict[str, list[Oval]] = field(hash=False)
    on_green: bool = False


def paste(rgb: np.ndarray, alpha: np.ndarray, face: Face, part: str, drawing: Path) -> None:
    """Paste a mouth or a pair of eyes, matching the colours around it.

    Drawings made on green also replace the outline, which matters for side views.
    """
    left, top, right, bottom = face.box
    size = right - left
    base, solid = rgb[top:bottom, left:right], alpha[top:bottom, left:right]
    new = picture(drawing, size)
    new_solid = solidity(new) if face.on_green else None
    if face.on_green:
        new = without_spill(new)
    for spec in face.parts[part]:
        mask = oval(size, spec)
        ring = (oval(size, spec, 1.25) > 0.5) & (mask < 0.02) & (solid > 0.98)
        if new_solid is not None:
            ring &= new_solid > 0.98
        shift = np.median(base[ring] - new[ring], axis=0) if ring.any() else 0
        base += mask[..., None] * (np.clip(new + shift, 0, 1) - base)
        if new_solid is not None:
            solid += mask * (new_solid - solid)


def layer(rgb: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    """Pack a picture for compositing, with its transparency multiplied in."""
    if alpha is None:
        return rgb.astype(np.float32)
    return np.dstack([rgb * alpha[..., None], alpha]).astype(np.float32)


def over(back: np.ndarray, front: np.ndarray) -> np.ndarray:
    return back * (1 - front[..., 3:]) + front[..., :3]


# Camera and movement


@dataclass(frozen=True)
class Camera:
    """What the viewer sees: a point in the picture and how much it is enlarged."""

    x: float = SRC_W / 2
    y: float = SRC_H / 2
    zoom: float = 1.04

    def far(self, depth: float) -> Camera:
        """The same view for something further away, which moves less."""
        return Camera(
            SRC_W / 2 + (self.x - SRC_W / 2) * depth,
            SRC_H / 2 + (self.y - SRC_H / 2) * depth,
            1.04 + (self.zoom - 1.04) * depth,
        )


def look(source: np.ndarray, camera: Camera, dx: float = 0, dy: float = 0) -> np.ndarray:
    """See a layer through the camera. Positions are not rounded, so moves stay smooth."""
    zoom = max(camera.zoom, W / SRC_W, H / SRC_H)
    x = min(max(camera.x, W / 2 / zoom), SRC_W - W / 2 / zoom)
    y = min(max(camera.y, H / 2 / zoom), SRC_H - H / 2 / zoom)
    matrix = np.array([[zoom, 0, W / 2 - x * zoom + dx], [0, zoom, H / 2 - y * zoom + dy]])
    border = cv2.BORDER_CONSTANT if source.shape[2] == 4 else cv2.BORDER_REPLICATE
    moved = cv2.warpAffine(source, matrix, (W, H), flags=cv2.INTER_CUBIC, borderMode=border)
    return np.clip(moved, 0, 1)


def sway(source: np.ndarray, frame: float, size: float, top: float, bottom: float) -> np.ndarray:
    """A light breeze: hair and cloth move more the lower they hang below ``top``."""
    height, width = source.shape[:2]
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    amount = size * smooth(top, bottom, y) * np.sin(2 * np.pi * (frame / (FPS * 3.2) - y / 620))
    return cv2.remap(source, x - amount.astype(np.float32), y, cv2.INTER_LINEAR)


def glow(frame: np.ndarray, strength: float = 0.08) -> np.ndarray:
    """Let bright areas bleed a little, like sunlight on film."""
    # A blur this wide looks the same when made at quarter size, and is far quicker.
    small = cv2.resize(np.clip(frame - 0.62, 0, 1), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    halo = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.5), (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(frame + strength * halo, 0, 1)


@cache
def focus_lines(seed: int, cx: float, cy: float, clear: float = 230) -> np.ndarray:
    """Manga-style lines that rush towards a point, leaving its surroundings clear."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    angle, radius = np.arctan2(y - cy, x - cx), np.hypot((x - cx) / 1.25, y - cy)
    result = np.zeros((H, W), np.float32)
    for _ in range(150):
        off = np.abs(np.angle(np.exp(1j * (angle - rng.uniform(-np.pi, np.pi)))))
        start = rng.uniform(clear, clear + 190)
        line = np.clip(1 - off / rng.uniform(0.004, 0.018), 0, 1) * smooth(start, start + 170, radius)
        result = np.maximum(result, line * rng.uniform(0.45, 1.0))
    return result


class Petals:
    """Flower petals drifting through the scene at different distances."""

    def __init__(self, count: int, seed: int, colours: Sequence[tuple[float, float, float]]):
        rng = np.random.default_rng(seed)
        self.start = rng.uniform((-0.1, -0.1), (1.1, 1.1), (count, 2))
        self.near = rng.uniform(0.35, 1.0, count)
        self.spin, self.phase = rng.uniform(1.5, 4.0, count), rng.uniform(0, 2 * np.pi, count)
        self.colour = [colours[i] for i in rng.integers(len(colours), size=count)]

    def draw(self, frame: np.ndarray, t: float, amount: float = 1.0) -> np.ndarray:
        frame = frame.copy()
        for i, near in enumerate(self.near):
            x = (self.start[i, 0] - 0.055 * near * t + 0.012 * np.sin(1.3 * t + self.phase[i]) + 0.1) % 1.2 - 0.1
            y = (self.start[i, 1] + 0.075 * near * t + 0.1) % 1.2 - 0.1
            turn = self.phase[i] + self.spin[i] * t
            size = (4 + 9 * near, (2 + 5 * near) * (0.35 + 0.65 * abs(np.cos(turn))))
            # Only the small square around the petal is touched.
            left, top = int(x * W) - 16, int(y * H) - 16
            spot = frame[max(top, 0) : top + 32, max(left, 0) : left + 32]
            if amount <= 0 or left < 0 or top < 0 or spot.shape[:2] != (32, 32):
                continue
            petal = np.zeros((32, 32), np.float32)
            middle = (x * W - left, y * H - top)
            cv2.ellipse(petal, (middle, size, np.degrees(turn * 0.6) % 360), 1.0, -1, cv2.LINE_AA)
            cover = cv2.GaussianBlur(petal, (0, 0), 0.9)[..., None] * 0.9 * amount
            spot += cover * (np.array(self.colour[i], np.float32) - spot)
        return frame


def blink(track: list, start: int, hold: int = 3, closed: str = "blink", half: str | None = None) -> None:
    """Close the eyes for a moment. ``half`` softens it with an in-between drawing."""
    names = [half, *[closed] * hold, half] if half else [closed] * (hold + 1)
    for offset, name in enumerate(names):
        if 0 <= start + offset < len(track):
            track[start + offset] = name


# Text


@cache
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)


@cache
def lettering(
    text: str, face: str, size: int, colour: str, outline: str, thick: int, *, place: tuple[float, float]
) -> np.ndarray:
    """Outlined text as a full-frame layer, centred on ``place``. Lines split at newlines."""
    image = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(image).multiline_text(
        (place[0] * W, place[1] * H), text, font=font(face, size), fill=colour, stroke_width=thick,
        stroke_fill=outline, anchor="mm", align="center", spacing=size * 0.25,
    )
    pixels = np.asarray(image, np.float32) / 255
    return layer(pixels[..., :3], pixels[..., 3])


# Sound


def noise(seconds: float, low: float, high: float, seed: int) -> np.ndarray:
    count = round(seconds * RATE)
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(count))
    pitch = np.fft.rfftfreq(count, 1 / RATE)
    result = np.fft.irfft(spectrum * ((pitch > low) & (pitch < high)), count)
    return result / np.abs(result).max()


def echo(voice: np.ndarray, length: float, amount: float) -> np.ndarray:
    """Place a voice in a space. Longer and stronger sounds like an inner thought."""
    count = round(length * 4 * RATE)
    tail = noise(length * 4, 150, 3800, 3) * np.exp(-np.arange(count) / (length * RATE))
    tail /= np.sqrt((tail**2).sum())
    size = len(voice) + count
    return voice + amount * np.fft.irfft(np.fft.rfft(voice, size) * np.fft.rfft(tail, size), size)[: len(voice)]


def thump(strength: float = 1.0) -> np.ndarray:
    """One half of a heartbeat."""
    t = np.arange(round(0.32 * RATE)) / RATE
    return strength * np.sin(2 * np.pi * (52 * t + 1.6 * (1 - np.exp(-t * 30)))) * np.exp(-t / 0.075)


def rush(seconds: float = 0.42) -> np.ndarray:
    """Air moving past, for a fast camera move."""
    t = np.linspace(0, 1, round(seconds * RATE))
    return noise(seconds, 350, 5200, 2)[: len(t)] * np.sin(np.pi * t) ** 2


def bell(pitch: float, seconds: float = 1.6) -> np.ndarray:
    """A soft music-box note."""
    t = np.arange(round(seconds * RATE)) / RATE
    tones = ((1, 1.0, 0.55), (2.0, 0.35, 0.35), (3.01, 0.18, 0.2), (5.4, 0.06, 0.08))
    note = sum(a * np.sin(2 * np.pi * pitch * k * t) * np.exp(-t / d) for k, a, d in tones)
    return note * np.minimum(t / 0.004, 1)


class Mix:
    """A mono soundtrack that sounds are added to at given times."""

    def __init__(self, seconds: float):
        self.audio = np.zeros(round(seconds * RATE))

    def add(self, sound: np.ndarray, at: float, gain: float = 1.0) -> None:
        start = round(at * RATE)
        if start < 0:
            sound, start = sound[-start:], 0
        end = min(start + len(sound), len(self.audio))
        if end > start:
            self.audio[start:end] += gain * sound[: end - start]

    def finished(self) -> np.ndarray:
        return (self.audio / max(np.abs(self.audio).max(), 1e-9) * 0.9).astype(np.float32)


# Output


def write_video(
    output: Path, frames: Iterable[np.ndarray], soundtrack: np.ndarray, rights: ProjectRights
) -> int:
    """Encode the video. Private tests are stamped here, so no scene can leave it out."""
    import tempfile

    import soundfile as sf

    stamp = rights.stamp and lettering(
        rights.stamp, "arialbd.ttf", 17, "#ffffff", "#000000", 2, place=(0.5, 0.027)
    )
    # Pure silence has no loudness to adjust, and ffmpeg fails if asked to.
    audible = np.abs(soundtrack).max(initial=0) > 1e-4
    level = ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"] if audible else []
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory() as folder:
        sound = Path(folder) / "sound.wav"
        sf.write(sound, soundtrack, RATE)
        encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(sound),
             "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
             *level, "-ar", str(RATE), "-c:a", "aac", "-b:a", "192k",
             "-metadata", f"copyright={rights.credit}",
             "-metadata", f"comment=AI-generated animation. {rights.stamp or ''}".strip(),
             "-movflags", "+faststart", "-shortest", str(output)],
            stdin=subprocess.PIPE,
        )
        for frame in frames:
            if stamp is not None:
                frame = over(frame, stamp * 0.75)
            encoder.stdin.write((np.clip(frame, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
            count += 1
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg could not write the video.")
    return count
