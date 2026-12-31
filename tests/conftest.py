"""A pretend ComfyUI server and a tiny project, so tests need no GPU, model or manga."""

import json
import re

import httpx
import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from manga2anime import approvals as ap
from manga2anime.backends.comfy import ComfyClient
from manga2anime.schema import ShotList
from manga2anime.stages import voice

RATE = 48000


class FakeComfy:
    """Answers like ComfyUI. Set ``fail_with`` to make jobs fail while running."""

    def __init__(self):
        self.jobs = []
        self.uploads = {}
        self.fail_with = None
        self.pending_polls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/system_stats":
            device = {"name": "Fake GPU", "vram_total": 32 * 2**30}
            return httpx.Response(200, json={"system": {"comfyui_version": "1"}, "devices": [device]})
        if path == "/upload/image":
            body = request.read()
            name = re.search(rb'name="image"; filename="([^"]+)"', body)[1].decode()
            self.uploads[name] = body
            return httpx.Response(200, json={"name": name, "subfolder": "", "type": "input"})
        if path == "/prompt":
            self.jobs.append(json.loads(request.read())["prompt"])
            return httpx.Response(200, json={"prompt_id": str(len(self.jobs))})
        if path.startswith("/history/"):
            if self.pending_polls:
                self.pending_polls -= 1
                return httpx.Response(200, json={})
            number = path.rsplit("/", 1)[1]
            if self.fail_with:
                message = {"node_type": "UNETLoader", "exception_message": self.fail_with}
                status = {"status_str": "error", "completed": False, "messages": [["execution_error", message]]}
                return httpx.Response(200, json={number: {"status": status, "outputs": {}}})
            saved = {"filename": f"out{number}.bin", "subfolder": "manga2anime", "type": "output"}
            status = {"status_str": "success", "completed": True}
            return httpx.Response(200, json={number: {"status": status, "outputs": {"save": {"images": [saved], "animated": [True]}}}})
        if path == "/view":
            return httpx.Response(200, content=b"file:" + request.url.params["filename"].encode())
        return httpx.Response(404)


@pytest.fixture
def fake():
    return FakeComfy()


@pytest.fixture
def client(fake):
    with ComfyClient("http://comfy.test", transport=httpx.MockTransport(fake)) as made:
        yield made


@pytest.fixture
def shots():
    panel = {"pdf": "source/x.pdf", "page": 0, "box": [0, 0, 1, 1]}
    line = {"speaker": "a", "text": "まだ。", "tagged_text": "[calm]まだ。", "style": "s", "meaning": "Not yet."}
    return ShotList(
        characters={"a": {"name": "A", "look": "red coat", "voice": "v", "voice_style": "s", "voice_seed": 5}},
        seeds=[1, 2],
        shots=[
            {"id": "talk", "title": "Talking", "kind": "on_screen", "panel": panel, "cast": {"a": "the man"}, "line": line,
             "keyframe_prompt": "Colour it.", "video_prompt": "He speaks."},
            {"id": "ride", "title": "Riding", "kind": "action", "panel": panel, "seconds": 5,
             "keyframe_prompt": "Colour it.", "video_prompt": "He rides."},
        ],
    )


def tone(seconds: float, rate: int = RATE) -> np.ndarray:
    return (0.5 * np.sin(2 * np.pi * 220 * np.arange(round(seconds * rate)) / rate)).astype(np.float32)


def silence(seconds: float, rate: int = RATE) -> np.ndarray:
    return np.zeros(round(seconds * rate), dtype=np.float32)


@pytest.fixture
def approved(tmp_path, shots):
    """A project in which every choice has been made."""
    fitted, _ = voice.fit_to_shot(np.concatenate([tone(1), silence(0.5), tone(1)]), RATE)
    path = voice.shot_voice_path(tmp_path, "talk", 1)
    path.parent.mkdir(parents=True)
    sf.write(path, fitted, RATE, subtype="PCM_16")
    (tmp_path / "keyframes").mkdir()
    for name in ("talk__m__0.png", "ride__m__0.png"):
        Image.new("RGB", (64, 64)).save(tmp_path / "keyframes" / name)
    ap.save_approvals(
        tmp_path,
        ap.Approvals(voices={"a": 1}, keyframes={"talk": "talk__m__0.png", "ride": "ride__m__0.png"}),
    )
    return tmp_path
