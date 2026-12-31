"""Run Irodori-TTS in its own environment."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from manga2anime.rights import REPO_ROOT, require_model

MODEL_NAME = "irodori-tts-v5-small"
IRODORI_DIR = REPO_ROOT / "external" / "Irodori-TTS"
CHECKPOINT = REPO_ROOT / "external" / "weights" / "irodori-v5-small" / "model.safetensors"
WORKER = REPO_ROOT / "tools" / "irodori_worker.py"


class VoiceError(RuntimeError):
    """The voice model could not run."""


@dataclass(frozen=True)
class SpeechJob:
    text: str
    output: Path
    seed: int
    style_caption: str
    voice_caption: str | None = None
    ref_wav: Path | None = None

    def __post_init__(self) -> None:
        if (self.voice_caption is None) == (self.ref_wav is None):
            raise ValueError("Give either a voice description or a voice sample, not both.")


def python_path() -> Path:
    windows = IRODORI_DIR / ".venv" / "Scripts" / "python.exe"
    return windows if windows.exists() else IRODORI_DIR / ".venv" / "bin" / "python"


def speak(jobs: list[SpeechJob]) -> None:
    """Generate every line in one model load."""
    if not jobs:
        return
    require_model(MODEL_NAME)
    for path in (python_path(), CHECKPOINT):
        if not path.exists():
            raise VoiceError(f"Missing {path}. See README.md to install the voice model.")
    for job in jobs:
        job.output.parent.mkdir(parents=True, exist_ok=True)

    payload = [
        {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(job).items()
            if value is not None
        }
        for job in jobs
    ]
    with tempfile.TemporaryDirectory() as folder:
        jobs_file = Path(folder) / "jobs.json"
        jobs_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        result = subprocess.run(
            [str(python_path()), str(WORKER), str(CHECKPOINT), str(jobs_file)],
            env={**os.environ, "PYTHONPATH": str(IRODORI_DIR), "PYTHONIOENCODING": "utf-8"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
    if result.returncode:
        raise VoiceError(f"The voice model failed:\n{result.stdout[-2000:]}")
    # The libraries print a lot. Keep only the worker's own progress lines.
    print("\n".join(line for line in result.stdout.splitlines() if "s of speech in" in line))
