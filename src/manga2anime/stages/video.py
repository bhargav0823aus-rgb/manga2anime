"""Animate the approved keyframes, driven by the approved voices."""

from __future__ import annotations

import json
import time
from pathlib import Path

from manga2anime import timing
from manga2anime.approvals import load_approvals, require_choices, take_name
from manga2anime.backends.comfy import ComfyClient, fill, load_workflow
from manga2anime.rights import require_model
from manga2anime.schema import Shot, ShotList
from manga2anime.stages.keyframe import HEIGHT, WIDTH
from manga2anime.stages.voice import read_mono, shot_voice_path

MODEL_NAME = "ltx-2.5-distilled"
# The int8 files are about 40 GB together and fit a 32 GB card with some help from RAM.
MODEL_FILES = {
    "transformer": "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    "text_encoder": "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
    "video_vae": "ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "ltx-2.5-audio-vae-bf16.safetensors",
    "upscaler": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}
# A user reported that plain euler, not euler_ancestral, was part of making lip sync work.
SAMPLER = "euler"


def take_path(project_dir: Path, shot_id: str, seed: int) -> Path:
    return Path(project_dir) / "takes" / f"{take_name(shot_id, seed)}.mp4"


def shot_frames(project_dir: Path, shot: Shot, voice: Path | None) -> int:
    if voice is None:
        return timing.snap_frames(shot.seconds)
    audio, rate = read_mono(voice)
    frames = round(len(audio) / rate * timing.FPS)
    if not timing.is_valid_frame_count(frames):
        raise ValueError(f"{voice.name} is not cut to a whole shot. Run the voices step again.")
    return frames


def make_takes(
    project_dir: Path, shots: ShotList, client: ComfyClient, *, redo: bool = False
) -> list[Path]:
    """Render every shot once per seed. Finished takes are kept, so a rerun resumes."""
    require_model(MODEL_NAME)
    project_dir = Path(project_dir)
    approvals = load_approvals(project_dir)
    require_choices(shots, approvals)

    made = []
    for shot in shots.shots:
        seeds = [s for s in shots.seeds if redo or not take_path(project_dir, shot.id, s).exists()]
        if not seeds:
            continue
        # voice_over shots keep their mouths shut: they render like silent shots and get
        # their voice in the edit, which is built in Phase 1.
        if shot.kind == "voice_over":
            raise NotImplementedError(f"{shot.id}: voice-over shots arrive in Phase 1.")
        voice = None
        if shot.line:
            voice = shot_voice_path(project_dir, shot.id, approvals.voices[shot.line.speaker])
        frames = shot_frames(project_dir, shot, voice)
        workflow_name = "ltx25_voice" if voice else "ltx25_action"
        values = {
            **MODEL_FILES,
            "keyframe": client.upload(project_dir / "keyframes" / approvals.keyframes[shot.id]),
            "prompt": " ".join(shot.video_prompt.split()),
            "frames": frames,
            "fps": timing.FPS,
            "half_width": WIDTH // 2,
            "half_height": HEIGHT // 2,
            "sampler": SAMPLER,
        }
        if voice:
            values["voice"] = client.upload(voice)
            values["seconds"] = timing.frames_to_seconds(frames)

        for seed in seeds:
            path = take_path(project_dir, shot.id, seed)
            workflow = fill(
                load_workflow(workflow_name),
                **values,
                seed=seed,
                output=f"manga2anime/{path.stem}",
            )
            started = time.monotonic()
            client.run(workflow, "save", path)
            elapsed = time.monotonic() - started
            record = {
                "shot": shot.id,
                "seed": seed,
                "frames": frames,
                "render_seconds": round(elapsed, 1),
                "model": MODEL_NAME,
                "workflow": workflow_name,
                "settings": {k: v for k, v in values.items() if k not in MODEL_FILES},
                "keyframe": approvals.keyframes[shot.id],
                "voice": voice.name if voice else None,
            }
            path.with_suffix(".json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"made {path.name} in {elapsed:.0f} s", flush=True)
            made.append(path)
    return made
