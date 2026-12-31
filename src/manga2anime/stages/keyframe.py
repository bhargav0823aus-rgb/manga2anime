"""Turn a black and white panel into a clean, coloured, widescreen first frame."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from manga2anime.backends.comfy import ComfyClient, fill, load_workflow
from manga2anime.rights import require_model
from manga2anime.schema import Shot, ShotList
from manga2anime.stages.panels import crop_panel

# LTX needs both sides divisible by 32, and by 64 because its first pass runs at half size.
WIDTH, HEIGHT = 1280, 704
# Marks the empty area that the image model has to fill in.
EMPTY = (128, 128, 128)
STYLE = "Modern TV anime style: clean ink line art, flat cel shading, soft shadows, natural colours."

WORKFLOWS = {
    "flux2-klein-4b": "keyframe_flux2_klein",
    "qwen-image-edit-2511": "keyframe_qwen_edit",
}


def widen(panel: Image.Image, place_x: float = 0.5) -> Image.Image:
    """Fit a panel inside the widescreen frame without stretching or cutting it."""
    scale = min(WIDTH / panel.width, HEIGHT / panel.height)
    size = (min(round(panel.width * scale), WIDTH), min(round(panel.height * scale), HEIGHT))
    # A sliver of grey would only confuse the image model, so close tiny gaps.
    if WIDTH - size[0] <= 8 and HEIGHT - size[1] <= 8:
        size = (WIDTH, HEIGHT)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), EMPTY)
    canvas.paste(
        panel.resize(size, Image.Resampling.LANCZOS),
        (round((WIDTH - size[0]) * place_x), (HEIGHT - size[1]) // 2),
    )
    return canvas


def build_prompt(shot: Shot, shots: ShotList) -> str:
    looks = [f"{where[0].upper()}{where[1:]}: {shots.characters[who].look}." for who, where in shot.cast.items()]
    return "\n".join([" ".join(shot.keyframe_prompt.split()), *looks, STYLE])


def keyframe_path(project_dir: Path, shot_id: str, model: str, candidate: int) -> Path:
    return Path(project_dir) / "keyframes" / f"{shot_id}__{model}__{candidate}.png"


def make_keyframes(
    project_dir: Path,
    shots: ShotList,
    client: ComfyClient,
    *,
    model: str = "flux2-klein-4b",
    count: int = 3,
    redo: bool = False,
    text_encoder: str = "qwen_3_4b_fp4_flux2.safetensors",
) -> list[Path]:
    require_model(model)
    workflow = load_workflow(WORKFLOWS[model])
    made = []
    for shot in shots.shots:
        wanted = [
            (candidate, path)
            for candidate in range(count)
            if redo or not (path := keyframe_path(project_dir, shot.id, model, candidate)).exists()
        ]
        if not wanted:
            continue
        canvas_path = Path(project_dir) / "panels" / f"{shot.id}_wide.png"
        canvas_path.parent.mkdir(parents=True, exist_ok=True)
        widen(crop_panel(project_dir, shot.panel), shot.panel.place_x).save(canvas_path)
        uploaded = client.upload(canvas_path)
        for candidate, _ in wanted:
            path = keyframe_path(project_dir, shot.id, model, candidate)
            values = {
                "panel": uploaded,
                "prompt": build_prompt(shot, shots),
                "seed": 100 + candidate,
                "output": f"manga2anime/{path.stem}",
            }
            if model == "flux2-klein-4b":
                values |= {"width": WIDTH, "height": HEIGHT, "text_encoder": text_encoder}
            client.run(fill(workflow, **values), "save", path)
            print(f"made {path.name}", flush=True)
            made.append(path)
    return made
