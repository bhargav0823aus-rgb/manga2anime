"""Cut the panels for each shot out of the manga PDF."""

from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from manga2anime.schema import PanelSource, ShotList


def crop_panel(project_dir: Path, source: PanelSource) -> Image.Image:
    path = Path(project_dir) / source.pdf
    if not path.is_file():
        raise FileNotFoundError(f"Manga file not found: {path}")
    document = pdfium.PdfDocument(path)
    try:
        if source.page >= len(document):
            raise IndexError(f"{path.name} has {len(document)} pages, no page {source.page}")
        page = document[source.page].render(scale=1).to_pil().convert("RGB")
    finally:
        document.close()
    left, top, right, bottom = source.box
    width, height = page.size
    return page.crop(
        (round(left * width), round(top * height), round(right * width), round(bottom * height))
    )


def export_panels(project_dir: Path, shots: ShotList) -> dict[str, Path]:
    folder = Path(project_dir) / "panels"
    folder.mkdir(parents=True, exist_ok=True)
    written = {}
    for shot in shots.shots:
        path = folder / f"{shot.id}.png"
        crop_panel(project_dir, shot.panel).save(path)
        written[shot.id] = path
    return written
