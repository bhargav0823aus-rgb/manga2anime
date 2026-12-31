"""Refuse models and manga that a commercial product has no right to use.

Two checks:

* ``require_model`` looks a model up in ``config/models.yaml``.
* ``require_project`` reads ``rights.yaml`` in a project folder, which records why
  we may adapt that manga.

A project can also be a ``private_test``: material we have no licence for, tried out on
this computer only. Nothing accepts one unless it asks for it by name, and every video
made from one is stamped (see ``PRIVATE_STAMP``).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_FILE = REPO_ROOT / "config" / "models.yaml"
RIGHTS_FILENAME = "rights.yaml"
PRIVATE_STAMP = "PRIVATE TEST - NOT FOR RELEASE"


class RightsError(RuntimeError):
    """Raised when something may not be used in this project."""


class ModelRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    source: str
    licence: str
    commercial: Literal["yes", "conditional", "no"]
    revision: str | None = None
    licence_url: str | None = None
    condition: str | None = None
    notes: str | None = None


class ProjectRights(BaseModel):
    """Why we may turn this manga into a commercial animation."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    rights_holder: str = Field(min_length=1)
    basis: Literal["owned", "licensed", "public_terms", "private_test"]
    evidence: str = Field(min_length=1, description="Contract file or URL of the terms")
    checked_on: date
    allows_commercial: bool
    allows_animation: bool
    credit: str | None = None
    restrictions: list[str] = []

    @property
    def stamp(self) -> str | None:
        """Text that must stay visible on every frame, if any."""
        return PRIVATE_STAMP if self.basis == "private_test" else None


def load_models(path: Path = MODELS_FILE) -> dict[str, ModelRecord]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: ModelRecord(**record) for name, record in raw["models"].items()}


def require_model(name: str, path: Path = MODELS_FILE) -> ModelRecord:
    """Return the record for a model, or raise if we may not use it commercially."""
    models = load_models(path)
    if name not in models:
        raise RightsError(
            f"'{name}' is not in {path.name}. Add it with its licence before using it."
        )
    record = models[name]
    if record.commercial == "no":
        raise RightsError(f"'{name}' cannot be used commercially ({record.licence}).")
    if record.commercial == "conditional" and not record.condition:
        raise RightsError(f"'{name}' is conditional, but {path.name} states no condition.")
    return record


def require_project(project_dir: Path, *, private_test: bool = False) -> ProjectRights:
    """Return the rights record for a project, or raise if it is missing or too narrow.

    ``private_test=True`` accepts only private tests, so product work and private tests
    can never be mixed up in either direction.
    """
    path = Path(project_dir) / RIGHTS_FILENAME
    if not path.is_file():
        raise RightsError(
            f"No {RIGHTS_FILENAME} in {project_dir}. Record who owns the manga and what "
            "they allow before processing it."
        )
    try:
        rights = ProjectRights(**(yaml.safe_load(path.read_text(encoding="utf-8")) or {}))
    except ValidationError as error:
        raise RightsError(f"{path} is incomplete:\n{error}") from error

    if (rights.basis == "private_test") != private_test:
        raise RightsError(
            f"'{rights.title}' is a private test and may not be used for the product."
            if rights.basis == "private_test"
            else f"'{rights.title}' is a normal project, not a private test."
        )
    if private_test:
        return rights

    missing = [
        label
        for label, allowed in (
            ("commercial use", rights.allows_commercial),
            ("animation", rights.allows_animation),
        )
        if not allowed
    ]
    if missing:
        raise RightsError(f"'{rights.title}' does not allow {' or '.join(missing)}.")
    if rights.basis == "public_terms" and not rights.credit:
        raise RightsError(f"'{rights.title}' is used under public terms, so it needs a credit line.")
    return rights
