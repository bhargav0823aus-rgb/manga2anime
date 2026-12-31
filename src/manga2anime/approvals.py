"""Remember what a person chose, and decide whether Phase 0 passed.

``approvals.yaml`` holds the chosen voice for each character and the chosen keyframe for
each shot. No paid rendering starts without them. ``verdicts.yaml`` holds the answers
given while watching the finished clips.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field

from manga2anime.schema import Shot, ShotList, Strict

QUESTIONS = {
    "lips": "The right mouth moves with the voice",
    "pause": "The mouth stops in the pause",
    "character": "It is still the same person",
    "look": "It still looks like hand-drawn 2D anime",
}
ACTION_QUESTIONS = {
    "motion": "The movement looks natural",
    "sound": "The sound fits the picture",
    "character": QUESTIONS["character"],
    "look": QUESTIONS["look"],
}


class NotApproved(RuntimeError):
    """A person still has to choose something."""


class Approvals(Strict):
    voices: dict[str, int] = Field(default={}, description="Character to candidate number")
    keyframes: dict[str, str] = Field(default={}, description="Shot to keyframe file name")


def _read(path: Path) -> dict:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}


def _write(path: Path, data: dict) -> None:
    partial = path.with_name(path.name + ".part")
    partial.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=True), encoding="utf-8")
    partial.replace(path)


def load_approvals(project_dir: Path) -> Approvals:
    return Approvals(**_read(Path(project_dir) / "approvals.yaml"))


def save_approvals(project_dir: Path, approvals: Approvals) -> None:
    _write(Path(project_dir) / "approvals.yaml", approvals.model_dump())


def load_verdicts(project_dir: Path) -> dict[str, dict[str, bool]]:
    return _read(Path(project_dir) / "verdicts.yaml")


def save_verdicts(project_dir: Path, verdicts: dict[str, dict[str, bool]]) -> None:
    _write(Path(project_dir) / "verdicts.yaml", verdicts)


def missing_choices(shots: ShotList, approvals: Approvals) -> list[str]:
    missing = [
        f"a voice for {shots.characters[who].name}"
        for who in sorted({s.line.speaker for s in shots.shots if s.line})
        if who not in approvals.voices
    ]
    return missing + [
        f"a picture for {shot.title}" for shot in shots.shots if shot.id not in approvals.keyframes
    ]


def require_choices(shots: ShotList, approvals: Approvals) -> None:
    if missing := missing_choices(shots, approvals):
        raise NotApproved("Choose these on the review page first: " + "; ".join(missing) + ".")


def questions_for(shot: Shot) -> dict[str, str]:
    return ACTION_QUESTIONS if shot.kind == "action" else QUESTIONS


def take_name(shot_id: str, seed: int) -> str:
    return f"{shot_id}__seed{seed}"


def take_passes(shot: Shot, answers: dict[str, bool]) -> bool:
    return all(answers.get(question) is True for question in questions_for(shot))


def phase0_result(
    shots: ShotList, verdicts: dict[str, dict[str, bool]]
) -> tuple[str, dict[str, str]]:
    """Return "go", "no-go" or "undecided", and the state of each shot.

    A shot passes when at least one take gets a yes to every question. It fails only
    once every take has been judged. The go/no-go rule covers speaking shots: the action
    shot is reported, but it does not test the risky part of the plan.
    """
    states = {}
    for shot in shots.shots:
        answers = [verdicts.get(take_name(shot.id, seed), {}) for seed in shots.seeds]
        judged = [all(q in a for q in questions_for(shot)) for a in answers]
        if any(take_passes(shot, a) for a in answers):
            states[shot.id] = "pass"
        else:
            states[shot.id] = "fail" if all(judged) else "undecided"
    speaking = [states[shot.id] for shot in shots.shots if shot.kind == "on_screen"]
    if "fail" in speaking:
        return "no-go", states
    return ("go" if speaking and set(speaking) == {"pass"} else "undecided"), states
