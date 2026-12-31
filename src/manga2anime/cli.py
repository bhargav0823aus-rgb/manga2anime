"""Command line. Each step can be run again: finished files are kept unless --redo is given."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from manga2anime import approvals as ap
from manga2anime.backends.comfy import DEFAULT_URL, ComfyClient, ComfyError
from manga2anime.backends.tts import VoiceError
from manga2anime.rights import RightsError, require_project
from manga2anime.schema import load_shots
from manga2anime.stages.keyframe import WORKFLOWS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="manga2anime", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)

    def add(name: str, text: str, *, redo: bool = False, server: bool = False):
        step = steps.add_parser(name, help=text, description=text)
        step.add_argument("project", type=Path, help="project folder, for example projects/phase0")
        if redo:
            step.add_argument("--redo", action="store_true", help="make finished files again")
        if server:
            step.add_argument("--server", default=DEFAULT_URL, help="ComfyUI address")
        return step

    add("panels", "Cut the panels out of the manga pages")
    add("voices", "Invent the voices and speak the lines (runs on this computer)", redo=True)
    add("check-voices", "Transcribe the lines back to text and compare them")
    keyframes = add("keyframes", "Colour the panels and make them widescreen", redo=True, server=True)
    keyframes.add_argument("--model", choices=sorted(WORKFLOWS), default="flux2-klein-4b")
    keyframes.add_argument("--count", type=int, default=3, help="versions per shot")
    review = add("review", "Open the page for choosing and judging")
    review.add_argument("--port", type=int, default=8765)
    review.add_argument("--no-browser", action="store_true")
    add("takes", "Render the clips (needs the rented GPU)", redo=True, server=True)
    add("result", "Show whether Phase 0 passed")
    return parser


def run(args: argparse.Namespace) -> int:
    rights = require_project(args.project)
    shots = load_shots(args.project / "shots.yaml")

    if args.step == "panels":
        from manga2anime.stages.panels import export_panels

        for path in export_panels(args.project, shots).values():
            print(path)
    elif args.step == "voices":
        from manga2anime.stages.voice import make_voices

        for name, frames in make_voices(args.project, shots, redo=args.redo).items():
            print(f"{name}: {frames} frames ({frames / 24:.2f} s)")
    elif args.step == "check-voices":
        from manga2anime.stages.voice_check import check_voices

        reports = check_voices(args.project, shots)
        for report in reports:
            print(
                f"{'ok  ' if report.passed else 'FAIL'} {report.clip}: "
                f"{report.error:.0%} errors, {report.pause:.2f} s pause, heard {report.heard}"
            )
        return 0 if all(report.passed for report in reports) else 1
    elif args.step == "keyframes":
        from manga2anime.stages.keyframe import make_keyframes

        with ComfyClient(args.server) as client:
            print(client.check())
            make_keyframes(
                args.project, shots, client, model=args.model, count=args.count, redo=args.redo
            )
    elif args.step == "takes":
        from manga2anime.stages.video import make_takes

        ap.require_choices(shots, ap.load_approvals(args.project))
        with ComfyClient(args.server) as client:
            print(client.check())
            make_takes(args.project, shots, client, redo=args.redo)
    elif args.step == "review":
        from manga2anime.review.server import make_server

        server = make_server(args.project, args.port)
        address = f"http://127.0.0.1:{server.server_address[1]}/"
        print(f"Review page: {address}\nPress Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    elif args.step == "result":
        decision, states = ap.phase0_result(shots, ap.load_verdicts(args.project))
        for shot_id, state in states.items():
            print(f"{shot_id}: {state}")
        print(f"Phase 0: {decision}")
        print(f"Credit line for anything published: {rights.credit}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Japanese text must print on a Windows console that uses another code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (RightsError, ComfyError, VoiceError, ap.NotApproved, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
