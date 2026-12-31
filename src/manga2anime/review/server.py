"""A small local page for choosing voices and keyframes and judging finished clips."""

from __future__ import annotations

import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from typing import Any
from urllib.parse import unquote, urlsplit

from manga2anime import approvals as ap
from manga2anime.schema import ShotList, load_shots
from manga2anime.stages.video import take_path
from manga2anime.stages.voice import CANDIDATES, sample_path, shot_voice_path

PAGE = Path(__file__).with_name("page.html")
MEDIA_FOLDERS = ("panels", "keyframes", "voices", "takes")
MEDIA_TYPES = {".png", ".wav", ".mp4"}


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # The standard version looks up this computer's network name, which is slow on Windows.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def _url(project_dir: Path, path: Path) -> str | None:
    """Address of a media file, with its time so that a remade file is not served from cache."""
    if not path.is_file():
        return None
    return f"/media/{path.relative_to(project_dir).as_posix()}?v={path.stat().st_mtime_ns}"


def build_state(project_dir: Path, shots: ShotList) -> dict[str, Any]:
    """Everything the page shows."""
    approvals = ap.load_approvals(project_dir)
    verdicts = ap.load_verdicts(project_dir)
    decision, states = ap.phase0_result(shots, verdicts)

    voices = []
    for who in sorted({shot.line.speaker for shot in shots.shots if shot.line}):
        character = shots.characters[who]
        lines = [shot for shot in shots.shots if shot.line and shot.line.speaker == who]
        voices.append(
            {
                "id": who,
                "name": character.name,
                "chosen": approvals.voices.get(who),
                "lines": [{"text": s.line.text, "meaning": s.line.meaning} for s in lines],
                "options": [
                    {
                        "number": number,
                        "sample": _url(project_dir, sample_path(project_dir, who, number)),
                        "lines": [
                            _url(project_dir, shot_voice_path(project_dir, shot.id, number))
                            for shot in lines
                        ],
                    }
                    for number in range(CANDIDATES)
                    if sample_path(project_dir, who, number).is_file()
                ],
            }
        )

    keyframes = [
        {
            "shot": shot.id,
            "title": shot.title,
            "panel": _url(project_dir, project_dir / "panels" / f"{shot.id}.png"),
            "chosen": approvals.keyframes.get(shot.id),
            "options": [
                {"file": path.name, "url": _url(project_dir, path)}
                for path in sorted((project_dir / "keyframes").glob(f"{shot.id}__*.png"))
            ],
        }
        for shot in shots.shots
    ]

    takes = [
        {
            "title": shot.title,
            "state": states[shot.id],
            "line": shot.line.text if shot.line else None,
            "meaning": shot.line.meaning if shot.line else None,
            "questions": ap.questions_for(shot),
            "takes": [
                {
                    "name": ap.take_name(shot.id, seed),
                    "url": url,
                    "answers": verdicts.get(ap.take_name(shot.id, seed), {}),
                }
                for seed in shots.seeds
                if (url := _url(project_dir, take_path(project_dir, shot.id, seed)))
            ],
        }
        for shot in shots.shots
    ]
    return {
        "voices": voices,
        "keyframes": keyframes,
        "takes": takes,
        "missing": ap.missing_choices(shots, approvals),
        "decision": decision,
    }


def save_choice(project_dir: Path, shots: ShotList, choice: dict[str, Any]) -> None:
    """Store one click. Anything that does not match the project is refused."""
    match choice:
        case {"kind": "voice", "id": str(who), "value": int(number)}:
            if who not in shots.characters or not sample_path(project_dir, who, number).is_file():
                raise ValueError("unknown voice")
            approvals = ap.load_approvals(project_dir)
            approvals.voices[who] = number
            ap.save_approvals(project_dir, approvals)
        case {"kind": "keyframe", "id": str(shot_id), "value": str(name)}:
            allowed = {p.name for p in (project_dir / "keyframes").glob(f"{shot_id}__*.png")}
            if shot_id not in {shot.id for shot in shots.shots} or name not in allowed:
                raise ValueError("unknown keyframe")
            approvals = ap.load_approvals(project_dir)
            approvals.keyframes[shot_id] = name
            ap.save_approvals(project_dir, approvals)
        case {"kind": "verdict", "id": str(name), "question": str(question), "value": bool(answer)}:
            shot = next(
                (s for s in shots.shots for seed in shots.seeds if ap.take_name(s.id, seed) == name),
                None,
            )
            if shot is None or question not in ap.questions_for(shot):
                raise ValueError("unknown clip or question")
            verdicts = ap.load_verdicts(project_dir)
            verdicts.setdefault(name, {})[question] = answer
            ap.save_verdicts(project_dir, verdicts)
        case _:
            raise ValueError("unknown choice")


def resolve_media(project_dir: Path, url_path: str) -> Path | None:
    """Map an address to a media file, never outside the project's media folders."""
    path = (project_dir / unquote(url_path.removeprefix("/media/"))).resolve()
    allowed = any(path.is_relative_to((project_dir / f).resolve()) for f in MEDIA_FOLDERS)
    return path if allowed and path.suffix in MEDIA_TYPES and path.is_file() else None


def make_server(project_dir: Path, port: int = 8765) -> LocalServer:
    project_dir = Path(project_dir).resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def _is_local(self) -> bool:
            """Refuse requests that another website makes through the browser."""
            port_now = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port_now}", f"localhost:{port_now}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (
                origin is None or origin in {f"http://{host}" for host in hosts}
            )

        def _send(self, status: HTTPStatus, body: bytes, kind: str, **headers: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def _media(self, path: Path) -> None:
            body = path.read_bytes()
            kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            # Browsers ask for byte ranges when seeking or looping audio and video.
            wanted = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if not wanted:
                return self._send(HTTPStatus.OK, body, kind, Accept_Ranges="bytes")
            start = int(wanted[1])
            end = min(int(wanted[2] or len(body) - 1), len(body) - 1)
            if start > end:
                return self._send(
                    HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                    b"",
                    kind,
                    Content_Range=f"bytes */{len(body)}",
                )
            return self._send(
                HTTPStatus.PARTIAL_CONTENT,
                body[start : end + 1],
                kind,
                Accept_Ranges="bytes",
                Content_Range=f"bytes {start}-{end}/{len(body)}",
            )

        def do_GET(self) -> None:
            if not self._is_local():
                return self._json({"error": "local use only"}, HTTPStatus.FORBIDDEN)
            path = urlsplit(self.path).path
            if path == "/":
                return self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/state":
                return self._json(build_state(project_dir, load_shots(project_dir / "shots.yaml")))
            if path.startswith("/media/") and (media := resolve_media(project_dir, path)):
                return self._media(media)
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._is_local() or self.headers.get("Content-Type") != "application/json":
                return self._json({"error": "local use only"}, HTTPStatus.FORBIDDEN)
            if self.path != "/save":
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            shots = load_shots(project_dir / "shots.yaml")
            try:
                length = min(int(self.headers.get("Content-Length", 0)), 10_000)
                save_choice(project_dir, shots, json.loads(self.rfile.read(length)))
            except ValueError as error:
                return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return self._json(build_state(project_dir, shots))

    # 127.0.0.1 keeps the page off the network.
    return LocalServer(("127.0.0.1", port), Handler)
