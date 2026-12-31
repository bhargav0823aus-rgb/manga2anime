"""Send jobs to a ComfyUI server and collect what it makes.

The server can run on this laptop or on a rented GPU reached through an SSH tunnel.
Never open a rented server's port to the internet: ComfyUI has no login.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:8188"
WORKFLOWS_DIR = Path(__file__).resolve().parents[3] / "workflows"
PLACEHOLDER = re.compile(r"^\{\{(\w+)\}\}$")


class ComfyError(RuntimeError):
    """ComfyUI refused a job, or the job failed while running."""


def load_workflow(name: str) -> dict[str, Any]:
    return json.loads((WORKFLOWS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def placeholders(workflow: dict[str, Any]) -> set[str]:
    return {
        match.group(1)
        for node in workflow.values()
        for value in node["inputs"].values()
        if isinstance(value, str) and (match := PLACEHOLDER.match(value))
    }


def fill(workflow: dict[str, Any], **values: Any) -> dict[str, Any]:
    """Replace every ``{{name}}`` in a workflow. Missing or unknown names are errors."""
    expected = placeholders(workflow)
    if missing := expected - values.keys():
        raise ValueError(f"No value given for: {', '.join(sorted(missing))}")
    if unknown := values.keys() - expected:
        raise ValueError(f"The workflow does not use: {', '.join(sorted(unknown))}")

    def replace(value: Any) -> Any:
        if isinstance(value, str) and (match := PLACEHOLDER.match(value)):
            return values[match.group(1)]
        return value

    return {
        node_id: {
            **node,
            "inputs": {key: replace(value) for key, value in node["inputs"].items()},
        }
        for node_id, node in workflow.items()
    }


class ComfyClient:
    def __init__(self, url: str = DEFAULT_URL, *, transport: httpx.BaseTransport | None = None):
        self.url = url.rstrip("/")
        self._http = httpx.Client(base_url=self.url, timeout=120, transport=transport)

    def __enter__(self) -> ComfyClient:
        return self

    def __exit__(self, *_: object) -> None:
        self._http.close()

    def check(self) -> str:
        """Return a short description of the server, or raise if it is not reachable."""
        try:
            stats = self._http.get("/system_stats").raise_for_status().json()
        except httpx.HTTPError as error:
            raise ComfyError(f"No ComfyUI server at {self.url} ({error}).") from error
        devices = ", ".join(
            f"{d['name']} ({d['vram_total'] / 2**30:.0f} GB)" for d in stats.get("devices", [])
        )
        return f"ComfyUI {stats['system'].get('comfyui_version', '?')} on {devices or 'CPU'}"

    def upload(self, path: Path, name: str | None = None) -> str:
        """Put a file in the server's input folder. Images and audio use the same route."""
        path = Path(path)
        with path.open("rb") as handle:
            response = self._http.post(
                "/upload/image",
                files={"image": (name or path.name, handle)},
                data={"overwrite": "true", "type": "input"},
            )
        if response.is_error:
            raise ComfyError(f"Could not upload {path.name}: {response.text[:500]}")
        saved = response.json()
        return f"{saved['subfolder']}/{saved['name']}" if saved.get("subfolder") else saved["name"]

    def submit(self, workflow: dict[str, Any]) -> str:
        if left := placeholders(workflow):
            raise ValueError(f"Unfilled settings: {', '.join(sorted(left))}")
        response = self._http.post("/prompt", json={"prompt": workflow})
        if response.is_error:
            raise ComfyError(f"ComfyUI refused the job:\n{describe_refusal(response)}")
        return response.json()["prompt_id"]

    def wait(self, prompt_id: str, *, timeout: float = 1800, poll: float = 2.0) -> dict[str, Any]:
        """Block until a job ends and return its outputs by node."""
        deadline = time.monotonic() + timeout
        while True:
            entry = self._http.get(f"/history/{prompt_id}").raise_for_status().json().get(prompt_id)
            if entry:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    raise ComfyError(f"The job failed: {describe_failure(status)}")
                if status.get("completed", True):
                    return entry.get("outputs", {})
            if time.monotonic() > deadline:
                raise ComfyError(f"The job did not finish within {timeout:.0f} seconds.")
            time.sleep(poll)

    def download(self, outputs: dict[str, Any], node: str, destination: Path) -> Path:
        """Save the first file a node produced."""
        files = [
            item
            for group in outputs.get(node, {}).values()
            if isinstance(group, list)
            for item in group
            if isinstance(item, dict) and "filename" in item
        ]
        if not files:
            raise ComfyError(f"The job finished, but '{node}' produced no file.")
        item = files[0]
        response = self._http.get(
            "/view",
            params={
                "filename": item["filename"],
                "subfolder": item.get("subfolder", ""),
                "type": item.get("type", "output"),
            },
        ).raise_for_status()
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name first, so an interrupted download never looks finished.
        partial = destination.with_name(destination.name + ".part")
        partial.write_bytes(response.content)
        partial.replace(destination)
        return destination

    def run(
        self, workflow: dict[str, Any], node: str, destination: Path, *, timeout: float = 1800
    ) -> Path:
        return self.download(self.wait(self.submit(workflow), timeout=timeout), node, destination)


def describe_refusal(response: httpx.Response) -> str:
    """Turn ComfyUI's validation error into readable lines."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    error = body.get("error")
    lines = [error.get("message", "") if isinstance(error, dict) else str(error or "")]
    for node_id, details in (body.get("node_errors") or {}).items():
        for problem in details.get("errors", []):
            lines.append(f"  {node_id}: {problem.get('message')} ({problem.get('details')})")
    return "\n".join(line for line in lines if line) or response.text[:500]


def describe_failure(status: dict[str, Any]) -> str:
    for kind, data in status.get("messages", []):
        if kind == "execution_error":
            return f"{data.get('node_type')}: {data.get('exception_message', '').strip()}"
    return "ComfyUI gave no reason. Check its log."
