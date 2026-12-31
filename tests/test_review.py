import json
import threading

import httpx
import pytest
import yaml

from manga2anime import approvals as ap
from manga2anime.review.server import make_server, resolve_media
from manga2anime.stages.video import take_path
from manga2anime.stages.voice import sample_path


@pytest.fixture
def page(approved, shots):
    (approved / "shots.yaml").write_text(yaml.safe_dump(json.loads(shots.model_dump_json())), encoding="utf-8")
    for number in range(2):
        path = sample_path(approved, "a", number)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"0123456789")
    take = take_path(approved, "talk", 1)
    take.parent.mkdir()
    take.write_bytes(b"video")
    server = make_server(approved, port=0)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    # Plain local HTTP: skipping certificates saves half a second per test.
    with httpx.Client(base_url=f"http://127.0.0.1:{server.server_address[1]}", verify=False) as http:
        yield http, approved
    server.shutdown()
    server.server_close()


def test_page_and_state_load(page):
    http, _ = page
    assert "Phase 0 review" in http.get("/").text
    state = http.get("/state").json()
    assert state["voices"][0]["chosen"] == 1
    assert [t["name"] for t in state["takes"][0]["takes"]] == ["talk__seed1"]
    assert http.get(state["takes"][0]["takes"][0]["url"]).content == b"video"


def test_choices_are_saved(page):
    http, project = page
    http.post("/save", json={"kind": "voice", "id": "a", "value": 0}).raise_for_status()
    http.post("/save", json={"kind": "verdict", "id": "talk__seed1", "question": "lips", "value": True}).raise_for_status()
    assert ap.load_approvals(project).voices == {"a": 0}
    assert ap.load_approvals(project).keyframes, "saving a voice must not drop the keyframes"
    assert ap.load_verdicts(project) == {"talk__seed1": {"lips": True}}


@pytest.mark.parametrize("choice", [
    {"kind": "voice", "id": "a", "value": 9},
    {"kind": "voice", "id": "zzz", "value": 0},
    {"kind": "keyframe", "id": "talk", "value": "../../secret.png"},
    {"kind": "keyframe", "id": "talk", "value": "ride__m__0.png"},
    {"kind": "verdict", "id": "talk__seed99", "question": "lips", "value": True},
    {"kind": "verdict", "id": "talk__seed1", "question": "nope", "value": True},
    {"kind": "other"},
])
def test_wrong_choices_are_refused(page, choice):
    http, project = page
    before = ap.load_approvals(project)
    assert http.post("/save", json=choice).status_code == 400
    assert ap.load_approvals(project) == before


def test_other_websites_cannot_use_the_page(page):
    http, _ = page
    choice = {"kind": "voice", "id": "a", "value": 0}
    assert http.post("/save", json=choice, headers={"Origin": "https://evil.example"}).status_code == 403
    assert http.get("/state", headers={"Host": "evil.example"}).status_code == 403
    assert http.post("/save", content=json.dumps(choice), headers={"Content-Type": "text/plain"}).status_code == 403


def test_only_media_inside_the_project_is_served(page):
    http, project = page
    (project / "keyframes" / "notes.txt").write_text("x")
    for bad in ("/media/approvals.yaml", "/media/keyframes/notes.txt", "/media/keyframes/..%2fapprovals.yaml", "/media/..%2f..%2fx.png"):
        assert http.get(bad).status_code == 404
    assert resolve_media(project, "/media/keyframes/talk__m__0.png")


def test_ranges_let_the_browser_seek(page):
    http, _ = page
    url = "/media/voices/cast/a_0.wav"
    part = http.get(url, headers={"Range": "bytes=2-5"})
    assert (part.status_code, part.content, part.headers["Content-Range"]) == (206, b"2345", "bytes 2-5/10")
    assert http.get(url, headers={"Range": "bytes=7-"}).content == b"789"
    assert http.get(url, headers={"Range": "bytes=50-60"}).status_code == 416
