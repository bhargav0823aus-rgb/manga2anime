import json

import httpx
import pytest

from manga2anime.backends import comfy
from manga2anime.backends.comfy import ComfyClient, ComfyError, fill, load_workflow, placeholders

WORKFLOWS = ["ltx25_voice", "ltx25_action", "keyframe_flux2_klein", "keyframe_qwen_edit"]


@pytest.mark.parametrize("name", WORKFLOWS)
def test_every_connection_points_to_a_real_step(name):
    workflow = load_workflow(name)
    for node_id, node in workflow.items():
        for key, value in node["inputs"].items():
            if isinstance(value, list):
                assert value[0] in workflow, f"{node_id}.{key} points to {value[0]}"


def test_voice_is_frozen_in_both_stages_and_passed_through_untouched():
    workflow = load_workflow("ltx25_voice")
    assert workflow["freeze"]["inputs"]["value"] == 0.0
    assert workflow["voice_frozen"]["inputs"]["mask"] == ["freeze", 0]
    assert workflow["stage1_input"]["inputs"]["audio_latent"] == ["voice_frozen", 0]
    assert workflow["stage2_input"]["inputs"]["audio_latent"] == ["voice_frozen", 0]
    assert workflow["video"]["inputs"]["audio"] == ["voice_trimmed", 0]


def test_action_shot_generates_its_own_sound():
    workflow = load_workflow("ltx25_action")
    assert workflow["video"]["inputs"]["audio"] == ["sound", 0]
    assert not any(node["class_type"] == "LoadAudio" for node in workflow.values())


def test_fill_keeps_types_and_leaves_the_template_alone():
    template = {"a": {"class_type": "X", "inputs": {"n": "{{frames}}", "t": "{{prompt}}", "k": 1}}}
    filled = fill(template, frames=121, prompt="with {{braces}} inside")
    assert filled["a"]["inputs"] == {"n": 121, "t": "with {{braces}} inside", "k": 1}
    assert placeholders(template) == {"frames", "prompt"}


def test_fill_rejects_missing_and_unknown_settings():
    template = {"a": {"class_type": "X", "inputs": {"n": "{{frames}}"}}}
    with pytest.raises(ValueError, match="No value given for: frames"):
        fill(template)
    with pytest.raises(ValueError, match="does not use: framse"):
        fill(template, frames=1, framse=2)


def test_unfilled_workflow_is_never_sent(client, fake):
    with pytest.raises(ValueError, match="Unfilled settings"):
        client.submit(load_workflow("ltx25_voice"))
    assert not fake.jobs


def test_run_waits_and_saves_the_file(client, fake, tmp_path, monkeypatch):
    monkeypatch.setattr(comfy.time, "sleep", lambda _: None)
    fake.pending_polls = 3
    path = client.run({"save": {"class_type": "S", "inputs": {}}}, "save", tmp_path / "new" / "x.mp4")
    assert path.read_bytes() == b"file:out1.bin"
    assert [p.name for p in path.parent.iterdir()] == ["x.mp4"]


def test_failed_job_reports_the_reason(client, fake, tmp_path):
    fake.fail_with = "out of memory"
    with pytest.raises(ComfyError, match="UNETLoader: out of memory"):
        client.run({"save": {"class_type": "S", "inputs": {}}}, "save", tmp_path / "x.mp4")
    assert not (tmp_path / "x.mp4").exists()


def test_job_that_never_ends_times_out(client, fake, monkeypatch):
    monkeypatch.setattr(comfy.time, "sleep", lambda _: None)
    fake.pending_polls = 10**9
    with pytest.raises(ComfyError, match="did not finish"):
        client.wait("1", timeout=0.05)


def test_refusal_names_the_step_and_the_problem():
    problem = {"message": "Value not in list", "details": "unet_name: 'x' not in []"}
    body = {"error": {"message": "Prompt outputs failed validation"}, "node_errors": {"model": {"errors": [problem]}}}
    transport = httpx.MockTransport(lambda _: httpx.Response(400, content=json.dumps(body)))
    with ComfyClient("http://comfy.test", transport=transport) as client:
        with pytest.raises(ComfyError, match=r"model: Value not in list \(unet_name"):
            client.submit({"a": {"class_type": "X", "inputs": {}}})


def test_unreachable_server_is_explained():
    def refuse(request):
        raise httpx.ConnectError("refused")

    with ComfyClient("http://comfy.test", transport=httpx.MockTransport(refuse)) as client:
        with pytest.raises(ComfyError, match="No ComfyUI server at http://comfy.test"):
            client.check()
