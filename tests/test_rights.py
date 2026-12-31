import pytest
import yaml

from manga2anime import rights

GOOD = {
    "title": "Test Manga",
    "rights_holder": "Someone",
    "basis": "licensed",
    "evidence": "contracts/test.pdf",
    "checked_on": "2026-12-31",
    "allows_commercial": True,
    "allows_animation": True,
}


def write(folder, **changes):
    data = {**GOOD, **changes}
    text = yaml.safe_dump({k: v for k, v in data.items() if v is not None})
    (folder / rights.RIGHTS_FILENAME).write_text(text, encoding="utf-8")
    return folder


@pytest.mark.parametrize("name", ["magi", "flux2-klein-9b", "minimax-h3"])
def test_blocked_models(name):
    with pytest.raises(rights.RightsError, match="cannot be used commercially"):
        rights.require_model(name)


def test_unknown_model_is_blocked():
    with pytest.raises(rights.RightsError, match="not in models.yaml"):
        rights.require_model("some-new-model")


@pytest.mark.parametrize("name", ["irodori-tts-v5-small", "flux2-klein-4b", "ltx-2.5-distilled"])
def test_allowed_models(name):
    assert rights.require_model(name).licence


def test_conditional_models_state_their_condition():
    for name, record in rights.load_models().items():
        assert record.commercial != "conditional" or record.condition, name


def test_project_without_a_record_is_blocked(tmp_path):
    with pytest.raises(rights.RightsError, match="No rights.yaml"):
        rights.require_project(tmp_path)


def test_licensed_project_is_allowed(tmp_path):
    assert rights.require_project(write(tmp_path)).title == "Test Manga"


@pytest.mark.parametrize(
    ("field", "message"),
    [("allows_commercial", "commercial use"), ("allows_animation", "animation")],
)
def test_project_that_forbids_our_use_is_blocked(tmp_path, field, message):
    with pytest.raises(rights.RightsError, match=message):
        rights.require_project(write(tmp_path, **{field: False}))


@pytest.mark.parametrize("field", ["evidence", "rights_holder", "allows_commercial"])
def test_incomplete_record_is_blocked(tmp_path, field):
    with pytest.raises(rights.RightsError, match="incomplete"):
        rights.require_project(write(tmp_path, **{field: None}))


def test_empty_record_is_blocked(tmp_path):
    (tmp_path / rights.RIGHTS_FILENAME).write_text("", encoding="utf-8")
    with pytest.raises(rights.RightsError, match="incomplete"):
        rights.require_project(tmp_path)


def test_public_terms_need_a_credit_line(tmp_path):
    with pytest.raises(rights.RightsError, match="credit line"):
        rights.require_project(write(tmp_path, basis="public_terms"))


def test_phase0_project_is_cleared():
    record = rights.require_project(rights.REPO_ROOT / "projects" / "phase0")
    assert "佐藤秀峰" in record.credit


PRIVATE = {"basis": "private_test", "allows_commercial": False, "allows_animation": False}


def test_private_test_is_refused_unless_asked_for(tmp_path):
    write(tmp_path, **PRIVATE)
    with pytest.raises(rights.RightsError, match="may not be used for the product"):
        rights.require_project(tmp_path)
    assert rights.require_project(tmp_path, private_test=True).stamp == rights.PRIVATE_STAMP


def test_normal_project_is_not_a_private_test(tmp_path):
    write(tmp_path)
    assert rights.require_project(tmp_path).stamp is None
    with pytest.raises(rights.RightsError, match="not a private test"):
        rights.require_project(tmp_path, private_test=True)
