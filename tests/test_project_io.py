import json
from hashlib import sha256
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pytest

from nlpsych.project import ProjectState, TextLanguage
from nlpsych.project_io import PROJECT_FORMAT, build_project_archive, load_project_archive
from nlpsych.shared import AnalysisResult
from tests.fixtures.synthetic_study import (
    make_checksum_mismatch_archive,
    make_missing_projection_parent_archive,
    make_study_project,
    make_valid_project_archive,
)


def example_project():
    project = ProjectState("Portable study")
    project.load_dataset(
        pd.DataFrame(
            {"text": ["first", "second"], "x": [1.0, 2.0], "y": [2.0, 3.0]}, index=[10, 20]
        ),
        "study.csv",
    )
    project.add_derived(
        "score",
        pd.Series([3.0, 4.0], index=project.dataset.index),
        inputs=("x",),
        definition={"method": "sum"},
        kind="scale",
    )
    result = AnalysisResult(
        "example",
        ("score",),
        settings={"seed": 42},
        results={"vectors": np.arange(6).reshape(2, 3)},
        tables={"rows": project.frame[["score"]]},
    )
    saved = project.save_analysis(result, "Example result")
    saved.researcher_note = "Check this pattern."
    return project


def test_project_archive_round_trip_preserves_portable_state():
    original = example_project()
    original.confirm_item_family("items", ["x", "y"])
    original.set_role("text", "text")
    original.set_text_language(
        "text", TextLanguage("English", "en_core_web_sm", True, "English", 0.98)
    )
    original.set_audit_review(
        "example:x", status="Reviewed—keep as is", note="Expected", fingerprint="fingerprint"
    )
    payload = build_project_archive(original)
    restored = load_project_archive(payload)
    assert restored.name == original.name
    assert restored.dataset.equals(original.dataset)
    assert restored.frame.equals(original.frame)
    saved = next(iter(restored.analyses.values()))
    assert saved.researcher_note == "Check this pattern."
    assert np.array_equal(saved.result.results["vectors"], np.arange(6).reshape(2, 3))
    assert saved.result.tables["rows"].equals(original.frame[["score"]])
    assert restored.confirmed_item_families == original.confirmed_item_families
    assert restored.text_languages == original.text_languages
    assert restored.audit_reviews == original.audit_reviews
    with ZipFile(BytesIO(payload)) as archive:
        assert not any(name.endswith((".pkl", ".pickle", ".py")) for name in archive.namelist())
        assert json.loads(archive.read("manifest.json"))["format"] == PROJECT_FORMAT


def test_project_archive_round_trip_preserves_validated_react_workspace_configuration():
    project = example_project()
    project.configurations["react_workspace_v1"] = {
        "version": 1,
        "workspace_id": "portable-workspace-a",
        "area_stacks": {"active_area": "measures", "stacks": {}},
    }
    restored = load_project_archive(build_project_archive(project))
    assert restored.configurations["react_workspace_v1"]["workspace_id"] == "portable-workspace-a"


def test_runtime_models_are_omitted_with_explicit_metadata():
    project = example_project()
    saved = next(iter(project.analyses.values()))
    saved.result.results["model"] = object()
    restored = load_project_archive(build_project_archive(project))
    result = next(iter(restored.analyses.values())).result
    assert result.results["model"] is None
    assert any("model" in item for item in result.provenance["project_archive_runtime_omissions"])


def test_project_archive_rejects_tampering_and_unsafe_paths_atomically():
    payload = build_project_archive(example_project())
    source = ZipFile(BytesIO(payload))
    members = {name: source.read(name) for name in source.namelist()}
    members["project.json"] += b" "
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="checksum"):
        load_project_archive(output.getvalue())

    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr("../outside", b"bad")
    with pytest.raises(ValueError, match="unsafe"):
        load_project_archive(output.getvalue())


def test_invalid_input_is_not_a_project_archive():
    with pytest.raises(ValueError, match="valid NLPsych"):
        load_project_archive(b"not a zip")


def test_older_archive_without_new_data_state_loads_with_empty_defaults():
    payload = build_project_archive(example_project())
    with ZipFile(BytesIO(payload)) as source:
        members = {name: source.read(name) for name in source.namelist()}
    state = json.loads(members["project.json"])
    for key in (
        "confirmed_item_families",
        "item_family_decisions",
        "text_languages",
        "audit_reviews",
    ):
        state.pop(key, None)
    members["project.json"] = json.dumps(
        state, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    manifest = json.loads(members["manifest.json"])
    manifest["checksums"]["project.json"] = sha256(members["project.json"]).hexdigest()
    members["manifest.json"] = json.dumps(manifest, sort_keys=True).encode()
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    restored = load_project_archive(output.getvalue())
    assert restored.confirmed_item_families == {}
    assert restored.text_languages == {}
    assert restored.audit_reviews == {}


def test_removed_automatic_text_variable_stays_removed_after_project_round_trip():
    project = example_project()
    name = "text__word_count"
    assert name in project.derived_variables
    project.remove_derived(name)
    project.configurations["data.linguistic_removed"] = [name]
    restored = load_project_archive(build_project_archive(project))
    assert name not in restored.frame
    assert restored.configurations["data.linguistic_removed"] == [name]


def test_study_project_archive_round_trip_preserves_roles_and_item_families():
    original = make_study_project()
    restored = load_project_archive(make_valid_project_archive())
    assert restored.dataset.equals(original.dataset)
    assert restored.data_hash == original.data_hash
    assert restored.roles == original.roles
    assert restored.confirmed_item_families == original.confirmed_item_families


def test_archives_with_bad_checksum_or_missing_parent_are_rejected():
    with pytest.raises(ValueError, match="checksum"):
        load_project_archive(make_checksum_mismatch_archive())
    with pytest.raises(ValueError, match="dependency is missing"):
        load_project_archive(make_missing_projection_parent_archive())


def test_project_with_a_tuned_model_can_be_saved_and_reopened():
    # Tuning is on by default; its per-fold choices must survive the archive format.
    from nlpsych.prediction import evaluate_prediction

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 3)), columns=list("abc"))
    y = pd.Series(X.a + rng.normal(size=40), name="y")
    project = ProjectState("tuned")
    project.load_dataset(X.assign(y=y))
    saved = project.save_analysis(evaluate_prediction({"set": X}, y), "Tuned model")
    restored = load_project_archive(build_project_archive(project))
    tuning = restored.analyses[saved.id].result.tables["tuning"]
    pd.testing.assert_frame_equal(tuning, saved.result.tables["tuning"])
    assert "best_alpha" in tuning
