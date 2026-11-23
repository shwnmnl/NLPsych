import pandas as pd
import pytest

from nlpsych.project import ProjectState
from nlpsych.project_io import load_project_archive
from tests.fixtures.react_alpha import (
    invalid_input_frames,
    make_alpha_project,
    make_checksum_mismatch_archive,
    make_missing_projection_parent_archive,
    make_multitext_study,
    make_valid_project_archive,
    missing_model_request,
)


def test_multitext_fixture_has_row_participant_and_analysis_variation():
    frame = make_multitext_study()
    assert len(frame) == 48
    assert frame.index.is_unique
    assert frame["response_id"].is_unique
    assert frame["participant_id"].nunique() == 24
    assert frame["participant_id"].duplicated().any()
    assert {"narrative_primary", "narrative_followup"} <= set(frame)
    assert frame.filter(regex=r"^(anxiety|wellbeing)_").shape[1] == 8
    assert frame["outcome_symptom"].std() > 0
    assert frame.isna().any().any()


def test_fixture_uses_real_project_and_safe_archive_round_trip():
    original = make_alpha_project()
    restored = load_project_archive(make_valid_project_archive())
    assert restored.dataset.equals(original.dataset)
    assert restored.data_hash == original.data_hash
    assert restored.roles == original.roles
    assert restored.confirmed_item_families == original.confirmed_item_families


@pytest.mark.parametrize("case", sorted(invalid_input_frames()))
def test_invalid_input_fixture_rejects_without_mutating_project(case):
    project = ProjectState("Unchanged")
    with pytest.raises(ValueError):
        project.load_dataset(invalid_input_frames()[case], f"{case}.csv")
    assert project.dataset is None
    assert project.revision == 0


def test_negative_archives_reject_checksum_and_missing_parent():
    with pytest.raises(ValueError, match="checksum"):
        load_project_archive(make_checksum_mismatch_archive())
    with pytest.raises(ValueError, match="dependency is missing"):
        load_project_archive(make_missing_projection_parent_archive())


def test_missing_model_case_is_explicitly_local_and_blocked():
    request = missing_model_request()
    assert request["local_files_only"] is True
    assert request["expected_status"] == "blocked_missing_model"
    assert "missing" in str(request["model_name"])
