import numpy as np
import pandas as pd
import pytest

from nlpsych.project import ProjectState, TextLanguage
from nlpsych.shared import AnalysisResult, Diagnostic, configuration_hash
from tests.fixtures.synthetic_study import invalid_input_frames


def project():
    p = ProjectState()
    p.load_dataset(
        pd.DataFrame(
            {
                "response": ["A longer response.", "Another sentence here."],
                "item_1": [1, 2],
                "item_2": [3, 4],
            },
            index=[10, 20],
        )
    )
    return p


def test_saved_analysis_snapshot_and_staleness_on_derived_replacement():
    p = project()
    values = pd.Series([4.0, 6.0], index=p.frame.index)
    p.add_derived("score", values, inputs=("item_1", "item_2"), definition={"method": "sum"})
    result = AnalysisResult(
        "example", ("score",), settings={"seed": 3}, tables={"scores": p.frame[["score"]]}
    )
    saved = p.save_analysis(result, "First analysis")
    result.settings["seed"] = 9
    assert saved.result.settings["seed"] == 3
    p.add_derived("unrelated", values, inputs=("item_1",), definition={})
    assert not saved.stale
    p.add_derived(
        "score", values + 1, inputs=("item_1",), definition={"method": "changed"}, replace=True
    )
    assert saved.stale
    assert saved.result.tables["scores"]["score"].tolist() == [4.0, 6.0]


def test_dataset_replacement_atomic_and_invalidates_saved_results():
    p = project()
    saved = p.save_analysis(AnalysisResult("test", ("item_1",)), "Original")
    original = p.data_hash
    with pytest.raises(ValueError):
        p.load_dataset(pd.DataFrame([[1, 2]], columns=["duplicate", "duplicate"]))
    assert p.data_hash == original
    assert not saved.stale
    assert not p.load_dataset(p.dataset.copy())
    p.load_dataset(pd.DataFrame({"next": [4, 5]}))
    assert saved.stale
    assert "item_1" not in p.roles


def test_roles_are_editable_and_derived_variables_propagate():
    p = project()
    p.set_role("response", "text")
    assert p.roles["response"].status in {"confirmed", "overridden"}
    assert "response__log_word_count" in p.frame
    assert np.isfinite(p.frame["response__log_word_count"]).all()
    p.set_role("response", "exclude")
    assert "response__log_word_count" not in p.frame


def test_derived_alignment_overwrite_and_cycles_are_rejected():
    p = project()
    with pytest.raises(ValueError, match="identities"):
        p.add_derived("bad", pd.Series([1, 2]), inputs=(), definition={})
    values = pd.Series([1, 2], index=p.frame.index)
    with pytest.raises(ValueError, match="overwrite"):
        p.add_derived("item_1", values, inputs=(), definition={})
    p.add_derived("a", values, inputs=("item_1",), definition={})
    p.add_derived("b", values, inputs=("a",), definition={})
    with pytest.raises(ValueError, match="cycles"):
        p.add_derived("a", values, inputs=("b",), definition={}, replace=True)


def test_saved_configuration_rename_duplicate_and_delete():
    p = project()
    saved = p.save_analysis(AnalysisResult("test", ("item_1",), settings={"seed": 4}), "First")
    p.rename_analysis(saved.id, "Renamed")
    duplicate = p.duplicate_configuration(saved.id)
    duplicate["settings"]["seed"] = 10
    assert saved.result.settings["seed"] == 4
    assert saved.configuration()["name"] == "Renamed"
    p.delete_analysis(saved.id)
    assert not p.analyses


def test_configuration_hash_and_diagnostic_validation():
    assert configuration_hash({"b": np.int64(1), "a": [2]}) == configuration_hash(
        {"a": [2], "b": 1}
    )
    with pytest.raises(ValueError):
        Diagnostic("invalid", "message", "danger")


def test_analysis_dependency_deletion_marks_transitive_results_stale():
    p = project()
    parent = p.save_analysis(AnalysisResult("representation", ("response",)), "Representation")
    child = p.save_analysis(
        AnalysisResult(
            "projection", ("response",), provenance={"analysis_dependencies": [parent.id]}
        ),
        "Projection",
    )
    grandchild = p.save_analysis(
        AnalysisResult(
            "comparison", ("response",), provenance={"analysis_dependencies": [child.id]}
        ),
        "Comparison",
    )
    p.delete_analysis(parent.id)
    assert child.stale and grandchild.stale
    with pytest.raises(ValueError, match="upstream"):
        p.save_analysis(
            AnalysisResult("another", provenance={"analysis_dependencies": [child.id]}), "Invalid"
        )


def test_bad_role_change_is_atomic_and_definition_changes_invalidate():
    p = project()
    before = p.roles["item_1"]
    with pytest.raises(ValueError):
        p.set_role("item_1", "text")
    assert p.roles["item_1"] == before
    values = pd.Series([1, 2], index=p.frame.index)
    p.add_derived("score", values, inputs=("item_1",), definition={"rule": 1})
    saved = p.save_analysis(AnalysisResult("test", ("score",)), "Rule one")
    p.add_derived("score", values, inputs=("item_1",), definition={"rule": 2}, replace=True)
    assert saved.stale


def test_data_hash_distinguishes_object_strings_from_numeric_scalars():
    from nlpsych.shared import dataframe_hash

    first = pd.DataFrame({"mixed": pd.Series([1, "two"], dtype=object)})
    second = pd.DataFrame({"mixed": pd.Series(["1", "two"], dtype=object)})
    assert dataframe_hash(first) != dataframe_hash(second)


def test_confirmed_item_families_languages_and_reviews_are_typed_project_state():
    p = project()
    assert p.roles["item_1"].role != "questionnaire_item"
    p.confirm_item_family("items", ["item_1", "item_2"])
    assert p.confirmed_item_families["items"] == ("item_1", "item_2")
    assert p.roles["item_1"].role == "questionnaire_item"
    p.set_text_language(
        "response", TextLanguage("English", "en_core_web_sm", True, "English", 0.99)
    )
    p.set_audit_review(
        "missing:item_1", status="Reviewed—keep as is", note="Expected", fingerprint="abc"
    )
    assert p.text_languages["response"].confirmed
    assert p.audit_reviews["missing:item_1"].note == "Expected"
    p.remove_item_family("items")
    assert p.roles["item_1"].role == p.roles["item_1"].detected_role


def test_role_change_invalidates_review_for_that_variable():
    p = project()
    p.set_audit_review(
        "missing_values:item_1", status="Reviewed—keep as is", note="Expected", fingerprint="old"
    )
    p.set_role("item_1", "continuous")
    assert "missing_values:item_1" not in p.audit_reviews


@pytest.mark.parametrize("case", sorted(invalid_input_frames()))
def test_invalid_uploads_are_rejected_without_mutating_project(case):
    empty = ProjectState("Unchanged")
    with pytest.raises(ValueError):
        empty.load_dataset(invalid_input_frames()[case], f"{case}.csv")
    assert empty.dataset is None
    assert empty.revision == 0
    # A project that already holds data keeps it unchanged.
    loaded = project()
    before, revision, data_hash = loaded.frame.copy(deep=True), loaded.revision, loaded.data_hash
    with pytest.raises(ValueError):
        loaded.load_dataset(invalid_input_frames()[case], f"{case}.csv")
    pd.testing.assert_frame_equal(loaded.frame, before)
    assert (loaded.revision, loaded.data_hash) == (revision, data_hash)
