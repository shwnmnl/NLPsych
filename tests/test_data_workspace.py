"""Small synthetic fixtures establish deterministic V2 Data contracts."""

import math

import numpy as np
import pandas as pd
import pytest

from nlpsych.data import audit_dataset, derive_text_variables


@pytest.fixture
def verbal_report_data():
    return pd.DataFrame(
        {
            "participant_id": ["p1", "p1", "p2", "p3", "p4"],
            "report": [
                "Café isn't quiet. 雨です！",
                "Repeated words here.",
                "Repeated words here.",
                "  ",
                None,
            ],
            "ITEM_1": [1, 2, 3, np.nan, 4],
            "ITEM_2": [2, 3, 4, 5, 1],
            "condition": ["a", "a", "a", "a", "b"],
        },
        index=pd.Index([31, 4, 17, 81, 102], name="observation"),
    )


def test_audit_reports_roles_families_missing_duplicates_and_repeated_participants(
    verbal_report_data,
):
    audit = audit_dataset(verbal_report_data)
    assert audit.observations == 5
    assert audit.variables == 5
    assert audit.roles == {
        "participant_id": "group",
        "report": "text",
        "ITEM_1": "categorical",
        "ITEM_2": "categorical",
        "condition": "categorical",
    }
    assert audit.item_families == {"ITEM": ["ITEM_1", "ITEM_2"]}
    row = audit.columns.set_index("variable").loc["report"]
    assert row["missing"] == 1
    assert row["missing_fraction"] == 0.2
    assert row["blank"] == 1
    assert row["duplicate_texts"] == 1
    assert row["word_count_min"] == 0
    assert row["word_count_max"] == 4
    assert row["language"] == "unknown"
    diagnostic_codes = {diagnostic.code for diagnostic in audit.diagnostics}
    assert {
        "repeated_identifiers",
        "missing_values",
        "blank_text",
        "duplicate_text",
        "class_imbalance",
    } <= diagnostic_codes


def test_text_derivation_preserves_index_missingness_and_unicode_counts(verbal_report_data):
    before = verbal_report_data.copy(deep=True)
    derived, definitions = derive_text_variables(verbal_report_data, ["report"])
    pd.testing.assert_frame_equal(verbal_report_data, before)
    pd.testing.assert_index_equal(derived.index, verbal_report_data.index)
    assert derived.loc[31, "report__word_count"] == 4
    assert derived.loc[31, "report__sentence_count"] == 2
    assert derived.loc[31, "report__character_count"] == len("Café isn't quiet. 雨です！")
    assert derived.loc[31, "report__log_word_count"] == pytest.approx(math.log(5))
    assert derived.loc[81, "report__word_count"] == 0
    assert derived.loc[81, "report__sentence_count"] == 0
    assert derived.loc[81, "report__character_count"] == 2
    assert derived.loc[81, "report__log_word_count"] == 0
    assert derived.loc[102].isna().all()
    assert definitions["report__log_word_count"]["transform"] == "log1p"
    assert definitions["report__word_count"]["source_columns"] == ["report"]
    assert definitions["report__sentence_count"]["method_version"] == "unicode-counts-v1"


def test_audit_and_derivation_are_deterministic(verbal_report_data):
    first = audit_dataset(verbal_report_data)
    second = audit_dataset(verbal_report_data)
    pd.testing.assert_frame_equal(first.columns, second.columns)
    assert first.diagnostics == second.diagnostics
    pd.testing.assert_frame_equal(
        derive_text_variables(verbal_report_data, ["report"])[0],
        derive_text_variables(verbal_report_data, ["report"])[0],
    )


def test_audit_diagnoses_empty_constant_mixed_and_nonfinite_values():
    empty = audit_dataset(pd.DataFrame(columns=["report"]))
    assert empty.observations == 0
    assert empty.roles == {"report": "unknown"}
    assert any(
        item.code == "empty_dataset" and item.severity == "error" for item in empty.diagnostics
    )
    frame = pd.DataFrame(
        {"constant": [7, 7, 7], "mixed": ["word", 1, None], "number": [np.inf, 0, np.nan]}
    )
    audit = audit_dataset(frame)
    assert audit.roles["mixed"] == "unknown"
    assert {"constant_variable", "mixed_values", "nonfinite_values"} <= {
        item.code for item in audit.diagnostics
    }
    with pytest.raises(ValueError, match="non-string observed"):
        derive_text_variables(frame, ["mixed"])


def test_schema_validation_rejects_ambiguous_alignment_and_nonrectangular_cells():
    cases = [
        (pd.DataFrame([[1, 2]], columns=["x", "x"]), "column names must be unique"),
        (pd.DataFrame([[1]], columns=[0]), "non-empty strings"),
        (pd.DataFrame([[1]], columns=[" "]), "non-empty strings"),
        (pd.DataFrame({"x": [1, 2]}, index=[4, 4]), "unique row index"),
        (pd.DataFrame({"x": [1]}, index=[np.nan]), "must not be missing"),
        (pd.DataFrame({"x": [[1, 2]]}), "non-scalar"),
    ]
    for frame, message in cases:
        with pytest.raises(ValueError, match=message):
            audit_dataset(frame)
        with pytest.raises(ValueError, match=message):
            derive_text_variables(frame, [])


def test_text_derivation_rejects_overwrites_unknown_columns_and_duplicates():
    frame = pd.DataFrame({"report": ["Example"], "report__word_count": [99]})
    with pytest.raises(ValueError, match="already exists"):
        derive_text_variables(frame, ["report"])
    with pytest.raises(ValueError, match="unknown text columns"):
        derive_text_variables(frame, ["missing"])
    with pytest.raises(ValueError, match="duplicate names"):
        derive_text_variables(frame, ["report", "report"])
    with pytest.raises(TypeError, match="not a string"):
        derive_text_variables(frame, "report")


def test_duplicate_rows_and_identifiers_are_not_silently_removed():
    frame = pd.DataFrame(
        {"id": ["a", "b", "b"], "report": ["One sentence", "Another sentence", "Another sentence"]}
    )
    audit = audit_dataset(frame)
    assert audit.duplicate_rows == 1
    assert audit.observations == 3
    assert len(derive_text_variables(frame, ["report"])[0]) == 3
    assert audit_dataset(frame.iloc[:2]).roles["id"] == "identifier"


def test_empty_selection_and_empty_text_keep_well_defined_outputs():
    frame = pd.DataFrame(
        {"report": ["", "!!!", "First line\nSecond line", pd.NA]}, index=["a", "b", "c", "d"]
    )
    none, definitions = derive_text_variables(frame, [])
    pd.testing.assert_index_equal(none.index, frame.index)
    assert none.shape == (4, 0)
    assert definitions == {}
    derived, _ = derive_text_variables(frame, ["report"])
    assert derived.loc["a", "report__sentence_count"] == 0
    assert derived.loc["b", "report__sentence_count"] == 0
    assert derived.loc["c", "report__sentence_count"] == 2
    assert derived.loc["c", "report__word_count"] == 4
    assert derived.loc["d"].isna().all()


def test_role_heuristics_do_not_claim_questionnaire_validity_or_language():
    frame = pd.DataFrame(
        {"age": range(30), "scale_10": range(30), "scale_2": range(30), "id": range(30)}
    )
    audit = audit_dataset(frame)
    assert audit.roles["age"] == "continuous"
    assert audit.item_families["scale"] == ["scale_2", "scale_10"]
    assert all(item == "unknown" for item in audit.columns["language"])
    family_note = next(item for item in audit.diagnostics if item.code == "item_families")
    assert "confirm" in family_note.message


def test_item_family_candidates_handle_reverse_suffixes_strings_and_timepoint_penalties():
    frame = pd.DataFrame(
        {
            "q01": ["1", "2", "3"],
            "q02": ["1", "2", "3"],
            "q03_rev": ["1", "2", "3"],
            "time_1": [1, 2, 3],
            "time_2": [2, 3, 4],
            "participant_id": [1, 2, 3],
        }
    )
    audit = audit_dataset(frame)
    assert audit.item_families["q"] == ["q01", "q02", "q03_rev"]
    assert audit.item_family_candidates["q"].reverse_items == ("q03_rev",)
    assert audit.item_family_candidates["q"].score > audit.item_family_candidates["time"].score
    assert audit.roles["q01"] != "questionnaire_item"
