"""Cross-workspace synthetic edge cases beyond individual method references."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from nlpsych.data.exploration import grouped_exploration
from nlpsych.language import projection_diagnostics
from nlpsych.measures import ScaleSpec, apply_scale
from nlpsych.prediction import CVConfig
from nlpsych.prediction.validation import make_splits
from nlpsych.project import ProjectState
from nlpsych_app.plotting import exploration_figure


def edge_frame(kind):
    if kind == "empty":
        return pd.DataFrame({"outcome": pd.Series(dtype=float), "response": pd.Series(dtype="string")})
    if kind == "one_row":
        return pd.DataFrame({"outcome": [1.], "response": ["Emoji 🙂 and 雨."]}, index=[101])
    return pd.DataFrame({"outcome": [1., 1., np.nan, 1.], "all_missing": [np.nan] * 4,
                          "response": ["Repeated response.", "", None, "Repeated response."],
                          "participant_id": ["a", "a", "b", "b"]})


@pytest.mark.parametrize("kind", ["empty", "one_row", "constant_missing"])
@pytest.mark.parametrize("workspace", ["data", "measures", "language", "structure", "modeling"])
def test_workspace_configuration_does_not_crash_on_minimal_data(kind, workspace):
    project = ProjectState()
    project.load_dataset(edge_frame(kind))
    app = AppTest.from_string(
        f"import streamlit as st\nfrom nlpsych_app.pages.{workspace} import render\nrender(st.session_state['edge_project'])",
        default_timeout=60,
    )
    app.session_state["edge_project"] = project
    app.run()
    assert not app.exception, [error.message for error in app.exception]


def test_missing_group_label_does_not_merge_with_a_real_missing_named_category():
    frame = pd.DataFrame({"score": [1., 2., 3., 4., 5., 6.],
                          "condition": [None, None, None, "(missing)", "(missing)", "(missing)"]})
    result = grouped_exploration(frame, "score", group="condition", density=True)
    group_column = result["group_key"]
    assert result["densities"][group_column].nunique() == 2
    assert result["missing_group_labels"]["condition"] != "(missing)"
    assert set(result["data"]["condition"]) == {"(missing)", result["missing_group_labels"]["condition"]}


def test_text_and_numeric_group_values_with_same_display_remain_distinct():
    frame = pd.DataFrame({"score": [1., 2., 3., 4., 5., 6.], "group": pd.Series([1, 1, 1, "1", "1", "1"], dtype=object)})
    result = grouped_exploration(frame, "score", group="group", density=True)
    assert result["densities"][result["group_key"]].nunique() == 2
    assert result["diagnostics"]


def test_group_names_cannot_overwrite_computed_density_or_regression_coordinates():
    frame = pd.DataFrame({"score": np.arange(8, dtype=float), "target": np.arange(8, dtype=float) * 2,
                          "value": ["a"] * 4 + ["b"] * 4, "x": ["a"] * 4 + ["b"] * 4})
    density = grouped_exploration(frame, "score", group="value", density=True)
    assert pd.api.types.is_numeric_dtype(density["densities"]["value"])
    figure = exploration_figure(density["data"], kind="Density", x="score", group="value", summaries=density)
    assert len(figure.data) == 2
    regression = grouped_exploration(frame, "score", "target", group="x")
    assert pd.api.types.is_numeric_dtype(regression["lines"]["x"])
    figure = exploration_figure(regression["data"], kind="Scatter", x="score", y="target", group="x",
                                summaries=regression, regression=True, confidence_interval=True)
    assert len(figure.data) == 8  # Two observed groups and their mean/interval traces.


def test_grouped_regression_and_density_panels_preserve_all_strata():
    frame = pd.DataFrame({"score": np.tile(np.arange(4.), 8), "target": np.tile(np.arange(4.) * 2, 8),
                          "condition": np.repeat(["a", "b"] * 4, 4), "occasion": np.repeat(["one", "two", "three", "four"], 8)})
    summaries = grouped_exploration(frame, "score", "target", group="condition", facet="occasion")
    assert len(summaries["associations"]) == 8
    figure = exploration_figure(summaries["data"], kind="Scatter", x="score", y="target", group="condition",
                                facet="occasion", summaries=summaries, regression=True, confidence_interval=True)
    regression_traces = [trace for trace in figure.data if str(trace.name).startswith("OLS")]
    assert len(regression_traces) == 8
    assert len({trace.xaxis for trace in regression_traces}) == 4


def test_rare_classes_and_insufficient_repeated_groups_fail_before_fitting():
    with pytest.raises(ValueError, match="Every class"):
        make_splits(np.array([0] * 11 + [1]), CVConfig("stratified", folds=3), task="classification")
    with pytest.raises(ValueError, match="distinct groups"):
        make_splits(np.arange(6.), CVConfig("group", folds=3), task="regression", groups=["a"] * 3 + ["b"] * 3)


def test_ambiguous_scoring_names_leave_current_project_intact():
    project = ProjectState()
    project.load_dataset(pd.DataFrame({"response": ["Words here."] * 4, "a": [1, 2, 3, 4], "b": [2, 3, 4, 1]}))
    before = project.frame.copy(deep=True)
    with pytest.raises(ValueError):
        apply_scale(project, ScaleSpec("response__word_count", ("a", "b")))
    pd.testing.assert_frame_equal(project.frame, before)
    with pytest.raises(ValueError):
        ScaleSpec(" ", ("a", "b"))
    with pytest.raises(ValueError):
        ScaleSpec("score", ("a", "b"), subscales={"score": ("a",)})


def test_malformed_unicode_input_is_rejected_without_mutating_project():
    project = ProjectState()
    project.load_dataset(pd.DataFrame({"response": ["A valid report."]}))
    before = project.frame.copy(deep=True)
    with pytest.raises(ValueError):
        project.load_dataset(pd.DataFrame({"response": ["malformed " + chr(0xD800) + " text"]}))
    pd.testing.assert_frame_equal(project.frame, before)


def test_projection_pairwise_diagnostics_use_declared_bounded_support():
    rng = np.random.default_rng(199)
    embeddings = rng.normal(size=(6000, 5))
    result = projection_diagnostics(embeddings, embeddings[:, :2], max_samples=80, n_neighbors=3, seed=17)
    assert len(result["sample_positions"]) == 80
    repeated = projection_diagnostics(embeddings, embeddings[:, :2], max_samples=80, n_neighbors=3, seed=17)
    assert result["sample_positions"] == repeated["sample_positions"]
    assert all(0 <= position < len(embeddings) for position in result["sample_positions"])
