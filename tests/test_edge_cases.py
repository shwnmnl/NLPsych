"""Cross-workspace synthetic edge cases beyond individual method references."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nlpsych.data.exploration import grouped_exploration
from nlpsych.data.plotting import exploration_figure
from nlpsych.language import projection_diagnostics
from nlpsych.measures import ScaleSpec, apply_scale
from nlpsych.prediction import CVConfig
from nlpsych.prediction.validation import make_splits
from nlpsych.project import ProjectState


def edge_frame(kind):
    if kind == "empty":
        return pd.DataFrame(
            {"outcome": pd.Series(dtype=float), "response": pd.Series(dtype="string")}
        )
    if kind == "one_row":
        return pd.DataFrame({"outcome": [1.0], "response": ["Emoji 🙂 and 雨."]}, index=[101])
    return pd.DataFrame(
        {
            "outcome": [1.0, 1.0, np.nan, 1.0],
            "all_missing": [np.nan] * 4,
            "response": ["Repeated response.", "", None, "Repeated response."],
            "participant_id": ["a", "a", "b", "b"],
        }
    )


def test_missing_group_label_does_not_merge_with_a_real_missing_named_category():
    frame = pd.DataFrame(
        {
            "score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "condition": [None, None, None, "(missing)", "(missing)", "(missing)"],
        }
    )
    result = grouped_exploration(frame, "score", group="condition", density=True)
    group_column = result["group_key"]
    assert result["densities"][group_column].nunique() == 2
    assert result["missing_group_labels"]["condition"] != "(missing)"
    assert set(result["data"]["condition"]) == {
        "(missing)",
        result["missing_group_labels"]["condition"],
    }


def test_text_and_numeric_group_values_with_same_display_remain_distinct():
    frame = pd.DataFrame(
        {
            "score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "group": pd.Series([1, 1, 1, "1", "1", "1"], dtype=object),
        }
    )
    result = grouped_exploration(frame, "score", group="group", density=True)
    assert result["densities"][result["group_key"]].nunique() == 2
    assert result["diagnostics"]


def test_group_names_cannot_overwrite_computed_density_or_regression_coordinates():
    frame = pd.DataFrame(
        {
            "score": np.arange(8, dtype=float),
            "target": np.arange(8, dtype=float) * 2,
            "value": ["a"] * 4 + ["b"] * 4,
            "x": ["a"] * 4 + ["b"] * 4,
        }
    )
    density = grouped_exploration(frame, "score", group="value", density=True)
    assert pd.api.types.is_numeric_dtype(density["densities"]["value"])
    figure = exploration_figure(
        density["data"], kind="Density", x="score", group="value", summaries=density
    )
    assert len(figure.data) == 2
    regression = grouped_exploration(frame, "score", "target", group="x")
    assert pd.api.types.is_numeric_dtype(regression["lines"]["x"])
    figure = exploration_figure(
        regression["data"],
        kind="Scatter",
        x="score",
        y="target",
        group="x",
        summaries=regression,
        regression=True,
        confidence_interval=True,
    )
    assert len(figure.data) == 8  # Two observed groups and their mean/interval traces.


def test_grouped_regression_and_density_panels_preserve_all_strata():
    frame = pd.DataFrame(
        {
            "score": np.tile(np.arange(4.0), 8),
            "target": np.tile(np.arange(4.0) * 2, 8),
            "condition": np.repeat(["a", "b"] * 4, 4),
            "occasion": np.repeat(["one", "two", "three", "four"], 8),
        }
    )
    summaries = grouped_exploration(frame, "score", "target", group="condition", facet="occasion")
    assert len(summaries["associations"]) == 8
    figure = exploration_figure(
        summaries["data"],
        kind="Scatter",
        x="score",
        y="target",
        group="condition",
        facet="occasion",
        summaries=summaries,
        regression=True,
        confidence_interval=True,
    )
    regression_traces = [trace for trace in figure.data if str(trace.name).startswith("OLS")]
    assert len(regression_traces) == 8
    assert len({trace.xaxis for trace in regression_traces}) == 4


def test_rare_classes_and_insufficient_repeated_groups_fail_before_fitting():
    with pytest.raises(ValueError, match="Every class"):
        make_splits(
            np.array([0] * 11 + [1]), CVConfig("stratified", folds=3), task="classification"
        )
    with pytest.raises(ValueError, match="distinct groups"):
        make_splits(
            np.arange(6.0),
            CVConfig("group", folds=3),
            task="regression",
            groups=["a"] * 3 + ["b"] * 3,
        )


def test_ambiguous_scoring_names_leave_current_project_intact():
    project = ProjectState()
    project.load_dataset(
        pd.DataFrame({"response": ["Words here."] * 4, "a": [1, 2, 3, 4], "b": [2, 3, 4, 1]})
    )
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
    result = projection_diagnostics(
        embeddings, embeddings[:, :2], max_samples=80, n_neighbors=3, seed=17
    )
    assert len(result["sample_positions"]) == 80
    repeated = projection_diagnostics(
        embeddings, embeddings[:, :2], max_samples=80, n_neighbors=3, seed=17
    )
    assert result["sample_positions"] == repeated["sample_positions"]
    assert all(0 <= position < len(embeddings) for position in result["sample_positions"])


def test_category_axes_stay_categorical():
    """Box, violin, bar and count plots by group must keep a category axis (they rendered blank)."""
    from nlpsych.data.plotting import exploration_figure

    frame = pd.DataFrame({"group": ["a", "b", "c"] * 4, "score": np.arange(12.0)})
    for kind in ("Box", "Violin", "Bar", "Count"):
        figure = exploration_figure(frame, kind=kind, x="score", group="group")
        assert figure.layout.xaxis.type in (None, "category"), kind
