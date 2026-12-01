import numpy as np
import pandas as pd
import pytest

from nlpsych.data.exploration import (
    build_exploration_panel,
    correlation_summary,
    density_estimate,
    grouped_exploration,
    numeric_summary,
    scatter_summary,
)
from nlpsych.data.plotting import multipanel_figure
from nlpsych.project import ProjectState
from nlpsych.reporting.reproduce import replay_analysis
from nlpsych.shared import AnalysisResult


def test_pairwise_correlations_report_actual_finite_sample_sizes():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, np.inf], "b": [2.0, 4.0, 6.0, np.nan, 10.0]})
    correlations, counts = correlation_summary(frame, ["a", "b"])
    assert correlations.loc["a", "b"] == pytest.approx(1)
    assert counts.loc["a", "b"] == 3
    assert counts.loc["a", "a"] == 4
    assert numeric_summary(frame).loc["a", "missing_or_nonfinite"] == 1


def test_ols_mean_line_and_intervals_use_complete_pairs():
    x = np.arange(20, dtype=float)
    y = 3 + 2 * x + np.tile([-1.0, 1.0], 10)
    frame = pd.DataFrame({"x": np.r_[x, np.nan], "y": np.r_[y, 999.0]})
    result = scatter_summary(frame, "x", "y")
    assert result["n"] == 20 and result["excluded"] == 1
    line = result["line"]
    expected = np.polyval(np.polyfit(x, y, 1), line["x"])
    np.testing.assert_allclose(line["mean"], expected)
    assert (line["upper"] > line["mean"]).all()
    assert (line["lower"] < line["mean"]).all()
    wider = scatter_summary(frame, "x", "y", confidence=0.99)["line"]
    assert ((wider["upper"] - wider["lower"]) > (line["upper"] - line["lower"])).all()


def test_grouped_scatter_keeps_opposing_group_relations_separate():
    frame = pd.DataFrame(
        {"x": list(range(4)) * 2, "y": [0, 1, 2, 3, 3, 2, 1, 0], "group": ["up"] * 4 + ["down"] * 4}
    )
    result = grouped_exploration(frame, "x", "y", group="group")
    correlations = result["associations"].set_index("Group: group")["correlation"]
    assert correlations["up"] == pytest.approx(1)
    assert correlations["down"] == pytest.approx(-1)
    assert set(result["lines"]["Group: group"]) == {"up", "down"}


def test_density_integrates_to_approximately_one_and_rejects_constants():
    values = pd.Series(np.random.default_rng(55).normal(size=250))
    estimate = density_estimate(values)
    assert np.trapz(estimate["density"], estimate["value"]) == pytest.approx(1, abs=0.01)
    with pytest.raises(ValueError, match="variation"):
        density_estimate(pd.Series([1.0, 1.0, 1.0]))


def test_constant_and_sparse_scatter_returns_diagnostics_without_inference():
    result = scatter_summary(pd.DataFrame({"x": [1, 1, 1], "y": [1, 2, 3]}), "x", "y")
    assert np.isnan(result["correlation"])
    assert result["line"].empty
    assert result["diagnostics"]


def test_new_panel_types_and_multipanel_layout_retain_supporting_tables():
    frame = pd.DataFrame(
        {
            "x": np.arange(12, dtype=float),
            "y": np.arange(12, dtype=float) ** 2,
            "group": ["a", "b"] * 6,
        }
    )
    histogram = build_exploration_panel(frame, {"kind": "Histogram", "x": "x", "group": "group"})
    ecdf = build_exploration_panel(frame, {"kind": "ECDF", "x": "y"})
    counts = build_exploration_panel(frame, {"kind": "Count", "x": "group"})
    correlation = build_exploration_panel(frame, {"kind": "Correlation", "variables": ["x", "y"]})
    assert counts["tables"]["summary"]["n"].sum() == len(frame)
    assert correlation["tables"]["pairwise_n"].loc["x", "y"] == len(frame)
    combined = multipanel_figure(
        [histogram["figure"], ecdf["figure"], counts["figure"], correlation["figure"]],
        panel_titles=["A", "B", "C", "D"],
        layout="2×2",
        appearance={"title": "Overview", "height": 700},
    )
    assert combined.layout.title.text == "Overview"
    assert len(combined.data) >= 4


def test_multipanel_builder_rejects_unsupported_panel_counts():
    with pytest.raises(ValueError, match="between one and four"):
        multipanel_figure([])


def test_grouped_density_preserves_missing_group_category():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 3.0, 4.0, 5.0], "group": [None] * 3 + ["b"] * 3})
    result = grouped_exploration(frame, "x", group="group", density=True)
    assert set(result["densities"]["Group: group"]) == {"(missing)", "b"}


def test_pos_composition_panel_uses_canonical_response_level_counts():
    frame = pd.DataFrame(
        {
            "response__pos_noun_count": [2, 1, 3],
            "response__pos_verb_count": [1, 2, 1],
            "score": [1.0, 2.0, 3.0],
        }
    )
    result = build_exploration_panel(
        frame,
        {
            "kind": "POS composition",
            "variables": ["response__pos_noun_count", "response__pos_verb_count"],
            "value": "proportion",
        },
    )
    table = result["tables"]["summary"].set_index("pos")
    assert table.loc["NOUN", "count"] == 6
    assert table["proportion"].sum() == pytest.approx(1)
    assert set(result["inputs"]) == {"response__pos_noun_count", "response__pos_verb_count"}


def test_figure_board_replays_inserted_saved_data_figure_as_dependency():
    project = ProjectState()
    project.load_dataset(
        pd.DataFrame({"x": np.arange(8, dtype=float), "y": np.arange(8, dtype=float) ** 2})
    )
    panel = build_exploration_panel(project.frame, {"kind": "Histogram", "x": "x"})
    parent = project.save_analysis(
        AnalysisResult(
            "data_exploration",
            inputs=panel["inputs"],
            settings={"kind": "Histogram", "x": "x"},
            results={"n_rows": len(project.frame)},
            figures={"exploration": panel["figure"]},
            tables=panel["tables"],
        ),
        "Saved histogram",
    )
    configuration = {
        "analysis_type": "data_exploration",
        "inputs": ["x", "y"],
        "settings": {
            "schema_version": 3,
            "layout": "1×2",
            "panel_letters": True,
            "appearance": {"title": "Board"},
            "panels": [
                {"source": "saved_analysis", "analysis_id": parent.id, "title": "Prior"},
                {
                    "source": "Working data",
                    "kind": "Scatter",
                    "x": "x",
                    "y": "y",
                    "title": "Current",
                },
            ],
        },
        "provenance": {"analysis_dependencies": [parent.id]},
    }
    replayed = replay_analysis(project, configuration)
    assert replayed.figures["exploration"].layout.title.text == "Board"
    # Histogram, scatter points and the scatter's fit line.
    assert len(replayed.figures["exploration"].data) == 3
    assert replayed.provenance["analysis_dependencies"] == [parent.id]
