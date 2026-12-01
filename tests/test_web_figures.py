import base64
from copy import deepcopy

import numpy as np
import plotly.graph_objects as go
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.figures import rebuild_figure, trace_hash
from nlpsych.project_io import load_project_archive
from nlpsych.shared import AnalysisResult
from nlpsych_web.api import create_app
from nlpsych_web.demo import FIGURE_ID
from nlpsych_web.service import WebProjectService


def appearance(**overrides):
    values = {
        "title": "Publication figure",
        "x_label": "Observed value",
        "y_label": "Predicted value",
        "template": "plotly_white",
        "show_legend": True,
        "height": 560,
        "font_family": "Arial",
        "font_size": 14,
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "show_panel_letters": True,
        "horizontal_spacing": 0.10,
        "vertical_spacing": 0.14,
    }
    values.update(overrides)
    return values


def plotly_array(value):
    if isinstance(value, dict) and "bdata" in value:
        decoded = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
        shape = value.get("shape")
        return decoded.reshape(tuple(map(int, shape.split(",")))) if shape else decoded
    return np.asarray(value)


def test_projection_figure_revisions_preserve_traces_and_rebuild_after_archive():
    service = WebProjectService.prepared_demo()
    project = service.active_project
    client = TestClient(create_app(service=service))
    assert project is not None
    source = client.get(f"/api/v1/figures/{FIGURE_ID}").json()["figure"]
    first = client.post(
        "/api/v1/saved-figures/revisions",
        json={
            "object_id": FIGURE_ID,
            "name": "Projection figure F1",
            "appearance": appearance(title="Projection F1"),
            "expected_revision": project.revision,
        },
    )
    assert first.status_code == 200, first.text
    first_id = first.json()["analysis_id"]
    assert first.json()["results"]["source_trace_hash"] == first.json()["results"]["trace_hash"]
    assert first.json()["figures"]["figure"]["data"] == source["data"]

    second = client.post(
        "/api/v1/saved-figures/revisions",
        json={
            "object_id": f"figure:{first_id}:figure",
            "name": "Projection figure F1 · revision 2",
            "appearance": appearance(
                title="Projection F1 revised", template="simple_white", show_legend=False
            ),
            "expected_revision": first.json()["project"]["revision"],
        },
    )
    assert second.status_code == 200, second.text
    second_id = second.json()["analysis_id"]
    assert first_id != second_id
    assert project.analyses[first_id].result.settings["figure_revision"] == 1
    assert project.analyses[second_id].result.settings["figure_revision"] == 2
    assert project.analyses[second_id].result.provenance["parent_figure_id"] == first_id
    assert (
        project.analyses[second_id].result.provenance["figure_revision_root_id"]
        == project.analyses[first_id].result.provenance["figure_revision_root_id"]
    )
    assert trace_hash(project.analyses[first_id].result.figures["figure"]) == trace_hash(
        project.analyses[second_id].result.figures["figure"]
    )
    assert project.analyses[first_id].result.figures["figure"].layout.title.text == "Projection F1"
    assert (
        project.analyses[second_id].result.figures["figure"].layout.title.text
        == "Projection F1 revised"
    )

    _, archive = service.export_archive()
    reopened = load_project_archive(archive)
    for identifier in (first_id, second_id):
        stored = reopened.analyses[identifier].result.figures["figure"]
        rebuilt = rebuild_figure(reopened, reopened.analyses[identifier].result)
        assert rebuilt.to_plotly_json() == stored.to_plotly_json()
    assert reopened.analyses[first_id].result.provenance["source_data_hash"] == reopened.data_hash

    html = client.post(
        "/api/v1/saved-figures/html", json={"object_id": f"figure:{second_id}:figure"}
    )
    assert html.status_code == 200 and "plotly" in html.text.lower()
    exact_html = client.post(
        "/api/v1/saved-figures/html",
        json={
            "object_id": f"figure:{second_id}:figure",
            "appearance": appearance(title="Exact HTML export", template="plotly_dark"),
        },
    )
    assert exact_html.status_code == 200 and "Exact HTML export" in exact_html.text
    fetched = client.post(
        "/api/v1/saved-figures/get", json={"object_id": f"figure:{second_id}:figure"}
    ).json()
    assert "rebuild_figure" in fetched["reproduction_code"]
    assert "faithful fallback" in fetched["reproduction_code"]
    assert fetched["provenance"]["static_export_unavailable"]["pdf"]

    before_duplicate = project.revision
    duplicate = client.post(
        "/api/v1/saved-figures/revisions",
        json={
            "object_id": f"figure:{first_id}:figure",
            "name": "Accidental duplicate",
            "appearance": appearance(
                title="Projection F1 revised", template="simple_white", show_legend=False
            ),
            "expected_revision": before_duplicate,
        },
    )
    assert duplicate.status_code == 400 and duplicate.json()["error"]["code"] == "figure_duplicate"
    assert project.revision == before_duplicate
    fork = client.post(
        "/api/v1/saved-figures/revisions",
        json={
            "object_id": f"figure:{first_id}:figure",
            "name": "Deliberate fork",
            "appearance": appearance(
                title="Projection F1 revised", template="simple_white", show_legend=False
            ),
            "expected_revision": before_duplicate,
            "intentional_fork": True,
        },
    )
    assert fork.status_code == 200, fork.text


def test_projection_studio_recolors_aligned_working_data_without_changing_coordinates():
    service = WebProjectService.prepared_demo()
    project = service.active_project
    assert project is not None
    client = TestClient(create_app(service=service))
    before_revision = project.revision
    loaded = client.post("/api/v1/saved-figures/get", json={"object_id": FIGURE_ID})
    assert loaded.status_code == 200, loaded.text
    body = loaded.json()
    options = {item["name"]: item for item in body["provenance"]["color_options"]}
    assert options["group"]["kind"] == "categorical"
    assert options["GAD_Total"]["kind"] == "continuous"

    base = appearance(title="Aligned semantic map")
    base.update(
        {
            "color_by": "group",
            "marker_size": 13,
            "marker_opacity": 0.7,
            "categorical_palette": "safe",
            "continuous_scale": "Cividis",
        }
    )
    grouped = client.post(
        "/api/v1/saved-figures/preview", json={"object_id": FIGURE_ID, "appearance": base}
    )
    assert grouped.status_code == 200, grouped.text
    grouped_figure = grouped.json()["figure"]
    assert {trace["name"] for trace in grouped_figure["data"]} == set(
        project.frame["group"].astype(str)
    )
    assert sum(len(plotly_array(trace["x"])) for trace in grouped_figure["data"]) == len(
        project.frame
    )
    assert project.revision == before_revision

    numeric = dict(base, color_by="GAD_Total")
    continuous = client.post(
        "/api/v1/saved-figures/preview", json={"object_id": FIGURE_ID, "appearance": numeric}
    )
    assert continuous.status_code == 200, continuous.text
    trace = continuous.json()["figure"]["data"][0]
    np.testing.assert_allclose(
        plotly_array(trace["marker"]["color"]), project.frame["GAD_Total"].to_numpy()
    )
    assert trace["marker"]["colorscale"]

    sanitized = client.post(
        "/api/v1/saved-figures/preview",
        json={
            "object_id": FIGURE_ID,
            "appearance": dict(numeric, sanitize_hover=True),
        },
    )
    assert sanitized.status_code == 200, sanitized.text
    assert "customdata" not in sanitized.json()["figure"]["data"][0]
    assert "hovertext" not in sanitized.json()["figure"]["data"][0]


def test_six_panel_composition_honors_order_and_supports_scatter_bar_heatmap():
    service = WebProjectService.prepared_demo()
    project = service.active_project
    assert project is not None
    figures = {}
    for index in range(4):
        figures[f"outcome_{index + 1}"] = go.Figure(
            go.Scatter(x=[0, 1, 2], y=np.array([0, 1, 2]) + index, mode="markers")
        )
        figures[f"outcome_{index + 1}"].update_layout(
            xaxis_title="Observed", yaxis_title="Predicted"
        )
    figures["outcome_5"] = go.Figure(go.Bar(x=["a", "b"], y=[2, 4]))
    figures["outcome_6"] = go.Figure(go.Heatmap(z=[[1, 2], [3, 4]], x=["a", "b"], y=["c", "d"]))
    source = project.save_analysis(
        AnalysisResult(
            "prediction_experiment",
            inputs=("GAD_Total",),
            figures=deepcopy(figures),
            results={"outcomes_completed": 6},
        ),
        "Six-outcome source",
    )
    client = TestClient(create_app(service=service))
    refs = [
        {"analysis_id": source.id, "figure_name": name, "label": name.replace("_", " ").title()}
        for name in figures
    ]
    before_preview = project.revision
    preview = client.post(
        "/api/v1/saved-figures/multipanels/preview",
        json={
            "name": "Six-outcome preview",
            "sources": refs,
            "columns": 2,
            "appearance": appearance(title="Six outcomes", show_legend=False, height=1080),
            "expected_revision": project.revision,
        },
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()["provenance"]["panels"] == 6
    assert preview.json()["provenance"]["non_mutating"] is True
    assert project.revision == before_preview
    response = client.post(
        "/api/v1/saved-figures/multipanels",
        json={
            "name": "Six-outcome 3 by 2",
            "sources": refs,
            "columns": 2,
            "appearance": appearance(title="Six outcomes", show_legend=False, height=1080),
            "expected_revision": project.revision,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["analysis_type"] == "multipanel"
    assert (
        body["results"]["panels"] == 6
        and body["results"]["rows"] == 3
        and body["results"]["columns"] == 2
    )
    combined = project.analyses[body["analysis_id"]].result.figures["figure"]
    assert [trace.type for trace in combined.data] == ["scatter"] * 4 + ["bar", "heatmap"]
    for source_figure, combined_trace in zip(figures.values(), combined.data):
        original = source_figure.data[0]
        actual = combined_trace
        for key in ("x", "y", "z"):
            expected = getattr(original, key, None)
            if expected is not None:
                np.testing.assert_array_equal(
                    plotly_array(getattr(actual, key)), plotly_array(expected)
                )

    # Reorder/remove creates a new immutable version; the six-panel source remains unchanged.
    reordered = list(reversed(refs[:5]))
    smaller = client.post(
        "/api/v1/saved-figures/multipanels",
        json={
            "name": "Five panels reordered",
            "sources": reordered,
            "columns": 3,
            "appearance": appearance(title="Five reordered", height=760),
            "expected_revision": body["project"]["revision"],
        },
    )
    assert smaller.status_code == 200, smaller.text
    assert smaller.json()["results"]["panels"] == 5
    assert project.analyses[body["analysis_id"]].result.results["panels"] == 6


def test_unsupported_nested_or_3d_figures_fail_without_mutation():
    service = WebProjectService.prepared_demo()
    project = service.active_project
    assert project is not None
    unsupported = project.save_analysis(
        AnalysisResult(
            "example",
            inputs=("GAD_Total",),
            figures={"three_d": go.Figure(go.Scatter3d(x=[1], y=[2], z=[3]))},
        ),
        "Unsupported source",
    )
    client = TestClient(create_app(service=service))
    before_revision, before_count = project.revision, len(project.analyses)
    response = client.post(
        "/api/v1/saved-figures/multipanels",
        json={
            "name": "Must fail",
            "sources": [{"analysis_id": unsupported.id, "figure_name": "three_d", "label": "3D"}],
            "columns": 1,
            "appearance": appearance(),
            "expected_revision": before_revision,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "multipanel_invalid"
    assert project.revision == before_revision and len(project.analyses) == before_count


def test_gallery_lists_your_figures_then_each_results_key_charts():
    from nlpsych_web.service import WebProjectService

    service = WebProjectService.prepared_demo()
    entries = service.figure_gallery().entries
    groups = [entry.group for entry in entries]
    assert groups == sorted(groups, key=lambda group: group != "yours")  # yours first
    names = {entry.name for entry in entries}
    assert "synthetic_anxiety · Score distribution" in names
    assert any(name.endswith("Could this happen by chance?") for name in names)
    # Every entry resolves to a drawable figure, derived ones included.
    for entry in entries:
        assert service.saved_figure(entry.object_id).figure["data"]
    # Archiving a result removes its charts; nothing was copied, so nothing lingers.
    project = service._require_project()
    scoring = next(
        saved.id for saved in project.analyses.values() if saved.analysis_type == "scale_scoring"
    )
    from nlpsych_web.contracts import ObjectArchiveRequest

    service.set_object_archived(
        ObjectArchiveRequest(object_id=scoring, archived=True, expected_revision=project.revision)
    )
    assert all(entry.source_id != scoring for entry in service.figure_gallery().entries)


def test_key_charts_save_as_versions_and_compose_with_their_markers():
    from nlpsych.figures import compose_figures, source_figure
    from nlpsych_web.contracts import SavedFigureAppearance, SavedFigureRevisionRequest
    from nlpsych_web.service import WebProjectService

    service = WebProjectService.prepared_demo()
    project = service._require_project()
    scoring = next(a.id for a in project.analyses.values() if a.analysis_type == "scale_scoring")
    saved = service.save_figure_revision(
        SavedFigureRevisionRequest(
            object_id=f"figure:{scoring}:score_distribution",
            name="Scores for the paper",
            appearance=SavedFigureAppearance(title="Anxiety scores"),
            expected_revision=project.revision,
        )
    )
    assert saved.analysis_id in project.analyses
    predictions = [a.id for a in project.analyses.values() if a.analysis_type == "prediction"][:2]
    charts = [source_figure(project, pid, "permutation_null") for pid in predictions]
    combined = compose_figures(charts, ["A", "B"], columns=2)
    # Each chart's observed-value line and its label land on that panel's own axes.
    assert {shape.xref for shape in combined.layout.shapes} == {"x", "x2"}
    assert len(combined.layout.annotations) > 2


def test_panel_letters_sit_at_panel_corners_and_notes_go_on_their_panel():
    import plotly.graph_objects as go

    from nlpsych.figures import apply_appearance, compose_figures

    panels = [go.Figure(go.Scatter(x=[1, 2], y=[2, 1])) for _ in range(2)]
    appearance = {
        "show_panel_letters": True,
        "notes": [
            {"text": "n = 48", "x": 0.1, "y": 0.9, "size": 11, "color": "#112233", "panel": 2}
        ],
    }
    composed = compose_figures(panels, ["First", "Second"], appearance=appearance)
    texts = {a.text: a for a in composed.layout.annotations}
    assert "First" in texts and "Second" in texts  # titles stay clean
    assert texts["<b>A</b>"].xref == "x domain" and texts["<b>B</b>"].xref == "x2 domain"
    assert texts["n = 48"].xref == "x2 domain" and texts["n = 48"].font.color == "#112233"
    hidden = apply_appearance(composed, {"show_panel_letters": False, "notes": []})
    assert not any(a.text.startswith("<b>") for a in hidden.layout.annotations)
    assert not any(a.text == "n = 48" for a in hidden.layout.annotations)


def test_topic_sizes_use_researcher_names_and_derived_figures_only_when_drawable():
    from pathlib import Path

    from nlpsych.figures import has_figure, source_figure
    from nlpsych.project_io import load_project_archive

    archive = Path(__file__).parents[1] / "src/nlpsych_web/fixtures/demo_project.nlpsych"
    project = load_project_archive(archive.read_bytes())
    structure = next(a for a in project.analyses.values() if a.analysis_type == "structure")
    names = project.configurations["structure_topic_annotations"][structure.id]
    bars = source_figure(project, structure.id, "topic_sizes").data[0]
    assert {v["label"] for v in names.values()} <= set(bars.y) and bars.y[0] == "Unassigned"
    assert list(bars.x[1:]) == sorted(bars.x[1:])
    prediction = next(a for a in project.analyses.values() if a.analysis_type == "prediction")
    assert has_figure(prediction, "fold_scores")
    assert not has_figure(prediction, "incremental_gain")


def test_topic_and_comparison_figures_are_redrawn_readably_from_saved_results():
    from pathlib import Path

    from nlpsych.figures import source_figure
    from nlpsych.project_io import load_project_archive

    archive = Path(__file__).parents[1] / "src/nlpsych_web/fixtures/demo_project.nlpsych"
    project = load_project_archive(archive.read_bytes())

    def first(kind):
        return next(a for a in project.analyses.values() if a.analysis_type == kind)

    structure = first("structure")
    names = {
        v["label"]
        for v in project.configurations["structure_topic_annotations"][structure.id].values()
    }
    document_map = source_figure(project, structure.id, "document_map")
    assert names <= {
        a.text.replace("<b>", "").replace("</b>", "") for a in document_map.layout.annotations
    }
    library = source_figure(project, structure.id, "documents")
    assert "<b>" not in str(library.layout.title.text) and names & {t.name for t in library.data}
    search = source_figure(project, first("structure_search").id, "search_overview")
    assert len({t.xaxis for t in search.data}) >= 3
    stability = source_figure(project, first("structure_stability").id, "topic_stability")
    assert set(stability.data[0].y) <= names | {f"Topic {i}" for i in range(20)}
    aligned = source_figure(project, first("representation_comparison").id, "aligned_projection")
    assert len(aligned.data) == 4 and "relative to" in aligned.layout.title.text
