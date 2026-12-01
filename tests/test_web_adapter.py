import json

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import pytest

from nlpsych.project import ProjectState
from nlpsych_web.adapters import (
    canonical_observation_id,
    objects_from_project,
    projection_source_from_project,
)
from nlpsych_web.contracts import FigureSpec
from nlpsych_web.demo import FIGURE_ID, PROJECTION_ID, build_demo_project
from nlpsych_web.figures import build_projection_figure, projection_hover_text
from nlpsych_web.service import WebProjectService


def point_payload(figure):
    rows = []
    for trace in figure.data:
        for x, y, custom in zip(trace.x, trace.y, trace.customdata):
            rows.append((custom[0], float(x), float(y)))
    return sorted(rows)


def test_canonical_ids_preserve_scalar_type_and_filtered_pages_keep_identity():
    assert (
        len(
            {
                canonical_observation_id(1),
                canonical_observation_id("1"),
                canonical_observation_id(True),
            }
        )
        == 3
    )
    service = WebProjectService.prepared_demo()
    all_rows = service.observations(limit=500).observations
    filtered_page = service.observations(offset=4, limit=3).observations
    assert [item.id for item in filtered_page] == [item.id for item in all_rows[4:7]]
    assert len({item.id for item in all_rows}) == len(all_rows)


def test_adapter_uses_real_project_and_saved_projection_objects():
    project = build_demo_project()
    assert isinstance(project, ProjectState)
    assert project.analyses[PROJECTION_ID].analysis_type == "projection"
    source = projection_source_from_project(project)
    assert source.source_projection_id == PROJECTION_ID
    assert source.projection_method == "pca"
    assert source.synthetic is True
    assert len(source.records) == len(project.dataset) == 48
    assert all(record.texts["reflection"] for record in source.records)
    projected = next(
        item
        for item in objects_from_project(project, project_id="fixture")
        if item["id"] == PROJECTION_ID
    )
    identity = projected["computation_identity"]
    assert identity == {
        "project_data_hash": project.data_hash,
        "source_representation_id": source.source_representation_id,
        "source_representation_version": identity["source_representation_version"],
        "method": "pca",
        "dimensions": 2,
        "seed": 42,
        "parameters": {},
        "n_neighbors": project.analyses[PROJECTION_ID].result.settings["n_neighbors"],
        "diagnostic_metric": project.analyses[PROJECTION_ID].result.settings["diagnostic_metric"],
    }
    assert len(identity["source_representation_version"]) == 64


def test_adapter_rejects_missing_projection_and_nonfinite_coordinates():
    with pytest.raises((KeyError, ValueError)):
        projection_source_from_project(ProjectState(), "missing")
    project = build_demo_project()
    project.analyses[PROJECTION_ID].result.results["coordinates"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        projection_source_from_project(project)


def test_python_figure_roundtrip_and_display_edits_preserve_source_points():
    source = projection_source_from_project(build_demo_project())
    original = build_projection_figure(source, FigureSpec())
    edited = build_projection_figure(
        source,
        FigureSpec(
            title="Edited figure", point_size=16, opacity=0.55, color_by="group", show_labels=True
        ),
    )
    assert isinstance(original, go.Figure)
    assert point_payload(original) == point_payload(edited)
    assert edited.layout.meta["project_data_hash"] == original.layout.meta["project_data_hash"]
    assert edited.layout.title.text == "Edited figure"
    assert all(trace.marker.size == 16 and trace.marker.opacity == 0.55 for trace in edited.data)
    restored = pio.from_json(pio.to_json(edited, validate=True))
    assert point_payload(restored) == point_payload(edited)


def test_projection_hover_text_wraps_escapes_and_bounds_long_narratives():
    label = projection_hover_text("<row-1>", "<unsafe> " + "word " * 100)
    assert label.startswith("<b>&lt;row-1&gt;</b><br>")
    assert "<unsafe>" not in label
    assert "&lt;unsafe&gt;" in label
    assert label.count("<br>") >= 3
    assert label.endswith("…")
    figure = build_projection_figure(
        projection_source_from_project(build_demo_project()), FigureSpec()
    )
    assert all(trace.hoverlabel.align == "left" for trace in figure.data)


def test_reproduction_instructions_execute_with_recorded_spec(tmp_path, monkeypatch):
    service = WebProjectService.prepared_demo()
    response = service.reproduction(FIGURE_ID, FigureSpec(title="Reproduced view", point_size=13))
    (tmp_path / response.spec_filename).write_text(
        response.spec.model_dump_json(), encoding="utf-8"
    )
    _, archive = service.export_archive()
    (tmp_path / "project.nlpsych").write_bytes(archive)
    monkeypatch.chdir(tmp_path)
    exec(compile(response.code, response.filename, "exec"), {})
    payload = json.loads(
        (tmp_path / "projection-figure-v1.plotly.json").read_text(encoding="utf-8")
    )
    assert payload["layout"]["title"]["text"] == "Reproduced view"
    assert (tmp_path / "projection-figure-v1.html").stat().st_size > 100_000
