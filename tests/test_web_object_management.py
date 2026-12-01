import pandas as pd
import plotly.graph_objects as go
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.project import ProjectState
from nlpsych.shared import AnalysisResult
from nlpsych_web.api import create_app
from nlpsych_web.service import WebProjectService


def workspace_with_panel(identifier: str):
    areas = ("working-data", "language", "structure", "measures", "modeling", "figures", "reports")
    stacks = {area: {"panels": [], "active_panel_id": None} for area in areas}
    stacks["measures"] = {
        "panels": [
            {
                "id": f"savedObject:{identifier}",
                "location": {"kind": "savedObject", "object_id": identifier},
                "collapsed": True,
                "enlarged": False,
                "display_title": "Portable managed result",
            }
        ],
        "active_panel_id": f"savedObject:{identifier}",
    }
    return {
        "version": 1,
        "workspace_id": "c2b-workspace-test",
        "area_stacks": {"active_area": "measures", "stacks": stacks},
        "explorer": {
            "active_object": "dataset:source",
            "selected_id": "",
            "text_field": "text",
            "filter": "",
            "view": "table",
            "inspector_open": True,
        },
        "drafts": {},
        "editors": {"reports": {}, "figures": {}},
    }


def managed_project():
    project = ProjectState("Managed objects")
    project.load_dataset(
        pd.DataFrame(
            {"text": ["one narrative", "two narrative", "three narrative"], "x": [1.0, 2.0, 3.0]}
        ),
        "managed.csv",
    )
    source = project.save_analysis(
        AnalysisResult(
            "projection",
            inputs=("x",),
            settings={"method": "pca", "dimensions": 2, "seed": 42},
            figures={"map": go.Figure(go.Scatter(x=[1, 2], y=[2, 3]))},
        ),
        "Pinned source",
    )
    figure = project.save_analysis(
        AnalysisResult(
            "figure",
            inputs=("x",),
            settings={
                "figure_spec": {"sources": [{"analysis_id": source.id, "figure_name": "map"}]}
            },
            provenance={
                "analysis_dependencies": [source.id],
                "parent_figure_id": source.id,
                "figure_revision_root_id": source.id,
            },
            figures={"figure": go.Figure(go.Scatter(x=[1, 2], y=[2, 3]))},
        ),
        "Dependent figure",
    )
    report = project.save_analysis(
        AnalysisResult(
            "report",
            inputs=("x",),
            settings={"selected_analysis_ids": [source.id], "blocks": [{"source_id": source.id}]},
            provenance={"analysis_dependencies": [source.id]},
        ),
        "Dependent report",
    )
    independent = project.save_analysis(
        AnalysisResult(
            "reliability",
            inputs=("x",),
            results={"alpha": 0.8},
            figures={"summary": go.Figure(go.Bar(x=["alpha"], y=[0.8]))},
        ),
        "Independent result",
    )
    project.add_derived(
        "unused_score", project.frame["x"] * 2, inputs=("x",), definition={"method": "double"}
    )
    project.add_derived(
        "used_score", project.frame["x"] + 1, inputs=("x",), definition={"method": "offset"}
    )
    used = project.save_analysis(
        AnalysisResult("data_exploration", inputs=("used_score",)), "Uses derived score"
    )
    return project, source.id, figure.id, report.id, independent.id, used.id


def test_archive_restore_rename_delete_and_archive_reopen_preserve_c2a_workspace():
    project, _source, _figure, _report, independent, _used = managed_project()
    project.configurations["react_workspace_v1"] = workspace_with_panel(independent)
    service = WebProjectService(project=project, dirty=False)
    client = TestClient(create_app(service=service))

    impact = client.post("/api/v1/object-management/impact", json={"object_id": independent}).json()
    assert impact["can_archive"] and impact["can_rename"] and impact["can_delete"]
    assert any(item["relationship"].startswith("embedded figure") for item in impact["affected"])

    revision = client.get("/api/v1/project").json()["revision"]
    archived = client.patch(
        "/api/v1/object-management/archive",
        json={"object_id": independent, "archived": True, "expected_revision": revision},
    )
    assert archived.status_code == 200
    archived_project = archived.json()["project"]
    assert (
        next(item for item in archived_project["objects"] if item["id"] == independent)["status"]
        == "archived"
    )
    assert archived_project["workspace"]["area_stacks"]["stacks"]["measures"]["panels"] == []

    payload = client.get("/api/v1/projects/archive").content
    reopened_service = WebProjectService()
    reopened = TestClient(create_app(service=reopened_service))
    opened = reopened.post("/api/v1/projects/archive", content=payload).json()["project"]
    assert (
        next(item for item in opened["objects"] if item["id"] == independent)["status"]
        == "archived"
    )
    assert opened["workspace"]["area_stacks"]["stacks"]["measures"]["panels"] == []

    revision = opened["revision"]
    assert (
        reopened.patch(
            "/api/v1/object-management/archive",
            json={"object_id": independent, "archived": False, "expected_revision": revision},
        ).status_code
        == 200
    )
    revision += 1
    renamed = reopened.patch(
        "/api/v1/object-management/name",
        json={
            "object_id": independent,
            "name": "Renamed scientific result",
            "expected_revision": revision,
        },
    )
    assert renamed.status_code == 200
    assert reopened_service.active_project.analyses[independent].name == "Renamed scientific result"
    revision = renamed.json()["project"]["revision"]
    deleted = reopened.post(
        "/api/v1/object-management/delete",
        json={"object_id": independent, "expected_revision": revision, "confirmation": independent},
    )
    assert deleted.status_code == 200
    assert independent not in reopened_service.active_project.analyses


def test_referenced_result_deletion_and_rename_are_refused_without_touching_figures_or_reports():
    project, source_id, figure_id, report_id, _independent, _used = managed_project()
    service = WebProjectService(project=project, dirty=False)
    client = TestClient(create_app(service=service))
    impact = client.post("/api/v1/object-management/impact", json={"object_id": source_id}).json()
    relationships = {item["relationship"] for item in impact["dependents"]}
    assert {"saved figure source", "pinned report source"} <= relationships
    assert impact["can_delete"] is False
    assert impact["can_rename"] is False

    before = set(project.analyses)
    refused = client.post(
        "/api/v1/object-management/delete",
        json={
            "object_id": source_id,
            "expected_revision": project.revision,
            "confirmation": source_id,
        },
    )
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "object_delete_blocked"
    assert set(project.analyses) == before
    assert figure_id in project.analyses and report_id in project.analyses

    payload = client.get("/api/v1/projects/archive").content
    reopened = WebProjectService()
    reopened.open_archive(payload)
    assert (
        figure_id in reopened.active_project.analyses
        and report_id in reopened.active_project.analyses
    )


def test_remove_derived_variable_is_distinct_and_refuses_saved_analysis_inputs():
    project, _source, _figure, _report, _independent, _used = managed_project()
    service = WebProjectService(project=project, dirty=False)
    client = TestClient(create_app(service=service))
    safe_id = "derived:unused_score"
    safe = client.post("/api/v1/object-management/impact", json={"object_id": safe_id}).json()
    assert safe["delete_operation"] == "remove_derived_variable" and safe["can_delete"]
    removed = client.post(
        "/api/v1/object-management/delete",
        json={"object_id": safe_id, "expected_revision": project.revision, "confirmation": safe_id},
    )
    assert removed.status_code == 200 and "unused_score" not in project.derived_variables

    blocked_id = "derived:used_score"
    blocked = client.post("/api/v1/object-management/impact", json={"object_id": blocked_id}).json()
    assert blocked["can_delete"] is False
    assert any(item["relationship"] == "saved analysis input" for item in blocked["dependents"])
    refused = client.post(
        "/api/v1/object-management/delete",
        json={
            "object_id": blocked_id,
            "expected_revision": project.revision,
            "confirmation": blocked_id,
        },
    )
    assert refused.status_code == 409 and "used_score" in project.derived_variables
