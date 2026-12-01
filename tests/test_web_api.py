from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych_web.api import create_app
from nlpsych_web.demo import FIGURE_ID


def portable_workspace(workspace_id: str, scale_name: str = "portable_score"):
    stacks = {
        area: {"panels": [], "active_panel_id": None}
        for area in (
            "working-data",
            "language",
            "structure",
            "measures",
            "modeling",
            "figures",
            "reports",
        )
    }
    stacks["measures"] = {
        "panels": [
            {
                "id": "custom-name",
                "location": {"kind": "activity", "activity_id": "measures"},
                "collapsed": True,
                "enlarged": True,
                "display_title": "Questionnaire draft",
            },
            {
                "id": "stale",
                "location": {"kind": "savedObject", "object_id": "missing-analysis"},
                "collapsed": False,
                "enlarged": False,
            },
        ],
        "active_panel_id": "custom-name",
    }
    return {
        "version": 1,
        "workspace_id": workspace_id,
        "area_stacks": {"active_area": "measures", "stacks": stacks},
        "explorer": {
            "active_object": "dataset:source",
            "selected_id": "missing-row",
            "text_field": "missing-field",
            "filter": "group A",
            "view": "table",
            "inspector_open": False,
        },
        "drafts": {
            "measures": {
                "status": "running",
                "updated_at": "2026-11-04T12:00:00Z",
                "saved_result_id": "missing-analysis",
                "values": {"scaleName": scale_name},
            }
        },
        "editors": {
            "reports": {
                "activity": {
                    "selected": [],
                    "blocks": [],
                    "note": "Unfinished interpretation",
                    "name": "Draft report",
                    "include_data": False,
                    "omit_sensitive": True,
                }
            },
            "figures": {},
        },
    }


@pytest.fixture(scope="module")
def client():
    from nlpsych_web.service import WebProjectService

    return TestClient(create_app(service=WebProjectService.prepared_demo()))


def test_project_observation_and_figure_contracts(client):
    project = client.get("/api/v1/project")
    assert project.status_code == 200
    assert project.json()["synthetic"] is True
    observations = client.get("/api/v1/observations", params={"offset": 2, "limit": 4})
    assert observations.status_code == 200
    assert len(observations.json()["observations"]) == 4
    figure = client.get(f"/api/v1/figures/{FIGURE_ID}")
    assert figure.status_code == 200
    ids = {row[0] for trace in figure.json()["figure"]["data"] for row in trace["customdata"]}
    assert ids == {item["id"] for item in client.get("/api/v1/observations").json()["observations"]}


def test_preview_validates_bounds_and_rejects_unknown_fields(client):
    valid = {
        "figure_id": FIGURE_ID,
        "spec": {
            "title": "API edit",
            "point_size": 14,
            "opacity": 0.6,
            "color_by": "none",
            "show_labels": True,
        },
    }
    response = client.post("/api/v1/figures/preview", json=valid)
    assert response.status_code == 200
    assert response.json()["figure"]["layout"]["title"]["text"] == "API edit"
    invalid = {**valid, "spec": {**valid["spec"], "point_size": 200}}
    assert client.post("/api/v1/figures/preview", json=invalid).status_code == 422
    extra = {**valid, "spec": {**valid["spec"], "python": "open('/etc/passwd').read()"}}
    assert client.post("/api/v1/figures/preview", json=extra).status_code == 422


def test_html_export_uses_the_exact_validated_figure_spec(client):
    payload = {
        "figure_id": FIGURE_ID,
        "spec": {
            "title": "Exact exported title",
            "point_size": 17,
            "opacity": 0.45,
            "color_by": "none",
            "show_labels": True,
        },
    }
    response = client.post("/api/v1/figures/html", json=payload)
    assert response.status_code == 200
    assert "Exact exported title" in response.text
    assert "attachment" in response.headers["content-disposition"]


def test_missing_objects_pagination_and_path_traversal_are_controlled(client):
    assert client.get("/api/v1/figures/not-a-figure").status_code == 404
    assert client.get("/api/v1/observations", params={"limit": 501}).status_code == 422
    assert client.get("/api/v1/figures/..%2F..%2Fetc%2Fpasswd").status_code in {404, 422}
    assert client.get("/assets/..%2F..%2Fetc%2Fpasswd").status_code == 404


def test_origin_and_host_are_not_permissive(client):
    allowed = client.options(
        "/api/v1/project",
        headers={"Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "GET"},
    )
    assert allowed.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    denied = client.options(
        "/api/v1/project",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in denied.headers
    assert client.get("/api/v1/health", headers={"Host": "evil.example"}).status_code == 400


def test_cross_origin_mutations_are_rejected_before_project_state_changes():
    from nlpsych_web.service import WebProjectService

    service = WebProjectService.prepared_demo()
    protected = TestClient(create_app(service=service))
    project = service.active_project
    assert project is not None
    before_revision, before_count = project.revision, len(project.analyses)
    denied = protected.post(
        "/api/v1/projects/example?force=true",
        headers={"Origin": "https://attacker.example"},
    )
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "cross_origin_write_blocked"
    assert project.revision == before_revision and len(project.analyses) == before_count
    allowed = protected.post(
        "/api/v1/projects/example?force=true",
        headers={"Origin": "http://testserver"},
    )
    assert allowed.status_code == 200


def test_static_assets_and_spa_fallback_are_served_from_explicit_directory(tmp_path: Path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<h1>packaged NLPsych</h1>", encoding="utf-8")
    (tmp_path / "assets" / "app.js").write_text("console.log('ok')", encoding="utf-8")
    static_client = TestClient(create_app(static_dir=tmp_path))
    assert "packaged NLPsych" in static_client.get("/").text
    assert static_client.get("/assets/app.js").status_code == 200
    assert "packaged NLPsych" in static_client.get("/project/dataset-source").text
    assert static_client.get("/missing.js").status_code == 404


def test_empty_session_import_export_and_archive_reopen_are_real_and_atomic():
    lifecycle = TestClient(create_app())
    assert lifecycle.get("/api/v1/session").json() == {"has_project": False, "project": None}
    csv_data = (
        "response_id,participant_id,group,narrative,outcome\n"
        "R1,P1,A,This is a sufficiently detailed first narrative response.,2.5\n"
        "R2,P1,A,This second response describes a different observation.,3.0\n"
        "R3,P2,B,Another participant provides a thoughtful description.,4.5\n"
    ).encode()
    created = lifecycle.post(
        "/api/v1/projects/dataset",
        params={"filename": "study.csv"},
        content=csv_data,
        headers={"content-type": "application/octet-stream"},
    )
    assert created.status_code == 200
    project = created.json()["project"]
    assert project["synthetic"] is False
    assert project["data_hash"]
    assert project["dirty"] is True
    assert any(item["kind"] == "text_field" for item in project["objects"])
    detail = lifecycle.get("/api/v1/objects/dataset:source")
    assert detail.status_code == 200
    assert detail.json()["summary"]["rows"] == 3

    blocked = lifecycle.post("/api/v1/projects/example")
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "unsaved_project"

    exported = lifecycle.get("/api/v1/projects/archive")
    assert exported.status_code == 200
    assert exported.content.startswith(b"PK")
    assert exported.headers["content-disposition"].endswith('.nlpsych"')
    reopened = lifecycle.post(
        "/api/v1/projects/archive",
        content=exported.content,
        headers={"content-type": "application/octet-stream"},
    )
    assert reopened.status_code == 200
    assert reopened.json()["project"]["data_hash"] == project["data_hash"]
    assert reopened.json()["project"]["workspace"] is None

    restarted = TestClient(create_app())
    restart_open = restarted.post(
        "/api/v1/projects/archive",
        content=exported.content,
        headers={"content-type": "application/octet-stream"},
    )
    assert restart_open.status_code == 200
    assert restart_open.json()["project"]["data_hash"] == project["data_hash"]

    before = lifecycle.get("/api/v1/project").json()["data_hash"]
    rejected = lifecycle.post(
        "/api/v1/projects/archive",
        params={"force": "true"},
        content=b"not a project",
        headers={"content-type": "application/octet-stream"},
    )
    assert rejected.status_code == 400
    assert rejected.json()["error"]["code"] == "archive_invalid"
    assert lifecycle.get("/api/v1/project").json()["data_hash"] == before


def test_portable_workspace_snapshot_export_reopen_normalizes_and_prunes_without_computation():
    from nlpsych_web.service import WebProjectService

    service = WebProjectService.prepared_demo()
    original_analysis_count = len(service.active_project.analyses)
    lifecycle = TestClient(create_app(service=service))
    workspace_payload = portable_workspace("portable-workspace-roundtrip")
    figure_id = next(item.id for item in service._objects() if item.kind == "figure")
    workspace_payload["editors"]["figures"]["activity"] = {
        "selected_id": figure_id,
        "appearance": {"title": "Unfinished publication title"},
        "name": "Draft figure revision",
        "mode": "single",
        "panels": [],
        "columns": 2,
        "multi_name": "Unfinished panel",
        "intentional_fork": False,
    }
    exported = lifecycle.post(
        "/api/v1/projects/archive/export",
        json={"workspace": workspace_payload},
    )
    assert exported.status_code == 200
    assert len(service.active_project.analyses) == original_analysis_count

    reopened_service = WebProjectService()
    reopened = TestClient(create_app(service=reopened_service))
    response = reopened.post("/api/v1/projects/archive", content=exported.content)
    assert response.status_code == 200
    workspace = response.json()["project"]["workspace"]
    assert workspace["workspace_id"] == "portable-workspace-roundtrip"
    assert workspace["drafts"]["measures"]["status"] == "modified"
    assert workspace["drafts"]["measures"]["saved_result_id"] is None
    assert workspace["editors"]["reports"]["activity"]["note"] == "Unfinished interpretation"
    assert (
        workspace["editors"]["figures"]["activity"]["appearance"]["title"]
        == "Unfinished publication title"
    )
    panels = workspace["area_stacks"]["stacks"]["measures"]["panels"]
    assert [panel["id"] for panel in panels] == ["activity:measures"]
    assert panels[0]["display_title"] == "Questionnaire draft"
    assert len(reopened_service.active_project.analyses) == original_analysis_count


def test_invalid_portable_metadata_is_ignored_after_archive_validation():
    from nlpsych_web.service import WebProjectService

    service = WebProjectService.prepared_demo()
    service.active_project.configurations["react_workspace_v1"] = {
        "version": 99,
        "workspace_id": "invalid",
    }
    exported = TestClient(create_app(service=service)).get("/api/v1/projects/archive")
    reopened = TestClient(create_app())
    response = reopened.post("/api/v1/projects/archive", content=exported.content)
    assert response.status_code == 200
    assert response.json()["project"]["workspace"] is None


def test_same_dataset_archives_restore_distinct_portable_workspace_identities():
    from nlpsych_web.service import WebProjectService

    service = WebProjectService.prepared_demo()
    lifecycle = TestClient(create_app(service=service))
    first = lifecycle.post(
        "/api/v1/projects/archive/export",
        json={"workspace": portable_workspace("workspace-same-data-a", "score_a")},
    )
    second = lifecycle.post(
        "/api/v1/projects/archive/export",
        json={"workspace": portable_workspace("workspace-same-data-b", "score_b")},
    )
    assert first.status_code == second.status_code == 200

    restored = []
    for payload in (first.content, second.content):
        client = TestClient(create_app())
        restored.append(client.post("/api/v1/projects/archive", content=payload).json()["project"])
    assert restored[0]["data_hash"] == restored[1]["data_hash"]
    assert [item["workspace"]["workspace_id"] for item in restored] == [
        "workspace-same-data-a",
        "workspace-same-data-b",
    ]
    assert [
        item["workspace"]["drafts"]["measures"]["values"]["scaleName"] for item in restored
    ] == ["score_a", "score_b"]


def test_tsv_xlsx_and_archive_size_boundaries(monkeypatch):
    lifecycle = TestClient(create_app())
    tsv = b"id\tnarrative\nout-1\tA sufficiently long text response for role detection.\n"
    response = lifecycle.post(
        "/api/v1/projects/dataset", params={"filename": "study.tsv"}, content=tsv
    )
    assert response.status_code == 200
    assert response.json()["project"]["dataset_name"] == "study.tsv"

    workbook = BytesIO()
    pd.DataFrame(
        {
            "id": ["x1", "x2"],
            "narrative": [
                "A detailed first response for testing.",
                "A distinct second response for testing.",
            ],
        }
    ).to_excel(workbook, index=False)
    response = lifecycle.post(
        "/api/v1/projects/dataset",
        params={"filename": "study.xlsx", "force": "true"},
        content=workbook.getvalue(),
    )
    assert response.status_code == 200
    before = response.json()["project"]["data_hash"]
    monkeypatch.setattr("nlpsych_web.service.core.MAX_ARCHIVE_BYTES", 8)
    rejected = lifecycle.post(
        "/api/v1/projects/archive", params={"force": "true"}, content=b"012345678"
    )
    assert rejected.status_code == 413
    assert lifecycle.get("/api/v1/project").json()["data_hash"] == before


def test_example_project_indexes_real_saved_objects_and_details():
    lifecycle = TestClient(create_app())
    response = lifecycle.post("/api/v1/projects/example")
    assert response.status_code == 200
    project = response.json()["project"]
    kinds = {item["kind"] for item in project["objects"]}
    assert {"dataset", "text_field", "representation", "projection", "figure"} <= kinds
    projection = next(item for item in project["objects"] if item["kind"] == "projection")
    detail = lifecycle.get(f"/api/v1/objects/{projection['id']}")
    assert detail.status_code == 200
    assert detail.json()["summary"]["analysis_type"] == "projection"
    assert detail.json()["provenance"]["source_representation_id"]


def test_data_review_role_audit_archive_round_trip_and_source_immutability():
    lifecycle = TestClient(create_app())
    csv_data = (
        "participant_id,condition,narrative,age,q1,q2\n"
        "P1,A,A detailed narrative response with enough words for text detection.,21,1,2\n"
        "P1,A,A second detailed response with deliberately different content.,22,2,3\n"
        "P2,B,A third participant narrative response for quality review.,,3,4\n"
    ).encode()
    created = lifecycle.post(
        "/api/v1/projects/dataset", params={"filename": "roles.csv"}, content=csv_data
    ).json()["project"]
    source_hash = created["data_hash"]
    review = lifecycle.get("/api/v1/data/review")
    assert review.status_code == 200
    payload = review.json()
    assert payload["source_data_hash"] == source_hash
    assert payload["source_immutable"] is True
    assert payload["numeric_summary"]

    changed = lifecycle.patch(
        "/api/v1/data/roles/age",
        json={"role": "covariate", "expected_revision": payload["revision"]},
    )
    assert changed.status_code == 200
    changed_project = changed.json()["project"]
    assert changed_project["data_hash"] == source_hash
    stale = lifecycle.patch(
        "/api/v1/data/roles/age",
        json={"role": "continuous", "expected_revision": payload["revision"]},
    )
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "revision_conflict"

    current = lifecycle.get("/api/v1/data/review").json()
    language = lifecycle.patch(
        "/api/v1/data/languages/narrative",
        json={"language": "English", "model": "", "expected_revision": current["revision"]},
    )
    assert language.status_code == 200
    current = lifecycle.get("/api/v1/data/review").json()
    narrative = next(item for item in current["columns"] if item["name"] == "narrative")
    assert narrative["language"] == "English" and narrative["language_confirmed"] is True
    finding = current["diagnostics"][0]
    reviewed = lifecycle.patch(
        f"/api/v1/data/audit/{finding['key']}",
        json={
            "status": "Reviewed—keep as is",
            "note": "Confirmed against the source instrument.",
            "fingerprint": finding["fingerprint"],
            "expected_revision": current["revision"],
        },
    )
    assert reviewed.status_code == 200
    final_review = lifecycle.get("/api/v1/data/review").json()
    saved_finding = next(
        item for item in final_review["diagnostics"] if item["key"] == finding["key"]
    )
    assert saved_finding["review_status"] == "Reviewed—keep as is"
    assert final_review["source_data_hash"] == source_hash

    exported = lifecycle.get("/api/v1/projects/archive").content
    reopened = TestClient(create_app())
    assert reopened.post("/api/v1/projects/archive", content=exported).status_code == 200
    reopened_review = reopened.get("/api/v1/data/review").json()
    assert (
        next(item for item in reopened_review["columns"] if item["name"] == "age")["role"]
        == "covariate"
    )
    assert (
        next(item for item in reopened_review["columns"] if item["name"] == "narrative")[
            "language_confirmed"
        ]
        is True
    )
    assert next(item for item in reopened_review["diagnostics"] if item["key"] == finding["key"])[
        "review_note"
    ]


def test_data_exports_and_quick_plots_use_real_python_summaries():
    lifecycle = TestClient(create_app())
    csv_data = (
        b"x,y,group,narrative\n"
        b"1,2,a,A sufficiently detailed first response for text detection.\n"
        b"2,4,a,A sufficiently detailed second response for text detection.\n"
        b"3,6,b,A sufficiently detailed third response for text detection.\n"
        b"4,8,b,A sufficiently detailed fourth response for text detection.\n"
        b"5,10,b,A sufficiently detailed fifth response for text detection.\n"
    )
    project = lifecycle.post(
        "/api/v1/projects/dataset", params={"filename": "plot.csv"}, content=csv_data
    ).json()["project"]
    histogram = lifecycle.post(
        "/api/v1/data/quick-plot", json={"kind": "Histogram", "x": "x", "group": "group"}
    )
    assert histogram.status_code == 200
    assert histogram.json()["effective_n"] == 5
    assert histogram.json()["temporary"] is True
    assert histogram.json()["source_data_hash"] == project["data_hash"]
    saved = lifecycle.post(
        "/api/v1/data/quick-plot/save",
        json={
            "kind": "Histogram",
            "x": "x",
            "name": "Working x distribution",
            "expected_revision": project["revision"],
        },
    )
    assert saved.status_code == 200
    assert saved.json()["analysis_type"] == "data_exploration"
    assert saved.json()["results"]["effective_n"] == 5
    analysis_id = saved.json()["analysis_id"]
    objects = lifecycle.get("/api/v1/session").json()["project"]["objects"]
    assert any(item["id"] == f"figure:{analysis_id}:exploration" for item in objects)
    scatter = lifecycle.post(
        "/api/v1/data/quick-plot",
        json={
            "kind": "Scatter",
            "x": "x",
            "y": "y",
            "regression": True,
            "confidence_interval": True,
        },
    )
    assert scatter.status_code == 200
    assert scatter.json()["effective_n"] == 5
    assert (
        lifecycle.post(
            "/api/v1/data/quick-plot", json={"kind": "Density", "x": "group"}
        ).status_code
        == 400
    )
    source = lifecycle.get("/api/v1/data/export", params={"frame": "source"})
    working = lifecycle.get("/api/v1/data/export", params={"frame": "working"})
    assert source.status_code == working.status_code == 200
    assert "source-all-rows" in source.headers["content-disposition"]
    assert len(pd.read_csv(BytesIO(working.content)).columns) > len(
        pd.read_csv(BytesIO(source.content)).columns
    )
