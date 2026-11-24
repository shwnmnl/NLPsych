import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.data.exploration import build_exploration_panel
from nlpsych.project import ProjectState
from nlpsych.project_io import load_project_archive
from nlpsych.reporting import (
    build_composed_bundle,
    default_blocks,
    make_report_result,
    replay_analysis,
)
from nlpsych.shared import AnalysisResult
from nlpsych_web.api import create_app
from nlpsych_web.demo import PROJECTION_ID
from nlpsych_web.service import WebProjectService


def report_project_service():
    specification = {
        "kind": "Scatter",
        "x": "GAD_Total",
        "y": "GAD_Total",
        "group": None,
        "facet": None,
        "method": "pearson",
        "confidence": 0.95,
        "bins": 10,
        "regression": False,
        "confidence_interval": False,
    }
    service = WebProjectService.prepared_demo()
    project = service.active_project
    assert project is not None
    project.add_derived(
        "synthetic_followup",
        project.frame["GAD_Total"] * 0.8
        + pd.Series(range(len(project.frame)), index=project.frame.index) * 0.05,
        inputs=("GAD_Total",),
        definition={"operation": "deterministic_test_transform"},
    )
    specification["y"] = "synthetic_followup"
    panel = build_exploration_panel(
        project.frame, specification, {"title": "Saved descriptive association"}
    )
    result = AnalysisResult(
        "data_exploration",
        inputs=panel["inputs"],
        settings=specification,
        results={"effective_n": panel["n"]},
        tables={
            **panel["tables"],
            "row_narratives": pd.DataFrame(
                {
                    "source_index": project.frame.index,
                    "narrative_text": project.frame["reflection"].to_numpy(),
                }
            ),
        },
        figures={"exploration": panel["figure"]},
    )
    exploration = project.save_analysis(result, "Saved descriptive association")
    return service, exploration.id


def test_report_revision_archive_exports_and_sensitive_artifact_disclosure():
    service, exploration_id = report_project_service()
    project = service.active_project
    assert project is not None
    client = TestClient(create_app(service=service))
    selected = [PROJECTION_ID, exploration_id]
    created = client.post(
        "/api/v1/reports",
        json={
            "name": "Multi-family alpha report",
            "analysis_ids": selected,
            "researcher_note": "This note is researcher-authored and deliberately cautious.",
            "expected_revision": project.revision,
        },
    )
    assert created.status_code == 200, created.text
    report = created.json()
    first_id = report["report_id"]
    assert report["analysis_ids"] == selected
    assert "no statistical-significance filter" in report["html"]
    assert "researcher-authored" in report["html"]
    assert str(project.analyses[exploration_id].result.results["effective_n"]) in report["markdown"]

    blocks = report["blocks"]
    figure = next(block for block in blocks if block["kind"] == "figure")
    figure["placement"] = "appendix"
    hidden = next(block for block in blocks if block["kind"] == "analysis")
    hidden["visible"] = False
    reordered = [blocks[-1], *blocks[:-1]]
    revised = client.post(
        "/api/v1/reports/revisions",
        json={
            "report_id": first_id,
            "name": "Multi-family alpha report · revision 2",
            "blocks": reordered,
            "researcher_note": "Revised researcher note.",
            "expected_revision": report["project_revision"],
        },
    )
    assert revised.status_code == 200, revised.text
    revision = revised.json()
    second_id = revision["report_id"]
    assert second_id != first_id and revision["report_revision"] == 2
    assert project.analyses[first_id].result.settings["report_revision"] == 1
    assert (
        project.analyses[first_id].result.settings["blocks"]
        != project.analyses[second_id].result.settings["blocks"]
    )

    html = client.post(
        "/api/v1/reports/export/html", json={"report_id": second_id, "include_data": False}
    )
    markdown = client.post(
        "/api/v1/reports/export/markdown", json={"report_id": second_id, "include_data": False}
    )
    bundle_response = client.post(
        "/api/v1/reports/export/bundle", json={"report_id": second_id, "include_data": False}
    )
    assert html.status_code == markdown.status_code == bundle_response.status_code == 200
    assert "Supporting appendix" in html.text and "Supporting appendix" in markdown.text
    with ZipFile(BytesIO(bundle_response.content)) as archive:
        names = set(archive.namelist())
        assert {
            "report.html",
            "report.md",
            "manifest.json",
            "disclosure.json",
            "reproduce.py",
        } <= names
        assert "dataset.json" not in names
        manifest = json.loads(archive.read("manifest.json"))
        disclosure = json.loads(archive.read("disclosure.json"))
        assert manifest["report_analysis_ids"] == selected
        assert len(manifest["analyses"]) == len(project.analyses)
        assert disclosure["uploaded_dataset_included"] is False
        assert disclosure["row_level_result_artifacts_present"] is True
        assert any(
            item["artifact"] == "table:row_narratives" for item in disclosure["row_level_artifacts"]
        )
        assert "may still contain participant-level" in disclosure["warning"]

    _, archive = service.export_archive()
    reopened = load_project_archive(archive)
    assert (
        reopened.analyses[second_id].result.settings["researcher_note"]
        == "Revised researcher note."
    )
    assert reopened.analyses[second_id].result.settings["blocks"] == reordered
    reopened_service = WebProjectService(project=reopened, dirty=False)
    restored = TestClient(create_app(service=reopened_service)).post(
        "/api/v1/reports/get", json={"report_id": second_id}
    )
    assert restored.status_code == 200 and restored.json()["report_revision"] == 2


def test_invalid_report_sources_and_figure_pins_fail_without_mutation():
    service, exploration_id = report_project_service()
    project = service.active_project
    assert project is not None
    client = TestClient(create_app(service=service))
    before_revision, before_count = project.revision, len(project.analyses)
    missing = client.post(
        "/api/v1/reports",
        json={
            "name": "Invalid",
            "analysis_ids": ["missing-result"],
            "researcher_note": "",
            "expected_revision": before_revision,
        },
    )
    assert missing.status_code == 400
    assert project.revision == before_revision and len(project.analyses) == before_count

    created = client.post(
        "/api/v1/reports",
        json={
            "name": "Valid",
            "analysis_ids": [exploration_id],
            "researcher_note": "",
            "expected_revision": project.revision,
        },
    ).json()
    blocks = created["blocks"]
    figure = next(block for block in blocks if block["kind"] == "figure")
    figure["figure_name"] = "invented"
    revision_before, count_before = project.revision, len(project.analyses)
    failed = client.post(
        "/api/v1/reports/revisions",
        json={
            "report_id": created["report_id"],
            "name": "Must fail",
            "blocks": blocks,
            "researcher_note": "",
            "expected_revision": revision_before,
        },
    )
    assert failed.status_code == 400
    assert project.revision == revision_before and len(project.analyses) == count_before


def test_composed_package_replays_a_supported_selected_analysis(tmp_path):
    project = ProjectState("Composed replay")
    project.load_dataset(
        pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [1.5, 2.2, 2.7, 4.4, 5.1, 6.3]}),
        "replay.csv",
    )
    configuration = {
        "analysis_type": "data_exploration",
        "inputs": ["x", "y"],
        "settings": {
            "kind": "Scatter",
            "x": "x",
            "y": "y",
            "method": "pearson",
            "group": None,
            "facet": None,
            "appearance": {"title": "Replay scatter"},
            "bins": 10,
            "regression": True,
            "confidence_interval": False,
            "confidence": 0.95,
            "bandwidth": "scott",
        },
    }
    saved = project.save_analysis(
        replay_analysis(project, configuration), "Replayable descriptive result"
    )
    report_result = make_report_result(
        project, analysis_ids=[saved.id], blocks=default_blocks(project, [saved.id])
    )
    with ZipFile(
        BytesIO(build_composed_bundle(project, report_result, include_data=True))
    ) as archive:
        archive.extractall(tmp_path)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    outcome = subprocess.run(
        [sys.executable, str(tmp_path / "reproduce.py")],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert outcome.returncode == 0, outcome.stdout + outcome.stderr
    statuses = json.loads((tmp_path / "reproduced" / "replay_status.json").read_text())
    assert statuses == [
        {
            "id": saved.id,
            "analysis_type": "data_exploration",
            "status": "completed",
            "requested": True,
        }
    ]


def test_report_preview_is_nonmutating_and_figure_revision_update_is_deliberate():
    service, exploration_id = report_project_service()
    project = service.active_project
    client = TestClient(create_app(service=service))
    first = client.post(
        "/api/v1/saved-figures/revisions",
        json={
            "object_id": f"figure:{exploration_id}:exploration",
            "name": "Report figure v1",
            "appearance": {
                "title": "Pinned v1",
                "template": "plotly_white",
                "show_legend": True,
                "height": 520,
                "font_family": "Arial",
                "font_size": 14,
                "paper_bgcolor": "white",
                "plot_bgcolor": "white",
                "show_panel_letters": True,
                "horizontal_spacing": 0.1,
                "vertical_spacing": 0.14,
            },
            "expected_revision": project.revision,
        },
    ).json()
    first_id = first["analysis_id"]
    second = client.post(
        "/api/v1/saved-figures/revisions",
        json={
            "object_id": f"figure:{first_id}:figure",
            "name": "Report figure v2",
            "appearance": {
                "title": "Pinned v2",
                "template": "plotly_white",
                "show_legend": True,
                "height": 520,
                "font_family": "Arial",
                "font_size": 14,
                "paper_bgcolor": "white",
                "plot_bgcolor": "white",
                "show_panel_letters": True,
                "horizontal_spacing": 0.1,
                "vertical_spacing": 0.14,
            },
            "expected_revision": first["project"]["revision"],
        },
    ).json()
    second_id = second["analysis_id"]
    report = client.post(
        "/api/v1/reports",
        json={
            "name": "Pinned figure report",
            "analysis_ids": [first_id],
            "researcher_note": "",
            "expected_revision": second["project"]["revision"],
        },
    ).json()
    pinned = next(block for block in report["blocks"] if block["kind"] == "figure")
    assert pinned["source_id"] == first_id and pinned["source_revision"] == 1
    assert (
        pinned["source_status"] == "newer_revision_available"
        and pinned["newer_source_id"] == second_id
    )

    before_revision, before_count = project.revision, len(project.analyses)
    edited = []
    for block in report["blocks"]:
        block = dict(block)
        if block["source_id"] == first_id:
            block.update(
                source_id=second_id,
                source_fingerprint=None,
                source_revision=None,
                source_status="pinned",
                newer_source_id=None,
            )
        edited.append(block)
    preview = client.post(
        "/api/v1/reports/preview",
        json={
            "report_id": report["report_id"],
            "blocks": edited,
            "researcher_note": "Authored but unsaved.",
        },
    )
    assert preview.status_code == 200, preview.text
    assert project.revision == before_revision and len(project.analyses) == before_count
    assert f"data-source-id='{second_id}'" in preview.json()["html"]
    assert "Authored but unsaved." in preview.json()["html"]


def test_bundle_can_omit_flagged_row_level_artifacts_and_records_checksums():
    service, exploration_id = report_project_service()
    project = service.active_project
    client = TestClient(create_app(service=service))
    report = client.post(
        "/api/v1/reports",
        json={
            "name": "Privacy preflight",
            "analysis_ids": [exploration_id],
            "researcher_note": "Synthetic participant quote",
            "expected_revision": project.revision,
        },
    ).json()
    response = client.post(
        "/api/v1/reports/export/bundle",
        json={
            "report_id": report["report_id"],
            "include_data": False,
            "omit_sensitive": True,
        },
    )
    assert response.status_code == 200, response.text
    with ZipFile(BytesIO(response.content)) as archive:
        names = set(archive.namelist())
        assert "package-checksums.json" in names and "dataset.json" not in names
        disclosure = json.loads(archive.read("disclosure.json"))
        manifest = json.loads(archive.read("manifest.json"))
        assert disclosure["privacy_filter_requested"] is True
        assert disclosure["authored_report_text_present"] is True
        assert disclosure["activity_history_present"] is False
        assert any("row_narratives" in path for path in disclosure["sensitive_artifacts_omitted"])
        assert (
            manifest["selection_scope"]["omitted_artifacts"]
            == disclosure["sensitive_artifacts_omitted"]
        )
