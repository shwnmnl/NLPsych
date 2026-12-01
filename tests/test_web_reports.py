import json
from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.data.exploration import build_exploration_panel
from nlpsych.project_io import load_project_archive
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

    html = client.post("/api/v1/reports/export/html", json={"report_id": second_id})
    markdown = client.post("/api/v1/reports/export/markdown", json={"report_id": second_id})
    assert html.status_code == markdown.status_code == 200
    assert "Supporting appendix" in html.text and "Supporting appendix" in markdown.text
    # The separate reproducibility ZIP was replaced by the .nlpsych project file.
    retired = client.post("/api/v1/reports/export/bundle", json={"report_id": second_id})
    assert retired.status_code == 400
    disclosure = client.post("/api/v1/reports/get", json={"report_id": second_id}).json()[
        "disclosure"
    ]
    assert disclosure["uploaded_dataset_included"] is False
    assert disclosure["row_level_result_artifacts_present"] is True
    assert any(
        item["artifact"] == "table:row_narratives" for item in disclosure["row_level_artifacts"]
    )
    assert "may still contain participant-level" in disclosure["warning"]
    with ZipFile(BytesIO(service.export_archive()[1])) as project_file:
        names = set(project_file.namelist())
        assert {"README.md", "reproducibility/manifest.json"} <= names
        assert any(name.startswith("reports/") and name.endswith(".html") for name in names)
        manifest = json.loads(project_file.read("reproducibility/manifest.json"))
        assert len(manifest["analyses"]) == len(project.analyses)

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


def test_report_pinning_a_topic_solution_survives_save_and_reopen():
    # A fitted topic model cannot be archived; the archive notes that in provenance, which
    # must not invalidate reports that pin the topic solution.
    from nlpsych.project import ProjectState
    from nlpsych.project_io import build_project_archive, load_project_archive
    from nlpsych.reporting import default_blocks, make_report_result, render_composed_html
    from nlpsych.reporting.composition import _source_fingerprint
    from nlpsych.structure import fit_structure
    from tests.test_structure import fake_fitter, fixture_data

    texts, embeddings, metadata = fixture_data()
    project = ProjectState("Topic report")
    project.load_dataset(pd.DataFrame({"response": texts}))
    representation = project.save_analysis(
        AnalysisResult(
            "representation",
            inputs=("response",),
            results={"texts": texts, "embeddings": embeddings, "metadata": metadata},
        ),
        "Representation",
    )
    settings = {
        "cluster_reduce_method": "pca",
        "cluster_reduce_n_components": 2,
        "hdbscan_min_cluster_size": 2,
    }
    structure = project.save_analysis(
        fit_structure(
            texts,
            embeddings,
            metadata,
            settings=settings,
            representation_id=representation.id,
            inputs=("response",),
            fitter=fake_fitter,
        ),
        "Topics",
    )
    report = make_report_result(
        project, analysis_ids=[structure.id], blocks=default_blocks(project, [structure.id])
    )
    saved_report = project.save_analysis(report, "Report")
    reopened = load_project_archive(build_project_archive(project))
    assert _source_fingerprint(reopened.analyses[structure.id]) == _source_fingerprint(structure)
    assert render_composed_html(reopened, reopened.analyses[saved_report.id].result)


def test_paper_draft_is_written_from_saved_results_by_templates():
    """The draft needs no data access beyond saved results and no text generation."""
    from pathlib import Path

    archive = Path(__file__).parents[1] / "src/nlpsych_web/fixtures/demo_project.nlpsych"
    project = load_project_archive(archive.read_bytes())
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    revision = client.get("/api/v1/project").json()["revision"]
    selected = [
        identifier
        for identifier, saved in project.analyses.items()
        if saved.analysis_type in {"prediction_experiment", "representation_comparison"}
    ]
    report = client.post(
        "/api/v1/reports",
        json={"name": "Draft", "analysis_ids": selected, "expected_revision": revision},
    ).json()
    draft = report["draft"]
    assert draft["summary"] and draft["methods"] and draft["questions"]
    question = draft["questions"][0]
    assert question["results"] and question["table"]["rows"]
    exported = client.post(
        "/api/v1/reports/export/draft-markdown", json={"report_id": report["report_id"]}
    )
    assert exported.status_code == 200
    text = exported.text
    assert "## Methods" in text and "## Results" in text and question["summary"] in text
    html = client.post("/api/v1/reports/export/draft-html", json={"report_id": report["report_id"]})
    assert html.status_code == 200 and "<h2>Summary</h2>" in html.text


def test_report_paragraphs_can_be_edited_in_place_and_restored():
    from pathlib import Path

    archive = Path(__file__).parents[1] / "src/nlpsych_web/fixtures/demo_project.nlpsych"
    project = load_project_archive(archive.read_bytes())
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    revision = client.get("/api/v1/project").json()["revision"]
    selected = [
        i for i, s in project.analyses.items() if s.analysis_type == "prediction_experiment"
    ]
    report = client.post(
        "/api/v1/reports",
        json={"name": "Draft", "analysis_ids": selected, "expected_revision": revision},
    ).json()
    target = report["draft"]["summary"][0]
    assert not target["edited"]
    revision = client.get("/api/v1/project").json()["revision"]
    edited = client.patch(
        "/api/v1/reports/paragraphs",
        json={
            "report_id": report["report_id"],
            "paragraph_id": target["id"],
            "text": "My own summary sentence.",
            "generated": target["generated"],
            "expected_revision": revision,
        },
    ).json()
    first = edited["draft"]["summary"][0]
    assert first["edited"] and not first["changed"] and first["text"] == "My own summary sentence."
    exported = client.post(
        "/api/v1/reports/export/draft-markdown", json={"report_id": report["report_id"]}
    )
    assert "My own summary sentence." in exported.text
    revision = client.get("/api/v1/project").json()["revision"]
    restored = client.patch(
        "/api/v1/reports/paragraphs",
        json={
            "report_id": report["report_id"],
            "paragraph_id": target["id"],
            "text": None,
            "expected_revision": revision,
        },
    ).json()
    assert restored["draft"]["summary"][0]["text"] == target["generated"]
