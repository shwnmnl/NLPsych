import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.shared import AnalysisResult
from nlpsych_web.api import create_app
from nlpsych_web.demo import REPORT_ID, STRUCTURE_ID
from nlpsych_web.service import WebProjectService


@pytest.fixture(scope="module")
def prepared():
    service = WebProjectService.prepared_demo()
    return service, TestClient(create_app(service=service))


def test_demo_exposes_typed_real_scientific_viewers_without_mutating(prepared):
    service, client = prepared
    project = service.active_project
    before = (project.revision, len(project.analyses), tuple(project.analyses))
    objects = client.get("/api/v1/project").json()["objects"]
    wanted = {
        "representation",
        "projection",
        "scale_scoring",
        "reliability",
        "factor_assessment",
        "efa",
        "structure",
        "prediction",
        "prediction_experiment",
    }
    by_type = {}
    for item in objects:
        if item["id"] not in project.analyses:
            continue
        subtype = project.analyses[item["id"]].analysis_type
        if subtype in wanted and subtype not in by_type:
            by_type[subtype] = client.get(f"/api/v1/objects/{item['id']}").json()
    assert wanted <= set(by_type)
    assert by_type["representation"]["view"]["metrics"][1]["label"] == "Dimensions"
    assert by_type["projection"]["view"]["figure"]["data"]
    assert by_type["reliability"]["view"]["metrics"][0]["label"] == "Alpha"
    assert "Not computed" in {
        metric.get("note") for metric in by_type["reliability"]["view"]["metrics"]
    }
    assert by_type["prediction_experiment"]["view"]["tables"]["outcomes"]["rows"] >= 3
    assert by_type["structure"]["object"]["id"] == STRUCTURE_ID
    assert by_type["structure"]["view"]["metrics"][-1]["value"] == 3
    assert set(by_type["structure"]["view"]["figures"]) == {
        "document_map",
        "topic_sizes",
        "barchart",
        "intertopic_map",
        "heatmap",
        "hierarchy",
        "term_rank",
        "documents",
    }
    assert by_type["structure"]["view"]["tables"]["assignments"]["rows"] == 48
    assert (
        "No separate untouched final test set is claimed."
        in by_type["prediction"]["view"]["sections"][-1]["items"]
    )
    assert (project.revision, len(project.analyses), tuple(project.analyses)) == before


def test_parent_child_navigation_and_static_contract_match(prepared):
    service, _ = prepared
    project = service.active_project
    parent_id = next(
        identifier
        for identifier, saved in project.analyses.items()
        if saved.analysis_type == "prediction_experiment"
    )
    parent = service.object_detail(parent_id)
    child_ids = set(project.analyses[parent_id].result.results["outcome_analysis_ids"].values())
    assert child_ids <= {item.id for item in parent.view.related}
    assert parent.view.figure is None
    assert not any(item.kind == "figure" for item in parent.view.related)
    child = service.object_detail(next(iter(child_ids)))
    assert parent_id in {item.id for item in child.view.related}
    assert child.view.figure is not None
    assert any("grouped cross-validation" in notice for notice in child.view.notices)
    static = service.static_bundle()
    assert static["object_details"][parent_id]["analysis_type"] == "prediction_experiment"
    assert static["object_details"][parent_id]["view"] == parent.view.model_dump(mode="json")


def test_prepared_report_spans_demo_workflows_and_is_static_loadable(prepared):
    service, _ = prepared
    report = service.report(REPORT_ID)
    source_types = {
        service.active_project.analyses[identifier].analysis_type
        for identifier in report.analysis_ids
    }
    assert source_types == {
        "representation",
        "projection",
        "structure",
        "scale_scoring",
        "reliability",
        "efa",
        "prediction_experiment",
    }
    assert len(report.blocks) == 12
    assert sum(block.kind == "figure" for block in report.blocks) == 1
    assert sum(block.kind == "researcher_text" for block in report.blocks) == 1
    assert "Prepared demonstration scope" in report.html
    assert "no statistical-significance filter was applied" in report.html
    static = service.static_bundle()
    assert static["reports"][REPORT_ID]["html"] == report.html
    assert "nlpsych-report-figure-" in report.html
    assert any(
        item["id"] == REPORT_ID and item["kind"] == "report"
        for item in static["project"]["objects"]
    )


def test_project_contract_exposes_analysis_subtypes_for_explicit_ui_hierarchy(prepared):
    service, client = prepared
    objects = client.get("/api/v1/project").json()["objects"]
    experiment = next(
        item for item in objects if item.get("analysis_type") == "prediction_experiment"
    )
    child_ids = set(
        service.active_project.analyses[experiment["id"]]
        .result.results["outcome_analysis_ids"]
        .values()
    )
    assert child_ids <= {
        item["id"] for item in objects if item.get("analysis_type") == "prediction"
    }
    assert all(
        item.get("analysis_type") == "figure" for item in objects if item["kind"] == "figure"
    )


def test_structure_and_unknown_subtypes_are_truthful_fallbacks(prepared):
    service, _ = prepared
    project = service.active_project
    structure = project.save_analysis(
        AnalysisResult("structure", results={"status": "not_run"}), "Structure unavailable"
    )
    unknown = project.save_analysis(
        AnalysisResult("custom_future_analysis", results={"value": 2}), "Future result"
    )
    structure_view = service.object_detail(structure.id)
    unknown_view = service.object_detail(unknown.id)
    assert structure_view.view.view_type == "structure"
    assert any("No persisted topic summary" in notice for notice in structure_view.view.notices)
    assert unknown_view.analysis_type == "custom_future_analysis"
    assert unknown_view.view.view_type == "fallback"
    assert any(
        "No specialized scientific renderer" in item
        for section in unknown_view.view.sections
        for item in section.items
    )


def test_topic_solution_reports_the_share_of_responses_in_no_topic():
    service = WebProjectService.prepared_demo()
    structure = next(item for item in service.project().objects if item.kind == "structure")
    metrics = {metric.label: metric for metric in service.object_detail(structure.id).view.metrics}
    unassigned = metrics["Not in any topic"]
    assert str(unassigned.value).endswith("%)")
    assert "fit no topic" in unassigned.note
