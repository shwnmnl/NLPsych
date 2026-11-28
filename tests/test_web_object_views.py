import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.shared import AnalysisResult
from nlpsych_web.api import create_app
from nlpsych_web.service import WebProjectService


@pytest.fixture(scope="module")
def prepared():
    service = WebProjectService.prepared_demo()
    return service, TestClient(create_app(service=service))


def _by_type(project, analysis_type):
    return next(
        identifier
        for identifier, saved in project.analyses.items()
        if saved.analysis_type == analysis_type
    )


def test_example_has_a_typed_viewer_for_every_workflow_without_mutating(prepared):
    service, client = prepared
    project = service.active_project
    before = (project.revision, len(project.analyses), tuple(project.analyses))
    objects = client.get("/api/v1/project").json()["objects"]
    wanted = {
        "data_exploration",
        "representation",
        "projection",
        "representation_comparison",
        "scale_scoring",
        "reliability",
        "factor_assessment",
        "efa",
        "structure_search",
        "structure",
        "structure_stability",
        "prediction",
        "prediction_experiment",
        "figure",
        "multipanel",
        "report",
    }
    by_type = {}
    for item in objects:
        if item["id"] not in project.analyses:
            continue
        subtype = project.analyses[item["id"]].analysis_type
        if subtype in wanted and subtype not in by_type:
            response = client.get(f"/api/v1/objects/{item['id']}")
            assert response.status_code == 200, (subtype, response.text)
            by_type[subtype] = response.json()
    assert wanted == set(by_type)
    assert by_type["representation"]["view"]["metrics"][1]["label"] == "Dimensions"
    assert by_type["projection"]["view"]["figure"]["data"]
    assert by_type["reliability"]["view"]["metrics"][0]["label"] == "Alpha"
    structure = by_type["structure"]["view"]
    assert structure["metrics"][-1]["value"] == 3
    # Model-dependent figures were built before saving; project files do not keep the model.
    assert {"barchart", "intertopic_map", "heatmap", "hierarchy", "term_rank", "documents"} <= set(
        structure["figures"]
    )
    assert structure["tables"]["assignments"]["rows"] == 48
    annotations = project.configurations["structure_topic_annotations"][
        _by_type(project, "structure")
    ]
    assert {item["label"] for item in annotations.values()} == {
        "Scanning for threat",
        "Making sense of reactions",
        "Staying grounded",
    }
    assert {"topic_id", "topic_label", "synthetic_anxiety", "age", "wave"} <= set(project.frame)
    assert (project.revision, len(project.analyses), tuple(project.analyses)) == before


def test_example_modeling_carries_its_statistical_tests(prepared):
    service, _ = prepared
    project = service.active_project
    experiments = {
        saved.name: saved
        for saved in project.analyses.values()
        if saved.analysis_type == "prediction_experiment"
    }
    assert len(experiments) == 2
    for experiment in experiments.values():
        for child_id in experiment.result.results["outcome_analysis_ids"].values():
            inference = project.analyses[child_id].result.tables["inference"]
            assert inference["p_value"].notna().any()
    holdout = next(
        saved.result
        for saved in project.analyses.values()
        if "paired_conditional_intervals" in saved.result.tables
    )
    incremental = holdout.tables["inference"].query(
        "hypothesis_family == 'incremental_performance'"
    )
    assert len(incremental) == 1 and incremental["p_value"].iloc[0] < 0.05
    assert bool(holdout.tables["paired_conditional_intervals"]["supported"].iloc[0])


def test_parent_child_navigation_and_static_contract_match(prepared):
    service, _ = prepared
    project = service.active_project
    parent_id = _by_type(project, "prediction_experiment")
    parent = service.object_detail(parent_id)
    child_ids = set(project.analyses[parent_id].result.results["outcome_analysis_ids"].values())
    assert child_ids <= {item.id for item in parent.view.related}
    assert parent.view.figure is None
    assert not any(item.kind == "figure" for item in parent.view.related)
    child = service.object_detail(next(iter(child_ids)))
    assert parent_id in {item.id for item in child.view.related}
    assert child.view.figure is not None
    static = service.static_bundle()
    assert static["object_details"][parent_id]["analysis_type"] == "prediction_experiment"
    assert static["object_details"][parent_id]["view"] == parent.view.model_dump(mode="json")


def test_example_report_spans_every_workflow_and_the_static_demo_has_everything(prepared):
    service, _ = prepared
    project = service.active_project
    report_id = _by_type(project, "report")
    report = service.report(report_id)
    source_types = {
        project.analyses[identifier].analysis_type for identifier in report.analysis_ids
    }
    assert source_types == {
        "data_exploration",
        "representation",
        "projection",
        "representation_comparison",
        "scale_scoring",
        "reliability",
        "efa",
        "structure_search",
        "structure",
        "structure_stability",
        "prediction_experiment",
        "figure",
        "multipanel",
    }
    assert report.blocks[0].kind == "researcher_text"
    assert "About this example" in report.html and "nlpsych-report-figure-" in report.html
    static = service.static_bundle()
    # The static demo borrows the app's Plotly instead of embedding a 4.5 MB copy per report.
    static_html = static["reports"][report_id]["html"]
    assert "window.parent.NLPSYCH_PLOTLY" in static_html and len(static_html) < len(report.html) / 5
    figure_ids = report.html.count("nlpsych-report-figure-")
    assert figure_ids > 0 and static_html.count("nlpsych-report-figure-") == figure_ids
    for kind in ("figure", "multipanel"):
        identifier = _by_type(project, kind)
        assert static["saved_figures"][identifier]["object_id"] == identifier
    assert static["dataset_review"]["source_rows"] == 48
    assert "load_project_archive" in static["reproduction"]["code"]


def test_example_project_reproduces(prepared):
    """The shipped example must replay exactly with the current code (regenerate it if not)."""
    from nlpsych.reporting import verify_project

    service, _ = prepared
    table = verify_project(service.active_project)
    status = dict(zip(table["analysis_type"] + ":" + table["name"], table["status"]))
    expected_unreplayable = {"representation", "factor_assessment"}
    problems = {
        key: value
        for key, value in status.items()
        if value not in {"matches", "not applicable"}
        and not (value == "not replayable" and key.split(":")[0] in expected_unreplayable)
    }
    assert not problems, table.loc[~table["status"].isin(["matches", "not applicable"])]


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
        item.get("analysis_type") in {"figure", "multipanel", "data_exploration"}
        for item in objects
        if item["kind"] == "figure"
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


def test_modeling_results_lead_with_a_plain_language_story():
    """Every saved modeling result carries an answer, its checks and a methods paragraph."""
    service = WebProjectService.prepared_demo()
    stories = {
        item.name: service.object_detail(item.id).view.story
        for item in service.project().objects
        if item.analysis_type in {"prediction", "prediction_experiment"}
    }
    comparison = stories["Does text add to age and wave? · GAD_Total"]
    assert comparison["verdict"] == "supported"
    assert comparison["headline"] == "Covariates + text predicted GAD_Total better than Covariates."
    assert comparison["paired"]["favours_candidate"] and comparison["paired"]["lower"] > 0
    assert comparison["validation"]["kind"] == "holdout"
    assert comparison["validation"]["n_test"] + comparison["validation"]["n_development"] == 48
    assert "held out as a test set" in comparison["methods_text"]
    single = stories["Does text predict anxiety and reflection? · reflection_score"]
    assert single["permutation"]["runs"] == len(single["permutation"]["null"]) == 199
    assert single["permutation"]["p_adjusted"] >= single["permutation"]["p"]
    assert len(single["validation"]["layout"]) == single["validation"]["folds"] == 4
    assert set(single["fold_scores"]["models"]) == {"Text"}
    assert "4-fold cross-validation, repeated 3 times" in single["methods_text"]
    experiment = stories["Does text predict anxiety and reflection?"]
    assert (
        experiment["headline"]
        == "Text predicted GAD_Total and reflection_score better than chance."
    )
    assert [item["outcome"] for item in experiment["outcomes"]] == ["GAD_Total", "reflection_score"]


def test_topic_solutions_read_answer_first_with_their_checks_attached():
    from nlpsych_web.service import WebProjectService

    service = WebProjectService.prepared_demo()
    project = service._require_project()
    solution = next(item for item in project.analyses.values() if item.analysis_type == "structure")
    story = service.object_detail(solution.id).view.story
    assert story["headline"].startswith("The 48 responses fall into three topics")
    # The example's real embeddings give topics that only partly survive refits; the answer
    # must say so rather than call them stable.
    assert story["stability"]["runs"] == 3
    assert story["verdict"] == ("ready" if story["stability"]["stable"] == 3 else "check")
    assert story["search"]["fitted_size"] in story["search"]["same_sizes"]
    assert story["topics"][0]["quotes"]
    assert "gives" in story["search"]["text"] or "give" in story["search"]["text"]
    assert "BERTopic" in story["methods_text"]
    view = service.object_detail(solution.id).view
    assert "annotations" in view.tables  # researcher names still reach the page


def test_text_representations_and_model_comparisons_read_answer_first():
    from nlpsych_web.service import WebProjectService

    service = WebProjectService.prepared_demo()
    project = service._require_project()
    story = service.object_detail("representation-synthetic-v1").view.story
    assert story["headline"] == "All 48 texts were turned into embeddings, and nothing was cut."
    assert story["model_id"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert story["dimensions"] == 384
    assert story["group_check"]["within"] > story["group_check"]["across"]
    first = story["picks"][0]
    assert len(first["neighbours"]) == 3
    assert (
        service.representation_neighbours("representation-synthetic-v1", first["id"])
        == (first["neighbours"])
    )
    comparison = next(
        item
        for item in project.analyses.values()
        if item.analysis_type == "representation_comparison"
    )
    compared = service.object_detail(comparison.id).view.story
    assert compared["names"] == ["MiniLM L6", "MPNet"]
    assert 0 < compared["agreement"] <= 1
    assert "representational similarity analysis" in compared["methods_text"]
