import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych_web.api import create_app
from nlpsych_web.service import WebProjectService
from tests.fixtures.synthetic_study import make_study_project

ITEMS = ["anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"]
WELLBEING = ["wellbeing_1", "wellbeing_2", "wellbeing_3", "wellbeing_4r"]


def measures_client():
    return TestClient(
        create_app(service=WebProjectService(project=make_study_project(), dirty=False))
    )


def test_real_scale_reliability_and_efa_persist_through_safe_archive():
    client = measures_client()
    project = client.get("/api/v1/project").json()
    source_hash = project["data_hash"]
    preview = client.post(
        "/api/v1/measures/scales/preview",
        json={
            "name": "anxiety_score",
            "items": ITEMS,
            "minimum": 1,
            "maximum": 5,
            "item_ranges": {item: [1, 5] for item in ITEMS},
            "reverse_items": ["anxiety_3r"],
            "scoring": "mean",
            "max_missing_fraction": 0.25,
            "expected_revision": project["revision"],
        },
    )
    assert preview.status_code == 200
    assert preview.json()["analysis_id"] is None
    assert preview.json()["tables"]["observed_items"]["rows"] == 48
    assert client.get("/api/v1/project").json()["revision"] == project["revision"]
    invalid = client.post(
        "/api/v1/measures/scales",
        json={
            "name": "anxiety_score",
            "items": ITEMS,
            "minimum": 1,
            "maximum": 4,
            "reverse_items": ["anxiety_3r"],
            "scoring": "mean",
            "max_missing_fraction": 0.25,
            "expected_revision": project["revision"],
        },
    )
    assert invalid.status_code == 400
    assert "never clipped" in invalid.json()["error"]["message"]
    assert client.get("/api/v1/project").json()["data_hash"] == source_hash

    scored = client.post(
        "/api/v1/measures/scales",
        json={
            "name": "anxiety_score",
            "items": ITEMS,
            "minimum": 1,
            "maximum": 5,
            "reverse_items": ["anxiety_3r"],
            "scoring": "mean",
            "max_missing_fraction": 0.25,
            "subscales": {"anxiety_pair": ["anxiety_1", "anxiety_2"]},
            "expected_revision": project["revision"],
        },
    )
    assert scored.status_code == 200
    score_payload = scored.json()
    assert set(score_payload["created_variables"]) == {"anxiety_score", "anxiety_pair"}
    assert score_payload["tables"]["scores"]["rows"] == 48
    assert score_payload["project"]["data_hash"] == source_hash

    second = client.post(
        "/api/v1/measures/scales",
        json={
            "name": "wellbeing_score",
            "items": WELLBEING,
            "minimum": 1,
            "maximum": 5,
            "reverse_items": ["wellbeing_4r"],
            "scoring": "sum",
            "max_missing_fraction": 0.25,
            "prorate": True,
            "expected_revision": score_payload["project"]["revision"],
        },
    )
    assert second.status_code == 200
    second_payload = second.json()
    assert second_payload["created_variables"] == ["wellbeing_score"]

    reliability = client.post(
        "/api/v1/measures/reliability",
        json={
            "name": "Anxiety internal consistency",
            "items": ITEMS,
            "scale_name": "anxiety_score",
            "omega": False,
            "expected_revision": second_payload["project"]["revision"],
        },
    )
    assert reliability.status_code == 200
    reliability_payload = reliability.json()
    assert reliability_payload["results"]["n_items"] == 4
    assert reliability_payload["results"]["alpha"] is not None
    assert any(
        item["code"] == "reliability_assumptions" for item in reliability_payload["diagnostics"]
    )

    assessment = client.post(
        "/api/v1/measures/factor",
        json={
            "name": "Anxiety factor assessment",
            "items": ITEMS,
            "operation": "assessment",
            "correlation": "pearson",
            "parallel_iterations": 20,
            "seed": 73,
            "expected_revision": reliability_payload["project"]["revision"],
        },
    )
    assert assessment.status_code == 200
    assessment_payload = assessment.json()
    assert {"kmo", "parallel_components", "map_components"} <= set(assessment_payload["results"])
    assert {"scree", "parallel_analysis", "map"} <= set(assessment_payload["tables"])
    assert "scree_parallel" in assessment_payload["figures"]

    fitted = client.post(
        "/api/v1/measures/factor",
        json={
            "name": "Anxiety one-factor EFA",
            "items": ITEMS,
            "operation": "fit",
            "correlation": "pearson",
            "n_factors": 1,
            "extraction": "pa",
            "rotation": "none",
            "score_method": "regression",
            "parallel_iterations": 20,
            "seed": 73,
            "apply_scores": True,
            "score_prefix": "anxiety_efa",
            "expected_revision": assessment_payload["project"]["revision"],
        },
    )
    assert fitted.status_code == 200
    fitted_payload = fitted.json()
    assert fitted_payload["results"]["converged"] is True
    assert fitted_payload["results"]["admissible"] is True
    assert fitted_payload["created_variables"] == ["anxiety_efa_factor_1"]
    assert {"loadings", "item_diagnostics", "factor_scores", "residual_correlations"} <= set(
        fitted_payload["tables"]
    )
    assert {"loadings", "residual_correlations"} <= set(fitted_payload["figures"])
    assert fitted_payload["project"]["objects"]

    archive = client.get("/api/v1/projects/archive").content
    reopened_service = WebProjectService()
    reopened = TestClient(create_app(service=reopened_service))
    assert reopened.post("/api/v1/projects/archive", content=archive).status_code == 200
    reopened_project = reopened.get("/api/v1/project").json()
    assert reopened_project["data_hash"] == source_hash
    assert {"anxiety_score", "anxiety_pair", "wellbeing_score", "anxiety_efa_factor_1"} <= {
        item["name"] for item in reopened_project["objects"] if item["kind"] == "derived_variable"
    }
    detail = reopened.get(f"/api/v1/objects/{fitted_payload['analysis_id']}")
    assert detail.status_code == 200
    assert detail.json()["summary"]["table_previews"]["loadings"]["records"]
    restored = reopened_service._project
    assert (
        restored.derived_variables["anxiety_efa_factor_1"].definition["efa_analysis_id"]
        == fitted_payload["analysis_id"]
    )


def test_equivalent_scale_preview_points_to_saved_result_without_mutation():
    client = measures_client()
    project = client.get("/api/v1/project").json()
    request = {
        "name": "anxiety_score",
        "items": ITEMS,
        "minimum": 1,
        "maximum": 5,
        "reverse_items": ["anxiety_3r"],
        "max_missing_fraction": 0.25,
        "expected_revision": project["revision"],
    }
    saved = client.post("/api/v1/measures/scales", json=request).json()
    request["expected_revision"] = saved["project"]["revision"]
    before = client.get("/api/v1/project").json()
    preview = client.post("/api/v1/measures/scales/preview", json=request)
    assert preview.status_code == 200
    assert preview.json()["analysis_id"] == saved["analysis_id"]
    after = client.get("/api/v1/project").json()
    assert after["revision"] == before["revision"] and after["data_hash"] == before["data_hash"]


def test_scale_revision_collision_and_invalid_factor_options_are_typed():
    client = measures_client()
    project = client.get("/api/v1/project").json()
    first = client.post(
        "/api/v1/measures/scales",
        json={
            "name": "first",
            "items": ITEMS,
            "minimum": 1,
            "maximum": 5,
            "expected_revision": project["revision"],
        },
    )
    assert first.status_code == 200
    stale = client.post(
        "/api/v1/measures/scales",
        json={
            "name": "second",
            "items": ITEMS,
            "minimum": 1,
            "maximum": 5,
            "expected_revision": project["revision"],
        },
    )
    assert stale.status_code == 409
    current = first.json()["project"]
    invalid = client.post(
        "/api/v1/measures/factor",
        json={
            "items": ITEMS,
            "operation": "fit",
            "correlation": "spearman",
            "extraction": "ml",
            "expected_revision": current["revision"],
        },
    )
    assert invalid.status_code == 400
    assert invalid.json()["error"]["code"] == "factor_invalid"


def test_scale_page_leads_with_an_answer_and_exports_code_that_reproduces_scores():
    """The scale's page: verdict, item checks, subscales and Python/R scoring that match the app."""
    client = measures_client()
    project = client.get("/api/v1/project").json()
    spec = {
        "name": "anxiety_score",
        "items": ITEMS,
        "minimum": 1,
        "maximum": 5,
        "reverse_items": [],
        "scoring": "sum",
        "prorate": True,
        "max_missing_fraction": 0.25,
        "subscales": {"anxiety_core": ["anxiety_1", "anxiety_2"]},
        "expected_revision": project["revision"],
    }
    preview = client.post("/api/v1/measures/scales/preview", json=spec).json()
    assert preview["story"]["verdict"] == "ready"
    assert preview["story"]["export"]["python_checked"] is None  # previews skip the checks
    # In this synthetic study anxiety_3r is keyed like the others: reversing it is the mistake.
    reversed_story = client.post(
        "/api/v1/measures/scales/preview", json={**spec, "reverse_items": ["anxiety_3r"]}
    ).json()["story"]
    assert reversed_story["verdict"] == "check"
    assert reversed_story["suggestions"][0]["item"] == "anxiety_3r"
    assert reversed_story["suggestions"][0]["action"] == "unreverse"
    assert client.post("/api/v1/measures/scales", json=spec).status_code == 200
    story = client.get("/api/v1/objects/scale:anxiety_score").json()["view"]["story"]
    assert story["headline"].startswith("Everyone has a score")
    assert [score["name"] for score in story["scores"]] == ["anxiety_score", "anxiety_core"]
    assert story["subscales"][0]["alpha"] is not None
    assert story["structure"]["retained"] == 1
    assert story["export"]["python_checked"] is True
    assert story["export"]["r_checked"] in (True, None)  # None only where R is not installed
    assert "def score_anxiety_score(df" in story["export"]["python"]
    assert "score_anxiety_score <- function(df)" in story["export"]["r"]
    assert "prorated sum of 4 items" in story["methods_text"]


def test_item_structure_results_read_answer_first():
    client = measures_client()
    project = client.get("/api/v1/project").json()
    response = client.post(
        "/api/v1/measures/factor",
        json={
            "name": "Anxiety structure",
            "items": ITEMS,
            "operation": "fit",
            "n_factors": 1,
            "parallel_iterations": 20,
            "apply_scores": False,
            "expected_revision": project["revision"],
        },
    ).json()
    story = client.get(f"/api/v1/objects/{response['analysis_id']}").json()["view"]["story"]
    assert story["kind"] == "efa"
    assert story["headline"] == "These four items measure one thing."
    assert [method["method"] for method in story["methods"]][:2] == [
        "Parallel analysis",
        "Velicer's MAP",
    ]
    assert len(story["loadings"]["rows"]) == 4
