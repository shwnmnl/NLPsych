"""Cross-milestone scientific journey through only the public web API."""

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych_web.api import create_app
from nlpsych_web.demo import FIGURE_ID
from tests.fixtures.synthetic_study import make_multitext_study

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
ITEMS = ["anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"]


def _appearance(title: str) -> dict[str, object]:
    return {
        "title": title,
        "x_label": "Observed",
        "y_label": "Predicted",
        "template": "plotly_white",
        "show_legend": False,
        "height": 1080,
        "font_family": "Arial",
        "font_size": 14,
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "show_panel_letters": True,
        "horizontal_spacing": 0.10,
        "vertical_spacing": 0.14,
    }


def test_fresh_csv_to_reopened_report_bundle_real_scientific_journey(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    frame = make_multitext_study()
    rng = np.random.default_rng(20261025)
    for index in range(1, 6):
        frame[f"outcome_aux_{index}"] = (
            frame["outcome_symptom"] * (0.55 + index * 0.06)
            + frame["age"] * (0.02 * index)
            + rng.normal(0, 0.35 + index * 0.03, len(frame))
        )
    csv_input = frame.reset_index().to_csv(index=False).encode("utf-8")

    client = TestClient(create_app())
    created = client.post(
        "/api/v1/projects/dataset",
        params={"filename": "functional-alpha-e2e.csv"},
        content=csv_input,
        headers={"content-type": "text/csv"},
    )
    assert created.status_code == 200, created.text
    project = created.json()["project"]
    source_hash = project["data_hash"]

    roles = {
        "row_id": "identifier",
        "response_id": "identifier",
        "participant_id": "group",
        "group": "group",
        "narrative_primary": "text",
        "narrative_followup": "text",
        "outcome_symptom": "outcome",
        **{f"outcome_aux_{index}": "outcome" for index in range(1, 6)},
        **{item: "questionnaire_item" for item in ITEMS},
    }
    for column, role in roles.items():
        response = client.patch(
            f"/api/v1/data/roles/{column}",
            json={"role": role, "expected_revision": project["revision"]},
        )
        assert response.status_code == 200, response.text
        project = response.json()["project"]
    language = client.patch(
        "/api/v1/data/languages/narrative_primary",
        json={
            "language": "English",
            "model": "researcher-confirmed",
            "expected_revision": project["revision"],
        },
    )
    assert language.status_code == 200, language.text
    project = language.json()["project"]
    family = client.post(
        "/api/v1/data/item-families",
        json={
            "name": "anxiety",
            "columns": ITEMS,
            "expected_revision": project["revision"],
        },
    )
    assert family.status_code == 200, family.text
    project = family.json()["project"]

    score = client.post(
        "/api/v1/measures/scales",
        json={
            "name": "anxiety_score",
            "items": ITEMS,
            "minimum": 1,
            "maximum": 5,
            "reverse_items": ["anxiety_3r"],
            "scoring": "mean",
            "max_missing_fraction": 0.25,
            "expected_revision": project["revision"],
        },
    )
    assert score.status_code == 200, score.text
    score_body = score.json()
    score_id = score_body["analysis_id"]
    project = score_body["project"]
    first_source = frame.iloc[0]
    expected_first_score = np.mean(
        [
            first_source["anxiety_1"],
            first_source["anxiety_2"],
            6 - first_source["anxiety_3r"],
            first_source["anxiety_4"],
        ]
    )
    first_score = score_body["tables"]["scores"]["records"][0]["anxiety_score"]
    assert first_score == pytest.approx(expected_first_score)

    preview = client.post(
        "/api/v1/language/preview",
        json={
            "text_fields": ["narrative_primary"],
            "model_id": MODEL_ID,
            "local_files_only": True,
        },
    )
    if preview.status_code == 400 and preview.json()["error"]["code"] == "local_model_unavailable":
        pytest.skip("The acceptance encoder is not available in this machine's local cache.")
    assert preview.status_code == 200, preview.text
    representation = client.post(
        "/api/v1/language/representations",
        json={
            "strategy": "truncate",
            "normalize": True,
            "acknowledge_truncation": True,
            "batch_size": 16,
            "name": "E2E cached MiniLM representation",
            "expected_revision": project["revision"],
        },
    )
    assert representation.status_code == 200, representation.text
    representation_body = representation.json()
    representation_id = representation_body["analysis_id"]
    assert representation_body["results"]["embeddings"]["shape"] == [len(frame), 384]

    projection = client.post(
        "/api/v1/language/projections",
        json={
            "representation_id": representation_id,
            "name": "E2E PCA projection",
            "method": "pca",
            "dimensions": 2,
            "seed": 42,
            "parameters": {},
            "n_neighbors": 5,
            "diagnostic_metric": "cosine",
            "expected_revision": representation_body["project"]["revision"],
        },
    )
    assert projection.status_code == 200, projection.text
    projection_body = projection.json()
    projection_id = projection_body["analysis_id"]
    observations = client.get("/api/v1/observations?offset=0&limit=200").json()
    assert observations["projection_id"] == projection_id
    assert observations["total"] == len(frame)
    assert all(
        row["x"] is not None and row["y"] is not None for row in observations["observations"]
    )
    figure = client.get(f"/api/v1/figures/{FIGURE_ID}").json()
    assert figure["provenance"]["source_projection_id"] == projection_id
    assert figure["provenance"]["observation_count"] == len(frame)

    outcomes = ["outcome_symptom", *[f"outcome_aux_{index}" for index in range(1, 6)]]
    modeled = client.post(
        "/api/v1/modeling/experiments",
        json={
            "name": "E2E six-outcome prediction",
            "submission_id": "m10-e2e-modeling-0001",
            "outcomes": outcomes,
            "predictor_sets": [
                {"name": "Demographics", "variables": ["age", "occasion"], "representations": []}
            ],
            "task": "regression",
            "estimator": "linear",
            "validation_scheme": "kfold",
            "folds": 3,
            "repeats": 1,
            "inner_folds": 2,
            "tune": False,
            "scale": True,
            "seed": 42,
            "expected_revision": projection_body["project"]["revision"],
        },
    )
    assert modeled.status_code == 200, modeled.text
    modeled_body = modeled.json()
    modeling_id = modeled_body["analysis_id"]
    assert modeled_body["results"]["outcomes_completed"] == 6
    assert set(modeled_body["figures"]) == set(outcomes)

    multipanel = client.post(
        "/api/v1/saved-figures/multipanels",
        json={
            "name": "E2E six-outcome figure",
            "sources": [
                {
                    "analysis_id": modeling_id,
                    "figure_name": outcome,
                    "label": outcome.replace("_", " ").title(),
                }
                for outcome in outcomes
            ],
            "columns": 2,
            "appearance": _appearance("Six held-out outcome views"),
            "expected_revision": modeled_body["project"]["revision"],
        },
    )
    assert multipanel.status_code == 200, multipanel.text
    multipanel_body = multipanel.json()
    multipanel_id = multipanel_body["analysis_id"]
    assert multipanel_body["results"]["panels"] == 6

    selected = [score_id, representation_id, projection_id, modeling_id, multipanel_id]
    report = client.post(
        "/api/v1/reports",
        json={
            "name": "E2E functional alpha report",
            "analysis_ids": selected,
            "researcher_note": "Synthetic acceptance journey; no clinical interpretation.",
            "expected_revision": multipanel_body["project"]["revision"],
        },
    )
    assert report.status_code == 200, report.text
    report_body = report.json()
    report_id = report_body["report_id"]
    assert report_body["analysis_ids"] == selected

    archive = client.get("/api/v1/projects/archive")
    assert archive.status_code == 200 and archive.content.startswith(b"PK")
    reopened = TestClient(create_app())
    restored = reopened.post(
        "/api/v1/projects/archive",
        content=archive.content,
        headers={"content-type": "application/octet-stream"},
    )
    assert restored.status_code == 200, restored.text
    restored_project = restored.json()["project"]
    assert restored_project["data_hash"] == source_hash
    restored_ids = {item["id"] for item in restored_project["objects"]}
    assert {*selected, report_id} <= restored_ids
    for identifier in selected:
        assert reopened.get(f"/api/v1/objects/{identifier}").status_code == 200
    restored_report = reopened.post("/api/v1/reports/get", json={"report_id": report_id})
    assert restored_report.status_code == 200
    assert restored_report.json()["analysis_ids"] == selected

    bundle = reopened.post(
        "/api/v1/reports/export/bundle",
        json={"report_id": report_id, "include_data": False},
    )
    assert bundle.status_code == 200 and bundle.content.startswith(b"PK")
    with ZipFile(BytesIO(bundle.content)) as package:
        names = set(package.namelist())
        assert {
            "report.html",
            "report.md",
            "manifest.json",
            "disclosure.json",
            "reproduce.py",
        } <= names
        assert "dataset.json" not in names
        manifest = json.loads(package.read("manifest.json"))
        assert manifest["report_analysis_ids"] == selected
    assert reopened.get("/api/v1/project").json()["data_hash"] == source_hash
