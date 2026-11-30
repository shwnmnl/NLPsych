"""A long research session through the public web API, ending in a verified project file.

The session mirrors realistic use: review a dataset, score a scale, build two text
representations and compare them, choose and fit a topic solution, run two modeling
experiments, revise a figure, compose a report, export the single .nlpsych file, reopen it,
and re-run every analysis from the file. Every computation must reproduce its saved numbers.

Needs the all-MiniLM-L6-v2 encoder in the local Hugging Face cache (CI downloads it first);
the test is skipped otherwise.
"""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.project_io import load_project_archive
from nlpsych.reporting import verify_project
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


class Session:
    """Thin client that tracks the project revision and fails with the server's message."""

    def __init__(self, client):
        self.client = client
        self.revision = 0

    def call(self, method, path, **kwargs):
        response = getattr(self.client, method)(path, **kwargs)
        assert response.status_code == 200, f"{method.upper()} {path}: {response.text[:400]}"
        body = response.json()
        if isinstance(body, dict) and isinstance(body.get("project"), dict):
            self.revision = body["project"]["revision"]
        return body

    def post(self, path, payload):
        return self.call("post", path, json={**payload, "expected_revision": self.revision})

    def patch(self, path, payload):
        return self.call("patch", path, json={**payload, "expected_revision": self.revision})


@pytest.mark.slow
def test_long_session_exports_a_project_file_whose_every_computation_reproduces(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    frame = make_multitext_study()
    frame["outcome_aux"] = frame["outcome_symptom"] * 0.6 + np.random.default_rng(1).normal(
        0, 0.5, len(frame)
    )
    client = TestClient(create_app())
    session = Session(client)

    # 1. Data: upload, roles, language, scale scoring.
    session.call(
        "post",
        "/api/v1/projects/dataset",
        params={"filename": "session.csv"},
        content=frame.reset_index().to_csv(index=False).encode("utf-8"),
        headers={"content-type": "text/csv"},
    )
    roles = {
        "row_id": "identifier",
        "response_id": "identifier",
        "participant_id": "group",
        "group": "group",
        "narrative_primary": "text",
        "narrative_followup": "text",
        "outcome_symptom": "outcome",
        "outcome_aux": "outcome",
        **{item: "questionnaire_item" for item in ITEMS},
    }
    for column, role in roles.items():
        session.patch(f"/api/v1/data/roles/{column}", {"role": role})
    session.patch(
        "/api/v1/data/languages/narrative_primary",
        {"language": "English", "model": "researcher-confirmed"},
    )
    score = session.post(
        "/api/v1/measures/scales",
        {
            "name": "anxiety_score",
            "items": ITEMS,
            "minimum": 1,
            "maximum": 5,
            "reverse_items": ["anxiety_3r"],
            "scoring": "mean",
            "max_missing_fraction": 0.25,
        },
    )
    first = frame.iloc[0]
    expected = np.mean([first.anxiety_1, first.anxiety_2, 6 - first.anxiety_3r, first.anxiety_4])
    assert score["tables"]["scores"]["records"][0]["anxiety_score"] == pytest.approx(expected)

    # 2. Language: two representations of the same texts, compared, plus a map.
    preview = client.post(
        "/api/v1/language/preview",
        json={"text_fields": ["narrative_primary"], "model_id": MODEL_ID, "local_files_only": True},
    )
    if preview.status_code == 400 and preview.json()["error"]["code"] == "local_model_unavailable":
        pytest.skip("all-MiniLM-L6-v2 is not in this machine's local model cache.")
    assert preview.status_code == 200, preview.text
    representations = {}
    for strategy in ("truncate", "chunk_mean"):
        body = session.post(
            "/api/v1/language/representations",
            {
                "strategy": strategy,
                "normalize": True,
                "acknowledge_truncation": True,
                "batch_size": 16,
                "name": f"MiniLM · {strategy}",
            },
        )
        assert body["results"]["embeddings"]["shape"] == [len(frame), 384]
        representations[strategy] = body["analysis_id"]
    comparison = session.post(
        "/api/v1/language/comparisons",
        {
            "representation_ids": list(representations.values()),
            "name": "Truncated vs chunked",
            "n_neighbors": 5,
            "max_samples": 40,
            "seed": 42,
        },
    )
    projection = session.post(
        "/api/v1/language/projections",
        {
            "representation_id": representations["truncate"],
            "name": "MiniLM map",
            "method": "pca",
            "dimensions": 2,
            "seed": 42,
            "parameters": {},
            "n_neighbors": 5,
            "diagnostic_metric": "cosine",
        },
    )
    observations = client.get("/api/v1/observations?offset=0&limit=200").json()
    assert observations["projection_id"] == projection["analysis_id"]

    # 3. Topics: compare candidate sizes, fit a shortlisted one, label and materialize it.
    topics = {
        "representation_id": representations["truncate"],
        "cluster_reduce_method": "pca",
        "cluster_reduce_n_components": 5,
    }
    search = session.post("/api/v1/structure/search", topics)
    shortlisted = search["results"]["pareto_candidates"]
    assert shortlisted
    structure = session.post(
        "/api/v1/structure/discover",
        {**topics, "name": "Topics", "hdbscan_min_cluster_size": shortlisted[0]},
    )
    structure_id = structure["analysis_id"]
    session.patch(
        f"/api/v1/structure/{structure_id}/topics",
        {"topic_id": 0, "label": "Coping", "note": "Researcher label"},
    )
    session.post(
        f"/api/v1/structure/{structure_id}/materialize",
        {"prefix": "topics", "include_details": True, "replace": False},
    )

    # 4. Modeling: predict two outcomes (cross-validation), then compare feature sets (hold-out).
    predicted = session.post(
        "/api/v1/modeling/experiments",
        {
            "name": "Text predicts symptoms",
            "submission_id": "session-predict-0001",
            "outcomes": ["outcome_symptom", "outcome_aux"],
            "predictor_sets": [
                {"name": "Text", "variables": [], "representations": [representations["truncate"]]}
            ],
            "task": "regression",
            "folds": 3,
            "repeats": 2,
            "n_permutations": 19,
            "exchangeability_confirmed": True,
        },
    )
    assert predicted["results"]["outcomes_completed"] == 2
    compared = session.post(
        "/api/v1/modeling/experiments",
        {
            "name": "Does text add to age?",
            "submission_id": "session-compare-0001",
            "outcomes": ["outcome_symptom"],
            "predictor_sets": [
                {"name": "Age", "variables": ["age"], "representations": []},
                {
                    "name": "Age + text",
                    "variables": ["age"],
                    "representations": [representations["chunk_mean"]],
                },
            ],
            "task": "regression",
            "evaluation_mode": "development_holdout",
            "folds": 3,
            "repeats": 2,
            "n_permutations": 49,
            "interval_iterations": 200,
            "exchangeability_confirmed": True,
            "comparison_reference": "Age",
            "comparison_candidate": "Age + text",
        },
    )

    # 5. A figure revision and a report of everything above.
    figure = session.post(
        "/api/v1/saved-figures/revisions",
        {"object_id": FIGURE_ID, "name": "Map for paper", "appearance": _appearance("Map")},
    )
    selected = [
        score["analysis_id"],
        *representations.values(),
        comparison["analysis_id"],
        projection["analysis_id"],
        search["analysis_id"],
        structure_id,
        predicted["analysis_id"],
        compared["analysis_id"],
        figure["analysis_id"],
    ]
    report = session.post(
        "/api/v1/reports",
        {"name": "Session report", "analysis_ids": selected, "researcher_note": "Synthetic."},
    )
    html = client.post("/api/v1/reports/export/html", json={"report_id": report["report_id"]})
    assert html.status_code == 200
    assert html.text.count("nlpsych:plotly-library") == 1

    # 6. One project file: data, analyses, report and reviewer files; it reopens intact.
    archive = client.get("/api/v1/projects/archive").content
    with ZipFile(BytesIO(archive)) as project_file:
        names = set(project_file.namelist())
    assert {"README.md", "reproducibility/manifest.json"} <= names
    assert any(name.startswith("reports/") for name in names)
    reopened = TestClient(create_app())
    restored = reopened.post(
        "/api/v1/projects/archive",
        content=archive,
        headers={"content-type": "application/octet-stream"},
    )
    assert restored.status_code == 200, restored.text
    restored_ids = {item["id"] for item in restored.json()["project"]["objects"]}
    assert {*selected, report["report_id"]} <= restored_ids
    restored_report = reopened.post("/api/v1/reports/get", json={"report_id": report["report_id"]})
    assert restored_report.json()["analysis_ids"] == selected

    # 7. Re-run every analysis from the file: every computation reproduces exactly.
    checks = verify_project(load_project_archive(archive))
    computations = checks[checks.status != "not applicable"]
    assert len(computations) >= 10
    assert (computations.status == "matches").all(), computations[["name", "status", "detail"]]
