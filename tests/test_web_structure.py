import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.project import ProjectState
from nlpsych.shared import AnalysisResult
from nlpsych.structure import fit_structure
from nlpsych_web.api import create_app
from nlpsych_web.service import WebProjectService
from tests.test_structure_v2 import FakeTopicModel, fake_fitter, fixture_data


def test_unverified_representation_is_rejected_without_mutating_project():
    texts = [f"Distinct topic test response {index}" for index in range(12)]
    frame = pd.DataFrame({"response": texts})
    project = ProjectState("Structure blocker fixture")
    project.load_dataset(frame)
    representation = project.save_analysis(
        AnalysisResult(
            "representation",
            inputs=("response",),
            results={
                "texts": texts,
                "embeddings": np.arange(48, dtype=float).reshape(12, 4),
                "metadata": pd.DataFrame(
                    {"source_column": ["response"] * 12, "index": frame.index}
                ),
            },
        ),
        "Dependency probe representation",
    )
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    before = client.get("/api/v1/project").json()
    response = client.post(
        "/api/v1/structure/discover",
        json={
            "representation_id": representation.id,
            "cluster_reduce_method": "pca",
            "cluster_reduce_n_components": 2,
            "hdbscan_min_cluster_size": 3,
            "expected_revision": before["revision"],
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "representation_unverified"
    assert "explicitly verified" in response.json()["error"]["message"]
    after = client.get("/api/v1/project").json()
    assert after["revision"] == before["revision"] and after["data_hash"] == before["data_hash"]


def test_structure_validation_identifies_rejected_setting():
    project = ProjectState("Structure validation fixture")
    project.load_dataset(pd.DataFrame({"response": [f"Response {index}" for index in range(6)]}))
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    response = client.post(
        "/api/v1/structure/discover",
        json={
            "representation_id": "missing",
            "cluster_reduce_method": "pca",
            "cluster_reduce_n_components": 2,
            "umap_n_components": 2,
            "expected_revision": project.revision,
        },
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "request_invalid"
    assert "umap n components" in error["message"]
    assert error["field_errors"]["body.umap_n_components"] == "Extra inputs are not permitted"


def test_explicit_materialization_route_uses_saved_backend_assignments():
    texts, embeddings, metadata = fixture_data()
    project = ProjectState("Materialization fixture")
    project.load_dataset(pd.DataFrame({"response": texts}))
    representation = project.save_analysis(
        AnalysisResult(
            "representation",
            inputs=("response",),
            results={"texts": texts, "embeddings": embeddings, "metadata": metadata},
        ),
        "Fixture representation",
    )
    result = fit_structure(
        texts,
        embeddings,
        metadata,
        settings={
            "cluster_reduce_method": "pca",
            "cluster_reduce_n_components": 2,
            "hdbscan_min_cluster_size": 2,
            "top_n_words": 3,
        },
        representation_id=representation.id,
        inputs=("response",),
        fitter=fake_fitter,
    )
    saved = project.save_analysis(result, "Fixture topic result")
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    before = client.get("/api/v1/project").json()
    assert not any(name.startswith("topics_") for name in project.frame)
    response = client.post(
        f"/api/v1/structure/{saved.id}/materialize",
        json={
            "prefix": "topics",
            "include_details": True,
            "replace": False,
            "expected_revision": before["revision"],
        },
    )
    assert response.status_code == 200
    assert response.json()["created_variables"] == [
        "topics_id",
        "topics_label",
        "topics_strength",
        "topics_is_noise",
    ]
    assert project.frame.loc[0, "topics_id"] == 0
    assert project.frame.loc[10, "topics_id"] == 1
    collision = client.post(
        f"/api/v1/structure/{saved.id}/materialize",
        json={
            "prefix": "topics",
            "include_details": True,
            "replace": False,
            "expected_revision": response.json()["project"]["revision"],
        },
    )
    assert collision.status_code == 400


def test_annotation_comparison_and_archive_roundtrip_preserve_topic_evidence():
    texts, embeddings, metadata = fixture_data()
    project = ProjectState("Topic persistence fixture")
    project.load_dataset(pd.DataFrame({"response": texts}))
    representation = project.save_analysis(
        AnalysisResult(
            "representation",
            inputs=("response",),
            results={"texts": texts, "embeddings": embeddings, "metadata": metadata},
            provenance={"verification_status": "verified"},
        ),
        "Verified fixture representation",
    )
    reference = project.save_analysis(
        fit_structure(
            texts,
            embeddings,
            metadata,
            settings={
                "cluster_reduce_method": "pca",
                "cluster_reduce_n_components": 2,
                "hdbscan_min_cluster_size": 2,
                "top_n_words": 3,
            },
            representation_id=representation.id,
            inputs=("response",),
            fitter=fake_fitter,
        ),
        "Reference topics",
    )

    def relabeled_fitter(texts, embeddings, **settings):
        model, labels, probabilities = fake_fitter(texts, embeddings, **settings)
        labels = np.where(labels == 0, 9, 4)
        return FakeTopicModel(texts, labels), labels, probabilities

    candidate = project.save_analysis(
        fit_structure(
            texts,
            embeddings,
            metadata,
            settings={
                "cluster_reduce_method": "pca",
                "cluster_reduce_n_components": 2,
                "hdbscan_min_cluster_size": 2,
                "top_n_words": 3,
            },
            representation_id=representation.id,
            inputs=("response",),
            fitter=relabeled_fitter,
        ),
        "Relabeled topics",
    )
    service = WebProjectService(project=project, dirty=False)
    client = TestClient(create_app(service=service))
    revision = client.get("/api/v1/project").json()["revision"]
    annotated = client.patch(
        f"/api/v1/structure/{reference.id}/topics",
        json={
            "topic_id": 0,
            "label": "Alpha narratives",
            "note": "Researcher interpretation only",
            "expected_revision": revision,
        },
    )
    assert annotated.status_code == 200
    compared = client.post(
        "/api/v1/structure/comparisons",
        json={
            "reference_id": reference.id,
            "candidate_id": candidate.id,
            "name": "Identity-aligned comparison",
            "expected_revision": annotated.json()["project"]["revision"],
        },
    )
    assert compared.status_code == 200
    comparison_id = compared.json()["analysis_id"]
    detail = client.get(f"/api/v1/objects/{comparison_id}").json()
    assert detail["analysis_type"] == "structure_comparison"
    metrics = {item["label"]: item["value"] for item in detail["view"]["metrics"]}
    assert metrics["ARI incl. noise"] == pytest.approx(1)
    assert detail["view"]["tables"]["changed_assignments"]["rows"] == 0
    _, archive = service.export_archive()
    restored = WebProjectService()
    restored.open_archive(archive)
    assert (
        restored._project.configurations["structure_topic_annotations"][reference.id]["0"]["label"]
        == "Alpha narratives"
    )
    assert restored.object_detail(comparison_id).analysis_type == "structure_comparison"
