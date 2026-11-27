from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.project import TextLanguage
from nlpsych.project_io import load_project_archive
from nlpsych.shared import AnalysisResult
from nlpsych_web.adapters import canonical_observation_id
from nlpsych_web.api import create_app
from nlpsych_web.contracts import LanguagePreviewRequest
from nlpsych_web.demo import FIGURE_ID
from nlpsych_web.service import WebProjectService
from tests.fixtures.synthetic_study import make_study_project

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def test_automatic_preview_maps_more_than_500_documents(monkeypatch):
    project = make_study_project()
    rows = 501
    texts = [f"Synthetic response {index}" for index in range(rows)]
    metadata = pd.DataFrame({"source_column": "narrative_primary", "index": range(rows)})
    preview = SimpleNamespace(
        table=pd.DataFrame({"content_tokens": np.full(rows, 4)}),
        texts=texts,
        inputs=("narrative_primary",),
        excluded_rows=0,
        maximum_length=256,
        content_limit=254,
        exceeding_fraction=0.0,
        provenance={},
        input_hash="large-preview",
    )
    representation = AnalysisResult(
        "representation",
        inputs=("narrative_primary",),
        results={"embeddings": np.ones((rows, 3)), "metadata": metadata, "texts": texts},
        provenance={"input_hash": "large-preview"},
    )
    projection = AnalysisResult(
        "projection", results={"coordinates": np.column_stack((np.arange(rows), np.zeros(rows)))}
    )
    monkeypatch.setattr(
        "nlpsych.language.load_representation_model", lambda *args, **kwargs: (object(), {})
    )
    monkeypatch.setattr("nlpsych.language.preview_tokens", lambda *args, **kwargs: preview)
    monkeypatch.setattr("nlpsych.language.find_cached_representation", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "nlpsych.language.generate_representation", lambda *args, **kwargs: representation
    )
    monkeypatch.setattr("nlpsych.language.fit_projection", lambda *args, **kwargs: projection)

    response = WebProjectService(project=project, dirty=False).preview_language(
        LanguagePreviewRequest(
            text_fields=["narrative_primary"],
            model_id=MODEL_ID,
            include_provisional_map=True,
        )
    )
    assert response.provisional_status == "ready"
    assert len(response.provisional_figure["data"][0]["customdata"]) == rows
    assert "all 501 eligible texts" in response.provisional_message


def test_curated_catalog_and_accessible_long_context_suggestion(monkeypatch):
    project = make_study_project()
    project.text_languages["narrative_primary"] = TextLanguage("English", confirmed=True)
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    catalog = client.get("/api/v1/language/models")
    assert catalog.status_code == 200
    models = {item["id"]: item for item in catalog.json()["models"]}
    assert models[MODEL_ID]["context_limit"] == 256
    assert models[MODEL_ID]["embedding_dimension"] == 384
    assert models["intfloat/multilingual-e5-small"]["input_prefix"] == "query: "
    assert models["nomic-ai/nomic-embed-text-v1.5"]["available"] is False
    assert models["nomic-ai/nomic-embed-text-v1.5"]["model_card_url"].startswith(
        "https://huggingface.co/"
    )

    monkeypatch.setattr("nlpsych_web.language_models.cached_model_ids", lambda: set())
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("tokenizer not cached")),
    )
    preview = SimpleNamespace(
        inputs=("narrative_primary",),
        exceeding_fraction=0.25,
        maximum_length=256,
        texts=["short narrative", "another narrative"],
    )
    suggestion = WebProjectService._long_context_suggestion(project, MODEL_ID, preview)
    assert suggestion["model_id"] == "ibm-granite/granite-embedding-small-english-r2"
    assert suggestion["context_limit"] == 8192
    assert suggestion["fit_basis"] == "registry_context_only"

    deferred = client.post(
        "/api/v1/language/models/download",
        json={
            "model_id": "nomic-ai/nomic-embed-text-v1.5",
            "accept_download": True,
        },
    )
    assert deferred.status_code == 400
    assert "trust_remote_code" in deferred.json()["error"]["message"]


def test_cached_real_encoder_projection_and_archive_reopen(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    project = make_study_project()
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    start = client.get("/api/v1/project").json()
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
    assert preview.status_code == 200
    token = preview.json()
    assert token["network_used"] is False
    assert token["documents"] == len(project.dataset)
    assert token["model"]["embedding_dimension"] == 384
    assert token["token_table"]["rows"] == token["documents"]
    assert token["provisional_figure"]["data"][0]["customdata"][0][0] == canonical_observation_id(
        project.dataset.index[0]
    )
    unchanged = client.get("/api/v1/project").json()
    assert unchanged["revision"] == start["revision"]
    assert unchanged["data_hash"] == start["data_hash"]

    represented = client.post(
        "/api/v1/language/representations",
        json={
            "strategy": "truncate",
            "normalize": True,
            "acknowledge_truncation": True,
            "batch_size": 16,
            "name": "MiniLM primary narratives",
            "expected_revision": start["revision"],
        },
    )
    assert represented.status_code == 200
    representation = represented.json()
    representation_id = representation["analysis_id"]
    assert representation["results"]["embeddings"]["shape"] == [48, 384]
    assert representation["results"]["metadata"]["rows"] == 48
    representation_detail = client.get(f"/api/v1/objects/{representation_id}").json()
    assert representation_detail["provenance"]["verification_status"] == "verified"
    assert representation_detail["provenance"]["adopted_from_provisional_preview"] is True

    projected = client.post(
        "/api/v1/language/projections",
        json={
            "representation_id": representation_id,
            "name": "MiniLM PCA map",
            "method": "pca",
            "dimensions": 2,
            "seed": 42,
            "parameters": {},
            "n_neighbors": 5,
            "diagnostic_metric": "cosine",
            "expected_revision": representation["project"]["revision"],
        },
    )
    assert projected.status_code == 200
    projection = projected.json()
    projection_id = projection["analysis_id"]
    assert projection["results"]["coordinates"]["shape"] == [48, 2]
    assert 0 <= projection["results"]["metrics"]["trustworthiness"] <= 1
    assert client.get(f"/api/v1/figures/{FIGURE_ID}").status_code == 200
    observations = client.get("/api/v1/observations").json()
    assert observations["projection_id"] == projection_id
    assert all(
        row["x"] is not None and row["y"] is not None for row in observations["observations"]
    )

    archive = client.get("/api/v1/projects/archive").content
    restored = load_project_archive(archive)
    np.testing.assert_allclose(
        restored.analyses[representation_id].result.results["embeddings"],
        project.analyses[representation_id].result.results["embeddings"],
    )
    np.testing.assert_allclose(
        restored.analyses[projection_id].result.results["coordinates"],
        project.analyses[projection_id].result.results["coordinates"],
    )
    assert (
        restored.analyses[representation_id]
        .result.results["metadata"]
        .equals(project.analyses[representation_id].result.results["metadata"])
    )
    reopened = TestClient(create_app())
    assert reopened.post("/api/v1/projects/archive", content=archive).status_code == 200
    assert reopened.get(f"/api/v1/figures/{FIGURE_ID}").status_code == 200


def test_missing_local_model_fails_without_project_mutation(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    client = TestClient(
        create_app(service=WebProjectService(project=make_study_project(), dirty=False))
    )
    before = client.get("/api/v1/project").json()
    response = client.post(
        "/api/v1/language/preview",
        json={
            "text_fields": ["narrative_primary"],
            "model_id": "/definitely/missing/nlpsych-alpha-model",
            "local_files_only": True,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "local_model_unavailable"
    after = client.get("/api/v1/project").json()
    assert after["revision"] == before["revision"]
    assert after["data_hash"] == before["data_hash"]


def test_representation_comparison_uses_saved_identity_aligned_engine_and_reopens():
    project = make_study_project()
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(len(project.dataset), 6))
    metadata = pd.DataFrame({"source_column": "narrative_primary", "index": project.dataset.index})
    texts = project.dataset["narrative_primary"].astype(str).tolist()
    first = project.save_analysis(
        AnalysisResult(
            "representation",
            inputs=("narrative_primary",),
            settings={"strategy": "truncate"},
            results={"embeddings": embeddings, "metadata": metadata, "texts": texts},
            provenance={"input_hash": "aligned"},
        ),
        "First compatible representation",
    )
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    duplicate = project.save_analysis(
        AnalysisResult(
            "representation",
            inputs=("narrative_primary",),
            settings={"strategy": "truncate"},
            results={
                "embeddings": embeddings @ rotation,
                "metadata": metadata.copy(),
                "texts": list(texts),
            },
            provenance={"input_hash": "aligned"},
        ),
        "Second compatible representation",
    )
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    revision = client.get("/api/v1/project").json()["revision"]
    response = client.post(
        "/api/v1/language/comparisons",
        json={
            "representation_ids": [first.id, duplicate.id],
            "name": "Aligned comparison",
            "n_neighbors": 5,
            "max_samples": 40,
            "seed": 42,
            "expected_revision": revision,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["analysis_type"] == "representation_comparison"
    assert payload["tables"]["coverage"]["rows"] == 2
    assert payload["tables"]["comparisons"]["records"][0]["neighbor_overlap"] == pytest.approx(1)
    assert "aligned_projection" in payload["figures"]
    reopened = client.get(f"/api/v1/objects/{payload['analysis_id']}")
    assert reopened.status_code == 200
    view = reopened.json()["view"]
    assert view["view_type"] == "representation_comparison"
    assert view["sections"][0]["title"] == "Preliminary interpretation"
    assert "very strong" in view["sections"][0]["items"][0]
    assert "100%" in view["sections"][0]["items"][1]
    assert view["sections"][-1]["title"] == "Technical limits"
    assert view["metrics"][0]["label"] == "Global geometry"
    assert view["metrics"][1]["label"] == "Shared neighbors"


def test_a_second_models_representation_is_never_the_first_models_preview(monkeypatch):
    """Previewing model A then model B, then encoding, must give B's embeddings, not A's."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    project = make_study_project()
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    revision = client.get("/api/v1/project").json()["revision"]
    saved = {}
    for model_id in (MODEL_ID, "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        preview = client.post(
            "/api/v1/language/preview",
            json={"text_fields": ["narrative_primary"], "model_id": model_id},
        )
        if preview.status_code == 400:
            pytest.skip(f"{model_id} is not in this machine's local cache.")
        body = client.post(
            "/api/v1/language/representations",
            json={"strategy": "truncate", "name": model_id, "expected_revision": revision},
        ).json()
        revision = body["project"]["revision"]
        saved[model_id] = body["analysis_id"]
    first, second = (client.get(f"/api/v1/objects/{i}").json() for i in saved.values())
    assert first["settings"]["model_id"] == MODEL_ID
    assert second["settings"]["model_id"] != MODEL_ID
    assert not second["provenance"].get("adopted_from_provisional_preview") or (
        second["provenance"]["settings_hash"] != first["provenance"]["settings_hash"]
    )
