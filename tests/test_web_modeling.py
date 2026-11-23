import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from nlpsych.prediction import CVConfig, ModelConfig, evaluate_prediction
from nlpsych.project import ProjectState
from nlpsych.project_io import load_project_archive
from nlpsych.shared import AnalysisResult
from nlpsych_web.api import create_app
from nlpsych_web.service import WebProjectService


def modeling_project(n=42):
    rng = np.random.default_rng(27)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    frame = pd.DataFrame({
        "participant": [f"P{index:03d}" for index in range(n)],
        "narrative": [f"Synthetic local narrative {index} about a measured experience." for index in range(n)],
        "x1": x1,
        "x2": x2,
        "outcome_a": 1.8 * x1 - .6 * x2 + rng.normal(0, .18, n),
        "outcome_b": -.4 * x1 + 1.2 * x2 + rng.normal(0, .25, n),
        "class_outcome": np.where(x1 + x2 > 0, "higher", "lower"),
    })
    frame.loc[3, "outcome_b"] = np.nan
    project = ProjectState("Modeling acceptance fixture")
    project.load_dataset(frame, "modeling_fixture.csv")
    return project


def request_payload(project, **overrides):
    payload = {
        "name": "Two-outcome ridge experiment",
        "submission_id": "modeling-acceptance-0001",
        "outcomes": ["outcome_a", "outcome_b"],
        "predictor_sets": [{"name": "Primary", "variables": ["x1", "x2"]}],
        "task": "regression",
        "estimator": "linear",
        "validation_scheme": "kfold",
        "folds": 3,
        "repeats": 2,
        "inner_folds": 2,
        "tune": False,
        "scale": True,
        "seed": 19,
        "expected_revision": project.revision,
    }
    payload.update(overrides)
    return payload


def test_real_multi_outcome_experiment_matches_direct_backend_and_archive_reopens():
    project = modeling_project()
    service = WebProjectService(project=project, dirty=False)
    client = TestClient(create_app(service=service))
    payload = request_payload(project)
    response = client.post("/api/v1/modeling/experiments", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["analysis_type"] == "prediction_experiment"
    assert body["results"]["status"] == "complete"
    assert body["results"]["outcomes_completed"] == 2
    assert set(body["figures"]) == {"outcome_a", "outcome_b"}

    direct = evaluate_prediction(
        {"Primary": project.frame[["x1", "x2"]]}, project.frame["outcome_a"],
        task="regression", cv=CVConfig(folds=3, repeats=2, inner_folds=2, seed=19),
        model=ModelConfig(estimator="linear", scale=True),
    )
    rows = body["tables"]["outcomes"]["records"]
    actual = next(row for row in rows if row["outcome"] == "outcome_a" and row["model"] == "Primary")
    expected = direct.tables["metrics"].set_index("model").loc["Primary"]
    assert actual["r2"] == pytest.approx(expected["r2"])
    assert actual["rmse"] == pytest.approx(expected["rmse"])
    assert actual["pearson"] == pytest.approx(expected["pearson"])

    parent_id = body["analysis_id"]
    child_ids = body["results"]["outcome_analysis_ids"]
    assert set(child_ids) == {"outcome_a", "outcome_b"}
    assert all(project.analyses[identifier].result.provenance["experiment_id"] == parent_id
               for identifier in child_ids.values())
    detail = client.get(f"/api/v1/objects/{parent_id}").json()
    assert detail["summary"]["table_previews"]["outcomes"]["rows"] == 6

    _, archive = service.export_archive()
    reopened = load_project_archive(archive)
    assert reopened.analyses[parent_id].result.results["outcome_analysis_ids"] == child_ids
    assert set(reopened.analyses[parent_id].result.figures) == {"outcome_a", "outcome_b"}

    # An HTTP retry with the same submission identity returns the immutable result.
    retry = client.post("/api/v1/modeling/experiments", json=payload)
    assert retry.status_code == 200
    assert retry.json()["analysis_id"] == parent_id
    assert len(project.analyses) == 3


def test_classification_path_is_real_and_invalid_preflight_is_nonmutating():
    project = modeling_project()
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    classification = request_payload(
        project,
        name="Classification experiment",
        submission_id="modeling-classification-0001",
        outcomes=["class_outcome"],
        task="classification",
        validation_scheme="stratified",
        primary_metric="f1_weighted",
        repeats=1,
    )
    response = client.post("/api/v1/modeling/experiments", json=classification)
    assert response.status_code == 200, response.text
    records = response.json()["tables"]["outcomes"]["records"]
    primary = next(row for row in records if row["model"] == "Primary")
    assert 0 <= primary["balanced_accuracy"] <= 1
    assert 0 <= primary["f1_weighted"] <= 1
    assert "class_outcome" in response.json()["figures"]

    small = modeling_project(8)
    small_client = TestClient(create_app(service=WebProjectService(project=small, dirty=False)))
    before_revision = small.revision
    before_count = len(small.analyses)
    invalid = request_payload(
        small,
        submission_id="modeling-invalid-folds-0001",
        outcomes=["outcome_a"],
        folds=10,
    )
    failed = small_client.post("/api/v1/modeling/experiments", json=invalid)
    assert failed.status_code == 400
    assert failed.json()["error"]["code"] == "modeling_invalid"
    assert small.revision == before_revision
    assert len(small.analyses) == before_count


def test_advanced_tuning_controls_are_applied_and_preserved():
    project = modeling_project()
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    payload = request_payload(
        project,
        submission_id="modeling-advanced-controls-0001",
        outcomes=["outcome_a"],
        repeats=1,
        tune=True,
        primary_metric="mae",
        tuning_metric="primary_metric",
        regularization_values=[.05, .5],
        scale=True,
        pca_component_values=[1],
        select_k_values=[1, 2],
        feature_selection_method="mutual_information",
        seed=73,
    )
    response = client.post("/api/v1/modeling/experiments", json=payload)
    assert response.status_code == 200, response.text
    child_id = response.json()["results"]["outcome_analysis_ids"]["outcome_a"]
    settings = project.analyses[child_id].result.settings
    assert settings["resolved_tuning_objective"] == "mae"
    assert settings["resolved_tuning_metric"] == "neg_mean_absolute_error"
    assert settings["resolved_search_space"] == {"model__alpha": [.05, .5], "pca__n_components": [1], "select__k": [1, 2]}
    assert settings["model"]["scale"] is True
    assert settings["model"]["pca_components"] == 1
    assert settings["model"]["feature_selection_method"] == "mutual_information"
    assert settings["cv"]["inner_folds"] == 2
    assert settings["cv"]["seed"] == 73
    assert set(project.analyses[child_id].result.tables["tuning"].best_parameters.map(lambda item: item["model__alpha"])) <= {.05, .5}


def test_invalid_advanced_tuning_grid_is_rejected_without_mutation():
    project = modeling_project()
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    before_revision = project.revision
    response = client.post("/api/v1/modeling/experiments", json=request_payload(
        project,
        submission_id="modeling-invalid-grid-0001",
        outcomes=["outcome_a"],
        tune=True,
        regularization_values=[0, 1],
    ))
    assert response.status_code == 422
    assert project.revision == before_revision
    assert not project.analyses


def test_saved_representation_is_used_as_aligned_predictor_object():
    project = modeling_project()
    frame = project.frame
    representation = project.save_analysis(AnalysisResult(
        "representation", inputs=("narrative",),
        results={
            "texts": frame["narrative"].tolist(),
            "embeddings": frame[["x1", "x2"]].to_numpy(),
            "metadata": pd.DataFrame({"source_column": "narrative", "index": frame.index}),
        },
        provenance={"model": "deterministic-test-representation", "synthetic": True},
    ), "Saved test representation")
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    payload = request_payload(
        project,
        name="Representation prediction",
        submission_id="modeling-representation-0001",
        outcomes=["outcome_a"],
        predictor_sets=[{"name": "Representation", "variables": [], "representations": [representation.id]}],
        repeats=1,
    )
    response = client.post("/api/v1/modeling/experiments", json=payload)
    assert response.status_code == 200, response.text
    primary = next(row for row in response.json()["tables"]["outcomes"]["records"]
                   if row["model"] == "Representation")
    assert primary["r2"] > .9
    child_id = response.json()["results"]["outcome_analysis_ids"]["outcome_a"]
    assert project.analyses[child_id].result.provenance["analysis_dependencies"] == [representation.id]


def test_protected_holdout_persists_frozen_test_evidence_and_roundtrips():
    project = modeling_project(60)
    service = WebProjectService(project=project, dirty=False)
    client = TestClient(create_app(service=service))
    payload = request_payload(project, name="Protected test", submission_id="holdout-evidence-0001",
        outcomes=["outcome_a", "outcome_b"], repeats=1, evaluation_mode="development_holdout",
        primary_metric="mae", test_fraction=.25, n_permutations=19,
        exchangeability_confirmed=True, interval_iterations=40, correction="holm")
    response = client.post("/api/v1/modeling/experiments", json=payload)
    assert response.status_code == 200, response.text
    child_ids = response.json()["results"]["outcome_analysis_ids"]
    child_id = child_ids["outcome_a"]
    result = project.analyses[child_id].result
    assert result.results["n_development"] + result.results["n_test"] == result.results["n_observations"]
    assert set(result.tables["predictions"]["split"]) == {"independent_test"}
    assert result.tables["inference"].p_value.between(1 / 20, 1).all()
    assert result.tables["inference"].p_adjusted_family.between(0, 1).all()
    assert set(result.tables["inference"].correction_method) == {"holm"}
    assert len(result.provenance["multiplicity_family"]) == 2
    assert result.tables["conditional_intervals"].supported.all()
    assert "permutation_null" in result.figures
    assert "observed_vs_predicted" in result.figures
    detail = client.get(f"/api/v1/objects/{child_id}").json()
    assert set(detail["view"]["figures"]) >= {"permutation_null", "observed_vs_predicted"}
    assert detail["view"]["figure"] == detail["view"]["figures"]["observed_vs_predicted"]
    _, archive = service.export_archive()
    reopened = load_project_archive(archive)
    restored = reopened.analyses[child_id].result
    assert restored.results["test_ids"] == result.results["test_ids"]
    assert restored.tables["inference"].equals(result.tables["inference"])


def test_layerwise_profile_requires_and_uses_one_verified_saved_family():
    project = modeling_project()
    identifiers = []
    for layer in (0, 1, 2):
        values = np.c_[project.frame["x1"] * (layer + 1), project.frame["x2"]]
        saved = project.save_analysis(AnalysisResult("representation", inputs=("narrative",),
            settings={"pooling": "mean", "layer_index": layer},
            results={"embeddings": values, "metadata": pd.DataFrame({"source_column": "narrative", "index": project.frame.index})},
            provenance={"model_id": "verified/test-model", "revision": "abc123", "tokenizer": "same",
                        "pooling": "mean", "layer_index": layer}), f"Layer {layer}")
        identifiers.append(saved.id)
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    payload = request_payload(project, name="Layer profile", submission_id="layer-profile-0001",
        outcomes=["outcome_a"], repeats=1, predictor_sets=[{"name": "Layer family", "variables": []}],
        layer_representation_ids=identifiers)
    response = client.post("/api/v1/modeling/experiments", json=payload)
    assert response.status_code == 200, response.text
    child_id = response.json()["results"]["outcome_analysis_ids"]["outcome_a"]
    result = project.analyses[child_id].result
    assert result.analysis_type == "layerwise_prediction"
    assert result.results["layers_evaluated"] == [0, 1, 2]
    assert result.settings["selection_status"] == "descriptive_best_observed"
    assert set(result.tables["layer_profile"].layer) == {0, 1, 2}
    detail = client.get(f"/api/v1/objects/{child_id}")
    assert detail.status_code == 200
    assert detail.json()["view"]["view_type"] == "layerwise_prediction"


def test_all_data_permutation_keeps_prediction_diagnostic_and_builds_null_from_saved_scores():
    project = modeling_project()
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    payload = request_payload(project, name="CV evidence", submission_id="cv-evidence-figures-0001",
        outcomes=["outcome_a"], repeats=1, n_permutations=5, exchangeability_confirmed=True)
    response = client.post("/api/v1/modeling/experiments", json=payload)
    assert response.status_code == 200, response.text
    primary_overview = next(row for row in response.json()["tables"]["outcomes"]["records"] if row["model"] == "Primary")
    assert primary_overview["p_adjusted"] >= primary_overview["p_value"]
    child_id = response.json()["results"]["outcome_analysis_ids"]["outcome_a"]
    result = project.analyses[child_id].result
    assert set(result.figures) >= {"observed_vs_predicted", "permutation_null"}
    assert len(result.tables["permutation_scores"]) == 5
    detail = client.get(f"/api/v1/objects/{child_id}").json()
    assert set(detail["view"]["figures"]) >= {"observed_vs_predicted", "permutation_null"}


def test_recursive_target_leakage_is_rejected_without_mutation():
    project = modeling_project()
    project.add_derived("outcome_copy", project.frame["outcome_a"].copy(),
                        inputs=("outcome_a",), definition={"operation": "copy"})
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    before = (project.revision, len(project.analyses))
    response = client.post("/api/v1/modeling/experiments", json=request_payload(project,
        submission_id="target-leakage-0001", outcomes=["outcome_a"],
        predictor_sets=[{"name": "Leak", "variables": ["outcome_copy"]}]))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "modeling_leakage"
    assert (project.revision, len(project.analyses)) == before


def test_stable_project_test_partition_precedes_outcome_exclusions_and_roundtrips():
    project = modeling_project(60)
    service = WebProjectService(project=project, dirty=False)
    client = TestClient(create_app(service=service))
    first = request_payload(project, submission_id="stable-partition-0001", outcomes=["outcome_a", "outcome_b"],
        evaluation_mode="development_holdout", repeats=1, test_fraction=.25)
    response = client.post("/api/v1/modeling/experiments", json=first)
    assert response.status_code == 200, response.text
    child_ids = response.json()["results"]["outcome_analysis_ids"]
    a = project.analyses[child_ids["outcome_a"]].result
    b = project.analyses[child_ids["outcome_b"]].result
    assert a.results["project_test_ids"] == b.results["project_test_ids"]
    assert len(b.results["test_ids"]) <= len(b.results["project_test_ids"])
    partition_id = a.results["test_partition_id"]
    assert partition_id in project.configurations["modeling_test_partitions_v1"]
    second = request_payload(project, submission_id="stable-partition-0002", outcomes=["outcome_a"],
        evaluation_mode="development_holdout", repeats=1, test_fraction=.25, expected_revision=project.revision)
    repeated = client.post("/api/v1/modeling/experiments", json=second)
    assert repeated.status_code == 200, repeated.text
    repeated_child = project.analyses[repeated.json()["results"]["outcome_analysis_ids"]["outcome_a"]].result
    assert repeated_child.results["project_test_ids"] == a.results["project_test_ids"]
    assert repeated_child.results["test_evaluated_before"] is True
    _, archive = service.export_archive()
    reopened = load_project_archive(archive)
    assert reopened.configurations["modeling_test_partitions_v1"][partition_id]["test_ids"] == a.results["project_test_ids"]


def test_explicit_membership_and_three_block_comparison_produce_matched_inference():
    project = modeling_project(72)
    project.dataset["test_split"] = ["test" if index % 4 == 0 else "development" for index in range(72)]
    project.roles["test_split"] = project.roles["class_outcome"]
    representation = project.save_analysis(AnalysisResult("representation", inputs=("narrative",),
        results={"embeddings": project.frame[["x1", "x2"]].to_numpy(),
                 "metadata": pd.DataFrame({"source_column": "narrative", "index": project.frame.index})},
        provenance={"model": "deterministic-test-representation"}), "Comparison representation")
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    payload = request_payload(project, submission_id="three-block-holdout-0001", outcomes=["outcome_a"], repeats=1,
        evaluation_mode="development_holdout", primary_metric="r2", interval_iterations=40,
        test_membership_column="test_split", test_membership_value="test",
        predictor_sets=[
            {"name": "Covariates", "variables": ["x2"]},
            {"name": "Embeddings", "representations": [representation.id]},
            {"name": "Combined", "variables": ["x2"], "representations": [representation.id]},
        ], comparison_reference="Covariates", comparison_candidate="Combined")
    response = client.post("/api/v1/modeling/experiments", json=payload)
    assert response.status_code == 200, response.text
    child = project.analyses[response.json()["results"]["outcome_analysis_ids"]["outcome_a"]].result
    assert set(child.tables["metrics"].model) >= {"Covariates", "Embeddings", "Combined"}
    assert child.tables["paired_conditional_intervals"].iloc[0].supported
    incremental = child.tables["inference"].query("hypothesis_family == 'incremental_performance'")
    assert set(incremental.scheme) == {"paired_test_observation_squared_loss_t_test"}


def test_layer_profiles_respect_development_only_and_test_boundaries():
    project = modeling_project(60)
    identifiers = []
    for layer in (0, 1):
        values = np.c_[project.frame["x1"] * (layer + 1), project.frame["x2"]]
        saved = project.save_analysis(AnalysisResult("representation", inputs=("narrative",),
            settings={"pooling": "mean", "layer_index": layer},
            results={"embeddings": values, "metadata": pd.DataFrame({"source_column": "narrative", "index": project.frame.index})},
            provenance={"model_id": "verified/test-model", "revision": "abc123", "tokenizer": "same",
                        "pooling": "mean", "layer_index": layer}), f"Layer {layer}")
        identifiers.append(saved.id)
    client = TestClient(create_app(service=WebProjectService(project=project, dirty=False)))
    development = request_payload(project, name="Development layer profile", submission_id="layer-development-0001",
        outcomes=["outcome_a"], repeats=1, evaluation_mode="development_holdout",
        predictor_sets=[{"name": "Layer family", "variables": []}],
        layer_representation_ids=identifiers, layer_profile_scope="development")
    response = client.post("/api/v1/modeling/experiments", json=development)
    assert response.status_code == 200, response.text
    dev_result = project.analyses[response.json()["results"]["outcome_analysis_ids"]["outcome_a"]].result
    assert dev_result.results["test_evaluated"] is False
    assert dev_result.settings["layer_profile_scope"] == "development"

    test_request = request_payload(project, name="Test layer profile", submission_id="layer-test-0001",
        outcomes=["outcome_a"], repeats=1, evaluation_mode="development_holdout",
        predictor_sets=[{"name": "Layer family", "variables": []}],
        layer_representation_ids=identifiers, layer_profile_scope="test", expected_revision=project.revision)
    response = client.post("/api/v1/modeling/experiments", json=test_request)
    assert response.status_code == 200, response.text
    test_result = project.analyses[response.json()["results"]["outcome_analysis_ids"]["outcome_a"]].result
    assert test_result.results["test_evaluated"] is True
    assert test_result.settings["selection_status"] == "test_profile_best_observed_test_informed"
    assert not any(item.code == "test_reuse" for item in test_result.diagnostics)


def test_bundled_layer_family_profiles_and_manual_layer_carries_into_direct_prediction():
    project = modeling_project(54)
    metadata = pd.DataFrame({"source_column": "narrative", "index": project.frame.index})
    source = project.save_analysis(AnalysisResult(
        "representation", inputs=("narrative",), settings={"strategy": "truncate", "normalize": True},
        results={"embeddings": project.frame[["x1", "x2"]].to_numpy(), "metadata": metadata,
                 "texts": project.frame["narrative"].tolist()},
        provenance={"model_id": "verified/test-encoder", "revision": "abc", "verification_status": "verified"},
    ), "Saved base representation")
    rng = np.random.default_rng(99)
    tensor = np.stack([
        rng.normal(size=(len(project.frame), 2)),
        project.frame[["x1", "x2"]].to_numpy(),
        np.column_stack([project.frame["x1"], rng.normal(size=len(project.frame))]),
    ]).astype(np.float32)
    records = [
        {"state_index": 0, "kind": "embedding", "label": "Embedding state", "transformer_layer": None},
        {"state_index": 1, "kind": "transformer", "label": "Layer 1", "transformer_layer": 1},
        {"state_index": 2, "kind": "transformer", "label": "Layer 2", "transformer_layer": 2},
    ]
    family = project.save_analysis(AnalysisResult(
        "layer_family", inputs=("narrative",),
        settings={"source_representation_id": source.id, "model_id": "verified/test-encoder", "revision": "abc",
                  "pooling": "mean", "strategy": "truncate", "normalize": True, "storage_dtype": "float32"},
        results={"embeddings": tensor, "layer_records": records},
        provenance={"analysis_dependencies": [source.id], "layer_index_convention": "test convention"},
    ), "Bundled test layers")
    service = WebProjectService(project=project, dirty=False)
    client = TestClient(create_app(service=service))

    profile = client.post("/api/v1/modeling/experiments", json=request_payload(
        project, name="Bundled layer profile", submission_id="bundled-layer-profile-0001",
        outcomes=["outcome_a"], repeats=1,
        predictor_sets=[{"name": "Layer family", "variables": []}],
        layer_family_id=family.id,
    ))
    assert profile.status_code == 200, profile.text
    profile_child = project.analyses[profile.json()["results"]["outcome_analysis_ids"]["outcome_a"]].result
    assert profile_child.analysis_type == "layerwise_prediction"
    assert profile_child.provenance["layer_family"]["layer_family_id"] == family.id
    assert profile_child.tables["layer_profile"].layer_label.tolist() == ["Embedding state", "Layer 1", "Layer 2"]

    direct = client.post("/api/v1/modeling/experiments", json=request_payload(
        project, name="Fixed layer direct prediction", submission_id="fixed-layer-direct-0001",
        outcomes=["outcome_a"], repeats=1, expected_revision=project.revision,
        predictor_sets=[{"name": "Primary", "variables": []}],
        layer_family_id=family.id, fixed_layer_index=1,
    ))
    assert direct.status_code == 200, direct.text
    direct_child = project.analyses[direct.json()["results"]["outcome_analysis_ids"]["outcome_a"]].result
    assert direct_child.analysis_type == "prediction"
    assert direct_child.provenance["fixed_layer_selection"] == {
        "layer_family_id": family.id, "state_index": 1, "selection_mode": "researcher_selected_fixed_layer",
    }
    assert direct_child.provenance["layer_selection_history"][0]["profile_id"] in project.analyses

    _, archive = service.export_archive()
    reopened = load_project_archive(archive)
    np.testing.assert_array_equal(reopened.analyses[family.id].result.results["embeddings"], tensor)
    assert reopened.analyses[family.id].result.results["embeddings"].dtype == np.float32
