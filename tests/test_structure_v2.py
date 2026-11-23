from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from nlpsych.structure import (RerunSpec, cluster_diagnostics, collapse_resampled_labels,
                               compare_structures, fit_structure, match_clusters, run_stability, topic_quality)


def fixture_data():
    rng = np.random.default_rng(55)
    embeddings = np.r_[rng.normal([3, 1], .15, (10, 2)), rng.normal([-3, -1], .15, (10, 2))]
    texts = ["alpha beta shared text"] * 10 + ["gamma delta shared text"] * 10
    metadata = pd.DataFrame({"source_column": ["response"] * 20, "index": range(20)})
    return texts, embeddings, metadata


class FakeTopicModel:
    def __init__(self, texts, labels):
        self.texts, self.labels = texts, labels
        self.hdbscan_model = SimpleNamespace(labels_=1 - labels, cluster_persistence_=np.array([.7, .9]))

    def get_topic(self, topic):
        return [(word, .5) for word in (["alpha", "beta"] if topic == 0 else ["gamma", "delta"])]

    def get_topic_info(self):
        topics, counts = np.unique(self.labels, return_counts=True)
        return pd.DataFrame({"Topic": topics, "Count": counts})

    def get_representative_docs(self):
        return {int(topic): [text for text, label in zip(self.texts, self.labels) if label == topic][:2]
                for topic in np.unique(self.labels)}


def fake_fitter(texts, embeddings, **settings):
    labels = (embeddings[:, 0] < 0).astype(int)
    return FakeTopicModel(texts, labels), labels, np.ones(len(labels)) * .9


def reference_result():
    texts, embeddings, metadata = fixture_data()
    return fit_structure(texts, embeddings, metadata,
                          settings={"cluster_reduce_method": "pca", "cluster_reduce_n_components": 2,
                                    "hdbscan_min_cluster_size": 2, "top_n_words": 3},
                          representation_id="representation_fixture", inputs=("response",), fitter=fake_fitter)


def test_cluster_geometry_agrees_with_sklearn_and_excludes_noise():
    _, embeddings, _ = fixture_data()
    labels = np.r_[np.zeros(10, int), np.ones(9, int), -1]
    result = cluster_diagnostics(embeddings, labels)
    mask = labels != -1
    assert result["metrics"]["noise_fraction"] == pytest.approx(.05)
    assert result["metrics"]["silhouette_cosine_original"] == pytest.approx(silhouette_score(embeddings[mask], labels[mask], metric="cosine"))
    assert result["metrics"]["davies_bouldin_euclidean_original"] == pytest.approx(davies_bouldin_score(embeddings[mask], labels[mask]))
    assert result["metrics"]["calinski_harabasz_euclidean_original"] == pytest.approx(calinski_harabasz_score(embeddings[mask], labels[mask]))


def test_hdbscan_persistence_is_mapped_using_memberships_not_topic_number():
    result = reference_result()
    persistence = result.tables["cluster_diagnostics"].set_index("topic_id")["hdbscan_persistence"]
    assert persistence[0] == .9
    assert persistence[1] == .7


def test_topic_document_map_wraps_complete_html_safe_hover_text():
    texts, embeddings, metadata = fixture_data()
    texts[0] = "A deliberately long narrative that should wrap across several readable hover lines while retaining every word and the literal <context> marker."
    result = fit_structure(
        texts, embeddings, metadata,
        settings={"cluster_reduce_method": "pca", "cluster_reduce_n_components": 2,
                  "hdbscan_min_cluster_size": 2, "top_n_words": 3},
        representation_id="representation_fixture", inputs=("response",), fitter=fake_fitter,
    )
    customdata = [row for trace in result.figures["document_map"].data for row in trace.customdata]
    wrapped = next(str(row[3]) for row in customdata if str(row[2]) == "0")
    assert "<br>" in wrapped
    assert "&lt;context&gt;" in wrapped
    assert "retaining every word" in wrapped.replace("<br>", " ")
    assert result.figures["document_map"].layout.hoverlabel.align == "left"


@pytest.mark.parametrize("labels", [np.full(4, -1), np.zeros(4, int), np.arange(4)])
def test_degenerate_cluster_solutions_have_explicit_undefined_metrics(labels):
    result = cluster_diagnostics(np.eye(4), labels)
    assert np.isnan(result["metrics"]["silhouette_cosine_original"])
    assert any(diagnostic.code == "cluster_geometry_undefined" for diagnostic in result["diagnostics"])


def test_label_permutations_match_perfectly_and_missing_support_is_explicit():
    result = match_clusters(list("abcdef"), [0, 0, 1, 1, 2, 2], list("abcd"), [9, 9, 7, 7])
    assert result["summary"]["weighted_reference_jaccard"] == 1
    assert result["summary"]["ari_including_noise"] == 1
    assert result["summary"]["reference_coverage"] == pytest.approx(2 / 3)
    unseen = result["topics"].loc[result["topics"]["reference_topic"].eq(2)].iloc[0]
    assert unseen["status"] == "unobserved_reference" and np.isnan(unseen["jaccard"])


def test_splits_leave_unmatched_candidate_topics_and_reduce_matching_score():
    result = match_clusters(list("abcdef"), [0, 0, 0, 0, 1, 1], list("abcdef"), [2, 2, 3, 3, 4, 4])
    assert result["summary"]["unmatched_candidate_topics"] == 1
    assert result["summary"]["weighted_reference_jaccard"] == pytest.approx(2 / 3)
    assert "unmatched_candidate" in set(result["topics"]["status"])


def test_saved_solution_comparison_uses_identity_not_raw_topic_numbers():
    reference = reference_result()
    texts, embeddings, metadata = fixture_data()

    def split_fitter(texts, embeddings, **settings):
        labels = np.where(embeddings[:, 0] >= 0, np.arange(len(texts)) % 2, 7)
        return FakeTopicModel(texts, labels), labels, np.full(len(labels), .8)

    candidate = fit_structure(
        texts, embeddings, metadata,
        settings={"cluster_reduce_method": "pca", "cluster_reduce_n_components": 2,
                  "hdbscan_min_cluster_size": 2, "top_n_words": 3},
        representation_id="representation_fixture", inputs=("response",), fitter=split_fitter,
    )
    result = compare_structures(reference, candidate, reference_id="reference", candidate_id="candidate")
    assert result.analysis_type == "structure_comparison"
    assert result.provenance["analysis_dependencies"] == ["reference", "candidate"]
    assert result.results["shared_unique_documents"] == 20
    assert result.results["ari_including_noise"] < 1
    assert {"split", "overlap", "matched"} & set(result.tables["topic_overlaps"]["relationship"])
    assert result.tables["changed_assignments"]["document_id"].is_unique
    assert result.tables["changed_assignments"]["text"].notna().all()


def test_resample_duplicates_are_collapsed_with_conflicts_and_ties_reported():
    result = collapse_resampled_labels(["a", "a", "b", "b", "b"], [0, 1, 2, 2, 3])
    assert result["document_ids"] == ["a", "b"]
    assert result["labels"].tolist() == [-1, 2]
    assert result["duplicate_rows"] == 3 and result["conflicting_identities"] == 2 and result["tied_identities"] == 1
    with pytest.raises(ValueError, match="unique"):
        match_clusters(["a"], [0], ["a", "a"], [0, 0])


def test_document_npmi_has_hand_computable_scores_and_absent_term_accounting():
    result = topic_quality(["alpha beta", "alpha beta", "gamma delta", "gamma delta"],
                            {0: ["alpha", "beta"], 1: ["alpha", "gamma"], 2: ["absent", "gamma"]})
    quality = result["topics"].set_index("topic_id")
    assert quality.loc[0, "document_npmi"] == pytest.approx(1)
    assert quality.loc[1, "document_npmi"] == pytest.approx(-1)
    assert np.isnan(quality.loc[2, "document_npmi"])
    assert quality.loc[2, "absent_term_pairs"] == 1
    assert result["metrics"]["top_word_diversity"] == pytest.approx(4 / 6)


def test_bootstrap_representatives_use_distinct_document_identities():
    result = topic_quality(["alpha beta"] * 7, {0: ["alpha", "beta"]},
                            embeddings=np.array([[1., 1.]] * 5 + [[1., .9], [1., .8]]),
                            labels=np.zeros(7, int), document_ids=["a"] * 5 + ["b", "c"],
                            representative_n=3)
    assert len(result["representative_ids"][0]) == 3
    assert set(result["representative_ids"][0]) == {"a", "b", "c"}


def test_bounded_reruns_preserve_separate_solutions_and_bootstrap_unique_coverage():
    result = run_stability(reference_result(), [RerunSpec("seed", 15), RerunSpec("bootstrap", 16)],
                            reference_id="reference_fixture", fitter=fake_fitter)
    assert result.results["completed"] == 2 and len(result.results["solutions"]) == 2
    reruns = result.tables["reruns"].set_index("kind")
    assert reruns.loc["seed", "weighted_reference_jaccard"] == pytest.approx(1)
    assert reruns.loc["bootstrap", "weighted_reference_jaccard"] == pytest.approx(1)
    assert reruns.loc["bootstrap", "shared_unique_documents"] < 20
    assert reruns.loc["bootstrap", "sampled_rows"] == 20
    bootstrap = result.results["solutions"][1]
    assert len(bootstrap.results["labels"]) == 20
    assert len(set(bootstrap.results["document_ids"])) < 20
    assert bootstrap.provenance["sample_positions"]
    assert result.provenance["reference_structure_analysis_id"] == "reference_fixture"


def test_failed_reruns_are_retained_and_budget_limits_are_enforced():
    result = run_stability(reference_result(), [RerunSpec("parameter", 12, {"hdbscan_min_cluster_size": 100}),
                                                RerunSpec("seed", 13)], fitter=fake_fitter)
    assert result.results["completed"] == 1
    assert result.tables["reruns"]["status"].tolist() == ["failed", "completed"]
    with pytest.raises(ValueError, match="twenty"):
        run_stability(reference_result(), [RerunSpec()] * 21, fitter=fake_fitter)


def test_no_shared_documents_does_not_claim_stability():
    result = match_clusters(["a", "b"], [0, 0], ["c", "d"], [1, 1])
    assert np.isnan(result["summary"]["weighted_reference_jaccard"])
    assert np.isnan(result["summary"]["ari_including_noise"])
    assert result["summary"]["shared_unique_documents"] == 0


def test_embedding_memory_budget_rejects_batch_before_any_fits():
    def unexpected_fit(*args, **kwargs):
        pytest.fail("The memory budget must be checked before fitting.")
    with pytest.raises(ValueError, match="budget"):
        run_stability(reference_result(), [RerunSpec("seed", 12)],
                      max_embedding_bytes=1, fitter=unexpected_fit)


def test_resampling_and_parameter_perturbations_keep_fitting_seed_fixed():
    seen = []
    def capture(texts, embeddings, **settings):
        seen.append(settings.copy())
        return fake_fitter(texts, embeddings, **settings)
    reference = reference_result()
    run_stability(reference, [RerunSpec("bootstrap", 171), RerunSpec("parameter", 172, {"hdbscan_min_cluster_size": 3}),
                               RerunSpec("seed", 173)], fitter=capture)
    assert [config["random_state"] for config in seen] == [42, 42, 173]
    assert seen[1]["hdbscan_min_cluster_size"] == 3


def test_bootstrap_saved_solution_replays_from_original_representation():
    reference = reference_result()
    validation = run_stability(reference, [RerunSpec("bootstrap", 81)], fitter=fake_fitter)
    saved = validation.results["solutions"][0]
    texts, embeddings, metadata = fixture_data()
    replayed = fit_structure(texts, embeddings, metadata, settings=saved.settings,
                              sample_positions=saved.provenance["sample_positions"], fitter=fake_fitter)
    np.testing.assert_array_equal(replayed.results["labels"], saved.results["labels"])
    assert replayed.results["document_ids"] == saved.results["document_ids"]


def test_topic_assignments_join_canonical_working_data_with_human_labels():
    from nlpsych.project import ProjectState
    from nlpsych.shared import AnalysisResult
    from nlpsych_app.pages.structure import _apply_topic_assignments

    texts, embeddings, metadata = fixture_data()
    project = ProjectState()
    project.load_dataset(pd.DataFrame({"response": texts}))
    representation = project.save_analysis(
        AnalysisResult("representation", inputs=("response",),
                       results={"texts": texts, "embeddings": embeddings, "metadata": metadata}),
        "Fixture representation",
    )
    result = fit_structure(texts, embeddings, metadata,
                           settings={"cluster_reduce_method": "pca", "cluster_reduce_n_components": 2,
                                     "hdbscan_min_cluster_size": 2},
                           representation_id=representation.id, inputs=("response",), fitter=fake_fitter)
    saved = project.save_analysis(result, "Fixture topics")
    project.configurations["structure_topic_annotations"] = {saved.id: {"0": {"label": "Positive theme", "note": ""}}}

    outputs = _apply_topic_assignments(project, saved, "Interview topics")
    assert outputs == ["interview_topics_id", "interview_topics_label",
                       "interview_topics_strength", "interview_topics_is_noise"]
    assert set(outputs) <= set(project.frame)
    assert project.frame.loc[0, "interview_topics_label"] == "Positive theme"
    assert project.roles["interview_topics_label"].role == "categorical"
    assert project.roles["interview_topics_strength"].role == "continuous"
    with pytest.raises(ValueError, match="already exists"):
        _apply_topic_assignments(project, saved, "Interview topics")
    _apply_topic_assignments(project, saved, "Interview topics", replace=True)


def test_structure_ui_renders_saved_solutions_and_saves_bounded_validation(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from nlpsych.project import ProjectState
    from nlpsych.shared import AnalysisResult
    import nlpsych_app.pages.structure as page

    texts, embeddings, metadata = fixture_data()
    project = ProjectState()
    project.load_dataset(pd.DataFrame({"response": texts}))
    representation = project.save_analysis(AnalysisResult("representation", inputs=("response",),
                                           results={"texts": texts, "embeddings": embeddings, "metadata": metadata}), "Fixture representation")
    result = fit_structure(texts, embeddings, metadata, settings={"cluster_reduce_method": "pca",
                           "cluster_reduce_n_components": 2, "hdbscan_min_cluster_size": 2},
                           representation_id=representation.id, inputs=("response",), fitter=fake_fitter)
    saved = project.save_analysis(result, "Fixture topics")
    project.configurations["structure_latest"] = saved.id
    monkeypatch.setattr(page, "run_stability", lambda *args, **kwargs: run_stability(*args, **kwargs, fitter=fake_fitter))
    script = "import streamlit as st\nfrom nlpsych_app.pages.structure import render\nrender(st.session_state['project'])"
    app = AppTest.from_string(script, default_timeout=60)
    app.session_state["project"] = project
    app.session_state["ui_detail_level"] = "Full"
    app.run()
    assert not app.exception, [error.message for error in app.exception]
    app.button(key="nav_structure_view_stability").click().run()
    app.slider(key="structure_validation_runs").set_value(2).run()
    app.button(key="structure_run_validation").click().run()
    assert not app.exception, [error.message for error in app.exception]
    errors = [error.value for error in app.error]
    assert not errors
    updated = app.session_state["project"]
    assert sum(saved.analysis_type == "structure_stability" for saved in updated.analyses.values()) == 1
    assert sum(saved.analysis_type == "structure" for saved in updated.analyses.values()) == 3
