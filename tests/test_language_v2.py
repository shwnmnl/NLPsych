"""Deterministic scientific contracts; no model downloads are used."""
import numpy as np
import pandas as pd
import pytest
from sklearn.manifold import trustworthiness

from nlpsych.language import (
    CURATED_EMBEDDING_MODELS, compare_representations, find_cached_representation, fit_projection, generate_representation,
    pca_diagnostics, preview_tokens, projection_diagnostics, projection_robustness,
)
from nlpsych.project import ProjectState
from nlpsych.shared import AnalysisResult


class FakeTokenizer:
    name_or_path = "fake-tokenizer"
    truncation_side = "right"
    init_kwargs = {"_commit_hash": "abc123"}

    def __call__(self, text, *, add_special_tokens=False, truncation=False):
        assert truncation is False
        return {"input_ids": [int(word) for word in text.split()]}

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


class FakeModel:
    max_seq_length = 6
    tokenizer = FakeTokenizer()
    _modules = {}

    def __init__(self):
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return np.array([[float(np.mean([int(word) for word in text.split()][:4])), 1.0] for text in texts])


class PrefixTokenizer(FakeTokenizer):
    def __call__(self, text, *, add_special_tokens=False, truncation=False):
        assert truncation is False
        return {"input_ids": list(range(len(text.split())))}

    def decode(self, ids, **kwargs):
        return " ".join(f"word{value}" for value in ids)


class PrefixModel(FakeModel):
    max_seq_length = 8
    tokenizer = PrefixTokenizer()

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return np.ones((len(texts), 2), dtype=float)


@pytest.fixture
def preview_model():
    model = FakeModel()
    frame = pd.DataFrame({"text": ["1 2 3 4 5 6", "3 4", None, " "]}, index=[18, 2, 44, 90])
    preview = preview_tokens(frame, ["text"], model, model_id="test/model",
                             card={"language": ["en"], "license": "test-license", "resolved_revision": "abc123"})
    return frame, model, preview


def representation(X, *, indices=None, source="text", texts=None):
    indices = list(range(len(X))) if indices is None else indices
    return AnalysisResult("representation", inputs=(source,),
                          results={"embeddings": np.asarray(X), "metadata": pd.DataFrame({"index": indices, "source_column": source}),
                                   "texts": [str(i) for i in indices] if texts is None else texts})


def test_curated_registry_has_reviewed_models_and_defers_unsafe_nomic_runtime():
    models = {item["id"]: item for item in CURATED_EMBEDDING_MODELS}
    assert set(models) == {
        "sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2",
        "ibm-granite/granite-embedding-small-english-r2", "nomic-ai/nomic-embed-text-v1.5",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "intfloat/multilingual-e5-small",
        "ibm-granite/granite-embedding-97m-multilingual-r2",
        "ibm-granite/granite-embedding-311m-multilingual-r2", "Qwen/Qwen3-Embedding-0.6B",
    }
    assert models["sentence-transformers/all-MiniLM-L6-v2"]["context_limit"] == 256
    assert models["ibm-granite/granite-embedding-97m-multilingual-r2"]["context_limit"] == 32768
    assert models["intfloat/multilingual-e5-small"]["input_prefix"] == "query: "
    assert models["nomic-ai/nomic-embed-text-v1.5"]["available"] is False


def test_reviewed_symmetric_prefix_is_counted_and_used_for_every_encoding():
    model = PrefixModel()
    frame = pd.DataFrame({"text": ["one two three four five"]})
    preview = preview_tokens(frame, ["text"], model, model_id="intfloat/multilingual-e5-small")
    assert preview.input_prefix == "query: "
    assert preview.content_limit == 5  # eight positions minus two special and one prefix token
    assert preview.table.input_prefix_tokens.tolist() == [1]
    result = generate_representation(preview, model, normalize=False)
    assert model.calls[0][0] == ["query: one two three four five"]
    assert result.settings["prompt"] == "query: "


def test_preview_measures_full_tokens_without_encoding_and_records_identity(preview_model):
    _, model, preview = preview_model
    assert model.calls == []
    assert preview.table.content_tokens.tolist() == [6, 2]
    assert preview.table.tokens_with_special.tolist() == [8, 4]
    assert preview.table.exceeds_limit.tolist() == [True, False]
    assert preview.table.tokens_removed_if_truncated.tolist() == [2, 0]
    assert preview.exceeding_fraction == 0.5
    assert preview.excluded_rows == 2
    assert preview.metadata["index"].tolist() == [18, 2]
    assert preview.provenance["revision"] == "abc123"
    assert preview.provenance["license"] == "test-license"
    assert preview.provenance["training_domain"] == "unknown"
    assert preview.provenance["pooling"] == "unknown"


def test_substantial_truncation_requires_acknowledgement_before_model_call(preview_model):
    _, model, preview = preview_model
    with pytest.raises(ValueError, match="explicit acknowledgement"):
        generate_representation(preview, model)
    assert model.calls == []
    result = generate_representation(preview, model, acknowledge_truncation=True, normalize=False)
    assert result.analysis_type == "representation"
    assert result.results["embeddings"][:, 0].tolist() == [2.5, 3.5]
    assert result.provenance["estimated_removed_token_fraction"] == 0.25
    assert result.results["texts"] == preview.texts
    assert model.calls[0][1]["prompt"] == ""


def test_chunk_mean_and_weighted_pooling_differ_and_normalize_only_after_pooling(preview_model):
    _, model, preview = preview_model
    mean = generate_representation(preview, model, strategy="chunk_mean", normalize=False)
    weighted = generate_representation(preview, model, strategy="chunk_weighted", normalize=False)
    assert mean.results["embeddings"][0, 0] == 4.0  # means 2.5 and 5.5, equal weights
    assert weighted.results["embeddings"][0, 0] == 3.5  # weights four and two tokens
    assert weighted.tables["token_diagnostics"].actual_chunks.tolist() == [2, 1]
    normalized = generate_representation(preview, model, strategy="chunk_weighted", normalize=True)
    np.testing.assert_allclose(np.linalg.norm(normalized.results["embeddings"], axis=1), 1.0)
    np.testing.assert_allclose(normalized.results["embeddings"][0], np.array([3.5, 1]) / np.sqrt(3.5**2 + 1))
    assert all(len(text.split()) <= 4 for texts, _ in model.calls for text in texts)


def test_matching_data_and_configuration_reuses_saved_representation(preview_model):
    frame, model, preview = preview_model
    project = ProjectState()
    project.load_dataset(frame)
    result = generate_representation(preview, model, strategy="chunk_weighted")
    saved = project.save_analysis(result, "Test representation")
    assert find_cached_representation(project, preview, strategy="chunk_weighted") is saved
    assert find_cached_representation(project, preview, strategy="chunk_mean") is None
    changed = frame.copy()
    changed.loc[18, "text"] = "1 2"
    newer = preview_tokens(changed, ["text"], model, model_id="test/model")
    assert find_cached_representation(project, newer, strategy="chunk_weighted") is None


def test_geometry_matches_sklearn_and_identity_projection_is_perfect():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 5))
    Z = X[:, :2]
    details = projection_diagnostics(X, Z, n_neighbors=4, metric="euclidean")
    assert details["metrics"]["trustworthiness"] == pytest.approx(trustworthiness(X, Z, n_neighbors=4))
    assert details["metrics"]["continuity"] == pytest.approx(trustworthiness(Z, X, n_neighbors=4))
    perfect = projection_diagnostics(X, X, n_neighbors=4, metric="euclidean")
    for value in perfect["metrics"].values():
        assert value == pytest.approx(1)


def test_geometry_sample_is_bounded_deterministic_and_rejects_invalid_k():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(70, 4))
    a = projection_diagnostics(X, X[:, :2], max_samples=20, n_neighbors=3, seed=12)
    b = projection_diagnostics(X, X[:, :2], max_samples=20, n_neighbors=3, seed=12)
    assert a["sample_positions"] == b["sample_positions"]
    assert len(a["sample_positions"]) == 20
    assert a["metrics"] == b["metrics"]
    with pytest.raises(ValueError, match="half"):
        projection_diagnostics(X, X[:, :2], max_samples=20, n_neighbors=10)
    with pytest.raises(ValueError, match="2000"):
        projection_diagnostics(X, X[:, :2], max_samples=10000)
    X[0] = 0
    with pytest.raises(ValueError, match="zero embedding"):
        projection_diagnostics(X, X[:, :2], metric="cosine")


def test_pca_reports_full_spectrum_thresholds_and_retained_variance():
    X = np.random.default_rng(22).normal(size=(100, 8))
    details = pca_diagnostics(X, thresholds=(0.8, 1.0))
    assert len(details["variance"]) == 8
    assert details["variance"].explained_variance.sum() == pytest.approx(1)
    assert details["thresholds"].iloc[-1].components == 8
    assert details["retained_variance"] == pytest.approx(details["variance"].explained_variance.iloc[:2].sum())
    assert any(d.code == "low_projection_variance" for d in details["diagnostics"])
    with pytest.raises(ValueError, match="identical"):
        pca_diagnostics(np.ones((10, 3)))


def test_fit_projection_and_bounded_pca_robustness_are_reproducible():
    X = np.random.default_rng(55).normal(size=(25, 5))
    projected = fit_projection(X, method="pca", n_neighbors=3)
    assert projected.results["coordinates"].shape == (25, 2)
    assert set(projected.tables) == {"explained_variance", "variance_thresholds"}
    robust = projection_robustness(X, method="pca", n_neighbors=3, max_samples=20)
    assert len(robust.tables["runs"]) == 3
    np.testing.assert_allclose(robust.tables["stability"].neighbor_overlap, 1)
    np.testing.assert_allclose(robust.tables["stability"].procrustes_disparity, 0, atol=1e-20)
    assert len(robust.provenance["sample_positions"]) == 20
    with pytest.raises(ValueError, match="three distinct"):
        projection_robustness(X, seeds=(1, 2, 3, 4))


def test_projection_figure_joins_canonical_variables_and_wraps_response_hover():
    from nlpsych_app.pages.language import _scatter

    project = ProjectState()
    responses = ["A deliberately long response that should wrap across readable hover lines." for _ in range(4)]
    project.load_dataset(pd.DataFrame({"text": responses, "group": ["A", "B", "A", "B"],
                                       "factor_score": [0.2, 0.8, 1.4, 2.0]}))
    metadata = pd.DataFrame({"index": range(4), "source_column": ["text"] * 4})
    appearance = {
        "dimensions": 2, "color": "factor_score", "color_mode": "continuous",
        "categorical_palette": "Safe", "custom_palette": [], "continuous_scale": "Viridis",
        "reverse_scale": False, "marker_size": 8, "opacity": 0.8, "show_response": True,
        "hover_fields": ["group"], "hover_width": 35, "hover_limit": 600,
        "show_identity": True, "show_source": True, "template": "plotly_white", "height": 560,
        "font_size": 14, "show_legend": True, "show_grid": True, "show_axes": True,
        "x_label": "", "y_label": "", "z_label": "", "figure_title": "",
        "transparent": False, "paper_background": None, "plot_background": None,
    }
    figure, plotted = _scatter(np.arange(8).reshape(4, 2), metadata, project, texts=responses,
                               appearance=appearance, title="Projection")
    assert plotted.factor_score.tolist() == [0.2, 0.8, 1.4, 2.0]
    assert "<br>" in figure.data[0].customdata[0][1]
    assert "Response" in figure.data[0].hovertemplate

    figure_3d, _ = _scatter(np.arange(12).reshape(4, 3), metadata, project, texts=responses,
                            appearance={**appearance, "dimensions": 3}, title="Projection")
    assert figure_3d.data[0].type == "scatter3d"


def test_comparison_aligns_source_and_row_identity_before_metrics():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(20, 4))
    order = np.arange(19, -1, -1)
    rotation, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    first = representation(X)
    second = representation((X @ rotation)[order], indices=order.tolist())
    compared = compare_representations({"first": first, "rotated": second}, n_neighbors=3, max_samples=12)
    row = compared.tables["comparisons"].iloc[0]
    assert row.similarity_pearson == pytest.approx(1)
    assert row.distance_spearman_rsa == pytest.approx(1)
    assert row.neighbor_overlap == 1
    assert row.procrustes_disparity == pytest.approx(0, abs=1e-20)
    assert len(compared.provenance["sample_identities"]) == 12


def test_comparison_reports_coverage_and_cluster_agreement_without_noise():
    X = np.random.default_rng(18).normal(size=(18, 4))
    first = representation(X)
    second = representation(X[3:], indices=list(range(3, 18)))
    keys = pd.MultiIndex.from_arrays([["text"] * 18, range(18)], names=["source_column", "index"])
    clusters = pd.Series([-1] * 4 + [0] * 7 + [1] * 7, index=keys)
    result = compare_representations({"a": first, "b": second}, n_neighbors=3, labels={"a": clusters, "b": clusters})
    assert result.tables["coverage"].excluded_from_intersection.tolist() == [3, 0]
    assert result.tables["comparisons"].iloc[0].cluster_ari == 1
    assert result.tables["comparisons"].iloc[0].cluster_rows == 14
    from nlpsych.reporting.reproduce import replay_capability
    assert result.provenance["external_labels"] is True
    assert replay_capability(result)["status"] == "unsupported"
    second.results["texts"][0] = "changed"
    with pytest.raises(ValueError, match="different text"):
        compare_representations({"a": first, "b": second}, n_neighbors=3)


def test_preview_and_comparison_validate_schema_without_downloads(preview_model):
    frame, model, preview = preview_model
    with pytest.raises(ValueError, match="non-string"):
        preview_tokens(pd.DataFrame({"text": [1, "2"]}), ["text"], model, model_id="fake")
    model.max_seq_length = 9
    with pytest.raises(ValueError, match="changed after preview"):
        generate_representation(preview, model, strategy="chunk_mean")
    X = np.random.default_rng(3).normal(size=(10, 3))
    a, b = representation(X), representation(X)
    b.results["metadata"].loc[1, "index"] = 0
    with pytest.raises(ValueError, match="must be unique"):
        compare_representations({"a": a, "b": b}, n_neighbors=2)


@pytest.mark.parametrize("method,parameters", [("tsne", {"perplexity": 4, "max_iter": 250}), ("umap", {"n_neighbors": 4})])
def test_installed_stochastic_reducers_return_finite_aligned_views(method, parameters):
    X = np.random.default_rng(37).normal(size=(18, 5))
    try:
        result = fit_projection(X, method=method, parameters=parameters, n_neighbors=3)
    except RuntimeError as exc:
        if method == "umap" and "cannot cache function" in str(exc):
            pytest.skip(f"UMAP runtime unavailable in this environment: {exc}")
        raise
    assert result.results["coordinates"].shape == (18, 2)
    assert np.isfinite(result.results["coordinates"]).all()
    assert 0 <= result.results["metrics"]["trustworthiness"] <= 1


def test_language_page_renders_saved_representation_without_loading_model():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string('''
import numpy as np
import pandas as pd
import streamlit as st
from nlpsych.project import ProjectState
from nlpsych.shared import AnalysisResult
from nlpsych_app.pages.language import render
project = ProjectState()
frame = pd.DataFrame({"text": ["A short verbal report " + str(i) for i in range(12)]})
frame["group"] = ["A" if i % 2 else "B" for i in range(12)]
frame["factor_score"] = np.linspace(-1, 1, 12)
project.load_dataset(frame)
st.session_state["ui_detail_level"] = "Full"
result = AnalysisResult("representation", inputs=("text",), results={
    "embeddings": np.random.default_rng(3).normal(size=(12, 4)),
    "metadata": pd.DataFrame({"index": range(12), "source_column": "text"}),
    "texts": frame["text"].tolist()})
project.save_analysis(result, "Synthetic representation")
render(project)
''', default_timeout=30).run()
    assert not app.exception
    assert any(button.label == "Load model and preview token lengths" for button in app.button)
    app.button(key="nav_language_view_projections").click().run()
    assert any(button.label == "Fit and save projection" for button in app.button)
    assert any(widget.key == "lang2_thresholds" for widget in app.multiselect)
    assert app.selectbox(key="lang2_dimensions").options == ["2D", "3D"]
    assert "factor_score" in app.selectbox(key="lang2_color").options
    app.selectbox(key="lang2_color").select("factor_score").run()
    assert any(widget.key == "lang2_projection_continuous_scale" for widget in app.selectbox)
    app.button(key="lang2_fit").click().run()
    assert not app.error, [error.value for error in app.error]
    assert not app.exception, [error.message for error in app.exception]
    app.selectbox(key="lang2_reducer").select("umap").run()
    assert any(widget.key == "lang2_seed" for widget in app.number_input)
    assert not any(widget.key == "lang2_thresholds" for widget in app.multiselect)


def test_compare_models_generates_both_representations_in_one_workflow():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string('''
import numpy as np
import pandas as pd
import streamlit as st
from nlpsych.project import ProjectState
from nlpsych_app.pages import language

class Tokenizer:
    name_or_path = "test-tokenizer"
    truncation_side = "right"
    init_kwargs = {"_commit_hash": "test-revision"}
    def __call__(self, text, *, add_special_tokens=False, truncation=False):
        return {"input_ids": list(range(len(text.split())))}
    def num_special_tokens_to_add(self, pair=False):
        return 2
    def decode(self, ids, **kwargs):
        return " ".join(str(value) for value in ids)

class Model:
    max_seq_length = 100
    tokenizer = Tokenizer()
    _modules = {}
    def __init__(self, model_id):
        self.model_id = model_id
    def get_sentence_embedding_dimension(self):
        return 4
    def encode(self, texts, **kwargs):
        offset = 1 if "MiniLM" in self.model_id else 2
        return np.asarray([[len(text), sum(map(ord, text)) % 31 + offset,
                            (sum(map(ord, text)) % 17) * offset + 1, i + offset]
                           for i, text in enumerate(texts)], dtype=float)

models = st.session_state.setdefault("language_compare_models", {})
language._load_model = lambda model_id, revision, local: (
    models.setdefault(model_id, Model(model_id)),
    {"language": ["en"], "license": "test", "resolved_revision": "test-revision"})
if "language_compare_project" not in st.session_state:
    project = ProjectState()
    project.load_dataset(pd.DataFrame({"text": [f"A distinct test response number {i}" for i in range(12)]}))
    st.session_state["language_compare_project"] = project
language.render(st.session_state["language_compare_project"])
''', default_timeout=60).run()
    app.button(key="nav_language_view_compare_models").click().run()
    model_options = app.selectbox(key="lang2_compare_b_model_choice").options
    app.selectbox(key="lang2_compare_b_model_choice").select(model_options[1]).run()
    app.button(key="lang2_compare_preview").click().run()
    assert not app.error, [error.value for error in app.error]
    assert not app.exception, [error.message for error in app.exception]
    app.button(key="lang2_compare").click().run()
    assert not app.error, [error.value for error in app.error]
    assert not app.exception, [error.message for error in app.exception]
    project = app.session_state["language_compare_project"]
    assert len([saved for saved in project.analyses.values() if saved.analysis_type == "representation"]) == 2
    assert len([saved for saved in project.analyses.values() if saved.analysis_type == "representation_comparison"]) == 1
    assert not app.exception, [error.message for error in app.exception]
