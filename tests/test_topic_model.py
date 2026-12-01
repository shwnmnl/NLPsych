import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import nlpsych.structure.topic_model as topic_modeling
from nlpsych.structure.topic_model import (
    _document_probabilities,
    build_topic_assignments,
    build_topic_plot,
    fit_topic_model,
    summarize_topics,
)


class FakeTopicModel:
    def __init__(self):
        self._topics = {
            0: [("therapy", 0.5), ("mood", 0.3), ("anxiety", 0.2)],
            1: [("market", 0.5), ("stocks", 0.3), ("returns", 0.2)],
        }

    def get_topic(self, topic_id: int):
        return self._topics.get(int(topic_id), [])

    def get_topic_info(self):
        return pd.DataFrame(
            {
                "Topic": [0, 1, -1],
                "Count": [2, 2, 1],
            }
        )

    def get_document_info(self, docs):
        return pd.DataFrame(
            {
                "Document": list(docs),
                "Probability": [0.91, 0.87, 0.95, np.nan, 0.89],
            }
        )

    def get_representative_docs(self):
        return {
            0: [
                "Therapy session focused on sleep and mood regulation.",
                "Mood improved after several sessions and less anxiety.",
            ],
            1: [
                "Markets rallied after the earnings report.",
                "Stock returns were volatile across the quarter.",
            ],
        }


class FakeReducer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeUMAP(FakeReducer):
    pass


class FakePCA(FakeReducer):
    pass


class FakeCTFIDF:
    def __init__(self, reduce_frequent_words=False):
        self.reduce_frequent_words = reduce_frequent_words


class FakeBERTopicModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.docs = None
        self.embeddings = None

    def fit_transform(self, docs, embeddings=None):
        self.docs = list(docs)
        self.embeddings = None if embeddings is None else np.asarray(embeddings)
        return [0] * len(self.docs), np.ones(len(self.docs), dtype=float)


class FakePlotTopicModel:
    def __init__(self):
        self.calls = []
        self.topic_embeddings_ = np.array(
            [
                [1.0, 0.0, 0.1],
                [0.2, 0.9, 0.1],
                [0.1, 0.2, 0.95],
            ],
            dtype=float,
        )
        self.c_tf_idf_ = self.topic_embeddings_.copy()
        self.topic_sizes_ = {0: 12, 1: 9, 2: 4}
        self.custom_labels_ = None
        self._outliers = 1

    def _record(self, name: str, **kwargs):
        self.calls.append((name, kwargs))
        return {"plot_name": name, "kwargs": kwargs}

    def get_topic_info(self):
        return pd.DataFrame(
            {
                "Topic": [0, 1, 2, -1],
                "Count": [12, 9, 4, 2],
            }
        )

    def get_topics(self):
        return {
            0: [("therapy", 0.5)],
            1: [("market", 0.5)],
            2: [("weather", 0.5)],
            -1: [],
        }

    def visualize_topics(self, **kwargs):
        return self._record("visualize_topics", **kwargs)

    def visualize_barchart(self, **kwargs):
        return self._record("visualize_barchart", **kwargs)

    def visualize_heatmap(self, **kwargs):
        return self._record("visualize_heatmap", **kwargs)

    def visualize_hierarchy(self, **kwargs):
        return self._record("visualize_hierarchy", **kwargs)

    def visualize_term_rank(self, **kwargs):
        return self._record("visualize_term_rank", **kwargs)

    def visualize_documents(self, **kwargs):
        return self._record("visualize_documents", **kwargs)


class FakeScatterglTopicModel:
    def visualize_documents(self, **kwargs):
        fig = go.Figure()
        fig.add_trace(
            go.Scattergl(
                x=[0.1, 0.2],
                y=[0.3, 0.4],
                mode="markers",
                name="topic-0",
            )
        )
        return fig


class FakeProbabilityTopicModel:
    def get_document_info(self, docs):
        raise RuntimeError("doc info unavailable")

    def get_topic_info(self):
        return pd.DataFrame({"Topic": [0, 1, -1]})


class FakeRepresentativeDocsTopicModel:
    def get_topic_info(self):
        return pd.DataFrame({"Topic": [0, -1], "Count": [2, 1]})

    def get_topic(self, topic_id: int):
        if int(topic_id) == 0:
            return [("therapy", 0.4), ("mood", 0.3)]
        return []

    def get_representative_docs(self):
        return {0: "A single representative document string."}


FakePlotTopicModel.visualize_topics.__module__ = "bertopic.plotting._topics"


def _sample_topic_inputs():
    meta_df = pd.DataFrame(
        {
            "index": [10, 11, 12, 13, 14],
            "source_column": ["text_a", "text_a", "text_b", "text_b", "text_b"],
        }
    )
    texts = [
        "Therapy session focused on sleep and mood regulation.",
        "Mood improved after several sessions and less anxiety.",
        "Markets rallied after the earnings report.",
        "This fragment does not belong to any clear topic.",
        "Stock returns were volatile across the quarter.",
    ]
    topics = np.array([0, 0, 1, -1, 1], dtype=int)
    probs = np.array([0.91, 0.87, 0.95, np.nan, 0.89], dtype=float)
    return meta_df, texts, topics, probs


def test_fit_topic_model_raises_clear_error_when_optional_deps_missing(monkeypatch):
    monkeypatch.setattr(topic_modeling, "HAS_BERTOPIC", False)

    with pytest.raises(RuntimeError, match=r"pip install nlpsych"):
        fit_topic_model(["doc one"], np.array([[1.0, 0.0, 0.0]]))


def test_build_topic_assignments_preserves_row_order_and_required_columns():
    meta_df, texts, topics, probs = _sample_topic_inputs()

    assignments = build_topic_assignments(
        meta_df,
        texts,
        topics,
        probs,
        FakeTopicModel(),
    )

    assert assignments["index"].tolist() == meta_df["index"].tolist()
    assert assignments["source_column"].tolist() == meta_df["source_column"].tolist()
    assert assignments["text"].tolist() == texts
    assert assignments["topic_id"].tolist() == topics.tolist()
    assert assignments["is_outlier"].tolist() == [False, False, False, True, False]
    assert assignments.loc[0, "topic_label"].startswith("Topic 0:")
    assert assignments.loc[3, "topic_label"] == "Outlier / noise"
    assert assignments.loc[0, "topic_probability"] == pytest.approx(0.91)
    assert assignments.columns[:7].tolist() == [
        "index",
        "source_column",
        "text",
        "topic_id",
        "topic_label",
        "topic_probability",
        "is_outlier",
    ]


def test_summarize_topics_returns_expected_columns_and_includes_noise():
    meta_df, texts, topics, probs = _sample_topic_inputs()
    assignments = build_topic_assignments(meta_df, texts, topics, probs, FakeTopicModel())

    summary = summarize_topics(FakeTopicModel(), assignments, representative_docs=2)

    assert summary.columns.tolist() == [
        "topic_id",
        "topic_label",
        "count",
        "share",
        "top_terms",
        "representative_docs",
    ]
    assert set(summary["topic_id"].tolist()) == {0, 1, -1}
    noise_row = summary.loc[summary["topic_id"].eq(-1)].iloc[0]
    assert noise_row["topic_label"] == "Outlier / noise"
    assert noise_row["count"] == 1
    assert (
        summary.loc[summary["topic_id"].eq(0), "representative_docs"]
        .iloc[0]
        .startswith("Therapy session")
    )

    # A model that returns one string per topic is read as one document, not as characters.
    single = summarize_topics(
        FakeRepresentativeDocsTopicModel(),
        pd.DataFrame(
            {
                "topic_id": [0, 0, -1],
                "topic_label": ["Topic 0", "Topic 0", "Outlier / noise"],
                "text": ["doc one", "doc two", "noise doc"],
            }
        ),
        representative_docs=1,
    )
    row = single.loc[single["topic_id"].eq(0)].iloc[0]
    assert row["top_terms"] == "therapy, mood"
    assert row["representative_docs"] == "A single representative document string."


def test_summarize_topics_handles_empty_frames_and_missing_required_columns():
    empty = pd.DataFrame(columns=["topic_id", "topic_label", "text"])
    summary = summarize_topics(FakeRepresentativeDocsTopicModel(), empty)
    assert summary.empty
    assert summary.columns.tolist() == [
        "topic_id",
        "topic_label",
        "count",
        "share",
        "top_terms",
        "representative_docs",
    ]
    with pytest.raises(ValueError, match="missing required columns"):
        summarize_topics(FakeRepresentativeDocsTopicModel(), pd.DataFrame({"topic_id": [0]}))


@pytest.fixture
def fake_bertopic(monkeypatch):
    """Swap BERTopic and its parts for recorders; returns a switch for the UMAP dependency."""
    monkeypatch.setattr(topic_modeling, "HAS_BERTOPIC", True)
    monkeypatch.setattr(topic_modeling, "HAS_HDBSCAN", True)
    monkeypatch.setattr(topic_modeling, "BERTopic", FakeBERTopicModel)
    monkeypatch.setattr(topic_modeling, "ClassTfidfTransformer", FakeCTFIDF)
    monkeypatch.setattr(topic_modeling, "PCA", FakePCA)
    monkeypatch.setattr(topic_modeling, "umap", type("FakeUMAPModule", (), {"UMAP": FakeUMAP}))
    monkeypatch.setattr(
        topic_modeling, "hdbscan", type("FakeHDBSCANModule", (), {"HDBSCAN": FakeReducer})
    )

    def with_umap(available: bool) -> None:
        monkeypatch.setattr(topic_modeling, "HAS_TOPIC_UMAP", available)

    return with_umap


def _docs_and_embeddings(n_docs: int, n_features: int):
    rng = np.random.default_rng(0)
    return [f"doc {i}" for i in range(n_docs)], rng.normal(size=(n_docs, n_features))


@pytest.mark.parametrize(
    ("umap_available", "n_docs", "n_features", "settings", "expected_type", "expected"),
    [
        pytest.param(
            True,
            5,
            2,
            {
                "cluster_reduce_method": "umap",
                "cluster_reduce_n_components": 3,
                "umap_n_neighbors": 7,
                "umap_min_dist": 0.2,
                "umap_metric": "manhattan",
                "random_state": 11,
            },
            FakeUMAP,
            {
                "n_neighbors": 4,  # capped below the number of documents
                "n_components": 3,
                "min_dist": 0.2,
                "metric": "manhattan",
                "init": "random",
                "low_memory": True,
                "n_jobs": 1,
                "random_state": 11,
            },
            id="umap_settings_passed_through",
        ),
        pytest.param(
            True,
            3,
            8,
            {"cluster_reduce_method": "umap", "cluster_reduce_n_components": 4, "random_state": 9},
            FakePCA,
            {"n_components": 3, "random_state": 9},
            id="umap_falls_back_to_pca_for_too_few_documents",
        ),
        pytest.param(
            False,
            4,
            4,
            {"cluster_reduce_method": "pca", "cluster_reduce_n_components": 3, "random_state": 13},
            FakePCA,
            {"n_components": 3, "random_state": 13},
            id="pca_without_umap_installed",
        ),
        pytest.param(
            False,
            6,
            6,
            {
                "cluster_reduce_method": "pca",
                "cluster_reduce_n_components": None,
                "umap_n_components": 6,
                "random_state": 42,
            },
            FakePCA,
            {"n_components": 6, "random_state": 42},
            id="umap_n_components_used_when_unset",
        ),
    ],
)
def test_fit_topic_model_builds_the_requested_reducer(
    fake_bertopic, umap_available, n_docs, n_features, settings, expected_type, expected
):
    fake_bertopic(umap_available)
    texts, embeddings = _docs_and_embeddings(n_docs, n_features)
    topic_model, topics, probs = fit_topic_model(
        texts, embeddings, hdbscan_min_cluster_size=2, hdbscan_min_samples=1, **settings
    )
    reducer = topic_model.kwargs["umap_model"]
    assert type(reducer) is expected_type
    assert reducer.kwargs == expected
    assert len(topics) == n_docs
    assert probs.shape == (n_docs,)


def test_fit_topic_model_rejects_more_pca_components_than_the_data_allow(fake_bertopic):
    fake_bertopic(False)
    texts, embeddings = _docs_and_embeddings(2, 2)
    with pytest.raises(ValueError, match="min\\(n_samples, n_features\\)"):
        fit_topic_model(
            texts, embeddings, cluster_reduce_method="pca", cluster_reduce_n_components=3
        )


def test_document_probabilities_fall_back_to_the_matrix_and_check_alignment():
    model = FakeProbabilityTopicModel()
    texts = ["doc a", "doc b", "doc c"]
    matrix = np.array([[0.8, 0.2], [0.1, 0.9], [0.6, 0.4]])
    # Known topic: its column; unknown topic: the row maximum; noise: missing.
    values = _document_probabilities(model, texts, np.array([0, 9, -1]), matrix)
    assert values[0] == pytest.approx(0.8)
    assert values[1] == pytest.approx(0.9)
    assert np.isnan(values[2])
    for misaligned in (np.array([0.5, 0.2]), matrix[:2]):
        with pytest.raises(ValueError, match="align with topics"):
            _document_probabilities(model, texts, np.array([0, 1, 0]), misaligned)


@pytest.mark.parametrize(
    ("plot_type", "kwargs", "expected_method"),
    [
        ("barchart", {"top_n_topics": 3, "n_words": 7, "autoscale": True}, "visualize_barchart"),
        ("heatmap", {"topics": [0, 1], "n_clusters": 2, "use_ctfidf": False}, "visualize_heatmap"),
        (
            "hierarchy",
            {"top_n_topics": 4, "orientation": "bottom", "use_ctfidf": True},
            "visualize_hierarchy",
        ),
        ("term_rank", {"topics": [1], "log_scale": True}, "visualize_term_rank"),
        (
            "documents",
            {
                "docs": ["a", "b", "c"],
                "topics": [0, 1],
                "reduced_embeddings": np.array([[0.0, 0.1], [0.2, 0.3], [0.4, 0.5]]),
                "sample": 0.5,
                "hide_annotations": True,
                "hide_document_hover": False,
            },
            "visualize_documents",
        ),
    ],
)
def test_build_topic_plot_dispatches_to_expected_method(plot_type, kwargs, expected_method):
    model = FakePlotTopicModel()

    fig = build_topic_plot(model, plot_type, **kwargs)

    assert fig["plot_name"] == expected_method
    assert model.calls[-1][0] == expected_method
    for key, expected in kwargs.items():
        actual = model.calls[-1][1][key]
        if isinstance(expected, np.ndarray):
            assert np.array_equal(actual, expected)
        else:
            assert actual == expected


@pytest.mark.parametrize(
    ("plot_type", "kwargs"),
    [
        ("term_rank", {"log_scale": True}),
        (
            "documents",
            {"docs": ["a", "b", "c"], "embeddings": np.array([[1.0, 0.0], [0.8, 0.2], [0.2, 0.8]])},
        ),
    ],
)
def test_build_topic_plot_turns_top_n_topics_into_the_largest_topic_ids(plot_type, kwargs):
    model = FakePlotTopicModel()
    build_topic_plot(model, plot_type, top_n_topics=2, **kwargs)
    passed = model.calls[-1][1]
    assert passed["topics"] == [0, 1]
    assert "top_n_topics" not in passed


def test_build_topic_plot_returns_plain_scatter_figures():
    # Few topics: the intertopic map is drawn here instead of by BERTopic.
    model = FakePlotTopicModel()
    fig = build_topic_plot(model, "intertopic_map", topics=[0, 1, 2], use_ctfidf=False, width=640)
    assert isinstance(fig, go.Figure)
    assert model.calls == []
    assert [trace.type for trace in fig.data] == ["scatter"]
    # WebGL document maps are converted so they export and archive like other figures.
    fig = build_topic_plot(
        FakeScatterglTopicModel(),
        "documents",
        docs=["a", "b"],
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]]),
    )
    assert [trace.type for trace in fig.data] == ["scatter"]


@pytest.mark.parametrize(
    ("plot_type", "kwargs", "message"),
    [
        ("intertopic_map", {"topics": [0], "top_n_topics": 2}, "either topics or top_n_topics"),
        ("term_rank", {"n_words": 5}, "not supported"),
        ("documents", {"topics": [0]}, "docs are required"),
        ("documents", {"docs": ["a", "b"], "sample": 0.0}, "sample must be between 0 and 1"),
        (
            "documents",
            {"docs": ["a", "b"], "reduced_embeddings": np.ones((2, 3))},
            "reduced_embeddings must be a 2D array with exactly 2 columns",
        ),
        (
            "documents",
            {"docs": ["a", "b"], "embeddings": np.array([[0.1, 0.2]])},
            "embeddings must align with docs",
        ),
        ("hierarchy", {"orientation": "right"}, "orientation must be either 'left' or 'bottom'"),
    ],
)
def test_build_topic_plot_rejects_invalid_arguments(plot_type, kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_topic_plot(FakePlotTopicModel(), plot_type, **kwargs)


def test_fit_topic_model_returns_topics_aligned_to_input_length():
    try:
        __import__("bertopic")
        __import__("hdbscan")
        __import__("umap")
    except Exception as exc:
        pytest.skip(f"topic-modeling runtime deps unavailable: {exc}")

    texts = [
        "Cats purr and nap on the sofa.",
        "Kittens chase toys and sleep indoors.",
        "Dogs bark loudly during the walk.",
        "Puppies chase balls in the yard.",
        "Stocks rallied after stronger earnings.",
        "Markets fell as bond yields increased.",
    ]
    embeddings = np.array(
        [
            [1.00, 0.00, 0.00, 0.00],
            [0.95, 0.05, 0.00, 0.00],
            [0.00, 1.00, 0.00, 0.00],
            [0.05, 0.95, 0.00, 0.00],
            [0.00, 0.00, 1.00, 0.00],
            [0.00, 0.00, 0.95, 0.05],
        ],
        dtype=float,
    )

    topic_model, topics, probs = fit_topic_model(
        texts,
        embeddings,
        umap_n_neighbors=2,
        umap_n_components=2,
        umap_min_dist=0.0,
        umap_metric="cosine",
        hdbscan_min_cluster_size=2,
        hdbscan_min_samples=1,
        top_n_words=5,
        ngram_range=(1, 1),
        random_state=7,
    )

    assert topic_model is not None
    assert len(topics) == len(texts)
    assert np.asarray(topics).dtype.kind in {"i", "u"}
    if probs is not None:
        assert np.asarray(probs).shape[0] == len(texts)
