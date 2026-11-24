"""Known-answer checks for topic discovery with a real BERTopic fit.

Three groups of responses use clearly different vocabularies and sit in clearly separated
regions of embedding space, so a correct pipeline must recover three topics whose top words
are the words that distinguish them.
"""

import numpy as np
import pytest

pytest.importorskip("bertopic")
pytest.importorskip("hdbscan")

from nlpsych.structure.topic_model import fit_topic_model  # noqa: E402

THEMES = {
    "sleep": ["insomnia", "nightmares", "bedtime", "awake", "tired"],
    "work": ["deadline", "manager", "meeting", "overtime", "promotion"],
    "family": ["sister", "parents", "wedding", "grandmother", "cousins"],
}


def three_theme_corpus(per_theme=30, seed=0):
    rng = np.random.default_rng(seed)
    texts, embeddings = [], []
    for index, words in enumerate(THEMES.values()):
        centre = np.zeros(8)
        centre[index] = 10.0
        for _ in range(per_theme):
            chosen = rng.choice(words, size=3, replace=False)
            texts.append(f"I keep thinking about {' and '.join(chosen)} lately")
            embeddings.append(centre + rng.normal(scale=0.3, size=8))
    return texts, np.asarray(embeddings)


def test_topic_words_are_the_words_that_distinguish_each_topic():
    texts, embeddings = three_theme_corpus()
    model, topics, _ = fit_topic_model(
        texts,
        embeddings,
        cluster_reduce_method="pca",
        cluster_reduce_n_components=3,
        hdbscan_min_cluster_size=10,
    )
    found = sorted(set(topics) - {-1})
    assert len(found) == 3
    for topic in found:
        top_words = {word for word, _ in model.get_topic(topic)[:5]}
        # Each topic's top words must come from exactly one theme's vocabulary.
        overlaps = [len(top_words & set(words)) for words in THEMES.values()]
        assert max(overlaps) >= 3, (topic, top_words)


def test_default_smallest_topic_size_scales_with_the_number_of_documents():
    from nlpsych.structure.topic_model import default_min_cluster_size

    assert [default_min_cluster_size(n) for n in (40, 500, 1000, 10_000)] == [5, 10, 20, 50]


def test_saved_solution_records_the_resolved_smallest_topic_size():
    import pandas as pd

    from nlpsych.structure import fit_structure

    texts, embeddings = three_theme_corpus()
    metadata = pd.DataFrame({"source_column": "response", "index": range(len(texts))})
    result = fit_structure(
        texts,
        embeddings,
        metadata,
        settings={"cluster_reduce_method": "pca", "cluster_reduce_n_components": 3},
    )
    assert result.settings["hdbscan_min_cluster_size"] == 5  # 2% of 90 documents, floor 5


def test_stop_words_follow_the_text_language():
    from nlpsych.project import ProjectState, TextLanguage
    from nlpsych_web.service.structure import _stop_words_for

    project = ProjectState("languages")
    assert _stop_words_for(project, ("response",)) == "english"  # unknown language
    project.text_languages["response"] = TextLanguage("French", confirmed=True)
    assert _stop_words_for(project, ("response",)) is None
    project.text_languages["other"] = TextLanguage("English", confirmed=True)
    assert _stop_words_for(project, ("response", "other")) == "english"
