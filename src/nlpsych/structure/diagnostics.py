"""Cluster geometry and corpus-based lexical diagnostics with explicit scope."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_samples
from sklearn.metrics.pairwise import cosine_similarity

from nlpsych.shared import Diagnostic


def document_projection(embeddings):
    """Deterministic two-axis PCA view; no relation to the fitted density space."""
    from sklearn.decomposition import PCA

    embeddings, _ = validate_membership(embeddings, np.zeros(len(embeddings), dtype=int))
    projection = PCA(n_components=min(2, embeddings.shape[1], len(embeddings))).fit_transform(
        embeddings
    )
    return (
        np.column_stack([projection, np.zeros(len(projection))])
        if projection.shape[1] == 1
        else projection
    )


def validate_membership(embeddings, labels):
    embeddings = np.asarray(embeddings, dtype=float)
    labels = np.asarray(labels)
    if (
        embeddings.ndim != 2
        or not len(embeddings)
        or embeddings.shape[1] < 1
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError("Embeddings must be a nonempty finite two-dimensional matrix.")
    if labels.ndim != 1 or len(labels) != len(embeddings):
        raise ValueError("One cluster label is required for each embedding row.")
    if not np.issubdtype(labels.dtype, np.integer) or (labels < -1).any():
        raise ValueError("Cluster labels must be integers; -1 denotes noise.")
    return embeddings, labels.astype(int)


def cluster_diagnostics(
    embeddings, labels, *, model=None, max_silhouette_samples=2000, random_state=42
):
    """Evaluate non-noise clusters in the original representation space.

    Cosine silhouettes use a bounded reproducible sample. Euclidean DB and CH
    use all assigned rows and are separately labelled; no composite score exists.
    """
    embeddings, labels = validate_membership(embeddings, labels)
    if not 3 <= max_silhouette_samples <= 10000:
        raise ValueError("Silhouette sample budget must be between 3 and 10,000.")
    assigned = labels != -1
    ids, counts = np.unique(labels[assigned], return_counts=True)
    sizes = pd.DataFrame({"topic_id": ids, "n": counts, "fraction_of_all": counts / len(labels)})
    metrics = {
        "observations": len(labels),
        "assigned_observations": int(assigned.sum()),
        "topics": len(ids),
        "noise_fraction": float((~assigned).mean()),
        "largest_topic_fraction_of_assigned": float(counts.max() / counts.sum())
        if len(counts)
        else np.nan,
        "size_max_min_ratio": float(counts.max() / counts.min()) if len(counts) else np.nan,
        "size_coefficient_of_variation": float(counts.std() / counts.mean())
        if len(counts)
        else np.nan,
        "silhouette_cosine_original": np.nan,
        "silhouette_sample_n": 0,
        "davies_bouldin_euclidean_original": np.nan,
        "calinski_harabasz_euclidean_original": np.nan,
    }
    diagnostics = [
        Diagnostic(
            "cluster_geometry",
            "Geometry metrics exclude noise and use original embeddings. Cosine silhouette and Euclidean DB/CH measure different properties; none establishes substantive validity.",
        )
    ]
    if len(ids) < 2 or len(ids) >= assigned.sum():
        diagnostics.append(
            Diagnostic(
                "cluster_geometry_undefined",
                "Geometry indices require at least two non-noise clusters and more assigned observations than clusters.",
                "warning",
            )
        )
    else:
        x, y = embeddings[assigned], labels[assigned]
        metrics["davies_bouldin_euclidean_original"] = float(davies_bouldin_score(x, y))
        metrics["calinski_harabasz_euclidean_original"] = float(calinski_harabasz_score(x, y))
        selected = np.arange(len(x))
        if len(x) > max_silhouette_samples:
            selected = np.sort(
                np.random.default_rng(random_state).choice(
                    len(x), max_silhouette_samples, replace=False
                )
            )
            diagnostics.append(
                Diagnostic(
                    "silhouette_sample",
                    f"Silhouette uses a reproducible random sample of {len(selected)} assigned observations; small clusters can be absent.",
                )
            )
        if np.any(np.linalg.norm(x[selected], axis=1) == 0):
            diagnostics.append(
                Diagnostic(
                    "zero_embedding_cosine",
                    "Cosine silhouette is omitted because a sampled embedding has zero norm.",
                    "warning",
                )
            )
        elif 2 <= len(np.unique(y[selected])) < len(selected):
            silhouettes = silhouette_samples(x[selected], y[selected], metric="cosine")
            metrics["silhouette_cosine_original"] = float(silhouettes.mean())
            metrics["silhouette_sample_n"] = len(selected)
            means = (
                pd.DataFrame({"topic_id": y[selected], "silhouette": silhouettes})
                .groupby("topic_id")["silhouette"]
                .agg(["mean", "count"])
            )
            sizes = sizes.join(
                means.rename(
                    columns={"mean": "sampled_silhouette_mean", "count": "sampled_silhouette_n"}
                ),
                on="topic_id",
            )
        else:
            diagnostics.append(
                Diagnostic(
                    "silhouette_sample_degenerate",
                    "The silhouette sample lacks a valid number of distinct clusters.",
                    "warning",
                )
            )
    outliers = pd.DataFrame({"position": np.flatnonzero(~assigned)})
    hdbscan = getattr(model, "hdbscan_model", None)
    raw_labels = getattr(hdbscan, "labels_", None)
    persistence = getattr(hdbscan, "cluster_persistence_", None)
    if raw_labels is not None and persistence is not None and len(raw_labels) == len(labels):
        raw_labels = np.asarray(raw_labels)
        persistence_map = {}
        for topic in ids:
            raw = raw_labels[labels == topic]
            raw_ids, raw_counts = np.unique(raw[raw >= 0], return_counts=True)
            if len(raw_ids) and raw_ids.max() < len(persistence):
                persistence_map[topic] = float(
                    np.average(np.asarray(persistence)[raw_ids], weights=raw_counts)
                )
        sizes["hdbscan_persistence"] = sizes["topic_id"].map(persistence_map)
        diagnostics.append(
            Diagnostic(
                "hdbscan_persistence",
                "Persistence is HDBSCAN's within-fit density persistence, mapped from raw cluster labels; it is not bootstrap stability.",
            )
        )
    scores = getattr(hdbscan, "outlier_scores_", None)
    if scores is not None and len(scores) == len(labels):
        outliers["hdbscan_outlier_score"] = np.asarray(scores)[~assigned]
    return {"metrics": metrics, "sizes": sizes, "outliers": outliers, "diagnostics": diagnostics}


def topic_quality(
    texts,
    topic_words,
    *,
    embeddings=None,
    labels=None,
    document_ids=None,
    top_n=10,
    representative_n=5,
    analyzer=None,
):
    """Document-level NPMI, term diversity and centroid representative summaries.

    Coherence uses this corpus as its reference collection, binary document
    occurrence and unsmoothed probabilities. Unseen co-occurrences score -1;
    pairs containing an absent term and p(pair)=1 are undefined and counted.
    """
    if top_n < 2 or representative_n < 1:
        raise ValueError("Request at least two topic terms and one representative document.")
    if not texts or any(not isinstance(text, str) for text in texts):
        raise ValueError("Topic quality requires a nonempty collection of text documents.")
    words = {
        int(topic): list(dict.fromkeys(str(term) for term in terms if str(term).strip()))[:top_n]
        for topic, terms in topic_words.items()
        if int(topic) != -1
    }
    max_ngram = max([len(word.split()) for terms in words.values() for word in terms] or [1])
    if analyzer is None:
        analyzer = CountVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, max_ngram)
        ).build_analyzer()
    token_sets = [set(analyzer(text)) for text in texts]
    vocabulary = set(term for terms in words.values() for term in terms)
    appearances = {
        term: np.array([term in tokens for tokens in token_sets], dtype=bool) for term in vocabulary
    }
    rows = []
    for topic, terms in words.items():
        scores, absent, ubiquitous, zero_pairs = [], 0, 0, 0
        for left, right in combinations(terms, 2):
            px, py = appearances[left].mean(), appearances[right].mean()
            joint = np.logical_and(appearances[left], appearances[right]).mean()
            if px == 0 or py == 0:
                absent += 1
            elif joint == 0:
                scores.append(-1.0)
                zero_pairs += 1
            elif joint == 1:
                ubiquitous += 1
            else:
                scores.append(float(np.log(joint / (px * py)) / -np.log(joint)))
        rows.append(
            {
                "topic_id": topic,
                "terms": ", ".join(terms),
                "term_count": len(terms),
                "document_npmi": float(np.mean(scores)) if scores else np.nan,
                "scored_pairs": len(scores),
                "absent_term_pairs": absent,
                "ubiquitous_pairs": ubiquitous,
                "zero_cooccurrence_pairs": zero_pairs,
                "observed_term_fraction": sum(appearances[t].any() for t in terms) / len(terms)
                if terms
                else np.nan,
            }
        )
    pair_rows = []
    for left, right in combinations(words, 2):
        a, b = set(words[left]), set(words[right])
        pair_rows.append(
            {
                "topic_a": left,
                "topic_b": right,
                "top_word_jaccard": len(a & b) / len(a | b) if a | b else np.nan,
            }
        )
    n_terms = sum(len(terms) for terms in words.values())
    representatives, centroids = {}, {}
    if embeddings is not None and labels is not None:
        embeddings, labels = validate_membership(embeddings, labels)
        if len(embeddings) != len(texts):
            raise ValueError("Topic texts, embeddings and labels must align.")
        ids = list(range(len(texts))) if document_ids is None else list(document_ids)
        if len(ids) != len(texts):
            raise ValueError("Document identities must align with texts.")
        for topic in words:
            positions = np.flatnonzero(labels == topic)
            if not len(positions):
                continue
            centroid = embeddings[positions].mean(axis=0)
            if np.linalg.norm(centroid) == 0:
                continue
            centroids[topic] = centroid
            similarities = cosine_similarity(embeddings[positions], centroid[None, :])[:, 0]
            ordered_positions = positions[np.argsort(-similarities, kind="stable")]
            chosen_ids = []
            for position in ordered_positions:
                identity = ids[position]
                if identity not in chosen_ids:
                    chosen_ids.append(identity)
                if len(chosen_ids) == representative_n:
                    break
            representatives[topic] = chosen_ids
    centroid_frame = pd.DataFrame()
    if centroids:
        centroid_frame = pd.DataFrame(
            cosine_similarity(np.array(list(centroids.values()))),
            index=list(centroids),
            columns=list(centroids),
        )
    return {
        "topics": pd.DataFrame(rows),
        "redundancy": pd.DataFrame(pair_rows),
        "metrics": {
            "top_word_diversity": len(vocabulary) / n_terms if n_terms else np.nan,
            "top_word_slots": n_terms,
            "unique_top_words": len(vocabulary),
        },
        "representative_ids": representatives,
        "centroid_similarity": centroid_frame,
        "diagnostics": [
            Diagnostic(
                "topic_quality_scope",
                "NPMI uses binary document occurrence in the discovery corpus, not an independent external reference or sliding windows. Vocabulary, text length and corpus reuse affect it; human review remains necessary.",
            ),
            Diagnostic(
                "representative_scope",
                "Centroid-nearest documents are geometric representatives. Their overlap across reruns is descriptive and does not establish interpretive consistency.",
            ),
        ],
    }
