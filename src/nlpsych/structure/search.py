"""Guided search over topic solutions: compare smallest-topic sizes across random seeds.

Choosing HDBSCAN's minimum cluster size is the main decision in topic discovery, and no
single statistic identifies the "right" number of topics (Hoyle et al., 2021). Instead of
picking automatically, this module fits a small grid of candidate sizes under several seeds
and reports, for each size, criteria that pull in different directions:

- topics found and the share of documents left unassigned (noise);
- cluster validity on the reduced embeddings (HDBSCAN's DBCV approximation; Moulavi et al.,
  2014), coherence of each topic's top words (NPMI on this corpus; Lau et al., 2014) and
  topic diversity (share of distinct words among all topics' top words; Dieng et al., 2020);
- agreement between seeds (adjusted Rand index; Hubert & Arabie, 1985), i.e. whether the
  solution is a property of the data rather than of one random start.

Sizes that no other size clearly beats (better on one criterion, no worse on any, beyond
small tie margins) are marked as Pareto candidates;
the researcher chooses among them by reading their topics.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from nlpsych.shared import AnalysisResult, Diagnostic, software_versions

from .diagnostics import topic_quality
from .workflow import _inputs, _validate_settings, resolved_settings

CRITERIA = {
    # column: (higher is better, smallest difference that counts as meaningful)
    "seed_agreement": (True, 0.05),
    "coherence_npmi": (True, 0.02),
    "cluster_validity": (True, 0.05),
    "unassigned_fraction": (False, 0.05),
}


def candidate_min_cluster_sizes(n_documents: int, center: int) -> list[int]:
    """About six sizes spread around ``center`` (from half to three times), within [2, n/2]."""
    upper = max(2, n_documents // 2)
    values = {int(round(center * factor)) for factor in (0.5, 0.75, 1, 1.5, 2, 3)}
    return sorted(v for v in values if 2 <= v <= upper)


def _reduce(embeddings, settings, seed):
    from .topic_model import _build_cluster_reducer, _resolve_cluster_reduce_n_components

    reducer = _build_cluster_reducer(
        cluster_reduce_method=settings["cluster_reduce_method"],
        cluster_reduce_n_components=_resolve_cluster_reduce_n_components(
            settings["cluster_reduce_n_components"], settings["umap_n_components"]
        ),
        n_samples=embeddings.shape[0],
        n_features=embeddings.shape[1],
        umap_n_neighbors=settings["umap_n_neighbors"],
        umap_min_dist=settings["umap_min_dist"],
        umap_metric=settings["umap_metric"],
        random_state=seed,
    )
    return np.asarray(reducer.fit_transform(embeddings), dtype=float)


def _cluster(reduced, min_cluster_size, min_samples):
    import hdbscan

    model = hdbscan.HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        gen_min_span_tree=True,
    )
    labels = model.fit_predict(reduced)
    try:
        validity = float(model.relative_validity_) if len(set(labels) - {-1}) >= 2 else np.nan
    except (ValueError, ZeroDivisionError, AttributeError):
        validity = np.nan
    return labels.astype(int), validity


def _topic_words(texts, labels, settings):
    """Top words per topic from BERTopic's c-TF-IDF, given fixed labels."""
    from bertopic import BERTopic
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    from .topic_model import _build_ctfidf_model, _build_vectorizer_model

    model = BERTopic(
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=BaseCluster(),
        vectorizer_model=_build_vectorizer_model(
            len(texts),
            ngram_range=tuple(settings["ngram_range"]),
            vectorizer_stop_words=settings["vectorizer_stop_words"],
            vectorizer_min_df=settings["vectorizer_min_df"],
            vectorizer_max_df=settings["vectorizer_max_df"],
            vectorizer_strip_accents=settings["vectorizer_strip_accents"],
        ),
        ctfidf_model=_build_ctfidf_model(reduce_frequent_words=settings["reduce_frequent_words"]),
        top_n_words=settings["top_n_words"],
        calculate_probabilities=False,
    )
    topics, _ = model.fit_transform(texts, embeddings=np.zeros((len(texts), 1)), y=labels)
    words = {
        int(topic): [str(word) for word, _ in (model.get_topic(int(topic)) or [])]
        for topic in set(topics) - {-1}
    }
    return words


def _pareto(summary: pd.DataFrame) -> pd.Series:
    """True for sizes that no other size clearly beats.

    Another size rules a row out only if it is meaningfully better on at least one criterion
    and not meaningfully worse on any; differences below each criterion's margin (see
    CRITERIA) are treated as ties, so near-identical solutions all stay on the shortlist.
    """
    signs = np.array([1 if higher else -1 for higher, _ in CRITERIA.values()])
    margins = np.array([margin for _, margin in CRITERIA.values()])
    values = summary[list(CRITERIA)].to_numpy(float) * signs
    values = np.where(np.isfinite(values), values, -np.inf)
    flags = []
    for i, row in enumerate(values):
        dominated = any(
            np.all(other >= row - margins) and np.any(other > row + margins)
            for j, other in enumerate(values)
            if j != i
        )
        flags.append(not dominated)
    return pd.Series(flags, index=summary.index)


def _figure(summary: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # (column, title, fixed y range or None)
    panels = [
        ("topics_mean", "Topics found", None),
        ("unassigned_fraction", "Share unassigned", [0, 1]),
        ("coherence_npmi", "Topic coherence (NPMI)", None),
        ("seed_agreement", "Agreement across seeds (ARI)", [0, 1.05]),
    ]
    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[title for _, title, _ in panels],
        vertical_spacing=0.2,
        horizontal_spacing=0.14,
    )
    x = summary["min_cluster_size"]
    colors = np.where(summary["pareto_candidate"], "#4f46e5", "#9ca3af")
    for index, (name, title, y_range) in enumerate(panels):
        row, col = divmod(index, 2)
        figure.add_trace(
            go.Scatter(
                x=x,
                y=summary[name],
                mode="lines+markers",
                marker={"color": colors, "size": 9},
                line={"color": "#9ca3af"},
                name=title,
                hovertemplate="Smallest topic %{x}<br>" + title + ": %{y:.3g}<extra></extra>",
            ),
            row=row + 1,
            col=col + 1,
        )
        if y_range:
            figure.update_yaxes(range=y_range, row=row + 1, col=col + 1)
        if name == "unassigned_fraction":
            figure.update_yaxes(tickformat=".0%", row=row + 1, col=col + 1)
        figure.update_xaxes(title_text="Smallest topic size", row=row + 1, col=col + 1)
    figure.update_annotations(font_size=13)
    figure.update_layout(
        showlegend=False,
        height=520,
        margin={"t": 40, "b": 50, "l": 50, "r": 20},
    )
    return figure


def search_solutions(
    texts,
    embeddings,
    metadata,
    *,
    settings=None,
    min_cluster_sizes=None,
    seeds=(42, 43, 44),
    representation_id=None,
    inputs=(),
):
    """Fit candidate smallest-topic sizes under several seeds and summarize the trade-offs."""
    from .topic_model import default_min_cluster_size

    texts, embeddings, metadata, _ = _inputs(texts, embeddings, metadata)
    config = resolved_settings(settings)
    n = len(texts)
    center = config["hdbscan_min_cluster_size"] or default_min_cluster_size(n)
    config["hdbscan_min_cluster_size"] = center
    _validate_settings(config, embeddings)
    sizes = sorted(set(min_cluster_sizes or candidate_min_cluster_sizes(n, center)))
    if not sizes or any(not 2 <= size <= n for size in sizes):
        raise ValueError(
            "Candidate smallest-topic sizes must lie between 2 and the number of texts."
        )
    seeds = list(dict.fromkeys(int(seed) for seed in seeds))
    if not 2 <= len(seeds) <= 5:
        raise ValueError("Use two to five seeds so agreement between them can be measured.")

    rows, labels_by = [], {}
    for seed in seeds:
        reduced = _reduce(embeddings, config, seed)
        for size in sizes:
            labels, validity = _cluster(reduced, size, config["hdbscan_min_samples"])
            labels_by[(size, seed)] = labels
            topic_ids = sorted(set(labels) - {-1})
            coherence, diversity = np.nan, np.nan
            if topic_ids:
                quality = topic_quality(
                    texts, _topic_words(texts, labels, config), top_n=config["top_n_words"]
                )
                coherence = float(quality["topics"]["document_npmi"].mean())
                diversity = float(quality["metrics"]["top_word_diversity"])
            counts = np.bincount(labels[labels >= 0]) if topic_ids else np.array([])
            rows.append(
                {
                    "min_cluster_size": size,
                    "seed": seed,
                    "topics": len(topic_ids),
                    "unassigned_fraction": float(np.mean(labels == -1)),
                    "largest_topic_fraction": float(counts.max() / counts.sum())
                    if len(counts)
                    else np.nan,
                    "cluster_validity": validity,
                    "coherence_npmi": coherence,
                    "topic_diversity": diversity,
                }
            )
    solutions = pd.DataFrame(rows)

    summary_rows = []
    for size in sizes:
        group = solutions[solutions.min_cluster_size == size]
        agreement = [
            adjusted_rand_score(labels_by[(size, a)], labels_by[(size, b)])
            for a, b in combinations(seeds, 2)
        ]
        summary_rows.append(
            {
                "min_cluster_size": size,
                "topics_mean": float(group.topics.mean()),
                "topics_min": int(group.topics.min()),
                "topics_max": int(group.topics.max()),
                "unassigned_fraction": float(group.unassigned_fraction.mean()),
                "cluster_validity": float(group.cluster_validity.mean()),
                "coherence_npmi": float(group.coherence_npmi.mean()),
                "topic_diversity": float(group.topic_diversity.mean()),
                "seed_agreement": float(np.mean(agreement)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["pareto_candidate"] = _pareto(summary)

    diagnostics = [
        Diagnostic(
            "search_scope",
            "No single statistic identifies the right number of topics, and automatic coherence "
            "scores agree only loosely with human judgments (Hoyle et al., 2021). Use the Pareto "
            "candidates as a shortlist, then fit and read their topics before choosing.",
        ),
        Diagnostic(
            "search_method",
            f"Each of {len(seeds)} seeds reduces the embeddings once ({config['cluster_reduce_method'].upper()}); "
            f"HDBSCAN is then refit for every smallest-topic size. Coherence is NPMI on this corpus.",
        ),
    ]
    if summary.topics_max.max() == 0:
        diagnostics.append(
            Diagnostic(
                "no_topics_found",
                "No candidate size produced a topic. Try smaller sizes or check the representation.",
                "warning",
            )
        )
    return AnalysisResult(
        "structure_search",
        inputs=tuple(inputs),
        settings={
            "base_settings": config,
            "min_cluster_sizes": sizes,
            "seeds": seeds,
        },
        results={
            "n_documents": n,
            "pareto_candidates": summary.loc[summary.pareto_candidate, "min_cluster_size"].tolist(),
        },
        diagnostics=diagnostics,
        provenance={
            "representation_analysis_id": representation_id,
            "analysis_dependencies": [representation_id] if representation_id else [],
            "software_versions": software_versions(),
        },
        tables={"summary": summary, "solutions": solutions},
        figures={"search_overview": _figure(summary)},
    )
