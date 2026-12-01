"""Saved discovery and bounded rerun workflows using precomputed representations."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from html import escape
from textwrap import wrap

import numpy as np
import pandas as pd

from nlpsych.shared import AnalysisResult, Diagnostic, configuration_hash, software_versions

from .diagnostics import (
    cluster_diagnostics,
    document_projection,
    topic_quality,
    validate_membership,
)
from .stability import collapse_resampled_labels, match_clusters, representative_consistency


def _wrapped_hover_text(value, width=48):
    """Return complete, HTML-safe Plotly hover text with explicit line breaks."""
    lines = wrap(
        " ".join(str(value).split()), width=width, break_long_words=True, break_on_hyphens=False
    )
    return "<br>".join(escape(line) for line in lines)


@dataclass(frozen=True)
class RerunSpec:
    kind: str = "seed"
    random_state: int = 43
    parameters: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in {"seed", "bootstrap", "parameter"}:
            raise ValueError("Rerun kind must be seed, bootstrap or parameter.")
        if self.random_state < 0:
            raise ValueError("Random seeds must be nonnegative.")
        allowed = {
            "umap_n_neighbors",
            "umap_min_dist",
            "cluster_reduce_n_components",
            "hdbscan_min_cluster_size",
            "hdbscan_min_samples",
        }
        if set(self.parameters) - allowed:
            raise ValueError(
                "Sensitivity reruns support reducer dimensions/neighbors/min_dist and HDBSCAN min_cluster_size/min_samples."
            )
        if self.kind != "parameter" and self.parameters:
            raise ValueError("Seed and bootstrap reruns cannot change hyperparameters.")
        if self.kind == "parameter" and len(self.parameters) != 1:
            raise ValueError("Parameter sensitivity changes one named parameter per rerun.")


def _inputs(texts, embeddings, metadata):
    texts = list(texts)
    embeddings, _ = validate_membership(embeddings, np.zeros(len(texts), dtype=int))
    if len(metadata) != len(texts) or not {"source_column", "index"}.issubset(metadata.columns):
        raise ValueError("Metadata must align with texts and include source_column and index.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every embedding must correspond to a nonempty text document.")
    document_ids = [
        configuration_hash((source, index))
        for source, index in zip(metadata["source_column"], metadata["index"])
    ]
    if len(set(document_ids)) != len(document_ids):
        raise ValueError(
            "A saved representation must contain unique (source_column, index) identities."
        )
    return texts, embeddings, metadata.reset_index(drop=True).copy(), document_ids


def resolved_settings(settings=None):
    from .topic_model import fit_topic_model

    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(fit_topic_model).parameters.items()
        if parameter.kind == inspect.Parameter.KEYWORD_ONLY
    }
    unknown = set(settings or {}) - set(defaults)
    if unknown:
        raise ValueError("Unknown topic configuration: " + ", ".join(sorted(unknown)))
    defaults.update(settings or {})
    return defaults


def _validate_settings(settings, embeddings):
    n, dim = embeddings.shape
    if n < 4:
        raise ValueError("At least four text observations are required for discovery.")
    if not 2 <= settings["hdbscan_min_cluster_size"] <= n:
        raise ValueError("Minimum cluster size must be between two and the number of observations.")
    if settings["hdbscan_min_samples"] is not None and not 1 <= settings["hdbscan_min_samples"] < n:
        raise ValueError("Minimum samples must be between one and n-1.")
    components = settings["cluster_reduce_n_components"] or settings["umap_n_components"]
    if not 1 <= components <= min(n, dim):
        raise ValueError(
            "Reducer dimensionality cannot exceed the number of observations or original features."
        )
    if settings["cluster_reduce_method"] not in {"pca", "umap"}:
        raise ValueError("Clustering reduction must be PCA or UMAP.")
    if (
        not isinstance(settings["umap_n_neighbors"], (int, np.integer))
        or settings["umap_n_neighbors"] < 2
    ):
        raise ValueError("UMAP neighbors must be an integer of at least two.")
    if not np.isfinite(settings["umap_min_dist"]) or not 0 <= settings["umap_min_dist"] <= 1:
        raise ValueError("UMAP minimum distance must lie between zero and one.")
    if not isinstance(settings["top_n_words"], (int, np.integer)) or settings["top_n_words"] < 2:
        raise ValueError(
            "At least two top topic words are required for the recorded quality diagnostics."
        )


def _result(texts, embeddings, metadata, document_ids, settings, fitted, inputs, provenance):
    from .topic_model import build_topic_assignments, summarize_topics

    model, labels, probabilities = fitted
    embeddings, labels = validate_membership(embeddings, labels)
    geometry = cluster_diagnostics(
        embeddings, labels, model=model, random_state=settings["random_state"]
    )
    assignments = build_topic_assignments(metadata, texts, labels, probabilities, model)
    assignments["document_id"] = document_ids
    summaries = summarize_topics(model, assignments)
    terms = {
        int(topic): [str(word) for word, _ in (model.get_topic(int(topic)) or [])]
        for topic in np.unique(labels)
        if topic != -1
    }
    vectorizer = getattr(model, "vectorizer_model", None)
    analyzer = (
        vectorizer.build_analyzer()
        if vectorizer is not None and hasattr(vectorizer, "build_analyzer")
        else None
    )
    quality = topic_quality(
        texts,
        terms,
        embeddings=embeddings,
        labels=labels,
        document_ids=document_ids,
        top_n=settings["top_n_words"],
        analyzer=analyzer,
    )
    import plotly.graph_objects as go

    coordinates = document_projection(embeddings)
    document_map = go.Figure()
    palette = ["#6476e8", "#20a37a", "#d48939", "#be5d69", "#7c65bd", "#3992a3"]
    for position, topic in enumerate(sorted(np.unique(labels))):
        mask = labels == topic
        name = "Noise / unassigned" if int(topic) == -1 else f"Topic {int(topic)}"
        document_map.add_scatter(
            x=coordinates[mask, 0],
            y=coordinates[mask, 1],
            mode="markers",
            name=name,
            marker={
                "size": 9,
                "opacity": 0.82,
                "color": "#9aa3b2" if int(topic) == -1 else palette[position % len(palette)],
            },
            customdata=[
                [
                    document_ids[i],
                    str(metadata.iloc[i]["source_column"]),
                    str(metadata.iloc[i]["index"]),
                    _wrapped_hover_text(texts[i]),
                ]
                for i in np.flatnonzero(mask)
            ],
            hovertemplate="<b>%{customdata[2]}</b><br>%{customdata[3]}<extra>" + name + "</extra>",
        )
    document_map.update_layout(
        title={"text": "Topic-document map · visualization only", "x": 0.02},
        template="plotly_white",
        xaxis_title="Original-embedding PCA view 1",
        yaxis_title="Original-embedding PCA view 2",
        clickmode="event+select",
        margin={"l": 52, "r": 18, "t": 62, "b": 48},
        hoverlabel={"align": "left", "font": {"size": 12}},
        meta={
            "clustering_space": settings["cluster_reduce_method"],
            "visualization_space": "PCA of original saved embeddings",
        },
    )
    topic_sizes = go.Figure(
        go.Bar(
            x=[
                "Noise" if int(row.topic_id) == -1 else f"Topic {int(row.topic_id)}"
                for row in summaries.itertuples()
            ],
            y=summaries["count"],
            marker_color=[
                "#9aa3b2" if int(topic) == -1 else "#6476e8" for topic in summaries["topic_id"]
            ],
        )
    )
    topic_sizes.update_layout(
        title={"text": "Assigned documents by topic", "x": 0.02},
        template="plotly_white",
        yaxis_title="Documents",
        margin={"l": 52, "r": 18, "t": 58, "b": 56},
    )
    return AnalysisResult(
        analysis_type="structure",
        inputs=tuple(inputs),
        settings=settings,
        results={
            "model": model,
            "labels": labels,
            "probabilities": probabilities,
            "embeddings": embeddings,
            "metadata": metadata,
            "texts": texts,
            "document_ids": document_ids,
            "topic_words": terms,
            "representative_ids": quality["representative_ids"],
            "metrics": {**geometry["metrics"], **quality["metrics"]},
        },
        tables={
            "assignments": assignments,
            "topics": summaries,
            "cluster_diagnostics": geometry["sizes"],
            "noise_observations": geometry["outliers"],
            "topic_quality": quality["topics"],
            "topic_redundancy": quality["redundancy"],
            "centroid_similarity": quality["centroid_similarity"].rename(
                columns=lambda value: f"topic_{value}"
            ),
        },
        figures={"document_map": document_map, "topic_sizes": topic_sizes},
        diagnostics=geometry["diagnostics"] + quality["diagnostics"],
        provenance={
            **provenance,
            "analysis_dependencies": list(
                dict.fromkeys(
                    value
                    for key, value in provenance.items()
                    if key in {"representation_analysis_id", "reference_structure_analysis_id"}
                    and value
                )
            ),
            "analysis_intent": "exploratory discovery",
            "metric_space": "original embeddings",
            "software_versions": software_versions(),
            "visualization_space": "two-component PCA fitted to the saved original embeddings for display only",
            "coherence": "document-level corpus NPMI, no smoothing, absent-term pairs excluded",
            "representatives": "up to five original-embedding centroid-nearest document identities",
        },
    )


def fit_structure(
    texts,
    embeddings,
    metadata,
    *,
    settings=None,
    representation_id=None,
    inputs=(),
    fitter=None,
    sample_positions=None,
    reference_id=None,
):
    """Discover topics without re-encoding documents or changing their representation."""
    from .topic_model import fit_topic_model

    texts, embeddings, metadata, ids = _inputs(texts, embeddings, metadata)
    provenance = {"representation_analysis_id": representation_id}
    if reference_id is not None:
        provenance["reference_structure_analysis_id"] = reference_id
    if sample_positions is not None:
        positions = np.asarray(sample_positions)
        if (
            positions.ndim != 1
            or len(positions) != len(texts)
            or not np.issubdtype(positions.dtype, np.integer)
        ):
            raise ValueError(
                "A bootstrap replay requires one integer sampled position per original observation."
            )
        if (positions < 0).any() or (positions >= len(texts)).any():
            raise ValueError("Sample positions fall outside the saved representation.")
        provenance.update(sample_positions=positions.tolist(), perturbation="bootstrap")
        texts, embeddings, metadata, ids = (
            [texts[position] for position in positions],
            embeddings[positions],
            metadata.iloc[positions].reset_index(drop=True),
            [ids[position] for position in positions],
        )
    configuration = resolved_settings(settings)
    if configuration["hdbscan_min_cluster_size"] is None:
        from .topic_model import default_min_cluster_size

        # Record the actual value used, so the saved result is reproducible as stated.
        configuration["hdbscan_min_cluster_size"] = default_min_cluster_size(len(texts))
    _validate_settings(configuration, embeddings)
    fitted = (fitter or fit_topic_model)(texts, embeddings, **configuration)
    return _result(texts, embeddings, metadata, ids, configuration, fitted, inputs, provenance)


def compare_structures(
    reference: AnalysisResult,
    candidate: AnalysisResult,
    *,
    reference_id=None,
    candidate_id=None,
    minimum_jaccard=0.0,
):
    """Compare two saved solutions on shared source/text identities without refitting."""
    if reference.analysis_type != "structure" or candidate.analysis_type != "structure":
        raise ValueError("Pairwise comparison requires two saved topic discovery solutions.")
    left_ids, right_ids = (
        list(reference.results.get("document_ids", ())),
        list(candidate.results.get("document_ids", ())),
    )
    comparison = match_clusters(
        left_ids,
        reference.results.get("labels", ()),
        right_ids,
        candidate.results.get("labels", ()),
        minimum_jaccard=minimum_jaccard,
    )
    left_assignments = reference.tables["assignments"].set_index("document_id", drop=False)
    right_assignments = candidate.tables["assignments"].set_index("document_id", drop=False)
    matched = comparison["topics"].loc[comparison["topics"]["status"].eq("matched")]
    candidate_to_reference = {
        int(row.candidate_topic): int(row.reference_topic) for row in matched.itertuples()
    }
    right_id_set = set(right_ids)
    changed_rows = []
    for document_id in [value for value in left_ids if value in right_id_set]:
        left = left_assignments.loc[document_id]
        right = right_assignments.loc[document_id]
        reference_topic, candidate_topic = int(left["topic_id"]), int(right["topic_id"])
        aligned_candidate = (
            -1 if candidate_topic == -1 else candidate_to_reference.get(candidate_topic)
        )
        changed_rows.append(
            {
                "document_id": document_id,
                "source_column": left["source_column"],
                "index": left["index"],
                "text": left["text"],
                "reference_topic": reference_topic,
                "candidate_topic": candidate_topic,
                "candidate_matches_reference_topic": aligned_candidate,
                "changed_membership": aligned_candidate != reference_topic,
                "noise_change": (reference_topic == -1) != (candidate_topic == -1),
            }
        )
    changed = pd.DataFrame(changed_rows)
    changed_only = (
        changed.loc[changed["changed_membership"]].reset_index(drop=True)
        if len(changed)
        else changed
    )
    left_labels = dict(zip(left_ids, np.asarray(reference.results["labels"], dtype=int)))
    right_labels = dict(zip(right_ids, np.asarray(candidate.results["labels"], dtype=int)))
    shared = [value for value in left_ids if value in right_labels]
    ref_topics = sorted({left_labels[value] for value in shared if left_labels[value] != -1})
    cand_topics = sorted({right_labels[value] for value in shared if right_labels[value] != -1})
    overlap_rows = []
    for ref_topic in ref_topics:
        ref_set = {value for value in shared if left_labels[value] == ref_topic}
        candidates = []
        for cand_topic in cand_topics:
            cand_set = {value for value in shared if right_labels[value] == cand_topic}
            intersection = len(ref_set & cand_set)
            if intersection:
                candidates.append((cand_topic, cand_set, intersection))
        for cand_topic, cand_set, intersection in candidates:
            merge_sources = sum(
                any(
                    left_labels[value] == other and right_labels[value] == cand_topic
                    for value in shared
                )
                for other in ref_topics
            )
            relation = (
                "matched" if candidate_to_reference.get(cand_topic) == ref_topic else "overlap"
            )
            if len(candidates) > 1 and merge_sources > 1:
                relation = "split_and_merge"
            elif len(candidates) > 1:
                relation = "split"
            elif merge_sources > 1:
                relation = "merge"
            overlap_rows.append(
                {
                    "reference_topic": ref_topic,
                    "candidate_topic": cand_topic,
                    "shared_overlap": intersection,
                    "reference_shared_n": len(ref_set),
                    "candidate_shared_n": len(cand_set),
                    "jaccard": intersection / len(ref_set | cand_set),
                    "relationship": relation,
                }
            )
    return AnalysisResult(
        "structure_comparison",
        inputs=tuple(dict.fromkeys([*reference.inputs, *candidate.inputs])),
        settings={
            "minimum_jaccard": minimum_jaccard,
            "matching": "maximum-total-Jaccard one-to-one assignment",
        },
        results={
            "reference_id": reference_id,
            "candidate_id": candidate_id,
            **comparison["summary"],
            "changed_documents": int(changed["changed_membership"].sum()) if len(changed) else 0,
        },
        tables={
            "summary": pd.DataFrame([comparison["summary"]]),
            "topic_matches": comparison["topics"],
            "topic_overlaps": pd.DataFrame(overlap_rows),
            "changed_assignments": changed_only,
            "jaccard_matrix": comparison["jaccard_matrix"].reset_index().rename(columns=str),
        },
        diagnostics=[
            Diagnostic(
                "comparison_scope",
                "ARI includes noise and is calculated only on exact shared source/text identities. Topic numbers are never treated as corresponding labels.",
            ),
            Diagnostic(
                "matching_scope",
                "One-to-one topic matches maximize total membership Jaccard. Split, merge and unmatched overlaps remain visible separately.",
            ),
            Diagnostic(
                "construct_scope",
                "Agreement between exploratory solutions does not validate topics as psychological constructs.",
                "warning",
            ),
        ],
        provenance={
            "reference_structure_analysis_id": reference_id,
            "candidate_structure_analysis_id": candidate_id,
            "analysis_dependencies": [value for value in (reference_id, candidate_id) if value],
            "shared_identity_definition": "configuration_hash((source_column, source_index))",
            "analysis_intent": "descriptive comparison without refitting",
        },
    )


def run_stability(
    reference: AnalysisResult,
    reruns,
    *,
    reference_id=None,
    fitter=None,
    progress=None,
    max_embedding_bytes=512 * 1024 * 1024,
):
    """Repeat complete discovery fits with separate seeds, bootstrap or parameters.

    Every successful fit is retained. Failed configurations remain in the audit
    table. Bootstrap samples contain n draws with replacement and are compared
    only on observed unique document identities; no out-of-bag claims are made.
    """
    from .topic_model import fit_topic_model

    specifications = [spec if isinstance(spec, RerunSpec) else RerunSpec(**spec) for spec in reruns]
    if not 1 <= len(specifications) <= 20:
        raise ValueError("A validation batch must contain between one and twenty reruns.")
    if reference.analysis_type != "structure":
        raise ValueError("Stability requires a saved Structure discovery solution.")
    result = reference.results
    texts, embeddings, metadata, ids = _inputs(
        result["texts"], result["embeddings"], result["metadata"]
    )
    # Account conservatively for fit inputs, returned solutions and saved snapshots.
    # This is an embedding-only lower bound, not a bound on total fitted-model RAM.
    estimated_embedding_bytes = int(embeddings.nbytes * len(specifications) * 3)
    if max_embedding_bytes <= 0 or estimated_embedding_bytes > max_embedding_bytes:
        raise ValueError(
            f"This batch needs an estimated {estimated_embedding_bytes / 1024**2:.1f} MiB for retained embedding copies, "
            f"above the configured {max_embedding_bytes / 1024**2:.1f} MiB budget. Reduce reruns or explicitly raise the budget. "
            "Fitted models and other intermediates need additional memory."
        )
    base_settings = resolved_settings(reference.settings)
    solutions, rows, topic_rows, representative_rows = [], [], [], []
    diagnostics = [
        Diagnostic(
            "stability_scope",
            "Reruns assess sensitivity to declared perturbations of this representation and corpus. Stability is not proof of substantive validity or external replication.",
        ),
        Diagnostic(
            "bootstrap_support",
            "Bootstrap models use repeated sampled rows. Matching uses each observed identity once; coverage and any conflicting labels of duplicate identities are reported. This does not evaluate out-of-bag prediction.",
        ),
        Diagnostic(
            "matching_scope",
            "Topics are matched one-to-one by maximum total membership Jaccard. Splits, merges and unmatched topics can reduce scores; topic numbers themselves have no cross-fit meaning.",
        ),
    ]
    for index, specification in enumerate(specifications):
        fit_seed = (
            specification.random_state
            if specification.kind == "seed"
            else base_settings["random_state"]
        )
        config = {**base_settings, **specification.parameters, "random_state": fit_seed}
        positions = np.arange(len(texts))
        if specification.kind == "bootstrap":
            positions = np.random.default_rng(specification.random_state).choice(
                len(texts), len(texts), replace=True
            )
        sampled_ids = [ids[position] for position in positions]
        row = {
            "rerun": index + 1,
            "kind": specification.kind,
            "random_state": specification.random_state,
            "fit_random_state": fit_seed,
            # A string, not a dict: result tables must hold scalars to be saved.
            "parameters": json.dumps(dict(specification.parameters), sort_keys=True),
            "status": "completed",
        }
        try:
            if (
                specification.kind == "parameter"
                and base_settings["cluster_reduce_method"] != "umap"
                and any(key.startswith("umap_") for key in specification.parameters)
            ):
                raise ValueError(
                    "UMAP parameter sensitivity is unavailable for a PCA clustering reducer."
                )
            _validate_settings(config, embeddings[positions])
            sampled_texts = [texts[position] for position in positions]
            sampled_embeddings = (
                embeddings[positions] if specification.kind == "bootstrap" else embeddings
            )
            fitted = (fitter or fit_topic_model)(sampled_texts, sampled_embeddings, **config)
            solution = _result(
                sampled_texts,
                sampled_embeddings,
                metadata.iloc[positions].reset_index(drop=True),
                sampled_ids,
                config,
                fitted,
                reference.inputs,
                {
                    "representation_analysis_id": reference.provenance.get(
                        "representation_analysis_id"
                    ),
                    "reference_structure_analysis_id": reference_id,
                    "perturbation": specification.kind,
                    "sample_positions": positions.tolist(),
                },
            )
            collapsed = collapse_resampled_labels(sampled_ids, solution.results["labels"])
            comparison = match_clusters(
                ids, result["labels"], collapsed["document_ids"], collapsed["labels"]
            )
            representatives = representative_consistency(
                comparison["topics"],
                result.get("representative_ids", {}),
                solution.results.get("representative_ids", {}),
                comparison["shared_ids"],
            )
            row.update(comparison["summary"])
            row.update(
                {
                    key: value
                    for key, value in collapsed.items()
                    if key not in {"document_ids", "labels"}
                }
            )
            row["noise_fraction_sampled"] = solution.results["metrics"]["noise_fraction"]
            row["solution_index"] = len(solutions)
            solutions.append(solution)
            topic_rows.append(comparison["topics"].assign(rerun=index + 1, kind=specification.kind))
            if len(representatives):
                representative_rows.append(
                    representatives.assign(rerun=index + 1, kind=specification.kind)
                )
            if collapsed["conflicting_identities"]:
                diagnostics.append(
                    Diagnostic(
                        "bootstrap_label_conflict",
                        f"Rerun {index + 1}: {collapsed['conflicting_identities']} sampled identities received different labels across duplicate copies; majority labels were used and ties counted as noise.",
                        "warning",
                    )
                )
        except (ValueError, RuntimeError, TypeError, np.linalg.LinAlgError) as error:
            row.update(status="failed", error=str(error))
            diagnostics.append(
                Diagnostic(
                    "stability_rerun_failed",
                    f"Rerun {index + 1} ({specification.kind}) failed: {error}",
                    "warning",
                )
            )
        rows.append(row)
        if progress is not None:
            progress(index + 1, len(specifications))
    topics = pd.concat(topic_rows, ignore_index=True) if topic_rows else pd.DataFrame()
    topic_summary = pd.DataFrame()
    if not topics.empty:
        observed = topics.loc[topics["reference_topic"].notna()]
        topic_summary = observed.groupby(["kind", "reference_topic"])["jaccard"].agg(
            evaluated_reruns="count", mean="mean", median="median", minimum="min", maximum="max"
        )
        topic_summary["unobserved_reruns"] = observed.groupby(["kind", "reference_topic"])[
            "status"
        ].apply(lambda s: int(s.eq("unobserved_reference").sum()))
        topic_summary = topic_summary.reset_index()
    return AnalysisResult(
        analysis_type="structure_stability",
        inputs=reference.inputs,
        settings={
            "reruns": [
                {"kind": s.kind, "random_state": s.random_state, "parameters": s.parameters}
                for s in specifications
            ],
            "base_settings": base_settings,
            "matching": "maximum-total-Jaccard one-to-one assignment",
            "max_embedding_bytes": int(max_embedding_bytes),
            "estimated_embedding_bytes": estimated_embedding_bytes,
        },
        results={
            "solutions": solutions,
            "completed": len(solutions),
            "requested": len(specifications),
        },
        tables={
            "reruns": pd.DataFrame(rows),
            "topic_matches": topics,
            "topic_stability": topic_summary,
            "representative_consistency": pd.concat(representative_rows, ignore_index=True)
            if representative_rows
            else pd.DataFrame(),
        },
        diagnostics=diagnostics,
        provenance={
            "reference_structure_analysis_id": reference_id,
            "representation_analysis_id": reference.provenance.get("representation_analysis_id"),
            "analysis_dependencies": list(
                dict.fromkeys(
                    value
                    for value in [
                        reference_id,
                        reference.provenance.get("representation_analysis_id"),
                    ]
                    if value
                )
            ),
            "analysis_intent": "exploratory sensitivity validation",
        },
    )
