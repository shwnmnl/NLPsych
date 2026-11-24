"""Generate the prepared topic artifact through NLPsych's real Structure workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import plotly.io as pio

from nlpsych.shared import json_safe
from nlpsych.structure import fit_structure
from nlpsych.structure.diagnostics import document_projection
from nlpsych.structure.topic_model import build_topic_plot
from nlpsych_web.demo import REPRESENTATION_ID, build_demo_project

SETTINGS = {
    "cluster_reduce_method": "pca",
    "cluster_reduce_n_components": 5,
    "umap_n_neighbors": 15,
    "umap_min_dist": 0.0,
    "umap_metric": "cosine",
    "hdbscan_min_cluster_size": 6,
    "hdbscan_min_samples": 3,
    "top_n_words": 10,
    "ngram_range": (1, 2),
    "vectorizer_stop_words": "english",
    "vectorizer_min_df": 1,
    "vectorizer_max_df": 0.9,
    "vectorizer_strip_accents": "unicode",
    "reduce_frequent_words": True,
    "calculate_probabilities": True,
    "random_state": 42,
}

GROUP_LABELS = {
    "Reflection": (
        "Reflective meaning-making",
        "Synthetic texts emphasizing interpretation, writing, and reconsidering experience.",
    ),
    "Grounded": (
        "Evidence-oriented grounding",
        "Synthetic texts emphasizing context, evidence, and tolerating uncertainty.",
    ),
    "Vigilant": (
        "Vigilance under uncertainty",
        "Synthetic texts emphasizing warnings, vivid events, and possible threats.",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    project = build_demo_project(include_topic_solution=False)
    representation = project.analyses[REPRESENTATION_ID].result
    result = fit_structure(
        representation.results["texts"],
        representation.results["embeddings"],
        representation.results["metadata"],
        settings=SETTINGS,
        representation_id=REPRESENTATION_ID,
        inputs=representation.inputs,
    )
    model = result.results["model"]
    plots = {
        "barchart": build_topic_plot(model, "barchart", top_n_topics=12, n_words=10),
        "intertopic_map": build_topic_plot(model, "intertopic_map", top_n_topics=12),
        "heatmap": build_topic_plot(model, "heatmap", top_n_topics=12),
        "hierarchy": build_topic_plot(model, "hierarchy", top_n_topics=12),
        "term_rank": build_topic_plot(model, "term_rank"),
        "documents": build_topic_plot(
            model,
            "documents",
            docs=result.results["texts"],
            reduced_embeddings=document_projection(result.results["embeddings"]),
        ),
    }
    result.figures.update(plots)
    assignments = result.tables["assignments"].copy()
    assignments["group"] = assignments["index"].map(project.dataset["group"])
    annotations = {}
    for topic_id, rows in assignments.loc[assignments["topic_id"].ne(-1)].groupby("topic_id"):
        majority = str(rows["group"].value_counts().index[0])
        label, note = GROUP_LABELS[majority]
        annotations[str(int(topic_id))] = {"label": label, "note": note}
    payload = {
        "schema_version": 1,
        "generator": "scripts/generate_demo_topic_fixture.py",
        "settings": json_safe(result.settings),
        "results": json_safe(
            {
                "labels": result.results["labels"],
                "probabilities": result.results["probabilities"],
                "document_ids": result.results["document_ids"],
                "topic_words": result.results["topic_words"],
                "representative_ids": result.results["representative_ids"],
                "metrics": result.results["metrics"],
            }
        ),
        "tables": {name: json_safe(table) for name, table in result.tables.items()},
        "figures": {
            name: json.loads(pio.to_json(figure, validate=True, remove_uids=True))
            for name, figure in result.figures.items()
        },
        "diagnostics": json_safe(result.diagnostics),
        "provenance": json_safe(
            {**result.provenance, "artifact_generation": "real BERTopic + PCA + HDBSCAN + c-TF-IDF"}
        ),
        "annotations": annotations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"{args.output}: {len(assignments)} assignments, {len(annotations)} topics, {len(result.figures)} figures"
    )


if __name__ == "__main__":
    main()
