"""Deterministic synthetic ProjectState used by the bounded architecture spike."""

from __future__ import annotations

import json
from importlib import resources

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from nlpsych.language import fit_projection
from nlpsych.project import ProjectState
from nlpsych.shared import AnalysisResult, Diagnostic

PROJECT_ID = "project-synthetic-narratives-v1"
REPRESENTATION_ID = "representation-synthetic-v1"
PROJECTION_ID = "projection-synthetic-pca-v1"
STRUCTURE_ID = "structure-synthetic-topics-v1"
REPORT_ID = "report-synthetic-overview-v1"
FIGURE_ID = "projection-figure-v1"


_ROWS = [
    (
        "P041",
        "Reflection",
        16,
        "I compare uncertain moments with earlier experiences before deciding what they mean.",
        "The scene feels tense, although something constructive may still be happening.",
    ),
    (
        "P087",
        "Reflection",
        11,
        "I try to understand the reasons for my reactions instead of avoiding them.",
        "The people seem to be waiting for someone and watching the doorway.",
    ),
    (
        "P102",
        "Grounded",
        8,
        "I value calm routines and prefer to gather context before changing course.",
        "The image recalls a quiet afternoon with no obvious conflict.",
    ),
    (
        "P136",
        "Reflection",
        13,
        "I revisit past decisions and imagine how a different choice might have unfolded.",
        "The scene is ambiguous and may show someone facing a difficult choice.",
    ),
    (
        "P174",
        "Grounded",
        7,
        "I am curious about why other people respond differently from me.",
        "This looks like a familiar social situation among people who know one another.",
    ),
    (
        "P211",
        "Vigilant",
        19,
        "Uncertainty can keep me thinking long after an event has passed.",
        "At first glance the scene feels threatening and I want to know whether everyone is safe.",
    ),
    (
        "P255",
        "Grounded",
        4,
        "I stay curious when an event contradicts what I expected to happen.",
        "I see people approaching one another, perhaps to reconcile.",
    ),
    (
        "P307",
        "Reflection",
        14,
        "I work through difficult thoughts by explaining them clearly in words.",
        "This looks like a moment of anticipation with several possible explanations.",
    ),
    (
        "P318",
        "Vigilant",
        18,
        "I notice small changes quickly and sometimes keep checking whether I missed a warning.",
        "The figures appear cautious, as if they heard something outside the frame.",
    ),
    (
        "P329",
        "Grounded",
        6,
        "I usually pause, name what I know, and separate it from what I am guessing.",
        "It may simply be an ordinary meeting in a public place.",
    ),
    (
        "P344",
        "Reflection",
        12,
        "Writing helps me connect a present feeling to patterns I have seen before.",
        "The setting seems reflective rather than urgent.",
    ),
    (
        "P358",
        "Vigilant",
        17,
        "When information is incomplete I can imagine many outcomes at once.",
        "I am unsure whether the group is surprised or concerned.",
    ),
    (
        "P371",
        "Grounded",
        5,
        "I prefer explanations that fit the available evidence without adding unnecessary detail.",
        "The people may be sharing information; their expressions are not clear.",
    ),
    (
        "P386",
        "Reflection",
        10,
        "I often understand my response only after I have described the situation to someone.",
        "There is a pause in the scene that suggests they are considering what to do.",
    ),
    (
        "P402",
        "Vigilant",
        20,
        "Unexpected events stay vivid for me and are difficult to set aside.",
        "The scene seems urgent, with attention focused beyond the visible area.",
    ),
    (
        "P417",
        "Grounded",
        3,
        "I can usually tolerate uncertainty while I wait for more reliable information.",
        "Nothing in the image clearly indicates danger or conflict.",
    ),
]


def _stable_analysis_id(project: ProjectState, old_id: str, new_id: str) -> None:
    saved = project.analyses.pop(old_id)
    saved.id = new_id
    project.analyses[new_id] = saved


def _prepared_topic_result(
    representation: AnalysisResult,
) -> tuple[AnalysisResult, dict[str, dict[str, str]]]:
    """Restore a real, precomputed synthetic topic fit without importing BERTopic."""
    artifact_path = resources.files("nlpsych_web").joinpath(
        "fixtures/prepared_topic_solution_v1.json"
    )
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    if artifact.get("schema_version") != 1:
        raise RuntimeError("The prepared topic demonstration uses an unsupported artifact schema.")
    tables = {
        name: pd.DataFrame(payload["data"], columns=payload["columns"])
        for name, payload in artifact["tables"].items()
    }
    figures = {name: go.Figure(payload) for name, payload in artifact["figures"].items()}
    stored = artifact["results"]
    result = AnalysisResult(
        analysis_type="structure",
        inputs=representation.inputs,
        settings=artifact["settings"],
        results={
            "model": None,
            "labels": np.asarray(stored["labels"], dtype=int),
            "probabilities": np.asarray(stored["probabilities"], dtype=float),
            "embeddings": np.asarray(representation.results["embeddings"], dtype=float),
            "metadata": representation.results["metadata"].copy(),
            "texts": list(representation.results["texts"]),
            "document_ids": list(stored["document_ids"]),
            "topic_words": {int(key): value for key, value in stored["topic_words"].items()},
            "representative_ids": {
                int(key): value for key, value in stored["representative_ids"].items()
            },
            "metrics": stored["metrics"],
        },
        tables=tables,
        figures=figures,
        diagnostics=[Diagnostic(**item) for item in artifact["diagnostics"]],
        provenance={
            **artifact["provenance"],
            "representation_analysis_id": REPRESENTATION_ID,
            "analysis_dependencies": [REPRESENTATION_ID],
            "synthetic": True,
            "demo_note": "Computed by NLPsych from deterministic synthetic inputs; no empirical finding is represented.",
            "project_archive_runtime_omissions": ["results.model"],
        },
    )
    return result, artifact["annotations"]


def add_prepared_report(project: ProjectState) -> str:
    """Save a compact, genuine report spanning the prepared demo workflows."""
    from nlpsych.reporting import default_blocks, make_report_result

    by_type = {
        saved.analysis_type: identifier
        for identifier, saved in project.analyses.items()
        if not saved.stale
    }
    selected = [
        REPRESENTATION_ID,
        PROJECTION_ID,
        STRUCTURE_ID,
        by_type["scale_scoring"],
        by_type["reliability"],
        by_type["efa"],
        by_type["prediction_experiment"],
    ]
    generated = default_blocks(project, selected)
    blocks = [
        block
        for block in generated
        if block["kind"] == "analysis"
        or (
            block["kind"] == "figure"
            and block["source_id"] == STRUCTURE_ID
            and block["figure_name"] == "document_map"
        )
        or (
            block["kind"] == "appendix"
            and block["source_id"]
            in {STRUCTURE_ID, by_type["efa"], by_type["prediction_experiment"]}
        )
    ]
    figure_position = next(index for index, block in enumerate(blocks) if block["kind"] == "figure")
    blocks.insert(
        figure_position,
        {
            "id": f"researcher_text:{REPRESENTATION_ID}:scope",
            "kind": "researcher_text",
            "source_id": REPRESENTATION_ID,
            "figure_name": None,
            "placement": "main",
            "visible": True,
            "title": "Prepared demonstration scope",
            "caption": (
                "These narratives, outcomes, questionnaire responses, representations, topics and predictions are "
                "synthetic. The report demonstrates connected NLPsych outputs and reproducibility structure; it does "
                "not support empirical, clinical or causal conclusions."
            ),
        },
    )
    for block in blocks:
        if block["kind"] == "figure":
            block["title"] = "Documents in the prepared topic solution"
            block["caption"] = (
                "A saved, source-pinned view of synthetic documents grouped by their fitted topic assignments."
            )
    result = make_report_result(
        project,
        analysis_ids=selected,
        blocks=blocks,
        researcher_note=(
            "This prepared report intentionally samples every major workflow represented in the public demo. "
            "All numerical results were computed from deterministic synthetic inputs; no significance-based "
            "selection was used."
        ),
    )
    result.settings["report_revision"] = 1
    result.provenance.update(
        {
            "synthetic": True,
            "demo_note": "Python-rendered from pinned synthetic NLPsych results for the read-only public demonstration.",
        }
    )
    saved = project.save_analysis(result, "Prepared synthetic research overview")
    saved.include_in_report = False
    _stable_analysis_id(project, saved.id, REPORT_ID)
    return REPORT_ID


def build_demo_project(*, include_topic_solution: bool = True) -> ProjectState:
    """Create real NLPsych objects without model downloads or private data."""
    base = pd.DataFrame(
        _ROWS,
        columns=["participant_id", "group", "GAD_Total", "reflection", "scene_description"],
    )
    # Three deterministic occasions provide enough rows for genuine CV and
    # measurement demonstrations while remaining conspicuously synthetic.
    frames = []
    for occasion in range(3):
        part = base.copy()
        if occasion:
            part["participant_id"] = part["participant_id"] + f"-T{occasion + 1}"
        part["occasion"] = occasion + 1
        part["GAD_Total"] = part["GAD_Total"] + occasion * 0.35
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True).set_index("participant_id", drop=False)
    rng = np.random.default_rng(20261026)
    latent = (frame["GAD_Total"].to_numpy() - frame["GAD_Total"].mean()) / frame["GAD_Total"].std()
    for position, name in enumerate(("anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4")):
        direction = -1 if name.endswith("r") else 1
        frame[name] = np.clip(
            np.rint(3 + direction * 0.75 * latent + rng.normal(0, 0.55, len(frame))), 1, 5
        )
    frame["reflection_score"] = (
        8 + 1.2 * latent + 0.4 * frame["occasion"] + rng.normal(0, 0.5, len(frame))
    )
    frame["ambiguity_score"] = (
        5 - 0.8 * latent + 0.25 * frame["occasion"] + rng.normal(0, 0.6, len(frame))
    )
    project = ProjectState(name="Narratives & affect — prepared demonstration")
    project.load_dataset(frame, name="synthetic_narratives.csv")
    # Keep the demonstration graph legible. The full automatic linguistic
    # inventory is exercised elsewhere; M2A needs representative lineage,
    # not a hundred incidental count variables.
    for name, variable in list(project.derived_variables.items()):
        if variable.kind in {"text_count", "linguistic"}:
            project.remove_derived(name)
    project.set_role("participant_id", "identifier")
    project.set_role("group", "categorical")
    project.set_role("GAD_Total", "outcome")
    project.set_role("reflection", "text")
    project.set_role("scene_description", "text")
    project.set_role("occasion", "covariate")
    project.set_role("reflection_score", "outcome")
    project.set_role("ambiguity_score", "outcome")
    for item in ("anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"):
        project.set_role(item, "questionnaire_item")

    row_number = np.arange(len(frame), dtype=float)
    group_code = (
        frame["group"].map({"Grounded": -1.0, "Reflection": 0.15, "Vigilant": 1.0}).to_numpy()
    )
    gad = frame["GAD_Total"].to_numpy(dtype=float)
    # Deliberately separated synthetic geometry makes the prepared projection
    # and topic workflow legible. These are not language-model embeddings.
    # The outcome-related column is idealized but noisy (own seed, so nothing else
    # changes): text predicts GAD_Total strongly (R² around 0.7) rather than exactly,
    # which would look like leakage.
    outcome_noise = np.random.default_rng(20261124).normal(0, 0.6, len(frame))
    embeddings = np.column_stack(
        [
            4 * group_code,
            0.15 * ((gad - gad.mean()) / gad.std() + outcome_noise),
            0.15 * np.sin(row_number * 0.71),
            0.15 * np.cos(row_number * 0.43),
            0.15 * np.array([len(text.split()) for text in frame["reflection"]], dtype=float) / 20,
            0.15
            * np.array([len(text.split()) for text in frame["scene_description"]], dtype=float)
            / 18,
        ]
    )
    metadata = pd.DataFrame({"source_column": "reflection", "index": frame.index.tolist()})
    representation = AnalysisResult(
        "representation",
        inputs=("reflection",),
        settings={
            "model": "deterministic-synthetic-feature-fixture",
            "dimensions": int(embeddings.shape[1]),
            "synthetic": True,
        },
        results={
            "embeddings": embeddings,
            "metadata": metadata,
            "texts": frame["reflection"].tolist(),
        },
        provenance={
            "synthetic": True,
            "note": "Idealized prepared features, not a language-model embedding: they show what NLPsych can deliver when text carries a strong, clean signal.",
            "verification_status": "verified",
            "verification_note": "Prepared synthetic representation reviewed for deterministic demonstration only.",
        },
    )
    saved_representation = project.save_analysis(
        representation, "Prepared narrative representation (idealized)"
    )
    _stable_analysis_id(project, saved_representation.id, REPRESENTATION_ID)

    projection = fit_projection(
        embeddings,
        method="pca",
        dimensions=2,
        seed=42,
        n_neighbors=3,
        diagnostic_metric="euclidean",
        max_samples=500,
    )
    projection.inputs = ("reflection",)
    projection.settings.update({"source_column": "reflection", "synthetic": True})
    projection.provenance.update(
        {
            "analysis_dependencies": [REPRESENTATION_ID],
            "source_representation_id": REPRESENTATION_ID,
            "synthetic": True,
        }
    )
    saved_projection = project.save_analysis(projection, "Prepared PCA projection")
    _stable_analysis_id(project, saved_projection.id, PROJECTION_ID)
    if include_topic_solution:
        topic_result, annotations = _prepared_topic_result(representation)
        saved_structure = project.save_analysis(topic_result, "Prepared synthetic topic solution")
        _stable_analysis_id(project, saved_structure.id, STRUCTURE_ID)
        project.configurations.setdefault("structure_topic_annotations", {})[STRUCTURE_ID] = (
            annotations
        )
    return project
