"""Synthetic dataset and real text representations behind the NLPsych example project.

The example project itself (every analysis, figure and report) is generated once by
``nlpsych_web.showcase`` and shipped as ``fixtures/demo_project.nlpsych``; this module builds
its starting point: the dataset, variable roles, two representations and a projection.

The texts and outcomes are synthetic, but the representations are real: the reflections were
encoded with all-MiniLM-L6-v2 and all-mpnet-base-v2 by NLPsych's own pipeline
(``scripts/encode_demo_embeddings.py``), and the stored results are loaded here so the example
can be rebuilt without downloading either model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nlpsych.language import fit_projection
from nlpsych.project import ProjectState
from nlpsych.shared import AnalysisResult

PROJECT_ID = "project-synthetic-narratives-v1"
REPRESENTATION_ID = "representation-synthetic-v1"
ALTERNATIVE_REPRESENTATION_ID = "representation-synthetic-v2"
PROJECTION_ID = "projection-synthetic-pca-v1"
FIGURE_ID = "projection-figure-v1"
DEMO_PROJECT_FILE = Path(__file__).parent / "fixtures" / "demo_project.nlpsych"
DEMO_REPRESENTATIONS = Path(__file__).parent / "fixtures" / "demo_representations"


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


# Each recruitment wave adds its own closing sentence, so all 48 responses are distinct.
_WAVE_SENTENCES = (
    "",
    " Thinking about it again a few weeks later, I still see it that way.",
    " Talking it through with someone helped me put it into words.",
)


def _stable_analysis_id(project: ProjectState, old_id: str, new_id: str) -> None:
    saved = project.analyses.pop(old_id)
    saved.id = new_id
    project.analyses[new_id] = saved


def _stored_representation(key: str) -> AnalysisResult:
    """A real representation, as NLPsych's pipeline recorded it, loaded from the shipped files."""
    from nlpsych.shared import Diagnostic

    embeddings = np.load(DEMO_REPRESENTATIONS.with_suffix(".npz"))[key]
    record = json.loads(DEMO_REPRESENTATIONS.with_suffix(".json").read_text())[key]
    tokens = pd.DataFrame(record["token_diagnostics"]).drop(columns=["level_0"], errors="ignore")
    provenance = {
        **record["provenance"],
        "verification_status": "verified",
        "synthetic": True,
        "note": "Real sentence embeddings of synthetic texts, computed once with NLPsych and "
        "shipped with the example so it can be rebuilt offline.",
    }
    return AnalysisResult(
        "representation",
        inputs=tuple(record["inputs"]),
        settings=record["settings"],
        results={
            "embeddings": np.asarray(embeddings, dtype=float),
            "metadata": pd.DataFrame(record["metadata"]),
            "texts": list(record["texts"]),
        },
        diagnostics=[Diagnostic(**item) for item in record["diagnostics"]],
        provenance=provenance,
        tables={"token_diagnostics": tokens},
    )


def demo_frame() -> pd.DataFrame:
    """The synthetic dataset: 48 participants, their narratives, outcomes and items."""
    base = pd.DataFrame(
        _ROWS,
        columns=["participant_id", "group", "GAD_Total", "reflection", "scene_description"],
    )
    # 48 independent synthetic participants recruited in three waves. Each wave reuses the
    # 16 base narratives with its own closing sentence and a small shift in GAD_Total.
    frames = []
    for wave in range(3):
        part = base.copy()
        part["participant_id"] = [f"P{wave * 16 + index + 1:03d}" for index in range(len(base))]
        part["wave"] = wave + 1
        part["reflection"] = part["reflection"] + _WAVE_SENTENCES[wave]
        part["GAD_Total"] = part["GAD_Total"] + wave * 0.35
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True).set_index("participant_id", drop=False)
    rng = np.random.default_rng(20261026)
    latent = (frame["GAD_Total"].to_numpy() - frame["GAD_Total"].mean()) / frame["GAD_Total"].std()
    for name in ("anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"):
        direction = -1 if name.endswith("r") else 1
        frame[name] = np.clip(
            np.rint(3 + direction * 0.75 * latent + rng.normal(0, 0.55, len(frame))), 1, 5
        )
    frame["reflection_score"] = (
        8 + 1.2 * latent + 0.4 * frame["wave"] + rng.normal(0, 0.5, len(frame))
    )
    frame["ambiguity_score"] = (
        5 - 0.8 * latent + 0.25 * frame["wave"] + rng.normal(0, 0.6, len(frame))
    )
    frame["age"] = rng.integers(19, 65, len(frame))
    return frame


def build_demo_project() -> ProjectState:
    """The example project's starting point: data, roles, two representations, a projection."""
    frame = demo_frame()
    project = ProjectState(name="Narratives & affect — prepared demonstration")
    project.load_dataset(frame, name="synthetic_narratives.csv")
    # Keep a few automatic text descriptives so the example shows them, without listing all 122.
    keep = {"word_count", "character_count", "sentence_count", "mean_word_length", "log_word_count"}
    for name, variable in list(project.derived_variables.items()):
        if variable.kind in {"text_count", "linguistic"} and name.split("__")[-1] not in keep:
            project.remove_derived(name)
            removed = project.configurations.setdefault("data.linguistic_removed", [])
            removed.append(name)  # as the interface does, so a refresh does not bring it back
    project.set_role("participant_id", "identifier")
    project.set_role("group", "categorical")
    project.set_role("GAD_Total", "outcome")
    project.set_role("reflection", "text")
    project.set_role("scene_description", "text")
    project.set_role("wave", "covariate")
    project.set_role("age", "covariate")
    project.set_role("reflection_score", "outcome")
    project.set_role("ambiguity_score", "outcome")
    for item in ("anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"):
        project.set_role(item, "questionnaire_item")

    primary = _stored_representation("minilm")
    saved = project.save_analysis(primary, "Reflections · MiniLM")
    _stable_analysis_id(project, saved.id, REPRESENTATION_ID)
    alternative = _stored_representation("mpnet")
    saved = project.save_analysis(alternative, "Reflections · MPNet")
    _stable_analysis_id(project, saved.id, ALTERNATIVE_REPRESENTATION_ID)

    projection = fit_projection(
        primary.results["embeddings"],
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
    return project
