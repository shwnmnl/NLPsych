"""Programmatic, nonclinical input fixtures for the React functional alpha.

The generator creates inputs, never precomputed scientific claims. Tests and
application workflows must derive every score, embedding, model, and figure by
calling NLPsych's Python implementation.
"""

from __future__ import annotations

import json
from hashlib import sha256
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from nlpsych.project import ProjectState
from nlpsych.project_io import build_project_archive
from nlpsych.shared import AnalysisResult


def make_multitext_study(seed: int = 20261025, participants: int = 24) -> pd.DataFrame:
    """Return a small repeated-participant, multi-text research input table."""
    if participants < 12:
        raise ValueError("The alpha fixture requires at least 12 participants.")
    rng = np.random.default_rng(seed)
    groups = np.array(["comparison", "reflection"])
    prompts = (
        "I planned the next step and felt more settled afterward.",
        "The deadline made it difficult to focus, but I asked for help.",
        "A quiet walk helped me notice what I could control today.",
        "I kept revisiting the conversation and slept less than usual.",
        "Writing the problem down made the choices easier to compare.",
        "The situation was uncertain, though support from others helped.",
    )
    followups = (
        "Later I used a short list and completed one manageable task.",
        "By evening the concern remained, but it felt less immediate.",
        "I spoke with a friend and clarified what I wanted to do next.",
        "Nothing was fully resolved, so I paused before making a decision.",
    )
    rows: list[dict[str, object]] = []
    for participant in range(participants):
        latent = rng.normal()
        group = groups[participant % len(groups)]
        age = int(rng.integers(18, 66))
        for occasion in (1, 2):
            anxiety = np.clip(np.rint(3.2 + 0.75 * latent + rng.normal(0, 0.75, 4)), 1, 5).astype(
                float
            )
            wellbeing = np.clip(np.rint(3.4 - 0.55 * latent + rng.normal(0, 0.7, 4)), 1, 5).astype(
                float
            )
            outcome = float(10 + 2.1 * latent + 0.45 * occasion + rng.normal(0, 1.25))
            rows.append(
                {
                    "response_id": f"R{participant + 1:03d}-{occasion}",
                    "participant_id": f"P{participant + 1:03d}",
                    "occasion": occasion,
                    "group": group,
                    "age": age,
                    "outcome_symptom": outcome,
                    "narrative_primary": prompts[(participant + occasion) % len(prompts)],
                    "narrative_followup": followups[(participant * 2 + occasion) % len(followups)],
                    "anxiety_1": anxiety[0],
                    "anxiety_2": anxiety[1],
                    "anxiety_3r": anxiety[2],
                    "anxiety_4": anxiety[3],
                    "wellbeing_1": wellbeing[0],
                    "wellbeing_2": wellbeing[1],
                    "wellbeing_3": wellbeing[2],
                    "wellbeing_4r": wellbeing[3],
                }
            )
    frame = pd.DataFrame(rows)
    frame.index = pd.Index([f"row-{index + 1:03d}" for index in range(len(frame))], name="row_id")
    # Deterministic missingness exercises item- and text-level policies without
    # making any participant entirely missing.
    frame.loc[frame.index[5::17], "anxiety_2"] = np.nan
    frame.loc[frame.index[9::19], "wellbeing_3"] = np.nan
    frame.loc[frame.index[7::23], "narrative_followup"] = None
    return frame


def make_alpha_project(seed: int = 20261025) -> ProjectState:
    """Load the generated input through the real ProjectState boundary."""
    project = ProjectState("Functional alpha fixture")
    project.load_dataset(make_multitext_study(seed), "functional-alpha.csv")
    project.set_role("response_id", "identifier")
    project.set_role("participant_id", "group")
    project.set_role("group", "group")
    project.set_role("outcome_symptom", "outcome")
    project.set_role("narrative_primary", "text")
    project.set_role("narrative_followup", "text")
    for column in [
        name for name in project.dataset.columns if name.startswith(("anxiety_", "wellbeing_"))
    ]:
        project.set_role(column, "questionnaire_item")
    project.confirm_item_family("anxiety", ["anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"])
    project.confirm_item_family(
        "wellbeing", ["wellbeing_1", "wellbeing_2", "wellbeing_3", "wellbeing_4r"]
    )
    return project


def make_valid_project_archive(seed: int = 20261025) -> bytes:
    """Serialize the fixture with the production safe archive implementation."""
    return build_project_archive(make_alpha_project(seed))


def invalid_input_frames() -> dict[str, pd.DataFrame]:
    """Return malformed input cases expected to fail before project mutation."""
    valid = make_multitext_study().iloc[:4].copy()
    blank_column = valid.copy()
    blank_column.columns = ["", *list(blank_column.columns[1:])]
    duplicate_index = valid.copy()
    duplicate_index.index = pd.Index(["same", "same", "other-1", "other-2"])
    nonscalar = valid.copy()
    nonscalar["narrative_primary"] = [["not", "rectangular"]] * len(nonscalar)
    return {
        "blank_column": blank_column,
        "duplicate_index": duplicate_index,
        "nonscalar_cell": nonscalar,
    }


def _rewrite_archive(payload: bytes, mutate) -> bytes:
    with ZipFile(BytesIO(payload), "r") as source:
        members = {name: source.read(name) for name in source.namelist()}
    state = json.loads(members["project.json"])
    mutate(state, members)
    members["project.json"] = json.dumps(
        state, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    manifest = json.loads(members["manifest.json"])
    manifest["checksums"]["project.json"] = sha256(members["project.json"]).hexdigest()
    members["manifest.json"] = json.dumps(manifest, sort_keys=True).encode("utf-8")
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    return output.getvalue()


def make_checksum_mismatch_archive() -> bytes:
    payload = make_valid_project_archive()
    with ZipFile(BytesIO(payload), "r") as source:
        members = {name: source.read(name) for name in source.namelist()}
    members["project.json"] += b" "
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    return output.getvalue()


def make_missing_projection_parent_archive() -> bytes:
    project = make_alpha_project()
    saved = project.save_analysis(
        AnalysisResult(
            "projection",
            inputs=("narrative_primary",),
            settings={"method": "pca"},
            results={"coordinates": np.zeros((len(project.dataset), 2))},
            provenance={"analysis_dependencies": []},
        ),
        "Intentionally broken projection",
    )
    payload = build_project_archive(project)

    def mutate(state: dict, _members: dict[str, bytes]) -> None:
        state["analyses"][saved.id]["result"]["provenance"]["analysis_dependencies"] = [
            "missing-representation"
        ]

    return _rewrite_archive(payload, mutate)


def missing_model_request() -> dict[str, object]:
    """Declarative missing-resource case; it must never yield fake embeddings."""
    return {
        "model_name": "/definitely/missing/nlpsych-alpha-model",
        "revision": "missing-fixture-revision",
        "local_files_only": True,
        "expected_status": "blocked_missing_model",
    }
