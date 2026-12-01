"""Explicit materialization of saved topic assignments into derived variables."""

from __future__ import annotations

import re
from copy import copy

import pandas as pd

from nlpsych.project import VariableRole


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def apply_topic_assignments(
    project, saved, prefix: str, *, replace=False, include_details=True
) -> list[str]:
    """Create aligned derived fields only after an explicit researcher action."""
    prefix = _slug(prefix)
    if not prefix:
        raise ValueError("Give the topic assignment variables a nonempty prefix.")
    if saved.analysis_type != "structure" or "assignments" not in saved.result.tables:
        raise ValueError("Choose a saved topic discovery result.")
    assignments = saved.result.tables["assignments"].copy()
    annotations = project.configurations.get("structure_topic_annotations", {}).get(saved.id, {})
    human_labels = {
        int(topic): values.get("label", "").strip()
        for topic, values in annotations.items()
        if values.get("label", "").strip()
    }
    if human_labels:
        assignments["topic_label"] = [
            human_labels.get(int(topic), label)
            for topic, label in zip(assignments["topic_id"], assignments["topic_label"])
        ]
    sources = list(dict.fromkeys(assignments["source_column"].tolist()))
    staged = copy(project)
    staged.derived_variables = dict(project.derived_variables)
    staged.roles = dict(project.roles)
    staged.analyses = {
        identifier: copy(analysis) for identifier, analysis in project.analyses.items()
    }
    outputs = []
    fields = [
        ("topic_id", "id", "categorical"),
        ("topic_label", "label", "categorical"),
        ("topic_probability", "strength", "continuous"),
        ("is_outlier", "is_noise", "categorical"),
    ]
    if not include_details:
        fields = fields[:2]
    for source in sources:
        source_rows = assignments.loc[assignments.source_column.eq(source)].set_index("index")
        stem = prefix if len(sources) == 1 else f"{prefix}_{_slug(str(source))}"
        for field, suffix, role in fields:
            output = f"{stem}_{suffix}"
            existing = staged.derived_variables.get(output)
            owned = existing and existing.definition.get("structure_analysis_id") == saved.id
            if existing and (not replace or not owned):
                raise ValueError(
                    f"Derived variable {output!r} already exists. Choose another prefix."
                )
            values = pd.Series(pd.NA, index=project.dataset.index, dtype="object")
            shared = values.index.intersection(source_rows.index)
            values.loc[shared] = source_rows.loc[shared, field].to_numpy()
            if field == "topic_probability":
                values = pd.to_numeric(values, errors="coerce")
            staged.add_derived(
                output,
                values,
                inputs=(source,),
                definition={
                    "analysis_type": "structure",
                    "structure_analysis_id": saved.id,
                    "source_column": source,
                    "output": field,
                },
                kind="topic_assignment",
                replace=bool(existing),
            )
            staged.roles[output] = VariableRole(role, role, "confirmed")
            outputs.append(output)
    for attribute in ("derived_variables", "roles", "analyses", "revision"):
        setattr(project, attribute, getattr(staged, attribute))
    return outputs
