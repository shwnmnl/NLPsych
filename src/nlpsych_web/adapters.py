"""Strict adapters from existing NLPsych project objects to web DTO sources."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd

from nlpsych.project import ProjectState
from nlpsych.shared import configuration_hash, json_safe

from .demo import FIGURE_ID, PROJECT_ID, PROJECTION_ID, REPRESENTATION_ID


def canonical_observation_id(value: Any) -> str:
    """Retain scalar type so integer, string and boolean labels never collide."""
    if isinstance(value, (bool, np.bool_)):
        kind = "bool"
        clean: Any = bool(value)
    elif isinstance(value, (int, np.integer)):
        kind = "int"
        clean = int(value)
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError("Observation indices must be finite.")
        kind = "float"
        clean = float(value)
    elif isinstance(value, str):
        kind = "str"
        clean = value
    else:
        kind = type(value).__name__
        clean = str(value)
    return f"row:{kind}:{json.dumps(clean, ensure_ascii=False, separators=(',', ':'))}"


@dataclass(frozen=True)
class ProjectionRecord:
    id: str
    source_index: str
    texts: dict[str, str]
    metadata: dict[str, str | int | float | bool | None]
    x: float
    y: float


@dataclass(frozen=True)
class ProjectionSource:
    project_id: str
    project_name: str
    project_data_hash: str
    source_representation_id: str
    source_projection_id: str
    projection_method: str
    synthetic: bool
    text_fields: tuple[tuple[str, str], ...]
    records: tuple[ProjectionRecord, ...]


def projection_source_from_project(
    project: ProjectState,
    projection_id: str = PROJECTION_ID,
) -> ProjectionSource:
    if project.dataset is None:
        raise ValueError("The project has no source dataset.")
    if projection_id not in project.analyses:
        raise KeyError(f"Unknown projection: {projection_id}")
    projection = project.analyses[projection_id]
    if projection.analysis_type != "projection":
        raise ValueError("The requested saved analysis is not a projection.")
    coordinates = np.asarray(projection.result.results.get("coordinates"), dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not np.isfinite(coordinates).all():
        raise ValueError("The saved projection must contain finite two-dimensional coordinates.")
    representation_id = projection.result.provenance.get("source_representation_id")
    if representation_id not in project.analyses:
        raise ValueError("The saved projection has no available source representation.")
    representation = project.analyses[representation_id]
    metadata = representation.result.results.get("metadata")
    if not isinstance(metadata, pd.DataFrame) or not {"index", "source_column"} <= set(metadata):
        raise ValueError("The source representation lacks aligned row metadata.")
    if len(metadata) != len(coordinates):
        raise ValueError("Projection coordinates and source metadata are not aligned.")
    keys = metadata["index"].map(canonical_observation_id)
    if not keys.is_unique:
        raise ValueError("Projection observation identities must be unique.")

    frame = project.frame
    text_fields = tuple(
        (column, column.replace("_", " ").title()) for column in project.text_columns
    )
    if not text_fields:
        raise ValueError("The project has no declared text fields.")
    records: list[ProjectionRecord] = []
    for position, meta in metadata.reset_index(drop=True).iterrows():
        index = meta["index"]
        if index not in frame.index:
            raise ValueError("Projection metadata references a missing source row.")
        row = frame.loc[index]
        if isinstance(row, pd.DataFrame):
            raise ValueError("Source dataset indices must be unique for linked inspection.")
        texts = {field: "" if pd.isna(row[field]) else str(row[field]) for field, _ in text_fields}
        display_metadata: dict[str, str | int | float | bool | None] = {}
        eligible_metadata = []
        for field in frame.columns:
            role = project.roles.get(field)
            if field in project.text_columns or (role and role.role in {"identifier", "exclude"}):
                continue
            series = frame[field]
            if pd.api.types.is_numeric_dtype(series) or series.nunique(dropna=True) <= 24:
                eligible_metadata.append(field)
            if len(eligible_metadata) >= 12:
                break
        for field in eligible_metadata:
            if field in row.index:
                value = row[field]
                display_metadata[field] = (
                    None
                    if pd.isna(value)
                    else value.item()
                    if isinstance(value, np.generic)
                    else value
                )
        records.append(
            ProjectionRecord(
                id=keys.iloc[position],
                source_index=str(index),
                texts=texts,
                metadata=display_metadata,
                x=float(coordinates[position, 0]),
                y=float(coordinates[position, 1]),
            )
        )
    return ProjectionSource(
        project_id=PROJECT_ID,
        project_name=project.name,
        project_data_hash=project.data_hash,
        source_representation_id=str(representation_id),
        source_projection_id=projection_id,
        projection_method=str(projection.result.settings.get("method", "unknown")),
        synthetic=bool(projection.result.provenance.get("synthetic", False)),
        text_fields=text_fields,
        records=tuple(records),
    )


def project_objects(source: ProjectionSource) -> list[dict[str, Any]]:
    first_field = source.text_fields[0][0]
    objects: list[dict[str, Any]] = [
        {
            "id": "dataset-source",
            "kind": "dataset",
            "name": "Prepared narrative dataset",
            "description": f"{len(source.records)} synthetic observations",
            "status": "prepared_demo",
            "parent_id": None,
        },
    ]
    objects.extend(
        {
            "id": f"text-field:{field}",
            "kind": "text_field",
            "name": label,
            "description": "Source narrative field",
            "status": "source",
            "parent_id": "dataset-source",
        }
        for field, label in source.text_fields
    )
    objects.extend(
        [
            {
                "id": REPRESENTATION_ID,
                "kind": "representation",
                "name": "Prepared narrative representation (idealized)",
                "description": "Idealized synthetic features, not a language model",
                "status": "prepared_demo",
                "parent_id": f"text-field:{first_field}",
            },
            {
                "id": source.source_projection_id,
                "kind": "projection",
                "name": "Prepared PCA projection",
                "description": "Saved 2D NLPsych projection",
                "status": "saved",
                "parent_id": REPRESENTATION_ID,
            },
            {
                "id": FIGURE_ID,
                "kind": "figure",
                "name": "Narrative semantic map",
                "description": "Python-generated editable Plotly figure",
                "status": "saved",
                "parent_id": source.source_projection_id,
            },
        ]
    )
    return objects


def variable_object_id(name: str) -> str:
    """Return a reversible adapter ID without changing backend variable identity."""
    return "variable:" + quote(name, safe="")


def analysis_kind(analysis_type: str) -> str:
    if analysis_type == "representation":
        return "representation"
    if analysis_type in {"projection", "projection_robustness", "representation_comparison"}:
        return "projection"
    if analysis_type in {"structure", "structure_stability", "structure_comparison"}:
        return "structure"
    if analysis_type in {"prediction", "prediction_experiment"}:
        return "model_result"
    if analysis_type in {"data_exploration", "figure", "multipanel"}:
        return "figure"
    if analysis_type in {"report"}:
        return "report"
    return "model_result"


def objects_from_project(project: ProjectState, *, project_id: str) -> list[dict[str, Any]]:
    """Index real project state without promoting unsaved UI drafts to objects."""
    if project.dataset is None:
        return []
    dataset_id = "dataset:source"
    management = project.configurations.get("object_management_v1", {})
    archived_ids = (
        {str(identifier) for identifier in management.get("archived_analysis_ids", [])}
        if isinstance(management, dict)
        and isinstance(management.get("archived_analysis_ids", []), list)
        else set()
    )
    objects: list[dict[str, Any]] = [
        {
            "id": dataset_id,
            "kind": "dataset",
            "name": project.dataset_name or "Source dataset",
            "description": f"{len(project.dataset):,} rows × {len(project.dataset.columns):,} source variables",
            "status": "source",
            "parent_id": None,
            "parent_ids": [],
            "search_text": f"dataset {project.dataset_name} {project_id}",
            "revision": project.revision,
        }
    ]
    for name in project.dataset.columns:
        role = project.roles.get(name)
        kind = "text_field" if role and role.role == "text" else "variable"
        objects.append(
            {
                "id": variable_object_id(name),
                "kind": kind,
                "name": str(name),
                "description": f"Source variable · {role.role if role else 'unknown'}",
                "status": "source",
                "parent_id": dataset_id,
                "parent_ids": [dataset_id],
                "search_text": f"{name} {kind} {role.role if role else ''}",
                "revision": project.revision,
            }
        )
    for name, variable in project.derived_variables.items():
        parents = [variable_object_id(item) for item in variable.inputs]
        # Topic variables also descend from the topic solution that created them.
        source_analysis = variable.definition.get("structure_analysis_id")
        if source_analysis in project.analyses:
            parents.append(source_analysis)
        objects.append(
            {
                "id": "derived:" + quote(name, safe=""),
                "kind": "derived_variable",
                "name": name,
                "description": f"Derived variable · {variable.kind}",
                "status": "derived",
                "parent_id": parents[0] if parents else dataset_id,
                "parent_ids": parents or [dataset_id],
                "search_text": f"{name} {variable.kind} {' '.join(variable.inputs)}",
                "revision": project.revision,
            }
        )
    for name, spec in project.scale_specs.items():
        items = list(spec.get("items", ())) if isinstance(spec, dict) else []
        objects.append(
            {
                "id": "scale:" + quote(name, safe=""),
                "kind": "scale_spec",
                "name": name,
                "description": f"Scoring specification · {len(items)} items",
                "status": "saved",
                "parent_id": dataset_id,
                "parent_ids": [variable_object_id(item) for item in items],
                "search_text": f"{name} scale scoring {' '.join(items)}",
                "revision": project.revision,
            }
        )
    for identifier, saved in project.analyses.items():
        dependencies = list(saved.result.provenance.get("analysis_dependencies", []))
        kind = analysis_kind(saved.analysis_type)
        status = "archived" if identifier in archived_ids else ("stale" if saved.stale else "saved")
        if saved.result.provenance.get("project_archive_runtime_omissions"):
            status = (
                "archived"
                if identifier in archived_ids
                else ("runtime_limited" if not saved.stale else "stale")
            )
        experiment_id = saved.result.provenance.get("experiment_id")
        parent_ids = ([experiment_id] if experiment_id else dependencies) + [
            variable_object_id(item) for item in saved.result.inputs
        ]
        computation_identity = None
        if saved.analysis_type == "projection":
            source_id = saved.result.provenance.get("source_representation_id")
            source = project.analyses.get(str(source_id)) if source_id else None
            computation_identity = {
                "project_data_hash": saved.data_hash,
                "source_representation_id": source_id,
                "source_representation_version": configuration_hash(
                    {
                        "data_hash": source.data_hash,
                        "settings": source.result.settings,
                        "input_hash": source.result.provenance.get("input_hash"),
                    }
                )
                if source is not None
                else None,
                "method": saved.result.settings.get("method"),
                "dimensions": saved.result.settings.get("dimensions"),
                "seed": saved.result.settings.get("seed"),
                "parameters": json_safe(saved.result.settings.get("parameters", {})),
                "n_neighbors": saved.result.settings.get("n_neighbors"),
                "diagnostic_metric": saved.result.settings.get("diagnostic_metric"),
            }
        elif saved.analysis_type == "structure":
            source_id = saved.result.provenance.get("representation_analysis_id")
            source = project.analyses.get(str(source_id)) if source_id else None
            computation_identity = {
                "project_data_hash": saved.data_hash,
                "source_representation_id": source_id,
                "source_representation_version": configuration_hash(
                    {
                        "data_hash": source.data_hash,
                        "settings": source.result.settings,
                        "input_hash": source.result.provenance.get("input_hash"),
                    }
                )
                if source is not None
                else None,
                "settings": json_safe(saved.result.settings),
            }
        objects.append(
            {
                "id": identifier,
                "kind": kind,
                "name": saved.name,
                "description": f"{saved.analysis_type.replace('_', ' ').title()} · {status}",
                "status": status,
                "parent_id": experiment_id or (dependencies[0] if dependencies else dataset_id),
                "parent_ids": parent_ids,
                "search_text": " ".join(
                    [
                        saved.name,
                        saved.analysis_type,
                        identifier,
                        *saved.result.inputs,
                        *dependencies,
                    ]
                ),
                "revision": project.revision,
                "analysis_type": saved.analysis_type,
                "computation_identity": computation_identity,
            }
        )
        # Topic-model plots remain embedded in Structure. They are portable
        # project results, not automatically promoted Figure Studio sources.
        for figure_name in () if saved.analysis_type == "structure" else saved.result.figures:
            objects.append(
                {
                    "id": f"figure:{identifier}:{quote(str(figure_name), safe='')}",
                    "kind": "figure",
                    "name": str(figure_name),
                    "description": f"Saved figure from {saved.name}",
                    "status": status,
                    "parent_id": identifier,
                    "parent_ids": [identifier],
                    "search_text": f"{figure_name} figure {saved.name} {saved.analysis_type}",
                    "revision": project.revision,
                    "analysis_type": "figure",
                }
            )
    return objects


def safe_summary(value: Any) -> Any:
    """Return bounded JSON-safe metadata, never full arrays or participant tables."""
    if isinstance(value, pd.DataFrame):
        return {"type": "table", "rows": len(value), "columns": [str(c) for c in value.columns]}
    if isinstance(value, pd.Series):
        return {"type": "series", "rows": len(value), "name": str(value.name or "")}
    if isinstance(value, np.ndarray):
        return {"type": "array", "shape": list(value.shape), "dtype": str(value.dtype)}
    if hasattr(value, "to_plotly_json"):
        return {"type": "plotly_figure"}
    try:
        converted = json_safe(value)
    except TypeError:
        return {"type": type(value).__name__, "available": False}
    encoded = json.dumps(converted, ensure_ascii=False)
    return (
        converted
        if len(encoded) <= 4_000
        else {"type": type(value).__name__, "bytes": len(encoded)}
    )
