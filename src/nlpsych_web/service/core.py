"""Session state, project lifecycle and shared helpers for the local web service."""

from __future__ import annotations

import json
import re
from io import BytesIO
from pathlib import Path
from threading import RLock
from typing import Any, Self

import numpy as np
import pandas as pd
import plotly.io as pio

from nlpsych.project import ProjectState
from nlpsych.project_io import build_project_archive, load_project_archive
from nlpsych.shared import json_safe

from ..adapters import (
    ProjectionSource,
    objects_from_project,
    projection_source_from_project,
    safe_summary,
)
from ..contracts import (
    AnalysisRunResponse,
    FactorRunRequest,
    FigureProvenance,
    FigureResponse,
    FigureSpec,
    ModelingRunRequest,
    Observation,
    ObservationsResponse,
    PortableWorkspaceState,
    ProjectObject,
    ProjectResponse,
    ReliabilityRunRequest,
    ReproductionResponse,
    ScaleApplyRequest,
    TextField,
)
from ..demo import FIGURE_ID, PROJECTION_ID, add_prepared_report, build_demo_project
from ..figures import build_projection_figure

MAX_DATASET_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024


class WebServiceError(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        field_errors: dict[str, str] | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.field_errors = field_errors or {}
        self.retryable = retryable


def _safe_filename(value: str, fallback: str) -> str:
    name = Path(value or fallback).name
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")
    clean = re.sub(r"-{2,}", "-", clean)
    return clean or fallback


def _read_dataset(data: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix == ".xlsx":
        return pd.read_excel(BytesIO(data))
    if suffix not in {".csv", ".tsv"}:
        raise WebServiceError(
            "unsupported_dataset_type",
            "Choose one CSV, TSV, or XLSX file.",
            field_errors={"filename": f"Unsupported extension {suffix or '(none)'}."},
        )
    return pd.read_csv(BytesIO(data), sep="\t" if suffix == ".tsv" else ",")


class ServiceCore:
    """One active, local-only project with atomic replacement semantics."""

    def __init__(
        self,
        source: ProjectionSource | None = None,
        *,
        project: ProjectState | None = None,
        synthetic: bool = False,
        dirty: bool = False,
    ) -> None:
        self._lock = RLock()
        self._project = project
        self._source = source
        self._synthetic = synthetic
        self._dirty = dirty
        self._representation_model = None
        self._representation_preview = None
        self._representation_preview_revision: int | None = None
        self._provisional_representation = None

    @classmethod
    def prepared_demo(cls) -> Self:
        project = build_demo_project()
        source = projection_source_from_project(project, PROJECTION_ID)
        service = cls(source, project=project, synthetic=True, dirty=False)
        items = ["anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"]
        service.apply_scale(
            ScaleApplyRequest(
                name="synthetic_anxiety",
                items=items,
                minimum=1,
                maximum=5,
                reverse_items=["anxiety_3r"],
                scoring="mean",
                max_missing_fraction=0.25,
                expected_revision=project.revision,
            )
        )
        service.run_reliability(
            ReliabilityRunRequest(
                name="Synthetic anxiety internal consistency",
                items=items,
                scale_name="synthetic_anxiety",
                omega=False,
                expected_revision=project.revision,
            )
        )
        service.run_factor(
            FactorRunRequest(
                name="Synthetic anxiety factor assessment",
                items=items,
                operation="assessment",
                parallel_iterations=20,
                seed=73,
                apply_scores=False,
                expected_revision=project.revision,
            )
        )
        service.run_factor(
            FactorRunRequest(
                name="Synthetic anxiety one-factor EFA",
                items=items,
                operation="fit",
                n_factors=1,
                rotation="none",
                parallel_iterations=20,
                seed=73,
                apply_scores=False,
                expected_revision=project.revision,
            )
        )
        service.run_modeling_experiment(
            ModelingRunRequest(
                name="Synthetic three-outcome prediction",
                submission_id="m2a-demo-20261026",
                outcomes=["GAD_Total", "reflection_score", "ambiguity_score"],
                predictor_sets=[
                    {"name": "Prepared covariates", "variables": ["occasion", "synthetic_anxiety"]}
                ],
                task="regression",
                estimator="linear",
                validation_scheme="kfold",
                folds=3,
                repeats=1,
                inner_folds=2,
                tune=False,
                scale=True,
                seed=26,
                expected_revision=project.revision,
            )
        )
        for saved in project.analyses.values():
            saved.result.provenance.setdefault("synthetic", True)
            saved.result.provenance.setdefault(
                "demo_note", "Computed by NLPsych from deterministic synthetic inputs."
            )
        add_prepared_report(project)
        service._dirty = False
        return service

    @property
    def has_project(self) -> bool:
        return self._project is not None and self._project.dataset is not None

    @property
    def active_project(self) -> ProjectState | None:
        return self._project

    def _require_project(self) -> ProjectState:
        if not self.has_project:
            raise WebServiceError(
                "project_required", "Create or open a project first.", status_code=404
            )
        assert self._project is not None
        return self._project

    def _project_id(self) -> str:
        project = self._require_project()
        return "project:" + project.data_hash[:20]

    def _check_switch(self, *, force: bool) -> None:
        if self.has_project and self._dirty and not force:
            raise WebServiceError(
                "unsaved_project",
                "The active project has changes that have not been exported. Export it or confirm replacement.",
                status_code=409,
                retryable=True,
            )

    def _replace(self, project: ProjectState, *, synthetic: bool, dirty: bool) -> ProjectResponse:
        # Parsing and archive validation happen before this atomic assignment.
        source: ProjectionSource | None = None
        for identifier, saved in project.analyses.items():
            if (
                saved.analysis_type != "projection"
                or saved.stale
                or identifier in self._archived_analysis_ids(project)
            ):
                continue
            try:
                source = projection_source_from_project(project, identifier)
                break
            except (KeyError, ValueError, TypeError):
                continue
        with self._lock:
            self._project = project
            self._source = source
            self._synthetic = synthetic
            self._dirty = dirty
            self._representation_model = None
            self._representation_preview = None
            self._representation_preview_revision = None
            self._provisional_representation = None
            return self.project()

    @staticmethod
    def _archived_analysis_ids(project: ProjectState) -> set[str]:
        raw = project.configurations.get("object_management_v1", {})
        values = raw.get("archived_analysis_ids", []) if isinstance(raw, dict) else []
        return (
            {str(identifier) for identifier in values if str(identifier) in project.analyses}
            if isinstance(values, list)
            else set()
        )

    def _set_archived_analysis_ids(self, project: ProjectState, identifiers: set[str]) -> None:
        project.configurations["object_management_v1"] = {
            "version": 1,
            "archived_analysis_ids": sorted(
                identifier for identifier in identifiers if identifier in project.analyses
            ),
        }

    def _refresh_projection_source(self) -> None:
        project = self._require_project()
        self._source = None
        archived = self._archived_analysis_ids(project)
        for identifier, saved in project.analyses.items():
            if saved.analysis_type != "projection" or saved.stale or identifier in archived:
                continue
            try:
                self._source = projection_source_from_project(project, identifier)
                break
            except (KeyError, ValueError, TypeError):
                continue

    def create_from_dataset(
        self, data: bytes, filename: str, *, force: bool = False
    ) -> ProjectResponse:
        self._check_switch(force=force)
        if not data:
            raise WebServiceError("empty_upload", "The selected dataset is empty.")
        if len(data) > MAX_DATASET_BYTES:
            raise WebServiceError(
                "dataset_too_large",
                "The dataset exceeds the 64 MiB local import limit.",
                status_code=413,
            )
        safe_name = _safe_filename(filename, "dataset.csv")
        try:
            frame = _read_dataset(data, safe_name)
            project = ProjectState(
                Path(safe_name).stem.replace("_", " ").strip() or "Untitled project"
            )
            project.load_dataset(frame, safe_name)
        except WebServiceError:
            raise
        except (ValueError, TypeError, OSError, ImportError, UnicodeError) as error:
            raise WebServiceError(
                "dataset_invalid",
                f"The dataset could not be loaded: {error}",
                field_errors={"file": str(error)},
            ) from error
        return self._replace(project, synthetic=False, dirty=True)

    def open_archive(self, data: bytes, *, force: bool = False) -> ProjectResponse:
        self._check_switch(force=force)
        if not data:
            raise WebServiceError("empty_upload", "The selected project archive is empty.")
        if len(data) > MAX_ARCHIVE_BYTES:
            raise WebServiceError(
                "archive_too_large",
                "The project archive exceeds the 256 MiB upload limit.",
                status_code=413,
            )
        try:
            project = load_project_archive(data)
        except (ValueError, TypeError, OSError) as error:
            raise WebServiceError(
                "archive_invalid", f"The project could not be opened: {error}"
            ) from error
        synthetic = any(
            bool(saved.result.provenance.get("synthetic")) for saved in project.analyses.values()
        )
        return self._replace(project, synthetic=synthetic, dirty=False)

    def load_example(self, *, force: bool = False) -> ProjectResponse:
        self._check_switch(force=force)
        prepared = type(self).prepared_demo()._require_project()
        return self._replace(prepared, synthetic=True, dirty=True)

    def export_archive(self, workspace: PortableWorkspaceState | None = None) -> tuple[str, bytes]:
        project = self._require_project()
        if workspace is not None:
            project.configurations["react_workspace_v1"] = self._sanitize_workspace(
                workspace
            ).model_dump(mode="json")
        payload = build_project_archive(project)
        stem = _safe_filename(project.name.lower().replace(" ", "-"), "nlpsych-project")
        with self._lock:
            self._dirty = False
        return f"{stem}.nlpsych", payload

    def _sanitize_workspace(
        self, value: PortableWorkspaceState | dict[str, Any]
    ) -> PortableWorkspaceState:
        """Validate portable UI metadata and discard references absent from this project."""
        workspace = (
            value
            if isinstance(value, PortableWorkspaceState)
            else PortableWorkspaceState.model_validate(value)
        )
        project = self._require_project()
        indexed = {item.id: item for item in self._objects()}
        analysis_ids = set(project.analyses)
        available_ids = {
            identifier for identifier, item in indexed.items() if item.status != "archived"
        }
        available_analysis_ids = analysis_ids - self._archived_analysis_ids(project)

        def location_id(location) -> str:
            if location.kind == "activity":
                return f"activity:{location.activity_id}"
            if location.kind in {"catalog", "variables"}:
                return location.kind
            return f"{location.kind}:{location.object_id or 'new'}"

        for composition in workspace.area_stacks.stacks.values():
            retained = []
            seen_ids: set[str] = set()
            for panel in composition.panels:
                location = panel.location
                valid = location.kind in {"catalog", "variables", "activity"}
                if location.kind in {"explore", "savedObject", "figure"}:
                    valid = bool(location.object_id and location.object_id in available_ids)
                if location.kind == "report":
                    valid = location.object_id is None or location.object_id in available_ids
                if not valid:
                    continue
                panel.id = location_id(location)
                if panel.id in seen_ids:
                    continue
                seen_ids.add(panel.id)
                retained.append(panel)
            composition.panels = retained
            valid_ids = {panel.id for panel in retained}
            if composition.active_panel_id not in valid_ids:
                composition.active_panel_id = retained[0].id if retained else None

        frame_names = set(project.frame.columns)
        text_names = set(project.text_columns)
        drafts = workspace.drafts
        for draft in (drafts.measures, drafts.language, drafts.structure, drafts.modeling):
            if draft and draft.saved_result_id not in available_analysis_ids:
                draft.saved_result_id = None
        if drafts.measures:
            values = drafts.measures.values
            values.selected = [name for name in values.selected if name in frame_names]
            values.reverse = [name for name in values.reverse if name in values.selected]
            values.itemRanges = {
                name: limits
                for name, limits in values.itemRanges.items()
                if name in values.selected
            }
            values.subscales = [
                item.model_copy(
                    update={"items": [name for name in item.items if name in values.selected]}
                )
                for item in values.subscales
            ]
        if drafts.language:
            drafts.language.values.fields = [
                name for name in drafts.language.values.fields if name in text_names
            ]
        if drafts.structure:
            values = drafts.structure.values
            for field in ("representationId", "referenceId", "candidateId"):
                if getattr(values, field) not in available_analysis_ids:
                    setattr(values, field, "")
        if drafts.modeling:
            values = drafts.modeling.values
            values.outcomes = [name for name in values.outcomes if name in frame_names]
            values.predictors = [name for name in values.predictors if name in frame_names]
            values.groupColumn = values.groupColumn if values.groupColumn in frame_names else ""
            values.representationId = (
                values.representationId if values.representationId in available_analysis_ids else ""
            )

        if workspace.explorer.active_object not in available_ids:
            workspace.explorer.active_object = "dataset:source"
        if workspace.explorer.text_field not in text_names:
            workspace.explorer.text_field = next(iter(project.text_columns), "")
        if workspace.explorer.sort_by not in frame_names:
            workspace.explorer.sort_by = ""
        for prefix in ("group", "time", "eligibility"):
            column_name = f"{prefix}_column"
            value_name = f"{prefix}_value"
            if getattr(workspace.explorer, column_name) not in frame_names:
                setattr(workspace.explorer, column_name, "")
                setattr(workspace.explorer, value_name, "")

        for key, draft in list(workspace.editors.reports.items()):
            draft.selected = [
                identifier for identifier in draft.selected if identifier in available_analysis_ids
            ]
            draft.blocks = [
                block for block in draft.blocks if block.source_id in available_analysis_ids
            ]
            if draft.report_id not in available_analysis_ids:
                draft.report_id = None
            if (
                not draft.selected
                and not draft.blocks
                and not draft.note
                and draft.name == "Research report"
            ):
                workspace.editors.reports.pop(key, None)
        figure_ids = {
            identifier
            for identifier, item in indexed.items()
            if item.kind == "figure" and item.status != "archived"
        }
        for key, draft in list(workspace.editors.figures.items()):
            if draft.selected_id not in figure_ids:
                workspace.editors.figures.pop(key, None)
                continue
            draft.panels = [
                panel
                for panel in draft.panels
                if panel.analysis_id in available_analysis_ids
                and panel.figure_name in project.analyses[panel.analysis_id].result.figures
            ]
        return workspace

    def portable_workspace(self) -> PortableWorkspaceState | None:
        raw = self._require_project().configurations.get("react_workspace_v1")
        if not raw:
            return None
        try:
            return self._sanitize_workspace(raw)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _contains_reference(value: Any, identifier: str) -> bool:
        if isinstance(value, dict):
            return any(
                ServiceCore._contains_reference(item, identifier) for item in value.values()
            )
        if isinstance(value, (list, tuple, set)):
            return any(ServiceCore._contains_reference(item, identifier) for item in value)
        return value == identifier

    def _persist_sanitized_workspace(self) -> None:
        project = self._require_project()
        if "react_workspace_v1" not in project.configurations:
            return
        workspace = self.portable_workspace()
        if workspace is None:
            project.configurations.pop("react_workspace_v1", None)
        else:
            project.configurations["react_workspace_v1"] = workspace.model_dump(mode="json")

    def _ensure_revision(self, expected_revision: int) -> ProjectState:
        project = self._require_project()
        if project.revision != expected_revision:
            raise WebServiceError(
                "revision_conflict",
                "The project changed since this view loaded. Refresh before applying the edit.",
                status_code=409,
                retryable=True,
                field_errors={"expected_revision": f"Current revision is {project.revision}."},
            )
        return project

    @staticmethod
    def _table_preview(table: pd.DataFrame, limit: int = 60) -> dict[str, Any]:
        preview = table.head(limit).copy().reset_index()
        preview.columns = [str(column) for column in preview.columns]
        return {
            "rows": len(table),
            "columns": [str(column) for column in table.columns],
            "truncated": len(table) > limit,
            "records": json_safe(preview.to_dict(orient="records")),
        }

    def _analysis_response(
        self, result, *, analysis_id: str | None, created_variables=()
    ) -> AnalysisRunResponse:
        return AnalysisRunResponse(
            project=self.project(),
            analysis_id=analysis_id,
            analysis_type=result.analysis_type,
            results={
                name: (
                    {"type": "text_list", "rows": len(value)}
                    if name == "texts" and isinstance(value, list)
                    else safe_summary(value)
                )
                for name, value in result.results.items()
            },
            diagnostics=[json_safe(item) for item in result.diagnostics],
            tables={name: self._table_preview(table) for name, table in result.tables.items()},
            figures={
                name: json.loads(pio.to_json(figure, validate=True, remove_uids=True))
                for name, figure in result.figures.items()
            },
            created_variables=list(created_variables),
        )

    def _objects(self) -> list[ProjectObject]:
        project = self._require_project()
        records = objects_from_project(project, project_id=self._project_id())
        if self._source is not None:
            records.append(
                {
                    "id": FIGURE_ID,
                    "kind": "figure",
                    "name": "Projection map",
                    "description": "Python-generated Plotly view of the saved projection",
                    "status": "prepared_demo" if self._synthetic else "saved",
                    "parent_id": self._source.source_projection_id,
                    "parent_ids": [self._source.source_projection_id],
                    "search_text": "projection map plotly figure",
                    "revision": project.revision,
                    "analysis_type": "figure",
                }
            )
        return [ProjectObject.model_validate(record) for record in records]

    def project(self) -> ProjectResponse:
        project = self._require_project()
        text_fields = [
            TextField(id=name, label=name.replace("_", " ").title())
            for name in project.text_columns
        ]
        return ProjectResponse(
            id=self._project_id(),
            name=project.name,
            description="Active local NLPsych project backed by the Python ProjectState.",
            synthetic=self._synthetic,
            source_label=(
                "Synthetic example · local Python objects"
                if self._synthetic
                else "Local research project · data remain on this machine"
            ),
            default_object_id="dataset:source",
            text_fields=text_fields,
            objects=self._objects(),
            revision=project.revision,
            data_hash=project.data_hash,
            dataset_name=project.dataset_name,
            dirty=self._dirty,
            workspace=self.portable_workspace(),
        )

    def observations(
        self,
        *,
        offset: int = 0,
        limit: int = 100,
        search: str = "",
        sort_by: str = "",
        sort_direction: str = "asc",
        selected_field: str = "",
        filters: dict[str, tuple[str, str]] | None = None,
    ) -> ObservationsResponse:
        project = self._require_project()
        frame = project.frame
        text_fields = project.text_columns
        coordinates: dict[str, tuple[float, float]] = {}
        if self._source is not None:
            coordinates = {record.id: (record.x, record.y) for record in self._source.records}
        scoped = frame.copy()
        scoped["__nlpsych_row_position__"] = np.arange(len(scoped))
        applied_filters: dict[str, str] = {}
        for scope, (column, value) in (filters or {}).items():
            if not column or value == "":
                continue
            if column not in frame:
                raise WebServiceError(
                    "observation_filter_invalid", f"Unknown {scope} filter variable: {column}"
                )
            mask = (
                scoped[column].isna()
                if value == "__missing__"
                else scoped[column].map(lambda item: "" if pd.isna(item) else str(item)).eq(value)
            )
            scoped = scoped.loc[mask]
            applied_filters[scope] = f"{column}={value}"
        needle = search.strip().casefold()
        if needle:
            searchable = list(
                dict.fromkeys(
                    [
                        *text_fields,
                        *[
                            name
                            for name, role in project.roles.items()
                            if role.role in {"identifier", "group", "categorical"}
                        ],
                    ]
                )
            )
            matches = pd.Series(
                scoped.index.map(lambda item: needle in str(item).casefold()), index=scoped.index
            )
            for column in searchable:
                matches |= (
                    scoped[column]
                    .fillna("")
                    .astype(str)
                    .str.casefold()
                    .str.contains(needle, regex=False)
                )
            scoped = scoped.loc[matches]
            applied_filters["search"] = search.strip()
        if sort_by:
            if sort_by not in frame:
                raise WebServiceError(
                    "observation_sort_invalid", f"Unknown sort variable: {sort_by}"
                )
            scoped = scoped.sort_values(
                [sort_by, "__nlpsych_row_position__"],
                ascending=[sort_direction == "asc", True],
                na_position="last",
                kind="stable",
            )
        else:
            scoped = scoped.sort_values("__nlpsych_row_position__", kind="stable")
        filtered_total = len(scoped)
        participant_field = next(
            (
                name
                for name, role in project.roles.items()
                if role.role in {"identifier", "group"}
                and re.search(r"participant|subject|person", name, re.I)
            ),
            next((name for name, role in project.roles.items() if role.role == "identifier"), None),
        )
        distinct_participants = (
            int(scoped[participant_field].nunique(dropna=True))
            if participant_field in scoped
            else None
        )
        selected = scoped.iloc[offset : offset + limit]
        rows: list[Observation] = []
        metadata_columns = list(
            dict.fromkeys(
                [
                    *[
                        name
                        for name, role in project.roles.items()
                        if role.role in {"identifier", "group", "categorical"}
                    ],
                    selected_field,
                    *[name for name in frame.columns if name not in text_fields],
                ]
            )
        )
        metadata_columns = [
            name for name in metadata_columns if name and name in frame and name not in text_fields
        ]
        from ..adapters import canonical_observation_id

        index_is_unique = frame.index.is_unique
        for index, row in selected.iterrows():
            position = int(row["__nlpsych_row_position__"])
            identifier = canonical_observation_id(index)
            if not index_is_unique:
                identifier = f"{identifier}:position:{position}"
            xy = coordinates.get(identifier)
            texts = {field: "" if pd.isna(row[field]) else str(row[field]) for field in text_fields}
            metadata: dict[str, Any] = {}
            for field in metadata_columns:
                value = row[field]
                if pd.isna(value):
                    metadata[field] = None
                elif hasattr(value, "item"):
                    metadata[field] = value.item()
                else:
                    metadata[field] = value
            rows.append(
                Observation(
                    id=identifier,
                    source_index=str(index),
                    texts=texts,
                    metadata=metadata,
                    x=xy[0] if xy else None,
                    y=xy[1] if xy else None,
                )
            )
        return ObservationsResponse(
            project_id=self._project_id(),
            projection_id=self._source.source_projection_id if self._source else None,
            synthetic=self._synthetic,
            total=len(frame),
            filtered_total=filtered_total,
            distinct_participants=distinct_participants,
            participant_field=participant_field,
            offset=offset,
            limit=limit,
            sort_by=sort_by,
            sort_direction=sort_direction,
            applied_filters=applied_filters,
            text_fields=[
                TextField(id=name, label=name.replace("_", " ").title()) for name in text_fields
            ],
            observations=rows,
        )

    def _require_source(self) -> ProjectionSource:
        if self._source is None:
            raise WebServiceError(
                "projection_required",
                "This project has no inspectable saved projection.",
                status_code=404,
            )
        return self._source

    def _provenance(self) -> FigureProvenance:
        source = self._require_source()
        return FigureProvenance(
            project_id=self._project_id(),
            project_data_hash=source.project_data_hash,
            source_representation_id=source.source_representation_id,
            source_projection_id=source.source_projection_id,
            projection_method=source.projection_method,
            synthetic=self._synthetic,
            observation_count=len(source.records),
        )

    def figure(self, figure_id: str, spec: FigureSpec | None = None) -> FigureResponse:
        if figure_id != FIGURE_ID:
            raise WebServiceError("figure_not_found", "Unknown figure.", status_code=404)
        source = self._require_source()
        spec = spec or FigureSpec()
        figure = build_projection_figure(source, spec)
        payload = json.loads(pio.to_json(figure, validate=True, remove_uids=True))
        return FigureResponse(
            id=FIGURE_ID,
            name="Projection map",
            spec=spec,
            figure=payload,
            provenance=self._provenance(),
        )

    def figure_html(self, figure_id: str, spec: FigureSpec | None = None) -> str:
        if figure_id != FIGURE_ID:
            raise WebServiceError("figure_not_found", "Unknown figure.", status_code=404)
        return pio.to_html(
            build_projection_figure(self._require_source(), spec or FigureSpec()),
            full_html=True,
            include_plotlyjs=True,
            validate=True,
        )

    def reproduction(self, figure_id: str, spec: FigureSpec | None = None) -> ReproductionResponse:
        if figure_id != FIGURE_ID:
            raise WebServiceError("figure_not_found", "Unknown figure.", status_code=404)
        spec = spec or FigureSpec()
        projection_id = self._require_source().source_projection_id
        code = f'''"""Rebuild a saved NLPsych projection figure from a project archive."""
from pathlib import Path
from nlpsych.project_io import load_project_archive
from nlpsych_web.adapters import projection_source_from_project
from nlpsych_web.contracts import FigureSpec
from nlpsych_web.figures import build_projection_figure

project = load_project_archive(Path("project.nlpsych").read_bytes())
spec = FigureSpec.model_validate_json(Path("projection-figure-v1.spec.json").read_text())
source = projection_source_from_project(project, {projection_id!r})
figure = build_projection_figure(source, spec)
figure.write_json("projection-figure-v1.plotly.json")
figure.write_html("projection-figure-v1.html", include_plotlyjs=True)
'''
        return ReproductionResponse(
            figure_id=FIGURE_ID,
            filename="reproduce_projection_figure.py",
            spec_filename="projection-figure-v1.spec.json",
            code=code,
            spec=spec,
            source_instructions="Place the exported project beside this script as project.nlpsych. No raw data are embedded in the code.",
        )

    def static_bundle(self) -> dict[str, Any]:
        project = self.project()
        return {
            "project": project.model_dump(mode="json"),
            "observations": self.observations().model_dump(mode="json"),
            "figure": self.figure(FIGURE_ID).model_dump(mode="json"),
            "object_details": {
                item.id: self.object_detail(item.id).model_dump(mode="json")
                for item in project.objects
                if item.kind not in {"figure", "report"}
            },
            "reports": {
                item.id: self.report(item.id).model_dump(mode="json")
                for item in project.objects
                if item.kind == "report"
            },
        }
